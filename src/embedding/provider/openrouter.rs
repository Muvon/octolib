// Copyright 2026 Muvon Un Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! OpenRouter embedding provider implementation

use anyhow::Result;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::OnceLock;

use super::super::types::InputType;
use super::super::EmbeddingUsage;
use super::limits::RequestLimits;
use super::{http_client, EmbeddingProvider};

/// Cached embedding models from the OpenRouter API: model ID to its limits.
/// Populated once on first use; subsequent calls reuse the cached value.
static SUPPORTED_MODELS: OnceLock<HashMap<String, RequestLimits>> = OnceLock::new();

/// Fetch the supported embedding models from OpenRouter.
/// Returns an empty map on failure so callers degrade gracefully.
async fn fetch_supported_models() -> HashMap<String, RequestLimits> {
	let Some(api_key) = super::optional_api_key("OPENROUTER_API_KEY") else {
		return HashMap::new();
	};

	let Ok(response) = http_client()
		.get("https://openrouter.ai/api/v1/embeddings/models")
		.header("Authorization", format!("Bearer {}", api_key))
		.send()
		.await
	else {
		return HashMap::new();
	};

	let Ok(json) = response.json::<Value>().await else {
		return HashMap::new();
	};

	parse_supported_models(&json)
}

fn parse_supported_models(json: &Value) -> HashMap<String, RequestLimits> {
	json["data"]
		.as_array()
		.into_iter()
		.flatten()
		.filter_map(|model| {
			let limits = RequestLimits {
				input_tokens: model["context_length"]
					.as_u64()
					.map_or(usize::MAX, |tokens| tokens as usize),
				..RequestLimits::UNLIMITED
			};
			Some((model["id"].as_str()?.to_owned(), limits))
		})
		.collect()
}

/// Returns the cached model list, fetching it on first call.
async fn supported_models() -> &'static HashMap<String, RequestLimits> {
	// OnceLock only supports sync init, so we check and set manually for async.
	if let Some(models) = SUPPORTED_MODELS.get() {
		return models;
	}
	let models = fetch_supported_models().await;
	// Another task may have raced us — ignore the error if already set.
	let _ = SUPPORTED_MODELS.set(models);
	SUPPORTED_MODELS.get().unwrap()
}

/// OpenRouter provider implementation for trait.
/// The supported model list is fetched once from the API and cached.
/// Dimension is probed at construction time since the API does not expose it.
pub struct OpenRouterProviderImpl {
	model_name: String,
	dimension: usize,
	limits: RequestLimits,
}

impl OpenRouterProviderImpl {
	pub async fn new(model: &str) -> Result<Self> {
		// Populate the model cache and validate in one shot
		let models = supported_models().await;
		// Only reject if the cache is non-empty and the model isn't in it.
		// Empty cache means the API was unreachable — allow through to let the
		// actual embedding call surface the real error.
		if !models.is_empty() && !models.contains_key(model) {
			return Err(anyhow::anyhow!(
                "Unsupported OpenRouter embedding model '{}'. Run `curl https://openrouter.ai/api/v1/embeddings/models` to see available models.",
                model
            ));
		}

		// Probe the actual dimension — the API has no dimension field.
		let probe = OpenRouterProvider::generate_embeddings("probe", model).await?;
		let dimension = probe.0.len();
		if dimension == 0 {
			return Err(anyhow::anyhow!(
				"OpenRouter model '{}' returned zero-length embedding",
				model
			));
		}

		Ok(Self {
			model_name: model.to_string(),
			dimension,
			limits: models.get(model).copied().unwrap_or(RequestLimits::UNLIMITED),
		})
	}
}

#[async_trait::async_trait]
impl EmbeddingProvider for OpenRouterProviderImpl {
	async fn generate_embedding(&self, text: &str) -> Result<(Vec<f32>, EmbeddingUsage)> {
		super::embed_one(self, text).await
	}

	async fn generate_embeddings_batch(
		&self,
		texts: Vec<String>,
		input_type: InputType,
	) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)> {
		self.limits
			.embed(&self.model_name, input_type.get_prefix(), texts, |batch| {
				OpenRouterProvider::generate_embeddings_batch(batch, &self.model_name, input_type.clone())
			})
			.await
	}

	fn get_dimension(&self) -> usize {
		self.dimension
	}

	fn is_model_supported(&self) -> bool {
		// Checked at construction time against the live model list
		!self.model_name.is_empty()
	}
}

/// OpenRouter provider implementation
pub struct OpenRouterProvider;

const EMBEDDINGS_URL: &str = "https://openrouter.ai/api/v1/embeddings";

impl OpenRouterProvider {
	pub async fn generate_embeddings(contents: &str, model: &str) -> Result<(Vec<f32>, EmbeddingUsage)> {
		let (vectors, usage) =
			Self::generate_embeddings_batch(vec![contents.to_string()], model, InputType::None).await?;
		let first = vectors
			.into_iter()
			.next()
			.ok_or_else(|| anyhow::anyhow!("No embeddings returned"))?;
		Ok((first, usage))
	}

	pub async fn generate_embeddings_batch(
		texts: Vec<String>,
		model: &str,
		input_type: InputType,
	) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)> {
		Self::generate_embeddings_batch_at(EMBEDDINGS_URL, texts, model, input_type).await
	}

	/// [`Self::generate_embeddings_batch`] against an explicit endpoint, so
	/// tests can serve the request from a loopback server.
	async fn generate_embeddings_batch_at(
		endpoint: &str,
		texts: Vec<String>,
		model: &str,
		input_type: InputType,
	) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)> {
		let api_key = super::require_api_key("OPENROUTER_API_KEY")?;

		// Apply input type prefixes - OpenRouter does not have a native input_type field
		let processed_texts: Vec<String> = texts.into_iter().map(|text| input_type.apply_prefix(&text)).collect();
		let est_tokens: u64 = processed_texts
			.iter()
			.map(|t| crate::embedding::count_tokens(t) as u64)
			.sum();
		let input_count = processed_texts.len();

		let request_body = json!({
			"model": model,
			"input": processed_texts,
			"encoding_format": "float"
		});

		let response_json: Value = super::request::send_json(
			"openrouter",
			http_client()
				.post(endpoint)
				.header("Authorization", format!("Bearer {}", api_key))
				.header("Content-Type", "application/json")
				.json(&request_body),
		)
		.await?;

		let embeddings = super::embedding_rows("openrouter", &response_json, input_count)?;

		let input_tokens = response_json["usage"]["total_tokens"].as_u64().unwrap_or(est_tokens);
		Ok((embeddings, EmbeddingUsage::from_tokens(model, input_tokens)))
	}
}

#[cfg(test)]
#[path = "openrouter_tests.rs"]
mod tests;
