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

//! Jina AI embedding provider implementation

use anyhow::Result;
use serde_json::{json, Value};

use super::super::types::InputType;
use super::super::EmbeddingUsage;
use super::limits::RequestLimits;
use super::{http_client, EmbeddingProvider};

/// Jina provider implementation for trait
pub struct JinaProviderImpl {
	model_name: String,
	dimension: usize,
}

impl JinaProviderImpl {
	pub fn new(model: &str) -> Result<Self> {
		// Validate model first - fail fast if unsupported
		let supported_models = [
			"jina-embeddings-v5.1-omni-small",
			"jina-embeddings-v5.1-omni-nano",
			"jina-embeddings-v5-text-small",
			"jina-embeddings-v5-text-nano",
			"jina-embeddings-v5-omni-small",
			"jina-embeddings-v5-omni-nano",
			"jina-embeddings-v4",
			"jina-clip-v2",
			"jina-embeddings-v3",
			"jina-clip-v1",
			"jina-embeddings-v2-base-es",
			"jina-embeddings-v2-base-code",
			"jina-embeddings-v2-base-de",
			"jina-embeddings-v2-base-zh",
			"jina-embeddings-v2-base-en",
			"jina-colbert-v2",
			"jina-code-embeddings-0.5b",
			"jina-code-embeddings-1.5b",
		];

		if !supported_models.contains(&model) {
			return Err(anyhow::anyhow!(
				"Unsupported Jina model: '{}'. Supported models: {:?}",
				model,
				supported_models
			));
		}

		let dimension = Self::get_model_dimension(model);
		Ok(Self {
			model_name: model.to_string(),
			dimension,
		})
	}

	fn get_model_dimension(model: &str) -> usize {
		match model {
            // v5: Matryoshka-truncatable down to 32d, these are the API defaults.
            "jina-embeddings-v5.1-omni-small" => 1024,
            "jina-embeddings-v5.1-omni-nano" => 768,
            "jina-embeddings-v5-text-small" => 1024,
            "jina-embeddings-v5-text-nano" => 768,
            "jina-embeddings-v5-omni-small" => 1024,
            "jina-embeddings-v5-omni-nano" => 768,
            "jina-embeddings-v4" => 2048,
            "jina-clip-v2" => 1024,
            "jina-embeddings-v3" => 1024,
            "jina-clip-v1" => 768,
            "jina-embeddings-v2-base-es" => 768,
            "jina-embeddings-v2-base-code" => 768,
            "jina-embeddings-v2-base-de" => 768,
            "jina-embeddings-v2-base-zh" => 768,
            "jina-embeddings-v2-base-en" => 768,
            "jina-colbert-v2" => 128,
            // Qwen2 hidden sizes: 0.5B -> 896, 1.5B -> 1536 (api.jina.ai/v1/models).
            "jina-code-embeddings-0.5b" => 896,
            "jina-code-embeddings-1.5b" => 1536,
            _ => unreachable!("Invalid Jina model '{}' passed to get_model_dimension - this is a bug as model should be validated in new()", model),
        }
	}

	/// `context_length` per model from api.jina.ai/v1/models.
	fn limits(model: &str) -> RequestLimits {
		RequestLimits {
			input_tokens: match model {
				"jina-embeddings-v5.1-omni-small"
				| "jina-embeddings-v5-text-small"
				| "jina-embeddings-v5-omni-small"
				| "jina-embeddings-v4"
				| "jina-code-embeddings-0.5b"
				| "jina-code-embeddings-1.5b" => 32_768,
				_ => 8_192,
			},
			..RequestLimits::UNLIMITED
		}
	}
}

#[async_trait::async_trait]
impl EmbeddingProvider for JinaProviderImpl {
	async fn generate_embedding(&self, text: &str) -> Result<(Vec<f32>, EmbeddingUsage)> {
		super::embed_one(self, text).await
	}

	async fn generate_embeddings_batch(
		&self,
		texts: Vec<String>,
		input_type: InputType,
	) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)> {
		Self::limits(&self.model_name)
			.embed(&self.model_name, input_type.get_prefix(), texts, |batch| {
				// Apply prefix manually for Jina (doesn't support input_type API)
				let prefixed = batch.iter().map(|text| input_type.apply_prefix(text)).collect();
				JinaProvider::generate_embeddings_batch(prefixed, &self.model_name)
			})
			.await
	}

	fn get_dimension(&self) -> usize {
		self.dimension
	}

	fn is_model_supported(&self) -> bool {
		// REAL validation - only support actual Jina models
		matches!(
			self.model_name.as_str(),
			"jina-embeddings-v5.1-omni-small"
				| "jina-embeddings-v5.1-omni-nano"
				| "jina-embeddings-v5-text-small"
				| "jina-embeddings-v5-text-nano"
				| "jina-embeddings-v5-omni-small"
				| "jina-embeddings-v5-omni-nano"
				| "jina-embeddings-v4"
				| "jina-clip-v2"
				| "jina-embeddings-v3"
				| "jina-clip-v1"
				| "jina-embeddings-v2-base-es"
				| "jina-embeddings-v2-base-code"
				| "jina-embeddings-v2-base-de"
				| "jina-embeddings-v2-base-zh"
				| "jina-embeddings-v2-base-en"
				| "jina-colbert-v2"
				| "jina-code-embeddings-0.5b"
				| "jina-code-embeddings-1.5b"
		)
	}
}

/// Jina provider implementation
pub struct JinaProvider;

const EMBEDDINGS_URL: &str = "https://api.jina.ai/v1/embeddings";

impl JinaProvider {
	pub async fn generate_embeddings(contents: &str, model: &str) -> Result<(Vec<f32>, EmbeddingUsage)> {
		let (vectors, usage) = Self::generate_embeddings_batch(vec![contents.to_string()], model).await?;
		let first = vectors
			.into_iter()
			.next()
			.ok_or_else(|| anyhow::anyhow!("No embeddings found"))?;
		Ok((first, usage))
	}

	pub async fn generate_embeddings_batch(texts: Vec<String>, model: &str) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)> {
		Self::generate_embeddings_batch_at(EMBEDDINGS_URL, texts, model).await
	}

	/// [`Self::generate_embeddings_batch`] against an explicit endpoint, so
	/// tests can serve the request from a loopback server.
	async fn generate_embeddings_batch_at(
		endpoint: &str,
		texts: Vec<String>,
		model: &str,
	) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)> {
		let est_tokens: u64 = texts.iter().map(|t| crate::embedding::count_tokens(t) as u64).sum();
		let input_count = texts.len();
		let jina_api_key = super::require_api_key("JINA_API_KEY")?;

		let response_json: Value = super::request::send_json(
			"jina",
			http_client()
				.post(endpoint)
				.header("Authorization", format!("Bearer {}", jina_api_key))
				.json(&json!({
					"input": texts,
					"model": model,
				})),
		)
		.await?;

		let embeddings = super::embedding_rows("jina", &response_json, input_count)?;

		let input_tokens = response_json["usage"]["total_tokens"].as_u64().unwrap_or(est_tokens);
		Ok((embeddings, EmbeddingUsage::from_tokens(model, input_tokens)))
	}
}

#[cfg(test)]
#[path = "jina_tests.rs"]
mod tests;
