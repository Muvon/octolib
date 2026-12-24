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

//! OpenAI embedding provider implementation

use anyhow::Result;
use serde_json::{json, Value};

use super::super::types::InputType;
use super::super::EmbeddingUsage;
use super::limits::RequestLimits;
use super::{http_client, EmbeddingProvider};

/// Shared by every OpenAI embedding model
/// (developers.openai.com/api/reference/resources/embeddings/methods/create).
const LIMITS: RequestLimits = RequestLimits {
	input_tokens: 8192,
	request_inputs: 2048,
	request_tokens: 300_000,
};

/// OpenAI provider implementation for trait
pub struct OpenAIProviderImpl {
	model_name: String,
	dimension: usize,
}

impl OpenAIProviderImpl {
	pub fn new(model: &str) -> Result<Self> {
		// Validate model first - fail fast if unsupported
		let supported_models = [
			"text-embedding-3-small",
			"text-embedding-3-large",
			"text-embedding-ada-002",
		];

		if !supported_models.contains(&model) {
			return Err(anyhow::anyhow!(
				"Unsupported OpenAI model: '{}'. Supported models: {:?}",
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
            "text-embedding-3-small" => 1536,
            "text-embedding-3-large" => 3072,
            "text-embedding-ada-002" => 1536,
            _ => unreachable!("Invalid OpenAI model '{}' passed to get_model_dimension - this is a bug as model should be validated in new()", model),
        }
	}
}

#[async_trait::async_trait]
impl EmbeddingProvider for OpenAIProviderImpl {
	async fn generate_embedding(&self, text: &str) -> Result<(Vec<f32>, EmbeddingUsage)> {
		super::embed_one(self, text).await
	}

	async fn generate_embeddings_batch(
		&self,
		texts: Vec<String>,
		input_type: InputType,
	) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)> {
		LIMITS
			.embed(&self.model_name, input_type.get_prefix(), texts, |batch| {
				OpenAIProvider::generate_embeddings_batch(batch, &self.model_name, input_type.clone())
			})
			.await
	}

	fn get_dimension(&self) -> usize {
		self.dimension
	}

	fn is_model_supported(&self) -> bool {
		// REAL validation - only support actual OpenAI models, NO HALLUCINATIONS
		matches!(
			self.model_name.as_str(),
			"text-embedding-3-small" | "text-embedding-3-large" | "text-embedding-ada-002"
		)
	}
}

/// OpenAI provider implementation
pub struct OpenAIProvider;

const EMBEDDINGS_URL: &str = "https://api.openai.com/v1/embeddings";

impl OpenAIProvider {
	pub async fn generate_embeddings(contents: &str, model: &str) -> Result<(Vec<f32>, EmbeddingUsage)> {
		let (vectors, usage) =
			Self::generate_embeddings_batch(vec![contents.to_string()], model, InputType::None).await?;
		let first = vectors
			.into_iter()
			.next()
			.ok_or_else(|| anyhow::anyhow!("No embeddings found"))?;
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
		let openai_api_key = super::require_api_key("OPENAI_API_KEY")?;

		// Apply input type prefixes since OpenAI doesn't have native input_type support
		let processed_texts: Vec<String> = texts.into_iter().map(|text| input_type.apply_prefix(&text)).collect();
		let est_tokens: u64 = processed_texts
			.iter()
			.map(|t| crate::embedding::count_tokens(t) as u64)
			.sum();
		let input_count = processed_texts.len();

		// Build request body
		let request_body = json!({
			"input": processed_texts,
			"model": model,
			"encoding_format": "float"
		});

		let response_json: Value = super::request::send_json(
			"openai",
			http_client()
				.post(endpoint)
				.header("Authorization", format!("Bearer {}", openai_api_key))
				.header("Content-Type", "application/json")
				.json(&request_body),
		)
		.await?;

		let embeddings = super::embedding_rows("openai", &response_json, input_count)?;

		let input_tokens = response_json["usage"]["total_tokens"].as_u64().unwrap_or(est_tokens);
		Ok((embeddings, EmbeddingUsage::from_tokens(model, input_tokens)))
	}
}

#[cfg(test)]
#[path = "openai_tests.rs"]
mod tests;
