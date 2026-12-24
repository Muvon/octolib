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

//! Google AI embedding provider implementation
//!
//! **Important:** This uses Google AI Studio API (generativelanguage.googleapis.com),
//! NOT Vertex AI. Authentication is via simple API key, not service account.
//!
//! **How to get an API key:**
//! 1. Go to Google AI Studio: <https://makersuite.google.com/app/apikey>
//! 2. Create an API key
//! 3. Set environment variable: export GOOGLE_API_KEY="your-api-key"
//!
//! **Difference from Vertex AI:**
//! - Google AI Studio: Simple API key authentication (this provider)
//! - Vertex AI: Service account JSON + OAuth tokens (see llm/providers/google_vertex.rs)
//!
//! For production use with Vertex AI embeddings, you would need to implement
//! the same JWT authentication as the LLM provider.

use anyhow::{Context, Result};
use serde_json::{json, Value};

use super::super::types::InputType;
use super::super::EmbeddingUsage;
use super::limits::RequestLimits;
use super::{http_client, EmbeddingProvider};

/// Google provider implementation for trait
pub struct GoogleProviderImpl {
	model_name: String,
	dimension: usize,
}

impl GoogleProviderImpl {
	pub fn new(model: &str) -> Result<Self> {
		let dimension = Self::get_model_dimension(model)?;
		Ok(Self {
			model_name: model.to_string(),
			dimension,
		})
	}

	fn get_model_dimension(model: &str) -> Result<usize> {
		match model {
			"gemini-embedding-2" => Ok(3072),   // Multimodal, 8192 input tokens, MRL down to 128d
			"gemini-embedding-001" => Ok(3072), // Up to 3072 dimensions, state-of-the-art performance
			_ => Err(anyhow::anyhow!(
				"Unsupported Google model: '{}'. Supported models: gemini-embedding-2 (3072d), gemini-embedding-001 (3072d)",
				model
			)),
		}
	}

	/// Input token limit per model from ai.google.dev/gemini-api/docs/embeddings.
	/// Every text is its own request, so there is no request total.
	fn limits(model: &str) -> RequestLimits {
		RequestLimits {
			input_tokens: match model {
				"gemini-embedding-001" => 2_048,
				_ => 8_192,
			},
			..RequestLimits::UNLIMITED
		}
	}
}

#[async_trait::async_trait]
impl EmbeddingProvider for GoogleProviderImpl {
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
				// Apply prefix manually for Google (doesn't support input_type API)
				let prefixed = batch.iter().map(|text| input_type.apply_prefix(text)).collect();
				GoogleProvider::generate_embeddings_batch(prefixed, &self.model_name)
			})
			.await
	}

	fn get_dimension(&self) -> usize {
		self.dimension
	}

	fn is_model_supported(&self) -> bool {
		matches!(self.model_name.as_str(), "gemini-embedding-2" | "gemini-embedding-001")
	}
}

/// Google provider implementation
pub struct GoogleProvider;

const API_BASE_URL: &str = "https://generativelanguage.googleapis.com";

impl GoogleProvider {
	/// Get list of supported models for dynamic discovery
	pub fn get_supported_models() -> Vec<&'static str> {
		vec!["gemini-embedding-2", "gemini-embedding-001"]
	}
	pub async fn generate_embeddings(contents: &str, model: &str) -> Result<(Vec<f32>, EmbeddingUsage)> {
		let (vectors, usage) = Self::generate_embeddings_batch(vec![contents.to_string()], model).await?;
		let first = vectors
			.into_iter()
			.next()
			.ok_or_else(|| anyhow::anyhow!("No embeddings found"))?;
		Ok((first, usage))
	}

	pub async fn generate_embeddings_batch(texts: Vec<String>, model: &str) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)> {
		Self::generate_embeddings_batch_at(API_BASE_URL, texts, model).await
	}

	/// [`Self::generate_embeddings_batch`] against an explicit API base, so
	/// tests can serve the requests from a loopback server.
	async fn generate_embeddings_batch_at(
		base_url: &str,
		texts: Vec<String>,
		model: &str,
	) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)> {
		// Google's embedContent returns no token usage, so estimate with tiktoken.
		let est_tokens: u64 = texts.iter().map(|t| crate::embedding::count_tokens(t) as u64).sum();
		let google_api_key = super::require_api_key("GOOGLE_API_KEY")?;

		// For batch processing, we'll need to send individual requests as Google's API structure is different
		let mut all_embeddings = Vec::new();

		for text in texts {
			let response_json: Value = super::request::send_json(
				"google",
				http_client()
					.post(format!(
						"{base_url}/v1beta/models/{}:embedContent?key={}",
						model, google_api_key
					))
					.header("Content-Type", "application/json")
					.json(&json!({
						"content": {
							"parts": [{
								"text": text
							}]
						}
					})),
			)
			.await?;

			let embedding = response_json["embedding"]["values"]
				.as_array()
				.context("Failed to get embedding values")?
				.iter()
				.map(|v| v.as_f64().unwrap_or_default() as f32)
				.collect();

			all_embeddings.push(embedding);
		}

		Ok((all_embeddings, EmbeddingUsage::from_tokens(model, est_tokens)))
	}
}

#[cfg(test)]
#[path = "google_tests.rs"]
mod tests;
