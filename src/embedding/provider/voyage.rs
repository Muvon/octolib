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

//! Voyage AI embedding provider implementation

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

use super::super::types::InputType;
use super::super::EmbeddingUsage;
use super::limits::RequestLimits;
use super::{http_client, EmbeddingProvider};

/// Voyage provider implementation for trait
pub struct VoyageProviderImpl {
	model_name: String,
	dimension: usize,
}

impl VoyageProviderImpl {
	pub fn new(model: &str) -> Result<Self> {
		// Validate model first - fail fast if unsupported
		let supported_models = [
			"voyage-4-large",
			"voyage-4",
			"voyage-4-lite",
			"voyage-3.5",
			"voyage-3.5-lite",
			"voyage-3-large",
			"voyage-code-2",
			"voyage-code-3",
			"voyage-code-4",
			"voyage-finance-2",
			"voyage-law-2",
			"voyage-2",
			"voyage-context-4",
			"voyage-context-3",
			"voyage-multimodal-3.5",
		];

		if !supported_models.contains(&model) {
			return Err(anyhow::anyhow!(
				"Unsupported Voyage model: '{}'. Supported models: {:?}",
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
            "voyage-4-large" => 1024,
            "voyage-4" => 1024,
            "voyage-4-lite" => 1024,
            "voyage-3.5" => 1024,
            "voyage-3.5-lite" => 1024,
            "voyage-3-large" => 1024,
            "voyage-code-2" => 1536,
            "voyage-code-3" => 1024,
            // Matryoshka: 256/512/1024/2048, 1024 is the API default (docs.voyageai.com).
            "voyage-code-4" => 1024,
            "voyage-finance-2" => 1024,
            "voyage-law-2" => 1024,
            "voyage-2" => 1024,
            // Matryoshka: 256/512/1024/2048, 1024 is the API default.
            "voyage-context-4" => 1024,
            "voyage-context-3" => 1024,
            "voyage-multimodal-3.5" => 1024,
            _ => unreachable!("Invalid Voyage model '{}' passed to get_model_dimension - this is a bug as model should be validated in new()", model),
        }
	}

	/// Context length per model from docs.voyageai.com/docs/embeddings, request
	/// totals from docs.voyageai.com/reference/embeddings-api. A model without a
	/// documented total gets the lowest one. `voyage-code-2` has left the docs;
	/// its 16,000 is from Anthropic's Voyage cookbook.
	///
	/// `/contextualizedembeddings` takes 32,000 tokens per document and 120,000
	/// per request (docs.voyageai.com/reference/contextualized-embeddings-api)
	/// and, unlike the other endpoints, cannot truncate: going over is an error.
	/// Voyage counts 1.1-1.2 times the tokens of tiktoken on average
	/// (docs.voyageai.com/docs/tokenization), but up to 3 times for long numbers:
	/// tiktoken packs three digits into a token, Voyage one. Hence the lower
	/// 10,000 per text. A request is held to 10,000 as well, far under its limit.
	fn limits(model: &str) -> RequestLimits {
		RequestLimits {
			input_tokens: match model {
				"voyage-context-4" | "voyage-context-3" => 10_000,
				"voyage-2" => 4_000,
				"voyage-code-2" | "voyage-law-2" => 16_000,
				_ => 32_000,
			},
			request_inputs: 1_000,
			request_tokens: match model {
				"voyage-context-4" | "voyage-context-3" => 10_000,
				"voyage-4-lite" | "voyage-3.5-lite" => 1_000_000,
				"voyage-4" | "voyage-3.5" | "voyage-2" => 320_000,
				_ => 120_000,
			},
		}
	}
}

#[async_trait::async_trait]
impl EmbeddingProvider for VoyageProviderImpl {
	async fn generate_embedding(&self, text: &str) -> Result<(Vec<f32>, EmbeddingUsage)> {
		super::embed_one(self, text).await
	}

	async fn generate_embeddings_batch(
		&self,
		texts: Vec<String>,
		input_type: InputType,
	) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)> {
		// Voyage takes the input type as a field, so no prefix is added to the texts.
		Self::limits(&self.model_name)
			.embed(&self.model_name, None, texts, |batch| {
				VoyageProvider::generate_embeddings_batch(batch, &self.model_name, input_type.clone())
			})
			.await
	}

	fn get_dimension(&self) -> usize {
		self.dimension
	}

	fn is_model_supported(&self) -> bool {
		// REAL validation - only support actual Voyage models, NO HALLUCINATIONS
		matches!(
			self.model_name.as_str(),
			"voyage-4-large"
				| "voyage-4" | "voyage-4-lite"
				| "voyage-3.5"
				| "voyage-3.5-lite"
				| "voyage-3-large"
				| "voyage-code-2"
				| "voyage-code-3"
				| "voyage-code-4"
				| "voyage-finance-2"
				| "voyage-law-2"
				| "voyage-2" | "voyage-context-4"
				| "voyage-context-3"
				| "voyage-multimodal-3.5"
		)
	}
}

/// Voyage AI provider implementation
pub struct VoyageProvider;

const API_BASE_URL: &str = "https://api.voyageai.com/v1";

/// Each Voyage endpoint serves only its own models, with its own request shape.
#[derive(Clone, Copy)]
enum Endpoint {
	Embeddings,
	Contextualized,
	Multimodal,
}

impl Endpoint {
	fn of(model: &str) -> Self {
		match model {
			"voyage-context-4" | "voyage-context-3" => Self::Contextualized,
			"voyage-multimodal-3.5" => Self::Multimodal,
			_ => Self::Embeddings,
		}
	}

	fn path(self) -> &'static str {
		match self {
			Self::Embeddings => "embeddings",
			Self::Contextualized => "contextualizedembeddings",
			Self::Multimodal => "multimodalembeddings",
		}
	}

	fn request_body(self, model: &str, texts: Vec<String>) -> Value {
		match self {
			Self::Embeddings => json!({ "input": texts, "model": model }),
			// Each text is its own document, so its vector does not depend on
			// the other texts in the batch.
			Self::Contextualized => {
				let inputs: Vec<[String; 1]> = texts.into_iter().map(|text| [text]).collect();
				json!({ "inputs": inputs, "model": model })
			}
			Self::Multimodal => {
				let inputs: Vec<Value> = texts
					.into_iter()
					.map(|text| json!({ "content": [{ "type": "text", "text": text }] }))
					.collect();
				json!({ "inputs": inputs, "model": model })
			}
		}
	}

	fn rows(self, response: &Value, inputs: usize) -> Result<Vec<Vec<f32>>> {
		match self {
			Self::Embeddings | Self::Multimodal => super::embedding_rows("voyage", response, inputs),
			Self::Contextualized => contextualized_rows(response, inputs),
		}
	}
}

/// Read a `/contextualizedembeddings` reply to documents of one chunk each:
/// one group per document, each holding one row.
fn contextualized_rows(response: &Value, inputs: usize) -> Result<Vec<Vec<f32>>> {
	let groups = response["data"]
		.as_array()
		.context("Failed to get embeddings array from voyage response")?;
	ensure!(
		groups.len() == inputs,
		"voyage returned {} embeddings for {inputs} inputs",
		groups.len()
	);
	let mut rows = Vec::with_capacity(inputs);
	for group in groups {
		rows.extend(super::embedding_rows("voyage", group, 1)?);
	}
	Ok(rows)
}

impl VoyageProvider {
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
		Self::generate_embeddings_batch_at(API_BASE_URL, texts, model, input_type).await
	}

	/// [`Self::generate_embeddings_batch`] against an explicit base URL, so
	/// tests can serve the request from a loopback server.
	async fn generate_embeddings_batch_at(
		base_url: &str,
		texts: Vec<String>,
		model: &str,
		input_type: InputType,
	) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)> {
		// Fallback token estimate before `texts` is moved into the request body;
		// Voyage returns a real `usage.total_tokens`, so this rarely applies.
		let est_tokens: u64 = texts.iter().map(|t| crate::embedding::count_tokens(t) as u64).sum();
		let input_count = texts.len();
		let voyage_api_key = super::require_api_key("VOYAGE_API_KEY")?;

		// Build request body with optional input_type
		let endpoint = Endpoint::of(model);
		let mut request_body = endpoint.request_body(model, texts);

		// Add input_type if specified (Voyage API native support)
		if let Some(input_type_str) = input_type.as_api_str() {
			request_body["input_type"] = json!(input_type_str);
		}

		let response_json: Value = super::request::send_json(
			"voyage",
			http_client()
				.post(format!("{base_url}/{}", endpoint.path()))
				.header("Authorization", format!("Bearer {}", voyage_api_key))
				.header("Content-Type", "application/json")
				.json(&request_body),
		)
		.await?;

		let embeddings = endpoint.rows(&response_json, input_count)?;

		let input_tokens = response_json["usage"]["total_tokens"].as_u64().unwrap_or(est_tokens);
		Ok((embeddings, EmbeddingUsage::from_tokens(model, input_tokens)))
	}
}

#[cfg(test)]
#[path = "voyage_tests.rs"]
mod tests;
