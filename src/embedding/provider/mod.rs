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

//! Embedding providers module
//!
//! This module contains implementations for different embedding providers.
//! Each provider can be optionally compiled based on cargo features.

use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use reqwest::Client;
use serde_json::Value;
use std::sync::LazyLock;
use std::time::Duration;

use super::pricing::EmbeddingUsage;
use super::types::{EmbeddingProviderType, InputType};

// Shared HTTP client with connection pooling. It is swappable because Tokio
// tests create independent runtimes; a pooled connection must not retain the
// dispatcher of a runtime that has already been dropped.
static HTTP_CLIENT: LazyLock<ArcSwap<Client>> = LazyLock::new(|| ArcSwap::from_pointee(build_http_client()));

fn build_http_client() -> Client {
	Client::builder()
		.pool_max_idle_per_host(10)
		.pool_idle_timeout(Duration::from_secs(30))
		.timeout(Duration::from_secs(120)) // Increased from 60s to 120s for embedding APIs
		.connect_timeout(Duration::from_secs(10))
		.build()
		.expect("Failed to create HTTP client")
}

fn http_client() -> Client {
	(*HTTP_CLIENT.load_full()).clone()
}

/// Read an optional API key from the environment, treating blank values as unset.
pub(crate) fn optional_api_key(var: &str) -> Option<String> {
	std::env::var(var).ok().filter(|key| !key.trim().is_empty())
}

/// Read a required API key from the environment, treating blank values as unset.
pub(super) fn require_api_key(var: &str) -> Result<String> {
	optional_api_key(var).with_context(|| format!("{var} environment variable not set"))
}

// Feature-specific provider modules
#[cfg(feature = "fastembed")]
pub mod fastembed;
#[cfg(feature = "huggingface")]
pub mod huggingface;
pub mod onnx;

mod limits;
mod request;

// Always available provider modules
pub mod google;
pub mod jina;
pub mod local;
pub mod octohub;
pub mod openai;
pub mod openrouter;
pub mod voyage;
// Re-export providers
#[cfg(feature = "fastembed")]
pub use fastembed::{FastEmbedProvider, FastEmbedProviderImpl};
#[cfg(feature = "huggingface")]
pub use huggingface::{HuggingFaceProvider, HuggingFaceProviderImpl};
pub use onnx::OnnxProviderImpl;

// Always available provider re-exports
pub use google::{GoogleProvider, GoogleProviderImpl};
pub use jina::{JinaProvider, JinaProviderImpl};
pub use local::LocalEmbeddingProvider;
pub use octohub::OctoHubEmbeddingProvider;
pub use openai::{OpenAIProvider, OpenAIProviderImpl};
pub use openrouter::{OpenRouterProvider, OpenRouterProviderImpl};
pub use voyage::{VoyageProvider, VoyageProviderImpl};
/// Read an OpenAI-shaped embeddings reply: exactly one non-empty numeric
/// vector per input, in the order the reply lists them.
///
/// A reply that is short, long, carries a row without an embedding, an empty
/// embedding or a component that is not a number is malformed upstream data.
/// It must fail rather than come back as missing rows, empty vectors or
/// zeroes.
pub(super) fn embedding_rows(provider: &str, response: &Value, inputs: usize) -> Result<Vec<Vec<f32>>> {
	let rows = response["data"]
		.as_array()
		.with_context(|| format!("Failed to get embeddings array from {provider} response"))?;
	if rows.len() != inputs {
		anyhow::bail!("{provider} returned {} embeddings for {inputs} inputs", rows.len());
	}
	rows.iter()
		.enumerate()
		.map(|(row, data)| {
			let values = data["embedding"]
				.as_array()
				.with_context(|| format!("{provider} embedding {row} has no embedding array"))?;
			if values.is_empty() {
				anyhow::bail!("{provider} embedding {row} is empty");
			}
			values
				.iter()
				.map(|value| value.as_f64().map(|value| value as f32))
				.collect::<Option<Vec<f32>>>()
				.with_context(|| format!("{provider} embedding {row} has a non-numeric component"))
		})
		.collect()
}

/// Embed one text through the batch path, which keeps it within the model's limits.
async fn embed_one(provider: &dyn EmbeddingProvider, text: &str) -> Result<(Vec<f32>, EmbeddingUsage)> {
	let (vectors, usage) = provider
		.generate_embeddings_batch(vec![text.to_owned()], InputType::None)
		.await?;
	let vector = vectors.into_iter().next().context("No embeddings found")?;
	Ok((vector, usage))
}

/// Trait for embedding providers
#[async_trait::async_trait]
pub trait EmbeddingProvider: Send + Sync {
	/// Returns the embedding vector plus usage (real provider token count + cost).
	async fn generate_embedding(&self, text: &str) -> Result<(Vec<f32>, EmbeddingUsage)>;
	/// Returns the embedding vectors plus usage for the whole batch.
	async fn generate_embeddings_batch(
		&self,
		texts: Vec<String>,
		input_type: InputType,
	) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)>;

	/// Get the vector dimension for this provider's model
	fn get_dimension(&self) -> usize;

	/// Validate if the model is supported (optional, defaults to true)
	fn is_model_supported(&self) -> bool {
		true
	}

	/// Identity of the loaded weights (HF commit sha) for in-process models.
	/// `None` for API providers, whose model versions are not observable.
	async fn model_revision(&self) -> Result<Option<String>> {
		Ok(None)
	}

	/// The model's own tokenizer for in-process models, so callers can count
	/// and split tokens exactly as the model does. `None` for API providers.
	#[cfg(any(feature = "huggingface", feature = "onnx"))]
	async fn tokenizer(&self) -> Result<Option<std::sync::Arc<tokenizers::Tokenizer>>> {
		Ok(None)
	}
}

/// Create an embedding provider from provider type and model
pub async fn create_embedding_provider_from_parts(
	provider: &EmbeddingProviderType,
	model: &str,
) -> Result<Box<dyn EmbeddingProvider>> {
	match provider {
		EmbeddingProviderType::FastEmbed => {
			#[cfg(feature = "fastembed")]
			{
				Ok(Box::new(FastEmbedProviderImpl::new(model)?))
			}
			#[cfg(not(feature = "fastembed"))]
			{
				Err(anyhow::anyhow!(
					"FastEmbed support is not compiled in. Please rebuild with --features fastembed"
				))
			}
		}
		EmbeddingProviderType::Jina => Ok(Box::new(JinaProviderImpl::new(model)?)),
		EmbeddingProviderType::Voyage => Ok(Box::new(VoyageProviderImpl::new(model)?)),
		EmbeddingProviderType::Google => Ok(Box::new(GoogleProviderImpl::new(model)?)),
		EmbeddingProviderType::OpenAI => Ok(Box::new(OpenAIProviderImpl::new(model)?)),
		EmbeddingProviderType::OpenRouter => Ok(Box::new(OpenRouterProviderImpl::new(model).await?)),
		EmbeddingProviderType::OctoHub => Ok(Box::new(OctoHubEmbeddingProvider::new(model).await?)),
		EmbeddingProviderType::Local => Ok(Box::new(LocalEmbeddingProvider::new(model).await?)),
		EmbeddingProviderType::HuggingFace => {
			#[cfg(feature = "huggingface")]
			{
				Ok(Box::new(HuggingFaceProviderImpl::new(model).await?))
			}
			#[cfg(not(feature = "huggingface"))]
			{
				Err(anyhow::anyhow!(
					"HuggingFace support is not compiled in. Please rebuild with --features huggingface"
				))
			}
		}
		EmbeddingProviderType::Onnx => Ok(Box::new(OnnxProviderImpl::new(model).await?)),
	}
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
