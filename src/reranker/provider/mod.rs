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

//! Reranker providers module

use anyhow::{Context, Result};
use reqwest::Client;
use std::sync::LazyLock;
use std::time::Duration;

use super::types::{RerankProviderType, RerankResponse};

// Shared HTTP client with connection pooling for optimal performance
static HTTP_CLIENT: LazyLock<Client> = LazyLock::new(|| {
	Client::builder()
		.pool_max_idle_per_host(10)
		.pool_idle_timeout(Duration::from_secs(30))
		.timeout(Duration::from_secs(120))
		.connect_timeout(Duration::from_secs(10))
		.build()
		.expect("Failed to create HTTP client")
});

pub mod cohere;
pub mod jina;
pub mod local;
pub mod mixedbread;
pub mod voyage;

#[cfg(feature = "fastembed")]
pub mod fastembed;

#[cfg(feature = "huggingface")]
pub mod huggingface;

pub use cohere::CohereProvider;
pub use jina::JinaProvider;
pub use local::LocalRerankerProvider;
pub use mixedbread::MixedbreadProvider;
pub use voyage::{VoyageProvider, VoyageProviderImpl};

#[cfg(feature = "fastembed")]
pub use self::fastembed::FastEmbedProvider;

#[cfg(feature = "huggingface")]
pub use self::huggingface::HuggingFaceReranker;

/// Read an optional API key from the environment, treating blank values as unset.
pub(super) fn optional_api_key(var: &str) -> Option<String> {
	std::env::var(var).ok().filter(|key| !key.trim().is_empty())
}

/// Read a required API key from the environment, treating blank values as unset.
pub(super) fn require_api_key(var: &str) -> Result<String> {
	optional_api_key(var).with_context(|| format!("{var} environment variable not set"))
}

/// The document a result at `index` scored, or an error when the reply names
/// an index outside the documents that were sent.
///
/// Every remote provider maps results back by index, so a result outside the
/// input cannot name a document the caller passed. An echoed document does
/// not make such an index valid.
pub(super) fn scored_document(
	provider: &str,
	documents: &[String],
	index: usize,
	echoed: Option<String>,
) -> Result<String> {
	let Some(sent) = documents.get(index) else {
		anyhow::bail!(
			"{provider} result index {index} is outside the {} documents sent",
			documents.len()
		);
	};
	Ok(echoed.unwrap_or_else(|| sent.clone()))
}

/// Trait for reranker providers
#[async_trait::async_trait]
pub trait RerankProvider: Send + Sync {
	/// Rerank documents based on query relevance
	async fn rerank(
		&self,
		query: &str,
		documents: Vec<String>,
		top_k: Option<usize>,
		truncation: bool,
	) -> Result<RerankResponse>;

	/// Validate if the model is supported
	fn is_model_supported(&self) -> bool {
		true
	}
}

/// Create a reranker provider from provider type and model
pub async fn create_rerank_provider_from_parts(
	provider: &RerankProviderType,
	model: &str,
) -> Result<Box<dyn RerankProvider>> {
	match provider {
		RerankProviderType::Voyage => Ok(Box::new(VoyageProviderImpl::new(model)?)),
		RerankProviderType::Cohere => Ok(Box::new(CohereProvider::new(model)?)),
		RerankProviderType::Jina => Ok(Box::new(JinaProvider::new(model)?)),
		RerankProviderType::MixedBread => Ok(Box::new(MixedbreadProvider::new(model)?)),
		RerankProviderType::Local => Ok(Box::new(LocalRerankerProvider::new(model)?)),
		#[cfg(feature = "fastembed")]
		RerankProviderType::FastEmbed => Ok(Box::new(FastEmbedProvider::new(model)?)),
		#[cfg(feature = "huggingface")]
		RerankProviderType::HuggingFace => Ok(Box::new(HuggingFaceReranker::new(model)?)),
	}
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
