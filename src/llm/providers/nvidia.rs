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

//! NVIDIA NIM provider implementation.
//!
//! Uses NVIDIA's OpenAI-compatible endpoint at:
//! `https://integrate.api.nvidia.com/v1/chat/completions`
//!
//! Hosts 100+ models from various providers (Nemotron, Llama, DeepSeek, etc.).
//! Model IDs use namespace/model format (e.g., `nvidia/llama-3.1-nemotron-ultra-253b-v1`).
//!
//! Configuration:
//! - `NVIDIA_API_KEY`: Required API key
//! - `NVIDIA_API_URL`: Optional endpoint override

use crate::llm::providers::openai_compat::{chat_completion as openai_compat_chat_completion, OpenAiCompatConfig};
use crate::llm::settings::Settings;
use crate::llm::traits::AiProvider;
use crate::llm::types::{ChatCompletionParams, ProviderResponse};
use anyhow::Result;

/// NVIDIA NIM provider
#[derive(Debug, Clone)]
pub struct NvidiaProvider {
	settings: Settings,
}

impl Default for NvidiaProvider {
	fn default() -> Self {
		Self::new()
	}
}

impl NvidiaProvider {
	pub fn new() -> Self {
		Self::with_settings(Settings::default())
	}

	pub(crate) fn with_settings(settings: Settings) -> Self {
		Self { settings }
	}
}

pub(crate) const NVIDIA_API_KEY_ENV: &str = "NVIDIA_API_KEY";
const NVIDIA_API_URL_ENV: &str = "NVIDIA_API_URL";
const NVIDIA_API_URL: &str = "https://integrate.api.nvidia.com/v1/chat/completions";

#[async_trait::async_trait]
impl AiProvider for NvidiaProvider {
	fn name(&self) -> &str {
		"nvidia"
	}

	fn supports_model(&self, model: &str) -> bool {
		!model.is_empty()
	}

	fn get_api_key(&self) -> Result<String> {
		self.settings
			.non_blank(NVIDIA_API_KEY_ENV)
			.map_err(|_| crate::errors::missing_api_key("nvidia", NVIDIA_API_KEY_ENV).into())
	}

	fn supports_caching(&self, _model: &str) -> bool {
		false
	}

	fn supports_structured_output(&self, _model: &str) -> bool {
		true
	}

	/// NIM documents schema-guided decoding only through
	/// `nvext.guided_json` (structured-generation guide, Oct 2026), and its
	/// `response_format` json_schema path is undocumented and unmeasured.
	fn enforces_response_schema(&self, _model: &str) -> bool {
		false
	}

	fn get_model_pricing(&self, model: &str) -> Option<crate::llm::types::ModelPricing> {
		// NVIDIA NIM doesn't expose its own pricing — fall back to reference pricing
		// based on the underlying model (e.g., z-ai/glm-5.1 → glm-5.1 reference entry).
		crate::llm::reference_models::get_reference_pricing(model)
	}

	async fn chat_completion(&self, params: ChatCompletionParams) -> Result<ProviderResponse> {
		let api_key = super::shared::resolve_api_key(self, &params)?;
		let api_url = self.settings.url(NVIDIA_API_URL_ENV, NVIDIA_API_URL);
		let model = params.model.clone();

		let mut response = openai_compat_chat_completion(
			OpenAiCompatConfig {
				provider_name: "nvidia",
				usage_fallback_cost: None,
				use_response_cost: true,
				enforces_response_schema: false,
				supports_required_tool_choice: false,
				supports_parallel_tool_calls: true,
				cache_marker: None,
			},
			api_key,
			api_url,
			params,
		)
		.await?;

		// NVIDIA doesn't return cost in the response — derive it from reference pricing
		// so downstream consumers (CLI token display, cost tracking) see a value.
		if let Some(ref mut usage) = response.exchange.usage {
			if usage.cost.is_none() {
				usage.cost = crate::llm::reference_models::calculate_reference_cost(
					&model,
					usage.input_tokens,
					usage.cache_read_tokens,
					usage.billable_output_tokens(),
				);
			}
		}

		Ok(response)
	}
}

#[cfg(test)]
#[path = "nvidia_http_tests.rs"]
mod http_tests;
#[cfg(test)]
#[path = "nvidia_tests.rs"]
mod tests;
