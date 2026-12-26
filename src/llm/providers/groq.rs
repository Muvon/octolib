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

//! Groq provider implementation.
//!
//! Uses Groq's OpenAI-compatible endpoint at:
//! `https://api.groq.com/openai/v1/chat/completions`
//!
//! Hosts open-weight models (GPT-OSS, Qwen) on custom LPU hardware.
//! Cached input pricing is offered for the GPT-OSS models.
//!
//! PRICING UPDATE: September 2026
//! Source: <https://console.groq.com/docs/models>
//!
//! Configuration:
//! - `GROQ_API_KEY`: Required API key
//! - `GROQ_API_URL`: Optional endpoint override

use crate::llm::providers::openai_compat::{chat_completion as openai_compat_chat_completion, OpenAiCompatConfig};
use crate::llm::settings::Settings;
use crate::llm::traits::AiProvider;
use crate::llm::types::{ChatCompletionParams, ProviderResponse};
use crate::llm::utils::PricingTuple;
use anyhow::Result;

/// Groq provider
#[derive(Debug, Clone)]
pub struct GroqProvider {
	settings: Settings,
}

impl Default for GroqProvider {
	fn default() -> Self {
		Self::new()
	}
}

impl GroqProvider {
	pub fn new() -> Self {
		Self::with_settings(Settings::default())
	}

	pub(crate) fn with_settings(settings: Settings) -> Self {
		Self { settings }
	}
}

pub(crate) const GROQ_API_KEY_ENV: &str = "GROQ_API_KEY";
const GROQ_API_URL_ENV: &str = "GROQ_API_URL";
const GROQ_API_URL: &str = "https://api.groq.com/openai/v1/chat/completions";

// Groq pricing (per 1M tokens in USD) - Dec 2026
// Source: https://console.groq.com/docs/models and the per-model pages under it (read 2026-12-05)
// Format: (model, input, output, cache_write, cache_read)
// cache_write priced at input rate (Groq does not bill a separate write fee)
pub(crate) const PRICING: &[PricingTuple] = &[
	// GPT-OSS — cached input per the per-model pages: 120b $0.17, 20b and safeguard-20b $0.09
	("openai/gpt-oss-120b", 0.33, 0.71, 0.33, 0.17),
	("openai/gpt-oss-20b", 0.17, 0.36, 0.17, 0.09),
	("openai/gpt-oss-safeguard-20b", 0.17, 0.36, 0.17, 0.09),
	// Qwen3.8-27B (Aug 2026) — multimodal; no cached-input discount published
	("qwen/qwen3.8-27b", 0.80, 4.00, 0.80, 0.80),
	// Minimax M2.7 (Oct 2026) — Enterprise-only on Groq, no Groq rate card;
	// reference-baseline prices, need confirmation once a Groq rate is published.
	("minimaxai/minimax-m2.7", 0.30, 1.20, 0.375, 0.06),
	// Muse Spark Open (Oct 2026) — limited preview on Groq, no Groq rate card;
	// reference-baseline prices, need confirmation once a Groq rate is published.
	("meta-models/muse-spark-open", 1.25, 4.25, 1.25, 0.15),
];

// Models with documented prompt-caching support on Groq.
// Source: https://console.groq.com/docs/prompt-caching
const CACHED_INPUT_MODELS: &[&str] = &[
	"openai/gpt-oss-120b",
	"openai/gpt-oss-20b",
	"openai/gpt-oss-safeguard-20b",
];

// Models whose `strict: true` json_schema "uses constrained decoding"; on the
// rest strict is unavailable and json_schema is best-effort.
// Source: https://console.groq.com/docs/structured-outputs (Oct 2026)
const STRICT_SCHEMA_MODELS: &[&str] = &[
	"openai/gpt-oss-20b",
	"openai/gpt-oss-120b",
	"qwen/qwen3.8-27b",
	"meta-models/muse-spark-open",
];

#[async_trait::async_trait]
impl AiProvider for GroqProvider {
	fn name(&self) -> &str {
		"groq"
	}

	fn supports_model(&self, model: &str) -> bool {
		!model.is_empty()
	}

	fn get_api_key(&self) -> Result<String> {
		self.settings
			.non_blank(GROQ_API_KEY_ENV)
			.map_err(|_| crate::errors::missing_api_key("groq", GROQ_API_KEY_ENV).into())
	}

	fn supports_caching(&self, model: &str) -> bool {
		let lower = model.to_ascii_lowercase();
		CACHED_INPUT_MODELS
			.iter()
			.any(|m| lower.contains(&m.to_ascii_lowercase()))
	}

	fn supports_structured_output(&self, _model: &str) -> bool {
		true
	}

	fn enforces_response_schema(&self, model: &str) -> bool {
		let lower = model.to_ascii_lowercase();
		STRICT_SCHEMA_MODELS.iter().any(|m| lower.contains(m))
	}

	fn get_model_pricing(&self, model: &str) -> Option<crate::llm::types::ModelPricing> {
		// Try Groq-specific pricing first
		if let Some((input, output, cache_write, cache_read)) = crate::llm::utils::get_model_pricing(model, PRICING) {
			return Some(crate::llm::types::ModelPricing::new(
				input,
				output,
				cache_write,
				cache_read,
			));
		}
		crate::llm::reference_models::get_reference_pricing(model)
	}

	async fn chat_completion(&self, params: ChatCompletionParams) -> Result<ProviderResponse> {
		let api_key = super::shared::resolve_api_key(self, &params)?;
		let api_url = self.settings.url(GROQ_API_URL_ENV, GROQ_API_URL);
		let model = params.model.clone();

		let mut response = openai_compat_chat_completion(
			OpenAiCompatConfig {
				provider_name: "groq",
				usage_fallback_cost: None,
				use_response_cost: true,
				enforces_response_schema: self.enforces_response_schema(&model),
				supports_required_tool_choice: false,
				supports_parallel_tool_calls: true,
				cache_marker: None,
			},
			api_key,
			api_url,
			params,
		)
		.await?;

		// Derive cost from pricing if not returned in the response
		if let Some(ref mut usage) = response.exchange.usage {
			if usage.cost.is_none() {
				if let Some(pricing) = self.get_model_pricing(&model) {
					usage.cost = Some(pricing.calculate_cost(
						usage.input_tokens,
						usage.cache_write_tokens,
						usage.cache_read_tokens,
						usage.billable_output_tokens(),
					));
				}
			}
		}

		Ok(response)
	}
}

#[cfg(test)]
#[path = "groq_tests.rs"]
mod tests;
