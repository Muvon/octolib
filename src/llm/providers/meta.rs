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

//! Meta Model API provider implementation.
//!
//! Uses Meta's OpenAI-compatible endpoint at:
//! `https://api.meta.ai/v1/chat/completions`
//!
//! Serves Muse Wonder, Muse Ember and the Muse Spark family (`muse-spark-1.3`,
//! `1.2`, `1.1` plus the discounted `-contributor` variants) — multimodal
//! reasoning models with a 1,048,576-token context window. The old
//! `api.llama.com` Llama API preview was sunset on 2026-07-06 and is not used.
//!
//! PRICING UPDATE: November 2026
//! Source: <https://dev.meta.ai/docs/pricing-rate-limits>
//!
//! Configuration:
//! - `META_API_KEY` (or `MODEL_API_KEY`, the documented SDK variable): Required API key
//! - `META_API_URL`: Optional endpoint override

use crate::llm::providers::openai_compat::{chat_completion as openai_compat_chat_completion, OpenAiCompatConfig};
use crate::llm::settings::Settings;
use crate::llm::traits::AiProvider;
use crate::llm::types::{ChatCompletionParams, ModelPricing, ProviderResponse};
use crate::llm::utils::{is_model_in_pricing_table, normalize_model_name, PricingTuple};
use anyhow::Result;

/// Meta Model API provider
#[derive(Debug, Clone)]
pub struct MetaProvider {
	settings: Settings,
}

impl Default for MetaProvider {
	fn default() -> Self {
		Self::new()
	}
}

impl MetaProvider {
	pub fn new() -> Self {
		Self::with_settings(Settings::default())
	}

	pub(crate) fn with_settings(settings: Settings) -> Self {
		Self { settings }
	}
}

pub(crate) const META_API_KEY_ENV: &str = "META_API_KEY";
const MODEL_API_KEY_ENV: &str = "MODEL_API_KEY";
const META_API_URL_ENV: &str = "META_API_URL";
const META_API_URL: &str = "https://api.meta.ai/v1/chat/completions";

// Meta Model API pricing (per 1M tokens in USD) - Nov 2026
// Source: https://dev.meta.ai/docs/pricing-rate-limits
// Format: (model, input, output, cache_write, cache_read)
// Prompt caching is implicit: writes bill at the input rate, hits at the
// discounted cached-input rate. The -contributor variants trade lower rates
// for permission to train on prompts/completions. Contributor patterns must
// stay before their base versions because matching is substring-based.
pub(crate) const PRICING: &[PricingTuple] = &[
	("muse-wonder-1.0", 4.00, 20.00, 4.00, 0.20),
	// Flat at every context length: Muse Ember 1.1 has no long-context rates
	// (https://dev.meta.ai/docs/pricing-rate-limits, verified Dec 9, 2026).
	("muse-ember-1.1", 0.07, 0.35, 0.07, 0.002),
	// Base tier, prompts up to 200K tokens; see MUSE_EMBER_LONG_CONTEXT_*.
	("muse-ember-1.0", 0.10, 0.50, 0.10, 0.004),
	// Free OpenCode Contributor route: deprecated as of 2026-10-17; removed
	// from OpenCode Zen on/around 2026-10-16/17. Source: models.dev
	// status: deprecated; anomalyco/opencode#56301 merged 2026-10-17. These ids
	// are no longer served by the OpenCode free catalogs.
	("muse-spark-1.3-contributor-free", 0.0, 0.0, 0.0, 0.0),
	// Deprecated as of 2026-10-17; OpenCode free route removed on/around
	// 2026-10-16/17 (models.dev status: deprecated; anomalyco/opencode#56301,
	// merged 2026-10-17); absent from the OpenCode free catalogs.
	("muse-spark-1-3-contributor-free", 0.0, 0.0, 0.0, 0.0),
	// Deprecated as of 2026-10-17; OpenCode free route removed on/around
	// 2026-10-16/17 (models.dev status: deprecated; anomalyco/opencode#56301,
	// merged 2026-10-17); absent from the OpenCode free catalogs.
	("muse-spark-1.2-contributor-free", 0.0, 0.0, 0.0, 0.0),
	// Deprecated as of 2026-10-17; OpenCode free route removed on/around
	// 2026-10-16/17 (models.dev status: deprecated; anomalyco/opencode#56301,
	// merged 2026-10-17); absent from the OpenCode free catalogs.
	("muse-spark-1-2-contributor-free", 0.0, 0.0, 0.0, 0.0),
	// PAID Contributor tier (1.3): NOT deprecated; no announced sunset date.
	// Source: https://dev.meta.ai/docs/muse-spark.md (verified 2026-12-13).
	("muse-spark-1.3-contributor", 0.10, 0.20, 0.10, 0.002),
	// PAID Contributor tier (1.2): NOT deprecated; no announced sunset date.
	// Source: https://dev.meta.ai/docs/muse-spark.md (verified 2026-12-13).
	("muse-spark-1.2-contributor", 0.10, 0.20, 0.10, 0.002),
	// Standard tier (1.1 / 1.2 / 1.3 share the same rates)
	("muse-spark-1.3", 1.25, 4.25, 1.25, 0.15),
	("muse-spark-1.2", 1.25, 4.25, 1.25, 0.15),
	("muse-spark-1.1", 1.25, 4.25, 1.25, 0.15),
];

/// Context window shared by Muse Wonder, Muse Ember and every Muse Spark version.
const MAX_INPUT_TOKENS: usize = 1_048_576;

/// Every Muse Ember id, versioned or not: the unversioned `muse-ember` is the
/// name OpenRouter uses for Muse Ember 1.0 (reference_models.rs maps it there),
/// so it carries the same long-context tier as 1.0.
const MUSE_EMBER_PATTERN: &str = "muse-ember";
/// Muse Ember 1.0's long-context tier (pricing page above): a request whose
/// input, cached tokens included, passes 200K tokens pays 3x every rate, and the
/// higher rate applies to the whole request, not only the tokens past 200K.
/// Muse Ember 1.1 has no long-context rates, so it is the one Muse Ember id the
/// multiplier does not reach (pricing page, verified Dec 9, 2026).
const MUSE_EMBER_FLAT_PATTERN: &str = "muse-ember-1.1";
const MUSE_EMBER_LONG_CONTEXT_THRESHOLD: u64 = 200_000;
const MUSE_EMBER_LONG_CONTEXT_MULTIPLIER: f64 = 3.0;

/// Cost of one request at the table rates, including Muse Ember's long-context tier.
fn request_cost(
	model: &str,
	pricing: &ModelPricing,
	input_tokens: u64,
	cache_write_tokens: u64,
	cache_read_tokens: u64,
	output_tokens: u64,
) -> f64 {
	let cost = pricing.calculate_cost(input_tokens, cache_write_tokens, cache_read_tokens, output_tokens);
	let prompt_tokens = input_tokens + cache_write_tokens + cache_read_tokens;
	let normalized = normalize_model_name(model);
	if normalized.contains(MUSE_EMBER_PATTERN)
		&& !normalized.contains(MUSE_EMBER_FLAT_PATTERN)
		&& prompt_tokens > MUSE_EMBER_LONG_CONTEXT_THRESHOLD
	{
		cost * MUSE_EMBER_LONG_CONTEXT_MULTIPLIER
	} else {
		cost
	}
}

#[async_trait::async_trait]
impl AiProvider for MetaProvider {
	fn name(&self) -> &str {
		"meta"
	}

	/// Closed first-party catalog: only priced Model API models are accepted.
	fn supports_model(&self, model: &str) -> bool {
		is_model_in_pricing_table(model, PRICING)
	}

	fn get_api_key(&self) -> Result<String> {
		self.settings
			.non_blank(META_API_KEY_ENV)
			.or_else(|_| self.settings.non_blank(MODEL_API_KEY_ENV))
			.map_err(|_| {
				anyhow::anyhow!(
					"Meta Model API key not found in environment variables: {} or {}",
					META_API_KEY_ENV,
					MODEL_API_KEY_ENV
				)
			})
	}

	/// Prompt caching is implicit on Model API; hits report `cached_tokens`.
	fn supports_caching(&self, _model: &str) -> bool {
		true
	}

	/// Text, image, video, audio and PDF input on Muse Wonder, Muse Ember and Muse Spark.
	fn supports_vision(&self, _model: &str) -> bool {
		true
	}

	fn supports_video(&self, _model: &str) -> bool {
		true
	}

	/// `response_format: json_schema` constrains decoding server-side, so
	/// responses are schema-enforced natively.
	fn supports_structured_output(&self, _model: &str) -> bool {
		true
	}

	fn enforces_response_schema(&self, _model: &str) -> bool {
		true
	}

	/// Only `tool_choice: "auto"` is accepted; none/required/named return 400.
	fn supports_required_tool_choice(&self, _model: &str) -> bool {
		false
	}

	fn get_max_input_tokens(&self, _model: &str) -> usize {
		MAX_INPUT_TOKENS
	}

	fn get_model_pricing(&self, model: &str) -> Option<ModelPricing> {
		crate::llm::utils::get_model_pricing(model, PRICING)
			.map(|(input, output, cache_write, cache_read)| ModelPricing::new(input, output, cache_write, cache_read))
	}

	async fn chat_completion(&self, params: ChatCompletionParams) -> Result<ProviderResponse> {
		let api_key = super::shared::resolve_api_key(self, &params)?;
		let api_url = self.settings.url(META_API_URL_ENV, META_API_URL);
		let model = params.model.clone();

		let mut response = openai_compat_chat_completion(
			OpenAiCompatConfig {
				provider_name: "meta",
				usage_fallback_cost: None,
				use_response_cost: true,
				enforces_response_schema: true,
				supports_required_tool_choice: false,
				supports_parallel_tool_calls: true,
				cache_marker: None,
			},
			api_key,
			api_url,
			params,
		)
		.await?;

		// Meta reports token counts but no cost in the response — derive it
		// from the local pricing table so downstream cost tracking sees a value.
		if let Some(ref mut usage) = response.exchange.usage {
			if usage.cost.is_none() {
				if let Some(pricing) = self.get_model_pricing(&model) {
					usage.cost = Some(request_cost(
						&model,
						&pricing,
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
#[path = "meta_tests.rs"]
mod tests;
