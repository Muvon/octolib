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

//! Fireworks AI provider implementation.
//!
//! Uses the OpenAI-compatible endpoint at:
//! `https://api.fireworks.ai/inference/v1/chat/completions`
//!
//! Fireworks hosts a large catalog of open-weight and frontier models
//! (Kimi K2, DeepSeek V3/V4, GLM 4.x/5.x, Qwen 3, Llama 4, gpt-oss, etc.) using
//! `accounts/fireworks/models/<name>` model IDs. As an aggregator we accept any
//! non-empty model string. Current serverless headline models use Fireworks'
//! published route prices; other models retain shared reference estimates.
//!
//! Caching: Fireworks performs automatic prompt-prefix caching. Cached input
//! tokens are surfaced via `usage.prompt_tokens_details.cached_tokens` (already
//! parsed by the shared `openai_compat` layer) and billed at the cached rate
//! at the Fireworks route's cached rate when one is published.
//!
//! Source: <https://docs.fireworks.ai/api-reference/post-chatcompletions>
//!
//! Configuration:
//! - `FIREWORKS_API_KEY`: Required API key
//! - `FIREWORKS_API_URL`: Optional endpoint override

use crate::llm::providers::openai_compat::{chat_completion as openai_compat_chat_completion, OpenAiCompatConfig};
use crate::llm::settings::Settings;
use crate::llm::traits::AiProvider;
use crate::llm::types::{ChatCompletionParams, ProviderResponse};
use crate::llm::utils::{get_model_pricing, normalize_model_name, PricingTuple};
use anyhow::Result;

/// Fireworks AI provider
#[derive(Debug, Clone)]
pub struct FireworksProvider {
	settings: Settings,
}

impl Default for FireworksProvider {
	fn default() -> Self {
		Self::new()
	}
}

impl FireworksProvider {
	pub fn new() -> Self {
		Self::with_settings(Settings::default())
	}

	pub(crate) fn with_settings(settings: Settings) -> Self {
		Self { settings }
	}
}

pub(crate) const FIREWORKS_API_KEY_ENV: &str = "FIREWORKS_API_KEY";
const FIREWORKS_API_URL_ENV: &str = "FIREWORKS_API_URL";
const FIREWORKS_API_URL: &str = "https://api.fireworks.ai/inference/v1/chat/completions";

/// Fireworks Standard serverless prices per 1M tokens, verified Oct 2, 2026
/// (`muse-spark-open`, `minimax-m3p1-flash`: Nov 3, 2026); the mode and US
/// routes were re-checked Dec 15, 2026 against
/// <https://docs.fireworks.ai/serverless/pricing.md>.
/// Models whose page shows "Serverless Not supported" have no row: on-demand
/// deployments bill per GPU-hour. Router ids share their base model's prefix,
/// so they must precede it.
/// US routes are served from `https://us.api.fireworks.ai` (`FIREWORKS_API_URL`).
/// Fast, Ultra-fast and Flex are `accounts/fireworks/routers/<base>-<mode>` ids
/// (<https://docs.fireworks.ai/serverless/serverless-modes.md>). Spot ids are not
/// uniform: the Spot Serverless guide's "Use Spot" table lists
/// `accounts/fireworks/models/glm-5p3-spot` but
/// `accounts/fireworks/routers/kimi-k3-spot`,
/// `accounts/fireworks/routers/deepseek-v4p1-flash-spot` and
/// `accounts/fireworks/routers/deepseek-v4p1-flash-1017-spot`
/// (<https://docs.fireworks.ai/guides/spot-serverless.md>, checked Dec 15, 2026).
/// `service_tier: "spot"` on a base id is invisible here, so it keeps the
/// Standard rate.
/// Format: (model path pattern, input, output, cache write, cached input).
const PRICING: &[PricingTuple] = &[
	("qwen3p8-max", 2.00, 6.00, 2.00, 0.25),
	("deepseek-v4p1-flash-us-spot", 0.225, 0.90, 0.225, 0.0045),
	("deepseek-v4p1-flash-us", 0.45, 1.80, 0.45, 0.009),
	// 1214 snapshot (Dec 2026): half the 1017 rates on its model page
	// (https://app.fireworks.ai/models/fireworks/deepseek-v4p1-flash-1214, Dec 15, 2026).
	("deepseek-v4p1-flash-1214-ultrafast", 0.375, 1.50, 0.375, 0.0075),
	// Its US, Flex and Spot routes (pricing page, Dec 23, 2026). Flex has its own
	// rates: output bills as Standard and cached input is free.
	("deepseek-v4p1-flash-1214-us-spot", 0.09375, 0.375, 0.09375, 0.001875),
	("deepseek-v4p1-flash-1214-us", 0.1875, 0.75, 0.1875, 0.00375),
	("deepseek-v4p1-flash-1214-flex-spot", 0.0375, 0.30, 0.0375, 0.0),
	("deepseek-v4p1-flash-1214-flex", 0.075, 0.60, 0.075, 0.0),
	("deepseek-v4p1-flash-1214-spot", 0.075, 0.30, 0.075, 0.0015),
	("deepseek-v4p1-flash-1214", 0.15, 0.60, 0.15, 0.003),
	// 1017 snapshot (Oct 2026) and its own US, Ultra-fast, Flex and Spot routes:
	// each longer id precedes `deepseek-v4p1-flash-1017`, which precedes the
	// moving alias, because lookups are substring matches. The snapshot's
	// Standard rate card is unchanged; Spot and Flex are half of it.
	("deepseek-v4p1-flash-1017-us-spot", 0.225, 0.90, 0.225, 0.0045),
	("deepseek-v4p1-flash-1017-us", 0.45, 1.80, 0.45, 0.009),
	("deepseek-v4p1-flash-1017-ultrafast", 1.20, 4.80, 1.20, 0.024),
	("deepseek-v4p1-flash-1017-flex-spot", 0.075, 0.30, 0.075, 0.0015),
	("deepseek-v4p1-flash-1017-flex", 0.15, 0.60, 0.15, 0.003),
	("deepseek-v4p1-flash-1017-spot", 0.15, 0.60, 0.15, 0.003),
	("deepseek-v4p1-flash-1017", 0.30, 1.20, 0.30, 0.006),
	("deepseek-v4p1-flash-spot", 0.15, 0.60, 0.15, 0.003),
	("deepseek-v4p1-flash", 0.30, 1.20, 0.30, 0.006),
	// Kimi K3.1 Pro (Nov 2026) and its US and Ultra-fast routes: must precede
	// the kimi-k3 rows, since lookups are substring matches.
	("kimi-k3p1-pro-us-spot", 1.25, 6.25, 1.25, 0.125),
	("kimi-k3p1-pro-us", 2.50, 12.50, 2.50, 0.25),
	("kimi-k3p1-pro-ultrafast", 5.00, 25.00, 5.00, 0.50),
	("kimi-k3p1-pro-flex", 1.00, 5.00, 1.00, 0.10),
	("kimi-k3p1-pro-spot", 1.00, 5.00, 1.00, 0.10),
	("kimi-k3p1-pro", 2.00, 10.00, 2.00, 0.20),
	// Kimi K3.2 Flash (pricing page, Dec 31, 2026): must precede kimi-k3 too.
	("kimi-k3p2-flash-flex", 0.15, 0.60, 0.15, 0.003),
	("kimi-k3p2-flash-spot", 0.15, 0.60, 0.15, 0.003),
	("kimi-k3p2-flash", 0.30, 1.20, 0.30, 0.006),
	("kimi-k3-fast", 4.50, 22.50, 4.50, 0.45),
	("kimi-k3-us-spot", 2.25, 11.25, 2.25, 0.225),
	("kimi-k3-us", 4.50, 22.50, 4.50, 0.45),
	("kimi-k3-spot", 1.50, 7.50, 1.50, 0.15),
	("kimi-k3", 3.00, 15.00, 3.00, 0.30),
	// Precedes minimax-m3 because lookups are substring matches.
	("minimax-m3p1-flash-spot", 0.075, 0.30, 0.075, 0.0075),
	("minimax-m3p1-flash", 0.15, 0.60, 0.15, 0.015),
	("minimax-m3", 0.30, 1.20, 0.30, 0.06),
	("glm-5p4-spot", 0.70, 2.20, 0.70, 0.13),
	("glm-5p4", 1.40, 4.40, 1.40, 0.26),
	("glm-5p3-flash-us-spot", 0.1125, 0.375, 0.1125, 0.0225),
	("glm-5p3-flash-us", 0.225, 0.75, 0.225, 0.045),
	("glm-5p3-flash-flex-spot", 0.0375, 0.125, 0.0375, 0.0075),
	("glm-5p3-flash-flex", 0.075, 0.25, 0.075, 0.015),
	("glm-5p3-flash-spot", 0.075, 0.25, 0.075, 0.015),
	// Listed on models.dev only (Dec 23, 2026), not on the pricing page.
	("glm-5p3-flash-ultrafast", 0.375, 1.25, 0.375, 0.075),
	("glm-5p3-flash", 0.15, 0.50, 0.15, 0.03),
	("glm-5p3-fast", 2.10, 6.60, 2.10, 0.39),
	("glm-5p3-us-spot", 1.05, 3.30, 1.05, 0.195),
	("glm-5p3-us", 2.10, 6.60, 2.10, 0.39),
	("glm-5p3-flex-spot", 0.35, 1.10, 0.35, 0.065),
	("glm-5p3-flex", 0.70, 2.20, 0.70, 0.13),
	("glm-5p3-spot", 0.70, 2.20, 0.70, 0.13),
	("glm-5p3", 1.40, 4.40, 1.40, 0.26),
	("glm-5p2", 1.40, 4.40, 1.40, 0.14),
	("gpt-oss-120b", 0.15, 0.60, 0.15, 0.015),
	("nemotron-lightning-3p5-30b-a3b-spot", 0.025, 0.10, 0.025, 0.005),
	("nemotron-lightning-3p5-30b-a3b", 0.05, 0.20, 0.05, 0.01),
	("nemotron-3-ultra-nvfp4-spot", 0.30, 1.20, 0.30, 0.06),
	("nemotron-3-ultra-nvfp4", 0.60, 2.40, 0.60, 0.12),
	// Pricing page, Dec 31, 2026. The `models/` part keeps the row off the
	// `nvidia-nemotron-3p5-super-vl-*` ids, which are on-demand only and have no
	// token rate.
	("models/nemotron-3p5-super-vl", 0.20, 0.50, 0.20, 0.04),
	("muse-spark-open-ultrafast", 3.125, 10.625, 3.125, 0.375),
	("muse-spark-open-spot", 0.625, 2.125, 0.625, 0.075),
	("muse-spark-open", 1.25, 4.25, 1.25, 0.15),
	("ultramarine-1p5-flash", 0.30, 1.00, 0.30, 0.03),
	// Ultramarine 1 Flash US route (Nov 2026).
	("ultramarine-1-flash-us", 0.15, 0.50, 0.15, 0.03),
	("ultramarine-1-flash", 0.15, 0.50, 0.15, 0.03),
	// Router aliases that follow the current model of a family, at that model's
	// rate (models.dev, Dec 23, 2026). `deepseek-flash-latest` has a reference row.
	("kimi-latest", 2.00, 10.00, 2.00, 0.20),
	("kimi-fast-latest", 4.50, 22.50, 4.50, 0.45),
	("glm-latest", 1.40, 4.40, 1.40, 0.26),
	("glm-fast-latest", 2.10, 6.60, 2.10, 0.39),
	("glm-flash-latest", 0.15, 0.50, 0.15, 0.03),
	("minimax-latest", 0.30, 1.20, 0.30, 0.06),
	("qwen-max-latest", 2.00, 6.00, 2.00, 0.25),
	("hy4p1-flash", 0.07, 0.281, 0.07, 0.003),
	// Spot only: the Standard rate of these models is their reference row.
	("ember-1-spot", 1.50, 7.50, 1.50, 0.15),
	("hy4-flash-spot", 0.035, 0.1405, 0.035, 0.0015),
	("inkling-2-mini-spot", 0.075, 0.25, 0.075, 0.0075),
	("qwen4-max-spot", 0.75, 2.25, 0.75, 0.0375),
];

/// Fireworks writes the dot of a version as `p` (`glm-5p4`); the reference table
/// needs the dot to tell GLM-5.4 from GLM-5.
fn dotted_version(model: &str) -> String {
	let bytes = model.as_bytes();
	model
		.char_indices()
		.map(|(i, c)| {
			let between_digits =
				i > 0 && bytes[i - 1].is_ascii_digit() && bytes.get(i + 1).is_some_and(u8::is_ascii_digit);
			if c == 'p' && between_digits {
				'.'
			} else {
				c
			}
		})
		.collect()
}

fn fireworks_model_pricing(model: &str) -> Option<crate::llm::types::ModelPricing> {
	let (input, output, cache_write, cache_read) = get_model_pricing(model, PRICING)?;
	Some(crate::llm::types::ModelPricing::new(
		input,
		output,
		cache_write,
		cache_read,
	))
}

#[async_trait::async_trait]
impl AiProvider for FireworksProvider {
	fn name(&self) -> &str {
		"fireworks"
	}

	fn supports_model(&self, model: &str) -> bool {
		!model.is_empty()
	}

	fn get_api_key(&self) -> Result<String> {
		self.settings
			.non_blank(FIREWORKS_API_KEY_ENV)
			.map_err(|_| crate::errors::missing_api_key("fireworks", FIREWORKS_API_KEY_ENV).into())
	}

	fn supports_caching(&self, _model: &str) -> bool {
		// Fireworks performs automatic prompt-prefix caching across hosted
		// text/vision LLMs and reports `cached_tokens` in usage.
		true
	}

	/// The reference row, which matches "Supporting image input" on the model pages
	/// (fireworks.ai/models, 29 read Dec 31, 2026) for every model but MiniMax
	/// M3: Fireworks serves that one without images.
	fn supports_vision(&self, model: &str) -> bool {
		let model = dotted_version(&normalize_model_name(model));
		let is_minimax_m3 = model.contains("minimax-m3") && !model.contains("minimax-m3.");
		!is_minimax_m3
			&& crate::llm::reference_models::get_reference_capabilities(&model)
				.is_some_and(|capabilities| capabilities.vision)
	}

	fn supports_structured_output(&self, _model: &str) -> bool {
		// Fireworks supports `response_format` (json_object / json_schema /
		// grammar) on the chat completions endpoint for all served models.
		true
	}

	fn get_max_input_tokens(&self, model: &str) -> usize {
		let normalized = normalize_model_name(model);
		if normalized.contains("qwen3p8-2p4t-a95b")
			|| normalized.contains("kimi-k2p7-code")
			|| normalized.contains("kimi-k2p6")
			|| normalized.contains("nemotron-lightning-3p5-30b-a3b")
			|| normalized.contains("nemotron-3-ultra-nvfp4")
		{
			262_144
		} else if normalized.contains("gpt-oss-120b") || normalized.contains("muse-glimmer-30b") {
			131_072
		} else if normalized.contains("kimi-k3")
			|| normalized.contains("glm-5p4")
			|| normalized.contains("glm-5p3")
			|| normalized.contains("glm-5p2")
			|| normalized.contains("deepseek-v4")
			|| normalized.contains("inkling")
			|| normalized.contains("muse-spark-open")
			|| normalized.contains("minimax-m3p1-flash")
			|| normalized.contains("ultramarine-1")
			|| normalized.contains("nemotron-3p5-super-vl")
			|| normalized.contains("qwen4-max")
		{
			1_040_000
		} else if normalized.contains("hy4p1-flash") {
			524_288
		} else if normalized.contains("minimax-m3") {
			512_000
		} else {
			crate::llm::reference_models::get_reference_capabilities(model)
				.map(|caps| caps.max_input_tokens)
				.unwrap_or(262_144)
		}
	}

	/// json_schema mode "enforces the schema during generation", with no
	/// per-model exceptions listed
	/// (docs.fireworks.ai/structured-responses/structured-response-formatting,
	/// Oct 2026).
	fn enforces_response_schema(&self, _model: &str) -> bool {
		true
	}

	fn get_model_pricing(&self, model: &str) -> Option<crate::llm::types::ModelPricing> {
		fireworks_model_pricing(model).or_else(|| crate::llm::reference_models::get_reference_pricing(model))
	}

	async fn chat_completion(&self, params: ChatCompletionParams) -> Result<ProviderResponse> {
		let api_key = super::shared::resolve_api_key(self, &params)?;
		let api_url = self.settings.url(FIREWORKS_API_URL_ENV, FIREWORKS_API_URL);
		let model = params.model.clone();

		let mut response = openai_compat_chat_completion(
			OpenAiCompatConfig {
				provider_name: "fireworks",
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

		// Derive cost from Fireworks route pricing, with reference fallback for
		// unlisted models. Fireworks does not return cost in the response.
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
#[path = "fireworks_tests.rs"]
mod tests;
