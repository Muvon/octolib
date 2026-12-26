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

//! Featherless provider implementation.
//!
//! Uses Featherless's OpenAI-compatible endpoint at:
//! `https://api.featherless.ai/v1/chat/completions`
//!
//! Featherless is a serverless inference platform exposing a large catalogue of
//! open-weight models (Qwen, Llama, Mistral, DeepSeek, RWKV, QRWKV) using
//! HuggingFace-style namespaced model IDs (e.g. `Qwen/Qwen2.5-7B-Instruct`).
//!
//! Feather Chat is subscription-based. Feather Developer uses prepaid credits
//! and charges successful requests from published per-model token rates.
//!
//! Source: <https://featherless.ai/docs/api-overview-and-common-options>
//!
//! Configuration:
//! - `FEATHERLESS_API_KEY`: Required API key
//! - `FEATHERLESS_API_URL`: Optional endpoint override

use crate::llm::providers::openai_compat::{chat_completion as openai_compat_chat_completion, OpenAiCompatConfig};
use crate::llm::settings::Settings;
use crate::llm::traits::AiProvider;
use crate::llm::types::{ChatCompletionParams, ProviderResponse};
use crate::llm::utils::{get_model_pricing, PricingTuple};
use anyhow::Result;

/// Featherless provider
#[derive(Debug, Clone)]
pub struct FeatherlessProvider {
	settings: Settings,
}

impl Default for FeatherlessProvider {
	fn default() -> Self {
		Self::new()
	}
}

impl FeatherlessProvider {
	pub fn new() -> Self {
		Self::with_settings(Settings::default())
	}

	pub(crate) fn with_settings(settings: Settings) -> Self {
		Self { settings }
	}
}

pub(crate) const FEATHERLESS_API_KEY_ENV: &str = "FEATHERLESS_API_KEY";
const FEATHERLESS_API_URL_ENV: &str = "FEATHERLESS_API_URL";
const FEATHERLESS_API_URL: &str = "https://api.featherless.ai/v1/chat/completions";

/// Feather Developer request prices per 1M tokens, verified Sep 22, 2026
/// (rows added Oct 2, 2026 verified that day). Classes without a listed
/// cached rate use the input rate.
/// Format: (model ID pattern, input, output, cache write, cached input).
const PRICING: &[PricingTuple] = &[
	// Feather Developer /v1/models (2026-12-04); no cached rate listed.
	("RadixArk/DaisyRose-27B", 0.40, 3.00, 0.40, 0.40),
	("Amazon-FMR/Ergo", 1.00, 3.00, 1.00, 1.00),
	// /v1/models (2026-12-05) lists no cached rate for these rows.
	// /v1/models (2026-12-15); no cached rate listed.
	("deepseek-ai/DeepSeek-V4.1-Flash-1214", 0.10, 0.60, 0.10, 0.10),
	("deepseek-ai/DeepSeek-V4.1-Flash-1017", 0.225, 0.90, 0.225, 0.225),
	("deepseek-ai/DeepSeek-V4.1-Flash", 0.30, 1.20, 0.30, 0.03),
	("deepseek-ai/DeepSeek-V4-Flash-0731", 0.14, 0.28, 0.14, 0.03),
	("deepseek-ai/DeepSeek-V4-Flash", 0.14, 0.28, 0.14, 0.03),
	("deepseek-ai/DeepSeek-V4-Pro", 1.60, 3.20, 1.60, 0.20),
	("deepseek-ai/DeepSeek-V3.2", 0.264, 0.41, 0.264, 0.06),
	("zai-org/GLM-5.3-Flash", 0.15, 0.50, 0.15, 0.03),
	("zai-org/GLM-5.3", 1.40, 4.40, 1.40, 0.26),
	("zai-org/GLM-5.2", 1.40, 4.40, 1.40, 0.15),
	("zai-org/GLM-5.1", 1.30, 4.30, 1.30, 0.26),
	// Must follow every GLM-5.x row: lookup is a first-match substring scan.
	("zai-org/GLM-5", 0.95, 3.15, 0.95, 0.19),
	("zai-org/GLM-4.7-Flash", 0.0653, 0.40, 0.0653, 0.0131),
	("zai-org/GLM-4.7", 0.55, 2.20, 0.55, 0.11),
	// Kimi-K3.1-Pro: the pricing doc lists 3.00/15.00 while the model page still lists 2.00/10.00.
	("moonshotai/Kimi-K3.1-Pro", 2.00, 10.00, 2.00, 2.00),
	("moonshotai/Kimi-K3", 3.00, 15.00, 3.00, 0.30),
	("moonshotai/Kimi-K2.7-Code", 0.80, 3.40, 0.80, 0.154),
	("moonshotai/Kimi-K2.6", 0.80, 3.40, 0.80, 0.154),
	("moonshotai/Kimi-K2.5", 0.80, 3.40, 0.80, 0.154),
	("MiniMaxAI/MiniMax-M3.1-Flash", 0.15, 0.60, 0.15, 0.15),
	("MiniMaxAI/MiniMax-M3", 0.55, 2.20, 0.55, 0.06),
	("MiniMaxAI/MiniMax-M2.7", 0.30, 1.20, 0.30, 0.06),
	("Qwen/Qwen4-35B-A3B", 0.06, 0.36, 0.06, 0.06),
	("Qwen/Qwen3.8-2.4T-A95B", 1.00, 4.00, 1.00, 1.00),
	("Qwen/Qwen3.8-Flash-Next", 0.15, 0.50, 0.15, 0.03),
	("Qwen/Qwen3.8-27B", 0.40, 3.00, 0.40, 0.15),
	("Qwen/Qwen3.6-35B-A3B", 0.186, 1.11375, 0.186, 0.032),
	("Qwen/Qwen3.6-27B", 0.32, 2.70, 0.32, 0.064),
	("Qwen/Qwen3.5-397B-A17B", 0.55, 3.50, 0.55, 0.55),
	("Qwen/Qwen3-Coder-480B-A35B-Instruct", 0.38, 1.55, 0.38, 0.076),
	(
		"nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
		0.125,
		1.15,
		0.125,
		0.025,
	),
	("meta-models/Muse-Glimmer-30B", 0.30, 1.10, 0.30, 0.04),
	("stepfun-ai/Step-5-Preview", 1.00, 2.70, 1.00, 1.00),
	("stepfun-ai/Step-3.7-Flash", 0.20, 1.15, 0.20, 0.04),
	("XiaomiMiMo/MiMo-V2.5", 0.149, 0.493, 0.149, 0.028),
	("mistralai/Mistral-Medium-3.5-128B", 1.00, 4.00, 1.00, 0.20),
	("poolside/Laguna-S-2.1", 1.00, 4.00, 1.00, 0.20),
	("tencent/Hy4-flash", 0.078, 0.287, 0.078, 0.078),
	("tencent/Hy4", 0.0835, 2.51, 0.0835, 0.0835),
	("tencent/Hy3", 1.00, 4.00, 1.00, 1.00),
	// QAT builds carry a model-specific price above their class rate.
	("google/gemma-4-31B-it-qat-q4_0-unquantized", 0.48, 1.44, 0.48, 0.48),
	("google/gemma-4-26B-A4B-it-qat-q4_0-unquantized", 0.40, 0.80, 0.40, 0.40),
	(GEMMA_4_31B_PATTERN, 0.12, 0.36, 0.12, 0.10),
	(GEMMA_4_26B_PATTERN, 0.07, 0.34, 0.07, 0.05),
	("openai/gpt-oss-120b", 0.15, 0.60, 0.15, 0.02),
	("openai/gpt-oss-20b", 0.04, 0.15, 0.04, 0.04),
];

const GEMMA_4_31B_PATTERN: &str = "google/gemma-4-31B";
const GEMMA_4_26B_PATTERN: &str = "google/gemma-4-26B";

pub(crate) fn setup_models() -> impl Iterator<Item = &'static str> {
	// Class prices omit the build suffix required by the model ID.
	PRICING
		.iter()
		.map(|row| row.0)
		.filter(|model| !matches!(*model, GEMMA_4_31B_PATTERN | GEMMA_4_26B_PATTERN))
}

fn featherless_model_pricing(model: &str) -> Option<crate::llm::types::ModelPricing> {
	let (input, output, cache_write, cache_read) = get_model_pricing(model, PRICING)?;
	Some(crate::llm::types::ModelPricing::new(
		input,
		output,
		cache_write,
		cache_read,
	))
}

#[async_trait::async_trait]
impl AiProvider for FeatherlessProvider {
	fn name(&self) -> &str {
		"featherless"
	}

	fn supports_model(&self, model: &str) -> bool {
		!model.is_empty()
	}

	fn get_api_key(&self) -> Result<String> {
		self.settings
			.non_blank(FEATHERLESS_API_KEY_ENV)
			.map_err(|_| crate::errors::missing_api_key("featherless", FEATHERLESS_API_KEY_ENV).into())
	}

	fn supports_caching(&self, model: &str) -> bool {
		featherless_model_pricing(model)
			.map(|pricing| pricing.cache_read_price_per_1m < pricing.input_price_per_1m)
			.unwrap_or(false)
	}

	fn get_max_input_tokens(&self, model: &str) -> usize {
		// Context advertised by this host, not the maker's full window.
		match model.to_ascii_lowercase().as_str() {
			"radixark/daisyrose-27b" => 32_768,
			"minimaxai/minimax-m3.1-flash" | "qwen/qwen4-35b-a3b" => 1_048_576,
			"amazon-fmr/ergo"
			| "tencent/hy4"
			| "tencent/hy4-flash"
			| "moonshotai/kimi-k3.1-pro"
			| "stepfun-ai/step-5-preview"
			| "deepseek-ai/deepseek-v4.1-flash-1214" => 262_144,
			_ => {
				crate::llm::reference_models::get_reference_capabilities(model).map_or(262_144, |c| c.max_input_tokens)
			}
		}
	}

	fn supports_structured_output(&self, _model: &str) -> bool {
		true
	}

	/// Featherless documents no json_schema decoding guarantee (docs checked
	/// Oct 2026) and none was measured.
	fn enforces_response_schema(&self, _model: &str) -> bool {
		false
	}

	fn get_model_pricing(&self, model: &str) -> Option<crate::llm::types::ModelPricing> {
		featherless_model_pricing(model).or_else(|| crate::llm::reference_models::get_reference_pricing(model))
	}

	async fn chat_completion(&self, params: ChatCompletionParams) -> Result<ProviderResponse> {
		let api_key = super::shared::resolve_api_key(self, &params)?;
		let api_url = self.settings.url(FEATHERLESS_API_URL_ENV, FEATHERLESS_API_URL);
		let model = params.model.clone();

		let mut response = openai_compat_chat_completion(
			OpenAiCompatConfig {
				provider_name: "featherless",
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

		// Derive cost from Feather Developer pricing, with reference fallback.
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
#[path = "featherless_tests.rs"]
mod tests;
