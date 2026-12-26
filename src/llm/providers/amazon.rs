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

//! Amazon Bedrock provider implementation
//!
//! Authentication: Uses Amazon Bedrock API keys (long-term credentials).
//!
//! **How to get a Bedrock API key:**
//! 1. AWS Console → IAM → Users → Select/Create user
//! 2. Security credentials → Create service-specific credential
//! 3. Select "Amazon Bedrock" as the service
//! 4. Copy the generated API key (format: bedrock-region-account:secret)
//! 5. Set environment variable: export AWS_BEARER_TOKEN_BEDROCK="your-api-key"
//!
//! **Note:** These are NOT regular AWS access keys. They are Bedrock-specific API keys
//! that work with the OpenAI-compatible endpoint without requiring AWS SigV4 signing.
//!
//! Alternative: You can implement AWS SigV4 signing, but API keys are simpler for most use cases.

use crate::llm::providers::openai_compat::{chat_completion as openai_compat_chat_completion, OpenAiCompatConfig};
use crate::llm::settings::Settings;
use crate::llm::traits::AiProvider;
use crate::llm::types::{ChatCompletionParams, ModelPricing, ProviderResponse, TokenUsage};
use crate::llm::utils::{get_model_pricing, normalize_model_name, PricingTuple};
use anyhow::Result;

/// Amazon Bedrock provider
#[derive(Debug, Clone)]
pub struct AmazonBedrockProvider {
	settings: Settings,
}

impl Default for AmazonBedrockProvider {
	fn default() -> Self {
		Self::new()
	}
}

impl AmazonBedrockProvider {
	pub fn new() -> Self {
		Self::with_settings(Settings::default())
	}

	pub(crate) fn with_settings(settings: Settings) -> Self {
		Self { settings }
	}
}

pub(crate) const AWS_BEARER_TOKEN_BEDROCK_ENV: &str = "AWS_BEARER_TOKEN_BEDROCK";
pub(crate) const AWS_BEDROCK_REGION_ENV: &str = "AWS_BEDROCK_REGION";
const AWS_BEDROCK_API_URL_ENV: &str = "AWS_BEDROCK_API_URL";

/// Bedrock on-demand Standard rates (us-east-1, per 1M tokens) for hosted
/// open-weight and partner models whose Bedrock price differs from the
/// maker's. Patterns keep Bedrock's `vendor.` prefix and match raw (no
/// sanitizing), so `deepseek.v3.2` never catches DeepSeek's own
/// `deepseek-v3.2`. Source: AWS Price List API, AmazonBedrock offer published
/// 2026-09-30; GLM 5.3 and the Qwen3 Next rate from aws.amazon.com/bedrock/pricing
/// (verified 2026-10-20). `global.` cross-region IDs bill below in-region IDs and must
/// precede them. Models without prompt caching bill cache columns at input.
/// Format: (model, input, output, cache_write, cache_read)
const PRICING: &[PricingTuple] = &[
	// AWS model-card-amazon-ergo-1-0 (2026-12-04): cross-region only.
	("global.amazon.ergo-1.0", 1.00, 3.00, 1.25, 0.03),
	("us.amazon.ergo-1.0", 1.10, 3.30, 1.375, 0.033),
	// Kimi K3.1 Pro Highspeed: Bedrock model card (2026-12-05), ID `moonshotai.kimi-k3.1`;
	// cache write is the 30-minute rate. Must precede the kimi-k3 rows, which it contains.
	("global.moonshotai.kimi-k3.1", 4.00, 20.00, 5.00, 0.20),
	("moonshotai.kimi-k3.1", 4.40, 22.00, 5.50, 0.22),
	("global.moonshotai.kimi-k3", 3.00, 15.00, 3.75, 0.30),
	("moonshotai.kimi-k3", 3.30, 16.50, 4.125, 0.33),
	("global.xai.grok-4.7", 2.00, 6.00, 2.00, 0.50),
	("xai.grok-4.7", 2.20, 6.60, 2.20, 0.55),
	("global.xai.grok-4.6", 2.00, 6.00, 2.00, 0.50),
	("xai.grok-4.6", 2.20, 6.60, 2.20, 0.55),
	(QWEN3_235B_PATTERN, 0.22, 0.88, 0.22, 0.22),
	(QWEN3_32B_PATTERN, 0.15, 0.60, 0.15, 0.15),
	(QWEN3_CODER_PATTERN, 0.45, 1.80, 0.45, 0.45),
	("qwen.qwen3-coder-next", 0.50, 1.20, 0.50, 0.50),
	(QWEN3_NEXT_PATTERN, 0.15, 1.20, 0.15, 0.15),
	(GPT_OSS_120B_PATTERN, 0.15, 0.60, 0.15, 0.15),
	(GPT_OSS_20B_PATTERN, 0.07, 0.30, 0.07, 0.07),
	("deepseek.v3.2", 0.62, 1.85, 0.62, 0.62),
	// DeepSeek V3.1: `deepseek.v3.1` on the Mantle endpoint, `deepseek.v3-v1:0`
	// on bedrock-runtime.
	("deepseek.v3.1", 0.58, 1.68, 0.58, 0.58),
	(DEEPSEEK_V3_PATTERN, 0.58, 1.68, 0.58, 0.58),
	(DEEPSEEK_R1_PATTERN, 1.35, 5.40, 1.35, 1.35),
	// GLM 5.3: cache write is the 30-minute rate; the bare row carries the US CRIS rate.
	("global.zai.glm-5.3", 1.68, 5.28, 2.10, 0.312),
	("zai.glm-5.3", 1.848, 5.808, 2.31, 0.3432),
	// GLM 5.4 model card (2026-12-23): cross-region only, same columns as GLM 5.3.
	("global.zai.glm-5.4", 1.40, 4.40, 1.75, 0.26),
	("zai.glm-5.4", 1.54, 4.84, 1.925, 0.286),
	("zai.glm-4.7-flash", 0.07, 0.40, 0.07, 0.07),
	("minimax.minimax-m2.1", 0.30, 1.20, 0.30, 0.30),
	("google.gemma-4-31b", 0.14, 0.40, 0.14, 0.14),
	("google.gemma-4-26b-a4b", 0.13, 0.40, 0.13, 0.13),
	("google.gemma-4-e2b", 0.04, 0.08, 0.04, 0.04),
	// Gemma 3 on-demand US East/West rates (aws.amazon.com/bedrock/pricing, 2026-12-05);
	// no prompt caching. They differ from the maker's reference rows.
	("google.gemma-3-27b-it", 0.23, 0.38, 0.23, 0.23),
	("google.gemma-3-12b-it", 0.09, 0.29, 0.09, 0.09),
	("google.gemma-3-4b-it", 0.04, 0.08, 0.04, 0.04),
];

/// Bedrock bills Claude (from 4.5 on) and GPT 10% above the maker's rate on every id
/// that is not `global.`: in-region ids and the `us.`, `eu.`, `jp.`, ... profiles.
/// Sources: <https://platform.claude.com/docs/en/about-claude/pricing> ("Regional and
/// multi-region endpoints include a 10 percent premium over global endpoints") and the
/// Bedrock GPT-6.3 Astra model card, both checked 2026-12-23.
const REGIONAL_PREMIUM: f64 = 1.1;
/// Claude releases older than the premium.
const CLAUDE_WITHOUT_PREMIUM: &[&str] = &[
	"claude-3",
	"claude-opus-4-1",
	"claude-opus-4-2025",
	"claude-sonnet-4-2025",
];

/// What Bedrock bills for `model` relative to the maker's reference rate.
fn regional_rate(model: &str) -> f64 {
	let id = normalize_model_name(model);
	let claude = id.contains("anthropic.claude") && !CLAUDE_WITHOUT_PREMIUM.iter().any(|old| id.contains(old));
	let gpt = id.contains("openai.gpt-") && !id.contains("openai.gpt-oss");
	if (claude || gpt) && !id.contains("global.") {
		REGIONAL_PREMIUM
	} else {
		1.0
	}
}

fn calculate_usage_cost(model: &str, usage: &TokenUsage) -> Option<f64> {
	if let Some((input, output, cache_write, cache_read)) = get_model_pricing(model, PRICING) {
		return Some(
			ModelPricing::new(input, output, cache_write, cache_read).calculate_cost(
				usage.input_tokens,
				usage.cache_write_tokens,
				usage.cache_read_tokens,
				usage.billable_output_tokens(),
			),
		);
	}
	crate::llm::reference_models::calculate_reference_cost_with_cache(
		model,
		usage.input_tokens,
		usage.cache_write_tokens,
		usage.cache_read_tokens,
		usage.billable_output_tokens(),
	)
	.map(|cost| cost * regional_rate(model))
}

const QWEN3_235B_PATTERN: &str = "qwen.qwen3-235b-a22b-2507";
const QWEN3_32B_PATTERN: &str = "qwen.qwen3-32b";
const QWEN3_CODER_PATTERN: &str = "qwen.qwen3-coder-480b-a35b";
const QWEN3_NEXT_PATTERN: &str = "qwen.qwen3-next-80b-a3b";
const GPT_OSS_120B_PATTERN: &str = "openai.gpt-oss-120b";
const GPT_OSS_20B_PATTERN: &str = "openai.gpt-oss-20b";
const DEEPSEEK_V3_PATTERN: &str = "deepseek.v3-v1";
const DEEPSEEK_R1_PATTERN: &str = "deepseek.r1";

pub(crate) fn setup_models() -> impl Iterator<Item = &'static str> {
	// These prefixes require a version or instruction suffix on Bedrock.
	PRICING.iter().map(|row| row.0).filter(|model| {
		!matches!(
			*model,
			QWEN3_235B_PATTERN
				| QWEN3_32B_PATTERN
				| QWEN3_CODER_PATTERN
				| QWEN3_NEXT_PATTERN
				| GPT_OSS_120B_PATTERN
				| GPT_OSS_20B_PATTERN
				| DEEPSEEK_V3_PATTERN
				| DEEPSEEK_R1_PATTERN
		)
	})
}

fn default_bedrock_api_url(settings: &Settings) -> String {
	let region = settings
		.var(AWS_BEDROCK_REGION_ENV)
		.ok()
		.map(|s| s.trim().to_string())
		.filter(|s| !s.is_empty())
		.unwrap_or_else(|| "us-east-1".to_string());
	format!(
		"https://bedrock-runtime.{}.amazonaws.com/openai/v1/chat/completions",
		region
	)
}

#[async_trait::async_trait]
impl AiProvider for AmazonBedrockProvider {
	fn name(&self) -> &str {
		"amazon"
	}

	fn supports_model(&self, model: &str) -> bool {
		!model.is_empty()
	}

	fn get_api_key(&self) -> Result<String> {
		let token = self
			.settings
			.non_blank(AWS_BEARER_TOKEN_BEDROCK_ENV)
			.unwrap_or_default();
		if token.is_empty() {
			Err(anyhow::anyhow!(
				"Amazon Bedrock API key not found. Set {} environment variable.\n\
                To create a Bedrock API key:\n\
                1. AWS Console → IAM → Users → Select/Create user\n\
                2. Security credentials → Create service-specific credential\n\
                3. Select 'Amazon Bedrock' as the service\n\
                4. Copy the generated API key (format: bedrock-<region>-<account>:<secret>)\n\
                Note: These are NOT regular AWS access keys.",
				AWS_BEARER_TOKEN_BEDROCK_ENV
			))
		} else {
			Ok(token)
		}
	}

	fn supports_caching(&self, model: &str) -> bool {
		// Ergo supports implicit prefix caching on both inference profiles.
		matches!(
			normalize_model_name(model).as_str(),
			"global.amazon.ergo-1.0" | "us.amazon.ergo-1.0"
		)
	}

	fn supports_vision(&self, model: &str) -> bool {
		// Bedrock-specific known models
		let model_lower = normalize_model_name(model);
		if model_lower.contains("claude-3")
			|| model_lower.contains("claude-4")
			|| model_lower.contains("anthropic.claude")
		{
			return true;
		}
		// Fall back to reference capabilities for other models on Bedrock
		crate::llm::reference_models::get_reference_capabilities(model)
			.map(|c| c.vision)
			.unwrap_or(false)
	}

	fn get_max_input_tokens(&self, model: &str) -> usize {
		// Bedrock-specific known models
		let model_lower = normalize_model_name(model);
		if model_lower.contains("claude") || model_lower.contains("anthropic.claude") {
			return 200_000;
		}
		if model_lower.contains("titan") || model_lower.contains("amazon.titan") {
			return 32_000;
		}
		// Fall back to reference capabilities for other models on Bedrock
		crate::llm::reference_models::get_reference_capabilities(model)
			.map(|c| c.max_input_tokens)
			.unwrap_or(32_768)
	}

	fn supports_structured_output(&self, model: &str) -> bool {
		// Bedrock structured outputs cover the Anthropic Claude routes. Other
		// hosted families resolve through reference capabilities — the Nova
		// model cards list structured outputs as not supported.
		let model_lower = normalize_model_name(model);
		if model_lower.contains("claude") {
			return true;
		}
		crate::llm::reference_models::get_reference_capabilities(model)
			.map(|c| c.structured_output)
			.unwrap_or(false)
	}

	fn get_model_pricing(&self, model: &str) -> Option<ModelPricing> {
		// Bedrock's own rate where it has a row; otherwise the reference table's
		// model-level rate plus Bedrock's regional premium.
		get_model_pricing(model, PRICING)
			.map(|(input, output, cache_write, cache_read)| ModelPricing::new(input, output, cache_write, cache_read))
			.or_else(|| {
				crate::llm::reference_models::get_reference_pricing(model)
					.map(|pricing| pricing.scaled(regional_rate(model)))
			})
	}

	async fn chat_completion(&self, params: ChatCompletionParams) -> Result<ProviderResponse> {
		let api_key = super::shared::resolve_api_key(self, &params)?;
		let api_url = self
			.settings
			.url(AWS_BEDROCK_API_URL_ENV, &default_bedrock_api_url(&self.settings));
		let model = params.model.clone();

		let mut response = openai_compat_chat_completion(
			OpenAiCompatConfig {
				provider_name: "amazon",
				usage_fallback_cost: None,
				use_response_cost: true,
				enforces_response_schema: self.enforces_response_schema(&params.model),
				supports_required_tool_choice: false,
				supports_parallel_tool_calls: true,
				cache_marker: None,
			},
			api_key,
			api_url,
			params,
		)
		.await?;

		// Bedrock returns token counts but no cost.
		if let Some(ref mut usage) = response.exchange.usage {
			if usage.cost.is_none() {
				usage.cost = calculate_usage_cost(&model, usage);
			}
		}

		Ok(response)
	}
}

#[cfg(test)]
#[path = "amazon_tests.rs"]
mod tests;
