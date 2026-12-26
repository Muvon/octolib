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

//! OpenCode Zen and OpenCode Go provider implementations.
//!
//! Both are multi-provider proxies from opencode.ai exposing OpenAI-compatible
//! endpoints:
//! - Zen (pay-as-you-go): `https://opencode.ai/zen/v1/chat/completions`
//! - Go (subscription): `https://opencode.ai/zen/go/v1/chat/completions`
//!
//! They serve cross-provider catalogues (Claude, GPT, Gemini, Grok, DeepSeek,
//! GLM, Kimi, Qwen, MiniMax…) with flat model IDs like `claude-opus-5`,
//! `gpt-5.5`, `kimi-k2.7-code`. Catalogues change over time, so any non-empty
//! model ID is accepted and validated by the API itself.
//!
//! Go is subscription-billed. Zen returns the actual request cost as a top-level
//! `cost` value rather than inside the OpenAI usage object.
//!
//! Tool calls work on both (verified live). Structured output: Go honors
//! json_schema `response_format` through the router (verified); on Zen it is
//! per-model — some upstreams reject json_schema — so capability resolution
//! stays on reference capabilities. Go reports `cached_tokens` from automatic
//! upstream prefix caching.
//!
//! Sources: <https://opencode.ai/docs/zen> and <https://opencode.ai/docs/go/>
//!
//! Configuration:
//! - `OPENCODE_API_KEY`: Required API key, shared by both providers (one key
//!   from opencode.ai/auth covers Zen and Go — matches the models.dev registry)
//! - `OPENCODE_ZEN_API_URL` / `OPENCODE_GO_API_URL`: Optional endpoint overrides

use crate::llm::providers::openai_compat::{chat_completion as openai_compat_chat_completion, OpenAiCompatConfig};
use crate::llm::settings::Settings;
use crate::llm::traits::AiProvider;
use crate::llm::types::{ChatCompletionParams, Message, ModelPricing, ProviderResponse, ReasoningEffort, TokenUsage};
use crate::llm::utils::{contains_ignore_ascii_case, PricingTuple};
use anyhow::Result;
use std::sync::LazyLock;

pub(crate) const OPENCODE_API_KEY_ENV: &str = "OPENCODE_API_KEY";

const OPENCODE_ZEN_API_URL_ENV: &str = "OPENCODE_ZEN_API_URL";
const OPENCODE_ZEN_API_URL: &str = "https://opencode.ai/zen/v1/chat/completions";
/// Public model list (OpenAI `/v1/models` shape); answers without an API key.
pub(crate) const OPENCODE_ZEN_MODELS_URL: &str = "https://opencode.ai/zen/v1/models";

const OPENCODE_GO_API_URL_ENV: &str = "OPENCODE_GO_API_URL";
const OPENCODE_GO_API_URL: &str = "https://opencode.ai/zen/go/v1/chat/completions";
/// Public model list (OpenAI `/v1/models` shape); answers without an API key.
pub(crate) const OPENCODE_GO_MODELS_URL: &str = "https://opencode.ai/zen/go/v1/models";

const OPENCODE_SESSION_HEADER: &str = "x-opencode-session";

/// Session id sent as `x-opencode-session`. OpenCode requires the header on
/// every request (announced 2026-09-05: missing ones may error from 2026-09-06)
/// and only needs it to be stable per client session, so one random id per
/// process is enough. Callers tracking their own sessions pass their id through
/// `extra_headers` instead.
static OPENCODE_SESSION_ID: LazyLock<String> = LazyLock::new(|| uuid::Uuid::new_v4().to_string());

fn get_opencode_api_key(settings: &Settings, provider: &str) -> Result<String> {
	settings
		.non_blank(OPENCODE_API_KEY_ENV)
		.map_err(|_| crate::errors::missing_api_key(provider, OPENCODE_API_KEY_ENV).into())
}

/// Kimi reasoning-effort rules for the opencode routers.
///
/// The router forwards `reasoning_effort` verbatim to Moonshot, which accepts
/// the field only on `kimi-k3` and only as `"low"` / `"high"` / `"max"`
/// (verified live: Go returns 400 `Kimi request field reasoning_effort must
/// be one of: low, high, max` on any other value). Other Kimi models don't
/// support the field at all. Mirror the native moonshot provider's
/// `k3_reasoning_effort`: floor intermediate levels to the nearest supported
/// lower effort, drop the field elsewhere. Go lists the same three levels for
/// `kimi-k3.2-flash` (models.dev `opencode-go`, 2026-12-23), fewer than
/// Moonshot documents, so it follows the K3 rule here.
/// Source: platform.kimi.ai/docs/guide/use-kimi-k2-thinking-model
fn adjust_reasoning_effort(model: &str, effort: Option<ReasoningEffort>) -> Option<ReasoningEffort> {
	if !model.to_ascii_lowercase().starts_with("kimi") {
		return effort;
	}
	if !contains_ignore_ascii_case(model, "kimi-k3") {
		return None;
	}
	match effort {
		Some(ReasoningEffort::Low) | Some(ReasoningEffort::Medium) => Some(ReasoningEffort::Low),
		Some(ReasoningEffort::High) | Some(ReasoningEffort::XHigh) => Some(ReasoningEffort::High),
		Some(ReasoningEffort::Max) => Some(ReasoningEffort::Max),
		Some(ReasoningEffort::None) | None => None,
	}
}

/// Zen's own rates for ids whose Zen price differs from the reference row they
/// resolve to (<https://opencode.ai/zen/v1/models>, 2026-12-23). Matched on the
/// whole id: Zen's `-fast` routes are separate models. DeepSeek V4.1 Flash,
/// GLM 5.3 and Mistral Large 4 are on sale; Zen's docs give no end date.
const ZEN_PRICING: &[PricingTuple] = &[
	("big-pickle", 0.0, 0.0, 0.0, 0.0),
	("deepseek-v4.1-flash", 0.12, 0.48, 0.12, 0.0024),
	("deepseek-v4-pro", 1.74, 3.48, 1.74, 0.145),
	("glm-5.3", 0.56, 1.76, 0.56, 0.104),
	("mistral-large-4", 0.68, 2.09, 0.68, 0.07),
	("minimax-m2.5", 0.30, 1.20, 0.30, 0.06),
	("gpt-5", 1.07, 8.50, 1.07, 0.107),
	("gpt-5-codex", 1.07, 8.50, 1.07, 0.107),
	("gpt-5.1", 1.07, 8.50, 1.07, 0.107),
	("gpt-5.1-codex", 1.07, 8.50, 1.07, 0.107),
	("gpt-5.6-sol", 4.00, 20.00, 5.00, 0.40),
	("qwen3.5-plus", 0.20, 1.20, 0.25, 0.02),
	("qwen3.8-omni-flash", 0.113, 0.382, 0.113, 0.014),
	("amazon-ergo-1.0", 1.10, 3.30, 1.375, 0.033),
];

/// Go's own rates (<https://opencode.ai/zen/go/v1/models>, 2026-12-23). Its DeepSeek
/// ids list the off-peak rate and double it at peak hours, which is the peak rate
/// their reference rows already carry, so they need no row.
const GO_PRICING: &[PricingTuple] = &[("qwen3.7-plus", 0.40, 1.60, 0.50, 0.04)];

/// Both catalogs mark their zero-price routes with this suffix.
const FREE_ROUTE_SUFFIX: &str = "-free";

fn opencode_pricing(provider_name: &str, model: &str) -> Option<ModelPricing> {
	if model.to_ascii_lowercase().ends_with(FREE_ROUTE_SUFFIX) {
		return Some(ModelPricing::new(0.0, 0.0, 0.0, 0.0));
	}
	let table = if provider_name == "opencode-zen" {
		ZEN_PRICING
	} else {
		GO_PRICING
	};
	table
		.iter()
		.find(|row| row.0.eq_ignore_ascii_case(model))
		.map(|&(_, input, output, cache_write, cache_read)| ModelPricing::new(input, output, cache_write, cache_read))
}

/// Resolve a cloud-equivalent request cost for an OpenCode response.
///
/// Go is subscription-backed and currently returns zero in the OpenAI-shaped
/// usage cost fields. Zero is not a usable per-request price for a known paid
/// model, so fall back to the reference table in that case. Zen's top-level
/// `cost` remains authoritative because it is the actual pay-as-you-go charge.
fn resolve_opencode_cost(
	provider_name: &str,
	model: &str,
	zen_reported_cost: Option<f64>,
	usage: &TokenUsage,
) -> Option<f64> {
	let response_cost = if provider_name == "opencode-zen" {
		zen_reported_cost.or(usage.cost)
	} else {
		usage.cost.filter(|cost| cost.is_finite() && *cost > 0.0)
	};

	response_cost.or_else(|| {
		if let Some(pricing) = opencode_pricing(provider_name, model) {
			return Some(pricing.calculate_cost(
				usage.input_tokens,
				usage.cache_write_tokens,
				usage.cache_read_tokens,
				usage.billable_output_tokens(),
			));
		}
		crate::llm::reference_models::calculate_reference_cost_with_cache(
			model,
			usage.input_tokens,
			usage.cache_write_tokens,
			usage.cache_read_tokens,
			usage.billable_output_tokens(),
		)
	})
}

/// Remove replay-only placeholders that Kimi rejects as invalid messages.
///
/// Some clients persist an empty final assistant record after a tool round.
/// It carries no conversation state, but OpenCode forwards it to Kimi, which
/// rejects the entire request. Keep every assistant message that carries text,
/// tool calls, media, or thinking; only a structurally empty placeholder is
/// omitted.
fn remove_empty_kimi_assistant_messages(model: &str, messages: &mut Vec<Message>) {
	if !model.to_ascii_lowercase().starts_with("kimi") {
		return;
	}

	messages.retain(|message| {
		let empty_tool_calls = message
			.tool_calls
			.as_ref()
			.is_none_or(|calls| calls.as_array().is_some_and(Vec::is_empty));
		let empty_images = message.images.as_ref().is_none_or(Vec::is_empty);
		let empty_videos = message.videos.as_ref().is_none_or(Vec::is_empty);
		let empty_thinking = message
			.thinking
			.as_ref()
			.is_none_or(|thinking| thinking.content.trim().is_empty());
		let structurally_empty = message.role == "assistant"
			&& message.content.trim().is_empty()
			&& empty_tool_calls
			&& empty_images
			&& empty_videos
			&& empty_thinking;

		!structurally_empty
	});
}

/// Attach `x-opencode-session` unless the caller already supplied it.
fn set_session_header(params: &mut ChatCompletionParams) {
	let headers = params.extra_headers.get_or_insert_with(Default::default);
	if !headers
		.keys()
		.any(|name| name.eq_ignore_ascii_case(OPENCODE_SESSION_HEADER))
	{
		headers.insert(OPENCODE_SESSION_HEADER.to_string(), OPENCODE_SESSION_ID.clone());
	}
}

async fn opencode_chat_completion(
	provider_name: &'static str,
	api_key: String,
	api_url: String,
	mut params: ChatCompletionParams,
) -> Result<ProviderResponse> {
	let model = params.model.clone();

	// Kimi models reject unsupported reasoning_effort values — normalize
	// before the generic openai_compat passthrough serializes the field.
	params.reasoning_effort = adjust_reasoning_effort(&model, params.reasoning_effort);
	remove_empty_kimi_assistant_messages(&model, &mut params.messages);

	set_session_header(&mut params);

	let mut response = openai_compat_chat_completion(
		OpenAiCompatConfig {
			provider_name,
			usage_fallback_cost: None,
			use_response_cost: true,
			enforces_response_schema: match provider_name {
				"opencode-go" => OpenCodeGoProvider::new().enforces_response_schema(&model),
				"opencode-zen" if model.eq_ignore_ascii_case("flint-40b-free") => false,
				_ => true,
			},
			supports_required_tool_choice: false,
			supports_parallel_tool_calls: true,
			cache_marker: None,
		},
		api_key,
		api_url,
		params,
	)
	.await?;

	let reported_cost = if provider_name == "opencode-zen" {
		response.exchange.response.get("cost").and_then(|value| {
			value
				.as_f64()
				.or_else(|| value.as_str().and_then(|text| text.parse::<f64>().ok()))
		})
	} else {
		None
	};

	if let Some(ref mut usage) = response.exchange.usage {
		usage.cost = resolve_opencode_cost(provider_name, &model, reported_cost, usage);
	}

	Ok(response)
}

/// OpenCode Zen provider (pay-as-you-go)
#[derive(Debug, Clone, Default)]
pub struct OpenCodeZenProvider {
	settings: Settings,
}

impl OpenCodeZenProvider {
	pub fn new() -> Self {
		Self::with_settings(Settings::default())
	}

	pub(crate) fn with_settings(settings: Settings) -> Self {
		Self { settings }
	}
}

#[async_trait::async_trait]
impl AiProvider for OpenCodeZenProvider {
	fn name(&self) -> &str {
		"opencode-zen"
	}

	fn supports_model(&self, model: &str) -> bool {
		!model.is_empty()
	}

	fn get_api_key(&self) -> Result<String> {
		get_opencode_api_key(&self.settings, "opencode-zen")
	}

	fn get_model_pricing(&self, model: &str) -> Option<ModelPricing> {
		opencode_pricing(self.name(), model).or_else(|| crate::llm::reference_models::get_reference_pricing(model))
	}

	async fn chat_completion(&self, params: ChatCompletionParams) -> Result<ProviderResponse> {
		let api_key = super::shared::resolve_api_key(self, &params)?;
		let api_url = self.settings.url(OPENCODE_ZEN_API_URL_ENV, OPENCODE_ZEN_API_URL);
		opencode_chat_completion("opencode-zen", api_key, api_url, params).await
	}
}

/// OpenCode Go provider (subscription)
#[derive(Debug, Clone, Default)]
pub struct OpenCodeGoProvider {
	settings: Settings,
}

impl OpenCodeGoProvider {
	pub fn new() -> Self {
		Self::with_settings(Settings::default())
	}

	pub(crate) fn with_settings(settings: Settings) -> Self {
		Self { settings }
	}
}

#[async_trait::async_trait]
impl AiProvider for OpenCodeGoProvider {
	fn name(&self) -> &str {
		"opencode-go"
	}

	fn supports_model(&self, model: &str) -> bool {
		!model.is_empty()
	}

	fn supports_caching(&self, _model: &str) -> bool {
		// Automatic upstream prompt-prefix caching — `cached_tokens` observed
		// in usage on repeated prefixes (no opt-in param).
		true
	}

	fn supports_structured_output(&self, model: &str) -> bool {
		// M4 has no verified strict-schema route on Go.
		!model.eq_ignore_ascii_case("minimax-m4")
	}

	fn get_api_key(&self) -> Result<String> {
		get_opencode_api_key(&self.settings, "opencode-go")
	}

	fn get_model_pricing(&self, model: &str) -> Option<ModelPricing> {
		opencode_pricing(self.name(), model).or_else(|| crate::llm::reference_models::get_reference_pricing(model))
	}

	async fn chat_completion(&self, params: ChatCompletionParams) -> Result<ProviderResponse> {
		let api_key = super::shared::resolve_api_key(self, &params)?;
		let api_url = self.settings.url(OPENCODE_GO_API_URL_ENV, OPENCODE_GO_API_URL);
		opencode_chat_completion("opencode-go", api_key, api_url, params).await
	}
}

#[cfg(test)]
#[path = "opencode_tests.rs"]
mod tests;
