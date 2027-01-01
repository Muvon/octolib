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

//! DeepSeek provider implementation
//!
//! PRICING VERIFIED: 2026-12-15 — peak/off-peak billing (peak windows
//! 01:00-04:00 and 06:00-10:00 UTC Monday-Friday excluding Chinese public
//! holidays, off-peak rates are half of peak).
//! Source: <https://api-docs.deepseek.com/quick_start/pricing>
//!
//! deepseek-flash — DeepSeek-V4.1-Flash-1214 (1M context, 384K max output, vision,
//! thinking by default), peak/off-peak (effective 2026-09-10 04:00 UTC):
//! - Cache Hit: $0.006 / $0.003
//! - Cache Miss (Input): $0.3 / $0.15
//! - Output: $1.2 / $0.6
//!
//! deepseek-v4-pro — DeepSeek-V4-Pro (1M context, 384K max output, no vision,
//! thinking by default), peak/off-peak:
//! - Cache Hit: $0.044 / $0.022
//! - Cache Miss (Input): $1.32 / $0.66
//! - Output: $3.96 / $1.98
//!
//! Retired native routes: deepseek-chat / deepseek-reasoner (2026-07-24) —
//! discontinued, no longer priced here. The legacy names deepseek-v4-flash /
//! deepseek-v4-flash-vision-exp (retired 2026-09-10) are still accepted, served
//! by V4.1 Flash and billed at the Flash price, so they share the Flash rows.
//! The same weights served by third-party lanes keep their `reference_models`
//! entries.
//!
//! Thinking is enabled by default (effort "high"); effort is controlled via
//! the top-level `reasoning_effort` field: "low" | "high" | "max"
//! (<https://api-docs.deepseek.com/guides/thinking_mode>).
//!
//! Requests go to the Anthropic Messages endpoint
//! (<https://api-docs.deepseek.com/guides/anthropic_api>) through the shared
//! `anthropic_compat` layer. A `DEEPSEEK_API_URL` override is sent as it is:
//! one whose path ends in `/messages` speaks Messages, any other is served by
//! the Chat Completions code below, as before. `DEEPSEEK_API_MODE=anthropic`
//! or `openai` states the protocol for any URL and, with no URL, selects that
//! protocol's default endpoint.

use super::anthropic_compat::{self, AnthropicCompatConfig, ApiMode, Images};
use crate::llm::providers::shared::{self, CacheMarker};
use crate::llm::retry;
use crate::llm::settings::Settings;
use crate::llm::traits::AiProvider;
use crate::llm::types::{ChatCompletionParams, ProviderExchange, ProviderResponse, ReasoningEffort, TokenUsage};
use crate::llm::utils::{contains_ignore_ascii_case, is_model_in_pricing_table, PricingTuple};
use anyhow::Result;

use serde::{Deserialize, Serialize};

// Model pricing (per 1M tokens in USD) - Verified Dec 15, 2026
// Source: https://api-docs.deepseek.com/quick_start/pricing
/// Format: (model, input, output, cache_write, cache_read)
/// Note: DeepSeek uses cache_hit/cache_miss model - cache_write = cache_miss (input), cache_read = cache_hit
/// DeepSeek bills peak / off-peak: peak windows are 01:00-04:00 and 06:00-10:00
/// UTC Monday-Friday excluding Chinese public holidays; off-peak is half of peak.
pub(crate) const PRICING_PEAK: &[PricingTuple] = &[
	// V4.1 Flash (1M context), peak-hour rates
	("deepseek-flash", 0.3, 1.2, 0.3, 0.006),
	// Legacy names deepseek-v4-flash / deepseek-v4-flash-vision-exp: retired,
	// still accepted, served by V4.1 Flash and billed at the Flash price
	("deepseek-v4-flash", 0.3, 1.2, 0.3, 0.006),
	// V4 Pro (1M context, text-only), peak-hour rates
	("deepseek-v4-pro", 1.32, 3.96, 1.32, 0.044),
];

const PRICING_OFF_PEAK: &[PricingTuple] = &[
	// V4.1 Flash (1M context), off-peak rates (half of peak)
	("deepseek-flash", 0.15, 0.6, 0.15, 0.003),
	// Legacy names deepseek-v4-flash / deepseek-v4-flash-vision-exp, billed at Flash price
	("deepseek-v4-flash", 0.15, 0.6, 0.15, 0.003),
	// V4 Pro (1M context, text-only), off-peak rates (half of peak)
	("deepseek-v4-pro", 0.66, 1.98, 0.66, 0.022),
];

/// Days since 1970-01-01 for a Gregorian date in 1970 or later
/// (Howard Hinnant's `days_from_civil`).
const fn epoch_day(year: u64, month: u64, day: u64) -> u64 {
	let y = if month <= 2 { year - 1 } else { year };
	let era = y / 400;
	let year_of_era = y - era * 400;
	let shifted_month = if month > 2 { month - 3 } else { month + 9 };
	let day_of_year = (153 * shifted_month + 2) / 5 + day - 1;
	let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
	era * 146_097 + day_of_era - 719_468
}

/// Chinese public holidays as inclusive `(first, last)` spans of days off,
/// in China-calendar dates. Source: State Council General Office notices
/// 国办发明电〔2025〕7号, <https://www.gov.cn/zhengce/zhengceku/202511/content_7047091.htm>, and
/// 国办发明电〔2026〕10号, <https://www.gov.cn/zhengce/content/202611/content_7085101.htm>.
/// Covers 2026 and 2027; the notice for the next year comes out each November.
/// Weekend make-up working days (调休上班) are deliberately absent: DeepSeek's
/// peak hours are Monday-Friday only, so those weekends stay off-peak.
const CHINESE_PUBLIC_HOLIDAYS: &[(u64, u64)] = &[
	(epoch_day(2026, 1, 1), epoch_day(2026, 1, 3)),   // New Year's Day
	(epoch_day(2026, 2, 15), epoch_day(2026, 2, 23)), // Spring Festival
	(epoch_day(2026, 4, 4), epoch_day(2026, 4, 6)),   // Qingming
	(epoch_day(2026, 5, 1), epoch_day(2026, 5, 5)),   // Labour Day
	(epoch_day(2026, 6, 19), epoch_day(2026, 6, 21)), // Dragon Boat
	(epoch_day(2026, 9, 25), epoch_day(2026, 9, 27)), // Mid-Autumn
	(epoch_day(2026, 10, 1), epoch_day(2026, 10, 7)), // National Day
	(epoch_day(2027, 1, 1), epoch_day(2027, 1, 3)),   // New Year's Day
	(epoch_day(2027, 2, 5), epoch_day(2027, 2, 13)),  // Spring Festival
	(epoch_day(2027, 4, 3), epoch_day(2027, 4, 5)),   // Qingming
	(epoch_day(2027, 5, 1), epoch_day(2027, 5, 5)),   // Labour Day
	(epoch_day(2027, 6, 9), epoch_day(2027, 6, 9)),   // Dragon Boat
	(epoch_day(2027, 9, 15), epoch_day(2027, 9, 15)), // Mid-Autumn
	(epoch_day(2027, 10, 1), epoch_day(2027, 10, 7)), // National Day
];

/// Peak billing windows: Monday-Friday, 01:00-04:00 and 06:00-10:00 UTC,
/// excluding Chinese public holidays.
fn is_peak_window(days_since_epoch: u64, utc_hour: u64) -> bool {
	let weekday = crate::llm::utils::utc_weekday(days_since_epoch);
	// The peak hours are 09:00-12:00 and 14:00-18:00 Beijing time (UTC+8), so
	// within them the UTC date is the China date the holiday table is keyed on.
	weekday < 5
		&& ((1..4).contains(&utc_hour) || (6..10).contains(&utc_hour))
		&& !CHINESE_PUBLIC_HOLIDAYS
			.iter()
			.any(|&(first, last)| (first..=last).contains(&days_since_epoch))
}

/// Pick the pricing table that applies at `time` (tier decided by UTC weekday,
/// hour and Chinese public holidays)
pub(crate) fn pricing_table_at(time: std::time::SystemTime) -> &'static [PricingTuple] {
	let (day, hour) = crate::llm::utils::utc_day_and_hour(time);
	if is_peak_window(day, hour) {
		PRICING_PEAK
	} else {
		PRICING_OFF_PEAK
	}
}

/// Map generic ReasoningEffort to DeepSeek's `reasoning_effort` string.
/// DeepSeek's canonical values are "low" / "high" / "max" (default "high"
/// when omitted, thinking enabled by default); the API also accepts "medium"
/// and "xhigh" but maps both UP to "high". Intermediate internal levels
/// instead floor to the nearest lower tier so the adapter never increases
/// effort (Medium → "low", deviating from the API's own medium → "high").
pub(crate) fn map_reasoning_effort(effort: Option<crate::llm::types::ReasoningEffort>) -> Option<&'static str> {
	use crate::llm::types::ReasoningEffort;
	match effort {
		Some(ReasoningEffort::Low) | Some(ReasoningEffort::Medium) => Some("low"),
		Some(ReasoningEffort::High) | Some(ReasoningEffort::XHigh) => Some("high"),
		Some(ReasoningEffort::Max) => Some("max"),
		// Thinking is switched off through `thinking.type` instead.
		Some(ReasoningEffort::None) | None => None,
	}
}

/// Calculate cost for DeepSeek models with cache-aware pricing, against the
/// pricing table active at request time (legacy / peak / off-peak)
fn calculate_cost_with_cache(
	pricing: &[PricingTuple],
	model: &str,
	regular_input_tokens: u64,
	cache_hit_tokens: u64,
	completion_tokens: u64,
) -> Option<f64> {
	let (input_price, output_price, _cache_write_price, cache_read_price) =
		crate::llm::utils::get_model_pricing(model, pricing)?;

	let regular_input_cost = (regular_input_tokens as f64 / 1_000_000.0) * input_price;
	let cache_hit_cost = (cache_hit_tokens as f64 / 1_000_000.0) * cache_read_price;
	let output_cost = (completion_tokens as f64 / 1_000_000.0) * output_price;

	Some(regular_input_cost + cache_hit_cost + output_cost)
}

/// Split a usage report into (cache-miss, cache-hit) prompt tokens.
///
/// DeepSeek reports the split in TWO shapes and does not always send both:
///   * native: `prompt_cache_hit_tokens` + `prompt_cache_miss_tokens`
///   * OpenAI-compatible: `prompt_tokens_details.cached_tokens`, which has NO
///     miss counterpart at all
///
/// Every one of those fields is `#[serde(default)]`, so reading the miss count
/// directly yields 0 whenever only the OpenAI-compatible shape arrives — which
/// billed the entire uncached prompt as FREE and reported `input_tokens` as 0.
/// `prompt_tokens` is always present and authoritative, so the miss count is
/// derived from it whenever the explicit field is absent. The subtraction
/// saturates: a provider inconsistency must never underflow u64 into a
/// catastrophic charge.
fn split_prompt_tokens(usage: &DeepSeekUsage) -> (u64, u64) {
	let hit = if usage.prompt_cache_hit_tokens > 0 {
		usage.prompt_cache_hit_tokens
	} else {
		usage
			.prompt_tokens_details
			.as_ref()
			.map(|d| d.cached_tokens)
			.unwrap_or(0)
	};
	let miss = if usage.prompt_cache_miss_tokens > 0 {
		usage.prompt_cache_miss_tokens
	} else {
		usage.prompt_tokens.saturating_sub(hit)
	};
	(miss, hit)
}

/// DeepSeek provider
#[derive(Debug, Clone, Default)]
pub struct DeepSeekProvider {
	settings: Settings,
}

impl DeepSeekProvider {
	pub fn new() -> Self {
		Self::with_settings(Settings::default())
	}

	pub(crate) fn with_settings(settings: Settings) -> Self {
		Self { settings }
	}
}

pub(crate) const DEEPSEEK_API_KEY_ENV: &str = "DEEPSEEK_API_KEY";
const DEEPSEEK_API_URL_ENV: &str = "DEEPSEEK_API_URL";
/// Messages endpoint, the default.
const DEEPSEEK_API_URL: &str = "https://api.deepseek.com/anthropic/v1/messages";
/// Chat Completions endpoint, for `DEEPSEEK_API_MODE=openai`.
const DEEPSEEK_CHAT_API_URL: &str = "https://api.deepseek.com/chat/completions";
const DEEPSEEK_API_MODE_ENV: &str = "DEEPSEEK_API_MODE";

/// The protocol and URL for one request. A supplied URL is sent as it is,
/// whatever the protocol: it is never rewritten. An explicit mode comes
/// first, then the URL's own path; a URL naming neither endpoint was always
/// served by Chat Completions, and with no URL the default is Messages.
fn select_endpoint(mode: Option<&str>, api_url: Option<&str>) -> Result<(ApiMode, String)> {
	// An empty variable is an unset one.
	let mode = mode
		.filter(|raw| !raw.is_empty())
		.map(|raw| anthropic_compat::parse_api_mode(DEEPSEEK_API_MODE_ENV, raw))
		.transpose()?;
	let api_url = api_url.filter(|api_url| !api_url.is_empty());
	let mode = mode
		.or_else(|| api_url.and_then(anthropic_compat::url_api_mode))
		.unwrap_or(match api_url {
			Some(_) => ApiMode::OpenAi,
			None => ApiMode::Anthropic,
		});
	let api_url = api_url.map_or_else(
		|| {
			match mode {
				ApiMode::Anthropic => DEEPSEEK_API_URL,
				ApiMode::OpenAi => DEEPSEEK_CHAT_API_URL,
			}
			.to_owned()
		},
		str::to_owned,
	);
	Ok((mode, api_url))
}

/// Thinking knobs on the Messages endpoint. The Chat API's `reasoning_effort`
/// field is not sent: the endpoint took `thinking` and `output_config.effort`
/// on deepseek-flash (2026-11-26).
pub(crate) fn configure_thinking(_model: &str, effort: Option<ReasoningEffort>, request: &mut serde_json::Value) {
	// No effort asked for: the endpoint's own default (thinking on) stands.
	let Some(effort) = effort else {
		return;
	};
	if effort == ReasoningEffort::None {
		request["thinking"] = serde_json::json!({ "type": "disabled" });
		return;
	}
	if let Some(reasoning_effort) = map_reasoning_effort(Some(effort)) {
		request["output_config"] = serde_json::json!({ "effort": reasoning_effort });
	}
	request["thinking"] = serde_json::json!({ "type": "enabled" });
}

/// DeepSeek on the shared Messages layer. Inline images are taken by the
/// vision models and refused for the others: DeepSeek Flash read a striped
/// test image correctly here (2026-11-26). URL images are not probed, so
/// they are refused. Only `json_object` is documented, so a schema takes
/// the forced-tool path.
const ANTHROPIC_COMPAT: AnthropicCompatConfig = AnthropicCompatConfig {
	provider_name: "deepseek",
	images: |model| {
		if contains_ignore_ascii_case(model, "deepseek-v4-pro") {
			Images::None
		} else {
			Images::Base64
		}
	},
	videos: |_| false,
	enforces_response_schema: |_| false,
	thinking: configure_thinking,
	cost: |model, usage| {
		calculate_cost_with_cache(
			pricing_table_at(std::time::SystemTime::now()),
			model,
			usage.input_tokens,
			usage.cache_read_tokens,
			usage.output_tokens,
		)
	},
	default_system: "",
	requires_max_tokens: false,
	cache_marker: Some(CacheMarker::Ephemeral),
};

// DeepSeek API request/response structures
#[derive(Serialize, Debug, Clone)]
struct DeepSeekRequest {
	model: String,
	messages: Vec<DeepSeekMessage>,
	#[serde(skip_serializing_if = "Option::is_none")]
	max_tokens: Option<u32>,
	#[serde(skip_serializing_if = "Option::is_none")]
	stream: Option<bool>,
	stream_options: serde_json::Value,
	#[serde(skip_serializing_if = "Option::is_none")]
	response_format: Option<serde_json::Value>,
	#[serde(skip_serializing_if = "Option::is_none")]
	tools: Option<Vec<DeepSeekTool>>,
	#[serde(skip_serializing_if = "Option::is_none")]
	reasoning_effort: Option<&'static str>,
	thinking: DeepSeekThinking,
}

#[derive(Serialize, Debug, Clone)]
struct DeepSeekThinking {
	#[serde(rename = "type")]
	thinking_type: &'static str,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
struct DeepSeekMessage {
	role: String,
	/// Plain string for text turns, OpenAI-style content parts when the turn
	/// carries images (vision route only).
	#[serde(skip_serializing_if = "Option::is_none")]
	content: Option<serde_json::Value>,
	#[serde(skip_serializing_if = "Option::is_none")]
	reasoning_content: Option<String>,
	#[serde(skip_serializing_if = "Option::is_none")]
	tool_calls: Option<Vec<DeepSeekToolCall>>,
	#[serde(skip_serializing_if = "Option::is_none")]
	tool_call_id: Option<String>,
	#[serde(skip_serializing_if = "Option::is_none")]
	name: Option<String>,
}

#[derive(Serialize, Deserialize, Debug)]
struct DeepSeekResponse {
	id: String,
	#[serde(default)]
	object: Option<String>,
	#[serde(default)]
	created: Option<u64>,
	#[serde(default)]
	model: Option<String>,
	choices: Vec<DeepSeekChoice>,
	usage: Option<DeepSeekUsage>,
	#[serde(default)]
	system_fingerprint: Option<String>,
}

#[derive(Serialize, Deserialize, Debug)]
struct DeepSeekChoice {
	#[serde(default)]
	index: u32,
	message: DeepSeekMessage,
	finish_reason: Option<String>,
}

#[derive(Serialize, Deserialize, Debug)]
struct DeepSeekUsage {
	prompt_tokens: u64,
	completion_tokens: u64,
	total_tokens: u64,
	#[serde(default)]
	prompt_cache_hit_tokens: u64,
	#[serde(default)]
	prompt_cache_miss_tokens: u64,
	#[serde(default)]
	prompt_tokens_details: Option<DeepSeekPromptTokensDetails>,
	#[serde(default)]
	completion_tokens_details: Option<DeepSeekCompletionTokensDetails>,
}

#[derive(Serialize, Deserialize, Debug, Default)]
struct DeepSeekPromptTokensDetails {
	#[serde(default)]
	cached_tokens: u64,
}

#[derive(Serialize, Deserialize, Debug, Default)]
struct DeepSeekCompletionTokensDetails {
	#[serde(default)]
	reasoning_tokens: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
struct DeepSeekToolCall {
	id: String,
	#[serde(rename = "type")]
	tool_type: String,
	function: DeepSeekFunction,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
struct DeepSeekFunction {
	name: String,
	arguments: String,
}

#[derive(Serialize, Debug, Clone)]
struct DeepSeekTool {
	#[serde(rename = "type")]
	tool_type: String,
	function: DeepSeekToolFunction,
}

#[derive(Serialize, Debug, Clone)]
struct DeepSeekToolFunction {
	name: String,
	description: String,
	parameters: serde_json::Value,
}

/// Convert generic Messages into DeepSeek's wire format.
///
/// DeepSeek thinking-mode rule (per /guides/thinking_mode): whenever the current
/// request carries tools, every prior assistant turn's complete reasoning_content
/// MUST be replayed, including turns that did not call a tool. Without tools the
/// API ignores historical reasoning, so it is omitted.
fn convert_messages(messages: &[crate::llm::types::Message], has_tools: bool) -> Vec<DeepSeekMessage> {
	let messages = shared::chat_completion_messages(messages);
	let messages = messages.as_ref();
	messages
		.iter()
		.map(|msg| {
			let tool_calls = msg.tool_calls.as_ref().and_then(|tc| {
				shared::parse_generic_tool_calls_strict(tc, "deepseek")
					.ok()
					.map(|calls| {
						calls
							.into_iter()
							.map(|call| DeepSeekToolCall {
								id: call.id,
								tool_type: "function".to_string(),
								function: DeepSeekFunction {
									name: call.name,
									arguments: shared::arguments_to_json_string(&call.arguments),
								},
							})
							.collect::<Vec<_>>()
					})
			});

			let reasoning_content = if has_tools && msg.role == "assistant" {
				msg.thinking.as_ref().map(|t| t.content.clone())
			} else {
				None
			};

			let images = msg.images.as_deref().unwrap_or_default();
			let content = if !images.is_empty() {
				let mut parts = vec![serde_json::json!({"type": "text", "text": msg.content})];
				parts.extend(images.iter().map(|image| {
					let url = match &image.data {
						crate::llm::types::ImageData::Base64(data) => {
							format!("data:{};base64,{}", image.media_type, data)
						}
						crate::llm::types::ImageData::Url(u) => u.clone(),
					};
					serde_json::json!({"type": "image_url", "image_url": {"url": url}})
				}));
				Some(serde_json::json!(parts))
			} else {
				Some(serde_json::json!(msg.content))
			};

			DeepSeekMessage {
				role: msg.role.clone(),
				content,
				reasoning_content,
				tool_calls,
				tool_call_id: msg.tool_call_id.clone(),
				name: msg.name.clone(),
			}
		})
		.collect()
}

fn build_request(params: &ChatCompletionParams) -> DeepSeekRequest {
	let has_tools = params.tools.as_ref().is_some_and(|tools| !tools.is_empty());
	let messages = convert_messages(&params.messages, has_tools);
	let response_format = params.response_format.as_ref().map(|_| {
		// Preserve the existing native-wire behavior: DeepSeek exposes JSON
		// Object mode here, not JSON Schema.
		serde_json::json!({"type": "json_object"})
	});
	let tools = params.tools.as_ref().and_then(|tools| {
		(!tools.is_empty()).then(|| {
			tools
				.iter()
				.map(|tool| DeepSeekTool {
					tool_type: "function".to_string(),
					function: DeepSeekToolFunction {
						name: tool.name.clone(),
						description: tool.description.clone(),
						parameters: tool.parameters.clone(),
					},
				})
				.collect()
		})
	});

	DeepSeekRequest {
		model: params.model.clone(),
		messages,
		// 0 = provider default: omit rather than send a literal zero cap.
		max_tokens: (params.max_tokens > 0).then_some(params.max_tokens),
		stream: Some(true),
		stream_options: serde_json::json!({"include_usage": true}),
		response_format,
		tools,
		reasoning_effort: map_reasoning_effort(params.reasoning_effort),
		thinking: DeepSeekThinking {
			thinking_type: if params.reasoning_effort == Some(crate::llm::types::ReasoningEffort::None) {
				"disabled"
			} else {
				"enabled"
			},
		},
	}
}

#[async_trait::async_trait]
impl AiProvider for DeepSeekProvider {
	fn name(&self) -> &str {
		"deepseek"
	}

	fn supports_model(&self, model: &str) -> bool {
		// DeepSeek models - check against the active pricing table (strict);
		// the model set is identical across peak/off-peak tables
		is_model_in_pricing_table(model, pricing_table_at(std::time::SystemTime::now()))
	}

	fn get_api_key(&self) -> Result<String> {
		self.settings
			.non_blank(DEEPSEEK_API_KEY_ENV)
			.map_err(|_| crate::errors::missing_api_key("deepseek", DEEPSEEK_API_KEY_ENV).into())
	}

	/// DeepSeek's thinking-mode rule replays every prior turn's reasoning on
	/// tool-carrying requests (see `convert_messages`); agent sessions are
	/// tool-carrying, so the stored reasoning is context the model reads.
	fn replays_thinking(&self, _model: &str) -> bool {
		true
	}

	fn supports_caching(&self, _model: &str) -> bool {
		true // DeepSeek supports caching
	}

	fn supports_vision(&self, model: &str) -> bool {
		// V4.1 Flash is natively multimodal; V4 Pro is text-only
		!contains_ignore_ascii_case(model, "deepseek-v4-pro")
	}

	fn supports_structured_output(&self, _model: &str) -> bool {
		// DeepSeek supports JSON mode as per their API documentation
		true
	}

	fn enforces_response_schema(&self, _model: &str) -> bool {
		// DeepSeek supports only `json_object` mode — it returns valid JSON but
		// ignores the supplied JSON schema, so the response shape is NOT
		// guaranteed (the `JsonSchema` request arm above downgrades to
		// `json_object`). Report false so callers route to a tolerant parser.
		false
	}

	fn get_model_pricing(&self, model: &str) -> Option<crate::llm::types::ModelPricing> {
		let (input_price, output_price, cache_write_price, cache_read_price) =
			crate::llm::utils::get_model_pricing(model, pricing_table_at(std::time::SystemTime::now()))?;

		Some(crate::llm::types::ModelPricing::new(
			input_price,
			output_price,
			cache_write_price,
			cache_read_price,
		))
	}

	fn get_max_input_tokens(&self, _model: &str) -> usize {
		1_000_000 // V4.1 Flash and V4 Pro: 1M context
	}

	async fn chat_completion(&self, params: ChatCompletionParams) -> Result<ProviderResponse> {
		let api_key = super::shared::resolve_api_key(self, &params)?;
		let (mode, api_url) = select_endpoint(
			self.settings.var(DEEPSEEK_API_MODE_ENV).ok().as_deref(),
			self.settings.non_blank(DEEPSEEK_API_URL_ENV).ok().as_deref(),
		)?;
		if mode == ApiMode::Anthropic {
			return anthropic_compat::chat_completion(ANTHROPIC_COMPAT, api_key, api_url, params).await;
		}
		let request = build_request(&params);

		let start_time = std::time::Instant::now();
		let request_timeout = params.request_timeout;
		let stream_timeout = params.stream_timeout;
		let extra_headers = params.extra_headers.clone();
		let response = retry::retry_provider_request(
			|| {
				let client = shared::http_client();
				let api_key = api_key.clone();
				let request = request.clone();
				let extra_headers = extra_headers.clone();
				let api_url = api_url.clone();
				Box::pin(async move {
					let req = client
						.post(&api_url)
						.bearer_auth(&api_key)
						.header("Content-Type", "application/json")
						.json(&request);

					let captured = super::streaming::send_and_read(
						req,
						request_timeout,
						stream_timeout,
						extra_headers.as_ref(),
						super::streaming::Format::Chat,
					)
					.await?;

					// Return Err for retryable HTTP errors so the retry loop catches them
					if retry::is_retryable_status(captured.status.as_u16()) {
						return Err(retry::retryable_status_error(
							&captured,
							format!("DeepSeek API error {}: {}", captured.status, captured.body),
						));
					}

					Ok(captured)
				})
			},
			params.max_retries,
			params.retry_timeout,
			params.cancellation_token.as_ref(),
			params.api_key.as_ref(),
			params.retry_observer.as_ref(),
		)
		.await?;
		let request_time_ms = start_time.elapsed().as_millis() as u64;

		if !response.status.is_success() {
			return Err(anyhow::anyhow!(
				"DeepSeek API error {}: {}",
				response.status,
				response.body
			));
		}

		// Parse response as JSON Value first — gives us both the raw value for exchange logging
		// and a source for typed deserialization without parsing the body twice.
		let response_json: serde_json::Value = shared::parse_response(&response.body, params.api_key.as_ref())?;

		let deepseek_response: DeepSeekResponse = serde_json::from_value(response_json.clone()).map_err(|e| {
			shared::redact_error(
				anyhow::anyhow!(
					"DeepSeek API response deserialization error: {} — response: {}",
					e,
					shared::redact_text(&response_json.to_string(), params.api_key.as_ref())
						.chars()
						.take(500)
						.collect::<String>()
				),
				params.api_key.as_ref(),
			)
		})?;

		let response_for_exchange = response_json;

		let choice = deepseek_response
			.choices
			.into_iter()
			.next()
			.ok_or_else(|| anyhow::anyhow!("No choices in DeepSeek response"))?;

		let content = choice
			.message
			.content
			.as_ref()
			.and_then(|c| c.as_str())
			.unwrap_or_default()
			.to_string();

		// Extract tool calls from response
		let tool_calls: Option<Vec<crate::llm::types::ToolCall>> = choice.message.tool_calls.map(|calls| {
			calls
				.into_iter()
				.filter_map(|call| {
					if call.tool_type != "function" {
						tracing::warn!(
							"Unexpected tool type: {}",
							shared::redact_text(&call.tool_type, params.api_key.as_ref())
						);
						return None;
					}

					let arguments = shared::parse_tool_call_arguments_lossy(&call.function.arguments);

					Some(crate::llm::types::ToolCall {
						id: call.id,
						name: call.function.name,
						arguments,
					})
				})
				.collect()
		});

		// Create exchange record for logging
		let mut response_json = response_for_exchange;
		if let Some(ref tc) = tool_calls {
			shared::set_response_tool_calls(&mut response_json, tc, None);
		}

		let exchange = ProviderExchange::new(
			serde_json::to_value(&request)?,
			response_json,
			None, // Will be set below
			self.name(),
		);

		// Calculate cost with the provider pricing table
		let token_usage = if let Some(usage) = deepseek_response.usage {
			let completion_tokens = usage.completion_tokens;
			let total_tokens = usage.total_tokens;

			// Cache misses are billed at the input ("cache miss") rate, hits at the
			// much cheaper cache-read rate. {@see split_prompt_tokens} for why the
			// miss count is derived rather than read straight off the response.
			let (input_tokens_clean, cache_read_tokens) = split_prompt_tokens(&usage);

			// DeepSeek doesn't expose cache_write separately - it's included in cache_miss
			let cache_write_tokens = 0_u64;

			// ONE path for both the cached and uncached case: with zero hits this is
			// exactly the no-cache calculation, so the two can never drift apart.
			// Tier is picked from the pricing table active now (peak windows
			// 01:00-04:00 and 06:00-10:00 UTC Monday-Friday excluding Chinese public
			// holidays, off-peak — half price — otherwise).
			let pricing = pricing_table_at(std::time::SystemTime::now());
			let cost = calculate_cost_with_cache(
				pricing,
				&params.model,
				input_tokens_clean,
				cache_read_tokens,
				completion_tokens,
			);

			let reasoning_tokens = usage
				.completion_tokens_details
				.as_ref()
				.map(|details| details.reasoning_tokens)
				.unwrap_or(0);
			let (output_tokens, reasoning_tokens) = TokenUsage::split_output(completion_tokens, reasoning_tokens);

			Some(TokenUsage {
				input_tokens: input_tokens_clean, // CLEAN input (cache miss tokens)
				cache_read_tokens,                // Tokens read from cache
				cache_write_tokens,               // DeepSeek doesn't expose this (0)
				output_tokens,
				reasoning_tokens,
				total_tokens,
				cost,
				request_time_ms: Some(request_time_ms),
			})
		} else {
			None
		};

		// Update exchange with token usage
		let mut final_exchange = exchange;
		final_exchange.usage = token_usage.clone();

		// Extract thinking block from reasoning_content if present
		let thinking = choice.message.reasoning_content.as_ref().and_then(|reasoning| {
			if reasoning.trim().is_empty() {
				None
			} else {
				// Estimate tokens from content length (4 chars per token)
				let tokens = (reasoning.len() / 4) as u64;
				Some(crate::llm::types::ThinkingBlock {
					content: reasoning.clone(),
					tokens,
				})
			}
		});

		// Try to parse structured output if it was requested
		let structured_output = shared::parse_structured_output_from_text(&content);

		Ok(ProviderResponse {
			content,
			thinking,
			exchange: final_exchange,
			tool_calls,
			finish_reason: choice.finish_reason,
			structured_output,
			id: Some(deepseek_response.id),
		})
	}
}

#[cfg(test)]
#[path = "deepseek_tests.rs"]
mod tests;
