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

use super::shared::{self, CacheMarker};
use crate::llm::retry;
use crate::llm::traits::AiProvider;
use crate::llm::types::ReasoningEffort as Effort;
use crate::llm::types::{
	ChatCompletionParams, Message, ProviderExchange, ProviderResponse, ThinkingBlock, TokenUsage, ToolCall, ToolChoice,
};
use anyhow::Result;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy)]
pub(crate) struct OpenAiCompatConfig {
	pub provider_name: &'static str,
	pub usage_fallback_cost: Option<f64>,
	pub use_response_cost: bool,
	pub enforces_response_schema: bool,
	pub supports_required_tool_choice: bool,
	/// Send `parallel_tool_calls: true` with tool requests. False for hosts
	/// whose routing rejects the parameter.
	pub supports_parallel_tool_calls: bool,
	/// The longest marker the host takes. A cached message carries it on its
	/// last content part when it asks for that TTL, and the default one
	/// otherwise. `None` sends no marker, for hosts that cache implicitly or
	/// document none.
	pub cache_marker: Option<CacheMarker>,
}

pub(crate) fn get_optional_api_key(env_name: &str) -> String {
	super::shared::env_non_blank(env_name).unwrap_or_default()
}

pub(crate) fn get_api_url(env_name: &str, default_url: &str) -> String {
	super::shared::env_non_blank(env_name).unwrap_or_else(|_| default_url.to_string())
}

fn reasoning_effort_value(
	provider_name: &str,
	model: &str,
	effort: crate::llm::types::ReasoningEffort,
) -> &'static str {
	// Workers AI publishes each model's accepted levels in its catalog, which
	// is more specific than the low|medium|high the page schemas advertise.
	if provider_name.eq_ignore_ascii_case("cloudflare") {
		if let Some(value) = crate::llm::providers::cloudflare::catalog_reasoning_effort(model, effort) {
			return value;
		}
	}

	if let Some(levels) = hosted_effort_levels(provider_name, model) {
		return levels.value(effort);
	}

	match effort {
		crate::llm::types::ReasoningEffort::None => "none",
		crate::llm::types::ReasoningEffort::Low => "low",
		crate::llm::types::ReasoningEffort::Medium => "medium",
		crate::llm::types::ReasoningEffort::High => "high",
		// Meta Model API accepts "xhigh" as its ceiling ("none" is a 400):
		// map XHigh through instead of the generic downgrade.
		crate::llm::types::ReasoningEffort::XHigh if provider_name.eq_ignore_ascii_case("meta") => "xhigh",
		// Tinker maps the OpenAI ladder to floats and accepts "xhigh"
		// (0.99) as its ceiling, so keep XHigh instead of the generic
		// downgrade.
		crate::llm::types::ReasoningEffort::XHigh if provider_name.eq_ignore_ascii_case("tinker") => "xhigh",
		crate::llm::types::ReasoningEffort::XHigh => "high",
		// Ollama models without thinking metadata keep its compatibility
		// aliases, where "max" is the top level; listed models resolve through
		// `hosted_effort_levels` above.
		crate::llm::types::ReasoningEffort::Max if provider_name.eq_ignore_ascii_case("ollama") => "max",
		// Meta has no level above xhigh; collapse Max onto that ceiling.
		crate::llm::types::ReasoningEffort::Max if provider_name.eq_ignore_ascii_case("meta") => "xhigh",
		// Tinker has no level above xhigh; collapse Max onto that ceiling.
		crate::llm::types::ReasoningEffort::Max if provider_name.eq_ignore_ascii_case("tinker") => "xhigh",
		crate::llm::types::ReasoningEffort::Max => "high",
	}
}

fn is_alibaba_deepseek_v4(provider_name: &str, model: &str) -> bool {
	provider_name.eq_ignore_ascii_case("alibaba") && crate::llm::utils::contains_ignore_ascii_case(model, "deepseek-v4")
}

/// Model Studio's thinking-only Qwen3.7 Max snapshots (deep-thinking page,
/// Oct 2026) cannot stop thinking and document no effort level, so a request
/// for no reasoning leaves them at their default instead of sending a switch
/// they do not honour.
fn alibaba_thinking_only_without_levels(model: &str) -> bool {
	use crate::llm::utils::contains_ignore_ascii_case;

	contains_ignore_ascii_case(model, "qwen3.7-max-preview")
		|| contains_ignore_ascii_case(model, "qwen3.7-max-2026-05-17")
}

/// NVIDIA NIM Nemotron 3 (nemotron-3-super-120b-a12b reference, Oct 2026)
/// has no effort field: thinking is on by default and only
/// `chat_template_kwargs.enable_thinking=false` switches it off.
fn nvidia_nemotron_3(provider_name: &str, model: &str) -> bool {
	provider_name.eq_ignore_ascii_case("nvidia") && crate::llm::utils::contains_ignore_ascii_case(model, "nemotron-3")
}

/// The named effort levels a host accepts for one model, lowest first.
struct EffortLevels {
	levels: &'static [Effort],
	/// `reasoning_effort: "none"` switches thinking off. Without it a request
	/// for no reasoning sends nothing; models that cannot stop thinking are
	/// floored to their lowest level by `shared::supported_reasoning_effort`.
	none: bool,
}

impl EffortLevels {
	/// The level to send: `none` where the model takes it, otherwise the
	/// highest listed level not above the request, or the lowest listed one.
	/// Hosts resolve an unlisted name to the model default (often its top
	/// level), so an intermediate request must never reach them verbatim.
	fn value(&self, effort: Effort) -> &'static str {
		if effort == Effort::None && self.none {
			return "none";
		}
		let level = self
			.levels
			.iter()
			.rev()
			.copied()
			.find(|level| *level as u8 <= effort as u8)
			.or(self.levels.first().copied())
			.unwrap_or(effort);
		match level {
			Effort::None => "none",
			Effort::Low => "low",
			Effort::Medium => "medium",
			Effort::High => "high",
			Effort::XHigh => "xhigh",
			Effort::Max => "max",
		}
	}
}

const LOW_HIGH_MAX: &[Effort] = &[Effort::Low, Effort::High, Effort::Max];
const LOW_HIGH_XHIGH: &[Effort] = &[Effort::Low, Effort::High, Effort::XHigh];
const HIGH_MAX: &[Effort] = &[Effort::High, Effort::Max];
const LOW_MEDIUM: &[Effort] = &[Effort::Low, Effort::Medium];
const LOW_MEDIUM_HIGH: &[Effort] = &[Effort::Low, Effort::Medium, Effort::High];
const LOW_MEDIUM_XHIGH: &[Effort] = &[Effort::Low, Effort::Medium, Effort::XHigh];
const UP_TO_XHIGH: &[Effort] = &[Effort::Low, Effort::Medium, Effort::High, Effort::XHigh];
const FULL: &[Effort] = &[Effort::Low, Effort::Medium, Effort::High, Effort::XHigh, Effort::Max];

/// Reflection answers 400 to any earlier assistant turn without non-empty
/// `reasoning_content`, and Beam sometimes returns tool-call turns with none, so
/// one such turn would fail every later request. This text was accepted live
/// (2026-11-07), and Reflection's agent guide describes the same workaround.
const MISSING_REASONING_PLACEHOLDER: &str = "(no reasoning recorded)";

const fn levels(levels: &'static [Effort], none: bool) -> EffortLevels {
	EffortLevels { levels, none }
}

/// Per-model effort levels on hosts that validate `reasoning_effort` per
/// model, or resolve an unlisted name to the model default, so the generic
/// `low|medium|high` ladder is rejected, silently raised, or capped below a
/// supported `max`. Rows are `(host, model substring, levels)`; the first
/// match wins, so specific substrings precede their family. Host `opencode`
/// covers both the Zen and Go routers.
///
/// - Model Studio (GLM page, Sep 2026; glm-5.4 Dec 2026): an unsupported value
///   returns `invalid_parameter_error`. glm-5.4 and glm-5.3 accept only
///   `low|high|max`; glm-5.2
///   (and -fast-preview) the full ladder; glm-5.1 through `xhigh`. Older GLM
///   models are not listed, so they keep the generic ladder. Thinking is
///   switched off with `enable_thinking`, not a `none` level. DeepSeek V4
///   accepts the OpenAI-standard five values and owns the model-specific
///   collapse between them, so the caller's level passes verbatim.
///   qwen4-max (model page, Nov 2026) lists `low|high|xhigh`, default `high`.
/// - Ollama Cloud (`/api/show` thinking values, Oct 2026; docs.ollama.com
///   OpenAI compatibility): supported names apply exactly, unsupported names
///   resolve to the model default, and `"none"` requests no thinking. Live
///   (Oct 2026), `"none"` returned no reasoning on kimi-k3, glm-5.2 and
///   deepseek-v4.1-flash. Boolean-only models map any recognized level to
///   thinking on.
/// - Fireworks (chat-completions reference, Oct 2026): Qwen3.8, DeepSeek
///   V4/V4.1, GLM 5.2 and Kimi K3 collapse the five levels onto their own
///   tiers; DeepSeek V3.2 and GLM 4.5-5.1 are on/off. All of them take
///   `"none"`; gpt-oss and MiniMax M2 reject it and keep the generic ladder.
///   glm-5p3 and qwen3p8-2p4t-a95b are not in the reference; models.dev
///   lists their levels without an off toggle.
/// - NVIDIA NIM (z-ai-glm-5-3 reference: `low|high|max`, default `max`;
///   models.dev `nvidia` catalog, Oct 2026, for the other rows).
/// - OpenCode Zen/Go (models.dev `opencode`/`opencode-go`, Oct 2026; qwen4-max
///   Nov 2026). kimi-k3 was verified live: Go returns 400 "must be one of:
///   low, high, max".
/// - Cerebras (reasoning guide, Oct 2026): qwen-3.8-27b thinks at `high` by
///   default; `"none"` disables it. inkling-2-small (model page, Dec 2026)
///   takes all five levels and `"none"`.
/// - Groq (reasoning guide, Oct 2026): qwen3.8-27b takes `"none"` to disable
///   reasoning; `low|medium|high` enable it.
/// - WebWright (pricing page, Oct 2026): the Standard tier includes low and
///   medium reasoning only, and high-to-max requires Premium. The client
///   cannot see the account tier, so wren-r1 clamps to low/medium; higher
///   requests collapse onto `medium`.
/// - Reflection (reasoning guide, Nov 2026): Beam takes the five levels and
///   always reasons; `none` is a 400 (live, 2026-11-07).
/// - Google AI Studio (live, 2026-11-17): gemini-4-hydrogen takes `xhigh`,
///   which gemini-4-carbon and gemini-4-argon answer with a 400, so only
///   Hydrogen is listed. `none` is accepted there and cut thinking on a
///   one-line answer from 137 tokens to 40. gemini-helium (live, 2026-12-19)
///   answers 400 to `max`: "Valid values are: high, low, medium, minimal, none,
///   xhigh". Its second id, gemini-4-helium, answers the same (live, 2026-12-23).
const HOSTED_EFFORT_LEVELS: &[(&str, &str, EffortLevels)] = &[
	// AWS Ergo model card: all five levels, but none is rejected.
	("amazon", "amazon.ergo-1.0", levels(FULL, false)),
	("alibaba", "deepseek-v4", levels(FULL, true)),
	("alibaba", "glm-5.4", levels(LOW_HIGH_MAX, false)),
	("alibaba", "glm-5.3", levels(LOW_HIGH_MAX, false)),
	("alibaba", "glm-5.2", levels(FULL, true)),
	("alibaba", "glm-5.1", levels(UP_TO_XHIGH, true)),
	("alibaba", "qwen4-max", levels(LOW_HIGH_XHIGH, false)),
	("google-studio", "gemini-4-hydrogen", levels(UP_TO_XHIGH, true)),
	("google-studio", "gemini-helium", levels(UP_TO_XHIGH, true)),
	("google-studio", "gemini-4-helium", levels(UP_TO_XHIGH, true)),
	("ollama", "glm-5.3", levels(LOW_HIGH_MAX, false)),
	("ollama", "glm-5.2", levels(HIGH_MAX, true)),
	("ollama", "kimi-k3", levels(LOW_HIGH_MAX, true)),
	("ollama", "deepseek-v4", levels(LOW_HIGH_MAX, true)),
	("ollama", "gpt-oss", levels(LOW_MEDIUM_HIGH, true)),
	("ollama", "kimi-k2.6", levels(LOW_MEDIUM_HIGH, true)),
	("ollama", "kimi-k2.7", levels(LOW_MEDIUM_HIGH, true)),
	("ollama", "nemotron-3", levels(LOW_MEDIUM_HIGH, true)),
	("ollama", "gemma4", levels(LOW_MEDIUM_HIGH, true)),
	("ollama", "minimax-m2.7", levels(LOW_MEDIUM_HIGH, false)),
	("fireworks", "glm-5p3", levels(LOW_HIGH_MAX, false)),
	("fireworks", "glm-5p2", levels(FULL, true)),
	("fireworks", "glm-5p1", levels(LOW_MEDIUM_HIGH, true)),
	("fireworks", "glm-4p5", levels(LOW_MEDIUM_HIGH, true)),
	("fireworks", "glm-4p6", levels(LOW_MEDIUM_HIGH, true)),
	("fireworks", "glm-4p7", levels(LOW_MEDIUM_HIGH, true)),
	("fireworks", "qwen3p8-2p4t", levels(LOW_MEDIUM_XHIGH, false)),
	("fireworks", "qwen3p8", levels(FULL, true)),
	("fireworks", "deepseek-v4", levels(FULL, true)),
	("fireworks", "deepseek-v3p2", levels(LOW_MEDIUM_HIGH, true)),
	("fireworks", "kimi-k3", levels(FULL, true)),
	("nvidia", "glm-5.3", levels(LOW_HIGH_MAX, false)),
	("nvidia", "deepseek-v4.1", levels(LOW_HIGH_MAX, true)),
	("nvidia", "deepseek-v4", levels(HIGH_MAX, true)),
	("nvidia", "kimi-k3", levels(LOW_HIGH_MAX, false)),
	("opencode", "kimi-k3", levels(LOW_HIGH_MAX, false)),
	("opencode", "glm-5.3", levels(LOW_HIGH_MAX, false)),
	("opencode", "glm-5.2", levels(HIGH_MAX, false)),
	("opencode", "deepseek-v4-pro", levels(HIGH_MAX, false)),
	("opencode", "deepseek-v4", levels(LOW_HIGH_MAX, false)),
	("opencode", "qwen3.8", levels(LOW_MEDIUM_XHIGH, false)),
	("opencode", "qwen4-max", levels(LOW_HIGH_XHIGH, false)),
	("cerebras", "qwen-3.8", levels(LOW_MEDIUM_HIGH, true)),
	("cerebras", "inkling-2-small", levels(FULL, true)),
	("groq", "qwen3.8", levels(LOW_MEDIUM_HIGH, true)),
	("webwright", "wren-r1", levels(LOW_MEDIUM, false)),
	("reflection", "beam", levels(FULL, false)),
];

fn hosted_effort_levels(provider_name: &str, model: &str) -> Option<&'static EffortLevels> {
	HOSTED_EFFORT_LEVELS
		.iter()
		.find(|(host, pattern, _)| {
			let host_matches = if *host == "opencode" {
				provider_name.starts_with("opencode")
			} else {
				provider_name.eq_ignore_ascii_case(host)
			};
			host_matches && crate::llm::utils::contains_ignore_ascii_case(model, pattern)
		})
		.map(|(_, _, levels)| levels)
}

pub(crate) fn openai_tool_choice_value(choice: Option<&ToolChoice>) -> serde_json::Value {
	match choice {
		Some(ToolChoice::Required) => serde_json::json!("required"),
		Some(ToolChoice::None) => serde_json::json!("none"),
		Some(ToolChoice::Function(name)) => serde_json::json!({
			"type": "function",
			"function": {"name": name}
		}),
		Some(ToolChoice::Auto) | None => serde_json::json!("auto"),
	}
}

pub(crate) async fn chat_completion(
	config: OpenAiCompatConfig,
	api_key: String,
	api_url: String,
	params: ChatCompletionParams,
) -> Result<ProviderResponse> {
	crate::llm::schema_enforcement::chat_completion_enforced(
		&OpenAiCompatTransport {
			config,
			api_key,
			api_url,
		},
		params,
	)
	.await
}

struct OpenAiCompatTransport {
	config: OpenAiCompatConfig,
	api_key: String,
	api_url: String,
}

#[async_trait::async_trait]
impl AiProvider for OpenAiCompatTransport {
	fn name(&self) -> &str {
		self.config.provider_name
	}

	fn supports_model(&self, model: &str) -> bool {
		!model.is_empty()
	}

	fn get_api_key(&self) -> Result<String> {
		Ok(self.api_key.clone())
	}

	fn enforces_response_schema(&self, _model: &str) -> bool {
		self.config.enforces_response_schema
	}

	fn supports_required_tool_choice(&self, _model: &str) -> bool {
		self.config.supports_required_tool_choice
	}

	async fn chat_completion(&self, params: ChatCompletionParams) -> Result<ProviderResponse> {
		chat_completion_raw(self.config, self.api_key.clone(), self.api_url.clone(), None, params).await
	}

	async fn chat_completion_with_tool_choice(
		&self,
		params: ChatCompletionParams,
		tool_choice: ToolChoice,
	) -> Result<ProviderResponse> {
		chat_completion_raw(
			self.config,
			self.api_key.clone(),
			self.api_url.clone(),
			Some(tool_choice),
			params,
		)
		.await
	}
}

async fn chat_completion_raw(
	config: OpenAiCompatConfig,
	api_key: String,
	api_url: String,
	tool_choice: Option<ToolChoice>,
	params: ChatCompletionParams,
) -> Result<ProviderResponse> {
	let messages = convert_messages(
		&params.messages,
		config.provider_name,
		&params.model,
		config.cache_marker,
	);

	let mut request_body = serde_json::json!({
		"model": params.model,
		"messages": messages,
	});

	if params.max_tokens > 0 {
		request_body["max_tokens"] = serde_json::json!(params.max_tokens);
	}

	// `keep_alive` is an Ollama extension to this API. Sending it pins the unload
	// timer to the TTL `OllamaProvider::keepalive_policy` pings against, whatever
	// the server's default is.
	if config.provider_name == "ollama" {
		request_body["keep_alive"] =
			serde_json::json!(crate::llm::config::CacheTTL::from_long_cache_flag(params.use_long_cache).to_string());
	}

	// Pass-through reasoning_effort as a top-level OpenAI-compat field.
	// Many providers (NVIDIA, Cerebras, Together, Groq, Fireworks, Cloudflare, Featherless,
	// OpenRouter, OctoHub, Google Vertex via OpenAI-compat) accept the standard
	// `reasoning_effort` parameter with values: "low" | "medium" | "high".
	// Providers that don't recognize it will ignore it.
	apply_reasoning_effort(
		&mut request_body,
		config.provider_name,
		&params.model,
		params.reasoning_effort,
	);
	apply_cache_mode(
		&mut request_body,
		config.provider_name,
		&params.model,
		params.cache_mode,
	);

	if let Some(tools) = &params.tools {
		if !tools.is_empty() {
			let mut sorted_tools = tools.clone();
			sorted_tools.sort_by(|a, b| a.name.cmp(&b.name));

			let openai_tools = sorted_tools
				.iter()
				.map(|f| {
					serde_json::json!({
						"type": "function",
						"function": {
							"name": f.name,
							"description": f.description,
							"parameters": f.parameters
						}
					})
				})
				.collect::<Vec<_>>();

			request_body["tools"] = serde_json::json!(openai_tools);
			request_body["tool_choice"] = openai_tool_choice_value(tool_choice.as_ref());
			// Explicit: ensures proxied backends honor parallel function calling
			// rather than falling back to their own defaults (which may differ).
			if config.supports_parallel_tool_calls {
				request_body["parallel_tool_calls"] = serde_json::json!(true);
			}
		}
	}

	if let Some(response_format) = &params.response_format {
		apply_response_format(&mut request_body, config.provider_name, &params.model, response_format);
	}

	configure_streaming(config.provider_name, &api_url, &mut request_body)?;
	execute_request(config, api_key, api_url, request_body, params).await
}

// Provider evidence and exceptions: AGENTS.md, HTTP and internal streaming.
fn configure_streaming(provider: &str, api_url: &str, request: &mut serde_json::Value) -> Result<()> {
	let include_usage = match provider {
		"alibaba" | "amazon" | "byteplus" | "fireworks" | "google-studio" | "google-vertex" | "groq" | "inception"
		| "isoquant" | "local" | "minimax" | "nvidia" | "ollama" | "opencode-zen" | "opencode-go" | "meta"
		| "reflection" => true,
		"cerebras" | "cloudflare" | "featherless" | "xiaomi" => false,
		// No verified streaming contract for these endpoints yet.
		"tinker" | "webwright" | "hetzner" => return Ok(()),
		_ => anyhow::bail!("Missing streaming policy for provider {provider}"),
	};
	let native_ollama = matches!(provider, "ollama" | "local")
		&& reqwest::Url::parse(api_url)?.path().trim_end_matches('/') == "/api/chat";
	let buffered = native_ollama
		|| (provider == "cerebras" && request["response_format"]["type"] == "json_object")
		|| (provider == "groq" && request["response_format"]["type"] == "json_schema");
	request["stream"] = serde_json::json!(!buffered);
	if !buffered && include_usage {
		request["stream_options"] = serde_json::json!({"include_usage": true});
	}
	Ok(())
}

/// Turns off cache writes for one request to a Gemini 4 model on AI Studio.
///
/// Probed live on Jan 2, 2027 with `gemini-4-hydrogen` on the OpenAI-compatible
/// endpoint: `extra_body.google.cache_control` took `{"mode": "off"}` and
/// `{"mode": "auto"}` (HTTP 200) and refused an unknown mode (HTTP 400, naming
/// `RequestCacheControl.Mode`); the same object at the top level of the body was
/// refused as an unknown field (HTTP 400). `gemini-helium`, `gemini-4-neon` and
/// `gemini-4-carbon` took `off` as well. Google documents the setting for its
/// Interactions API and says it takes effect on January 12, 2027
/// (<https://ai.google.dev/gemini-api/docs/caching#opt-out-cache-writes>).
/// Vertex is left out: its endpoint was not probed.
fn apply_cache_mode(
	request_body: &mut serde_json::Value,
	provider_name: &str,
	model: &str,
	cache_mode: Option<crate::llm::types::CacheMode>,
) {
	let gemini_4_on_studio = provider_name == "google-studio"
		&& crate::llm::utils::is_gemini_4_generation(&crate::llm::utils::normalize_model_name(model));
	if gemini_4_on_studio && cache_mode == Some(crate::llm::types::CacheMode::Off) {
		request_body["extra_body"]["google"]["cache_control"] = serde_json::json!({ "mode": "off" });
	}
}

fn apply_reasoning_effort(
	request_body: &mut serde_json::Value,
	provider_name: &str,
	model: &str,
	effort: Option<crate::llm::types::ReasoningEffort>,
) {
	use crate::llm::types::ReasoningEffort;

	if uses_google_thought_summaries(provider_name, model) {
		// Google requires thinking_level, not a numeric thinking_budget, for these models.
		// Explicit no-thinking selects its lowest level; omission keeps the default.
		// https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/migrate/openai/overview
		let mut thinking_config = serde_json::json!({ "include_thoughts": true });
		if let Some(effort) = effort {
			let level = match effort {
				ReasoningEffort::None | ReasoningEffort::Low => "low",
				ReasoningEffort::Medium => "medium",
				ReasoningEffort::High | ReasoningEffort::XHigh | ReasoningEffort::Max => "high",
			};
			thinking_config["thinking_level"] = serde_json::json!(level);
		}
		let mut google = serde_json::json!({ "thinking_config": thinking_config });
		if provider_name.eq_ignore_ascii_case("google-vertex") {
			google["thought_tag_marker"] = serde_json::json!(google_thought_tag(provider_name));
		}
		request_body["extra_body"] = serde_json::json!({ "google": google });
		return;
	}

	// Xiaomi MiMo has no effort ladder (deep-thinking page, Oct 2026):
	// `thinking.type` is its only reasoning switch, on by default.
	if provider_name.eq_ignore_ascii_case("xiaomi") {
		if let Some(effort) = effort {
			let thinking_type = if effort == ReasoningEffort::None {
				"disabled"
			} else {
				"enabled"
			};
			request_body["thinking"] = serde_json::json!({ "type": thinking_type });
		}
		return;
	}

	// Tinker's Nemotron 3 and 3.5 models take `reasoning_effort` as a boolean and
	// answer 400 to any level name ("This model accepts true or false"); gpt-oss and
	// Inkling take the names and reject a boolean (live, 2026-11-07).
	if provider_name.eq_ignore_ascii_case("tinker") && crate::llm::utils::contains_ignore_ascii_case(model, "nemotron")
	{
		if let Some(effort) = effort {
			request_body["reasoning_effort"] = serde_json::json!(effort != ReasoningEffort::None);
		}
		return;
	}

	// Isoquant lists each model's levels in its catalog and answers 400 to any
	// other, so the generic ladder below cannot reach it.
	if provider_name.eq_ignore_ascii_case("isoquant") {
		if let Some(value) =
			effort.and_then(|effort| crate::llm::providers::isoquant::reasoning_effort_value(model, effort))
		{
			request_body["reasoning_effort"] = serde_json::json!(value);
		}
		return;
	}
	// MiniMax's compatible endpoint documents a switch per model: M4 and M3.1-Flash
	// take `reasoning_effort` but cannot turn thinking off; M3 takes only `thinking`.
	if provider_name.eq_ignore_ascii_case("minimax") {
		super::minimax::openai_thinking(model, effort, request_body);
		return;
	}

	match effort.map(|effort| shared::supported_reasoning_effort(provider_name, model, effort)) {
		Some(ReasoningEffort::None) => {
			// Thinking off. Model Studio's hybrid models (DeepSeek V4, GLM, Qwen3)
			// think by default and only `enable_thinking=false` stops it. Workers
			// AI resolves the request against its catalog: "none" where a model
			// lists it, otherwise the model's lowest level. Hosts with a "none"
			// level for the model (`hosted_effort_levels`) get it, and NVIDIA's
			// Nemotron 3 switches thinking off through its chat template. Other
			// OpenAI-compatible hosts have no switch: nothing is sent, as for an
			// unset effort — sending "none" to a host that validates the ladder
			// is a 400 (Meta, Fireworks gpt-oss), and the default there is no
			// thinking anyway.
			if provider_name.eq_ignore_ascii_case("alibaba") {
				if !alibaba_thinking_only_without_levels(model) {
					request_body["enable_thinking"] = serde_json::json!(false);
				}
			} else if provider_name.eq_ignore_ascii_case("cloudflare") {
				if let Some(value) =
					crate::llm::providers::cloudflare::catalog_reasoning_effort(model, ReasoningEffort::None)
				{
					request_body["reasoning_effort"] = serde_json::json!(value);
				}
			} else if hosted_effort_levels(provider_name, model).is_some_and(|levels| levels.none) {
				request_body["reasoning_effort"] = serde_json::json!("none");
			} else if nvidia_nemotron_3(provider_name, model) {
				request_body["chat_template_kwargs"] = serde_json::json!({ "enable_thinking": false });
			}
		}
		Some(effort) => {
			let s = reasoning_effort_value(provider_name, model, effort);
			request_body["reasoning_effort"] = serde_json::json!(s);
			// DeepSeek V4 is a hybrid-thinking family. An explicit effort means
			// the caller selected thinking, so preserve that intent on Model
			// Studio rather than relying only on the moving alias' current default.
			if is_alibaba_deepseek_v4(provider_name, model) {
				request_body["enable_thinking"] = serde_json::json!(true);
			}
		}
		None => {}
	}
}

fn apply_response_format(
	request_body: &mut serde_json::Value,
	provider_name: &str,
	model: &str,
	response_format: &crate::llm::types::StructuredOutputRequest,
) {
	// Ollama and local servers use a top-level "format" key instead of
	// "response_format": "json" for object mode, or the schema itself.
	let is_ollama_like = provider_name.eq_ignore_ascii_case("ollama") || provider_name.eq_ignore_ascii_case("local");

	match &response_format.format {
		crate::llm::types::OutputFormat::Json => {
			if is_ollama_like {
				request_body["format"] = serde_json::json!("json");
			} else {
				request_body["response_format"] = serde_json::json!({
					"type": "json_object"
				});
				// Model Studio rejects json_object requests unless the word
				// "JSON" appears somewhere in the messages.
				if provider_name.eq_ignore_ascii_case("alibaba") {
					if let Some(messages) = request_body["messages"].as_array_mut() {
						messages.push(serde_json::json!({
							"role": "system",
							"content": "Respond with a single JSON object."
						}));
					}
				}
			}
		}
		crate::llm::types::OutputFormat::JsonSchema => {
			if is_ollama_like {
				if let Some(schema) = &response_format.schema {
					request_body["format"] = schema.clone();
				} else {
					request_body["format"] = serde_json::json!("json");
				}
			} else if is_alibaba_deepseek_v4(provider_name, model) {
				// Model Studio exposes JSON Object, not JSON Schema, for
				// DeepSeek V4. Keep the requested schema in prompt guidance;
				// schema_enforcement validates it locally and fails closed when
				// guidance is ignored.
				if let Some(schema) = &response_format.schema {
					request_body["response_format"] = serde_json::json!({
						"type": "json_object"
					});
					if let Some(messages) = request_body["messages"].as_array_mut() {
						messages.push(serde_json::json!({
                            "role": "system",
                            "content": format!(
                                "When you produce the final answer, return one JSON object that conforms exactly to this JSON schema, with no markdown fences or trailing prose:\n{schema}"
                            )
                        }));
					}
				}
			} else if let Some(schema) = &response_format.schema {
				// Strict structured outputs need additionalProperties:false on
				// every nested object (no-op unless mode is Strict).
				let schema = crate::llm::utils::normalize_strict_schema(schema, response_format.mode);

				let mut format_obj = serde_json::json!({
					"type": "json_schema",
					"json_schema": {
						"name": "response",
						"schema": schema
					}
				});

				if matches!(response_format.mode, crate::llm::types::ResponseMode::Strict) {
					format_obj["json_schema"]["strict"] = serde_json::json!(true);
				}

				request_body["response_format"] = format_obj;
			}
		}
	}
}

#[derive(Serialize, Deserialize, Debug)]
struct OpenAiCompatMessage {
	role: String,
	#[serde(skip_serializing_if = "Option::is_none")]
	extra_content: Option<serde_json::Value>,
	#[serde(skip_serializing_if = "Option::is_none")]
	content: Option<serde_json::Value>,
	#[serde(skip_serializing_if = "Option::is_none")]
	tool_calls: Option<Vec<OpenAiCompatToolCall>>,
	#[serde(skip_serializing_if = "Option::is_none")]
	tool_call_id: Option<String>,
	/// Ollama's OpenAI compatibility layer maps this field to its native
	/// `message.thinking` value. Replaying it is required by Kimi models that
	/// preserve reasoning across turns.
	#[serde(skip_serializing_if = "Option::is_none")]
	reasoning: Option<String>,
	/// Model Studio's continuation field. Its GLM models read prior assistant
	/// reasoning back under this exact key.
	#[serde(skip_serializing_if = "Option::is_none")]
	reasoning_content: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
struct OpenAiCompatToolCall {
	id: String,
	#[serde(rename = "type")]
	tool_type: String,
	function: OpenAiCompatFunction,
	/// Gemini thought signatures (`extra_content.google.thought_signature`).
	/// Gemini 3 rejects replayed tool-call turns that omit them, so this field
	/// must round-trip through history.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	extra_content: Option<serde_json::Value>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
struct OpenAiCompatFunction {
	name: String,
	arguments: String,
}

#[derive(Deserialize, Debug)]
struct OpenAiCompatResponse {
	#[serde(default)]
	id: Option<String>,
	#[serde(default)]
	choices: Vec<OpenAiCompatChoice>,
	#[serde(default)]
	usage: Option<OpenAiCompatUsage>,
	#[serde(default)]
	message: Option<OpenAiCompatResponseMessage>,
	#[serde(default)]
	prompt_eval_count: Option<u64>,
	#[serde(default)]
	eval_count: Option<u64>,
	#[serde(default)]
	done_reason: Option<String>,
}

#[derive(Deserialize, Debug)]
struct OpenAiCompatChoice {
	message: OpenAiCompatResponseMessage,
	#[serde(default)]
	finish_reason: Option<String>,
}

#[derive(Deserialize, Debug, Clone)]
struct OpenAiCompatResponseMessage {
	#[serde(default)]
	content: Option<String>,
	#[serde(default)]
	refusal: Option<String>,
	#[serde(default)]
	tool_calls: Option<Vec<OpenAiCompatToolCall>>,
	#[serde(default)]
	reasoning_details: Option<serde_json::Value>,
	/// OpenAI-compatible reasoning text. Ollama emits `reasoning`; Kimi/vLLM
	/// deployments commonly emit `reasoning_content`; Ollama's native chat
	/// response uses `thinking`.
	#[serde(default)]
	reasoning: Option<String>,
	#[serde(default)]
	reasoning_content: Option<String>,
	#[serde(default)]
	thinking: Option<String>,
}

#[derive(Deserialize, Debug)]
struct OpenAiCompatUsage {
	#[serde(default)]
	input_tokens: Option<u64>,
	#[serde(default)]
	prompt_tokens: Option<u64>,
	#[serde(default)]
	completion_tokens: Option<u64>,
	#[serde(default)]
	output_tokens: Option<u64>,
	#[serde(default)]
	total_tokens: Option<u64>,
	#[serde(default)]
	reasoning_tokens: Option<u64>,
	#[serde(default)]
	completion_tokens_details: Option<CompletionTokensDetails>,
	#[serde(default)]
	prompt_tokens_details: Option<PromptTokensDetails>,
	#[serde(default)]
	total_cost: Option<f64>,
	#[serde(default)]
	cost: Option<f64>,
	#[serde(default)]
	prompt_cost: Option<f64>,
	#[serde(default)]
	completion_cost: Option<f64>,
}

#[derive(Deserialize, Debug)]
struct CompletionTokensDetails {
	#[serde(default)]
	reasoning_tokens: u64,
}

#[derive(Deserialize, Debug)]
struct PromptTokensDetails {
	#[serde(default)]
	cached_tokens: u64,
	/// Model Studio's explicit-cache write, counted inside `prompt_tokens`.
	#[serde(default)]
	cache_creation_input_tokens: u64,
}

/// Text content with the cache marker on its last part. Content without text
/// stays as it is: a marker needs a block to sit on.
fn mark_cache_breakpoint(content: serde_json::Value, marker: CacheMarker) -> serde_json::Value {
	let mut parts = match content {
		serde_json::Value::String(text) if !text.trim().is_empty() => {
			vec![serde_json::json!({ "type": "text", "text": text })]
		}
		serde_json::Value::Array(parts) if !parts.is_empty() => parts,
		other => return other,
	};
	if let Some(last) = parts.last_mut() {
		last["cache_control"] = marker.value();
	}
	serde_json::Value::Array(parts)
}

fn convert_messages(
	messages: &[Message],
	provider_name: &str,
	model: &str,
	cache_marker: Option<CacheMarker>,
) -> Vec<OpenAiCompatMessage> {
	let messages = shared::chat_completion_messages(messages);
	let messages = messages.as_ref();
	let mut result = Vec::new();

	// Reasoning replay is per-request context the provider re-renders (and bills)
	// every call on cache-less endpoints, so only the trailing assistant message —
	// the chain the model is continuing — carries it. Kimi models are the
	// exception: they require their reasoning preserved across every turn.
	let last_assistant = messages.iter().rposition(|m| m.role == "assistant");
	let replays_reasoning = |idx: usize| {
		provider_name.eq_ignore_ascii_case("ollama")
			&& (Some(idx) == last_assistant || crate::llm::providers::moonshot::preserves_historical_thinking(model))
	};
	// Xiaomi MiMo returns 400 when a thinking-mode tool-call turn comes back
	// without its `reasoning_content`, and recommends replaying every turn's.
	// Isoquant's tool-calling guide asks to preserve returned reasoning.
	let requires_reasoning_content = provider_name.eq_ignore_ascii_case("reflection");
	let replays_reasoning_content = (provider_name.eq_ignore_ascii_case("alibaba")
		&& crate::llm::providers::alibaba::preserves_historical_thinking(model))
		|| provider_name.eq_ignore_ascii_case("xiaomi")
		|| provider_name.eq_ignore_ascii_case("isoquant")
		|| requires_reasoning_content;
	let reasoning_content_of = |message: &crate::llm::types::Message| {
		if !replays_reasoning_content {
			return None;
		}
		let reasoning = message.thinking.as_ref().map(|t| t.content.clone());
		if requires_reasoning_content {
			reasoning
				.filter(|content| !content.trim().is_empty())
				.or_else(|| Some(MISSING_REASONING_PLACEHOLDER.to_string()))
		} else {
			reasoning
		}
	};

	for (msg_idx, message) in messages.iter().enumerate() {
		let extra_content = message
			.provider_items
			.as_ref()
			.filter(|items| items["provider"] == provider_name && message.role == "assistant")
			.and_then(|items| items["items"][0].get("extra_content"))
			.cloned();
		let converted_before = result.len();
		match message.role.as_str() {
			"tool" => {
				result.push(OpenAiCompatMessage {
					role: message.role.clone(),
					extra_content,
					content: Some(serde_json::json!(message.content)),
					tool_calls: None,
					tool_call_id: message.tool_call_id.clone(),
					reasoning: None,
					reasoning_content: None,
				});
			}
			"assistant" if message.tool_calls.is_some() => {
				let content = if !message.content.trim().is_empty() {
					Some(serde_json::json!(message.content))
				} else {
					None
				};

				let tool_calls = if let Ok(generic_calls) = serde_json::from_value::<
					Vec<crate::llm::tool_calls::GenericToolCall>,
				>(message.tool_calls.clone().unwrap_or_default())
				{
					Some(
						generic_calls
							.iter()
							.map(|tc| OpenAiCompatToolCall {
								id: tc.id.clone(),
								tool_type: "function".to_string(),
								function: OpenAiCompatFunction {
									name: tc.name.clone(),
									arguments: serde_json::to_string(&tc.arguments).unwrap_or_default(),
								},
								extra_content: tc.meta.as_ref().and_then(|m| m.get("extra_content")).cloned(),
							})
							.collect(),
					)
				} else {
					None
				};

				result.push(OpenAiCompatMessage {
					role: "assistant".to_string(),
					extra_content,
					content,
					tool_calls,
					tool_call_id: None,
					reasoning: if replays_reasoning(msg_idx) {
						message.thinking.as_ref().map(|t| t.content.clone())
					} else {
						None
					},
					reasoning_content: reasoning_content_of(message),
				});
			}
			"user" | "assistant" | "system" => {
				let has_images = message.images.as_ref().is_some_and(|imgs| !imgs.is_empty());
				let has_videos = message.videos.as_ref().is_some_and(|vids| !vids.is_empty());

				let content = if has_images || has_videos {
					let mut content_parts = vec![serde_json::json!({
						"type": "text",
						"text": message.content
					})];

					if let Some(images) = &message.images {
						for image in images {
							let url = match &image.data {
								crate::llm::types::ImageData::Base64(data) => {
									format!("data:{};base64,{}", image.media_type, data)
								}
								crate::llm::types::ImageData::Url(u) => u.clone(),
							};
							content_parts.push(serde_json::json!({
								"type": "image_url",
								"image_url": {
									"url": url
								}
							}));
						}
					}

					if let Some(videos) = &message.videos {
						for video in videos {
							let url = match &video.data {
								crate::llm::types::VideoData::Base64(data) => {
									format!("data:{};base64,{}", video.media_type, data)
								}
								crate::llm::types::VideoData::Url(u) => u.clone(),
							};
							content_parts.push(serde_json::json!({
								"type": "video_url",
								"video_url": {
									"url": url
								}
							}));
						}
					}

					Some(serde_json::json!(content_parts))
				} else {
					Some(serde_json::json!(message.content))
				};

				result.push(OpenAiCompatMessage {
					role: message.role.clone(),
					extra_content,
					content,
					tool_calls: None,
					tool_call_id: None,
					reasoning: if message.role == "assistant" && replays_reasoning(msg_idx) {
						message.thinking.as_ref().map(|t| t.content.clone())
					} else {
						None
					},
					reasoning_content: if message.role == "assistant" {
						reasoning_content_of(message)
					} else {
						None
					},
				});
			}
			_ => {
				tracing::warn!("Unknown message role: {}", message.role);
			}
		}
		if let Some(marker) = cache_marker.filter(|_| message.cached) {
			if let Some(converted) = result[converted_before..].last_mut() {
				converted.content = converted
					.content
					.take()
					.map(|content| mark_cache_breakpoint(content, marker.for_block(message.cache_ttl.as_deref())));
			}
		}
	}

	result
}

fn extract_thinking(message: &OpenAiCompatResponseMessage) -> Option<ThinkingBlock> {
	let plain_text = message
		.reasoning_content
		.as_ref()
		.or(message.reasoning.as_ref())
		.or(message.thinking.as_ref());

	if let Some(content) = plain_text {
		return Some(ThinkingBlock {
			content: content.clone(),
			tokens: (content.len() / 4) as u64,
		});
	}

	message.reasoning_details.as_ref().and_then(|details| {
		let texts = details
			.as_array()?
			.iter()
			.filter_map(|item| item.get("text").and_then(serde_json::Value::as_str))
			.collect::<Vec<_>>();
		let content = texts.join("\n\n");
		(!texts.is_empty()).then_some(ThinkingBlock {
			tokens: (content.len() / 4) as u64,
			content,
		})
	})
}

fn is_google(provider_name: &str) -> bool {
	provider_name.eq_ignore_ascii_case("google-studio") || provider_name.eq_ignore_ascii_case("google-vertex")
}

fn uses_google_thought_summaries(provider_name: &str, model: &str) -> bool {
	(is_google(provider_name) && crate::llm::utils::contains_ignore_ascii_case(model, "gemini-4-argon"))
		|| (provider_name.eq_ignore_ascii_case("google-studio") && model.eq_ignore_ascii_case("gemini-4-carbon"))
}

/// Vertex wraps Argon thoughts in the tag its `thought_tag_marker` names. AI Studio
/// answers 400 to that field ("Cannot find field", live 2026-11-30) and always
/// wraps thoughts in `<thought>`.
fn google_thought_tag(provider_name: &str) -> &'static str {
	if provider_name.eq_ignore_ascii_case("google-vertex") {
		"think"
	} else {
		"thought"
	}
}

fn extract_google_thoughts(
	content: &str,
	finish_reason: Option<&str>,
	tag: &str,
) -> Result<(String, Option<ThinkingBlock>)> {
	let (open, close) = (format!("<{tag}>"), format!("</{tag}>"));
	let mut remaining = content;
	let mut answer = String::new();
	let mut thoughts = Vec::new();
	while let Some((before, after)) = remaining.split_once(open.as_str()) {
		answer.push_str(before);
		if let Some((thought, rest)) = after.split_once(close.as_str()) {
			thoughts.push(thought);
			remaining = rest;
		} else {
			anyhow::ensure!(
				finish_reason == Some("length"),
				"Google response contains an unclosed thought tag"
			);
			thoughts.push(after);
			remaining = "";
		}
	}
	answer.push_str(remaining);
	let thinking = (!thoughts.is_empty()).then(|| ThinkingBlock::new(&thoughts.join("\n\n")));
	Ok((answer, thinking))
}

pub(super) fn build_http_request(
	api_key: &str,
	api_url: &str,
	request_body: &serde_json::Value,
) -> reqwest::RequestBuilder {
	let request = shared::http_client()
		.post(api_url)
		.header("Content-Type", "application/json")
		.json(request_body);
	if api_key.is_empty() {
		request
	} else {
		request.bearer_auth(api_key)
	}
}

async fn execute_request(
	config: OpenAiCompatConfig,
	api_key: String,
	api_url: String,
	request_body: serde_json::Value,
	params: ChatCompletionParams,
) -> Result<ProviderResponse> {
	let start_time = std::time::Instant::now();
	let request_timeout = params.request_timeout;
	let stream_timeout = params.stream_timeout;

	let response = retry::retry_provider_request(
		|| {
			let api_key = api_key.clone();
			let api_url = api_url.clone();
			let request_body = request_body.clone();
			let provider_name = config.provider_name.to_string();
			let extra_headers = params.extra_headers.clone();

			Box::pin(async move {
				let request = build_http_request(&api_key, &api_url, &request_body);

				let captured = if request_body["stream"] == true {
					super::streaming::send_and_read(
						request,
						request_timeout,
						stream_timeout,
						extra_headers.as_ref(),
						super::streaming::Format::Chat,
					)
					.await?
				} else {
					shared::send_and_read(request, request_timeout, extra_headers.as_ref()).await?
				};

				// Return Err for retryable HTTP errors so the retry loop catches them
				if retry::is_retryable_status(captured.status.as_u16()) {
					return Err(retry::retryable_status_error(
						&captured,
						format!("{} API error {}: {}", provider_name, captured.status, captured.body),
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
			"{} API error {}: {}",
			config.provider_name,
			response.status,
			response.body
		));
	}

	let api_response: OpenAiCompatResponse = shared::parse_response(&response.body, params.api_key.as_ref())?;

	let (message, finish_reason) = if let Some(choice) = api_response.choices.into_iter().next() {
		(choice.message, choice.finish_reason)
	} else if let Some(message) = api_response.message.clone() {
		(message, api_response.done_reason.clone())
	} else {
		return Err(anyhow::anyhow!("No choices/message in response"));
	};

	let content = match message.content.as_deref() {
		Some(c) if !c.is_empty() => c.to_string(),
		_ => message.refusal.clone().unwrap_or_default(),
	};

	let reasoning_details = &message.reasoning_details;
	let (content, mut thinking) = if uses_google_thought_summaries(config.provider_name, &params.model) {
		let (content, tagged_thinking) = extract_google_thoughts(
			&content,
			finish_reason.as_deref(),
			google_thought_tag(config.provider_name),
		)?;
		(content, tagged_thinking.or_else(|| extract_thinking(&message)))
	} else {
		(content, extract_thinking(&message))
	};

	// Per-call extra_content (Gemini thought signatures), filtered the same way
	// as the conversion below so indexes stay aligned with `tool_calls`.
	let tool_call_extras: Vec<Option<serde_json::Value>> = message
		.tool_calls
		.as_ref()
		.map(|calls| {
			calls
				.iter()
				.filter(|c| c.tool_type == "function")
				.map(|c| c.extra_content.clone())
				.collect()
		})
		.unwrap_or_default();

	let tool_calls: Option<Vec<ToolCall>> = message.tool_calls.map(|calls| {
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

				let arguments: serde_json::Value =
					serde_json::from_str(&call.function.arguments).unwrap_or(serde_json::json!({}));

				Some(ToolCall {
					id: call.id,
					name: call.function.name,
					arguments,
				})
			})
			.collect()
	});

	// Gemini's stream ends a tool-call turn with "stop" while its buffered reply to
	// the same request says "tool_calls" (AI Studio, gemini-4-neon, live 2026-11-30).
	// Callers decide from finish_reason whether to run the tools, so keep the
	// buffered value.
	let finish_reason = if is_google(config.provider_name)
		&& finish_reason.as_deref() == Some("stop")
		&& tool_calls.as_ref().is_some_and(|calls| !calls.is_empty())
	{
		Some("tool_calls".to_string())
	} else {
		finish_reason
	};

	let input_tokens = api_response
		.usage
		.as_ref()
		.and_then(|u| u.input_tokens.or(u.prompt_tokens))
		.or(api_response.prompt_eval_count)
		.unwrap_or(0);

	let output_tokens = api_response
		.usage
		.as_ref()
		.and_then(|u| u.completion_tokens.or(u.output_tokens))
		.or(api_response.eval_count)
		.unwrap_or(0);

	let total_tokens = api_response
		.usage
		.as_ref()
		.and_then(|u| u.total_tokens)
		.unwrap_or(input_tokens.saturating_add(output_tokens));

	let (cache_read_tokens, cache_write_tokens) = api_response
		.usage
		.as_ref()
		.and_then(|u| u.prompt_tokens_details.as_ref())
		.map_or((0, 0), |d| (d.cached_tokens, d.cache_creation_input_tokens));

	let reasoning_tokens = api_response
		.usage
		.as_ref()
		.and_then(|u| {
			u.reasoning_tokens
				.or(u.completion_tokens_details.as_ref().map(|d| d.reasoning_tokens))
		})
		.or_else(|| thinking.as_ref().map(|t| t.tokens))
		.unwrap_or(0);

	// Gemini counts thinking only in total_tokens: completion_tokens is the visible
	// answer and no reasoning count is sent. The native API's thoughtsTokenCount
	// equals the gap (267 = 345 total - 68 prompt - 10 completion, gemini-4-neon,
	// live 2026-11-30). Thinking bills at the output rate, so add the gap back.
	let thoughts = total_tokens.saturating_sub(input_tokens).saturating_sub(output_tokens);
	let (output_tokens, reasoning_tokens) = if is_google(config.provider_name) && thoughts > 0 {
		(output_tokens + thoughts, thoughts)
	} else {
		(output_tokens, reasoning_tokens)
	};

	let response_cost = api_response.usage.as_ref().and_then(|u| {
		u.total_cost.or(u.cost).or(match (u.prompt_cost, u.completion_cost) {
			(Some(a), Some(b)) => Some(a + b),
			_ => None,
		})
	});
	let cost = if config.use_response_cost {
		response_cost.or(config.usage_fallback_cost)
	} else {
		config.usage_fallback_cost
	};

	let usage = if api_response.usage.is_some()
		|| api_response.prompt_eval_count.is_some()
		|| api_response.eval_count.is_some()
		|| reasoning_tokens > 0
		|| cost.is_some()
	{
		let (output_tokens, reasoning_tokens) = TokenUsage::split_output(output_tokens, reasoning_tokens);
		Some(TokenUsage {
			input_tokens: input_tokens
				.saturating_sub(cache_read_tokens)
				.saturating_sub(cache_write_tokens),
			cache_read_tokens,
			cache_write_tokens,
			output_tokens,
			reasoning_tokens,
			total_tokens,
			cost,
			request_time_ms: Some(request_time_ms),
		})
	} else {
		None
	};
	if uses_google_thought_summaries(config.provider_name, &params.model) {
		if let (Some(thinking), Some(usage)) = (&mut thinking, &usage) {
			thinking.tokens = usage.reasoning_tokens;
		}
	}

	let mut response_json: serde_json::Value = shared::parse_response(&response.body, params.api_key.as_ref())?;
	if uses_google_thought_summaries(config.provider_name, &params.model) {
		// Text turns can carry signatures too. Preserve them through the same
		// output_items -> Message.provider_items contract as native providers.
		response_json["output_items"] = serde_json::json!({
			"provider": config.provider_name,
			"items": [response_json["choices"][0]["message"]]
		});
	}
	if let Some(ref tc) = tool_calls {
		let reasoning_meta = if config.provider_name.eq_ignore_ascii_case("local") {
			reasoning_details.as_ref().map(|rd| {
				let mut m = serde_json::Map::new();
				m.insert("reasoning_details".to_string(), rd.clone());
				m
			})
		} else {
			None
		};
		shared::set_response_tool_calls(&mut response_json, tc, reasoning_meta.as_ref());

		// Attach per-call extra_content to the unified tool_calls meta so history
		// replays can send Gemini thought signatures back (Gemini 3 rejects
		// tool-call turns without them).
		if tool_call_extras.iter().any(Option::is_some) {
			if let Some(arr) = response_json["tool_calls"].as_array_mut() {
				for (call, extra) in arr.iter_mut().zip(&tool_call_extras) {
					if let Some(extra) = extra {
						call["meta"]["extra_content"] = extra.clone();
					}
				}
			}
		}
	}

	let exchange = ProviderExchange::new(request_body, response_json, usage, config.provider_name);

	let structured_output = shared::parse_structured_output_from_text(&content);

	Ok(ProviderResponse {
		content,
		thinking,
		exchange,
		tool_calls,
		finish_reason,
		structured_output,
		id: api_response.id,
	})
}

#[cfg(test)]
#[path = "openai_compat_tests.rs"]
mod tests;
