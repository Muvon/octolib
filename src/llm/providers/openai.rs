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

//! OpenAI provider implementation

use super::shared;
use crate::errors::api_error;
use crate::llm::retry;
use crate::llm::settings::Settings;
use crate::llm::traits::AiProvider;
use crate::llm::types::{
	ChatCompletionParams, FunctionDefinition, ImageData, Message, ProviderExchange, ProviderResponse, ReasoningEffort,
	StructuredOutputRequest, ThinkingBlock, TokenUsage, ToolCall, VideoData,
};
use crate::llm::utils::{get_model_pricing, normalize_model_name, PricingTuple};
use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::HashMap;

const FREEFORM_GRAMMAR: &str = "start: plain_source\nplain_source: SOURCE\nSOURCE: /[\\s\\S]+/\n";

/// OpenAI pricing constants (per 1M tokens in USD)
/// Source: https://developers.openai.com/api/docs/pricing (verified Dec 5, 2026)
/// Format: (model, input, output, cache_write, cache_read)
/// Note: For models without caching, cache_write = input and cache_read = input
pub(crate) const PRICING: &[PricingTuple] = &[
	// GPT-6 family. Cache writes cost 1.25x uncached input; cache reads 0.1x
	// (0.05x for the gpt-6.1, gpt-6.2 and gpt-6.3 models).
	// Trusted-access and vertical models verified Dec 5, 2026 against the official
	// pricing page above. Law, Healthcare and Rosalind rates are promotional "at least
	// through December 31, 2026". The page lists no cache-write rate for gpt-6-astra-law,
	// gpt-6-astra-healthcare and gpt-6.1-sol-healthcare, so cache_write = input there.
	// Each vertical row sits above the base row it contains as a substring.
	// gpt-6.2-cyber verified Dec 22, 2026 against
	// https://developers.openai.com/api/docs/models/gpt-6.2-cyber
	("gpt-6.2-cyber", 40.00, 200.00, 50.00, 2.00),
	("gpt-6-cyber", 20.00, 100.00, 25.00, 2.00),
	("gpt-6-rosalind", 10.00, 50.00, 12.50, 1.00),
	("gpt-6.2-astra-law", 8.00, 40.00, 10.00, 0.40),
	("gpt-6.2-astra-healthcare", 8.00, 40.00, 10.00, 0.40),
	("gpt-6.2-sol-healthcare", 2.00, 10.00, 2.50, 0.10),
	("gpt-6-astra-law", 10.00, 50.00, 10.00, 1.00),
	("gpt-6-astra-healthcare", 10.00, 50.00, 10.00, 1.00),
	("gpt-6.1-sol-healthcare", 2.00, 10.00, 2.00, 0.10),
	// gpt-6.3-astra verified Dec 12, 2026 against
	// https://developers.openai.com/api/docs/models/gpt-6.3-astra
	("gpt-6.3-astra", 8.00, 40.00, 10.00, 0.40),
	// gpt-6.2-astra and gpt-6.2-sol verified Nov 18, 2026 against
	// https://developers.openai.com/api/docs/models/gpt-6.2-astra and
	// https://developers.openai.com/api/docs/models/gpt-6.2-sol
	("gpt-6.2-astra", 8.00, 40.00, 10.00, 0.40),
	("gpt-6.2-sol", 2.00, 10.00, 2.50, 0.10),
	// gpt-6.1-sol verified Sep 30, 2026 against the official pricing page above.
	// gpt-6.1-terra verified Oct 27, 2026 against
	// https://developers.openai.com/api/docs/models/gpt-6.1-terra
	("gpt-6.1-terra", 1.00, 5.00, 1.25, 0.05),
	("gpt-6.1-sol", 2.00, 10.00, 2.50, 0.10),
	("gpt-6-astra", 10.00, 50.00, 12.50, 1.00),
	// Sol/Luna verified Sep 24, 2026 against the official pricing page above.
	("gpt-6-sol", 2.00, 10.00, 2.50, 0.20),
	("gpt-6-luna", 0.10, 0.50, 0.125, 0.01),
	// GPT-5.6 family. The gpt-5.6 alias routes to gpt-5.6-sol.
	// Cache writes cost 1.25x uncached input; cache reads cost 0.1x.
	// Sol's promotional pricing ended; standard rates verified Dec 5, 2026.
	("gpt-5.6-sol", 5.00, 30.00, 6.25, 0.50),
	("gpt-5.6-terra", 2.00, 12.00, 2.50, 0.20),
	("gpt-5.6-luna", 0.20, 1.20, 0.25, 0.02),
	("gpt-5.6-cyber", 12.50, 75.00, 15.625, 1.25),
	("gpt-5.6", 5.00, 30.00, 6.25, 0.50),
	// Daybreak aliases currently point to gpt-5.6-sol (blue) and gpt-5.6-cyber (red);
	// pricing follows the underlying model.
	("gpt-daybreak-blue-latest", 5.00, 30.00, 6.25, 0.50),
	("gpt-daybreak-red-latest", 12.50, 75.00, 15.625, 1.25),
	// GPT-5.5 family. gpt-5.5-cyber has no long-context tier.
	// Shutdown dates in this table come from
	// https://developers.openai.com/api/docs/deprecations (re-checked Dec 9, 2026).
	// The rows stay priced so a call that still resolves can be costed.
	// The official id is gpt-5.5-cyber-preview, which this pattern matches: shut
	// down Feb 1, 2027.
	("gpt-5.5-cyber", 12.50, 75.00, 12.50, 1.25),
	("gpt-5.5-pro", 30.00, 180.00, 30.00, 30.00),
	("gpt-5.5", 5.00, 30.00, 5.00, 0.50),
	// GPT-5.4 family
	("gpt-5.4-pro", 30.00, 180.00, 30.00, 30.00),
	("gpt-5.4-mini", 0.75, 4.50, 0.75, 0.075),
	// gpt-5.4-nano shuts down Apr 1, 2027.
	("gpt-5.4-nano", 0.20, 1.25, 0.20, 0.02),
	("gpt-5.4", 2.50, 15.00, 2.50, 0.25),
	// GPT-5.3 family. gpt-5.3-codex shuts down Apr 1, 2027.
	("gpt-5.3-codex", 1.75, 14.00, 1.75, 0.175),
	// GPT-5.2 family
	("gpt-5.2-pro", 21.00, 168.00, 21.00, 21.00),
	("gpt-5.2", 1.75, 14.00, 1.75, 0.175),
	// GPT-5.1 family. gpt-5.1 shuts down Apr 1, 2027.
	("gpt-5.1", 1.25, 10.00, 1.25, 0.125),
	// GPT-5 family. gpt-5-pro, gpt-5-mini, gpt-5-nano and gpt-5 shut down
	// Dec 11, 2026.
	("gpt-5-pro", 15.00, 120.00, 15.00, 15.00),
	("gpt-5-mini", 0.25, 2.00, 0.25, 0.025),
	("gpt-5-nano", 0.05, 0.40, 0.05, 0.005),
	("gpt-5-search-api", 1.25, 10.00, 1.25, 0.125),
	("gpt-5", 1.25, 10.00, 1.25, 0.125),
	// Specialized models. The versioned gpt-5.x-chat-latest snapshots are shut down,
	// so the generic `chat-latest` alias row has no more-specific rows to precede.
	("chat-latest", 5.00, 30.00, 5.00, 0.50),
	// Billing starts Oct 5, 2026; cache-write pricing does not apply.
	("gpt-rosalind-research", 5.00, 25.00, 5.00, 0.50),
	("gpt-rosalind-discovery", 5.00, 25.00, 5.00, 0.50),
	// GPT-4.1 family
	// gpt-4.1-mini shuts down Jan 14, 2027.
	("gpt-4.1-mini", 0.40, 1.60, 0.40, 0.10),
	// gpt-4.1 shuts down Jan 14, 2027.
	("gpt-4.1", 2.00, 8.00, 2.00, 0.50),
	// GPT-4o / realtime / audio
	("gpt-realtime-2.1-mini", 0.60, 2.40, 0.60, 0.06),
	("gpt-realtime-2.1", 4.00, 24.00, 4.00, 0.40),
	// Must follow the gpt-realtime-2.1 rows: lookups are substring matches.
	("gpt-realtime-2", 4.00, 24.00, 4.00, 0.40),
	("gpt-realtime-1.5", 4.00, 16.00, 4.00, 0.40),
	("gpt-realtime-mini", 0.60, 2.40, 0.60, 0.06),
	("gpt-realtime", 4.00, 16.00, 4.00, 0.40),
	("gpt-audio-1.5", 2.50, 10.00, 2.50, 2.50),
	("gpt-audio-mini", 0.60, 2.40, 0.60, 0.60),
	("gpt-audio", 2.50, 10.00, 2.50, 2.50),
	("gpt-4o-mini-realtime-preview", 0.60, 2.40, 0.60, 0.30),
	("gpt-4o-realtime-preview", 5.00, 20.00, 5.00, 2.50),
	// gpt-4o-mini shuts down Jan 14, 2027.
	("gpt-4o-mini", 0.15, 0.60, 0.15, 0.075),
	// gpt-4o shuts down Jan 14, 2027.
	("gpt-4o", 2.50, 10.00, 2.50, 1.25),
	// o3 family: deprecated, shuts down Dec 11, 2026. The pro variant stays above its base name
	// so the substring lookup hits it first.
	("o3-pro", 20.00, 80.00, 20.00, 20.00),
	("o3", 2.00, 8.00, 2.00, 0.50),
];

/// Shut-down ids that contain a live row's pattern, so a substring lookup would
/// otherwise accept and bill them at that row (`gpt-4.1-nano` at `gpt-4.1`,
/// `o3-mini` at `o3`, `gpt-5-chat-latest` at `chat-latest`). Source:
/// https://developers.openai.com/api/docs/deprecations (checked Dec 5, 2026).
const SHUT_DOWN_MODELS: &[&str] = &[
	"gpt-5-codex",
	"gpt-5-chat-latest",
	"gpt-5.1-codex",
	"gpt-5.1-chat-latest",
	"gpt-5.2-codex",
	"gpt-5.2-chat-latest",
	"gpt-5.3-chat-latest",
	"gpt-4.1-nano",
	"gpt-4o-2024-05-13",
	"o3-mini",
];

fn pricing_row(model: &str) -> Option<(f64, f64, f64, f64)> {
	let normalized = normalize_model_name(model);
	if SHUT_DOWN_MODELS.iter().any(|id| normalized.contains(id)) {
		return None;
	}
	get_model_pricing(model, PRICING)
}
/// Tiered GPT-5 requests above this many input tokens use long-context pricing
/// for the entire request: 2x input/cache rates and 1.5x output rates.
const GPT_5_LONG_CONTEXT_THRESHOLD: u64 = 272_000;

/// GPT-5.6 and later share billed cache writes with explicit breakpoints and
/// `max` reasoning effort. The Daybreak aliases resolve to gpt-5.6-sol (blue)
/// and gpt-5.6-cyber (red).
fn is_gpt_5_6_or_later(normalized: &str) -> bool {
	normalized.starts_with("gpt-5.6") || normalized.starts_with("gpt-6") || normalized.starts_with("gpt-daybreak")
}

fn get_usage_pricing(model: &str, input_tokens: u64) -> Option<(f64, f64, f64, f64)> {
	let (mut input, mut output, mut cache_write, mut cache_read) = pricing_row(model)?;

	let normalized = normalize_model_name(model);
	// Cyber models and the daybreak-red alias have no long-context tier.
	let tiered_long_context = (is_gpt_5_6_or_later(&normalized)
		&& !normalized.starts_with("gpt-5.6-cyber")
		&& !normalized.starts_with("gpt-daybreak-red"))
		|| (normalized.starts_with("gpt-5.5") && !normalized.starts_with("gpt-5.5-cyber"))
		|| (normalized.starts_with("gpt-5.4")
			&& !normalized.starts_with("gpt-5.4-mini")
			&& !normalized.starts_with("gpt-5.4-nano"));
	if tiered_long_context && input_tokens > GPT_5_LONG_CONTEXT_THRESHOLD {
		input *= 2.0;
		output *= 1.5;
		cache_write *= 2.0;
		cache_read *= 2.0;
	}

	Some((input, output, cache_write, cache_read))
}

/// Calculate cost for OpenAI models with basic pricing (case-insensitive)
fn calculate_cost(model: &str, input_tokens: u64, completion_tokens: u64) -> Option<f64> {
	let (input, output, _, _) = get_usage_pricing(model, input_tokens)?;
	Some((input_tokens as f64 / 1_000_000.0) * input + (completion_tokens as f64 / 1_000_000.0) * output)
}

/// Calculate cost with cache-aware pricing (case-insensitive)
/// - regular_input_tokens: charged at normal price
/// - cache_read_tokens: charged at model-specific cached-input price
/// - output_tokens: charged at normal price
fn calculate_cost_with_cache(
	model: &str,
	regular_input_tokens: u64,
	cache_write_tokens: u64,
	cache_read_tokens: u64,
	completion_tokens: u64,
) -> Option<f64> {
	let total_input_tokens = regular_input_tokens
		.saturating_add(cache_write_tokens)
		.saturating_add(cache_read_tokens);
	let (input, output, cache_write, cache_read) = get_usage_pricing(model, total_input_tokens)?;

	Some(
		(regular_input_tokens as f64 / 1_000_000.0) * input
			+ (cache_write_tokens as f64 / 1_000_000.0) * cache_write
			+ (cache_read_tokens as f64 / 1_000_000.0) * cache_read
			+ (completion_tokens as f64 / 1_000_000.0) * output,
	)
}

/// Lifetime of a breakpoint that asks for the long cache. GPT-5.6 and later take
/// "30m", the request-wide default set in `apply_explicit_cache_options`, or
/// "12h" (<https://developers.openai.com/api/docs/guides/prompt-caching>), so 12
/// hours is the shortest that covers an hour. Live on gpt-6-luna on 2026-12-31, a
/// 12-hour system turn before a 30-minute user turn was written and reported as
/// 2,991 and 2,995 tokens.
const LONG_CACHE_TTL: &str = "12h";

/// What 12-hour cache writes cost on top of the 30-minute write rate in
/// `PRICING`: the 12-hour rate is twice that one for every model and tier
/// (<https://developers.openai.com/api/docs/pricing>, 2026-12-31). A row whose
/// write rate is its input rate has no published write charge, so nothing is added.
fn long_cache_write_surcharge(model: &str, total_input_tokens: u64, long_write_tokens: u64) -> f64 {
	get_usage_pricing(model, total_input_tokens)
		.filter(|(input, _, cache_write, _)| cache_write > input)
		.map_or(0.0, |(_, _, cache_write, _)| {
			(long_write_tokens as f64 / 1_000_000.0) * cache_write
		})
}

/// Convert messages to Responses API input format
///
/// The OpenAI Responses API maintains conversation history server-side via `previous_id`.
/// When there is no compatible OpenAI response to continue, the complete local transcript
/// is sent so provider switches and compacted summaries retain their context.
///
/// # Behavior
/// - **Initial/rebased request** (no previous_id): Send the complete local transcript
/// - **Continuation**: Send only messages after the exact response being continued
pub(super) fn messages_to_input(
	messages: &[Message],
	previous_response_id: Option<&str>,
	explicit_cache_breakpoints: bool,
	tools: Option<&[FunctionDefinition]>,
	replay_provider: Option<&str>,
) -> Result<Vec<serde_json::Value>> {
	let cache_breakpoint = |msg: &Message| {
		let mut breakpoint = serde_json::json!({ "mode": "explicit" });
		if shared::is_long_ttl(msg.cache_ttl.as_deref()) {
			breakpoint["ttl"] = serde_json::json!(LONG_CACHE_TTL);
		}
		breakpoint
	};
	let content = |msg: &Message| {
		let has_images = msg.images.as_ref().is_some_and(|v| !v.is_empty());
		let has_videos = msg.videos.as_ref().is_some_and(|v| !v.is_empty());
		let text_type = if msg.role == "assistant" {
			"output_text"
		} else {
			"input_text"
		};

		// Video-only tool results use the text output shape.
		if !has_images && (!has_videos || msg.role == "tool") {
			// No attachments: keep the simple string shape unless a cache breakpoint
			// is explicitly requested.
			if explicit_cache_breakpoints && msg.cached {
				serde_json::json!([{
					"type": text_type,
					"text": msg.content,
					"prompt_cache_breakpoint": cache_breakpoint(msg)
				}])
			} else {
				serde_json::json!(msg.content)
			}
		} else {
			// Multimodal input: build an array of typed parts for the Responses API.
			let mut parts = Vec::new();
			let mut text_part = serde_json::json!({
				"type": text_type,
				"text": msg.content,
			});
			if explicit_cache_breakpoints && msg.cached {
				text_part["prompt_cache_breakpoint"] = cache_breakpoint(msg);
			}
			parts.push(text_part);

			if let Some(images) = &msg.images {
				for image in images {
					let url = match &image.data {
						ImageData::Base64(data) => {
							format!("data:{};base64,{}", image.media_type, data)
						}
						ImageData::Url(u) => u.clone(),
					};
					parts.push(serde_json::json!({
						"type": "input_image",
						"image_url": url,
					}));
				}
			}

			if let Some(videos) = &msg.videos {
				for video in videos {
					let url = match &video.data {
						VideoData::Base64(data) => {
							format!("data:{};base64,{}", video.media_type, data)
						}
						VideoData::Url(u) => u.clone(),
					};
					parts.push(serde_json::json!({
						"type": "input_video",
						"video_url": url,
					}));
				}
			}

			serde_json::Value::Array(parts)
		}
	};

	// Include tool results and user follow-ups together after the continued turn.
	let start = previous_response_id
		.and_then(|id| {
			messages
				.iter()
				.rposition(|m| m.role == "assistant" && m.id.as_deref() == Some(id))
		})
		.map_or(0, |idx| idx + 1);
	// Results must match the original call even when its turn is omitted from
	// a continuation or the active tool definition has changed.
	let mut captured_calls = HashMap::new();
	let mut assistant_calls = Vec::with_capacity(messages.len());
	for msg in messages {
		if msg.role != "assistant" {
			assistant_calls.push(Vec::new());
			continue;
		}
		if let Some(captured) = msg.provider_items.as_ref().and_then(|items| items["items"].as_array()) {
			for item in captured {
				let call_id = match item["type"].as_str() {
					Some("custom_tool_call") => Some(
						item["call_id"]
							.as_str()
							.context("Captured custom_tool_call is missing call_id")?,
					),
					Some("function_call") => item["call_id"].as_str(),
					_ => continue,
				};
				if let Some(call_id) = call_id {
					captured_calls.insert(call_id, item);
				}
			}
		}
		assistant_calls.push(shared::parse_generic_tool_calls_lossy(
			msg.tool_calls.as_ref(),
			"openai",
		));
	}

	let legacy_call_types: HashMap<_, _> = assistant_calls
		.iter()
		.flatten()
		.filter(|call| !captured_calls.contains_key(call.id.as_str()))
		.map(|call| {
			let is_custom =
				freeform_parameter(tools, &call.name).is_some_and(|parameter| call.arguments[parameter].is_string());
			(call.id.as_str(), is_custom)
		})
		.collect();

	let mut items = Vec::new();
	for (msg, calls) in messages.iter().zip(&assistant_calls).skip(start) {
		if let Some(replayed) = replay_provider.and_then(|provider| replay_provider_items(msg, provider)) {
			items.extend_from_slice(replayed);
			continue;
		}

		match msg.role.as_str() {
			"tool" => {
				let call_id = msg.tool_call_id.clone().unwrap_or_default();
				let is_custom = if let Some(call) = captured_calls.get(call_id.as_str()) {
					call["type"] == "custom_tool_call"
				} else if let Some(is_custom) = legacy_call_types.get(call_id.as_str()) {
					*is_custom
				} else {
					msg.name
						.as_deref()
						.and_then(|name| freeform_parameter(tools, name))
						.is_some()
				};
				items.push(serde_json::json!({
					"type": if is_custom { "custom_tool_call_output" } else { "function_call_output" },
					"call_id": call_id,
					"output": if (explicit_cache_breakpoints && msg.cached)
						|| msg.images.as_ref().is_some_and(|images| !images.is_empty())
					{
						content(msg)
					} else {
						serde_json::json!(msg.content)
					}
				}));
			}
			"user" | "system" => items.push(serde_json::json!({
				"role": msg.role,
				"content": content(msg)
			})),
			"assistant" => {
				if !msg.content.is_empty() {
					items.push(serde_json::json!({
						"role": "assistant",
						"content": content(msg)
					}));
				}

				for call in calls {
					let input = match captured_calls.get(call.id.as_str()) {
						Some(item) if item["type"] == "custom_tool_call" => {
							Some(item["input"].as_str().with_context(|| {
								format!("Captured custom_tool_call '{}' requires a string input", call.id)
							})?)
						}
						Some(_) => None,
						None => freeform_parameter(tools, &call.name)
							.and_then(|parameter| call.arguments[parameter].as_str()),
					};
					if let Some(input) = input {
						items.push(serde_json::json!({
							"type": "custom_tool_call",
							"call_id": call.id,
							"name": call.name,
							"input": input,
						}));
					} else {
						items.push(serde_json::json!({
							"type": "function_call",
							"call_id": call.id,
							"name": call.name,
							"arguments": call.arguments.to_string()
						}));
					}
				}
			}
			_ => {}
		}
	}
	Ok(items)
}

fn is_openai_response_id(id: &str) -> bool {
	id.starts_with("resp_")
}

/// Select a continuation only when the current local tail is an OpenAI Responses
/// turn. Chat Completions-compatible providers also return an `id` (commonly
/// `chatcmpl-*`), but that is request metadata, not Responses API conversation state.
fn resolve_previous_response_id(messages: &[Message], explicit: Option<String>) -> Option<String> {
	match explicit {
		Some(id) => is_openai_response_id(&id).then_some(id),
		None => messages
			.iter()
			.rev()
			.find(|m| m.role == "assistant")
			.and_then(|m| m.id.clone())
			.filter(|id| is_openai_response_id(id)),
	}
}

fn count_explicit_cache_breakpoints(input: &[serde_json::Value]) -> usize {
	input
		.iter()
		.flat_map(|item| [item.get("content"), item.get("output")])
		.filter_map(|value| value.and_then(serde_json::Value::as_array))
		.flatten()
		.filter(|block| block.get("prompt_cache_breakpoint").is_some())
		.count()
}

fn apply_explicit_cache_options(request_body: &mut serde_json::Value, breakpoint_count: usize) -> Result<()> {
	if breakpoint_count > 4 {
		return Err(anyhow::anyhow!(
			"OpenAI GPT-5.6 supports at most 4 explicit prompt cache breakpoints per request; got {}",
			breakpoint_count
		));
	}

	if breakpoint_count > 0 {
		request_body["prompt_cache_options"] = serde_json::json!({
			"mode": "explicit",
			"ttl": "30m"
		});
	}

	Ok(())
}

/// Responses API `reasoning.effort` for reasoning models (o3/gpt-5/gpt-6/daybreak);
/// `None` for models without one. GPT-5.6 and later additionally accept "max".
/// An unset effort is omitted so the model's own default applies; defaults vary
/// by model (gpt-5.1 "none", gpt-5.6 "medium", gpt-5.5-pro "high").
///
/// Levels a model lacks snap to its nearest supported one. Per-model sets from
/// https://developers.openai.com/api/docs/models/<model> (verified Oct 2026):
///   - gpt-5-pro: "high" only
///   - gpt-5.2-pro / gpt-5.4-pro / gpt-5.5-pro: medium, high, xhigh
///   - gpt-5: minimal, low, medium, high
///   - gpt-5.1: none, low, medium, high
pub(super) fn reasoning_effort(model: &str, effort: Option<ReasoningEffort>) -> Option<&'static str> {
	let effort = effort?;
	let is_reasoning_model = model.starts_with("o3")
		|| model.starts_with("gpt-5")
		|| model.starts_with("gpt-6")
		|| model.starts_with("gpt-daybreak");
	if !is_reasoning_model {
		return None;
	}

	let normalized = normalize_model_name(model);
	if normalized.starts_with("gpt-5-pro") {
		return Some("high");
	}
	if ["gpt-5.2-pro", "gpt-5.4-pro", "gpt-5.5-pro"]
		.iter()
		.any(|p| normalized.starts_with(p))
	{
		return Some(match effort {
			ReasoningEffort::None | ReasoningEffort::Low | ReasoningEffort::Medium => "medium",
			ReasoningEffort::High => "high",
			ReasoningEffort::XHigh | ReasoningEffort::Max => "xhigh",
		});
	}
	// The base model or a dated snapshot (`gpt-5-2025-08-07`), not its variants.
	let is_base = |base: &str| {
		normalized
			.strip_prefix(base)
			.is_some_and(|rest| rest.is_empty() || rest.starts_with("-20"))
	};
	if is_base("gpt-5") || is_base("gpt-5.1") {
		return Some(match effort {
			ReasoningEffort::None if is_base("gpt-5") => "minimal",
			ReasoningEffort::None => "none",
			ReasoningEffort::Low => "low",
			ReasoningEffort::Medium => "medium",
			ReasoningEffort::High | ReasoningEffort::XHigh | ReasoningEffort::Max => "high",
		});
	}

	let is_gpt_5_6_plus = is_gpt_5_6_or_later(&normalized);
	Some(match effort {
		// GPT-5.x and GPT-6.1 Terra accept "none" (no reasoning); the o-series
		// and the rest of GPT-6 do not (GPT-6 answers "none" with a 400 listing
		// low..max), so "low" is their floor.
		ReasoningEffort::None if model.starts_with("gpt-6") && !normalized.starts_with("gpt-6.1-terra") => "low",
		ReasoningEffort::None if model.starts_with("gpt-") => "none",
		ReasoningEffort::None => "low",
		ReasoningEffort::Low => "low",
		ReasoningEffort::Medium => "medium",
		ReasoningEffort::High => "high",
		ReasoningEffort::XHigh => "xhigh",
		ReasoningEffort::Max if is_gpt_5_6_plus => "max",
		ReasoningEffort::Max => "xhigh",
	})
}

fn freeform_parameter<'a>(tools: Option<&'a [FunctionDefinition]>, name: &str) -> Option<&'a str> {
	let tool = tools?.iter().find(|tool| tool.name == name)?;
	tool.freeform.as_deref()
}

/// Responses API tools sorted by name, or `None` when there are none.
pub(super) fn function_tools(tools: Option<&[FunctionDefinition]>) -> Option<Vec<serde_json::Value>> {
	let tools = tools.filter(|tools| !tools.is_empty())?;
	let mut sorted_tools = tools.to_vec();
	sorted_tools.sort_by(|a, b| a.name.cmp(&b.name));

	Some(
		sorted_tools
			.iter()
			.map(|f| {
				if f.freeform.is_some() {
					return serde_json::json!({
						"type": "custom",
						"name": f.name,
						"description": f.description,
						"format": {
							"type": "grammar",
							"syntax": "lark",
							"definition": FREEFORM_GRAMMAR,
						},
					});
				}
				serde_json::json!({
					"type": "function",
					"name": f.name,
					"description": f.description,
					// Omitted `strict` lets Responses normalize the schema to
					// strict mode, which makes every optional field required:
					// the model then fills all of them with guessed values.
					"strict": false,
					"parameters": f.parameters
				})
			})
			.collect(),
	)
}

/// Responses API `text` block for structured output; `None` for a JSON-schema
/// request that carries no schema.
pub(super) fn text_format(response_format: &StructuredOutputRequest) -> Option<serde_json::Value> {
	let format = match &response_format.format {
		crate::llm::types::OutputFormat::Json => serde_json::json!({ "type": "json_object" }),
		crate::llm::types::OutputFormat::JsonSchema => {
			// Strict structured outputs need additionalProperties:false on
			// every nested object (no-op unless mode is Strict).
			let schema =
				crate::llm::utils::normalize_strict_schema(response_format.schema.as_ref()?, response_format.mode);

			let mut format_obj = serde_json::json!({
				"type": "json_schema",
				"name": "response_schema",
				"schema": schema
			});

			// Add strict mode if specified
			if matches!(response_format.mode, crate::llm::types::ResponseMode::Strict) {
				format_obj["strict"] = serde_json::json!(true);
			}

			format_obj
		}
	};

	Some(serde_json::json!({ "format": format }))
}

/// OpenAI provider
#[derive(Debug, Clone)]
pub struct OpenAiProvider {
	settings: Settings,
}

impl Default for OpenAiProvider {
	fn default() -> Self {
		Self::new()
	}
}

impl OpenAiProvider {
	pub fn new() -> Self {
		Self::with_settings(Settings::default())
	}

	pub(crate) fn with_settings(settings: Settings) -> Self {
		Self { settings }
	}

	fn auth_headers(&self, params: &ChatCompletionParams) -> Result<reqwest::header::HeaderMap> {
		let mut headers = reqwest::header::HeaderMap::new();
		let token = if params.api_key.is_some() {
			shared::resolve_api_key(self, params)?
		} else if let (Ok(token), Ok(account_id)) = (
			self.settings.non_blank(OPENAI_OAUTH_ACCESS_TOKEN_ENV),
			self.settings.non_blank(OPENAI_OAUTH_ACCOUNT_ID_ENV),
		) {
			headers.insert("ChatGPT-Account-ID", account_id.parse()?);
			token
		} else {
			shared::resolve_api_key(self, params)?
		};
		headers.insert("Authorization", shared::sensitive_header(&format!("Bearer {token}"))?);
		Ok(headers)
	}
}

pub(crate) const OPENAI_API_KEY_ENV: &str = "OPENAI_API_KEY";
const OPENAI_OAUTH_ACCESS_TOKEN_ENV: &str = "OPENAI_OAUTH_ACCESS_TOKEN";
const OPENAI_OAUTH_ACCOUNT_ID_ENV: &str = "OPENAI_OAUTH_ACCOUNT_ID";
const OPENAI_API_URL_ENV: &str = "OPENAI_API_URL";
const OPENAI_API_URL: &str = "https://api.openai.com/v1/responses";
#[async_trait::async_trait]
impl AiProvider for OpenAiProvider {
	fn name(&self) -> &str {
		"openai"
	}

	fn supports_model(&self, model: &str) -> bool {
		// Strict: a model without a pricing row is not supported.
		pricing_row(model).is_some()
	}

	fn get_api_key(&self) -> Result<String> {
		// Check for OAuth tokens first (priority)
		if self.settings.non_blank(OPENAI_OAUTH_ACCESS_TOKEN_ENV).is_ok() {
			return Err(anyhow::anyhow!(
				"Using OAuth authentication. API key not available when {} is set.",
				OPENAI_OAUTH_ACCESS_TOKEN_ENV
			));
		}

		// Fall back to API key
		match self.settings.non_blank(OPENAI_API_KEY_ENV) {
            Ok(key) => Ok(key),
            Err(_) => Err(anyhow::anyhow!(
                "OpenAI API key not found in environment variable: {}. Set either {} for API key auth or {} + {} for OAuth.",
                OPENAI_API_KEY_ENV,
                OPENAI_API_KEY_ENV,
                OPENAI_OAUTH_ACCESS_TOKEN_ENV,
                OPENAI_OAUTH_ACCOUNT_ID_ENV
            )),
        }
	}

	fn supports_caching(&self, model: &str) -> bool {
		// OpenAI supports automatic prompt caching for most text models.
		// Exclude known no-cache models (pro and audio variants).
		let model_lower = normalize_model_name(model);
		!(model_lower.starts_with("gpt-5-pro")
			|| model_lower.starts_with("gpt-5.2-pro")
			|| model_lower.starts_with("gpt-audio"))
			&& (model_lower.contains("gpt-4o")
				|| model_lower.contains("gpt-4.1")
				|| model_lower.contains("gpt-5")
				|| model_lower.contains("gpt-6")
				|| model_lower.contains("gpt-daybreak")
				|| model_lower.contains("chat-latest")
				|| model_lower.contains("gpt-rosalind")
				|| model_lower.contains("gpt-realtime")
				|| model_lower.contains("o3"))
	}

	/// GPT-5.6 and later: "Minimum lifetime 30 minutes", and a read refreshes it
	/// (<https://developers.openai.com/api/docs/guides/prompt-caching>). Measured
	/// 2026-11-07 on gpt-6-luna (Responses API, explicit breakpoint, 30m TTL):
	/// unique ~6.8k-token prompts re-sent once after an idle delay hit in full
	/// on 18 of 18 calls from 5s to 30m and missed on all 4 at 35m and 40m.
	/// Earlier models only "typically remain active for around 5 to 10
	/// minutes", which is no guarantee. A 12-hour breakpoint does not raise the
	/// value: a read "does not restart a 12-hour clock", so all that is known
	/// after the last request is the 30 minutes.
	fn cache_lifetime(&self, model: &str, _use_long_cache: bool) -> Option<std::time::Duration> {
		const GPT_5_6_MINIMUM_CACHE_LIFETIME: std::time::Duration = std::time::Duration::from_secs(30 * 60);
		(self.supports_caching(model) && is_gpt_5_6_or_later(&normalize_model_name(model)))
			.then_some(GPT_5_6_MINIMUM_CACHE_LIFETIME)
	}

	fn supports_vision(&self, model: &str) -> bool {
		// OpenAI vision-capable models (case-insensitive)
		let normalized = normalize_model_name(model);
		if normalized.starts_with("gpt-6.2-cyber") {
			return false; // text input only, per its model page
		}
		normalized.starts_with("gpt-4o")
			|| normalized.starts_with("gpt-4.1")
			|| normalized.starts_with("gpt-4o-")
			|| normalized.starts_with("gpt-5")
			|| normalized.starts_with("gpt-6")
			|| normalized.starts_with("gpt-daybreak")
			|| normalized.starts_with("chat-latest")
			|| normalized.starts_with("gpt-realtime")
	}

	fn get_max_input_tokens(&self, model: &str) -> usize {
		// Limits from https://developers.openai.com/api/docs/models/<model>, verified
		// Dec 12, 2026. Where a page lists "Maximum input tokens" that is the limit,
		// because the context window also holds the 128K output reserve; where it lists
		// only a context window, the window is the limit.
		let normalized = normalize_model_name(model);

		// GPT-5.6 Cyber and its daybreak-red alias: 400K window, 272K input.
		if normalized.starts_with("gpt-5.6-cyber") || normalized.starts_with("gpt-daybreak-red") {
			return 272_000;
		}
		// GPT-6 family, the rest of GPT-5.6 and the daybreak-blue alias (gpt-5.6-sol):
		// 1.05M window, 922K input.
		if normalized.starts_with("gpt-6")
			|| normalized.starts_with("gpt-5.6")
			|| normalized.starts_with("gpt-daybreak-blue")
		{
			return 922_000;
		}
		// GPT-5.x chat-latest snapshots: 128K window.
		if normalized.starts_with("gpt-5") && normalized.contains("chat-latest") {
			return 128_000;
		}
		// GPT-5.5 and GPT-5.4 (including Pro): 1.05M window, no separate input limit.
		if normalized.starts_with("gpt-5.5")
			|| (normalized.starts_with("gpt-5.4")
				&& !normalized.starts_with("gpt-5.4-mini")
				&& !normalized.starts_with("gpt-5.4-nano"))
		{
			return 1_050_000;
		}
		// 400K window, 272K input. Base gpt-5 includes its dated snapshots.
		let is_base_gpt_5 = normalized == "gpt-5" || normalized.starts_with("gpt-5-20");
		if is_base_gpt_5
			|| normalized.starts_with("chat-latest")
			|| [
				"gpt-5.4-mini",
				"gpt-5.4-nano",
				"gpt-5.3-codex",
				"gpt-5.2-codex",
				"gpt-5-codex",
				"gpt-5-mini",
				"gpt-5-nano",
			]
			.iter()
			.any(|prefix| normalized.starts_with(prefix))
		{
			return 272_000;
		}
		// Rest of GPT-5 (5.1, 5.2, the Pro models, 5.1 Codex): 400K window, no separate
		// input limit.
		if normalized.starts_with("gpt-5") {
			return 400_000;
		}
		// GPT-Realtime-2 family (2, 2.1, 2.1-mini): 128K context window
		if normalized.starts_with("gpt-realtime-2") {
			return 128_000;
		}
		// Realtime models: 32K context window
		if normalized.starts_with("gpt-realtime") {
			return 32_000;
		}
		// GPT Audio: 128K context window
		if normalized.starts_with("gpt-audio") {
			return 128_000;
		}
		// GPT-4o realtime previews: 16K (mini) and 32K context windows
		if normalized.starts_with("gpt-4o-mini-realtime-preview") {
			return 16_000;
		}
		if normalized.starts_with("gpt-4o-realtime-preview") {
			return 32_000;
		}
		// GPT-4o models: 128K context window
		if normalized.starts_with("gpt-4o") {
			return 128_000;
		}
		// GPT-4.1 family: 1,047,576 context window
		if normalized.starts_with("gpt-4.1") {
			return 1_047_576;
		}
		// O-series models: 200K context window
		if normalized.starts_with("o3") {
			return 200_000;
		}
		// Default conservative limit
		8_192
	}

	fn supports_structured_output(&self, _model: &str) -> bool {
		true // All OpenAI models support structured output
	}

	fn enforces_response_schema(&self, _model: &str) -> bool {
		true
	}

	fn get_model_pricing(&self, model: &str) -> Option<crate::llm::types::ModelPricing> {
		let (input_price, output_price, cache_write_price, cache_read_price) = pricing_row(model)?;

		Some(crate::llm::types::ModelPricing::new(
			input_price,
			output_price,
			cache_write_price,
			cache_read_price,
		))
	}

	async fn chat_completion(&self, params: ChatCompletionParams) -> Result<ProviderResponse> {
		let auth_headers = self.auth_headers(&params)?;

		// Only a Responses API id from the current local tail can continue an
		// OpenAI server-side chain. Other provider ids force a transcript rebase.
		let previous_id = resolve_previous_response_id(&params.messages, params.previous_id.clone());

		// Convert messages to array input format for Responses API
		let is_gpt_5_6_plus = is_gpt_5_6_or_later(&normalize_model_name(&params.model));
		let input_array = messages_to_input(
			&params.messages,
			previous_id.as_deref(),
			is_gpt_5_6_plus,
			params.tools.as_deref(),
			None,
		)?;
		let explicit_cache_breakpoints = count_explicit_cache_breakpoints(&input_array);

		// Create the request body for Responses API
		let mut request_body = serde_json::json!({
			"stream": true,
			"model": params.model,
			"input": input_array,
		});

		// `Message.cached` means the caller selected exact write boundaries.
		// Disable the additional implicit latest-message write so only those
		// marked prefixes can incur GPT-5.6 cache-write charges.
		apply_explicit_cache_options(&mut request_body, explicit_cache_breakpoints)?;

		// Add previous_id for multi-turn conversations
		if let Some(ref prev_id) = previous_id {
			request_body["previous_response_id"] = serde_json::json!(prev_id);
		}

		// Add max_output_tokens if specified
		if params.max_tokens > 0 {
			request_body["max_output_tokens"] = serde_json::json!(params.max_tokens);
		}

		if let Some(effort) = reasoning_effort(&params.model, params.reasoning_effort) {
			request_body["reasoning"] = serde_json::json!({ "effort": effort });
		}

		if let Some(tools) = function_tools(params.tools.as_deref()) {
			request_body["tools"] = serde_json::json!(tools);
		}

		if let Some(text) = params.response_format.as_ref().and_then(text_format) {
			request_body["text"] = text;
		}

		// GPT-5.6 replaced the old maximum-retention field with a TTL per cache
		// breakpoint, which each message's `cache_ttl` sets.
		if params.use_long_cache && !is_gpt_5_6_plus {
			request_body["prompt_cache_retention"] = serde_json::json!("24h");
		}

		// Explicit cache routing key: pins requests with a shared long prefix to the
		// same cache for better hit rates (automatic prefix-hash routing still applies).
		if let Some(ref cache_key) = params.prompt_cache_key {
			request_body["prompt_cache_key"] = serde_json::json!(cache_key);
		}

		// Execute the request with retry logic
		let api_url = self.settings.url(OPENAI_API_URL_ENV, OPENAI_API_URL);

		let response = execute_openai_request(
			auth_headers,
			api_url,
			request_body,
			params.max_retries,
			params.retry_timeout,
			params.request_timeout,
			params.stream_timeout,
			params.cancellation_token.as_ref(),
			params.extra_headers.clone(),
			params.api_key.as_ref(),
			params.retry_observer.as_ref(),
			params.tools.as_deref(),
		)
		.await?;

		Ok(response)
	}

	async fn count_input_tokens(&self, model: &str, text: &str) -> Result<u64> {
		// No per-call key reaches this method: the credential is the process one.
		let auth_headers = self.auth_headers(&ChatCompletionParams::new(&[], model, 0))?;
		let api_url = self.settings.url(OPENAI_API_URL_ENV, OPENAI_API_URL);
		let request = shared::http_client()
			.post(format!("{api_url}/input_tokens"))
			.header("Content-Type", "application/json")
			.headers(auth_headers)
			.json(&serde_json::json!({"model": model, "input": text}));
		let response = shared::send_and_read(request, Some(shared::COUNT_TOKENS_TIMEOUT), None).await?;
		if !response.status.is_success() {
			return Err(api_error(self.name(), response.status.as_u16(), &response.body).into());
		}
		Ok(serde_json::from_str::<TokenCount>(&response.body)?.input_tokens)
	}
}

/// The reply of the Responses API's `input_tokens`.
#[derive(Deserialize)]
struct TokenCount {
	input_tokens: u64,
}

// Responses API structures
#[derive(Deserialize, Debug)]
struct ResponsesApiResponse {
	#[serde(default)]
	id: Option<String>,
	output: Vec<ResponseOutput>,
	usage: ResponseUsage,
	#[serde(default)]
	incomplete_details: Option<IncompleteDetails>,
}

#[derive(Deserialize, Debug)]
struct IncompleteDetails {
	#[serde(default)]
	reason: Option<String>,
}
#[derive(Deserialize, Debug)]
struct ResponseOutput {
	#[serde(rename = "type")]
	output_type: String,
	#[serde(default)]
	#[allow(dead_code)]
	// id field exists in API response but we use call_id for function calls
	id: Option<String>,

	#[serde(default)]
	call_id: Option<String>,
	#[serde(default)]
	name: Option<String>,
	#[serde(default)]
	arguments: Option<serde_json::Value>,
	#[serde(default)]
	input: Option<serde_json::Value>,
	#[serde(default)]
	content: Option<Vec<ResponseContent>>,
}

#[derive(Deserialize, Debug)]
struct ResponseContent {
	#[serde(rename = "type")]
	content_type: String, // "output_text" | "refusal"
	#[serde(default)]
	text: Option<String>,
	#[serde(default)]
	refusal: Option<String>,
}

#[derive(Deserialize, Debug)]
struct ResponseUsage {
	input_tokens: u64,
	output_tokens: u64,
	total_tokens: u64,
	#[serde(default)]
	input_tokens_details: Option<InputTokensDetails>,
	#[serde(default)]
	output_tokens_details: Option<OutputTokensDetails>,
}

#[derive(Deserialize, Debug)]
struct InputTokensDetails {
	#[serde(default)]
	cached_tokens: u64,
	#[serde(default)]
	cache_write_tokens: u64,
	cache_write_tokens_details: Option<CacheWriteTokensDetails>,
}

/// The part of `cache_write_tokens` written with a 12-hour lifetime.
#[derive(Deserialize, Debug)]
struct CacheWriteTokensDetails {
	#[serde(default)]
	ttl_12h_tokens: u64,
}

#[derive(Deserialize, Debug)]
struct OutputTokensDetails {
	#[serde(default)]
	reasoning_tokens: u64,
}

// Execute OpenAI HTTP request
#[allow(clippy::too_many_arguments)]
async fn execute_openai_request(
	auth_headers: reqwest::header::HeaderMap,
	api_url: String,
	request_body: serde_json::Value,
	max_retries: u32,
	base_timeout: std::time::Duration,
	request_timeout: Option<std::time::Duration>,
	stream_timeout: Option<std::time::Duration>,
	cancellation_token: Option<&tokio::sync::watch::Receiver<bool>>,
	extra_headers: Option<std::collections::HashMap<String, String>>,
	per_call_api_key: Option<&crate::llm::types::PerCallApiKey>,
	retry_observer: Option<&crate::llm::retry::RetryObserver>,
	tools: Option<&[FunctionDefinition]>,
) -> Result<ProviderResponse> {
	let start_time = std::time::Instant::now();

	let response = retry::retry_provider_request(
		|| {
			let client = shared::http_client();
			let extra_headers = extra_headers.clone();
			let auth_headers = auth_headers.clone();
			let api_url = api_url.clone();
			let request_body = request_body.clone();
			Box::pin(async move {
				let req = client
					.post(&api_url)
					.header("Content-Type", "application/json")
					.headers(auth_headers);

				let captured = super::streaming::send_and_read(
					req.json(&request_body),
					request_timeout,
					stream_timeout,
					extra_headers.as_ref(),
					super::streaming::Format::Responses,
				)
				.await?;

				// Return Err for retryable HTTP errors so the retry loop catches them
				if retry::is_retryable_status(captured.status.as_u16()) {
					return Err(retry::retryable_status_error(
						&captured,
						format!("OpenAI API error {}: {}", captured.status, captured.body),
					));
				}

				Ok(captured)
			})
		},
		max_retries,
		base_timeout,
		cancellation_token,
		per_call_api_key,
		retry_observer,
	)
	.await?;

	let request_time_ms = start_time.elapsed().as_millis() as u64;

	// Extract rate limit headers before consuming response
	let mut rate_limit_headers = std::collections::HashMap::new();
	let headers = &response.headers;

	// Check for cache hit headers first (fallback for older API versions)
	let _cache_creation_input_tokens = headers
		.get("x-cache-creation-input-tokens")
		.and_then(|h| h.to_str().ok())
		.and_then(|s| s.parse::<u32>().ok())
		.unwrap_or(0);

	let _cache_read_input_tokens = headers
		.get("x-cache-read-input-tokens")
		.and_then(|h| h.to_str().ok())
		.and_then(|s| s.parse::<u32>().ok())
		.unwrap_or(0);

	// OpenAI rate limit headers
	if let Some(requests_limit) = headers.get("x-ratelimit-limit-requests").and_then(|h| h.to_str().ok()) {
		rate_limit_headers.insert("requests_limit".to_string(), requests_limit.to_string());
	}
	if let Some(requests_remaining) = headers
		.get("x-ratelimit-remaining-requests")
		.and_then(|h| h.to_str().ok())
	{
		rate_limit_headers.insert("requests_remaining".to_string(), requests_remaining.to_string());
	}
	if let Some(tokens_limit) = headers.get("x-ratelimit-limit-tokens").and_then(|h| h.to_str().ok()) {
		rate_limit_headers.insert("tokens_limit".to_string(), tokens_limit.to_string());
	}
	if let Some(tokens_remaining) = headers
		.get("x-ratelimit-remaining-tokens")
		.and_then(|h| h.to_str().ok())
	{
		rate_limit_headers.insert("tokens_remaining".to_string(), tokens_remaining.to_string());
	}
	if let Some(request_reset) = headers.get("x-ratelimit-reset-requests").and_then(|h| h.to_str().ok()) {
		rate_limit_headers.insert("request_reset".to_string(), request_reset.to_string());
	}

	if !response.status.is_success() {
		return Err(anyhow::anyhow!(
			"OpenAI API error {}: {}",
			response.status,
			response.body
		));
	}

	let response_json: serde_json::Value = shared::parse_response(&response.body, per_call_api_key)?;
	parse_responses_api_response(
		request_body,
		response_json,
		"openai",
		request_time_ms,
		rate_limit_headers,
		tools,
	)
	.map_err(|error| shared::redact_error(error, per_call_api_key))
}

/// Replay a message's captured output items verbatim, in their original order,
/// as the Responses API asks of callers that keep history themselves. The items
/// only stand for the message while they come from this provider (encrypted
/// reasoning is bound to the account that produced it) and their tool calls
/// are exactly its tool calls; otherwise the caller falls back to its stored fields.
fn replay_provider_items<'a>(message: &'a Message, provider: &str) -> Option<&'a [serde_json::Value]> {
	let captured = message.provider_items.as_ref()?;
	if captured["provider"] != provider {
		return None;
	}
	let items = captured["items"].as_array()?;
	let calls = match message.tool_calls.as_ref() {
		Some(tool_calls) => shared::parse_generic_tool_calls_strict(tool_calls, provider).ok()?,
		None => Vec::new(),
	};
	let mut message_call_ids: Vec<&str> = calls.iter().map(|call| call.id.as_str()).collect();
	let mut item_call_ids: Vec<&str> = items
		.iter()
		.filter(|item| item["type"] == "function_call" || item["type"] == "custom_tool_call")
		.map(|item| item["call_id"].as_str().unwrap_or_default())
		.collect();
	message_call_ids.sort_unstable();
	item_call_ids.sort_unstable();

	(item_call_ids == message_call_ids).then_some(items.as_slice())
}

/// Build a [`ProviderResponse`] from a complete Responses API response object.
pub(super) fn parse_responses_api_response(
	request_body: serde_json::Value,
	mut response_json: serde_json::Value,
	provider_name: &str,
	request_time_ms: u64,
	rate_limit_headers: std::collections::HashMap<String, String>,
	tools: Option<&[FunctionDefinition]>,
) -> Result<ProviderResponse> {
	// A failed response arrives over HTTP 200 and may carry no usage.
	if response_json["status"] == "failed" {
		anyhow::bail!("{provider_name} response failed: {}", response_json["error"]);
	}

	let api_response: ResponsesApiResponse = serde_json::from_value(response_json.clone())?;

	// Extract content from output array
	let mut content = String::new();
	let mut tool_calls: Option<Vec<ToolCall>> = None;
	let mut reasoning_content: Option<String> = None;

	for output in &api_response.output {
		match output.output_type.as_str() {
			"message" => {
				if let Some(content_array) = &output.content {
					for content_item in content_array {
						let piece = match content_item.content_type.as_str() {
							"output_text" => content_item.text.as_deref(),
							"refusal" => content_item.refusal.as_deref(),
							_ => None,
						};
						if let Some(text) = piece {
							if !content.is_empty() {
								content.push('\n');
							}
							content.push_str(text);
						}
					}
				}
			}
			"function_call" => {
				// Extract tool call from function_call output
				// Parse arguments to avoid double-escaping when serializing back
				if let (Some(name), Some(args), Some(call_id)) = (&output.name, &output.arguments, &output.call_id) {
					let arguments: serde_json::Value = if args.is_string() {
						serde_json::from_str(args.as_str().unwrap_or("{}")).unwrap_or(serde_json::json!({}))
					} else {
						args.clone()
					};

					// CRITICAL: APPEND to tool_calls vector for parallel tool call support
					let new_tool_call = ToolCall {
						id: call_id.clone(),
						name: name.clone(),
						arguments,
					};

					if let Some(ref mut calls) = tool_calls {
						calls.push(new_tool_call);
					} else {
						tool_calls = Some(vec![new_tool_call]);
					}
				}
			}
			"custom_tool_call" => {
				let name = output
					.name
					.as_deref()
					.context("Responses custom_tool_call is missing name")?;
				let parameter = freeform_parameter(tools, name).with_context(|| {
					format!("Responses custom_tool_call references undeclared freeform tool '{name}'")
				})?;
				let call_id = output
					.call_id
					.as_deref()
					.with_context(|| format!("Responses custom_tool_call for '{name}' is missing call_id"))?;
				let input = output
					.input
					.as_ref()
					.and_then(serde_json::Value::as_str)
					.with_context(|| format!("Responses custom_tool_call for '{name}' requires a string input"))?;
				tool_calls.get_or_insert_with(Vec::new).push(ToolCall {
					id: call_id.to_owned(),
					name: name.to_owned(),
					arguments: serde_json::json!({ (parameter): input }),
				});
			}

			"reasoning" => {
				if let Some(content_array) = &output.content {
					for content_item in content_array {
						if content_item.content_type == "output_text" {
							if let Some(text) = &content_item.text {
								reasoning_content = Some(text.clone());
							}
						}
					}
				}
			}
			_ => {}
		}
	}

	// Extract reasoning tokens
	let reasoning_tokens = api_response
		.usage
		.output_tokens_details
		.as_ref()
		.map(|d| d.reasoning_tokens)
		.unwrap_or(0);

	let thinking = reasoning_content.map(|rc| ThinkingBlock {
		content: rc,
		tokens: reasoning_tokens,
	});

	// Calculate cost
	let cost = request_body.get("model").and_then(|m| m.as_str()).and_then(|model| {
		let cached_tokens = api_response
			.usage
			.input_tokens_details
			.as_ref()
			.map(|d| d.cached_tokens)
			.unwrap_or(0);
		let cache_write_tokens = api_response
			.usage
			.input_tokens_details
			.as_ref()
			.map(|d| d.cache_write_tokens)
			.unwrap_or(0);
		if cached_tokens > 0 || cache_write_tokens > 0 {
			let regular_input_tokens = api_response
				.usage
				.input_tokens
				.saturating_sub(cached_tokens)
				.saturating_sub(cache_write_tokens);
			calculate_cost_with_cache(
				model,
				regular_input_tokens,
				cache_write_tokens,
				cached_tokens,
				api_response.usage.output_tokens,
			)
			.map(|cost| {
				let long_write_tokens = api_response
					.usage
					.input_tokens_details
					.as_ref()
					.and_then(|d| d.cache_write_tokens_details.as_ref())
					.map_or(0, |d| d.ttl_12h_tokens);
				cost + long_cache_write_surcharge(model, api_response.usage.input_tokens, long_write_tokens)
			})
		} else {
			calculate_cost(model, api_response.usage.input_tokens, api_response.usage.output_tokens)
		}
	});

	// input_tokens includes regular input, cache reads, and cache writes.
	let cache_read_tokens = api_response
		.usage
		.input_tokens_details
		.as_ref()
		.map(|d| d.cached_tokens)
		.unwrap_or(0);

	let cache_write_tokens = api_response
		.usage
		.input_tokens_details
		.as_ref()
		.map(|d| d.cache_write_tokens)
		.unwrap_or(0);

	// Calculate CLEAN input tokens (no cache)
	let input_tokens_clean = api_response
		.usage
		.input_tokens
		.saturating_sub(cache_read_tokens)
		.saturating_sub(cache_write_tokens);

	let (output_tokens, reasoning_tokens) =
		TokenUsage::split_output(api_response.usage.output_tokens, reasoning_tokens);

	let usage = TokenUsage {
		input_tokens: input_tokens_clean, // CLEAN input (no cache)
		cache_read_tokens,                // Tokens read from cache
		cache_write_tokens,
		output_tokens,
		reasoning_tokens,
		total_tokens: api_response.usage.total_tokens,
		cost,
		request_time_ms: Some(request_time_ms),
	};

	// Store tool_calls in unified GenericToolCall format for conversation history.
	if let Some(ref tc) = tool_calls {
		shared::set_response_tool_calls(&mut response_json, tc, None);
	}
	// Stateless callers replay these items. Stateful callers also need custom
	// call metadata to type continuation results after the tool list changes.
	let has_custom_call = api_response
		.output
		.iter()
		.any(|item| item.output_type == "custom_tool_call");
	if request_body["store"] == false || has_custom_call {
		response_json["output_items"] = serde_json::json!({
			"provider": provider_name,
			"items": response_json["output"].clone(),
		});
	}

	let exchange = if rate_limit_headers.is_empty() {
		ProviderExchange::new(request_body, response_json, Some(usage), provider_name)
	} else {
		ProviderExchange::with_rate_limit_headers(
			request_body,
			response_json,
			Some(usage),
			provider_name,
			rate_limit_headers,
		)
	};

	// Try to parse structured output if it was requested
	let structured_output = shared::parse_structured_output_from_text(&content);

	// Responses has no finish_reason; a cut-off response says why here instead.
	let finish_reason = api_response
		.incomplete_details
		.and_then(|details| details.reason)
		.map(|reason| match reason.as_str() {
			"max_output_tokens" => "length".to_string(),
			_ => reason,
		});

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
#[path = "openai_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "openai_responses_parser_tests.rs"]
mod responses_parser_tests;
