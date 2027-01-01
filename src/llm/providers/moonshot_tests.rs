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

use super::*;
use crate::llm::types::Message;
use crate::test_support::env::EnvGuard;

#[test]
#[serial_test::serial]
fn only_kimi_k3_1_and_k3_2_flash_enforce_a_response_schema() {
	let provider = MoonshotProvider::new();
	// Moonshot's default endpoint is Messages, whose schema enforcement is
	// unprobed; the Chat Completions probe is what the claim rests on.
	let _env = EnvGuard::new()
		.remove("MOONSHOT_API_URL")
		.set("MOONSHOT_API_MODE", "openai");
	assert!(provider.enforces_response_schema("kimi-k3.1-pro"));
	assert!(provider.enforces_response_schema("kimi-k3.2-flash"));
	for model in ["kimi-k3", "kimi-k2.6", "kimi-k2.7-code"] {
		assert!(!provider.enforces_response_schema(model), "{model}");
		assert!(provider.supports_structured_output(model), "{model}");
	}
}

#[test]
fn test_supports_model() {
	let provider = MoonshotProvider::new();
	// Kimi K3
	assert!(provider.supports_model("kimi-k3"));
	// Kimi K2 series
	assert!(provider.supports_model("kimi-k2.6"));
	assert!(provider.supports_model("kimi-k2.7-code"));
	assert!(provider.supports_model("kimi-k2.7-code-highspeed"));
	assert!(provider.supports_model("KIMI-K2.6"));
	// Discontinued by Moonshot (models page): K2.5 and V1 on 2026-08-31,
	// the K2 preview/turbo/thinking routes on 2026-05-25
	assert!(!provider.supports_model("kimi-k2.5"));
	assert!(!provider.supports_model("kimi-k2"));
	assert!(!provider.supports_model("kimi-k2-0905-preview"));
	assert!(!provider.supports_model("kimi-k2-0711-preview"));
	assert!(!provider.supports_model("kimi-k2-turbo-preview"));
	assert!(!provider.supports_model("kimi-k2-thinking"));
	assert!(!provider.supports_model("kimi-k2-thinking-turbo"));
	assert!(!provider.supports_model("moonshot-v1-8k"));
	assert!(!provider.supports_model("moonshot-v1-32k"));
	assert!(!provider.supports_model("moonshot-v1-128k"));
	assert!(!provider.supports_model("moonshot-v1-8k-vision-preview"));
	// Not supported
	assert!(!provider.supports_model("gpt-4"));
}

#[test]
fn test_supports_vision() {
	let provider = MoonshotProvider::new();
	assert!(provider.supports_vision("kimi-k3"));
	assert!(provider.supports_vision("kimi-k2.6"));
	assert!(provider.supports_vision("kimi-k2.7-code"));
}

#[test]
fn test_supports_caching() {
	let provider = MoonshotProvider::new();
	// K2/K3 families support automatic context caching
	assert!(provider.supports_caching("kimi-k3"));
	assert!(provider.supports_caching("kimi-k2.6"));
	assert!(provider.supports_caching("kimi-k2.7-code"));
}

#[test]
fn test_discontinued_models_have_no_pricing() {
	for model in [
		"kimi-k2",
		"kimi-k2.5",
		"kimi-k2-0905-preview",
		"kimi-k2-0711-preview",
		"kimi-k2-turbo-preview",
		"kimi-k2-thinking",
		"kimi-k2-thinking-turbo",
		"moonshot-v1-8k",
		"moonshot-v1-32k",
		"moonshot-v1-128k",
	] {
		assert_eq!(calculate_cost(model, 1_000_000, 500_000), None, "{}", model);
	}
}

#[test]
fn test_get_max_input_tokens() {
	let provider = MoonshotProvider::new();
	// Kimi K3 — 1M = 1_048_576
	assert_eq!(provider.get_max_input_tokens("kimi-k3"), 1_048_576);
	// Kimi K2 family — 256K = 262_144
	assert_eq!(provider.get_max_input_tokens("kimi-k2.6"), 262_144);
	assert_eq!(provider.get_max_input_tokens("kimi-k2.7-code"), 262_144);
	assert_eq!(provider.get_max_input_tokens("kimi-k2.7-code-highspeed"), 262_144);
	// Unknown
	assert_eq!(provider.get_max_input_tokens("unknown"), 128_000);
}

#[test]
fn test_calculate_cost_k26() {
	// kimi-k2.6: Input (cache miss): $0.95/1M, Output: $4.00/1M, Cache hit: $0.16/1M
	let cost = calculate_cost("kimi-k2.6", 1_000_000, 500_000);
	assert!(cost.is_some());
	let expected = 0.95 + (0.5 * 4.00);
	assert!((cost.unwrap() - expected).abs() < 0.01);

	// kimi-k2.6 with cache (50/50 split, 250k output)
	let cost_cached = calculate_cost_with_cache("kimi-k2.6", 500_000, 500_000, 250_000);
	assert!(cost_cached.is_some());
	let expected_cached = (0.5 * 0.95) + (0.5 * 0.16) + (0.25 * 4.00);
	assert!((cost_cached.unwrap() - expected_cached).abs() < 0.01);

	// Cached version should be cheaper than full cache-miss for same total prompt
	let cost_full_miss = calculate_cost("kimi-k2.6", 1_000_000, 250_000);
	assert!(cost_cached.unwrap() < cost_full_miss.unwrap());
}

#[test]
fn test_calculate_cost_k27() {
	// kimi-k2.7-code: Input (cache miss): $0.95/1M, Output: $4.00/1M, Cache hit: $0.19/1M
	let cost = calculate_cost("kimi-k2.7-code", 1_000_000, 500_000);
	assert!(cost.is_some());
	let expected = 0.95 + (0.5 * 4.00);
	assert!((cost.unwrap() - expected).abs() < 0.01);

	// kimi-k2.7-code with cache (50/50 split, 250k output)
	let cost_cached = calculate_cost_with_cache("kimi-k2.7-code", 500_000, 500_000, 250_000);
	assert!(cost_cached.is_some());
	let expected_cached = (0.5 * 0.95) + (0.5 * 0.19) + (0.25 * 4.00);
	assert!((cost_cached.unwrap() - expected_cached).abs() < 0.01);

	// highspeed must resolve to its own pricing ($1.90/$8.00), NOT the base
	// kimi-k2.7 entry (substring-ordering regression guard)
	let cost_hs = calculate_cost("kimi-k2.7-code-highspeed", 1_000_000, 500_000);
	assert!(cost_hs.is_some());
	let expected_hs = 1.90 + (0.5 * 8.00);
	assert!((cost_hs.unwrap() - expected_hs).abs() < 0.01);
}
#[test]
fn test_calculate_cost_k3() {
	// kimi-k3: Input (cache miss): $3.00/1M, Output: $15.00/1M, Cache hit: $0.30/1M
	let cost = calculate_cost("kimi-k3", 1_000_000, 500_000);
	assert!(cost.is_some());
	let expected = 3.00 + (0.5 * 15.00);
	assert!((cost.unwrap() - expected).abs() < 0.01);

	// kimi-k3 with cache (50/50 split, 250k output)
	let cost_cached = calculate_cost_with_cache("kimi-k3", 500_000, 500_000, 250_000);
	assert!(cost_cached.is_some());
	let expected_cached = (0.5 * 3.00) + (0.5 * 0.30) + (0.25 * 15.00);
	assert!((cost_cached.unwrap() - expected_cached).abs() < 0.01);
}

#[test]
fn test_calculate_cost_k3_1_pro() {
	// kimi-k3.1-pro: Input (cache miss) $2.00/1M, Output $10.00/1M,
	// Cache hit $0.20/1M
	let cost = calculate_cost("kimi-k3.1-pro", 1_000_000, 500_000);
	assert!(cost.is_some());
	let expected = 2.00 + (0.5 * 10.00);
	assert!((cost.unwrap() - expected).abs() < 0.01);

	// highspeed must resolve to its own pricing ($4.00/$20.00), NOT the base
	// kimi-k3.1-pro entry (substring-ordering regression guard)
	let cost_hs = calculate_cost("kimi-k3.1-pro-highspeed", 1_000_000, 500_000);
	assert!(cost_hs.is_some());
	let expected_hs = 4.00 + (0.5 * 20.00);
	assert!((cost_hs.unwrap() - expected_hs).abs() < 0.01);

	// The base K3.1 Pro rate must not leak into the previous generation.
	let cost_k3 = calculate_cost("kimi-k3", 1_000_000, 500_000);
	assert!((cost_k3.unwrap() - (3.00 + 0.5 * 15.00)).abs() < 0.01);
}

#[test]
fn test_k3_1_pro_capabilities() {
	let provider = MoonshotProvider::new();
	assert!(provider.supports_model("kimi-k3.1-pro"));
	assert!(provider.supports_model("kimi-k3.1-pro-highspeed"));
	assert!(provider.supports_vision("kimi-k3.1-pro"));
	assert!(provider.supports_caching("kimi-k3.1-pro"));
	assert!(provider.replays_thinking("kimi-k3.1-pro"));
	// K3 series models share the 1M context window.
	assert_eq!(provider.get_max_input_tokens("kimi-k3.1-pro"), 1_048_576);
	assert_eq!(provider.get_max_input_tokens("kimi-k3.1-pro-highspeed"), 1_048_576);
	// K3.1 Pro takes K3's low/high/max reasoning_effort.
	assert_eq!(
		k3_reasoning_effort("kimi-k3.1-pro", Some(ReasoningEffort::Max)),
		Some("max")
	);
	assert_eq!(
		k3_reasoning_effort("kimi-k3.1-pro-highspeed", Some(ReasoningEffort::Medium)),
		Some("low")
	);
}

#[test]
fn k3_2_flash_has_its_own_rates_and_the_k3_capabilities() {
	let provider = MoonshotProvider::new();
	let model = "kimi-k3.2-flash";
	assert!(provider.supports_model(model));
	assert!(provider.supports_vision(model));
	assert!(provider.supports_caching(model));
	assert!(provider.replays_thinking(model));
	assert_eq!(provider.get_max_input_tokens(model), 1_048_576);
	assert_eq!(provider.cache_lifetime(model, false), Some(MEASURED_CACHE_LIFETIME));

	// Must not fall through to the kimi-k3 rate, and proxies must agree.
	let reference = crate::llm::reference_models::get_reference_pricing(model).unwrap();
	for pricing in [provider.get_model_pricing(model).unwrap(), reference] {
		assert_eq!(pricing.input_price_per_1m, 0.30);
		assert_eq!(pricing.output_price_per_1m, 1.20);
		assert_eq!(pricing.cache_write_price_per_1m, 0.30);
		assert_eq!(pricing.cache_read_price_per_1m, 0.006);
	}
}

#[test]
fn k3_2_flash_takes_all_five_effort_levels() {
	let hook = ANTHROPIC_COMPAT.thinking;
	for (effort, want) in [
		// Flash always thinks, so "none" runs at the lowest level.
		(ReasoningEffort::None, "low"),
		(ReasoningEffort::Low, "low"),
		(ReasoningEffort::Medium, "medium"),
		(ReasoningEffort::High, "high"),
		(ReasoningEffort::XHigh, "xhigh"),
		(ReasoningEffort::Max, "max"),
	] {
		assert_eq!(k3_reasoning_effort("kimi-k3.2-flash", Some(effort)), Some(want));
		let mut body = serde_json::json!({});
		hook("kimi-k3.2-flash", Some(effort), &mut body);
		assert_eq!(body["output_config"]["effort"], want, "{effort:?}");
	}
	assert_eq!(k3_reasoning_effort("kimi-k3.2-flash", None), None);
}

/// The Chat-only schema probe and the Chat-only video field stay on the Chat
/// route: a Messages turn must not advertise either.
#[test]
#[serial_test::serial]
fn schema_and_video_claims_follow_the_route() {
	let provider = MoonshotProvider::new();
	let _env = EnvGuard::new().remove("MOONSHOT_API_MODE").remove("MOONSHOT_API_URL");
	// Moonshot defaults to Messages: no native schema claim, no video field.
	assert!(!provider.enforces_response_schema("kimi-k3.1-pro"));
	assert!(!provider.enforces_response_schema("kimi-k3.2-flash"));
	assert!(!provider.supports_video("kimi-k3"));
	assert!(!provider.supports_video("kimi-k3.2-flash"));

	let _env = _env.set("MOONSHOT_API_MODE", "openai");
	assert!(provider.supports_video("kimi-k3.2-flash"));
	let chat_video = crate::llm::reference_models::get_reference_capabilities("kimi-k3")
		.map(|capabilities| capabilities.video)
		.unwrap_or(false);
	assert!(
		provider.enforces_response_schema("kimi-k3.1-pro"),
		"Chat Completions is the probed route"
	);
	assert_eq!(provider.supports_video("kimi-k3"), chat_video);

	let _env = _env.set("MOONSHOT_API_MODE", "anthropic");
	assert!(
		!provider.enforces_response_schema("kimi-k3.1-pro"),
		"Messages takes the forced-tool path"
	);
	assert!(!(ANTHROPIC_COMPAT.enforces_response_schema)("kimi-k3.1-pro"));
	assert!(!provider.supports_video("kimi-k3"));
	// Inline images and the context window are the same on both routes.
	assert!(provider.supports_vision("kimi-k3"));
	assert_eq!(provider.get_max_input_tokens("kimi-k3"), 1_048_576);
	assert_eq!(provider.cache_lifetime("kimi-k3", false), Some(MEASURED_CACHE_LIFETIME));
}

/// The Messages contract documents `output_config.effort` with K3's own three
/// values, so a requested effort is forwarded instead of dropped, and a model
/// outside the K3 family sends no knob.
#[test]
fn the_messages_thinking_hook_forwards_the_k3_effort() {
	let hook = ANTHROPIC_COMPAT.thinking;
	for (effort, want) in [
		(ReasoningEffort::Low, "low"),
		(ReasoningEffort::Medium, "low"),
		(ReasoningEffort::High, "high"),
		(ReasoningEffort::XHigh, "high"),
		(ReasoningEffort::Max, "max"),
		(ReasoningEffort::None, "low"),
	] {
		let mut body = serde_json::json!({});
		hook("kimi-k3", Some(effort), &mut body);
		assert_eq!(body["output_config"]["effort"], want, "{effort:?}");
	}

	// A schema request keeps its format beside the effort.
	let mut with_schema = serde_json::json!({
		"output_config": { "format": { "type": "json_schema", "schema": { "type": "object" } } }
	});
	hook("kimi-k3.1-pro", Some(ReasoningEffort::High), &mut with_schema);
	assert_eq!(with_schema["output_config"]["effort"], "high");
	assert_eq!(with_schema["output_config"]["format"]["type"], "json_schema");

	// No effort requested, or a model with no documented tier: nothing sent.
	let mut unset = serde_json::json!({});
	hook("kimi-k3", None, &mut unset);
	assert!(unset.get("output_config").is_none(), "{unset}");
	let mut k26 = serde_json::json!({});
	hook("kimi-k2.6", Some(ReasoningEffort::Max), &mut k26);
	assert!(k26.get("output_config").is_none(), "{k26}");
	assert!(k26.get("thinking").is_none(), "{k26}");
}

#[test]
fn test_k3_reasoning_effort() {
	// Only K3-series models get the reasoning_effort field
	assert_eq!(k3_reasoning_effort("kimi-k3", Some(ReasoningEffort::Low)), Some("low"));
	assert_eq!(
		k3_reasoning_effort("kimi-k3", Some(ReasoningEffort::Medium)),
		Some("low")
	);
	assert_eq!(
		k3_reasoning_effort("kimi-k3", Some(ReasoningEffort::High)),
		Some("high")
	);
	assert_eq!(
		k3_reasoning_effort("kimi-k3", Some(ReasoningEffort::XHigh)),
		Some("high")
	);
	assert_eq!(k3_reasoning_effort("kimi-k3", Some(ReasoningEffort::Max)), Some("max"));
	// Unset effort → field omitted → K3 applies its own default ("max")
	assert_eq!(k3_reasoning_effort("kimi-k3", None), None);
	// Non-K3 models never get the field
	assert_eq!(k3_reasoning_effort("kimi-k2.6", Some(ReasoningEffort::Max)), None);
}

#[test]
fn test_usage_parses_reasoning_and_cached_tokens() {
	// Real K3 response shape: top-level cached_tokens, plus
	// prompt/completion token details (see platform.kimi.ai/docs/api/chat)
	let usage: MoonshotUsage = serde_json::from_value(serde_json::json!({
		"prompt_tokens": 208,
		"completion_tokens": 98,
		"total_tokens": 306,
		"cached_tokens": 208,
		"prompt_tokens_details": { "cached_tokens": 208 },
		"completion_tokens_details": { "reasoning_tokens": 35 }
	}))
	.unwrap();
	assert_eq!(usage.cached_tokens, 208);
	assert_eq!(usage.prompt_tokens_details.unwrap().cached_tokens, 208);
	assert_eq!(usage.completion_tokens_details.unwrap().reasoning_tokens, 35);
}

#[test]
fn test_reasoning_content_serialization() {
	use crate::llm::types::ThinkingBlock;

	// Test 1: Thinking model - Assistant message with tool calls and thinking
	let msg_with_thinking = crate::llm::types::Message {
		role: "assistant".to_string(),
		content: "I'll help you with that.".to_string(),
		timestamp: 0,
		cached: false,
		cache_ttl: None,
		tool_call_id: None,
		name: None,
		tool_result_status: None,
		tool_calls: Some(serde_json::json!([{
			"id": "call_123",
			"name": "get_weather",
			"arguments": {"city": "Beijing"}
		}])),
		provider_items: None,
		images: None,
		videos: None,
		thinking: Some(ThinkingBlock {
			content: "Let me check the weather".to_string(),
			tokens: 0,
		}),
		id: None,
	};

	// For thinking models, reasoning_content should be present
	let converted = convert_messages(std::slice::from_ref(&msg_with_thinking), "kimi-k2.7-code").expect("converted");
	assert_eq!(converted.len(), 1);
	assert!(converted[0].reasoning_content.is_some());
	assert_eq!(
		converted[0].reasoning_content.as_ref().unwrap(),
		"Let me check the weather"
	);

	// For Kimi K2 models, reasoning_content should be present
	let converted = convert_messages(std::slice::from_ref(&msg_with_thinking), "kimi-k2.6").expect("converted");
	assert_eq!(converted.len(), 1);
	assert!(converted[0].reasoning_content.is_some());

	// Test 2: Thinking model - Assistant message with tool calls but no thinking (empty reasoning_content)
	let msg_no_thinking = crate::llm::types::Message {
		role: "assistant".to_string(),
		content: "I'll help you with that.".to_string(),
		timestamp: 0,
		cached: false,
		cache_ttl: None,
		tool_call_id: None,
		name: None,
		tool_result_status: None,
		tool_calls: Some(serde_json::json!([{
			"id": "call_456",
			"name": "search",
			"arguments": {"query": "test"}
		}])),
		provider_items: None,
		images: None,
		videos: None,
		thinking: None,
		id: None,
	};

	// For thinking models, should have Some("") for tool calls even without thinking
	let converted = convert_messages(std::slice::from_ref(&msg_no_thinking), "kimi-k3").expect("converted");
	assert_eq!(converted.len(), 1);
	assert!(converted[0].reasoning_content.is_some());
	assert_eq!(converted[0].reasoning_content.as_ref().unwrap(), "");

	// For Kimi K2 models, should be Some("") even without thinking
	let converted = convert_messages(std::slice::from_ref(&msg_no_thinking), "kimi-k2.6").expect("converted");
	assert_eq!(converted.len(), 1);
	assert!(converted[0].reasoning_content.is_some());
	assert_eq!(converted[0].reasoning_content.as_ref().unwrap(), "");

	// Test 3: Regular assistant message without tool calls or stored thinking
	let regular_msg = crate::llm::types::Message {
		role: "assistant".to_string(),
		content: "Hello, how can I help?".to_string(),
		timestamp: 0,
		cached: false,
		cache_ttl: None,
		tool_call_id: None,
		name: None,
		tool_result_status: None,
		tool_calls: None,
		provider_items: None,
		images: None,
		videos: None,
		thinking: None,
		id: None,
	};

	// Regular assistant messages without tool calls: no reasoning_content
	let converted = convert_messages(std::slice::from_ref(&regular_msg), "kimi-k2.7-code").expect("converted");
	assert_eq!(converted.len(), 1);
	assert!(converted[0].reasoning_content.is_none());

	let converted = convert_messages(std::slice::from_ref(&regular_msg), "kimi-k2.6").expect("converted");
	assert_eq!(converted.len(), 1);
	assert!(converted[0].reasoning_content.is_none());

	// Test 4: K2.7 preserves thinking even on assistant turns without tools.
	let regular_msg_with_thinking = crate::llm::types::Message {
		thinking: Some(ThinkingBlock {
			content: "I chose the first three numbers and retained two.".to_string(),
			tokens: 12,
		}),
		..regular_msg
	};
	let converted = convert_messages(&[regular_msg_with_thinking], "kimi-k2.7-code").expect("converted");
	assert_eq!(
		converted[0].reasoning_content.as_deref(),
		Some("I chose the first three numbers and retained two.")
	);

	// Test 5: Tool response message (no reasoning_content)
	let tool_msg = crate::llm::types::Message {
		role: "tool".to_string(),
		content: "Weather is sunny".to_string(),
		timestamp: 0,
		cached: false,
		cache_ttl: None,
		tool_call_id: Some("call_123".to_string()),
		name: Some("get_weather".to_string()),
		tool_result_status: None,
		tool_calls: None,
		provider_items: None,
		images: None,
		videos: None,
		thinking: None,
		id: None,
	};

	let converted = convert_messages(&[tool_msg], "kimi-k3").expect("converted");
	assert_eq!(converted.len(), 1);
	assert!(converted[0].reasoning_content.is_none());

	// Test 6: Verify JSON serialization behavior
	let msg_with_reasoning = MoonshotMessage {
		role: "assistant".to_string(),
		content: Some(serde_json::json!("test")),
		tool_calls: Some(vec![]),
		tool_call_id: None,
		name: None,
		reasoning_content: Some("thinking".to_string()),
	};

	let json = serde_json::to_value(&msg_with_reasoning).unwrap();
	assert!(json.get("reasoning_content").is_some());
	assert_eq!(json.get("reasoning_content").unwrap().as_str().unwrap(), "thinking");

	// Test 7: None reasoning_content should be omitted
	let msg_without_reasoning = MoonshotMessage {
		role: "assistant".to_string(),
		content: Some(serde_json::json!("test")),
		tool_calls: None,
		tool_call_id: None,
		name: None,
		reasoning_content: None,
	};

	let json = serde_json::to_value(&msg_without_reasoning).unwrap();
	assert!(json.get("reasoning_content").is_none());

	// Test 8: Empty reasoning_content (Some("")) should be serialized
	let msg_with_empty_reasoning = MoonshotMessage {
		role: "assistant".to_string(),
		content: Some(serde_json::json!("test")),
		tool_calls: Some(vec![]),
		tool_call_id: None,
		name: None,
		reasoning_content: Some("".to_string()),
	};

	let json = serde_json::to_value(&msg_with_empty_reasoning).unwrap();
	assert!(json.get("reasoning_content").is_some());
	assert_eq!(json.get("reasoning_content").unwrap().as_str().unwrap(), "");

	// Test 9: Some Kimi-compatible servers return `reasoning`; store it
	// through the same internal field while continuing to emit Moonshot's
	// documented `reasoning_content` request field.
	let aliased: MoonshotMessage = serde_json::from_value(serde_json::json!({
		"role": "assistant",
		"content": "answer",
		"reasoning": "retained trace"
	}))
	.unwrap();
	assert_eq!(aliased.reasoning_content.as_deref(), Some("retained trace"));
	let json = serde_json::to_value(&aliased).unwrap();
	assert_eq!(
		json.get("reasoning_content").and_then(serde_json::Value::as_str),
		Some("retained trace")
	);
	assert!(json.get("reasoning").is_none());
}

#[test]
fn test_preserved_thinking_model_contract() {
	assert!(preserves_historical_thinking("kimi-k2.6"));
	assert!(preserves_historical_thinking("kimi-k2.7-code"));
	assert!(preserves_historical_thinking("kimi-k3"));

	assert_eq!(
		thinking_config("kimi-k2.6", None),
		Some(serde_json::json!({"type": "enabled", "keep": "all"}))
	);
	assert_eq!(
		thinking_config("kimi-k2.6", Some(ReasoningEffort::High)),
		Some(serde_json::json!({"type": "enabled", "keep": "all"}))
	);
	assert!(thinking_config("kimi-k2.7-code", None).is_none());
	assert!(thinking_config("kimi-k3", None).is_none());
}

#[test]
fn test_k26_reasoning_effort_none_disables_thinking() {
	assert_eq!(
		thinking_config("kimi-k2.6", Some(ReasoningEffort::None)),
		Some(serde_json::json!({"type": "disabled"}))
	);
	assert!(thinking_config("kimi-k2.7-code", Some(ReasoningEffort::None)).is_none());
}

#[test]
fn test_sanitize_schema_inlines_ref_with_sibling_description() {
	// Repro: schemars 1.x emits {"$ref": "#/$defs/Foo", "description": "..."}
	// which Moonshot rejects as "conflicting keywords found after $ref expansion: description"
	let schema = serde_json::json!({
		"type": "object",
		"$defs": {
			"RelationshipKind": {
				"type": "string",
				"enum": ["related_to", "depends_on"]
			}
		},
		"properties": {
			"relationship_type": {
				"$ref": "#/$defs/RelationshipKind",
				"description": "Relationship type"
			}
		},
		"required": ["relationship_type"]
	});

	let sanitized = sanitize_schema_for_moonshot(&schema);

	// $defs should be gone
	assert!(sanitized.get("$defs").is_none(), "$defs should be removed");

	let prop = &sanitized["properties"]["relationship_type"];
	// No $ref left
	assert!(prop.get("$ref").is_none(), "$ref should be inlined");
	// Inlined enum from def
	assert_eq!(prop["type"], "string");
	assert_eq!(prop["enum"][0], "related_to");
	// Sibling description preserved
	assert_eq!(prop["description"], "Relationship type");
}

#[test]
fn test_sanitize_schema_handles_nested_refs_in_anyof() {
	// schemars also produces $refs inside anyOf — must be recursively inlined
	let schema = serde_json::json!({
		"type": "object",
		"$defs": {
			"MemoryType": {
				"type": "string",
				"enum": ["code", "architecture"]
			}
		},
		"properties": {
			"memory_type": {
				"anyOf": [
					{"$ref": "#/$defs/MemoryType"},
					{"type": "null"}
				],
				"description": "Memory category"
			}
		}
	});

	let sanitized = sanitize_schema_for_moonshot(&schema);

	let any_of = &sanitized["properties"]["memory_type"]["anyOf"];
	assert!(any_of[0].get("$ref").is_none(), "nested $ref should be inlined");
	assert_eq!(any_of[0]["type"], "string");
	assert_eq!(any_of[0]["enum"][0], "code");
	assert_eq!(any_of[1]["type"], "null");
}

#[test]
fn test_sanitize_schema_no_defs_passthrough() {
	// Schemas without $defs should pass through unchanged
	let schema = serde_json::json!({
		"type": "object",
		"properties": {
			"name": {"type": "string", "description": "A name"}
		},
		"required": ["name"]
	});
	let sanitized = sanitize_schema_for_moonshot(&schema);
	assert_eq!(sanitized, schema);
}

#[test]
fn test_replays_thinking_follows_the_preserve_thinking_models() {
	let provider = MoonshotProvider::new();
	assert!(provider.replays_thinking("kimi-k2.7"));
	assert!(provider.replays_thinking("kimi-k3"));
	assert!(!provider.replays_thinking("kimi-k2.5"));
	assert!(!provider.replays_thinking("kimi-k2-turbo"));
}

#[test]
fn test_k3_reasoning_effort_none_floors_to_low() {
	// K3 cannot disable reasoning; omitting the field would run at "max"
	assert_eq!(k3_reasoning_effort("kimi-k3", Some(ReasoningEffort::None)), Some("low"));
}

#[test]
fn tool_images_follow_tool_results_without_losing_call_association() {
	// The helper carries one inline image and one URL image. The URL image is
	// refused instead of being dropped, so the refusal and the placement of the
	// inline image are pinned separately.
	let messages = [shared::tests::tool_image_message("")];
	let error = convert_messages(&messages, "kimi-k2.5").expect_err("URL images are refused");
	assert!(
		error.to_string().contains("takes image data inline only"),
		"unexpected error: {error}"
	);

	let mut inline_only = messages[0].clone();
	inline_only.images = Some(vec![messages[0].images.as_ref().expect("helper images")[0].clone()]);
	let value =
		serde_json::to_value(convert_messages(std::slice::from_ref(&inline_only), "kimi-k2.5").expect("converted"))
			.unwrap();
	assert_eq!(value[0]["role"], "tool");
	assert_eq!(value[0]["tool_call_id"], "call_image");
	assert_eq!(value[0]["content"], "");
	assert_eq!(value[1]["role"], "user");
	assert_eq!(
		value[1]["content"][1]["image_url"]["url"],
		"data:image/png;base64,aW1hZ2U="
	);
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_via_mock_http_returns_content_and_usage() {
	let body = r#"{"id":"ms-1","object":"chat.completion","created":1,"model":"kimi-k3","choices":[{"index":0,"message":{"role":"assistant","content":"moonshot mocked answer"},"finish_reason":"stop","logprobs":null}],"usage":{"prompt_tokens":12,"completion_tokens":7,"total_tokens":19}}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new()
		.set("MOONSHOT_API_URL", mock.url.clone())
		.remove("MOONSHOT_API_MODE");

	let provider = MoonshotProvider::new();
	let params = ChatCompletionParams::new(&[], "kimi-k3", 10).with_api_key("mock-key".to_owned());
	let response = provider.chat_completion(params).await.expect("mock completion");

	assert_eq!(response.content, "moonshot mocked answer");
	let usage = response.exchange.usage.expect("usage present");
	assert_eq!(usage.input_tokens, 12);
	assert_eq!(usage.output_tokens, 7);
	assert!(usage.cost.unwrap_or(0.0) > 0.0, "cost computed from the pricing table");

	let requests = mock.requests();
	let req_body: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(req_body["model"], "kimi-k3");
	for field in ["temperature", "top_p", "top_k"] {
		assert!(req_body.get(field).is_none(), "{field} must not be sent");
	}
}

#[test]
fn cache_lifetime_is_the_measured_three_minutes_on_caching_models() {
	let provider = MoonshotProvider::new();
	assert_eq!(
		provider.cache_lifetime("kimi-k3", true),
		Some(std::time::Duration::from_secs(180))
	);
	assert_eq!(provider.cache_lifetime("moonshot-v1-8k", false), None);
}

#[test]
fn the_default_endpoint_follows_the_mode() {
	// (MOONSHOT_API_MODE, MOONSHOT_API_URL, the protocol and URL that follow)
	for (mode, api_url, want_mode, want_url) in [
		(None, None, ApiMode::Anthropic, MOONSHOT_API_URL),
		(Some(""), None, ApiMode::Anthropic, MOONSHOT_API_URL),
		(Some("anthropic"), None, ApiMode::Anthropic, MOONSHOT_API_URL),
		(Some(" OpenAI "), None, ApiMode::OpenAi, MOONSHOT_CHAT_API_URL),
		// A URL naming an endpoint is taken at its word, exactly as given.
		(
			None,
			Some("https://proxy.example/anthropic/v1/messages"),
			ApiMode::Anthropic,
			"https://proxy.example/anthropic/v1/messages",
		),
		// A URL naming no endpoint was always served by Chat Completions.
		(
			None,
			Some("https://proxy.example/v4"),
			ApiMode::OpenAi,
			"https://proxy.example/v4",
		),
		// The explicit mode beats the URL's path, and the URL is not rewritten.
		(
			Some("anthropic"),
			Some("https://proxy.example/v1/chat/completions"),
			ApiMode::Anthropic,
			"https://proxy.example/v1/chat/completions",
		),
		(
			Some("openai"),
			Some("https://proxy.example/anthropic/v1/messages"),
			ApiMode::OpenAi,
			"https://proxy.example/anthropic/v1/messages",
		),
	] {
		assert_eq!(
			select_endpoint(mode, api_url).expect("selected"),
			(want_mode, want_url.to_owned()),
			"mode {mode:?}, url {api_url:?}"
		);
	}
	// An empty URL is no URL.
	assert_eq!(
		select_endpoint(Some("openai"), Some("")).expect("selected"),
		(ApiMode::OpenAi, MOONSHOT_CHAT_API_URL.to_owned())
	);
}

#[test]
fn an_unknown_mode_is_refused_before_any_request() {
	let error = select_endpoint(Some("claude"), None).expect_err("refused");
	assert!(
		error.to_string().contains("MOONSHOT_API_MODE must be"),
		"unexpected error: {error}"
	);
}

const MESSAGES_BODY: &str = r#"{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"text","text":"stripes"}],"stop_reason":"end_turn","usage":{"input_tokens":1000000,"output_tokens":1000000}}"#;
const CHAT_BODY: &str = r#"{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"kimi-k3","choices":[{"index":0,"message":{"role":"assistant","content":"chat answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1000000,"completion_tokens":1000000,"total_tokens":2000000}}"#;
/// kimi-k3 at 1M input and 1M output: $3.00 + $15.00.
const K3_MILLION_COST: f64 = 18.00;

fn png_message() -> crate::llm::types::Message {
	use crate::llm::types::{ImageAttachment, ImageData, Message, SourceType};
	Message::user("what is this?").with_images(vec![ImageAttachment {
		data: ImageData::Base64("aW1hZ2U=".into()),
		media_type: "image/png".into(),
		source_type: SourceType::Url,
		dimensions: None,
		size_bytes: None,
	}])
}

#[tokio::test]
#[serial_test::serial]
async fn messages_mode_speaks_messages_on_the_configured_url() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, MESSAGES_BODY.to_string())]);
	let path = "/anthropic/v1/messages";
	let _env = EnvGuard::new()
		.set("MOONSHOT_API_URL", format!("{}{path}", mock.base_url()))
		.set("MOONSHOT_API_MODE", "");

	let params = ChatCompletionParams::new(&[png_message()], "kimi-k3", 100).with_api_key("mock-key".to_owned());
	let response = MoonshotProvider::new()
		.chat_completion(params)
		.await
		.expect("messages completion");

	assert_eq!(response.content, "stripes");
	let request = &mock.requests()[0];
	assert_eq!(request.method, "POST");
	assert_eq!(request.path, path, "the URL is not rewritten");
	assert_eq!(request.header("authorization"), Some("Bearer mock-key"));
	assert!(request.header("anthropic-version").is_some(), "Messages header");

	let sent: serde_json::Value = serde_json::from_str(&request.body).expect("request json");
	assert_eq!(sent["model"], "kimi-k3");
	assert_eq!(sent["stream"], true);
	assert_eq!(sent["messages"][0]["content"][0]["type"], "text");
	assert_eq!(sent["messages"][0]["content"][1]["type"], "image");
	assert_eq!(sent["messages"][0]["content"][1]["source"]["data"], "aW1hZ2U=");
	for field in ["stream_options", "output_config", "thinking", "reasoning_effort"] {
		assert!(sent.get(field).is_none(), "{field} must not be sent");
	}

	// Usage is billed from the local table, thinking included in output.
	let usage = response.exchange.usage.expect("usage");
	assert_eq!(
		(usage.input_tokens, usage.output_tokens, usage.reasoning_tokens),
		(1_000_000, 1_000_000, 0)
	);
	assert_eq!(usage.cost, Some(K3_MILLION_COST));
}

#[tokio::test]
#[serial_test::serial]
async fn openai_mode_beats_a_messages_path_and_still_prices_the_turn() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, CHAT_BODY.to_string())]);
	let path = "/anthropic/v1/messages";
	let _env = EnvGuard::new()
		.set("MOONSHOT_API_URL", format!("{}{path}", mock.base_url()))
		.set("MOONSHOT_API_MODE", "openai");

	let params = ChatCompletionParams::new(&[Message::user("hi")], "kimi-k3", 100).with_api_key("k".to_owned());
	let response = MoonshotProvider::new()
		.chat_completion(params)
		.await
		.expect("chat completion");

	assert_eq!(response.content, "chat answer");
	let request = &mock.requests()[0];
	assert_eq!(request.path, path, "the explicit mode wins, the URL is unchanged");
	let sent: serde_json::Value = serde_json::from_str(&request.body).expect("request json");
	assert_eq!(sent["stream_options"]["include_usage"], true);
	let usage = response.exchange.usage.expect("usage");
	assert_eq!(usage.cost, Some(K3_MILLION_COST));
}

#[tokio::test]
#[serial_test::serial]
async fn messages_refuse_video_and_url_images_before_any_request() {
	use crate::llm::types::{ImageAttachment, ImageData, SourceType, VideoAttachment, VideoData};

	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, MESSAGES_BODY.to_string())]);
	let _env = EnvGuard::new()
		.set("MOONSHOT_API_URL", format!("{}/anthropic/v1/messages", mock.base_url()))
		.set("MOONSHOT_API_MODE", "");
	let provider = MoonshotProvider::new();

	let clip = Message::user("watch").with_videos(vec![VideoAttachment {
		data: VideoData::Base64("dmlkZW8=".into()),
		media_type: "video/mp4".into(),
		source_type: SourceType::Url,
		dimensions: None,
		size_bytes: None,
		duration_secs: None,
	}]);
	let error = provider
		.chat_completion(ChatCompletionParams::new(&[clip], "kimi-k3", 10).with_api_key("k".to_owned()))
		.await
		.expect_err("Messages has no video block");
	assert!(
		error.to_string().contains("does not accept video input"),
		"unexpected error: {error}"
	);

	// The live Messages endpoint answered `400 unsupported image url` for a URL
	// image on 2026-11-26, so it is refused locally rather than sent to fail.
	let url_image = Message::user("look").with_images(vec![ImageAttachment {
		data: ImageData::Url("https://example.com/a.png".into()),
		media_type: "image/png".to_owned(),
		source_type: SourceType::Url,
		dimensions: None,
		size_bytes: None,
	}]);
	let error = provider
		.chat_completion(ChatCompletionParams::new(&[url_image], "kimi-k3", 10).with_api_key("k".to_owned()))
		.await
		.expect_err("a URL image is refused: the endpoint rejects it");
	assert!(
		error.to_string().contains("does not accept URL images"),
		"unexpected error: {error}"
	);
	assert!(mock.requests().is_empty(), "a refused request is not sent");
}

#[tokio::test]
#[serial_test::serial]
async fn a_json_object_request_is_not_dropped_on_messages() {
	use crate::llm::types::StructuredOutputRequest;

	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, MESSAGES_BODY.to_string())]);
	let _env = EnvGuard::new()
		.set("MOONSHOT_API_URL", format!("{}/anthropic/v1/messages", mock.base_url()))
		.set("MOONSHOT_API_MODE", "");

	let params = ChatCompletionParams::new(&[Message::user("give me JSON")], "kimi-k3", 100)
		.with_api_key("k".to_owned())
		.with_structured_output(StructuredOutputRequest::json());
	// The mock answers prose, so the guarantee now fails closed instead of
	// silently returning it.
	let error = MoonshotProvider::new()
		.chat_completion(params)
		.await
		.expect_err("prose is not a JSON object");
	assert!(
		error.to_string().contains("no parseable structured output"),
		"unexpected error: {error}"
	);
	let sent: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).expect("request json");
	assert_eq!(
		sent["tools"][0]["name"], "emit_structured_response",
		"the object guarantee is enforced through the shared schema path"
	);
	assert_eq!(
		sent["tools"][0]["input_schema"],
		serde_json::json!({ "type": "object" })
	);
}
#[tokio::test]
#[serial_test::serial]
async fn tools_history_and_media_reach_the_chat_request() {
	use crate::llm::types::{ImageAttachment, ImageData, SourceType, ThinkingBlock, VideoAttachment, VideoData};
	let body = r#"{"id":"ms-1","object":"chat.completion","created":1,"model":"kimi-k3","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop","logprobs":null}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new()
		.set("MOONSHOT_API_URL", mock.url.clone())
		.remove("MOONSHOT_API_MODE");

	let mut user = Message::user("look");
	user.images = Some(vec![ImageAttachment {
		data: ImageData::Base64("aW1hZ2U=".to_owned()),
		media_type: "image/png".to_owned(),
		source_type: SourceType::Url,
		dimensions: None,
		size_bytes: None,
	}]);
	user.videos = Some(vec![VideoAttachment {
		data: VideoData::Base64("dmlkZW8=".to_owned()),
		media_type: "video/mp4".to_owned(),
		source_type: SourceType::Url,
		dimensions: None,
		size_bytes: None,
		duration_secs: None,
	}]);

	let mut calling = Message::assistant("calling");
	calling.tool_calls = Some(serde_json::json!([
		{"id": "call_1", "name": "lookup", "arguments": {"q": "rust"}}
	]));
	calling.thinking = Some(ThinkingBlock {
		content: "thought about it".to_owned(),
		tokens: 5,
	});

	// A call turn with no text but with media still carries the media parts.
	let mut media_call = Message::assistant("");
	media_call.tool_calls = Some(serde_json::json!([
		{"id": "call_2", "name": "lookup", "arguments": {}}
	]));
	media_call.images = Some(vec![ImageAttachment {
		data: ImageData::Base64("aW1hZ2U=".to_owned()),
		media_type: "image/png".to_owned(),
		source_type: SourceType::Url,
		dimensions: None,
		size_bytes: None,
	}]);

	// Tool calls in the provider's own shape, replayed from a stored response.
	let mut provider_shape = Message::assistant("");
	provider_shape.tool_calls = Some(serde_json::json!([
		{"id": "call_3", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\":\"go\"}"}}
	]));

	let mut unknown = Message::user("ignored");
	unknown.role = "developer".to_owned();

	let messages = [
		user,
		calling,
		media_call,
		provider_shape,
		Message::tool("found", "call_1", "lookup"),
		unknown,
	];
	let mut params = ChatCompletionParams::new(&messages, "kimi-k3", 10).with_api_key("mock-key".to_owned());
	params.tools = Some(vec![
		crate::llm::types::FunctionDefinition {
			name: "zeta".to_owned(),
			description: "Last".to_owned(),
			parameters: serde_json::json!({"type": "object", "properties": {}}),
			cache_control: None,
			freeform: None,
		},
		crate::llm::types::FunctionDefinition {
			name: "alpha".to_owned(),
			description: "First".to_owned(),
			parameters: serde_json::json!({
				"type": "object",
				"properties": {"item": {"$ref": "#/$defs/Item", "description": "the item"}},
				"$defs": {"Item": {"type": "string", "enum": ["a", "b"]}}
			}),
			cache_control: None,
			freeform: None,
		},
	]);

	MoonshotProvider::new()
		.chat_completion(params)
		.await
		.expect("mock completion");

	let requests = mock.requests();
	let body: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	let sent = body["messages"].as_array().expect("messages sent");
	// The role nothing knows is dropped.
	assert_eq!(sent.len(), 5);

	// User turn: text, image and video parts.
	assert_eq!(sent[0]["content"][0]["text"], "look");
	assert_eq!(
		sent[0]["content"][1]["image_url"]["url"],
		"data:image/png;base64,aW1hZ2U="
	);
	assert_eq!(
		sent[0]["content"][2]["video_url"]["url"],
		"data:video/mp4;base64,dmlkZW8="
	);

	// Call turn with text: the text itself, the call, and the reasoning it thought.
	assert_eq!(sent[1]["content"], "calling");
	assert_eq!(sent[1]["tool_calls"][0]["id"], "call_1");
	assert_eq!(sent[1]["tool_calls"][0]["function"]["arguments"], "{\"q\":\"rust\"}");
	assert_eq!(sent[1]["reasoning_content"], "thought about it");

	// Call turn with media only: no content, and the reasoning field is present
	// even when there was none, which the API requires on call turns.
	assert_eq!(sent[2]["content"][0]["type"], "image_url");
	assert_eq!(sent[2]["reasoning_content"], "");

	// A call stored in the provider's own shape is replayed as it was.
	assert_eq!(sent[3]["tool_calls"][0]["id"], "call_3");
	assert_eq!(sent[3]["tool_calls"][0]["function"]["arguments"], "{\"q\":\"go\"}");

	// Tool result.
	assert_eq!(sent[4]["role"], "tool");
	assert_eq!(sent[4]["tool_call_id"], "call_1");
	assert_eq!(sent[4]["name"], "lookup");

	// K3 caps output through max_completion_tokens.
	assert_eq!(body["max_completion_tokens"], 10);
	assert!(body.get("max_tokens").is_none());

	// Tools are sent by name, and a $ref with siblings is inlined.
	let tools = body["tools"].as_array().expect("tools sent");
	assert_eq!(tools[0]["function"]["name"], "alpha");
	assert_eq!(tools[1]["function"]["name"], "zeta");
	assert_eq!(body["tool_choice"], "auto");
	assert_eq!(
		tools[0]["function"]["parameters"],
		serde_json::json!({
			"type": "object",
			"properties": {"item": {"type": "string", "enum": ["a", "b"], "description": "the item"}}
		})
	);
}

#[tokio::test]
#[serial_test::serial]
async fn a_url_image_or_video_is_refused_before_any_request() {
	use crate::llm::types::{ImageAttachment, ImageData, SourceType, VideoAttachment, VideoData};
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, "{}".to_string())]);
	let _env = EnvGuard::new()
		.set("MOONSHOT_API_URL", mock.url.clone())
		.remove("MOONSHOT_API_MODE");

	let mut with_image = Message::user("look");
	with_image.images = Some(vec![ImageAttachment {
		data: ImageData::Url("https://example.com/a.png".to_owned()),
		media_type: "image/png".to_owned(),
		source_type: SourceType::Url,
		dimensions: None,
		size_bytes: None,
	}]);
	let error = MoonshotProvider::new()
		.chat_completion(ChatCompletionParams::new(&[with_image], "kimi-k3", 10).with_api_key("mock-key".to_owned()))
		.await
		.expect_err("a URL image is refused");
	assert!(error.to_string().contains("a URL image is refused"), "{error}");

	let mut with_video = Message::user("look");
	with_video.videos = Some(vec![VideoAttachment {
		data: VideoData::Url("https://example.com/a.mp4".to_owned()),
		media_type: "video/mp4".to_owned(),
		source_type: SourceType::Url,
		dimensions: None,
		size_bytes: None,
		duration_secs: None,
	}]);
	let error = MoonshotProvider::new()
		.chat_completion(ChatCompletionParams::new(&[with_video], "kimi-k3", 10).with_api_key("mock-key".to_owned()))
		.await
		.expect_err("a URL video is refused");
	assert!(error.to_string().contains("a URL video is refused"), "{error}");

	assert!(mock.requests().is_empty(), "a refused turn must not reach the API");
}

#[tokio::test]
#[serial_test::serial]
async fn a_retryable_status_is_retried_with_the_same_request() {
	let ok = r#"{"id":"ms-1","object":"chat.completion","created":1,"model":"kimi-k3","choices":[{"index":0,"message":{"role":"assistant","content":"recovered"},"finish_reason":"stop","logprobs":null}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![
		(503, r#"{"error":{"message":"overloaded"}}"#.to_string()),
		(200, ok.to_string()),
	]);
	let _env = EnvGuard::new()
		.set("MOONSHOT_API_URL", mock.url.clone())
		.remove("MOONSHOT_API_MODE");

	let params = ChatCompletionParams::new(&[Message::user("hello")], "kimi-k3", 10)
		.with_api_key("mock-key".to_owned())
		.with_max_retries(2)
		.with_retry_timeout(std::time::Duration::from_millis(1));
	let response = MoonshotProvider::new()
		.chat_completion(params)
		.await
		.expect("retried completion");
	assert_eq!(response.content, "recovered");

	let requests = mock.requests();
	assert_eq!(requests.len(), 2);
	assert_eq!(requests[0].body, requests[1].body);
}

#[tokio::test]
#[serial_test::serial]
async fn a_response_without_choices_is_an_error() {
	let body = r#"{"id":"ms-1","object":"chat.completion","created":1,"model":"kimi-k3","choices":[],"usage":null}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new()
		.set("MOONSHOT_API_URL", mock.url.clone())
		.remove("MOONSHOT_API_MODE");

	let params =
		ChatCompletionParams::new(&[Message::user("hello")], "kimi-k3", 10).with_api_key("mock-key".to_owned());
	let error = MoonshotProvider::new()
		.chat_completion(params)
		.await
		.expect_err("a reply without choices is an error");
	assert!(error.to_string().contains("No choices in Moonshot response"), "{error}");
}

#[tokio::test]
#[serial_test::serial]
async fn text_parts_are_joined_and_calls_of_another_type_are_dropped() {
	let body = r#"{"id":"ms-1","object":"chat.completion","created":1,"model":"kimi-k3","choices":[{"index":0,"message":{"role":"assistant","content":[{"type":"text","text":"part one "},{"type":"text","text":"part two"}],"reasoning_content":"because","tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"rust\"}"}},{"id":"call_2","type":"custom","function":{"name":"dropped","arguments":"{}"}}]},"finish_reason":"tool_calls","logprobs":null}],"usage":{"prompt_tokens":100,"completion_tokens":40,"total_tokens":140,"cached_tokens":30,"completion_tokens_details":{"reasoning_tokens":10}}}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new()
		.set("MOONSHOT_API_URL", mock.url.clone())
		.remove("MOONSHOT_API_MODE");

	let params =
		ChatCompletionParams::new(&[Message::user("hello")], "kimi-k3", 10).with_api_key("mock-key".to_owned());
	let response = MoonshotProvider::new()
		.chat_completion(params)
		.await
		.expect("mock completion");

	assert_eq!(response.content, "part one part two");
	let thinking = response.thinking.expect("thinking block present");
	assert_eq!(thinking.content, "because");
	assert_eq!(thinking.tokens, 10);

	let calls = response.tool_calls.expect("tool calls present");
	assert_eq!(calls.len(), 1);
	assert_eq!(calls[0].id, "call_1");
	assert_eq!(calls[0].arguments, serde_json::json!({"q": "rust"}));

	let usage = response.exchange.usage.expect("usage present");
	assert_eq!(usage.input_tokens, 70);
	assert_eq!(usage.cache_read_tokens, 30);
	assert_eq!(usage.output_tokens, 30);
	assert_eq!(usage.reasoning_tokens, 10);
	// kimi-k3: $3.00 in, $15.00 out, $0.30 cached per 1M; thinking bills as output.
	assert!(
		(usage.cost.expect("priced") - 0.000_819).abs() < 1e-9,
		"{:?}",
		usage.cost
	);
}

#[tokio::test]
#[serial_test::serial]
async fn chat_counts_cache_writes_apart_and_bills_them_as_input() {
	// 100 prompt tokens, 30 of them read from the cache and the rest split between
	// a cache write and plain input. The cost is the same for every split.
	for (written, plain) in [(0, 70), (50, 20), (70, 0)] {
		let body = serde_json::json!({
			"id": "ms-1", "object": "chat.completion", "created": 1, "model": "kimi-k3",
			"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
			"usage": {
				"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140, "cached_tokens": 30,
				"prompt_tokens_details": {"cached_tokens": 30, "cache_write_tokens": written}
			}
		});
		let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
		let _env = EnvGuard::new()
			.set("MOONSHOT_API_URL", mock.url.clone())
			.remove("MOONSHOT_API_MODE");

		let params =
			ChatCompletionParams::new(&[Message::user("hello")], "kimi-k3", 10).with_api_key("mock-key".to_owned());
		let response = MoonshotProvider::new()
			.chat_completion(params)
			.await
			.expect("mock completion");

		let usage = response.exchange.usage.expect("usage present");
		assert_eq!(usage.input_tokens, plain);
		assert_eq!(usage.cache_write_tokens, written);
		assert_eq!(usage.cache_read_tokens, 30);
		assert!(
			(usage.cost.expect("priced") - 0.000_819).abs() < 1e-9,
			"{written}: {:?}",
			usage.cost
		);
	}
}

#[test]
#[serial_test::serial]
fn the_api_key_comes_from_the_environment_and_its_absence_is_named() {
	let provider = MoonshotProvider::new();
	assert_eq!(provider.name(), "moonshot");

	let _env = EnvGuard::new().remove(MOONSHOT_API_KEY_ENV);
	let error = match provider.get_api_key() {
		Ok(_) => panic!("a missing key must be an error"),
		Err(error) => error,
	};
	assert!(error.to_string().contains(MOONSHOT_API_KEY_ENV), "{error}");

	let _env = EnvGuard::new().set(MOONSHOT_API_KEY_ENV, "env-key");
	assert_eq!(provider.get_api_key().unwrap(), "env-key");
}

#[test]
fn pricing_of_a_known_model_comes_from_the_table() {
	let pricing = MoonshotProvider::new()
		.get_model_pricing("kimi-k3")
		.expect("kimi-k3 is priced");
	assert_eq!(pricing.input_price_per_1m, 3.00);
	assert_eq!(pricing.output_price_per_1m, 15.00);
	assert_eq!(pricing.cache_write_price_per_1m, 3.00);
	assert_eq!(pricing.cache_read_price_per_1m, 0.30);
	assert!(MoonshotProvider::new().get_model_pricing("kimi-unknown").is_none());
}

#[test]
fn a_blank_api_url_falls_back_to_the_default() {
	for blank in ["", "  "] {
		let account = Settings::of_account(std::collections::HashMap::from([(
			MOONSHOT_API_URL_ENV,
			blank.to_string(),
		)]));
		assert_eq!(configured_mode(&account), ApiMode::Anthropic);
	}
}
