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
use crate::test_support::env::EnvGuard;

#[test]
fn messages_do_not_claim_schema_enforcement() {
	assert!(!(ANTHROPIC_COMPAT.enforces_response_schema)("deepseek-v4-flash"));
}

fn calculate_cost(pricing: &[PricingTuple], model: &str, input_tokens: u64, completion_tokens: u64) -> Option<f64> {
	calculate_cost_with_cache(pricing, model, input_tokens, 0, completion_tokens)
}

#[test]
fn test_supports_model() {
	let provider = DeepSeekProvider::new();
	assert!(provider.supports_model("deepseek-flash"));
	assert!(provider.supports_model("deepseek-v4-pro"));
	// Retired legacy names DeepSeek still accepts and bills at the Flash price
	assert!(provider.supports_model("deepseek-v4-flash"));
	assert!(provider.supports_model("deepseek-v4-flash-vision-exp"));
	// Routes retired by DeepSeek: chat/reasoner (2026-07-24)
	assert!(!provider.supports_model("deepseek-chat"));
	assert!(!provider.supports_model("deepseek-reasoner"));
	assert!(!provider.supports_model("gpt-4"));
	assert!(!provider.supports_model("deepseek-coder")); // Not in current API
}

#[test]
fn test_legacy_flash_names_resolve_like_flash() {
	let provider = DeepSeekProvider::new();
	for pricing in [PRICING_PEAK, PRICING_OFF_PEAK] {
		let flash = crate::llm::utils::get_model_pricing("deepseek-flash", pricing).unwrap();
		for legacy in ["deepseek-v4-flash", "deepseek-v4-flash-vision-exp"] {
			assert_eq!(
				crate::llm::utils::get_model_pricing(legacy, pricing),
				Some(flash),
				"{} must bill at the Flash price",
				legacy
			);
		}
	}
	for legacy in ["deepseek-v4-flash", "deepseek-v4-flash-vision-exp"] {
		assert!(provider.supports_vision(legacy));
		assert_eq!(provider.get_max_input_tokens(legacy), 1_000_000);
	}
}

#[test]
fn test_vision_route() {
	use crate::llm::types::{ImageAttachment, ImageData, Message, SourceType};

	let provider = DeepSeekProvider::new();
	assert!(provider.supports_vision("deepseek-flash"));
	assert!(!provider.supports_vision("deepseek-v4-pro"));

	let msg = Message::user("what is this?").with_images(vec![ImageAttachment {
		data: ImageData::Base64("QUJD".to_string()),
		media_type: "image/png".to_string(),
		source_type: SourceType::Clipboard,
		dimensions: None,
		size_bytes: None,
	}]);
	let content = convert_messages(std::slice::from_ref(&msg), false)[0]
		.content
		.clone()
		.unwrap();
	assert_eq!(content[0]["text"], "what is this?");
	assert_eq!(content[1]["type"], "image_url");
	assert_eq!(content[1]["image_url"]["url"], "data:image/png;base64,QUJD");

	// Text-only turns keep the plain string shape
	let plain = convert_messages(&[Message::user("hi")], false)[0].content.clone();
	assert_eq!(plain, Some(serde_json::json!("hi")));
}

#[test]
fn test_supports_model_case_insensitive() {
	let provider = DeepSeekProvider::new();
	assert!(provider.supports_model("DEEPSEEK-FLASH"));
	assert!(provider.supports_model("DeepSeek-Flash"));
	assert!(provider.supports_model("DeepSeek-V4-Pro"));
}

#[test]
fn test_max_input_tokens() {
	let provider = DeepSeekProvider::new();
	assert_eq!(provider.get_max_input_tokens("deepseek-flash"), 1_000_000);
	assert_eq!(provider.get_max_input_tokens("deepseek-v4-pro"), 1_000_000);
}

#[test]
fn test_map_reasoning_effort() {
	use crate::llm::types::ReasoningEffort;
	assert_eq!(map_reasoning_effort(Some(ReasoningEffort::Low)), Some("low"));
	assert_eq!(map_reasoning_effort(Some(ReasoningEffort::Medium)), Some("low"));
	assert_eq!(map_reasoning_effort(Some(ReasoningEffort::High)), Some("high"));
	assert_eq!(map_reasoning_effort(Some(ReasoningEffort::XHigh)), Some("high"));
	assert_eq!(map_reasoning_effort(Some(ReasoningEffort::Max)), Some("max"));
	// None = provider default (thinking on, effort "high"); field omitted.
	assert_eq!(map_reasoning_effort(None), None);
}

#[test]
fn test_build_request_uses_native_thinking_tool_contract() {
	use crate::llm::types::{FunctionDefinition, Message, ReasoningEffort, ThinkingBlock};

	let messages = [Message::assistant("previous answer").with_thinking(ThinkingBlock {
		content: "previous reasoning".to_string(),
		tokens: 3,
	})];
	let mut params =
		ChatCompletionParams::new(&messages, "deepseek-flash", 1024).with_reasoning_effort(ReasoningEffort::Medium);
	params.tools = Some(vec![FunctionDefinition {
		name: "inspect".to_string(),
		description: "Inspect state".to_string(),
		parameters: serde_json::json!({"type": "object"}),
		cache_control: None,
		freeform: None,
	}]);

	let request = serde_json::to_value(build_request(&params)).unwrap();
	assert_eq!(request["thinking"]["type"], "enabled");
	assert_eq!(request["reasoning_effort"], "low");
	assert_eq!(request["messages"][0]["reasoning_content"], "previous reasoning");
	assert_eq!(request["messages"][0]["content"], "previous answer");
	assert_eq!(request["tools"][0]["function"]["name"], "inspect");
	assert!(request.get("tool_choice").is_none());
	assert!(request.get("temperature").is_none());
	assert!(request.get("top_p").is_none());
}

#[test]
fn test_zero_max_tokens_is_omitted() {
	use crate::llm::types::Message;
	let messages = [Message::user("hi")];

	let params = ChatCompletionParams::new(&messages, "deepseek-flash", 0);
	let request = serde_json::to_value(build_request(&params)).unwrap();
	assert!(request.get("max_tokens").is_none());

	let params = ChatCompletionParams::new(&messages, "deepseek-flash", 1024);
	let request = serde_json::to_value(build_request(&params)).unwrap();
	assert_eq!(request["max_tokens"], 1024);
}

#[test]
fn test_tiered_pricing_peak_and_off_peak() {
	// Peak: V4.1 Flash $0.3 in / $1.2 out per 1M
	let peak = calculate_cost(PRICING_PEAK, "deepseek-flash", 1_000_000, 500_000).unwrap();
	assert!((peak - (0.3 + 0.5 * 1.2)).abs() < 0.01);

	// Off-peak is exactly half of peak
	let off_peak = calculate_cost(PRICING_OFF_PEAK, "deepseek-flash", 1_000_000, 500_000).unwrap();
	assert!((off_peak - peak / 2.0).abs() < 0.01);

	// Peak cache-hit rate: V4.1 Flash $0.006/1M
	let cached = calculate_cost_with_cache(PRICING_PEAK, "deepseek-flash", 0, 1_000_000, 0).unwrap();
	assert!((cached - 0.006).abs() < 0.0001);

	// Peak: V4 Pro $1.32 in / $3.96 out per 1M; off-peak is half; cache hit $0.044/1M
	let pro_peak = calculate_cost(PRICING_PEAK, "deepseek-v4-pro", 1_000_000, 500_000).unwrap();
	assert!((pro_peak - (1.32 + 0.5 * 3.96)).abs() < 0.01);
	let pro_off_peak = calculate_cost(PRICING_OFF_PEAK, "deepseek-v4-pro", 1_000_000, 500_000).unwrap();
	assert!((pro_off_peak - pro_peak / 2.0).abs() < 0.01);
	let pro_cached = calculate_cost_with_cache(PRICING_PEAK, "deepseek-v4-pro", 0, 1_000_000, 0).unwrap();
	assert!((pro_cached - 0.044).abs() < 0.0001);
}

#[test]
fn test_pricing_table_at_selects_tier() {
	use std::time::{Duration, SystemTime};

	let at = |secs: u64| SystemTime::UNIX_EPOCH + Duration::from_secs(secs);

	// Monday 2026-08-17 00:00 UTC — walk a full weekday hour by hour.
	let monday_midnight = 1_786_924_800_u64;
	for hour in 0..24u64 {
		let table = pricing_table_at(at(monday_midnight + hour * 3_600));
		let expected = if is_peak_window(monday_midnight / 86_400, hour) {
			PRICING_PEAK
		} else {
			PRICING_OFF_PEAK
		};
		assert_eq!(table, expected, "hour {} misclassified", hour);
	}

	// Saturday 2026-08-22 is off-peak for the entire day, including hours
	// that would be peak on weekdays.
	let saturday_midnight = monday_midnight + 5 * 86_400;
	for hour in 0..24u64 {
		assert_eq!(
			pricing_table_at(at(saturday_midnight + hour * 3_600)),
			PRICING_OFF_PEAK,
			"Saturday hour {} must be off-peak",
			hour
		);
	}
}

#[test]
fn test_epoch_day_matches_unix_time() {
	// 2026-01-01 00:00 UTC and 2026-08-17 00:00 UTC
	assert_eq!(epoch_day(2026, 1, 1), 1_767_225_600 / 86_400);
	assert_eq!(epoch_day(2026, 8, 17), 1_786_924_800 / 86_400);
}

#[test]
fn test_chinese_public_holidays_are_off_peak() {
	use std::time::{Duration, SystemTime};

	let at = |day: u64, hour: u64| SystemTime::UNIX_EPOCH + Duration::from_secs(day * 86_400 + hour * 3_600);

	// Thursday 2026-10-01 (National Day) and Monday 2026-02-23 (last Spring
	// Festival day) are weekdays off in China: off-peak through peak hours.
	for day in [epoch_day(2026, 10, 1), epoch_day(2026, 2, 23)] {
		for hour in [1, 3, 6, 9] {
			assert_eq!(pricing_table_at(at(day, hour)), PRICING_OFF_PEAK);
		}
	}

	// Thursday 2026-10-08 and Tuesday 2026-02-24 are ordinary weekdays: peak.
	for day in [epoch_day(2026, 10, 8), epoch_day(2026, 2, 24)] {
		for hour in [1, 3, 6, 9] {
			assert_eq!(pricing_table_at(at(day, hour)), PRICING_PEAK);
		}
	}

	// 2027: the first and last weekday off of each holiday are off-peak.
	for day in [
		epoch_day(2027, 1, 1),
		epoch_day(2027, 2, 5),
		epoch_day(2027, 2, 12),
		epoch_day(2027, 4, 5),
		epoch_day(2027, 5, 3),
		epoch_day(2027, 5, 5),
		epoch_day(2027, 6, 9),
		epoch_day(2027, 9, 15),
		epoch_day(2027, 10, 1),
		epoch_day(2027, 10, 7),
	] {
		for hour in [1, 3, 6, 9] {
			assert_eq!(pricing_table_at(at(day, hour)), PRICING_OFF_PEAK);
		}
	}
	// The nearest working weekdays around them are peak.
	for day in [
		epoch_day(2026, 12, 31),
		epoch_day(2027, 1, 4),
		epoch_day(2027, 2, 4),
		epoch_day(2027, 2, 15),
		epoch_day(2027, 4, 2),
		epoch_day(2027, 4, 6),
		epoch_day(2027, 4, 30),
		epoch_day(2027, 5, 6),
		epoch_day(2027, 6, 8),
		epoch_day(2027, 6, 10),
		epoch_day(2027, 9, 14),
		epoch_day(2027, 9, 16),
		epoch_day(2027, 9, 30),
		epoch_day(2027, 10, 8),
	] {
		assert_eq!(pricing_table_at(at(day, 2)), PRICING_PEAK);
	}

	// Saturday 2026-10-10 is a make-up working day in China but DeepSeek's
	// peak is Monday-Friday only, so it stays off-peak.
	assert_eq!(pricing_table_at(at(epoch_day(2026, 10, 10), 2)), PRICING_OFF_PEAK);
}

/// Deserializes real payload shapes on purpose: the bug this guards lived in
/// the `#[serde(default)]` fields, so constructing the struct by hand would
/// step right over it.
#[test]
fn test_split_prompt_tokens_handles_both_usage_shapes() {
	let parse = |v: serde_json::Value| -> DeepSeekUsage { serde_json::from_value(v).unwrap() };

	// Native shape — hit and miss both reported.
	let native = parse(serde_json::json!({
		"prompt_tokens": 1000, "completion_tokens": 10, "total_tokens": 1010,
		"prompt_cache_hit_tokens": 400, "prompt_cache_miss_tokens": 600
	}));
	assert_eq!(split_prompt_tokens(&native), (600, 400));

	// OpenAI-compatible shape — cached_tokens only, NO miss field anywhere.
	// Reading the miss field directly yielded 0 here, so the whole uncached
	// prompt was billed free and reported as 0 input tokens.
	let compat = parse(serde_json::json!({
		"prompt_tokens": 1000, "completion_tokens": 10, "total_tokens": 1010,
		"prompt_tokens_details": {"cached_tokens": 400}
	}));
	assert_eq!(
		split_prompt_tokens(&compat),
		(600, 400),
		"uncached prompt tokens must not bill as free"
	);

	// No cache information at all — every prompt token is a miss.
	let plain = parse(serde_json::json!({
		"prompt_tokens": 1000, "completion_tokens": 10, "total_tokens": 1010
	}));
	assert_eq!(split_prompt_tokens(&plain), (1000, 0));

	// Inconsistent provider data must saturate, never underflow into a
	// near-u64::MAX token count and a catastrophic charge.
	let bogus = parse(serde_json::json!({
		"prompt_tokens": 100, "completion_tokens": 1, "total_tokens": 101,
		"prompt_tokens_details": {"cached_tokens": 500}
	}));
	assert_eq!(split_prompt_tokens(&bogus), (0, 500));
}

#[test]
fn test_thinking_block_extraction() {
	// Test with reasoning_content present
	let message_with_thinking = DeepSeekMessage {
		role: "assistant".to_string(),
		content: Some(serde_json::json!("The answer is 9.11")),
		reasoning_content: Some(
			"Let me compare 9.11 and 9.8. Converting to same decimal places: 9.11 vs 9.80. Clearly 9.80 > 9.11."
				.to_string(),
		),
		tool_calls: None,
		tool_call_id: None,
		name: None,
	};

	// Verify reasoning_content is properly stored
	assert!(message_with_thinking.reasoning_content.is_some());
	let reasoning = message_with_thinking.reasoning_content.as_ref().unwrap();
	assert_eq!(
		reasoning,
		"Let me compare 9.11 and 9.8. Converting to same decimal places: 9.11 vs 9.80. Clearly 9.80 > 9.11."
	);

	// Test token estimation (length / 4)
	let estimated_tokens = (reasoning.len() / 4) as u64;
	assert!(estimated_tokens > 0);

	// Test without reasoning_content
	let message_without_thinking = DeepSeekMessage {
		role: "assistant".to_string(),
		content: Some(serde_json::json!("Hello")),
		reasoning_content: None,
		tool_calls: None,
		tool_call_id: None,
		name: None,
	};

	assert!(message_without_thinking.reasoning_content.is_none());

	// Test with empty reasoning_content
	let message_empty_thinking = DeepSeekMessage {
		role: "assistant".to_string(),
		content: Some(serde_json::json!("Hello")),
		reasoning_content: Some("".to_string()),
		tool_calls: None,
		tool_call_id: None,
		name: None,
	};

	assert!(message_empty_thinking.reasoning_content.is_some());
	assert!(message_empty_thinking.reasoning_content.as_ref().unwrap().is_empty());

	// Response deserialization accepts null content from the provider.
	let message_tool_call = DeepSeekMessage {
		role: "assistant".to_string(),
		content: None,
		reasoning_content: None,
		tool_calls: Some(vec![DeepSeekToolCall {
			id: "call_123".to_string(),
			tool_type: "function".to_string(),
			function: DeepSeekFunction {
				name: "get_weather".to_string(),
				arguments: "{}".to_string(),
			},
		}]),
		tool_call_id: None,
		name: None,
	};

	assert!(message_tool_call.content.is_none());
	assert!(message_tool_call.tool_calls.is_some());
}

#[test]
fn test_convert_messages_reasoning_content_replay() {
	use crate::llm::tool_calls::GenericToolCall;
	use crate::llm::types::{Message, ThinkingBlock};

	let tool_calls_json = serde_json::to_value(vec![GenericToolCall {
		id: "call_123".to_string(),
		name: "list_files".to_string(),
		arguments: serde_json::json!({"path": "."}),
		meta: None,
	}])
	.unwrap();

	// Assistant turn with tool_calls + thinking → reasoning_content must be replayed.
	let assistant_with_tools = Message {
		role: "assistant".to_string(),
		content: String::new(),
		timestamp: 0,
		cached: false,
		cache_ttl: None,
		tool_call_id: None,
		name: None,
		tool_result_status: None,
		tool_calls: Some(tool_calls_json.clone()),
		provider_items: None,
		images: None,
		videos: None,
		thinking: Some(ThinkingBlock {
			content: "I should list the files first.".to_string(),
			tokens: 8,
		}),
		id: None,
	};
	let converted = convert_messages(std::slice::from_ref(&assistant_with_tools), true);
	assert_eq!(converted.len(), 1);
	assert_eq!(
		converted[0].reasoning_content.as_deref(),
		Some("I should list the files first.")
	);
	assert!(converted[0].tool_calls.is_some());
	assert_eq!(converted[0].content, Some(serde_json::json!("")));

	// Assistant turn with tool_calls but no stored thinking → field omitted entirely (None).
	// DeepSeek does not require reasoning_content when there was no thinking; unlike
	// Moonshot it does NOT require an empty string sentinel.
	let assistant_tools_no_thinking = Message {
		thinking: None,
		..assistant_with_tools.clone()
	};
	let converted = convert_messages(std::slice::from_ref(&assistant_tools_no_thinking), true);
	assert!(converted[0].reasoning_content.is_none());

	// With tools on the current request, assistant reasoning is replayed even
	// when that historical assistant turn did not itself call a tool.
	let assistant_plain = Message::assistant("Hello").with_thinking(ThinkingBlock {
		content: "trivial".to_string(),
		tokens: 1,
	});
	let converted = convert_messages(std::slice::from_ref(&assistant_plain), true);
	assert_eq!(converted[0].reasoning_content.as_deref(), Some("trivial"));

	// Without tools, DeepSeek ignores historical reasoning, so omit it.
	let converted = convert_messages(std::slice::from_ref(&assistant_plain), false);
	assert!(converted[0].reasoning_content.is_none());

	// User / tool / system messages → never carry reasoning_content.
	let user_msg = Message::user("hi");
	let tool_msg = Message::tool("ok", "call_123", "list_files");
	let system_msg = Message::system("be helpful");
	for msg in [user_msg, tool_msg, system_msg] {
		let converted = convert_messages(std::slice::from_ref(&msg), true);
		assert!(converted[0].reasoning_content.is_none());
	}

	// Verify JSON serialization: None is omitted, Some("") is preserved.
	let json = serde_json::to_value(&convert_messages(std::slice::from_ref(&assistant_with_tools), true)[0]).unwrap();
	assert_eq!(
		json.get("reasoning_content").and_then(|v| v.as_str()),
		Some("I should list the files first.")
	);

	let json_plain = serde_json::to_value(&convert_messages(std::slice::from_ref(&assistant_plain), true)[0]).unwrap();
	assert_eq!(
		json_plain.get("reasoning_content").and_then(serde_json::Value::as_str),
		Some("trivial")
	);
}

#[test]
fn test_build_request_none_effort_disables_thinking() {
	use crate::llm::types::{Message, ReasoningEffort};

	let messages = [Message::user("summarize")];
	let params =
		ChatCompletionParams::new(&messages, "deepseek-flash", 4096).with_reasoning_effort(ReasoningEffort::None);

	let request = serde_json::to_value(build_request(&params)).unwrap();
	assert_eq!(request["thinking"]["type"], "disabled");
	assert!(
		request.get("reasoning_effort").is_none(),
		"no effort level accompanies thinking off"
	);
}

#[test]
fn test_deepseek_replays_thinking() {
	let provider = DeepSeekProvider::new();
	assert!(provider.replays_thinking("deepseek-chat"));
}

#[test]
fn tool_images_follow_tool_results_without_losing_call_association() {
	let messages = [shared::tests::tool_image_message("")];
	let value = serde_json::to_value(convert_messages(&messages, true)).unwrap();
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
	let body = r#"{"id":"ds-1","object":"chat.completion","created":1,"model":"deepseek-flash","choices":[{"index":0,"message":{"role":"assistant","content":"deepseek mocked answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":7,"total_tokens":19}}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("DEEPSEEK_API_URL", mock.url.clone());

	let provider = DeepSeekProvider::new();
	let params = ChatCompletionParams::new(&[], "deepseek-flash", 10).with_api_key("mock-key".to_owned());
	let response = provider.chat_completion(params).await.expect("mock completion");

	assert_eq!(response.content, "deepseek mocked answer");
	let usage = response.exchange.usage.expect("usage present");
	assert_eq!(usage.input_tokens, 12);
	assert_eq!(usage.output_tokens, 7);
	assert!(usage.cost.unwrap_or(0.0) > 0.0, "cost computed from the pricing table");

	let requests = mock.requests();
	let req_body: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(req_body["model"], "deepseek-flash");
}

#[test]
fn thinking_knobs_on_the_messages_endpoint() {
	let mut request = serde_json::json!({});
	configure_thinking("deepseek-flash", None, &mut request);
	assert_eq!(
		request,
		serde_json::json!({}),
		"the endpoint's default (thinking on) stands"
	);

	for (effort, expected) in [
		(ReasoningEffort::Low, "low"),
		(ReasoningEffort::Medium, "low"),
		(ReasoningEffort::High, "high"),
		(ReasoningEffort::Max, "max"),
	] {
		let mut request = serde_json::json!({});
		configure_thinking("deepseek-flash", Some(effort), &mut request);
		assert_eq!(
			request,
			serde_json::json!({ "thinking": { "type": "enabled" }, "output_config": { "effort": expected } })
		);
	}

	let mut request = serde_json::json!({});
	configure_thinking("deepseek-v4-pro", Some(ReasoningEffort::None), &mut request);
	assert_eq!(request, serde_json::json!({ "thinking": { "type": "disabled" } }));
}

#[test]
fn the_default_endpoint_follows_the_mode() {
	// (DEEPSEEK_API_MODE, no URL: the endpoint of that protocol)
	for (mode, want_mode, want_url) in [
		(None, ApiMode::Anthropic, DEEPSEEK_API_URL),
		(Some(""), ApiMode::Anthropic, DEEPSEEK_API_URL),
		(Some("anthropic"), ApiMode::Anthropic, DEEPSEEK_API_URL),
		(Some(" OpenAI "), ApiMode::OpenAi, DEEPSEEK_CHAT_API_URL),
	] {
		assert_eq!(
			select_endpoint(mode, None).expect("selected"),
			(want_mode, want_url.to_owned()),
			"mode {mode:?}"
		);
	}
	// An empty URL is no URL.
	assert_eq!(
		select_endpoint(Some("openai"), Some("")).expect("selected"),
		(ApiMode::OpenAi, DEEPSEEK_CHAT_API_URL.to_owned())
	);
}

#[tokio::test]
#[serial_test::serial]
async fn each_protocol_is_sent_to_its_url_unchanged() {
	use crate::llm::types::Message;
	// (DEEPSEEK_API_MODE, path under the mock's origin, answer, whether Messages is spoken)
	let messages_body = r#"{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"text","text":"messages answer"}],"stop_reason":"end_turn","usage":{"input_tokens":12,"output_tokens":7}}"#;
	let chat_body = crate::test_support::mock_http::chat_completion_body("chat answer");
	let cases = [
		("", "/api/prefix/v1/messages", "messages answer", true),
		("", "/api/prefix/chat/completions", "chat answer", false),
		// A URL naming no endpoint was always served by Chat Completions.
		("", "/api/prefix/v4", "chat answer", false),
		// A mode states the protocol of the URL; the URL itself is not touched.
		("anthropic", "/api/prefix/chat/completions", "messages answer", true),
		("openai", "/api/prefix/v1/messages", "chat answer", false),
	];
	for (mode, path, answer, is_messages) in cases {
		let mock = crate::test_support::mock_http::MockHttp::start(vec![(
			200,
			if is_messages { messages_body } else { chat_body.as_str() }.to_string(),
		)]);
		let _env = EnvGuard::new()
			.set("DEEPSEEK_API_URL", format!("{}{path}", mock.base_url()))
			.set("DEEPSEEK_API_MODE", mode);

		let provider = DeepSeekProvider::new();
		let params = ChatCompletionParams::new(&[Message::user("hi")], "deepseek-flash", 100)
			.with_api_key("mock-key".to_owned());
		let response = provider.chat_completion(params).await.expect("completion");
		assert_eq!(response.content, answer);
		// Both routes bill from the PRICING table.
		assert!(response.exchange.usage.expect("usage").cost.is_some(), "path {path}");
		let request = &mock.requests()[0];
		assert_eq!(request.method, "POST");
		assert_eq!(request.path, path, "the URL is not rewritten");
		assert_eq!(request.header("authorization"), Some("Bearer mock-key"));
		assert_eq!(
			request.header("anthropic-version").is_some(),
			is_messages,
			"path {path}"
		);
		let body: serde_json::Value = serde_json::from_str(&request.body).expect("request json");
		assert_eq!(body["model"], "deepseek-flash");
		if is_messages {
			assert_eq!(body["max_tokens"], 100);
			assert_eq!(body["messages"][0]["content"][0]["text"], "hi");
		} else {
			assert_eq!(body["messages"][0]["content"], "hi");
		}
	}
}

#[tokio::test]
#[serial_test::serial]
async fn an_unknown_mode_is_refused_before_any_request() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, "{}".to_string())]);
	let _env = EnvGuard::new()
		.set("DEEPSEEK_API_URL", mock.url.clone())
		.set("DEEPSEEK_API_MODE", "claude");

	let provider = DeepSeekProvider::new();
	let params = ChatCompletionParams::new(&[], "deepseek-flash", 10).with_api_key("mock-key".to_owned());
	let error = provider.chat_completion(params).await.expect_err("refused");
	assert!(
		error.to_string().contains("DEEPSEEK_API_MODE must be"),
		"unexpected error: {error}"
	);
	assert!(mock.requests().is_empty(), "nothing is sent");
}

#[tokio::test]
#[serial_test::serial]
async fn messages_endpoint_refuses_images_the_model_or_endpoint_does_not_take() {
	use crate::llm::types::{ImageAttachment, ImageData, Message, SourceType};
	let body = r#"{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"text","text":"stripes"}],"stop_reason":"end_turn","usage":{"input_tokens":12,"output_tokens":2}}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("DEEPSEEK_API_URL", format!("{}/v1/messages", mock.base_url()));

	let attachment = |data: ImageData| ImageAttachment {
		data,
		media_type: "image/png".into(),
		source_type: SourceType::Url,
		dimensions: None,
		size_bytes: None,
	};
	let inline = Message::user("what is this?").with_images(vec![attachment(ImageData::Base64("aW1hZ2U=".into()))]);
	let linked = Message::user("what is this?")
		.with_images(vec![attachment(ImageData::Url("https://example.com/a.png".into()))]);
	let provider = DeepSeekProvider::new();

	for (messages, model, refused) in [
		(vec![inline.clone()], "deepseek-v4-pro", "image input"),
		(vec![linked], "deepseek-flash", "URL images"),
	] {
		let params = ChatCompletionParams::new(&messages, model, 10).with_api_key("mock-key".to_owned());
		let error = provider.chat_completion(params).await.expect_err("unsupported image");
		assert!(
			error
				.to_string()
				.contains(&format!("deepseek model {model} does not accept {refused}")),
			"unexpected error: {error}"
		);
	}
	assert!(mock.requests().is_empty(), "a refused request is not sent");

	let params = ChatCompletionParams::new(&[inline], "deepseek-flash", 10).with_api_key("mock-key".to_owned());
	let response = provider
		.chat_completion(params)
		.await
		.expect("Flash reads inline images");
	assert_eq!(response.content, "stripes");
	assert!(
		response.exchange.usage.expect("usage").cost.is_some(),
		"cost from the pricing table"
	);
	let requests = mock.requests();
	assert_eq!(requests[0].path, "/v1/messages");
	assert_eq!(requests[0].header("authorization"), Some("Bearer mock-key"));
	let request: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(request["messages"][0]["content"][0]["type"], "text");
	assert_eq!(request["messages"][0]["content"][1]["type"], "image");
	assert!(
		request.get("reasoning_effort").is_none(),
		"the Chat API field is not sent here"
	);
}

#[tokio::test]
async fn a_blank_api_url_falls_back_to_the_default() {
	use crate::llm::types::{ImageAttachment, ImageData, Message, SourceType};
	// The default is the Messages endpoint, which refuses this image before any
	// request; a URL taken at its word goes out as Chat Completions instead.
	let message = Message::user("what is this?").with_images(vec![ImageAttachment {
		data: ImageData::Base64("aW1hZ2U=".into()),
		media_type: "image/png".into(),
		source_type: SourceType::Url,
		dimensions: None,
		size_bytes: None,
	}]);
	let account = Settings::of_account(std::collections::HashMap::from([(
		DEEPSEEK_API_URL_ENV,
		"  ".to_string(),
	)]));
	let params = ChatCompletionParams::new(&[message], "deepseek-v4-pro", 10).with_api_key("mock-key".to_owned());
	let error = DeepSeekProvider::with_settings(account)
		.chat_completion(params)
		.await
		.expect_err("refused by the default endpoint");
	assert!(
		error.to_string().contains("on its Anthropic-compatible endpoint"),
		"unexpected error: {error}"
	);
}
