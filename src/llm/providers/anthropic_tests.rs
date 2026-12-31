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
use crate::test_support::mock_http::MockHttp;
use serial_test::serial;
use std::env;

#[test]
#[serial]
fn test_per_call_key_auth_headers_override_api_key_and_oauth() {
	let provider = AnthropicProvider::new();
	let params = ChatCompletionParams::new(&[], "claude-sonnet-4-6", 10).with_api_key("private-request-key".to_owned());
	let original_key = env::var_os(ANTHROPIC_API_KEY_ENV);
	let original_oauth = env::var_os(ANTHROPIC_OAUTH_TOKEN_ENV);
	for platform_auth in [false, true] {
		if platform_auth {
			env::set_var(ANTHROPIC_API_KEY_ENV, "platform-key");
			env::set_var(ANTHROPIC_OAUTH_TOKEN_ENV, "platform-oauth");
		} else {
			env::remove_var(ANTHROPIC_API_KEY_ENV);
			env::remove_var(ANTHROPIC_OAUTH_TOKEN_ENV);
		}
		let request = shared::http_client()
			.post(ANTHROPIC_API_URL)
			.headers(provider.auth_headers(&params).unwrap())
			.build()
			.unwrap();
		assert_eq!(request.headers()["x-api-key"], "private-request-key");
		assert!(!request.headers().contains_key("Authorization"));
		assert!(!format!("{request:?}").contains("private-request-key"));
	}
	for (name, original) in [
		(ANTHROPIC_API_KEY_ENV, original_key),
		(ANTHROPIC_OAUTH_TOKEN_ENV, original_oauth),
	] {
		match original {
			Some(value) => env::set_var(name, value),
			None => env::remove_var(name),
		}
	}
}

#[test]
#[serial]
fn test_oauth_token_priority() {
	let provider = AnthropicProvider::new();

	// Set OAuth token
	env::set_var(ANTHROPIC_OAUTH_TOKEN_ENV, "test-oauth-token");

	// get_api_key should return error when OAuth is set
	let result = provider.get_api_key();
	assert!(result.is_err());
	assert!(result.unwrap_err().to_string().contains("OAuth authentication"));

	// Clean up
	env::remove_var(ANTHROPIC_OAUTH_TOKEN_ENV);
}

#[test]
#[serial]
fn test_api_key_fallback() {
	let provider = AnthropicProvider::new();

	// Remove OAuth token if set
	env::remove_var(ANTHROPIC_OAUTH_TOKEN_ENV);

	// Set API key
	env::set_var(ANTHROPIC_API_KEY_ENV, "test-api-key");

	// get_api_key should return the API key
	let result = provider.get_api_key();
	assert!(result.is_ok());
	assert_eq!(result.unwrap(), "test-api-key");

	// Clean up
	env::remove_var(ANTHROPIC_API_KEY_ENV);
}

#[test]
#[serial]
fn test_no_auth_error() {
	let provider = AnthropicProvider::new();

	// Remove both OAuth and API key
	env::remove_var(ANTHROPIC_OAUTH_TOKEN_ENV);
	env::remove_var(ANTHROPIC_API_KEY_ENV);

	// get_api_key should return error
	let result = provider.get_api_key();
	assert!(result.is_err());
	let error_msg = result.unwrap_err().to_string();
	assert!(error_msg.contains("ANTHROPIC_API_KEY") || error_msg.contains("ANTHROPIC_OAUTH_TOKEN"));
}

#[test]
fn test_supports_model_case_insensitive() {
	let provider = AnthropicProvider::new();

	// Test lowercase (already working)
	assert!(provider.supports_model("claude-haiku-4-5"));
	assert!(provider.supports_model("claude-sonnet-4-6"));
	assert!(provider.supports_model("claude-opus-4-7"));

	// Test uppercase
	assert!(provider.supports_model("CLAUDE-HAIKU-4-5"));
	assert!(provider.supports_model("CLAUDE-SONNET-4-6"));
	assert!(provider.supports_model("CLAUDE-OPUS-4-7"));
	// Test mixed case
	assert!(provider.supports_model("ClaUde-Haiku-4-5"));
	assert!(provider.supports_model("CLAUDE-Sonnet-4-6"));
}

#[test]
fn test_retired_models_unsupported() {
	let provider = AnthropicProvider::new();

	// Retired per the live deprecations page (Sonnet 4.5 is deprecated and
	// dropped ahead of its retirement): the strict table lookup rejects them
	for model in [
		"claude-sonnet-4-5-20250929",
		"claude-sonnet-4-5",
		"claude-opus-4-1-20250805",
		"claude-opus-4-1",
		"claude-opus-4-20250514",
		"claude-opus-4-0",
		"claude-opus-4",
		"claude-sonnet-4-20250514",
		"claude-sonnet-4-0",
		"claude-sonnet-4",
		"claude-3-7-sonnet-20250219",
		"claude-3-7-sonnet",
		"claude-3-5-sonnet",
		"claude-3.5-sonnet",
		"claude-3-5-haiku-20241022",
		"claude-3-5-haiku",
		"claude-3.5-haiku",
		"claude-3-opus",
		"claude-3-sonnet",
		"claude-3-haiku-20240307",
		"claude-3-haiku",
	] {
		assert!(!provider.supports_model(model), "{model} should be unsupported");
		assert!(
			provider.get_model_pricing(model).is_none(),
			"{model} should have no pricing"
		);
	}
	// No such model exists; thinking must not be enabled for it
	assert!(!THINKING_MODELS.contains(&"sonnet-4-7"));
	assert!(!THINKING_MODELS.contains(&"3-7-sonnet"));
}

#[test]
fn test_supports_vision_case_insensitive() {
	let provider = AnthropicProvider::new();

	assert!(provider.supports_vision("claude-sonnet-5"));
	assert!(provider.supports_vision("claude-opus-4-6"));
	assert!(provider.supports_vision("claude-sonnet-4-6"));
	assert!(provider.supports_vision("claude-haiku-4-5"));

	// Test lowercase
	assert!(provider.supports_vision("claude-opus-4-7"));

	// Test uppercase
	assert!(provider.supports_vision("CLAUDE-HAIKU-4-5"));
	assert!(provider.supports_vision("CLAUDE-OPUS-4-7"));
	// Test mixed case
	assert!(provider.supports_vision("ClaUde-HaiKu-4-5"));
}

#[test]
fn structured_outputs_follow_the_documented_model_list() {
	let provider = AnthropicProvider::new();
	for model in [
		"claude-opus-5-6",
		"claude-opus-5-5",
		"claude-sonnet-5-6",
		"claude-sonnet-5-5",
		"claude-haiku-5-5",
		"claude-fable-5-1",
		"claude-fable-5-2",
		"claude-haiku-4-5",
	] {
		assert!(provider.supports_structured_output(model), "{model}");
		assert!(provider.enforces_response_schema(model), "{model}");
	}
	assert!(!provider.supports_structured_output("claude-3-7-sonnet-latest"));
}

#[test]
fn output_format_schema_moves_unsupported_bounds_into_descriptions() {
	let schema = serde_json::json!({
		"type": "object",
		"required": ["maximum", "tags"],
		"properties": {
			// A property named like a keyword stays.
			"maximum": {"type": "integer", "minimum": 1, "maximum": 10, "description": "Cap."},
			"tags": {
				"type": "array",
				"minItems": 1,
				"maxItems": 0,
				"items": {"anyOf": [{"type": "object", "properties": {"t": {"type": "string", "maxLength": 0}}}]}
			},
			"many": {"type": "array", "minItems": 2, "items": {"type": "string"}}
		}
	});
	let sent = output_format_schema(&schema);

	assert_eq!(sent["additionalProperties"], false);
	let cap = &sent["properties"]["maximum"];
	assert!(cap.get("minimum").is_none() && cap.get("maximum").is_none());
	assert_eq!(cap["description"], "Cap.\n\n{minimum: 1, maximum: 10}");
	let tags = &sent["properties"]["tags"];
	assert_eq!(tags["minItems"], 1, "minItems 0/1 is supported");
	assert_eq!(tags["description"], "{maxItems: 0}");
	let nested = &tags["items"]["anyOf"][0];
	assert_eq!(nested["additionalProperties"], false);
	assert_eq!(nested["properties"]["t"]["description"], "{maxLength: 0}");
	assert_eq!(sent["properties"]["many"]["description"], "{minItems: 2}");
	assert!(sent["properties"]["many"].get("minItems").is_none());
}

/// Claude 5.6 answers a keyword outside JSON Schema with a 400.
#[test]
fn output_format_schema_moves_nonstandard_keywords_into_descriptions() {
	let schema = serde_json::json!({
		"type": "object",
		"x-order": 1,
		"required": ["nullable"],
		"properties": {
			// A property named like a nonstandard keyword stays.
			"nullable": {"type": "string", "nullable": true, "description": "Name."},
			"kind": {"$ref": "#/$defs/kind"}
		},
		"$defs": {"kind": {"type": "string", "enum": ["a", "b"], "title": "Kind", "example": "a"}}
	});
	let sent = output_format_schema(&schema);

	assert_eq!(sent["description"], "{x-order: 1}");
	assert!(sent.get("x-order").is_none());
	assert_eq!(
		sent["properties"]["nullable"],
		serde_json::json!({"type": "string", "description": "Name.\n\n{nullable: true}"})
	);
	assert_eq!(sent["properties"]["kind"], serde_json::json!({"$ref": "#/$defs/kind"}));
	assert_eq!(
		sent["$defs"]["kind"],
		serde_json::json!({"type": "string", "enum": ["a", "b"], "title": "Kind", "description": "{example: \"a\"}"})
	);
}

#[test]
fn test_get_model_pricing() {
	let provider = AnthropicProvider::new();

	// Test Sonnet 4.6 pricing
	let pricing = provider.get_model_pricing("claude-sonnet-4-6").unwrap();
	assert_eq!(pricing.input_price_per_1m, 3.0);
	assert_eq!(pricing.output_price_per_1m, 15.0);
	assert_eq!(pricing.cache_write_price_per_1m, 3.75);
	assert_eq!(pricing.cache_read_price_per_1m, 0.30);

	// Test Opus 4.7 pricing
	let pricing = provider.get_model_pricing("claude-opus-4-7").unwrap();
	assert_eq!(pricing.input_price_per_1m, 5.0);
	assert_eq!(pricing.output_price_per_1m, 25.0);
	assert_eq!(pricing.cache_write_price_per_1m, 6.25);
	assert_eq!(pricing.cache_read_price_per_1m, 0.50);

	// Test Opus 4.7 context window
	assert_eq!(provider.get_max_input_tokens("claude-opus-4-7"), 1_000_000);

	// Test Haiku 4.5 pricing
	let pricing = provider.get_model_pricing("claude-haiku-4-5").unwrap();
	assert_eq!(pricing.input_price_per_1m, 1.00);
	assert_eq!(pricing.output_price_per_1m, 5.00);
	assert_eq!(pricing.cache_write_price_per_1m, 1.25);
	assert_eq!(pricing.cache_read_price_per_1m, 0.10);

	// Test case insensitive
	let pricing = provider.get_model_pricing("CLAUDE-SONNET-4-6").unwrap();
	assert_eq!(pricing.input_price_per_1m, 3.0);

	// Test unknown model
	assert!(provider.get_model_pricing("unknown-model").is_none());
}

#[tokio::test]
#[serial_test::serial]
async fn schema_enforcement_failure_is_an_error_even_with_a_tool_call() {
	let body = r#"{"id":"mock","content":[{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Os"}}],"usage":{"input_tokens":10,"output_tokens":30},"stop_reason":"schema_enforcement_failed"}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("ANTHROPIC_API_URL", mock.url.clone());
	let messages = [Message::user("weather?")];
	let params = ChatCompletionParams::new(&messages, "claude-opus-5-6", 100).with_api_key("mock-key".to_owned());

	let error = AnthropicProvider::new().chat_completion(params).await.unwrap_err();
	assert!(matches!(
		error.downcast_ref::<crate::errors::StructuredOutputError>(),
		Some(crate::errors::StructuredOutputError::ValidationFailed { .. })
	));
}

#[test]
fn sonnet_5_6_does_not_fall_through_to_sonnet_5() {
	let provider = AnthropicProvider::new();
	let model = "claude-sonnet-5-6";
	assert!(provider.supports_model(model));
	let pricing = provider.get_model_pricing(model).unwrap();
	assert_eq!(pricing.input_price_per_1m, 2.0);
	assert_eq!(pricing.output_price_per_1m, 10.0);
	assert_eq!(pricing.cache_write_price_per_1m, 2.5);
	assert_eq!(pricing.cache_read_price_per_1m, 0.10);
	assert_eq!(provider.get_max_input_tokens(model), 1_000_000);
	assert!(provider.supports_vision(model));
	assert_eq!(effective_max_tokens(model, 0), 128_000);
	assert_eq!(effort_value(model, ReasoningEffort::XHigh, true), "xhigh");
	assert_eq!(effort_value(model, ReasoningEffort::Max, true), "max");
}

#[test]
fn opus_5_5_and_5_6_do_not_fall_through_to_opus_5() {
	for model in ["claude-opus-5-5", "claude-opus-5-6"] {
		check_opus_5_minor(model);
	}
}

fn check_opus_5_minor(model: &str) {
	let provider = AnthropicProvider::new();

	assert!(provider.supports_model(model));

	// Must not fall through to the Opus 5 row.
	let pricing = provider.get_model_pricing(model).unwrap();
	assert_eq!(pricing.input_price_per_1m, 4.0);
	assert_eq!(pricing.output_price_per_1m, 20.0);
	assert_eq!(pricing.cache_write_price_per_1m, 5.0);
	assert_eq!(pricing.cache_read_price_per_1m, 0.20);

	assert_eq!(provider.get_max_input_tokens(model), 1_000_000);
	assert!(provider.supports_vision(model));
	assert!(ADAPTIVE_ONLY_MODELS.iter().any(|p| model.contains(p)));
	assert!(EFFORT_PARAM_MODELS.iter().any(|p| model.contains(p)));
	assert_eq!(effort_value(model, ReasoningEffort::XHigh, true), "xhigh");
	assert_eq!(effort_value(model, ReasoningEffort::Max, true), "max");
}

#[test]
fn test_opus_5() {
	let provider = AnthropicProvider::new();
	let model = "claude-opus-5";

	assert!(provider.supports_model(model));

	let pricing = provider.get_model_pricing(model).unwrap();
	assert_eq!(pricing.input_price_per_1m, 5.0);
	assert_eq!(pricing.output_price_per_1m, 25.0);
	assert_eq!(pricing.cache_write_price_per_1m, 6.25);
	assert_eq!(pricing.cache_read_price_per_1m, 0.50);

	assert_eq!(provider.get_max_input_tokens(model), 1_000_000);
	assert!(provider.supports_vision(model));
	assert!(THINKING_MODELS.contains(&"opus-5"));
	assert!(ADAPTIVE_THINKING_MODELS.contains(&"opus-5"));
	assert!(EFFORT_PARAM_MODELS.contains(&"opus-5"));
	assert_eq!(effort_value(model, ReasoningEffort::XHigh, true), "xhigh");
	assert_eq!(effort_value(model, ReasoningEffort::Max, true), "max");
}

#[test]
fn test_fable_5() {
	let provider = AnthropicProvider::new();

	let model = "claude-fable-5";
	assert!(provider.supports_model(model));

	// $10/$50, cache write 1.25x = 12.50, cache read 0.1x = 1.00
	let pricing = provider.get_model_pricing(model).unwrap();
	assert_eq!(pricing.input_price_per_1m, 10.0);
	assert_eq!(pricing.output_price_per_1m, 50.0);
	assert_eq!(pricing.cache_write_price_per_1m, 12.50);
	assert_eq!(pricing.cache_read_price_per_1m, 1.00);

	// 1M context window and vision
	assert_eq!(provider.get_max_input_tokens(model), 1_000_000);
	assert!(provider.supports_vision(model));
}

#[test]
fn test_fable_5_1() {
	let provider = AnthropicProvider::new();

	let model = "claude-fable-5-1";
	assert!(provider.supports_model(model));

	// Cache read is 0.025x input ($0.25), not the 0.1x every other Claude
	// uses — proves the 5.1 row is matched ahead of the "claude-fable-5" row.
	let pricing = provider.get_model_pricing(model).unwrap();
	assert_eq!(pricing.input_price_per_1m, 10.0);
	assert_eq!(pricing.output_price_per_1m, 50.0);
	assert_eq!(pricing.cache_write_price_per_1m, 12.50);
	assert_eq!(pricing.cache_read_price_per_1m, 0.25);

	assert_eq!(provider.get_max_input_tokens(model), 1_000_000);
	assert_eq!(effort_value(model, ReasoningEffort::XHigh, true), "xhigh");
}

#[test]
fn test_fable_5_2() {
	let provider = AnthropicProvider::new();

	let model = "claude-fable-5-2";
	assert!(provider.supports_model(model));

	// $8/$40, cache write 1.25x = $10, cache read 0.025x = $0.20: proves the
	// 5.2 row is matched ahead of the "claude-fable-5" row.
	let pricing = provider.get_model_pricing(model).unwrap();
	assert_eq!(pricing.input_price_per_1m, 8.0);
	assert_eq!(pricing.output_price_per_1m, 40.0);
	assert_eq!(pricing.cache_write_price_per_1m, 10.0);
	assert_eq!(pricing.cache_read_price_per_1m, 0.20);

	// 1M of each: input $8 + output $40 + 5m write $10 + 1h write (2x input) $16
	// + cache read $0.20.
	let cost = calculate_anthropic_cost(model, 1_000_000, 1_000_000, 1_000_000, 1_000_000, 1_000_000).unwrap();
	assert!((cost - 74.20).abs() < 1e-9);

	assert_eq!(provider.get_max_input_tokens(model), 1_000_000);
	assert_eq!(effective_max_tokens(model, 0), 128_000);
	assert!(provider.supports_vision(model));
	assert_eq!(effort_value(model, ReasoningEffort::XHigh, true), "xhigh");
	assert_eq!(effort_value(model, ReasoningEffort::Max, true), "max");

	// Mythos 5.2 (limited availability) has the same rates in its own row.
	let mythos = provider.get_model_pricing("claude-mythos-5-2").unwrap();
	assert_eq!(mythos.input_price_per_1m, 8.0);
	assert_eq!(mythos.output_price_per_1m, 40.0);
	assert_eq!(mythos.cache_write_price_per_1m, 10.0);
	assert_eq!(mythos.cache_read_price_per_1m, 0.20);
}

#[test]
fn test_sonnet_5_5() {
	let provider = AnthropicProvider::new();
	let model = "claude-sonnet-5-5";

	assert!(provider.supports_model(model));

	let pricing = provider.get_model_pricing(model).unwrap();
	assert_eq!(pricing.input_price_per_1m, 2.0);
	assert_eq!(pricing.output_price_per_1m, 10.0);
	assert_eq!(pricing.cache_write_price_per_1m, 2.50);
	assert_eq!(pricing.cache_read_price_per_1m, 0.10);

	assert_eq!(provider.get_max_input_tokens(model), 1_000_000);
	assert!(provider.supports_vision(model));
	assert!(ADAPTIVE_ONLY_MODELS.iter().any(|p| model.contains(p)));
	assert!(EFFORT_PARAM_MODELS.iter().any(|p| model.contains(p)));
	assert_eq!(effort_value(model, ReasoningEffort::XHigh, true), "xhigh");
	assert_eq!(effort_value(model, ReasoningEffort::Max, true), "max");
}

#[test]
fn test_sonnet_5() {
	let provider = AnthropicProvider::new();

	let model = "claude-sonnet-5";
	assert!(provider.supports_model(model));

	assert!(THINKING_MODELS.contains(&"sonnet-5"));
	assert!(ADAPTIVE_THINKING_MODELS.contains(&"sonnet-5"));
	assert!(ADAPTIVE_ONLY_MODELS.contains(&"sonnet-5"));
	assert!(EFFORT_PARAM_MODELS.contains(&"sonnet-5"));
	assert_eq!(effort_value(model, ReasoningEffort::XHigh, true), "xhigh");
}

#[test]
fn test_mythos_5() {
	let provider = AnthropicProvider::new();

	// Project Glasswing only, but same pricing/capabilities as Fable 5
	let model = "claude-mythos-5";
	assert!(provider.supports_model(model));

	// $10/$50, cache write 1.25x = 12.50, cache read 0.1x = 1.00
	let pricing = provider.get_model_pricing(model).unwrap();
	assert_eq!(pricing.input_price_per_1m, 10.0);
	assert_eq!(pricing.output_price_per_1m, 50.0);
	assert_eq!(pricing.cache_write_price_per_1m, 12.50);
	assert_eq!(pricing.cache_read_price_per_1m, 1.00);

	// 1M context window and vision
	assert_eq!(provider.get_max_input_tokens(model), 1_000_000);
	assert!(provider.supports_vision(model));
}

#[test]
fn parallel_tool_results_share_one_user_message() {
	let mut assistant = Message::assistant("");
	assistant.tool_calls = Some(serde_json::json!([
		{"id": "toolu_a", "name": "first", "arguments": {}, "meta": null},
		{"id": "toolu_b", "name": "second", "arguments": {}, "meta": null}
	]));

	let messages = vec![
		assistant,
		Message::tool("result A", "toolu_a", "first"),
		Message::tool("result B", "toolu_b", "second"),
	];

	let converted = convert_messages(&messages);
	assert_eq!(converted.len(), 2);
	assert_eq!(converted[0].role, "assistant");
	assert_eq!(converted[1].role, "user");

	let user_content = serde_json::to_value(&converted[1].content).unwrap();
	let blocks = user_content.as_array().unwrap();
	assert_eq!(blocks.len(), 2);
	assert_eq!(blocks[0]["type"], "tool_result");
	assert_eq!(blocks[0]["tool_use_id"], "toolu_a");
	assert_eq!(blocks[1]["type"], "tool_result");
	assert_eq!(blocks[1]["tool_use_id"], "toolu_b");
}

#[test]
fn tool_results_merge_following_user_hint() {
	let messages = vec![
		Message::tool("result A", "toolu_a", "first"),
		Message::tool("result B", "toolu_b", "second"),
		Message::user("Please use those results."),
	];

	let converted = convert_messages(&messages);
	assert_eq!(converted.len(), 1);
	assert_eq!(converted[0].role, "user");

	let content = serde_json::to_value(&converted[0].content).unwrap();
	let blocks = content.as_array().unwrap();
	assert_eq!(blocks.len(), 3);
	assert_eq!(blocks[0]["tool_use_id"], "toolu_a");
	assert_eq!(blocks[1]["tool_use_id"], "toolu_b");
	assert_eq!(blocks[2]["type"], "text");
	assert_eq!(blocks[2]["text"], "Please use those results.");
}

#[test]
fn test_haiku_5_5() {
	let provider = AnthropicProvider::new();
	let model = "claude-haiku-5-5";
	assert!(provider.supports_model(model));
	assert!(provider.supports_model("CLAUDE-HAIKU-5-5"));
	assert_eq!(provider.get_max_input_tokens(model), 1_000_000);
	assert!(provider.supports_vision(model));
	assert!(provider.supports_caching(model));
	assert!(provider.supports_structured_output(model));
	let pricing = provider.get_model_pricing(model).unwrap();
	assert_eq!(pricing.input_price_per_1m, 0.10);
	assert_eq!(pricing.output_price_per_1m, 0.50);
	assert_eq!(pricing.cache_write_price_per_1m, 0.125);
	assert_eq!(pricing.cache_read_price_per_1m, 0.01);
	assert!(THINKING_MODELS.iter().any(|p| model.contains(p)));
	assert!(ADAPTIVE_THINKING_MODELS.iter().any(|p| model.contains(p)));
	assert!(ADAPTIVE_ONLY_MODELS.iter().any(|p| model.contains(p)));
	assert!(EFFORT_PARAM_MODELS.iter().any(|p| model.contains(p)));
	for (effort, expected) in [
		(ReasoningEffort::Low, "low"),
		(ReasoningEffort::Medium, "medium"),
		(ReasoningEffort::High, "high"),
		(ReasoningEffort::XHigh, "xhigh"),
		(ReasoningEffort::Max, "max"),
	] {
		assert_eq!(effort_value(model, effort, true), expected);
	}
}

#[test]
fn haiku_5_5_cost_tiers_include_all_prompt_tokens() {
	for prompt_tokens in [99_999, 100_000, 100_001] {
		// Each input category independently crosses the boundary, including
		// both cache-write TTLs. Output alone must never select the high tier.
		for category in 0..4 {
			let mut tokens = [0; 4];
			tokens[category] = prompt_tokens;
			let cost = calculate_anthropic_cost(
				"CLAUDE-HAIKU-5-5",
				tokens[0],
				1_000_000,
				tokens[1],
				tokens[2],
				tokens[3],
			)
			.unwrap();
			let rate = [0.10, 0.125, 0.20, 0.01][category];
			let multiplier = if prompt_tokens > 100_000 { 5.0 } else { 1.0 };
			let expected = (prompt_tokens as f64 / 1_000_000.0 * rate + 0.50) * multiplier;
			assert!((cost - expected).abs() < 1e-12);
		}
	}
	// The combined prompt crosses 100k even though each individual counter doesn't.
	let cost = calculate_anthropic_cost("claude-haiku-5-5", 25_001, 10_000, 25_000, 25_000, 25_000).unwrap();
	assert!((cost - 0.0793755).abs() < 1e-12);
	// Other Claude models must not acquire Haiku's tiered pricing.
	let cost = calculate_anthropic_cost("claude-haiku-4-5", 100_001, 1_000_000, 0, 0, 0).unwrap();
	assert!((cost - 5.100001).abs() < 1e-12);
}

#[test]
fn tool_images_stay_inside_the_matching_tool_result() {
	for text in ["caption", ""] {
		let converted = convert_messages(&[shared::tests::tool_image_message(text)]);
		let value = serde_json::to_value(&converted).unwrap();
		let result = &value[0]["content"][0];
		assert_eq!(result["type"], "tool_result");
		assert_eq!(result["tool_use_id"], "call_image");
		let offset = usize::from(!text.is_empty());
		assert_eq!(result["content"][offset]["type"], "image");
		assert_eq!(result["content"][offset]["source"]["data"], "aW1hZ2U=");
		assert_eq!(
			result["content"][offset + 1]["source"]["url"],
			"https://example.com/screenshot.jpg"
		);
	}
}

#[test]
fn thinking_off_follows_each_model_switch() {
	let off = |model: &str| {
		let mut body = serde_json::json!({});
		apply_thinking_off(model, &mut body);
		body
	};

	// Always-on models: "disabled" is a 400, so drop effort to "low" instead.
	for model in [
		"claude-opus-5-6",
		"claude-opus-5-5",
		"claude-sonnet-5-6",
		"claude-fable-5",
		"claude-fable-5-1",
		"claude-fable-5-2",
		"claude-mythos-5",
		"claude-mythos-5-1",
		"claude-mythos-5-2",
	] {
		assert_eq!(
			off(model),
			serde_json::json!({"output_config": {"effort": "low"}}),
			"{model}"
		);
	}

	// Sonnet 5.5 rejects "disabled"; "between_tools" is its off switch.
	assert_eq!(
		off("claude-sonnet-5-5"),
		serde_json::json!({"thinking": {"type": "between_tools"}})
	);

	for model in ["claude-opus-5", "claude-sonnet-5", "claude-haiku-5-5"] {
		assert_eq!(
			off(model),
			serde_json::json!({"thinking": {"type": "disabled"}}),
			"{model}"
		);
	}

	// Thinking is already off by default on these models.
	for model in [
		"claude-opus-4-8",
		"claude-opus-4-7",
		"claude-opus-4-6",
		"claude-sonnet-4-6",
		"claude-opus-4-5",
		"claude-haiku-4-5",
	] {
		assert_eq!(off(model), serde_json::json!({}), "{model}");
	}
}

#[test]
fn test_effective_max_tokens() {
	// An explicit cap always wins.
	assert_eq!(effective_max_tokens("claude-opus-5-5", 1024), 1024);

	// 0 = no limit: the model's output ceiling, never an omitted field.
	assert_eq!(effective_max_tokens("claude-opus-5-5", 0), 128_000);
	assert_eq!(effective_max_tokens("claude-sonnet-4-6", 0), 128_000);
	assert_eq!(effective_max_tokens("claude-opus-4-5", 0), 64_000);
	assert_eq!(effective_max_tokens("claude-haiku-4-5", 0), 64_000);
	assert_eq!(effective_max_tokens("claude-3-haiku", 0), 4_096);
}

#[test]
fn test_calculate_cost_with_cache_full_breakdown() {
	// claude-opus-4-7: 5.00 input / 25.00 output / 6.25 cache write / 0.50 cache read per 1M
	let cost = calculate_cost_with_cache(
		"claude-opus-4-7",
		CacheTokenUsage {
			regular_input_tokens: 1_000_000,
			cache_creation_tokens: 1_000_000,
			cache_creation_tokens_1h: 1_000_000,
			cache_read_tokens: 1_000_000,
			output_tokens: 1_000_000,
		},
	)
	.unwrap();
	// 5.00 + 6.25 + 10.00 (2x base) + 0.50 + 25.00 = 46.75
	assert!((cost - 46.75).abs() < 1e-9, "got {cost}");
}

#[test]
fn test_calculate_cost_with_cache_zero_usage() {
	let cost = calculate_cost_with_cache(
		"claude-sonnet-4-6",
		CacheTokenUsage {
			regular_input_tokens: 0,
			cache_creation_tokens: 0,
			cache_creation_tokens_1h: 0,
			cache_read_tokens: 0,
			output_tokens: 0,
		},
	)
	.unwrap();
	assert_eq!(cost, 0.0);
}

#[test]
fn test_calculate_cost_with_cache_unknown_model_is_none() {
	let usage = CacheTokenUsage {
		regular_input_tokens: 100,
		cache_creation_tokens: 0,
		cache_creation_tokens_1h: 0,
		cache_read_tokens: 0,
		output_tokens: 10,
	};
	assert!(calculate_cost_with_cache("not-a-claude", usage).is_none());
}

#[test]
fn test_calculate_cost_haiku_5_5_long_context_multiplier() {
	// Identical token mix, straddling the 100k prompt-token threshold:
	// prompt tokens = regular input + cache reads.
	let just_below = calculate_anthropic_cost("claude-haiku-5-5", 99_999, 1_000, 0, 0, 0).unwrap();
	let just_above = calculate_anthropic_cost("claude-haiku-5-5", 100_001, 1_000, 0, 0, 0).unwrap();
	// The 5x long-context multiplier dominates the 2-token difference.
	assert!(
		(just_above - just_below * 5.0).abs() < 1e-4,
		"below {just_below} above {just_above}"
	);
}

#[test]
fn test_effort_value_xhigh_and_max_ceiling() {
	// XHigh passes through on models that list it...
	assert_eq!(effort_value("claude-opus-5", ReasoningEffort::XHigh, false), "xhigh");
	// ...and collapses to high on models that do not.
	assert_eq!(effort_value("claude-haiku-4-5", ReasoningEffort::XHigh, false), "high");
	// Max needs adaptive support; otherwise it floors to high.
	assert_eq!(effort_value("claude-opus-5", ReasoningEffort::Max, true), "max");
	assert_eq!(effort_value("claude-opus-5", ReasoningEffort::Max, false), "high");
	assert_eq!(effort_value("claude-sonnet-4-6", ReasoningEffort::Low, false), "low");
	assert_eq!(
		effort_value("claude-sonnet-4-6", ReasoningEffort::Medium, false),
		"medium"
	);
	assert_eq!(effort_value("claude-sonnet-4-6", ReasoningEffort::High, false), "high");
}

#[test]
fn test_apply_thinking_off_per_model_family() {
	let mut body = serde_json::json!({});
	apply_thinking_off("claude-opus-5-5", &mut body);
	assert_eq!(body["output_config"]["effort"], "low");
	assert!(body.get("thinking").is_none());

	let mut body = serde_json::json!({});
	apply_thinking_off("claude-fable-5", &mut body);
	assert_eq!(body["output_config"]["effort"], "low");

	let mut body = serde_json::json!({});
	apply_thinking_off("claude-sonnet-5-5", &mut body);
	assert_eq!(body["thinking"]["type"], "between_tools");

	let mut body = serde_json::json!({});
	apply_thinking_off("claude-opus-5", &mut body);
	assert_eq!(body["thinking"]["type"], "disabled");

	let mut body = serde_json::json!({});
	apply_thinking_off("claude-sonnet-5", &mut body);
	assert_eq!(body["thinking"]["type"], "disabled");

	// Models that default to thinking-off get nothing.
	let mut body = serde_json::json!({});
	apply_thinking_off("claude-opus-4-5", &mut body);
	assert!(body.as_object().unwrap().is_empty());
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_via_mock_http_splits_blocks_and_cache_usage() {
	let body = r#"{"id":"mock-anthropic","content":[{"type":"text","text":"final answer"},{"type":"thinking","thinking":"step by step"},{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Oslo"}}],"usage":{"input_tokens":10,"output_tokens":30,"cache_creation_input_tokens":2,"cache_read_input_tokens":4},"stop_reason":"tool_use"}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("ANTHROPIC_API_URL", mock.url.clone());

	let provider = AnthropicProvider::new();
	let params = ChatCompletionParams::new(&[], "claude-sonnet-4-6", 10).with_api_key("mock-key".to_owned());
	let response = provider.chat_completion(params).await.expect("mock completion");

	// Text blocks become content; thinking rides its own block; tool_use maps to calls.
	assert_eq!(response.content, "final answer");
	assert_eq!(
		response.thinking.as_ref().expect("thinking present").content,
		"step by step"
	);
	let calls = response.tool_calls.expect("tool calls present");
	assert_eq!(calls.len(), 1);
	assert_eq!(calls[0].name, "get_weather");
	assert_eq!(calls[0].arguments["city"], "Oslo");

	let usage = response.exchange.usage.expect("usage present");
	assert_eq!(usage.input_tokens, 10);
	assert_eq!(usage.cache_write_tokens, 2);
	assert_eq!(usage.cache_read_tokens, 4);
	assert!(usage.cost.unwrap_or(0.0) > 0.0, "cost computed from the pricing table");
	assert_eq!(response.finish_reason.as_deref(), Some("tool_use"));

	let requests = mock.requests();
	let req_body: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(req_body["model"], "claude-sonnet-4-6");
	for field in ["temperature", "top_p", "top_k"] {
		assert!(req_body.get(field).is_none(), "{field} must not be sent");
	}
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_sends_output_config_format_next_to_effort() {
	let body = r#"{"id":"mock-anthropic","content":[{"type":"thinking","thinking":""},{"type":"text","text":"{\"verdict\":\"PASS\"}"}],"usage":{"input_tokens":10,"output_tokens":5},"stop_reason":"end_turn"}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("ANTHROPIC_API_URL", mock.url.clone());

	let schema = serde_json::json!({
		"type": "object",
		"required": ["verdict"],
		"properties": {"verdict": {"type": "string", "enum": ["PASS", "GAPS"]}}
	});
	let mut params = ChatCompletionParams::new(&[], "claude-opus-5-5", 100).with_api_key("mock-key".to_owned());
	params.reasoning_effort = Some(ReasoningEffort::Medium);
	params.response_format = Some(crate::llm::types::StructuredOutputRequest {
		format: OutputFormat::JsonSchema,
		mode: crate::llm::types::ResponseMode::Strict,
		schema: Some(schema),
	});
	let response = AnthropicProvider::new()
		.chat_completion(params)
		.await
		.expect("mock completion");
	assert_eq!(response.structured_output, Some(serde_json::json!({"verdict": "PASS"})));

	let req_body: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).expect("request json");
	assert_eq!(req_body["output_config"]["effort"], "medium");
	assert_eq!(req_body["output_config"]["format"]["type"], "json_schema");
	assert_eq!(
		req_body["output_config"]["format"]["schema"]["additionalProperties"],
		false
	);
	assert!(req_body.get("tools").is_none(), "no forced tool call");
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_via_mock_http_surfaces_http_error() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(
		400,
		r#"{"type":"error","error":{"type":"invalid_request_error","message":"bad request"}}"#.to_string(),
	)]);
	let _env = EnvGuard::new().set("ANTHROPIC_API_URL", mock.url.clone());

	let provider = AnthropicProvider::new();
	let params = ChatCompletionParams::new(&[], "claude-sonnet-4-6", 10).with_api_key("mock-key".to_owned());
	let err = provider.chat_completion(params).await.expect_err("http error surfaces");
	assert!(
		err.to_string().contains("Anthropic API error"),
		"unexpected error: {err}"
	);
}

/// Content blocks of one assistant turn as Anthropic returns them: signed and
/// redacted thinking first, then text and a tool call.
fn thinking_turn_blocks() -> serde_json::Value {
	serde_json::json!([
		{"type": "thinking", "thinking": "plan", "signature": "sig-1"},
		{"type": "redacted_thinking", "data": "opaque"},
		{"type": "text", "text": "checking"},
		{"type": "tool_use", "id": "toolu_a", "name": "first", "input": {"q": 1}}
	])
}

fn assistant_with_items(provider: &str, items: serde_json::Value, tool_ids: &[&str]) -> Message {
	let mut message = Message::assistant("checking");
	message.provider_items = Some(serde_json::json!({"provider": provider, "items": items}));
	if !tool_ids.is_empty() {
		message.tool_calls = Some(serde_json::Value::Array(
			tool_ids
				.iter()
				.map(|id| serde_json::json!({"id": id, "name": "first", "arguments": {"q": 1}, "meta": null}))
				.collect(),
		));
	}
	message
}

fn request_with_thinking(thinking: Option<serde_json::Value>, messages: &[Message]) -> serde_json::Value {
	let mut body = serde_json::json!({"messages": convert_messages(messages)});
	if let Some(thinking) = thinking {
		body["thinking"] = thinking;
	}
	body
}

fn block_types(message: &serde_json::Value) -> Vec<&str> {
	message["content"]
		.as_array()
		.unwrap()
		.iter()
		.map(|block| block["type"].as_str().unwrap())
		.collect()
}

#[test]
fn output_items_are_set_only_when_thinking_is_present() {
	let mut with_thinking = serde_json::json!({"content": thinking_turn_blocks()});
	set_response_output_items(&mut with_thinking);
	assert_eq!(with_thinking["output_items"]["provider"], PROVIDER_NAME);
	assert_eq!(with_thinking["output_items"]["items"], thinking_turn_blocks());

	let mut redacted_only = serde_json::json!({"content": [{"type": "redacted_thinking", "data": "x"}]});
	set_response_output_items(&mut redacted_only);
	assert!(redacted_only.get("output_items").is_some());

	let mut plain = serde_json::json!({"content": [{"type": "text", "text": "hi"}]});
	set_response_output_items(&mut plain);
	assert!(plain.get("output_items").is_none());
}

#[test]
fn thinking_blocks_replay_verbatim_in_original_order() {
	let messages = vec![
		Message::user("go"),
		assistant_with_items(PROVIDER_NAME, thinking_turn_blocks(), &["toolu_a"]),
	];
	let converted = serde_json::to_value(convert_messages(&messages)).unwrap();

	assert_eq!(converted[1]["role"], "assistant");
	// Signature, redacted payload and block order all survive untouched.
	assert_eq!(converted[1]["content"], thinking_turn_blocks());
}

#[test]
fn replay_falls_back_to_stored_fields_on_provider_or_tool_id_mismatch() {
	let other_provider = assistant_with_items("openai", thinking_turn_blocks(), &["toolu_a"]);
	let other_tool_id = assistant_with_items(PROVIDER_NAME, thinking_turn_blocks(), &["toolu_b"]);
	let missing_tool_calls = assistant_with_items(PROVIDER_NAME, thinking_turn_blocks(), &[]);

	for (message, expected_tool_id) in [
		(other_provider, Some("toolu_a")),
		(other_tool_id, Some("toolu_b")),
		(missing_tool_calls, None),
	] {
		let converted = serde_json::to_value(convert_messages(&[message])).unwrap();
		let blocks = converted[0]["content"].as_array().unwrap();
		assert!(
			blocks.iter().all(|block| !is_thinking_block(block)),
			"reconstructed content has no thinking: {blocks:?}"
		);
		assert_eq!(blocks[0]["type"], "text");
		assert_eq!(blocks.get(1).and_then(|block| block["id"].as_str()), expected_tool_id);
	}
}

#[test]
fn replayed_cache_control_lands_on_the_last_text_block() {
	let items = serde_json::json!([
		{"type": "thinking", "thinking": "plan", "signature": "sig-1"},
		{"type": "text", "text": "first"},
		{"type": "tool_use", "id": "toolu_a", "name": "first", "input": {}},
		{"type": "text", "text": "last"}
	]);

	let mut cached = assistant_with_items(PROVIDER_NAME, items.clone(), &["toolu_a"]);
	cached.cached = true;
	cached.cache_ttl = Some("1h".to_string());
	let converted = serde_json::to_value(convert_messages(&[cached])).unwrap();
	let blocks = &converted[0]["content"];
	assert_eq!(
		blocks[3]["cache_control"],
		serde_json::json!({"type": "ephemeral", "ttl": "1h"})
	);
	for untouched in [0, 1, 2] {
		assert!(blocks[untouched].get("cache_control").is_none(), "block {untouched}");
	}

	let uncached = assistant_with_items(PROVIDER_NAME, items, &["toolu_a"]);
	let converted = serde_json::to_value(convert_messages(&[uncached])).unwrap();
	assert!(converted[0]["content"][3].get("cache_control").is_none());
}

#[test]
fn block_binding_is_sent_on_every_adaptive_or_enabled_request() {
	let history = [
		Message::user("go"),
		assistant_with_items(PROVIDER_NAME, thinking_turn_blocks(), &["toolu_a"]),
	];

	for thinking in [
		serde_json::json!({"type": "adaptive"}),
		serde_json::json!({"type": "enabled", "budget_tokens": 2048}),
	] {
		let mut body = request_with_thinking(Some(thinking), &history);
		apply_thinking_replay_policy(&mut body, true);
		assert_eq!(
			body["thinking"]["block_binding"],
			serde_json::json!({"prefix_mismatch_behavior": "drop_block"})
		);
		assert_eq!(block_types(&body["messages"][1]).len(), 4, "thinking blocks kept");
		assert!(build_beta_header(&body).contains(THINKING_BINDING_BETA));
	}

	// Nothing replayed yet (turn one): still bound, so the thinking config, which
	// is part of the cached prompt, does not change on turn two.
	let mut no_replay = request_with_thinking(
		Some(serde_json::json!({"type": "adaptive"})),
		&[Message::user("go"), Message::assistant("hi")],
	);
	apply_thinking_replay_policy(&mut no_replay, true);
	assert_eq!(
		no_replay["thinking"]["block_binding"],
		serde_json::json!({"prefix_mismatch_behavior": "drop_block"})
	);
	assert!(build_beta_header(&no_replay).contains(THINKING_BINDING_BETA));
}

#[test]
fn block_binding_is_omitted_for_a_custom_api_url() {
	let history = [
		Message::user("go"),
		assistant_with_items(PROVIDER_NAME, thinking_turn_blocks(), &["toolu_a"]),
	];

	for thinking in [
		serde_json::json!({"type": "adaptive"}),
		serde_json::json!({"type": "enabled", "budget_tokens": 2048}),
	] {
		let mut body = request_with_thinking(Some(thinking), &history);
		apply_thinking_replay_policy(&mut body, false);
		// A gateway rejects the field, but the thinking blocks must still be
		// replayed: adaptive/enabled thinking needs them back during tool use.
		assert!(body["thinking"].get("block_binding").is_none(), "{body}");
		assert_eq!(block_types(&body["messages"][1]).len(), 4, "thinking blocks kept");
		assert!(!build_beta_header(&body).contains(THINKING_BINDING_BETA));
	}
}

#[test]
fn thinking_blocks_are_stripped_unless_thinking_binds() {
	let thinking_only = assistant_with_items(
		PROVIDER_NAME,
		serde_json::json!([{"type": "thinking", "thinking": "x", "signature": "s"}]),
		&[],
	);
	let history = [
		Message::user("go"),
		assistant_with_items(PROVIDER_NAME, thinking_turn_blocks(), &["toolu_a"]),
		thinking_only,
	];

	for thinking in [
		Some(serde_json::json!({"type": "disabled"})),
		Some(serde_json::json!({"type": "between_tools"})),
		None,
	] {
		let mut body = request_with_thinking(thinking, &history);
		apply_thinking_replay_policy(&mut body, true);

		// Text and tool_use stay; the message that was only thinking is gone.
		let messages = body["messages"].as_array().unwrap();
		assert_eq!(messages.len(), 2, "{body}");
		assert_eq!(block_types(&messages[1]), ["text", "tool_use"]);
		assert!(body["thinking"].get("block_binding").is_none());
		assert!(!build_beta_header(&body).contains(THINKING_BINDING_BETA));
	}
}

#[test]
fn beta_header_keeps_cache_betas_fixed_and_adds_the_ones_the_request_uses() {
	let plain = serde_json::json!({});
	assert_eq!(
		build_beta_header(&plain),
		"prompt-caching-2024-07-31,extended-cache-ttl-2025-04-11"
	);

	let bound = serde_json::json!({"thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}});
	assert_eq!(
		build_beta_header(&bound),
		"prompt-caching-2024-07-31,extended-cache-ttl-2025-04-11,thinking-binding-controls-2026-08-01"
	);

	let threaded = serde_json::json!({"thread": {"type": "create"}});
	assert_eq!(
		build_beta_header(&threaded),
		"prompt-caching-2024-07-31,extended-cache-ttl-2025-04-11,message-threads-2026-08-12"
	);
}

fn turn(
	content: &str,
	tool_calls: Option<Vec<ToolCall>>,
	structured_output: Option<serde_json::Value>,
	finish_reason: Option<&str>,
) -> ProviderResponse {
	ProviderResponse {
		content: content.to_string(),
		thinking: None,
		exchange: ProviderExchange::new(serde_json::json!({}), serde_json::json!({}), None, PROVIDER_NAME),
		tool_calls,
		finish_reason: finish_reason.map(str::to_string),
		structured_output,
		id: None,
	}
}

#[test]
fn empty_turn_detection() {
	let call = ToolCall {
		id: "toolu_a".to_string(),
		name: "first".to_string(),
		arguments: serde_json::json!({}),
	};

	for reason in ["end_turn", "tool_use"] {
		assert!(is_empty_turn(&turn("", None, None, Some(reason))), "{reason}");
		assert!(
			is_empty_turn(&turn(" \n", None, None, Some(reason))),
			"{reason} whitespace"
		);
		assert!(
			!is_empty_turn(&turn("text", None, None, Some(reason))),
			"{reason} with text"
		);
		assert!(
			!is_empty_turn(&turn("", Some(vec![call.clone()]), None, Some(reason))),
			"{reason} with tool calls"
		);
		assert!(
			!is_empty_turn(&turn("", None, Some(serde_json::json!({"a": 1})), Some(reason))),
			"{reason} with structured output"
		);
	}
	for reason in [Some("max_tokens"), Some("length"), Some("refusal"), None] {
		assert!(!is_empty_turn(&turn("", None, None, reason)), "{reason:?}");
	}
}

#[test]
fn add_usage_sums_every_counter_and_both_optionals() {
	let usage = |scale: u64, cost: Option<f64>, request_time_ms: Option<u64>| TokenUsage {
		input_tokens: scale,
		cache_read_tokens: 2 * scale,
		cache_write_tokens: 3 * scale,
		output_tokens: 4 * scale,
		reasoning_tokens: 5 * scale,
		total_tokens: 15 * scale,
		cost,
		request_time_ms,
	};

	let mut total = usage(10, Some(0.5), Some(200));
	add_usage(&mut total, &usage(1, Some(0.25), Some(100)));
	assert_eq!(
		(
			total.input_tokens,
			total.cache_read_tokens,
			total.cache_write_tokens,
			total.output_tokens,
			total.reasoning_tokens,
			total.total_tokens
		),
		(11, 22, 33, 44, 55, 165)
	);
	assert_eq!(total.cost, Some(0.75));
	assert_eq!(total.request_time_ms, Some(300));

	// One side unknown keeps the other; both unknown stays unknown.
	let mut total = usage(1, None, None);
	add_usage(&mut total, &usage(1, Some(0.25), Some(100)));
	assert_eq!((total.cost, total.request_time_ms), (Some(0.25), Some(100)));
	let mut total = usage(1, Some(0.25), Some(100));
	add_usage(&mut total, &usage(1, None, None));
	assert_eq!((total.cost, total.request_time_ms), (Some(0.25), Some(100)));
	let mut total = usage(1, None, None);
	add_usage(&mut total, &usage(1, None, None));
	assert_eq!((total.cost, total.request_time_ms), (None, None));
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_keeps_thinking_blocks_verbatim_and_skips_redacted_text() {
	let body = r#"{"id":"mock-anthropic","content":[{"type":"thinking","thinking":"plan","signature":"sig-1"},{"type":"redacted_thinking","data":"opaque"},{"type":"text","text":"answer"}],"usage":{"input_tokens":10,"output_tokens":5},"stop_reason":"end_turn"}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("ANTHROPIC_API_URL", mock.url.clone());

	let params =
		ChatCompletionParams::new(&[Message::user("hi")], "claude-sonnet-4-6", 10).with_api_key("mock-key".to_owned());
	let response = AnthropicProvider::new()
		.chat_completion(params)
		.await
		.expect("mock completion");

	assert_eq!(response.content, "answer");
	assert_eq!(response.thinking.expect("thinking text").content, "plan");
	let items = &response.exchange.response["output_items"];
	assert_eq!(items["provider"], PROVIDER_NAME);
	assert_eq!(items["items"][0]["signature"], "sig-1");
	assert_eq!(items["items"][1]["type"], "redacted_thinking");
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_continues_an_empty_turn_once_and_bills_both_calls() {
	let empty = r#"{"id":"first","content":[{"type":"thinking","thinking":"This part of the response was interrupted before it finished.","signature":"s"}],"usage":{"input_tokens":10,"output_tokens":5},"stop_reason":"tool_use"}"#;
	let answered = r#"{"id":"second","content":[{"type":"text","text":"done"}],"usage":{"input_tokens":20,"output_tokens":7},"stop_reason":"end_turn"}"#;
	let mock =
		crate::test_support::mock_http::MockHttp::start(vec![(200, empty.to_string()), (200, answered.to_string())]);
	let _env = EnvGuard::new().set("ANTHROPIC_API_URL", mock.url.clone());

	let params =
		ChatCompletionParams::new(&[Message::user("hi")], "claude-sonnet-4-6", 10).with_api_key("mock-key".to_owned());
	let response = AnthropicProvider::new()
		.chat_completion(params)
		.await
		.expect("mock completion");

	assert_eq!(response.content, "done");
	let requests = mock.requests();
	assert_eq!(requests.len(), 2);
	let first: serde_json::Value = serde_json::from_str(&requests[0].body).unwrap();
	let second: serde_json::Value = serde_json::from_str(&requests[1].body).unwrap();
	assert_eq!(first["messages"].as_array().unwrap().len(), 1);
	assert_eq!(
		second["messages"][1],
		serde_json::json!({"role": "user", "content": CONTINUATION_PROMPT})
	);

	let usage = response.exchange.usage.expect("usage present");
	assert_eq!(usage.input_tokens, 30);
	assert_eq!(usage.output_tokens + usage.reasoning_tokens, 12);
	assert_eq!(usage.total_tokens, 42);
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_does_not_loop_on_repeated_empty_turns() {
	let empty = r#"{"id":"empty","content":[],"usage":{"input_tokens":10,"output_tokens":1},"stop_reason":"end_turn"}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, empty.to_string())]);
	let _env = EnvGuard::new().set("ANTHROPIC_API_URL", mock.url.clone());

	let params =
		ChatCompletionParams::new(&[Message::user("hi")], "claude-sonnet-4-6", 10).with_api_key("mock-key".to_owned());
	let response = AnthropicProvider::new()
		.chat_completion(params)
		.await
		.expect("mock completion");

	assert!(response.content.is_empty());
	assert_eq!(mock.requests().len(), 2, "one retry, no more");
}

#[tokio::test]
#[serial_test::serial]
async fn cache_prewarm_sends_zero_max_tokens_without_streaming_and_returns_cache_usage() {
	let body = r#"{"id":"warm","content":[],"usage":{"input_tokens":0,"output_tokens":0,"cache_read_input_tokens":900},"stop_reason":"end_turn"}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("ANTHROPIC_API_URL", mock.url.clone());

	let params = ChatCompletionParams::new(&[Message::user("hi")], "claude-sonnet-4-6", 10)
		.with_api_key("mock-key".to_owned())
		.with_cache_prewarm(true);
	let response = AnthropicProvider::new()
		.chat_completion(params)
		.await
		.expect("pre-warm completion");

	assert!(response.content.is_empty());
	assert_eq!(response.exchange.usage.expect("usage present").cache_read_tokens, 900);
	let requests = mock.requests();
	assert_eq!(requests.len(), 1, "empty pre-warm turn is not retried");
	let req_body: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(req_body["max_tokens"], 0);
	assert_ne!(req_body["stream"], true);
}

#[tokio::test]
#[serial_test::serial]
async fn regular_requests_keep_streaming_and_the_effective_max_tokens() {
	let body = r#"{"id":"mock","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":1,"output_tokens":1},"stop_reason":"end_turn"}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("ANTHROPIC_API_URL", mock.url.clone());

	let params =
		ChatCompletionParams::new(&[Message::user("hi")], "claude-sonnet-4-6", 0).with_api_key("mock-key".to_owned());
	AnthropicProvider::new()
		.chat_completion(params)
		.await
		.expect("mock completion");

	let req_body: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).expect("request json");
	assert_eq!(req_body["max_tokens"], 128_000);
	assert_eq!(req_body["stream"], true);
}

fn text_reply(id: &str, stop_reason: &str) -> String {
	format!(
		r#"{{"id":"{id}","content":[{{"type":"text","text":"reply"}}],"usage":{{"input_tokens":1,"output_tokens":1}},"stop_reason":"{stop_reason}"}}"#
	)
}

fn thread_error(status: u16, code: &str) -> (u16, String) {
	(
		status,
		format!(
			r#"{{"type":"error","error":{{"type":"invalid_request_error","message":"thread","details":{{"error_code":"{code}"}}}}}}"#
		),
	)
}

fn thread_params(messages: &[Message]) -> ChatCompletionParams {
	let tool = crate::llm::types::FunctionDefinition {
		name: "lookup".to_string(),
		description: "Look something up".to_string(),
		parameters: serde_json::json!({"type": "object", "properties": {}}),
		cache_control: None,
		freeform: None,
	};
	let mut params = ChatCompletionParams::new(messages, "claude-opus-5-5", 100).with_api_key("mock-key".to_owned());
	params.tools = Some(vec![tool]);
	params
}

async fn complete_threaded(url: &str, messages: &[Message]) -> Result<ProviderResponse> {
	AnthropicProvider::new()
		.complete(thread_params(messages), url.to_string(), true, None)
		.await
}

fn request_json(mock: &crate::test_support::mock_http::MockHttp, index: usize) -> serde_json::Value {
	serde_json::from_str(&mock.requests()[index].body).expect("request json")
}

fn first_turn() -> Vec<Message> {
	vec![Message::system("Be brief."), Message::user("hi")]
}

/// The conversation after `first` answered [`first_turn`], with one new message.
fn second_turn(first: &ProviderResponse) -> Vec<Message> {
	let mut assistant = Message::assistant(&first.content);
	assistant.id = first.id.clone();
	let mut messages = first_turn();
	messages.extend([assistant, Message::user("and now?")]);
	messages
}

#[tokio::test]
async fn thread_is_created_then_continued_with_only_the_new_messages() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![
		(200, text_reply("msg_1", "end_turn")),
		(200, text_reply("msg_2", "end_turn")),
	]);

	let first = complete_threaded(&mock.url, &first_turn()).await.expect("first turn");
	let first_id = first.id.clone().expect("response id");
	assert!(first_id.starts_with(THREAD_ID_PREFIX) && first_id.ends_with(":msg_1"));

	let create = request_json(&mock, 0);
	assert_eq!(create["thread"], serde_json::json!({"type": "create"}));
	assert_eq!(create["system"], "Be brief.");
	assert_eq!(create["tools"][0]["name"], "lookup");
	assert!(mock.requests()[0]
		.header("anthropic-beta")
		.is_some_and(|betas| betas.contains(MESSAGE_THREADS_BETA)));

	let second = complete_threaded(&mock.url, &second_turn(&first))
		.await
		.expect("second turn");
	assert!(second.id.expect("response id").ends_with(":msg_2"));

	let continued = request_json(&mock, 1);
	assert_eq!(
		continued["thread"],
		serde_json::json!({"type": "continue", "previous_message_id": "msg_1"})
	);
	assert_eq!(
		continued["messages"],
		serde_json::json!([{"role": "user", "content": [{"type": "text", "text": "and now?"}]}])
	);
	assert!(continued.get("system").is_none() && continued.get("tools").is_none());
	// Fixed fields go out on every request of the thread.
	assert_eq!(continued["tool_choice"], create["tool_choice"]);
	assert_eq!(continued["model"], create["model"]);
}

#[tokio::test]
async fn edited_history_or_moved_cache_marker_decide_whether_a_thread_continues() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![
		(200, text_reply("msg_1", "end_turn")),
		(200, text_reply("msg_2", "end_turn")),
		(200, text_reply("msg_3", "end_turn")),
	]);
	let first = complete_threaded(&mock.url, &first_turn()).await.expect("first turn");

	// An earlier message changed: the thread holds the old one, so start anew.
	let mut edited = second_turn(&first);
	edited[1].content = "hello".to_string();
	complete_threaded(&mock.url, &edited).await.expect("edited turn");
	let create = request_json(&mock, 1);
	assert_eq!(create["thread"]["type"], "create");
	assert_eq!(create["messages"].as_array().expect("messages").len(), 3);

	// Only a cache marker moved: the conversation is the same, so continue.
	let mut marked = second_turn(&first);
	marked[1].cached = true;
	complete_threaded(&mock.url, &marked).await.expect("marked turn");
	assert_eq!(request_json(&mock, 2)["thread"]["type"], "continue");
}

#[tokio::test]
async fn changed_tools_start_a_new_thread() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![
		(200, text_reply("msg_1", "end_turn")),
		(200, text_reply("msg_2", "end_turn")),
	]);
	let first = complete_threaded(&mock.url, &first_turn()).await.expect("first turn");

	let mut params = thread_params(&second_turn(&first));
	params.tools = None;
	AnthropicProvider::new()
		.complete(params, mock.url.clone(), true, None)
		.await
		.expect("second turn");
	let create = request_json(&mock, 1);
	assert_eq!(create["thread"]["type"], "create");
	assert!(create.get("tools").is_none());
}

#[tokio::test]
async fn a_thread_the_api_cannot_continue_is_replayed_in_full() {
	for code in THREAD_REPLAY_CODES {
		let mock = crate::test_support::mock_http::MockHttp::start(vec![
			(200, text_reply("msg_1", "end_turn")),
			thread_error(if code == "thread_not_found" { 404 } else { 400 }, code),
			(200, text_reply("msg_2", "end_turn")),
		]);
		let first = complete_threaded(&mock.url, &first_turn()).await.expect("first turn");

		let second = complete_threaded(&mock.url, &second_turn(&first))
			.await
			.expect("replayed turn");
		assert!(second.id.expect("response id").ends_with(":msg_2"), "{code}");

		assert_eq!(request_json(&mock, 1)["thread"]["type"], "continue", "{code}");
		let replay = request_json(&mock, 2);
		assert_eq!(replay["thread"], serde_json::json!({"type": "create"}), "{code}");
		assert_eq!(replay["messages"].as_array().expect("messages").len(), 3, "{code}");
		assert_eq!(replay["system"], "Be brief.", "{code}");
	}
}

#[tokio::test]
async fn unsupported_threads_fall_back_to_the_plain_request() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![
		thread_error(400, THREAD_UNSUPPORTED_CODE),
		(200, text_reply("msg_1", "end_turn")),
	]);
	let response = complete_threaded(&mock.url, &first_turn())
		.await
		.expect("plain request");
	assert_eq!(response.id.as_deref(), Some("msg_1"), "nothing to continue");

	let plain = request_json(&mock, 1);
	assert!(plain.get("thread").is_none());
	assert!(!mock.requests()[1]
		.header("anthropic-beta")
		.is_some_and(|betas| betas.contains(MESSAGE_THREADS_BETA)));
}

#[tokio::test]
async fn other_errors_of_a_continue_request_surface_unchanged() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![
		(200, text_reply("msg_1", "end_turn")),
		(
			400,
			r#"{"type":"error","error":{"type":"invalid_request_error","message":"bad request"}}"#.to_string(),
		),
	]);
	let first = complete_threaded(&mock.url, &first_turn()).await.expect("first turn");
	let err = complete_threaded(&mock.url, &second_turn(&first))
		.await
		.expect_err("error surfaces");
	assert!(err.to_string().contains("Anthropic API error 400"));
	assert_eq!(mock.requests().len(), 2, "no replay");
}

#[tokio::test]
async fn a_refused_turn_is_not_continued() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, text_reply("msg_1", "refusal"))]);
	let response = complete_threaded(&mock.url, &first_turn()).await.expect("refusal");
	assert_eq!(response.id.as_deref(), Some("msg_1"));
}

#[tokio::test]
async fn the_empty_turn_retry_stays_a_plain_request() {
	let empty = r#"{"id":"msg_1","content":[],"usage":{"input_tokens":1,"output_tokens":1},"stop_reason":"end_turn"}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![
		(200, empty.to_string()),
		(200, text_reply("msg_2", "end_turn")),
	]);
	let response = complete_threaded(&mock.url, &first_turn())
		.await
		.expect("continued turn");
	assert_eq!(response.id.as_deref(), Some("msg_2"));
	let retry = request_json(&mock, 1);
	assert!(retry.get("thread").is_none());
	assert_eq!(
		retry["messages"][1],
		serde_json::json!({"role": "user", "content": CONTINUATION_PROMPT})
	);
}

#[tokio::test]
#[serial_test::serial]
async fn a_custom_endpoint_gets_no_thread() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, text_reply("msg_1", "end_turn"))]);
	let _env = EnvGuard::new().set("ANTHROPIC_API_URL", mock.url.clone());
	let response = AnthropicProvider::new()
		.chat_completion(thread_params(&first_turn()))
		.await
		.expect("completion");
	assert_eq!(response.id.as_deref(), Some("msg_1"));
	assert!(request_json(&mock, 0).get("thread").is_none());
}

#[tokio::test]
async fn a_1h_marker_coming_or_going_keeps_the_thread() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![
		(200, text_reply("msg_1", "end_turn")),
		(200, text_reply("msg_2", "end_turn")),
	]);
	let mut opening = first_turn();
	opening[1].cached = true;
	opening[1].cache_ttl = Some("1h".to_string());
	let first = complete_threaded(&mock.url, &opening).await.expect("first turn");

	// The caller evicted the 1h marker; the thread must still continue.
	complete_threaded(&mock.url, &second_turn(&first))
		.await
		.expect("second turn");
	let requests = mock.requests();
	assert_eq!(request_json(&mock, 1)["thread"]["type"], "continue");
	assert_eq!(
		requests[0].header("anthropic-beta"),
		requests[1].header("anthropic-beta"),
		"a thread fixes the beta set"
	);
}

#[test]
fn cache_lifetime_follows_the_marker_ttl_and_sets_the_keepalive_interval() {
	let provider = AnthropicProvider::new();
	let short = std::time::Duration::from_secs(300);
	let long = std::time::Duration::from_secs(3600);
	assert_eq!(provider.cache_lifetime("claude-sonnet-5-5", false), Some(short));
	assert_eq!(provider.cache_lifetime("claude-sonnet-5-5", true), Some(long));
	let ping = provider
		.keepalive_policy("claude-sonnet-5-5", false)
		.expect("5m policy");
	assert_eq!(ping.interval, std::time::Duration::from_secs(270));
}

// ---- Async tools: Anthropic's wait tool and tool result statuses ----

/// A Models API answer whose capabilities.async_tools.supported is `supported`.
fn model_capabilities(supported: bool) -> String {
	serde_json::json!({
		"type": "model",
		"id": "claude-opus-5-5",
		"display_name": "Claude Opus 5.5",
		"created_at": "2026-11-01T00:00:00Z",
		"capabilities": {"async_tools": {"supported": supported}}
	})
	.to_string()
}

/// A turn that ended with no block in its content.
fn empty_turn_reply(id: &str, stop_reason: &str) -> String {
	format!(
		r#"{{"id":"{id}","content":[],"usage":{{"input_tokens":10,"output_tokens":1}},"stop_reason":"{stop_reason}"}}"#
	)
}
/// A verdict held to a JSON schema, as a caller of structured output asks for it.
fn verdict_schema() -> crate::llm::types::StructuredOutputRequest {
	crate::llm::types::StructuredOutputRequest {
		format: OutputFormat::JsonSchema,
		mode: crate::llm::types::ResponseMode::Strict,
		schema: Some(serde_json::json!({
			"type": "object",
			"required": ["verdict"],
			"properties": {"verdict": {"type": "string", "enum": ["PASS", "GAPS"]}}
		})),
	}
}

/// A turn whose text answers [`verdict_schema`] with `verdict`.
fn verdict_reply(id: &str, verdict: &str) -> String {
	format!(
		r#"{{"id":"{id}","content":[{{"type":"text","text":"{{\"verdict\":\"{verdict}\"}}"}}],"usage":{{"input_tokens":1,"output_tokens":1}},"stop_reason":"end_turn"}}"#
	)
}

/// [`thread_params`] plus the wait tool, with a longest wait of `max_wait_seconds`.
fn wait_params(messages: &[Message], max_wait_seconds: Option<u32>) -> ChatCompletionParams {
	let mut params = thread_params(messages);
	params.wait_tool = Some(WaitTool { max_wait_seconds });
	params
}

/// One turn as on Anthropic's own endpoint, with `models` standing in for its
/// Models API.
async fn complete_async(
	messages: &MockHttp,
	models: &MockHttp,
	params: ChatCompletionParams,
	use_threads: bool,
) -> Result<ProviderResponse> {
	let models_api_url = format!("{}/v1/models", models.base_url());
	AnthropicProvider::new()
		.complete(params, messages.url.clone(), use_threads, Some(models_api_url.as_str()))
		.await
}

/// The typed error of a request that was refused.
fn refusal(result: Result<ProviderResponse>) -> ProviderError {
	result
		.expect_err("refused")
		.downcast::<ProviderError>()
		.expect("typed provider error")
}

/// An assistant turn that made each of `calls`, with no arguments.
fn calls(calls: &[(&str, &str)]) -> Message {
	crate::llm::types::MessageBuilder::assistant("")
		.with_tool_calls(
			calls
				.iter()
				.map(|(id, tool)| crate::llm::tool_calls::GenericToolCall {
					id: id.to_string(),
					name: tool.to_string(),
					arguments: serde_json::json!({}),
					meta: None,
				})
				.collect(),
		)
		.build()
		.expect("assistant turn with tool calls")
}

/// A custom tool named `name`, as a request defines its tools.
fn tool_named(name: &str) -> crate::llm::types::FunctionDefinition {
	crate::llm::types::FunctionDefinition {
		name: name.to_string(),
		description: "Run something".to_string(),
		parameters: serde_json::json!({"type": "object", "properties": {}}),
		cache_control: None,
		freeform: None,
	}
}

fn png_url() -> crate::llm::types::ImageAttachment {
	crate::llm::types::ImageAttachment {
		data: crate::llm::types::ImageData::Url("https://example.test/out.png".to_string()),
		media_type: "image/png".to_owned(),
		source_type: crate::llm::types::SourceType::Url,
		dimensions: None,
		size_bytes: None,
	}
}

#[tokio::test]
async fn the_wait_tool_is_offered_last_once_the_models_api_reports_it() {
	let messages = MockHttp::start(vec![(200, text_reply("msg_1", "end_turn"))]);
	let models = MockHttp::start(vec![(200, model_capabilities(true))]);

	let mut params = wait_params(&first_turn(), Some(600));
	let mut caller_header = std::collections::HashMap::new();
	caller_header.insert("x-caller-header".to_string(), "1".to_string());
	params.extra_headers = Some(caller_header);
	complete_async(&messages, &models, params, false)
		.await
		.expect("the model takes async tools");

	let body = request_json(&messages, 0);
	assert_eq!(
		body["tools"],
		serde_json::json!([
			{"name": "lookup", "description": "Look something up", "input_schema": {"type": "object", "properties": {}}},
			{"type": "wait_20261101", "name": "wait", "max_wait_seconds": 600}
		])
	);
	assert_eq!(
		body["tool_choice"],
		serde_json::json!({"type": "auto", "disable_parallel_tool_use": false})
	);
	assert_eq!(messages.requests()[0].header("x-caller-header"), Some("1"));

	// The capability is read from the model's own entry, with the credential and
	// the API version only: no caller header and no beta reaches it.
	let lookup = &models.requests()[0];
	assert_eq!(
		(lookup.method.as_str(), lookup.path.as_str()),
		("GET", "/v1/models/claude-opus-5-5")
	);
	assert_eq!(lookup.header("x-api-key"), Some("mock-key"));
	assert_eq!(lookup.header("anthropic-version"), Some(ANTHROPIC_API_VERSION));
	for header in ["anthropic-beta", "authorization", "x-caller-header"] {
		assert!(
			lookup.header(header).is_none(),
			"{header} must not reach the Models API"
		);
	}
	assert!(lookup.body.is_empty());
}

/// The documented conversation: the running result went out first, then the wait
/// call's answer and the late result of the first call follow in one request.
#[tokio::test]
async fn a_running_result_then_the_wait_call_and_the_late_result_are_sent_in_order() {
	let messages_mock = MockHttp::start(vec![(200, text_reply("msg_1", "end_turn"))]);
	let models = MockHttp::start(vec![(200, model_capabilities(true))]);
	let history = vec![
		Message::system("Be brief."),
		Message::user("run the tests"),
		calls(&[("toolu_01", "run_tests")]),
		Message::tool("3 of 40 done", "toolu_01", "run_tests").with_tool_result_status(ToolResultStatus::Running),
		calls(&[("toolu_02", "wait")]),
		Message::tool("", "toolu_02", "wait"),
		Message::tool("40 passed", "toolu_01", "run_tests").with_tool_result_status(ToolResultStatus::Completed),
		Message::user("and now?"),
	];
	let mut params = wait_params(&history, None);
	// A call that has a running result needs its tool in the request.
	params.tools.as_mut().expect("tools").push(tool_named("run_tests"));
	complete_async(&messages_mock, &models, params, false)
		.await
		.expect("turn with a late result");

	let body = request_json(&messages_mock, 0);
	assert_eq!(body["system"], "Be brief.");
	assert_eq!(
		body["tools"][2],
		serde_json::json!({"type": "wait_20261101", "name": "wait"})
	);
	let sent = body["messages"].as_array().expect("messages");
	assert_eq!(sent.len(), 5);
	assert_eq!(
		sent[2],
		serde_json::json!({
			"role": "user",
			"content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "3 of 40 done", "status": "running"}]
		})
	);
	assert_eq!(sent[3]["content"][0]["name"], "wait");
	assert_eq!(
		sent[4],
		serde_json::json!({
			"role": "user",
			"content": [
				{"type": "tool_result", "tool_use_id": "toolu_02", "content": ""},
				{"type": "tool_result", "tool_use_id": "toolu_01", "content": "40 passed", "status": "completed"},
				{"type": "text", "text": "and now?"}
			]
		})
	);
	// A block can't have both `status` and `is_error`.
	assert!(!body.to_string().contains("is_error"));
}

/// One batch of four results: a final one carries no status, as it always did;
/// the other three carry theirs.
#[tokio::test]
async fn final_running_completed_and_failed_results_keep_their_own_shape() {
	let messages_mock = MockHttp::start(vec![(200, text_reply("msg_1", "end_turn"))]);
	let models = MockHttp::start(vec![(200, model_capabilities(true))]);
	let history = vec![
		Message::user("look it up and run the tests"),
		calls(&[
			("toolu_01", "lookup"),
			("toolu_02", "run_tests"),
			("toolu_03", "build"),
			("toolu_04", "deploy"),
		]),
		Message::tool("found it", "toolu_01", "lookup"),
		Message::tool("started job 12", "toolu_02", "run_tests").with_tool_result_status(ToolResultStatus::Running),
		Message::tool("built", "toolu_03", "build").with_tool_result_status(ToolResultStatus::Completed),
		Message::tool("exit code 1", "toolu_04", "deploy").with_tool_result_status(ToolResultStatus::Failed),
	];
	let mut params = wait_params(&history, None);
	for name in ["run_tests", "build", "deploy"] {
		params.tools.as_mut().expect("tools").push(tool_named(name));
	}
	complete_async(&messages_mock, &models, params, false)
		.await
		.expect("mixed batch");

	let body = request_json(&messages_mock, 0);
	assert_eq!(
		body["messages"][2]["content"],
		serde_json::json!([
			{"type": "tool_result", "tool_use_id": "toolu_01", "content": "found it"},
			{"type": "tool_result", "tool_use_id": "toolu_02", "content": "started job 12", "status": "running"},
			{"type": "tool_result", "tool_use_id": "toolu_03", "content": "built", "status": "completed"},
			{"type": "tool_result", "tool_use_id": "toolu_04", "content": "exit code 1", "status": "failed"}
		])
	);
	assert!(!body.to_string().contains("is_error"));
}

/// Each would be a 400 at the API. All are refused here: no message is sent and
/// no capability is read.
#[tokio::test]
async fn requests_the_api_would_refuse_are_refused_before_any_request() {
	let messages = MockHttp::start(vec![(200, text_reply("msg_1", "end_turn"))]);
	let models = MockHttp::start(vec![(200, model_capabilities(true))]);

	for seconds in [0, MAX_WAIT_SECONDS + 1] {
		let error = refusal(complete_async(&messages, &models, wait_params(&first_turn(), Some(seconds)), false).await);
		assert!(
			matches!(&error, ProviderError::ConfigurationError { message } if message.contains("max_wait_seconds")),
			"{error:?}"
		);
	}

	// A custom tool named wait is not the wait tool, and tools can't have both.
	let mut params = wait_params(&first_turn(), None);
	if let Some(tools) = &mut params.tools {
		tools[0].name = "wait".to_string();
	}
	let error = refusal(complete_async(&messages, &models, params, false).await);
	assert!(
		matches!(&error, ProviderError::ConfigurationError { message } if message.contains("named")),
		"{error:?}"
	);

	// A running result, or a late one, needs the wait tool in the request.
	let running =
		Message::tool("still running", "toolu_01", "lookup").with_tool_result_status(ToolResultStatus::Running);
	let history = vec![Message::user("hi"), calls(&[("toolu_01", "lookup")]), running];
	for history in [
		history,
		vec![
			Message::user("hi"),
			calls(&[("toolu_01", "lookup")]),
			Message::tool("still running", "toolu_01", "lookup").with_tool_result_status(ToolResultStatus::Running),
			calls(&[("toolu_02", "wait")]),
			Message::tool("", "toolu_02", "wait"),
			Message::tool("40 passed", "toolu_01", "lookup").with_tool_result_status(ToolResultStatus::Completed),
		],
	] {
		let error = refusal(complete_async(&messages, &models, thread_params(&history), false).await);
		assert!(
			matches!(&error, ProviderError::UnsupportedOperation { operation, .. } if operation.contains("wait tool")),
			"{error:?}"
		);
	}

	// The content of a failed result must be text and can't be empty.
	let failed = |content: &str, image: bool| {
		let mut result = Message::tool(content, "toolu_01", "lookup").with_tool_result_status(ToolResultStatus::Failed);
		if image {
			result = result.with_images(vec![png_url()]);
		}
		vec![Message::user("hi"), calls(&[("toolu_01", "lookup")]), result]
	};
	for history in [failed("", false), failed("  ", false), failed("exit code 1", true)] {
		let error = refusal(complete_async(&messages, &models, wait_params(&history, None), false).await);
		assert!(
			matches!(&error, ProviderError::UnsupportedOperation { operation, .. } if operation.contains("failed")),
			"{error:?}"
		);
	}
	assert!(messages.requests().is_empty() && models.requests().is_empty());

	// With text alone the same result is sent.
	let sent = complete_async(
		&messages,
		&models,
		wait_params(&failed("exit code 1", false), None),
		false,
	)
	.await
	.expect("a failed result with text");
	assert_eq!(sent.id.as_deref(), Some("msg_1"));
	assert_eq!(models.requests().len(), 1);
}

/// The API reads each call's state from the results in `messages`. Each of these
/// transcripts it would answer with a 400, so nothing is sent and no capability
/// is read.
#[tokio::test]
async fn a_transcript_the_api_cannot_read_is_refused() {
	let messages = MockHttp::start(vec![(200, text_reply("msg_1", "end_turn"))]);
	let models = MockHttp::start(vec![(200, model_capabilities(true))]);
	let call = calls(&[("toolu_01", "lookup")]);
	let running =
		Message::tool("still running", "toolu_01", "lookup").with_tool_result_status(ToolResultStatus::Running);
	let outcome = Message::tool("40 passed", "toolu_01", "lookup").with_tool_result_status(ToolResultStatus::Completed);
	let wait_call = calls(&[("toolu_02", "wait")]);
	let wait_answer = Message::tool("", "toolu_02", "wait");
	let turn = |results: Vec<Message>| [vec![Message::user("hi"), call.clone()], results].concat();
	for (results, shape) in [
		// Two results of one call with no response from Claude between them.
		(vec![running.clone(), outcome.clone()], "between them"),
		// Nothing follows a call's final result.
		(
			vec![
				running.clone(),
				wait_call.clone(),
				outcome.clone(),
				wait_answer.clone(),
				running.clone(),
			],
			"final result",
		),
		// A call whose first result was final was never async: it takes no second result.
		(
			vec![
				Message::tool("found it", "toolu_01", "lookup"),
				wait_call.clone(),
				Message::tool("more", "toolu_01", "lookup"),
			],
			"final result",
		),
		// A wait call's answer can't be a running result: the wait tool is not a
		// custom tool.
		(
			vec![
				running.clone(),
				wait_call.clone(),
				wait_answer.clone().with_tool_result_status(ToolResultStatus::Running),
			],
			"does not define",
		),
	] {
		let error = refusal(complete_async(&messages, &models, wait_params(&turn(results), None), false).await);
		assert!(
			matches!(&error, ProviderError::UnsupportedOperation { operation, .. } if operation.contains(shape)),
			"{shape}: {error:?}"
		);
	}

	// A running result of a call the request no longer holds has no tool to
	// be defined: the API answers "unexpected tool_use_id".
	let orphan = vec![Message::user("hi"), Message::assistant("looking"), running.clone()];
	let error = refusal(complete_async(&messages, &models, wait_params(&orphan, None), false).await);
	assert!(
		matches!(&error, ProviderError::UnsupportedOperation { operation, .. } if operation.contains("does not hold")),
		"{error:?}"
	);

	// A running result needs its tool defined for as long as it is in `messages`.
	let mut params = wait_params(&turn(vec![running]), None);
	params.tools = Some(vec![]);
	refusal(complete_async(&messages, &models, params, false).await);
	assert!(messages.requests().is_empty() && models.requests().is_empty());
}

/// The edges around those refusals: each is a request the API takes.
#[tokio::test]
async fn the_shapes_around_the_refused_ones_are_sent() {
	let reply = || (200, text_reply("msg_1", "end_turn"));
	let messages = MockHttp::start(vec![reply(), reply(), reply(), reply(), reply()]);
	let models = MockHttp::start(vec![(200, model_capabilities(true))]);
	let call = calls(&[("toolu_01", "lookup")]);
	let result = |content: &str, status: ToolResultStatus| {
		Message::tool(content, "toolu_01", "lookup").with_tool_result_status(status)
	};

	// A progress update is a late running result: one result per response, then
	// the outcome. The longest wait is the top of the range.
	let history = vec![
		Message::user("hi"),
		call.clone(),
		result("started job 12", ToolResultStatus::Running),
		calls(&[("toolu_02", "wait")]),
		Message::tool("", "toolu_02", "wait"),
		result("20 of 40 done", ToolResultStatus::Running),
		calls(&[("toolu_03", "wait")]),
		Message::tool("", "toolu_03", "wait"),
		result("40 passed", ToolResultStatus::Completed),
	];
	complete_async(&messages, &models, wait_params(&history, Some(MAX_WAIT_SECONDS)), false)
		.await
		.expect("progress updates");
	let body = request_json(&messages, 0);
	assert_eq!(
		body["tools"][1],
		serde_json::json!({"type": "wait_20261101", "name": "wait", "max_wait_seconds": 86_400})
	);
	assert_eq!(body["messages"][2]["content"][0]["status"], "running");
	assert_eq!(
		body["messages"][4]["content"][1],
		serde_json::json!({"type": "tool_result", "tool_use_id": "toolu_01", "content": "20 of 40 done", "status": "running"})
	);
	assert_eq!(body["messages"][6]["content"][1]["status"], "completed");

	// A first result that says how the call ended needs neither the wait tool
	// nor a late result.
	let history = [
		Message::user("hi"),
		call.clone(),
		result("exit code 1", ToolResultStatus::Failed),
	];
	complete_async(&messages, &models, thread_params(&history), false)
		.await
		.expect("a first result with a status");
	let body = request_json(&messages, 1);
	assert_eq!(body["messages"][2]["content"][0]["status"], "failed");
	assert_eq!(body["tools"].as_array().expect("tools").len(), 1);

	// The call names `lookup`, so the result has its tool in the request,
	// whatever its own name says.
	let mut nameless = result("still running", ToolResultStatus::Running);
	nameless.name = None;
	let history = [Message::user("hi"), call, nameless];
	complete_async(&messages, &models, wait_params(&history, None), false)
		.await
		.expect("sent");

	// The wait tool counts as one of the request's tools, alone too.
	let mut params = wait_params(&first_turn(), None);
	params.tools = None;
	complete_async(&messages, &models, params, false)
		.await
		.expect("the wait tool alone");
	assert_eq!(
		request_json(&messages, 3)["tools"],
		serde_json::json!([{"type": "wait_20261101", "name": "wait"}])
	);

	// A custom tool named wait, with no wait tool offered, is an ordinary tool.
	let mut params = thread_params(&first_turn());
	params.tools.as_mut().expect("tools")[0].name = "wait".to_string();
	complete_async(&messages, &models, params, false)
		.await
		.expect("a custom tool named wait");
	assert_eq!(request_json(&messages, 4)["tools"][0]["name"], "wait");
	assert_eq!(
		models.requests().len(),
		1,
		"read once; an ordinary request reads nothing"
	);
}

/// Nothing is inferred from a model's name. A model the Models API does not
/// clear gets no async tools, and a request that needs them is not sent.
#[tokio::test]
async fn a_model_the_models_api_does_not_clear_never_sees_async_tools() {
	for reply in [
		model_capabilities(false),
		r#"{"type":"model","id":"claude-opus-5-5","capabilities":null}"#.to_string(),
		r#"{"type":"model","id":"claude-opus-5-5"}"#.to_string(),
		r#"{"type":"model","id":"claude-opus-5-5","capabilities":{"vision":{"supported":true}}}"#.to_string(),
		r#"{"type":"model","id":"claude-opus-5-5","capabilities":{"async_tools":null}}"#.to_string(),
	] {
		let messages = MockHttp::start(vec![(200, text_reply("msg_1", "end_turn"))]);
		let models = MockHttp::start(vec![(200, reply.clone())]);
		let error = refusal(complete_async(&messages, &models, wait_params(&first_turn(), None), false).await);
		assert!(
			matches!(&error, ProviderError::UnsupportedOperation { operation, .. } if operation.contains("claude-opus-5-5")),
			"{reply}: {error:?}"
		);
		assert!(messages.requests().is_empty(), "{reply}: nothing is sent");
	}

	// A status alone needs the capability as much as the wait tool does.
	let messages = MockHttp::start(vec![(200, text_reply("msg_1", "end_turn"))]);
	let models = MockHttp::start(vec![(200, model_capabilities(false))]);
	let history = vec![
		Message::user("hi"),
		calls(&[("toolu_01", "lookup")]),
		Message::tool("found it", "toolu_01", "lookup").with_tool_result_status(ToolResultStatus::Completed),
	];
	refusal(complete_async(&messages, &models, thread_params(&history), false).await);
	assert!(messages.requests().is_empty());

	// A lookup that fails is the lookup's own error, and sends nothing either.
	for (status, reply) in [
		(
			404,
			r#"{"type":"error","error":{"type":"not_found_error","message":"no such model"}}"#.to_string(),
		),
		(500, "overloaded".to_string()),
		(200, "not json".to_string()),
		(
			200,
			r#"{"type":"model","id":"claude-opus-5-5","capabilities":{"async_tools":{}}}"#.to_string(),
		),
	] {
		let messages = MockHttp::start(vec![(200, text_reply("msg_1", "end_turn"))]);
		let models = MockHttp::start(vec![(status, reply.clone())]);
		let error = refusal(complete_async(&messages, &models, wait_params(&first_turn(), None), false).await);
		match (status, &error) {
			(200, ProviderError::ResponseParsingError(_)) => {}
			(status, ProviderError::ApiError { status: got, .. }) => assert_eq!(*got, status),
			_ => panic!("{reply}: {error:?}"),
		}
		assert!(messages.requests().is_empty(), "{reply}: nothing is sent");
	}
}

#[tokio::test]
async fn the_capability_is_read_once_per_model_and_never_kept_from_a_failed_read() {
	let messages = MockHttp::start(vec![(200, text_reply("msg_1", "end_turn"))]);
	let models = MockHttp::start(vec![(500, "overloaded".to_string()), (200, model_capabilities(true))]);
	let params = wait_params(&first_turn(), None);

	refusal(complete_async(&messages, &models, params.clone(), false).await);
	assert_eq!(models.requests().len(), 1);
	assert!(
		messages.requests().is_empty(),
		"nothing is sent while the Models API fails"
	);

	complete_async(&messages, &models, params.clone(), false)
		.await
		.expect("read succeeded");
	complete_async(&messages, &models, params, false).await.expect("cached");
	assert_eq!(models.requests().len(), 2, "one read per process and model");
	assert_eq!(messages.requests().len(), 2);
}

/// A thread keeps the tools of its create request. Offering the wait tool on a
/// later turn changes them, so the conversation starts a new thread that
/// declares it: a continue request cannot send tools.
#[tokio::test]
async fn a_thread_declares_the_wait_tool_or_starts_over_when_it_is_added() {
	let messages = MockHttp::start(vec![
		(200, text_reply("msg_1", "end_turn")),
		(200, text_reply("msg_2", "end_turn")),
		(200, text_reply("msg_3", "end_turn")),
	]);
	let models = MockHttp::start(vec![(200, model_capabilities(true))]);

	let first = complete_threaded(&messages.url, &first_turn())
		.await
		.expect("first turn");
	complete_async(&messages, &models, wait_params(&second_turn(&first), None), true)
		.await
		.expect("wait tool added");
	let created = request_json(&messages, 1);
	assert_eq!(created["thread"]["type"], "create");
	assert_eq!(created["messages"].as_array().expect("messages").len(), 3);
	assert_eq!(
		created["tools"][1],
		serde_json::json!({"type": "wait_20261101", "name": "wait"})
	);

	// With the wait tool on both turns the thread continues.
	let first = complete_async(&messages, &models, wait_params(&first_turn(), Some(60)), true)
		.await
		.expect("first turn with the wait tool");
	complete_async(&messages, &models, wait_params(&second_turn(&first), Some(60)), true)
		.await
		.expect("second turn");
	assert_eq!(
		request_json(&messages, 2)["tools"][1],
		serde_json::json!({"type": "wait_20261101", "name": "wait", "max_wait_seconds": 60})
	);
	let continued = request_json(&messages, 3);
	assert_eq!(continued["thread"]["type"], "continue");
	assert!(
		continued.get("tools").is_none(),
		"a thread keeps the tools of its create request"
	);
	assert_eq!(models.requests().len(), 1, "the capability is read once");
}

/// The turn `response` made, carrying the id that lets the next request
/// continue its thread.
fn answered_turn(response: &ProviderResponse, call: &str, tool: &str) -> Message {
	let mut turn = calls(&[(call, tool)]);
	turn.id = response.id.clone();
	turn
}

/// A call still running makes an empty `end_turn` a turn of its own ("If the
/// response is empty"): the caller continues once a result is ready. No
/// continuation prompt is sent, so no second call is billed.
#[tokio::test]
async fn an_open_call_takes_an_empty_turn_back_without_a_continuation() {
	let history = vec![
		Message::user("run the tests"),
		calls(&[("toolu_01", "run_tests")]),
		Message::tool("started job 12", "toolu_01", "run_tests").with_tool_result_status(ToolResultStatus::Running),
	];
	// Plain, and on a thread: the thread stays open for the turn with the result.
	for use_threads in [false, true] {
		let messages = MockHttp::start(vec![(200, empty_turn_reply("msg_1", "end_turn"))]);
		let models = MockHttp::start(vec![(200, model_capabilities(true))]);
		let mut params = wait_params(&history, Some(60));
		params.tools.as_mut().expect("tools").push(tool_named("run_tests"));
		let response = complete_async(&messages, &models, params, use_threads)
			.await
			.expect("the empty turn goes back to the caller");

		assert_eq!(messages.requests().len(), 1, "no continuation is sent");
		assert!(response.content.is_empty() && response.tool_calls.is_none());
		assert_eq!(response.finish_reason.as_deref(), Some("end_turn"));
		let usage = response.exchange.usage.expect("usage present");
		assert_eq!((usage.input_tokens, usage.output_tokens), (10, 1), "one call is billed");
		assert_eq!(
			response
				.id
				.as_deref()
				.is_some_and(|id| id.starts_with(THREAD_ID_PREFIX)),
			use_threads,
			"only a thread has something to continue"
		);
	}
}

/// The controls. With no call running an empty turn is continued as it always
/// was, and so is one the output limit cut while a call runs.
#[tokio::test]
async fn an_empty_turn_is_still_continued_when_no_call_is_running() {
	let models = MockHttp::start(vec![(200, model_capabilities(true))]);
	let finished = vec![
		Message::user("run the tests"),
		calls(&[("toolu_01", "lookup")]),
		Message::tool("227 passed", "toolu_01", "lookup").with_tool_result_status(ToolResultStatus::Completed),
	];
	let running = vec![
		Message::user("run the tests"),
		calls(&[("toolu_01", "run_tests")]),
		Message::tool("started job 12", "toolu_01", "run_tests").with_tool_result_status(ToolResultStatus::Running),
	];
	// A call that ran and then ended is no longer open.
	let ended = vec![
		Message::user("run the tests"),
		calls(&[("toolu_01", "run_tests")]),
		Message::tool("started job 12", "toolu_01", "run_tests").with_tool_result_status(ToolResultStatus::Running),
		calls(&[("toolu_02", "wait")]),
		Message::tool("", "toolu_02", "wait"),
		Message::tool("227 passed", "toolu_01", "run_tests").with_tool_result_status(ToolResultStatus::Completed),
	];
	for (history, stop_reason) in [(&finished, "end_turn"), (&running, "tool_use"), (&ended, "end_turn")] {
		let messages = MockHttp::start(vec![
			(200, empty_turn_reply("msg_1", stop_reason)),
			(200, text_reply("msg_2", "end_turn")),
		]);
		let mut params = wait_params(history, Some(60));
		for name in ["lookup", "run_tests"] {
			params.tools.as_mut().expect("tools").push(tool_named(name));
		}
		let response = complete_async(&messages, &models, params, false)
			.await
			.expect("continued once");

		assert_eq!(response.content, "reply");
		assert_eq!(messages.requests().len(), 2, "{stop_reason}: one continuation, no more");
		// The continuation prompt is the last message of the retried request.
		let continued = request_json(&messages, 1);
		let last = continued["messages"]
			.as_array()
			.expect("messages are built as an array")
			.len() - 1;
		assert_eq!(
			continued["messages"][last],
			serde_json::json!({"role": "user", "content": CONTINUATION_PROMPT})
		);
	}
}

/// A requested schema lets that turn pass, as it lets a tool call: an empty turn
/// over a running call is no final answer to hold to it.
#[tokio::test]
async fn an_open_call_takes_an_empty_turn_back_under_a_requested_schema() {
	let history = vec![
		Message::user("run the tests"),
		calls(&[("toolu_01", "run_tests")]),
		Message::tool("started job 12", "toolu_01", "run_tests").with_tool_result_status(ToolResultStatus::Running),
	];
	let messages = MockHttp::start(vec![(200, empty_turn_reply("msg_1", "end_turn"))]);
	let models = MockHttp::start(vec![(200, model_capabilities(true))]);
	let mut params = wait_params(&history, Some(60));
	params.tools.as_mut().expect("tools").push(tool_named("run_tests"));
	params.response_format = Some(verdict_schema());
	let response = complete_async(&messages, &models, params, false)
		.await
		.expect("the empty turn goes back to the caller, not as a failed schema");

	assert_eq!(messages.requests().len(), 1, "no continuation is sent");
	assert_eq!(response.finish_reason.as_deref(), Some("end_turn"));
	assert!(response.content.is_empty() && response.tool_calls.is_none() && response.structured_output.is_none());
}

/// The control: with no call running, an empty turn under a schema is continued
/// as ever, and the answer is still held to the schema.
#[tokio::test]
async fn an_ordinary_empty_turn_under_a_requested_schema_is_still_continued() {
	let history = vec![
		Message::user("run the tests"),
		calls(&[("toolu_01", "lookup")]),
		Message::tool("227 passed", "toolu_01", "lookup").with_tool_result_status(ToolResultStatus::Completed),
	];
	let models = MockHttp::start(vec![(200, model_capabilities(true))]);
	// The verdict of the continued turn, and whether the schema takes it.
	for (verdict, held) in [("PASS", true), ("MAYBE", false)] {
		let messages = MockHttp::start(vec![
			(200, empty_turn_reply("msg_1", "end_turn")),
			(200, verdict_reply("msg_2", verdict)),
		]);
		let mut params = wait_params(&history, Some(60));
		params.tools.as_mut().expect("tools").push(tool_named("lookup"));
		params.response_format = Some(verdict_schema());
		let result = complete_async(&messages, &models, params, false).await;

		assert_eq!(messages.requests().len(), 2, "{verdict}: one continuation, no more");
		assert_eq!(
			request_json(&messages, 1)["messages"][3],
			serde_json::json!({"role": "user", "content": CONTINUATION_PROMPT})
		);
		match (result, held) {
			(Ok(response), true) => {
				assert_eq!(
					response.structured_output,
					Some(serde_json::json!({"verdict": verdict}))
				);
			}
			(Err(error), false) => assert!(
				matches!(
					error.downcast_ref::<crate::errors::StructuredOutputError>(),
					Some(crate::errors::StructuredOutputError::ValidationFailed { .. })
				),
				"{verdict} should be refused: {error}"
			),
			(result, held) => panic!("{verdict} held={held}: {result:?}"),
		}
	}
}

/// The transcript is checked as it goes out. An assistant turn that the request
/// leaves out separates nothing, so the API would see two results of one call
/// in a row.
#[tokio::test]
async fn a_response_left_out_of_the_request_separates_no_results() {
	let messages = MockHttp::start(vec![(200, text_reply("msg_1", "end_turn"))]);
	let models = MockHttp::start(vec![(200, model_capabilities(true))]);
	let result = |status| Message::tool("..", "toolu_01", "lookup").with_tool_result_status(status);
	// Nothing in it stays when thinking is off: its one block is a thinking block.
	let mut thinking_only = Message::assistant("");
	thinking_only.provider_items = Some(serde_json::json!({
		"provider": PROVIDER_NAME,
		"items": [{"type": "thinking", "thinking": "Still waiting for the tests.", "signature": "sig-1"}]
	}));
	for left_out in [Message::assistant(""), thinking_only.clone()] {
		let history = vec![
			Message::user("hi"),
			calls(&[("toolu_01", "lookup")]),
			result(ToolResultStatus::Running),
			left_out,
			result(ToolResultStatus::Completed),
		];
		let error = refusal(complete_async(&messages, &models, wait_params(&history, None), false).await);
		assert!(
			matches!(&error, ProviderError::UnsupportedOperation { operation, .. } if operation.contains("between them")),
			"{error:?}"
		);
	}
	assert!(
		messages.requests().is_empty() && models.requests().is_empty(),
		"nothing is sent for a refused transcript"
	);

	// With thinking on, the same turn goes out with its block and is a response
	// between the two results.
	let history = vec![
		Message::user("hi"),
		calls(&[("toolu_01", "lookup")]),
		result(ToolResultStatus::Running),
		thinking_only,
		result(ToolResultStatus::Completed),
	];
	let mut params = wait_params(&history, None);
	params.reasoning_effort = Some(ReasoningEffort::Low);
	complete_async(&messages, &models, params, false).await.expect("sent");
	let sent = request_json(&messages, 0)["messages"]
		.as_array()
		.expect("messages")
		.clone();
	assert_eq!(sent.len(), 5);
	assert_eq!(sent[3]["content"][0]["type"], "thinking");
}

/// "The API merges consecutive `user` messages, so a second `user` message
/// doesn't separate two results", and results come first in the one message they
/// make. Text ahead of a result is refused; the same text after it is sent.
#[tokio::test]
async fn text_ahead_of_a_result_among_merged_user_messages_is_refused() {
	let messages = MockHttp::start(vec![
		(200, text_reply("msg_1", "end_turn")),
		(200, text_reply("msg_2", "end_turn")),
	]);
	let models = MockHttp::start(vec![(200, model_capabilities(true))]);
	let call = calls(&[("toolu_01", "lookup")]);
	let running =
		Message::tool("started job 12", "toolu_01", "lookup").with_tool_result_status(ToolResultStatus::Running);
	let news = Message::user("any news?");

	for results in [
		// The call's first result.
		vec![Message::tool("found it", "toolu_01", "lookup")],
		// A running result.
		vec![running.clone()],
		// A late result, in the message with the wait call's answer.
		vec![
			running.clone(),
			calls(&[("toolu_02", "wait")]),
			Message::tool("A result arrived.", "toolu_02", "wait"),
			Message::tool("found it", "toolu_01", "lookup").with_tool_result_status(ToolResultStatus::Completed),
		],
	] {
		let history = [vec![Message::user("hi"), call.clone(), news.clone()], results].concat();
		let error = refusal(complete_async(&messages, &models, wait_params(&history, None), false).await);
		assert!(
			matches!(&error, ProviderError::UnsupportedOperation { operation, .. } if operation.contains("ahead of it")),
			"{error:?}"
		);
	}
	assert!(
		messages.requests().is_empty() && models.requests().is_empty(),
		"nothing is sent for a refused transcript"
	);

	// After the results the same text is sent.
	let history = vec![
		Message::user("hi"),
		call,
		running,
		calls(&[("toolu_02", "wait")]),
		Message::tool("A result arrived.", "toolu_02", "wait"),
		Message::tool("found it", "toolu_01", "lookup").with_tool_result_status(ToolResultStatus::Completed),
		news,
	];
	complete_async(&messages, &models, wait_params(&history, None), false)
		.await
		.expect("sent");
	assert_eq!(
		request_json(&messages, 0)["messages"][4]["content"][2],
		serde_json::json!({"type": "text", "text": "any news?"})
	);
}

/// A running or late result needs its tool in the request. The tool is the one
/// the call went to, read from its `tool_use` block: the result's own name is
/// the caller's label, and the API never sees it.
#[tokio::test]
async fn a_result_belongs_to_the_tool_its_call_names() {
	let messages = MockHttp::start(vec![
		(200, text_reply("msg_1", "end_turn")),
		(200, text_reply("msg_2", "end_turn")),
		(200, text_reply("msg_3", "end_turn")),
	]);
	let models = MockHttp::start(vec![(200, model_capabilities(true))]);
	let running =
		Message::tool("started job 12", "toolu_01", "lookup").with_tool_result_status(ToolResultStatus::Running);

	// The call went to a tool the request doesn't define; the result names one
	// it does.
	let history = vec![Message::user("hi"), calls(&[("toolu_01", "gone")]), running.clone()];
	let error = refusal(complete_async(&messages, &models, wait_params(&history, None), false).await);
	assert!(
		matches!(&error, ProviderError::UnsupportedOperation { operation, .. } if operation.contains("does not define")),
		"{error:?}"
	);
	assert!(messages.requests().is_empty() && models.requests().is_empty());

	// The call went to `lookup`. What the result calls itself is not read.
	for name in [None, Some("gone"), Some("wait")] {
		let mut result = running.clone();
		result.name = name.map(str::to_string);
		let history = vec![Message::user("hi"), calls(&[("toolu_01", "lookup")]), result];
		complete_async(&messages, &models, wait_params(&history, None), false)
			.await
			.expect("sent");
	}
	assert_eq!(messages.requests().len(), 3);
	for request in messages.requests() {
		let body: serde_json::Value = serde_json::from_str(&request.body).expect("request json");
		assert_eq!(body["messages"][2]["content"][0]["tool_use_id"], "toolu_01");
		assert!(body["messages"][2]["content"][0].get("name").is_none());
	}
}

/// The capability GET carries the credential, so it follows no redirect: a
/// reply that would take it to another host ends the lookup with that status.
#[tokio::test]
async fn the_capability_lookup_follows_no_redirect() {
	let elsewhere = MockHttp::start(vec![(200, model_capabilities(true))]);
	let models = MockHttp::start_with_headers(
		vec![(302, String::new()), (200, model_capabilities(true))],
		vec![(
			"Location".to_string(),
			format!("{}/v1/models/claude-opus-5-5", elsewhere.base_url()),
		)],
	);
	let messages = MockHttp::start(vec![(200, text_reply("msg_1", "end_turn"))]);
	let params = wait_params(&first_turn(), None);

	let error = refusal(complete_async(&messages, &models, params.clone(), false).await);
	assert!(
		matches!(&error, ProviderError::ApiError { status: 302, .. }),
		"{error:?}"
	);
	assert!(
		elsewhere.requests().is_empty(),
		"the credential never reaches the other host"
	);
	assert!(messages.requests().is_empty(), "nothing is sent on a failed lookup");

	// A failed lookup is not kept: the next request reads again.
	complete_async(&messages, &models, params, false)
		.await
		.expect("read succeeded");
	assert_eq!(models.requests().len(), 2);
	assert_eq!(messages.requests().len(), 1);
	assert!(elsewhere.requests().is_empty());
}

/// On a thread, the running result and the late result each go out as the new
/// messages of a continue request. A thread the API can't continue gets the
/// whole conversation again, with every result in its place.
#[tokio::test]
async fn a_threaded_late_result_is_continued_then_replayed_in_full() {
	let messages = MockHttp::start(vec![
		(200, text_reply("msg_1", "tool_use")),
		(200, text_reply("msg_2", "tool_use")),
		thread_error(404, "thread_not_found"),
		(200, text_reply("msg_3", "end_turn")),
	]);
	let models = MockHttp::start(vec![(200, model_capabilities(true))]);
	let params = |history: &[Message]| {
		let mut params = wait_params(history, Some(60));
		params.tools.as_mut().expect("tools").push(tool_named("run_tests"));
		params
	};

	let mut history = first_turn();
	let first = complete_async(&messages, &models, params(&history), true)
		.await
		.expect("the call");
	history.push(answered_turn(&first, "toolu_01", "run_tests"));
	history.push(
		Message::tool("started job 12", "toolu_01", "run_tests").with_tool_result_status(ToolResultStatus::Running),
	);
	let second = complete_async(&messages, &models, params(&history), true)
		.await
		.expect("the running result");
	history.push(answered_turn(&second, "toolu_02", "wait"));
	history.push(Message::tool("A result arrived.", "toolu_02", "wait"));
	history.push(
		Message::tool("227 passed", "toolu_01", "run_tests").with_tool_result_status(ToolResultStatus::Completed),
	);
	let third = complete_async(&messages, &models, params(&history), true)
		.await
		.expect("the late result, replayed");

	// The running result continued the thread of the call...
	assert_eq!(request_json(&messages, 0)["thread"]["type"], "create");
	let sent_running = request_json(&messages, 1);
	assert_eq!(sent_running["thread"]["type"], "continue");
	assert_eq!(
		sent_running["messages"],
		serde_json::json!([{
			"role": "user",
			"content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "started job 12", "status": "running"}]
		}])
	);

	// ...and the wait call's answer, with the late result, tried to as well.
	let sent_late = request_json(&messages, 2);
	assert_eq!(
		sent_late["thread"],
		serde_json::json!({"type": "continue", "previous_message_id": "msg_2"})
	);
	assert_eq!(
		sent_late["messages"],
		serde_json::json!([{
			"role": "user",
			"content": [
				{"type": "tool_result", "tool_use_id": "toolu_02", "content": "A result arrived."},
				{"type": "tool_result", "tool_use_id": "toolu_01", "content": "227 passed", "status": "completed"}
			]
		}])
	);

	// The thread being gone, the conversation goes out again in full.
	let replay = request_json(&messages, 3);
	assert_eq!(replay["thread"], serde_json::json!({"type": "create"}));
	let sent = replay["messages"].as_array().expect("messages");
	assert_eq!(sent.len(), 5);
	assert_eq!(sent[2]["content"][0]["status"], "running");
	assert_eq!(sent[3]["content"][0]["name"], "wait");
	assert_eq!(sent[4]["content"][1]["status"], "completed");
	assert_eq!(
		replay["tools"].as_array().expect("tools").last(),
		Some(&serde_json::json!({"type": "wait_20261101", "name": "wait", "max_wait_seconds": 60})),
		"the wait tool comes last"
	);
	assert!(third.id.as_deref().is_some_and(|id| id.ends_with(":msg_3")));
	assert_eq!(models.requests().len(), 1, "the capability is read once");
}

/// ANTHROPIC_API_URL naming anything but Anthropic's own API: no capability is
/// read for it and no async tool reaches it.
#[tokio::test]
#[serial_test::serial]
async fn a_custom_endpoint_is_never_asked_about_nor_sent_async_tools() {
	let mock = MockHttp::start(vec![(200, text_reply("msg_1", "end_turn"))]);
	let _env = EnvGuard::new().set("ANTHROPIC_API_URL", mock.url.clone());
	let provider = AnthropicProvider::new();
	assert!(!provider.supports_async_tools("claude-opus-5-5").await);

	let history = vec![
		Message::user("hi"),
		calls(&[("toolu_01", "lookup")]),
		Message::tool("found it", "toolu_01", "lookup").with_tool_result_status(ToolResultStatus::Completed),
	];
	for params in [wait_params(&first_turn(), Some(600)), thread_params(&history)] {
		let error = refusal(provider.chat_completion(params).await);
		assert!(
			matches!(&error, ProviderError::ConfigurationError { message } if message.contains("ANTHROPIC_API_URL")),
			"{error:?}"
		);
	}
	assert!(mock.requests().is_empty(), "a refused request is not sent");
}

/// A request that uses neither the wait tool nor a status is what it always was.
#[tokio::test]
#[serial_test::serial]
async fn an_ordinary_request_is_unchanged() {
	let mock = MockHttp::start(vec![(200, text_reply("msg_1", "end_turn"))]);
	let _env = EnvGuard::new().set("ANTHROPIC_API_URL", mock.url.clone());
	let history = vec![
		Message::user("hi"),
		calls(&[("toolu_01", "lookup")]),
		Message::tool("found it", "toolu_01", "lookup"),
	];
	AnthropicProvider::new()
		.chat_completion(thread_params(&history))
		.await
		.expect("completion");

	let body = request_json(&mock, 0);
	assert_eq!(
		body["tools"],
		serde_json::json!([{"name": "lookup", "description": "Look something up", "input_schema": {"type": "object", "properties": {}}}])
	);
	assert_eq!(
		body["messages"][2]["content"][0],
		serde_json::json!({"type": "tool_result", "tool_use_id": "toolu_01", "content": "found it"})
	);
	assert_eq!(mock.requests().len(), 1);
}

#[test]
fn only_anthropic_s_own_endpoint_has_a_models_api_to_ask() {
	assert_eq!(models_api_url_for(ANTHROPIC_API_URL), Some(ANTHROPIC_MODELS_URL));
	for other in [
		"https://api.anthropic.com/v1/messages/",
		"https://api.anthropic.com.evil.example/v1/messages",
		"https://proxy.example/anthropic/v1/messages",
		"http://127.0.0.1:8080/v1/messages",
	] {
		assert_eq!(models_api_url_for(other), None, "{other}");
	}
}

#[test]
fn the_wait_tool_entry_is_the_documented_shape() {
	assert_eq!(
		wait_tool_entry(&WaitTool { max_wait_seconds: None }),
		serde_json::json!({"type": "wait_20261101", "name": "wait"})
	);
	assert_eq!(
		wait_tool_entry(&WaitTool {
			max_wait_seconds: Some(1)
		})["max_wait_seconds"],
		1
	);
	assert_eq!(MAX_WAIT_SECONDS, 86_400);
}

#[tokio::test]
#[serial]
async fn count_input_tokens_posts_the_text_to_count_tokens() {
	let mock = MockHttp::start(vec![(200, r#"{"input_tokens":14}"#.to_string())]);
	let _env = EnvGuard::new()
		.set("ANTHROPIC_API_URL", format!("{}/v1/messages", mock.base_url()))
		.set(ANTHROPIC_API_KEY_ENV, "mock-key")
		.remove(ANTHROPIC_OAUTH_TOKEN_ENV);

	let count = AnthropicProvider::new()
		.count_input_tokens("claude-sonnet-4-6", "hello there")
		.await
		.expect("mock count");

	assert_eq!(count, 14);
	let requests = mock.requests();
	assert_eq!(requests[0].path, "/v1/messages/count_tokens");
	assert_eq!(requests[0].header("x-api-key"), Some("mock-key"));
	let body: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(
		body,
		serde_json::json!({
			"model": "claude-sonnet-4-6",
			"messages": [{"role": "user", "content": "hello there"}],
		})
	);
}

#[tokio::test]
#[serial]
async fn count_input_tokens_reports_a_non_200_as_an_api_error() {
	let mock = MockHttp::start(vec![(401, r#"{"error":"bad key"}"#.to_string())]);
	let _env = EnvGuard::new()
		.set("ANTHROPIC_API_URL", format!("{}/v1/messages", mock.base_url()))
		.set(ANTHROPIC_API_KEY_ENV, "mock-key")
		.remove(ANTHROPIC_OAUTH_TOKEN_ENV);

	let error = AnthropicProvider::new()
		.count_input_tokens("claude-sonnet-4-6", "hello")
		.await
		.expect_err("a 401 is an error");

	assert!(error.to_string().contains("401"), "{error}");
}
