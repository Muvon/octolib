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
use crate::llm::types::{FunctionDefinition, Message, ToolResultStatus, WaitTool};
use crate::llm::utils::is_model_in_pricing_table;
use crate::test_support::env::EnvGuard;

#[test]
fn only_strict_mode_models_enforce_a_response_schema() {
	let provider = GroqProvider::new();
	assert!(provider.enforces_response_schema("openai/gpt-oss-120b"));
	assert!(provider.enforces_response_schema("qwen/qwen3.8-27b"));
	assert!(!provider.enforces_response_schema("llama-3.3-70b-versatile"));
}

#[test]
fn test_supports_model() {
	let provider = GroqProvider::new();
	assert!(provider.supports_model("openai/gpt-oss-120b"));
	assert!(provider.supports_model("qwen/qwen3.8-27b"));
	assert!(provider.supports_model("any-future-model"));
	assert!(!provider.supports_model(""));
}

#[test]
fn test_default_capabilities() {
	let provider = GroqProvider::new();
	assert_eq!(provider.name(), "groq");
	assert!(provider.supports_structured_output("any-model"));
	// Cached-input models
	assert!(provider.supports_caching("openai/gpt-oss-120b"));
	assert!(provider.supports_caching("openai/gpt-oss-20b"));
	assert!(provider.supports_caching("openai/gpt-oss-safeguard-20b"));
	// Non-cached models
	assert!(!provider.supports_caching("qwen/qwen3.8-27b"));
}

#[test]
fn test_pricing_gpt_oss() {
	let provider = GroqProvider::new();

	let p = provider.get_model_pricing("openai/gpt-oss-120b").unwrap();
	assert_eq!(p.input_price_per_1m, 0.33);
	assert_eq!(p.output_price_per_1m, 0.71);
	assert_eq!(p.cache_read_price_per_1m, 0.17);

	let p = provider.get_model_pricing("openai/gpt-oss-20b").unwrap();
	assert_eq!(p.input_price_per_1m, 0.17);
	assert_eq!(p.output_price_per_1m, 0.36);
	assert_eq!(p.cache_read_price_per_1m, 0.09);

	let p = provider.get_model_pricing("openai/gpt-oss-safeguard-20b").unwrap();
	assert_eq!(p.input_price_per_1m, 0.17);
	assert_eq!(p.output_price_per_1m, 0.36);
	assert_eq!(p.cache_read_price_per_1m, 0.09);
}

#[test]
fn test_pricing_qwen() {
	let provider = GroqProvider::new();

	let p = provider.get_model_pricing("qwen/qwen3.8-27b").unwrap();
	assert_eq!(p.input_price_per_1m, 0.80);
	assert_eq!(p.output_price_per_1m, 4.00);
	assert!(!provider.supports_caching("qwen/qwen3.8-27b"));
	assert!(provider.supports_vision("qwen/qwen3.8-27b"));
}

#[test]
fn test_retired_models_removed() {
	let provider = GroqProvider::new();
	for model in [
		"qwen/qwen3.6-27b",
		"qwen/qwen3-32b",
		"meta-llama/llama-4-scout-17b-16e-instruct",
		"moonshotai/kimi-k2-instruct-0905",
		"llama-3.3-70b-versatile",
		"llama-3.1-8b-instant",
	] {
		assert!(!is_model_in_pricing_table(model, PRICING), "{model}");
		assert!(!provider.supports_caching(model), "{model}");
	}
}

#[test]
fn test_pricing_new_october_models() {
	let provider = GroqProvider::new();

	// Enterprise-only on Groq; reference-baseline rates, need confirmation.
	let p = provider.get_model_pricing("minimaxai/minimax-m2.7").unwrap();
	assert_eq!(p.input_price_per_1m, 0.30);
	assert_eq!(p.output_price_per_1m, 1.20);
	assert_eq!(p.cache_read_price_per_1m, 0.06);
	assert_eq!(provider.get_max_input_tokens("minimaxai/minimax-m2.7"), 204_800);

	// Limited preview on Groq; reference-baseline rates, need confirmation.
	let p = provider.get_model_pricing("meta-models/muse-spark-open").unwrap();
	assert_eq!(p.input_price_per_1m, 1.25);
	assert_eq!(p.output_price_per_1m, 4.25);
	assert_eq!(p.cache_read_price_per_1m, 0.15);
	assert!(provider.enforces_response_schema("meta-models/muse-spark-open"));
}

#[test]
fn test_pricing_falls_back_to_reference() {
	let provider = GroqProvider::new();
	assert!(!is_model_in_pricing_table("gpt-oss-120b", PRICING));
	let p = provider.get_model_pricing("gpt-oss-120b").unwrap();
	assert!(p.input_price_per_1m > 0.0);
}

#[test]
fn test_cost_calculation_cached_input() {
	let provider = GroqProvider::new();
	let pricing = provider.get_model_pricing("openai/gpt-oss-120b").unwrap();

	// 1M regular input + 500K output, no cache
	let cost = pricing.calculate_cost(1_000_000, 0, 0, 500_000);
	let expected = 0.33 + 0.5 * 0.71; // $0.685
	assert!((cost - expected).abs() < 0.001);

	// 500K regular + 500K cache_read + 500K output → cached saves money
	let cost_cached = pricing.calculate_cost(500_000, 0, 500_000, 500_000);
	let expected_cached = 0.5 * 0.33 + 0.5 * 0.17 + 0.5 * 0.71; // $0.605
	assert!((cost_cached - expected_cached).abs() < 0.001);
	assert!(cost_cached < cost);
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_via_mock_http_returns_content_and_usage() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(
		200,
		crate::test_support::mock_http::chat_completion_body("groq mocked answer"),
	)]);
	let _env = EnvGuard::new().set("GROQ_API_URL", mock.url.clone());

	let provider = GroqProvider::new();
	let params = ChatCompletionParams::new(&[], "llama-3.3-70b-versatile", 10).with_api_key("mock-key".to_owned());
	let response = provider.chat_completion(params).await.expect("mock completion");

	assert_eq!(response.content, "groq mocked answer");
	let usage = response.exchange.usage.expect("usage present");
	assert_eq!(usage.input_tokens, 12);
	assert_eq!(usage.output_tokens, 7);

	let requests = mock.requests();
	let req_body: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(req_body["model"], "llama-3.3-70b-versatile");
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_via_mock_http_surfaces_http_error() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(
		400,
		r#"{"error":{"message":"bad request"}}"#.to_string(),
	)]);
	let _env = EnvGuard::new().set("GROQ_API_URL", mock.url.clone());

	let provider = GroqProvider::new();
	let params = ChatCompletionParams::new(&[], "llama-3.3-70b-versatile", 10).with_api_key("mock-key".to_owned());
	let err = provider.chat_completion(params).await.expect_err("http error surfaces");
	assert!(
		err.to_string().to_lowercase().contains("groq"),
		"unexpected error: {err}"
	);
}

/// Async tools are Anthropic's own. Another provider answers false for
/// AiProvider::supports_async_tools and sends neither the wait tool nor a
/// result status: the result goes out as the final one it always was.
#[tokio::test]
#[serial_test::serial]
async fn async_tool_fields_do_not_reach_a_provider_without_them() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(
		200,
		crate::test_support::mock_http::chat_completion_body("done"),
	)]);
	let _env = EnvGuard::new().set("GROQ_API_URL", mock.url.clone());
	let provider = GroqProvider::new();
	assert!(!provider.supports_async_tools("openai/gpt-oss-120b").await);

	let lookup = FunctionDefinition {
		name: "lookup".to_string(),
		description: "Look something up".to_string(),
		parameters: serde_json::json!({"type": "object", "properties": {}}),
		cache_control: None,
		freeform: None,
	};
	let call = crate::llm::tool_calls::GenericToolCall {
		id: "call_1".to_string(),
		name: "lookup".to_string(),
		arguments: serde_json::json!({}),
		meta: None,
	};
	let running = Message::tool("still running", "call_1", "lookup").with_tool_result_status(ToolResultStatus::Running);
	let messages = vec![
		Message::user("hi"),
		crate::llm::types::MessageBuilder::assistant("")
			.with_tool_calls(vec![call])
			.build()
			.expect("assistant turn with a tool call"),
		running,
	];
	let params = ChatCompletionParams::new(&messages, "openai/gpt-oss-120b", 10)
		.with_api_key("mock-key".to_owned())
		.with_tools(vec![lookup])
		.with_wait_tool(WaitTool {
			max_wait_seconds: Some(60),
		});
	provider.chat_completion(params).await.expect("mock completion");

	let body: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).expect("request json");
	assert_eq!(body["tools"].as_array().expect("tools").len(), 1);
	assert_eq!(body["tools"][0]["function"]["name"], "lookup");
	let sent = body["messages"].as_array().expect("messages");
	assert_eq!(sent.len(), 3);
	assert_eq!(sent[2]["role"], "tool");
	assert!(sent.iter().all(|message| message.get("status").is_none()));
	assert!(!body.to_string().contains("wait_20261101"));
}
