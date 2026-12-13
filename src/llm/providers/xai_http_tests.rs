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

//! HTTP-path coverage for the xAI Responses API client: request shaping,
//! response parsing (text, tool calls, reasoning), usage normalization and
//! error surfacing, all through the MockHttp loopback seam.

use super::*;
use crate::test_support::env::EnvGuard;
use crate::test_support::mock_http::MockHttp;

fn responses_body(output: serde_json::Value, usage: serde_json::Value) -> String {
	serde_json::json!({
		"id": "resp_mock",
		"object": "response",
		"output": output,
		"usage": usage,
	})
	.to_string()
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_via_mock_http_parses_text_reasoning_and_usage() {
	let body = responses_body(
		json!([
			{"type": "reasoning", "summary": [{"type": "summary_text", "text": "pondering"}]},
			{"type": "message", "content": [{"type": "output_text", "text": "mocked grok answer"}]}
		]),
		json!({
			"input_tokens": 100,
			"output_tokens": 40,
			"total_tokens": 140,
			"input_tokens_details": {"cached_tokens": 30},
			"output_tokens_details": {"reasoning_tokens": 10},
			"cost_in_usd_ticks": 37_756_000
		}),
	);
	let mock = MockHttp::start(vec![(200, body)]);
	let _env = EnvGuard::new().set("XAI_API_URL", mock.url.clone());

	let provider = XaiProvider::new();
	let params =
		ChatCompletionParams::new(&[Message::user("hello")], "grok-4.5", 100).with_api_key("mock-key".to_owned());
	let response = provider.chat_completion(params).await.expect("mock completion");

	assert_eq!(response.content, "mocked grok answer");
	let thinking = response.thinking.expect("thinking block present");
	assert_eq!(thinking.content, "pondering");
	assert_eq!(thinking.tokens, 10);

	let usage = response.exchange.usage.expect("usage present");
	assert_eq!(usage.input_tokens, 70, "clean input excludes cache reads");
	assert_eq!(usage.cache_read_tokens, 30);
	assert_eq!(usage.output_tokens, 30);
	assert_eq!(usage.reasoning_tokens, 10);
	assert_eq!(usage.cost, Some(0.0037756));
	// The response id is stored with the xAI prefix so continuation can find it.
	assert_eq!(response.id.as_deref(), Some("xai_response:resp_mock"));

	let requests = mock.requests();
	let request: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(request["model"], "grok-4.5");
	assert_eq!(request["include"][0], "reasoning.encrypted_content");
	assert_eq!(request["input"][0]["role"], "user");
	assert_eq!(request["max_output_tokens"], 100);
	for field in ["temperature", "top_p", "top_k"] {
		assert!(request.get(field).is_none(), "{field} must not be sent");
	}
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_via_mock_http_parses_tool_calls_and_structured_output() {
	let body = responses_body(
		json!([
			{"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{\"q\":\"rust\"}"},
			{"type": "message", "content": [{"type": "output_text", "text": "{\"answer\": 42}"}]}
		]),
		json!({"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}),
	);
	let mock = MockHttp::start(vec![(200, body)]);
	let _env = EnvGuard::new().set("XAI_API_URL", mock.url.clone());

	let provider = XaiProvider::new();
	let params =
		ChatCompletionParams::new(&[Message::user("find it")], "grok-4.5", 10).with_api_key("mock-key".to_owned());
	let response = provider.chat_completion(params).await.expect("mock completion");

	let calls = response.tool_calls.expect("tool calls present");
	assert_eq!(calls.len(), 1);
	assert_eq!(calls[0].id, "call_1");
	assert_eq!(calls[0].name, "lookup");
	assert_eq!(calls[0].arguments, json!({"q": "rust"}));
	assert_eq!(response.structured_output, Some(json!({"answer": 42})));
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_via_mock_http_surfaces_http_error() {
	let mock = MockHttp::start(vec![(400, r#"{"error":{"message":"bad request"}}"#.to_string())]);
	let _env = EnvGuard::new().set("XAI_API_URL", mock.url.clone());

	let provider = XaiProvider::new();
	let params =
		ChatCompletionParams::new(&[Message::user("hello")], "grok-4.5", 10).with_api_key("mock-key".to_owned());
	let err = provider.chat_completion(params).await.expect_err("http error surfaces");
	assert!(err.to_string().contains("xAI API error"), "unexpected error: {err}");
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_rejects_unsupported_model_before_any_request() {
	let provider = XaiProvider::new();
	let params =
		ChatCompletionParams::new(&[Message::user("hello")], "grok-unknown", 10).with_api_key("mock-key".to_owned());
	let err = provider
		.chat_completion(params)
		.await
		.expect_err("unsupported model rejected");
	assert!(err.to_string().contains("not supported"), "unexpected error: {err}");
}
#[tokio::test]
#[serial_test::serial]
async fn tools_response_format_and_history_reach_the_request() {
	let body = responses_body(
		json!([{"type": "message", "content": [{"type": "output_text", "text": "done"}]}]),
		json!({"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}),
	);
	let mock = MockHttp::start(vec![(200, body)]);
	let _env = EnvGuard::new().set("XAI_API_URL", mock.url.clone());

	let mut assistant = Message::assistant("calling");
	assistant.tool_calls = Some(json!([{"id": "call_1", "name": "lookup", "arguments": {"q": "rust"}}]));
	let messages = [
		Message::user("find it"),
		Message::system("be brief"),
		assistant,
		Message::tool("found", "call_1", "lookup"),
	];
	let mut params = ChatCompletionParams::new(&messages, "grok-4.5", 10).with_api_key("mock-key".to_owned());
	params.tools = Some(vec![
		crate::llm::types::FunctionDefinition {
			name: "zeta".to_owned(),
			description: "Last alphabetically".to_owned(),
			parameters: json!({"type": "object", "properties": {}}),
			cache_control: None,
			freeform: None,
		},
		crate::llm::types::FunctionDefinition {
			name: "alpha".to_owned(),
			description: "First alphabetically".to_owned(),
			parameters: json!({"type": "object", "properties": {}}),
			cache_control: None,
			freeform: None,
		},
	]);
	params.response_format = Some(crate::llm::types::StructuredOutputRequest {
		format: OutputFormat::JsonSchema,
		mode: ResponseMode::Strict,
		schema: Some(json!({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]})),
	});
	// An explicit continuation id is stripped of the octolib prefix.
	params.previous_id = Some("xai_response:abc-9".to_owned());

	XaiProvider::new()
		.chat_completion(params)
		.await
		.expect("mock completion");

	let requests = mock.requests();
	let request: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");

	// Tools are sent by name, in name order.
	let tools = request["tools"].as_array().expect("tools sent");
	assert_eq!(tools.len(), 2);
	assert_eq!(tools[0]["name"], "alpha");
	assert_eq!(tools[1]["name"], "zeta");
	assert_eq!(tools[0]["type"], "function");

	// A strict schema is normalized and marked strict.
	assert_eq!(
		request["text"]["format"],
		json!({
			"type": "json_schema",
			"name": "response_schema",
			"schema": {
				"type": "object",
				"properties": {"ok": {"type": "boolean"}},
				"required": ["ok"],
				"additionalProperties": false
			},
			"strict": true
		})
	);

	assert_eq!(request["previous_response_id"], "abc-9");

	// History: user, system, assistant text, the call it made, and its result.
	let input = request["input"].as_array().expect("input items");
	assert_eq!(input[0], json!({"role": "user", "content": "find it"}));
	assert_eq!(input[1], json!({"role": "system", "content": "be brief"}));
	assert_eq!(input[2], json!({"role": "assistant", "content": "calling"}));
	assert_eq!(
		input[3],
		json!({"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{\"q\":\"rust\"}"})
	);
	assert_eq!(
		input[4],
		json!({"type": "function_call_output", "call_id": "call_1", "output": "found"})
	);
}

#[tokio::test]
#[serial_test::serial]
async fn a_retryable_status_is_retried_with_the_same_request() {
	let body = responses_body(
		json!([{"type": "message", "content": [{"type": "output_text", "text": "recovered"}]}]),
		json!({"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}),
	);
	let mock = MockHttp::start(vec![
		(503, r#"{"error":{"message":"overloaded"}}"#.to_string()),
		(200, body),
	]);
	let _env = EnvGuard::new().set("XAI_API_URL", mock.url.clone());

	let params = ChatCompletionParams::new(&[Message::user("hello")], "grok-4.5", 10)
		.with_api_key("mock-key".to_owned())
		.with_max_retries(2)
		.with_retry_timeout(std::time::Duration::from_millis(1));
	let response = XaiProvider::new()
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
async fn rate_limit_headers_and_a_missing_total_reach_the_exchange() {
	let body = responses_body(
		json!([{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]),
		// No total_tokens and no billed cost: the client adds them up and prices it.
		json!({
			"input_tokens": 100,
			"output_tokens": 40,
			"input_tokens_details": {"cached_tokens": 30},
			"output_tokens_details": {"reasoning_tokens": 10}
		}),
	);
	let mock = MockHttp::start_with_headers(
		vec![(200, body)],
		vec![
			("x-ratelimit-limit-requests".to_owned(), "60".to_owned()),
			("x-ratelimit-remaining-tokens".to_owned(), "12345".to_owned()),
		],
	);
	let _env = EnvGuard::new().set("XAI_API_URL", mock.url.clone());

	let params =
		ChatCompletionParams::new(&[Message::user("hello")], "grok-4.5", 10).with_api_key("mock-key".to_owned());
	let response = XaiProvider::new()
		.chat_completion(params)
		.await
		.expect("mock completion");

	let headers = response.exchange.rate_limit_headers.expect("rate limit headers kept");
	assert_eq!(
		headers.get("x-ratelimit-limit-requests").map(String::as_str),
		Some("60")
	);
	assert_eq!(
		headers.get("x-ratelimit-remaining-tokens").map(String::as_str),
		Some("12345")
	);

	let usage = response.exchange.usage.expect("usage present");
	assert_eq!(usage.total_tokens, 140);
	// grok-4.5: $2.00 in, $6.00 out, $0.30 cached per 1M; thinking bills as output.
	assert!(
		(usage.cost.expect("priced") - 0.000_389).abs() < 1e-9,
		"{:?}",
		usage.cost
	);
}

#[test]
#[serial_test::serial]
fn the_api_key_comes_from_the_environment_and_its_absence_is_named() {
	let provider = XaiProvider::new();
	assert_eq!(provider.name(), "xai");

	let _env = EnvGuard::new().remove(XAI_API_KEY_ENV);
	let error = match provider.get_api_key() {
		Ok(_) => panic!("a missing key must be an error"),
		Err(error) => error,
	};
	assert!(error.to_string().contains(XAI_API_KEY_ENV), "{error}");

	let _env = EnvGuard::new().set(XAI_API_KEY_ENV, "env-key");
	assert_eq!(provider.get_api_key().unwrap(), "env-key");
}

#[tokio::test]
#[serial_test::serial]
async fn incomplete_responses_report_why_they_were_cut_off() {
	for (reason, expected) in [("max_output_tokens", "length"), ("content_filter", "content_filter")] {
		let body = json!({
			"id": "resp_cut",
			"status": "incomplete",
			"incomplete_details": {"reason": reason},
			"output": [{"type": "message", "content": [{"type": "output_text", "text": "partial"}]}],
			"usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
		});
		let mock = MockHttp::start(vec![(200, body.to_string())]);
		let _env = EnvGuard::new().set("XAI_API_URL", mock.url.clone());

		let params =
			ChatCompletionParams::new(&[Message::user("hello")], "grok-4.5", 5).with_api_key("mock-key".to_owned());
		let response = XaiProvider::new()
			.chat_completion(params)
			.await
			.expect("mock completion");

		assert_eq!(response.finish_reason.as_deref(), Some(expected));
		assert_eq!(response.content, "partial");
	}
}

#[tokio::test]
#[serial_test::serial]
async fn a_failed_response_is_an_error() {
	let body = json!({
		"id": "resp_failed",
		"status": "failed",
		"error": {"code": "server_error", "message": "model crashed"},
		"output": [],
		"usage": null
	});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("XAI_API_URL", mock.url.clone());

	let params =
		ChatCompletionParams::new(&[Message::user("hello")], "grok-4.5", 5).with_api_key("mock-key".to_owned());
	let error = XaiProvider::new()
		.chat_completion(params)
		.await
		.expect_err("failed response");

	assert!(error.to_string().contains("model crashed"), "{error}");
}
