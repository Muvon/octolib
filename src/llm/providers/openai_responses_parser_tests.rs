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

//! Unit coverage for the Responses API response parser: output-item
//! extraction, usage/cost normalization, rate-limit header plumbing, and
//! output-item capture for stateless replay.

use super::*;
use serde_json::json;
use std::collections::HashMap;

fn usage_json(input: u64, output: u64, total: u64) -> serde_json::Value {
	json!({"input_tokens": input, "output_tokens": output, "total_tokens": total})
}

#[test]
fn message_outputs_join_with_newlines_and_set_content() {
	let response = json!({
		"id": "resp_1",
		"output": [
			{"type": "message", "content": [{"type": "output_text", "text": "hello"}]},
			{"type": "message", "content": [{"type": "output_text", "text": "world"}]}
		],
		"usage": usage_json(10, 5, 15)
	});

	let parsed =
		parse_responses_api_response(json!({"model": "gpt-4o"}), response, "openai", 0, HashMap::new(), None).unwrap();

	assert_eq!(parsed.content, "hello\nworld");
	assert!(parsed.tool_calls.is_none());
	assert!(parsed.thinking.is_none());
	assert_eq!(parsed.id, Some("resp_1".to_string()));
	assert!(parsed.finish_reason.is_none());
}

/// gpt-6.2-sol writes a 30-minute cache at $2.50 per 1M tokens and a 12-hour one at
/// $5.00. The body has the shape gpt-6-luna returned on 2026-12-31.
#[test]
fn twelve_hour_cache_writes_cost_more_than_thirty_minute_ones() {
	for (split, expected) in [
		(json!({"ttl_30m_tokens": 100_000, "ttl_12h_tokens": 0}), 0.25),
		(json!({"ttl_30m_tokens": 40_000, "ttl_12h_tokens": 60_000}), 0.40),
		(json!({"ttl_30m_tokens": 0, "ttl_12h_tokens": 100_000}), 0.50),
		(serde_json::Value::Null, 0.25),
	] {
		let response = json!({
			"output": [],
			"usage": {
				"input_tokens": 100_000,
				"input_tokens_details": {
					"cached_tokens": 0,
					"cache_write_tokens": 100_000,
					"cache_write_tokens_details": split
				},
				"output_tokens": 0,
				"total_tokens": 100_000
			}
		});

		let parsed = parse_responses_api_response(
			json!({"model": "gpt-6.2-sol"}),
			response,
			"openai",
			0,
			HashMap::new(),
			None,
		)
		.unwrap();

		let usage = parsed.exchange.usage.unwrap();
		assert_eq!(usage.cache_write_tokens, 100_000);
		assert!((usage.cost.unwrap() - expected).abs() < 1e-9, "{:?}", usage.cost);
	}
}

#[test]
fn non_text_content_items_are_ignored() {
	let response = json!({
		"output": [
			{"type": "message", "content": [{"type": "output_audio", "data": "abc"}]}
		],
		"usage": usage_json(1, 1, 2)
	});

	let parsed =
		parse_responses_api_response(json!({"model": "gpt-4o"}), response, "openai", 0, HashMap::new(), None).unwrap();

	assert_eq!(parsed.content, "");
}

#[test]
fn refusal_content_items_are_surfaced() {
	let response = json!({
		"output": [
			{"type": "message", "content": [{"type": "refusal", "refusal": "I cannot assist with that."}]}
		],
		"usage": usage_json(1, 1, 2)
	});

	let parsed =
		parse_responses_api_response(json!({"model": "gpt-4o"}), response, "openai", 0, HashMap::new(), None).unwrap();

	assert_eq!(parsed.content, "I cannot assist with that.");
}

#[test]
fn unknown_output_types_are_skipped() {
	let response = json!({
		"output": [
			{"type": "web_search_call"},
			{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}
		],
		"usage": usage_json(1, 1, 2)
	});

	let parsed =
		parse_responses_api_response(json!({"model": "gpt-4o"}), response, "openai", 0, HashMap::new(), None).unwrap();

	assert_eq!(parsed.content, "ok");
}

#[test]
fn function_call_arguments_parse_from_string_and_object_forms() {
	let response = json!({
		"output": [
			{"type": "function_call", "call_id": "call_1", "name": "view", "arguments": "{\"path\":\"a.rs\"}"},
			{"type": "function_call", "call_id": "call_2", "name": "edit", "arguments": {"path": "b.rs"}}
		],
		"usage": usage_json(10, 5, 15)
	});

	let parsed =
		parse_responses_api_response(json!({"model": "gpt-4o"}), response, "openai", 0, HashMap::new(), None).unwrap();

	let calls = parsed.tool_calls.expect("tool calls parsed");
	assert_eq!(calls.len(), 2, "parallel tool calls must all be kept");
	assert_eq!(calls[0].id, "call_1");
	assert_eq!(calls[0].name, "view");
	assert_eq!(calls[0].arguments, json!({"path": "a.rs"}));
	assert_eq!(calls[1].arguments, json!({"path": "b.rs"}));
}

#[test]
fn malformed_string_arguments_fall_back_to_empty_object() {
	let response = json!({
		"output": [
			{"type": "function_call", "call_id": "call_1", "name": "view", "arguments": "not-json{"}
		],
		"usage": usage_json(1, 1, 2)
	});

	let parsed =
		parse_responses_api_response(json!({"model": "gpt-4o"}), response, "openai", 0, HashMap::new(), None).unwrap();

	let calls = parsed.tool_calls.expect("tool calls parsed");
	assert_eq!(calls[0].arguments, json!({}));
}

#[test]
fn function_call_missing_fields_is_dropped() {
	let response = json!({
		"output": [
			{"type": "function_call", "name": "view"}
		],
		"usage": usage_json(1, 1, 2)
	});

	let parsed =
		parse_responses_api_response(json!({"model": "gpt-4o"}), response, "openai", 0, HashMap::new(), None).unwrap();

	assert!(parsed.tool_calls.is_none());
}

#[test]
fn reasoning_output_builds_a_thinking_block_with_reasoning_tokens() {
	let response = json!({
		"output": [
			{"type": "reasoning", "content": [{"type": "output_text", "text": "thinking hard"}]},
			{"type": "message", "content": [{"type": "output_text", "text": "answer"}]}
		],
		"usage": {
			"input_tokens": 10,
			"output_tokens": 20,
			"total_tokens": 30,
			"output_tokens_details": {"reasoning_tokens": 12}
		}
	});

	let parsed =
		parse_responses_api_response(json!({"model": "gpt-4o"}), response, "openai", 0, HashMap::new(), None).unwrap();

	let thinking = parsed.thinking.expect("thinking block present");
	assert_eq!(thinking.content, "thinking hard");
	assert_eq!(thinking.tokens, 12);

	let usage = parsed.exchange.usage.expect("usage present");
	// output_tokens excludes reasoning; reasoning rides in its own field.
	assert_eq!(usage.output_tokens, 8);
	assert_eq!(usage.reasoning_tokens, 12);
}

#[test]
fn usage_splits_output_and_reports_clean_input_without_cache_tokens() {
	let response = json!({
		"output": [],
		"usage": {
			"input_tokens": 100,
			"output_tokens": 40,
			"total_tokens": 140,
			"input_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 20}
		}
	});

	let parsed =
		parse_responses_api_response(json!({"model": "gpt-4o"}), response, "openai", 0, HashMap::new(), None).unwrap();

	let usage = parsed.exchange.usage.expect("usage present");
	assert_eq!(usage.input_tokens, 50, "clean input excludes cache read+write");
	assert_eq!(usage.cache_read_tokens, 30);
	assert_eq!(usage.cache_write_tokens, 20);
	assert_eq!(usage.total_tokens, 140);
	assert!(usage.cost.is_some(), "cache details must trigger cost calculation");
}

#[test]
fn plain_usage_costs_without_cache_and_keeps_full_input() {
	let response = json!({
		"output": [],
		"usage": usage_json(100, 40, 140)
	});

	let parsed =
		parse_responses_api_response(json!({"model": "gpt-4o"}), response, "openai", 0, HashMap::new(), None).unwrap();

	let usage = parsed.exchange.usage.expect("usage present");
	assert_eq!(usage.input_tokens, 100);
	assert_eq!(usage.cache_read_tokens, 0);
	assert_eq!(usage.cache_write_tokens, 0);
	assert!(usage.cost.is_some());
}

#[test]
fn missing_model_in_request_body_leaves_cost_unset() {
	let response = json!({
		"output": [],
		"usage": usage_json(10, 5, 15)
	});

	let parsed = parse_responses_api_response(json!({}), response, "openai", 0, HashMap::new(), None).unwrap();

	let usage = parsed.exchange.usage.expect("usage present");
	assert_eq!(usage.cost, None);
}

#[test]
fn rate_limit_headers_are_attached_to_the_exchange() {
	let response = json!({
		"output": [],
		"usage": usage_json(1, 1, 2)
	});
	let mut headers = HashMap::new();
	headers.insert("requests_limit".to_string(), "100".to_string());
	headers.insert("tokens_remaining".to_string(), "9999".to_string());

	let parsed =
		parse_responses_api_response(json!({"model": "gpt-4o"}), response, "openai", 42, headers, None).unwrap();

	assert_eq!(parsed.exchange.provider, "openai");
	let headers = parsed
		.exchange
		.rate_limit_headers
		.as_ref()
		.expect("rate limit headers present");
	assert_eq!(headers.get("requests_limit").map(String::as_str), Some("100"));
	assert_eq!(headers.get("tokens_remaining").map(String::as_str), Some("9999"));
	assert_eq!(parsed.exchange.usage.expect("usage").request_time_ms, Some(42));
}

#[test]
fn custom_calls_map_raw_input_to_the_declared_parameter() {
	let input = "const value = \"quoted\";\n\tvalue";
	let response = json!({
		"output": [
			{"type": "function_call", "call_id": "call_view", "name": "view", "arguments": "{}"},
			{"type": "custom_tool_call", "id": "ctc_1", "status": "completed", "call_id": "call_code", "name": "code", "input": input},
			{"type": "function_call", "call_id": "call_read", "name": "view", "arguments": "{}"}
		],
		"usage": usage_json(10, 5, 15)
	});
	let tools = [FunctionDefinition {
		name: "code".to_owned(),
		description: "Run a script".to_owned(),
		parameters: json!({"type": "object", "properties": {"script": {"type": "string"}}}),
		cache_control: None,
		freeform: Some("script".to_owned()),
	}];
	let parsed = parse_responses_api_response(
		json!({"model": "gpt-4o"}),
		response,
		"openai",
		0,
		HashMap::new(),
		Some(&tools),
	)
	.unwrap();
	let calls = parsed.tool_calls.unwrap();
	assert_eq!(calls.len(), 3);
	assert_eq!(calls[0].id, "call_view");
	assert_eq!(calls[1].id, "call_code");
	assert_eq!(calls[1].name, "code");
	assert_eq!(calls[1].arguments, json!({"script": input}));
	assert_eq!(calls[2].id, "call_read");
}

#[test]
fn custom_calls_require_a_declared_freeform_tool() {
	let function = FunctionDefinition {
		name: "view".to_owned(),
		description: "Read a file".to_owned(),
		parameters: json!({"type": "object"}),
		cache_control: None,
		freeform: None,
	};
	for name in ["unknown", "view"] {
		let response = json!({
			"output": [{"type": "custom_tool_call", "call_id": "call_1", "name": name, "input": "a.rs"}],
			"usage": usage_json(10, 5, 15)
		});
		let error = parse_responses_api_response(
			json!({"model": "gpt-4o"}),
			response,
			"openai",
			0,
			HashMap::new(),
			Some(std::slice::from_ref(&function)),
		)
		.unwrap_err();
		assert_eq!(
			error.to_string(),
			format!("Responses custom_tool_call references undeclared freeform tool '{name}'")
		);
	}
}

#[test]
fn stateless_responses_keep_their_output_items_tagged_with_the_provider() {
	let response = json!({
		"output": [
			{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc-blob"},
			{"type": "message", "id": "msg_1", "role": "assistant", "phase": "commentary", "status": "completed", "content": [{"type": "output_text", "text": "checking"}]},
			{"type": "reasoning", "id": "rs_2", "summary": [{"type": "summary_text", "text": "next"}], "encrypted_content": "enc-next"},
			{"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "view", "arguments": "{\"path\":\"a.rs\"}", "status": "completed"}
		],
		"usage": usage_json(10, 5, 15)
	});
	let stateful = parse_responses_api_response(
		json!({"model": "gpt-5"}),
		response.clone(),
		"openai",
		0,
		HashMap::new(),
		None,
	)
	.unwrap();
	assert!(
		stateful.exchange.response.get("output_items").is_none(),
		"the server holds stateful history"
	);
	let expected_items = json!({"provider": "chatgpt", "items": response["output"].clone()});

	let parsed = parse_responses_api_response(
		json!({"model": "gpt-5", "store": false}),
		response,
		"chatgpt",
		0,
		HashMap::new(),
		None,
	)
	.unwrap();

	assert_eq!(
		parsed.tool_calls.as_ref().expect("tool calls")[0].arguments,
		json!({"path": "a.rs"})
	);
	let stored = parsed.exchange.response["tool_calls"]
		.as_array()
		.expect("stored tool calls");
	assert!(
		stored[0].get("meta").is_none(),
		"new captures must not duplicate reasoning"
	);
	assert_eq!(parsed.exchange.response["output_items"], expected_items);
}

#[test]
fn structured_output_is_parsed_from_message_text() {
	let response = json!({
		"output": [
			{"type": "message", "content": [{"type": "output_text", "text": "{\"answer\": 42}"}]}
		],
		"usage": usage_json(1, 1, 2)
	});

	let parsed =
		parse_responses_api_response(json!({"model": "gpt-4o"}), response, "openai", 0, HashMap::new(), None).unwrap();

	assert_eq!(parsed.structured_output, Some(json!({"answer": 42})));
}

#[test]
fn incomplete_status_sets_finish_reason() {
	for (reason, expected) in [("max_output_tokens", "length"), ("content_filter", "content_filter")] {
		let response = json!({
			"status": "incomplete",
			"incomplete_details": {"reason": reason},
			"output": [{"type": "message", "content": [{"type": "output_text", "text": "partial"}]}],
			"usage": usage_json(10, 5, 15)
		});

		let parsed =
			parse_responses_api_response(json!({"model": "gpt-4o"}), response, "openai", 0, HashMap::new(), None)
				.unwrap();

		assert_eq!(parsed.content, "partial");
		assert_eq!(parsed.finish_reason.as_deref(), Some(expected));
	}
}

#[test]
fn failed_status_returns_the_upstream_error() {
	let response = json!({
		"status": "failed",
		"error": {"code": "server_error", "message": "The model failed to generate a response."},
		"output": [],
		"usage": null
	});

	let error = parse_responses_api_response(json!({"model": "gpt-4o"}), response, "openai", 0, HashMap::new(), None)
		.unwrap_err()
		.to_string();

	assert!(error.contains("server_error"), "{error}");
	assert!(error.contains("The model failed to generate a response."), "{error}");
}
