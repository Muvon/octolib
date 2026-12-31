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
use serial_test::serial;
use std::env;

#[test]
#[serial_test::serial]
fn test_per_call_key_auth_headers_override_api_key_and_oauth() {
	let provider = OpenAiProvider::new();
	let params = ChatCompletionParams::new(&[], "gpt-4o", 10).with_api_key("private-request-key".to_owned());
	let original = [
		OPENAI_API_KEY_ENV,
		OPENAI_OAUTH_ACCESS_TOKEN_ENV,
		OPENAI_OAUTH_ACCOUNT_ID_ENV,
	]
	.map(|name| (name, env::var_os(name)));
	for platform_auth in [false, true] {
		for (name, _) in &original {
			if platform_auth {
				env::set_var(name, "platform-credential");
			} else {
				env::remove_var(name);
			}
		}
		let request = shared::http_client()
			.post(OPENAI_API_URL)
			.headers(provider.auth_headers(&params).unwrap())
			.build()
			.unwrap();
		assert_eq!(request.headers()["Authorization"], "Bearer private-request-key");
		assert!(!request.headers().contains_key("ChatGPT-Account-ID"));
		assert!(!format!("{request:?}").contains("private-request-key"));
	}
	for (name, value) in original {
		match value {
			Some(value) => env::set_var(name, value),
			None => env::remove_var(name),
		}
	}
}

#[test]
fn test_supports_model_gpt5() {
	let provider = OpenAiProvider::new();

	// GPT-5 models should be supported
	assert!(provider.supports_model("gpt-5"));
	assert!(provider.supports_model("gpt-5-2025-08-07"));
	assert!(provider.supports_model("gpt-5-mini"));
	assert!(provider.supports_model("gpt-5-mini-2025-08-07"));
	assert!(provider.supports_model("gpt-5-nano"));
	assert!(provider.supports_model("gpt-5-nano-2025-08-07"));
	assert!(provider.supports_model("gpt-5.5"));
	assert!(provider.supports_model("gpt-5.5-pro"));
	assert!(provider.supports_model("gpt-5.6"));
	assert!(provider.supports_model("gpt-5.6-sol"));
	assert!(provider.supports_model("gpt-5.6-terra"));
	assert!(provider.supports_model("gpt-5.6-luna"));
	assert!(provider.supports_model("gpt-5.3-codex"));
	assert!(provider.supports_model("gpt-5-search-api"));

	// Specialized and alias models
	assert!(provider.supports_model("chat-latest"));
	assert!(provider.supports_model("gpt-rosalind-research"));
	assert!(provider.supports_model("gpt-daybreak-blue-latest"));
	assert!(provider.supports_model("gpt-daybreak-red-latest"));

	// Other models should still be supported
	assert!(provider.supports_model("gpt-4o"));
	assert!(provider.supports_model("gpt-audio-mini"));
	assert!(provider.supports_model("o3"));

	// Unsupported models
	assert!(!provider.supports_model("claude-3"));
	assert!(!provider.supports_model("llama-2"));
	// Open-weight models are not served by the OpenAI API
	assert!(!provider.supports_model("gpt-oss-120b"));
	assert!(!provider.supports_model("gpt-oss-20b"));
	// Shut down 2026-02-12
	assert!(!provider.supports_model("codex-mini-latest"));
}

#[test]
fn test_supports_model_case_insensitive() {
	let provider = OpenAiProvider::new();

	// Test uppercase
	assert!(provider.supports_model("GPT-5"));
	assert!(provider.supports_model("GPT-4O"));
	assert!(provider.supports_model("O3"));
	// Test mixed case
	assert!(provider.supports_model("Gpt-5"));
	assert!(provider.supports_model("gPT-4o"));
	assert!(provider.supports_model("O3-pro"));
}

#[test]
fn test_get_max_input_tokens_gpt5() {
	let provider = OpenAiProvider::new();

	// GPT-5.6 models: 1.05M window, 922K input.
	assert_eq!(provider.get_max_input_tokens("gpt-5.6"), 922_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5.6-sol"), 922_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5.6-terra"), 922_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5.6-luna"), 922_000);

	// GPT-5.5 models have a 1.05M context window and no separate input limit.
	assert_eq!(provider.get_max_input_tokens("gpt-5.5"), 1_050_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5.5-pro"), 1_050_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5.6-cyber"), 272_000);

	// GPT-5.4 and GPT-5.4 Pro have a 1.05M context window; mini/nano take 272K input.
	assert_eq!(provider.get_max_input_tokens("gpt-5.4"), 1_050_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5.4-pro"), 1_050_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5.4-mini"), 272_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5.4-nano"), 272_000);

	// 400K-window GPT-5 models: 272K input where the page lists it, else the window.
	assert_eq!(provider.get_max_input_tokens("gpt-5"), 272_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5-2025-08-07"), 272_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5-mini"), 272_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5-nano"), 272_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5.3-codex"), 272_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5.1"), 400_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5-pro"), 400_000);
	assert_eq!(provider.get_max_input_tokens("gpt-5.2-chat-latest"), 128_000);

	// Specialized and alias models
	assert_eq!(provider.get_max_input_tokens("chat-latest"), 272_000);
	assert_eq!(provider.get_max_input_tokens("gpt-daybreak-blue-latest"), 922_000);
	assert_eq!(provider.get_max_input_tokens("gpt-daybreak-red-latest"), 272_000);

	// GPT-4.1 family is 1,047,576
	assert_eq!(provider.get_max_input_tokens("gpt-4.1"), 1_047_576);
	assert_eq!(provider.get_max_input_tokens("gpt-4.1-mini"), 1_047_576);

	// O-series models are 200K
	assert_eq!(provider.get_max_input_tokens("o3"), 200_000);
	assert_eq!(provider.get_max_input_tokens("o3-pro"), 200_000);

	// Other models should maintain their existing limits
	assert_eq!(provider.get_max_input_tokens("gpt-4o"), 128_000);
}

#[test]
fn test_supports_vision() {
	let provider = OpenAiProvider::new();

	// Models that should support vision
	assert!(provider.supports_vision("gpt-4o"));
	assert!(provider.supports_vision("gpt-4o-mini"));
	assert!(provider.supports_vision("gpt-4.1"));
	assert!(provider.supports_vision("gpt-5-mini"));
	assert!(provider.supports_vision("gpt-5.3-codex"));
	assert!(provider.supports_vision("gpt-realtime"));
	assert!(provider.supports_vision("chat-latest"));
	assert!(provider.supports_vision("gpt-daybreak-blue-latest"));
	assert!(provider.supports_vision("gpt-daybreak-red-latest"));

	// Models that should NOT support vision
	assert!(!provider.supports_vision("gpt-3.5-turbo"));
	assert!(!provider.supports_vision("gpt-4"));
	assert!(!provider.supports_vision("o1-preview"));
	assert!(!provider.supports_vision("text-davinci-003"));
	// Rosalind has no model page; image input is unconfirmed.
	assert!(!provider.supports_vision("gpt-rosalind-research"));
}

#[test]
#[serial]
fn test_oauth_token_priority() {
	let provider = OpenAiProvider::new();

	// Set OAuth tokens
	env::set_var(OPENAI_OAUTH_ACCESS_TOKEN_ENV, "test-oauth-token");
	env::set_var(OPENAI_OAUTH_ACCOUNT_ID_ENV, "test-account-id");

	// get_api_key should return error when OAuth is set
	let result = provider.get_api_key();
	assert!(result.is_err());
	assert!(result.unwrap_err().to_string().contains("OAuth authentication"));

	// Clean up
	env::remove_var(OPENAI_OAUTH_ACCESS_TOKEN_ENV);
	env::remove_var(OPENAI_OAUTH_ACCOUNT_ID_ENV);
}

#[test]
#[serial]
fn test_api_key_fallback() {
	let provider = OpenAiProvider::new();

	// Remove OAuth tokens if set
	env::remove_var(OPENAI_OAUTH_ACCESS_TOKEN_ENV);
	env::remove_var(OPENAI_OAUTH_ACCOUNT_ID_ENV);

	// Set API key
	env::set_var(OPENAI_API_KEY_ENV, "test-api-key");

	// get_api_key should return the API key
	let result = provider.get_api_key();
	assert!(result.is_ok());
	assert_eq!(result.unwrap(), "test-api-key");

	// Clean up
	env::remove_var(OPENAI_API_KEY_ENV);
}

#[test]
#[serial]
fn test_no_auth_error() {
	let provider = OpenAiProvider::new();

	// Remove all auth env vars
	env::remove_var(OPENAI_OAUTH_ACCESS_TOKEN_ENV);
	env::remove_var(OPENAI_OAUTH_ACCOUNT_ID_ENV);
	env::remove_var(OPENAI_API_KEY_ENV);

	// get_api_key should return error
	let result = provider.get_api_key();
	assert!(result.is_err());
	let error_msg = result.unwrap_err().to_string();
	assert!(error_msg.contains("OPENAI_API_KEY") || error_msg.contains("OPENAI_OAUTH"));
}

#[test]
fn test_messages_to_input() {
	let messages = vec![
		Message {
			role: "system".to_string(),
			content: "You are a helpful assistant.".to_string(),
			timestamp: 0,
			images: None,
			videos: None,
			cached: false,
			cache_ttl: None,
			tool_calls: None,
			provider_items: None,
			tool_call_id: None,
			name: None,
			tool_result_status: None,
			thinking: None,
			id: None,
		},
		Message {
			role: "user".to_string(),
			content: "Hello!".to_string(),
			timestamp: 0,
			images: None,
			videos: None,
			cached: false,
			cache_ttl: None,
			tool_calls: None,
			provider_items: None,
			tool_call_id: None,
			name: None,
			tool_result_status: None,
			thinking: None,
			id: None,
		},
	];

	let input = messages_to_input(&messages, None, false, None, None).unwrap();
	assert_eq!(input.len(), 2);

	// First message - content is plain string
	let first = &input[0];
	assert_eq!(first["role"], "system");
	assert_eq!(first["content"], "You are a helpful assistant.");

	// Second message - content is plain string
	let second = &input[1];
	assert_eq!(second["role"], "user");
	assert_eq!(second["content"], "Hello!");
}

#[test]
fn test_messages_to_input_with_images() {
	let image_attachment = crate::llm::types::ImageAttachment {
		data: ImageData::Base64("fakebase64data".to_string()),
		media_type: "image/png".to_string(),
		source_type: crate::llm::types::SourceType::File(std::path::PathBuf::from("test.png")),
		dimensions: None,
		size_bytes: None,
	};

	let messages = vec![
		Message::system("You are a helpful assistant."),
		Message::user("What is in this image?").with_images(vec![image_attachment]),
	];

	let input = messages_to_input(&messages, None, false, None, None).unwrap();
	assert_eq!(input.len(), 2);

	// System message remains a plain string.
	assert_eq!(input[0]["role"], "system");
	assert_eq!(input[0]["content"], "You are a helpful assistant.");

	// User message with an image is an array of typed parts.
	assert_eq!(input[1]["role"], "user");
	let content = &input[1]["content"];
	assert!(content.is_array());
	assert_eq!(content.as_array().unwrap().len(), 2);
	assert_eq!(content[0]["type"], "input_text");
	assert_eq!(content[0]["text"], "What is in this image?");
	assert_eq!(content[1]["type"], "input_image");
	assert_eq!(content[1]["image_url"], "data:image/png;base64,fakebase64data");
}

#[test]
fn test_messages_to_input_with_image_url_and_cache() {
	let image_attachment = crate::llm::types::ImageAttachment {
		data: ImageData::Url("https://example.com/image.png".to_string()),
		media_type: "image/png".to_string(),
		source_type: crate::llm::types::SourceType::Url,
		dimensions: None,
		size_bytes: None,
	};

	let messages = vec![Message::user("Describe this")
		.with_images(vec![image_attachment])
		.with_cache_marker()];

	let input = messages_to_input(&messages, None, true, None, None).unwrap();
	assert_eq!(input.len(), 1);

	let content = &input[0]["content"];
	assert_eq!(content.as_array().unwrap().len(), 2);
	assert_eq!(content[0]["type"], "input_text");
	assert_eq!(content[0]["prompt_cache_breakpoint"]["mode"], "explicit");
	assert_eq!(content[1]["type"], "input_image");
	assert_eq!(content[1]["image_url"], "https://example.com/image.png");
}

#[test]
fn test_ollama_compaction_tail_rebases_and_keeps_summary() {
	let mut old_openai = Message::assistant("Older OpenAI answer");
	old_openai.id = Some("resp_old".to_string());

	let mut summary = Message::assistant("Compacted Ollama conversation");
	summary.name = Some("plan_compression".to_string());
	summary.id = Some("chatcmpl-18".to_string());

	let messages = vec![
		Message::system("System instructions"),
		old_openai,
		summary,
		Message::user("Please finalize the task"),
	];

	let previous_id = resolve_previous_response_id(&messages, None);
	assert_eq!(previous_id, None, "Ollama ids must start a fresh OpenAI chain");

	let input = messages_to_input(&messages, previous_id.as_deref(), false, None, None).unwrap();
	assert_eq!(input.len(), 4);
	assert_eq!(input[2]["role"], "assistant");
	assert_eq!(input[2]["content"], "Compacted Ollama conversation");
	assert_eq!(input[3]["role"], "user");
	assert_eq!(input[3]["content"], "Please finalize the task");
}

#[test]
fn test_latest_openai_response_id_continues_exact_turn() {
	let mut assistant = Message::assistant("OpenAI answer");
	assistant.id = Some("resp_latest".to_string());
	let messages = vec![assistant, Message::user("Follow-up")];

	let previous_id = resolve_previous_response_id(&messages, None);
	assert_eq!(previous_id.as_deref(), Some("resp_latest"));

	let input = messages_to_input(&messages, previous_id.as_deref(), false, None, None).unwrap();
	assert_eq!(input.len(), 1);
	assert_eq!(input[0]["role"], "user");
	assert_eq!(input[0]["content"], "Follow-up");
}

#[test]
fn test_invalid_explicit_previous_id_forces_rebase() {
	let messages = vec![Message::user("Fresh input")];
	let previous_id = resolve_previous_response_id(&messages, Some("chatcmpl-18".to_string()));

	assert_eq!(previous_id, None);
	let input = messages_to_input(&messages, previous_id.as_deref(), false, None, None).unwrap();
	assert_eq!(input.len(), 1);
	assert_eq!(input[0]["content"], "Fresh input");
}

#[test]
fn test_gpt_5_6_explicit_cache_breakpoint_wire_shape() {
	let messages = vec![
		Message::system("Stable instructions").with_cache_marker(),
		Message::user("Variable request"),
	];

	let input = messages_to_input(&messages, None, true, None, None).unwrap();
	assert_eq!(count_explicit_cache_breakpoints(&input), 1);
	assert_eq!(input[0]["content"][0]["type"], "input_text");
	assert_eq!(input[0]["content"][0]["text"], "Stable instructions");
	assert_eq!(input[0]["content"][0]["prompt_cache_breakpoint"]["mode"], "explicit");
	assert_eq!(input[1]["content"], "Variable request");

	let mut request_body = serde_json::json!({"input": input});
	apply_explicit_cache_options(&mut request_body, 1).unwrap();
	assert_eq!(request_body["prompt_cache_options"]["mode"], "explicit");
	assert_eq!(request_body["prompt_cache_options"]["ttl"], "30m");
}

/// A cached message that asks for an hour gets the 12-hour lifetime; the others
/// keep the request's 30 minutes.
#[test]
fn a_long_cache_breakpoint_asks_for_twelve_hours() {
	let mut system = Message::system("Stable instructions").with_cache_marker();
	system.cache_ttl = Some("1h".to_string());
	let mut tail = Message::user("Tail").with_cache_marker();
	tail.cache_ttl = Some("5m".to_string());

	let input = messages_to_input(&[system.clone(), tail], None, true, None, None).unwrap();
	assert_eq!(
		input[0]["content"][0]["prompt_cache_breakpoint"],
		serde_json::json!({"mode": "explicit", "ttl": "12h"})
	);
	assert_eq!(
		input[1]["content"][0]["prompt_cache_breakpoint"],
		serde_json::json!({"mode": "explicit"})
	);

	// Models before GPT-5.6 take no breakpoints at all.
	let input = messages_to_input(&[system], None, false, None, None).unwrap();
	assert_eq!(input[0]["content"], "Stable instructions");
}

#[test]
fn twelve_hour_writes_bill_twice_the_thirty_minute_rate() {
	// gpt-6.2-sol: $2.50 per 1M for 30 minutes, $5.00 for 12 hours.
	let surcharge = long_cache_write_surcharge("gpt-6.2-sol", 100_000, 100_000);
	assert!((surcharge - 0.25).abs() < 1e-9);
	// Above 272K input both double: $5.00 and $10.00.
	let long_context = long_cache_write_surcharge("gpt-6.2-sol", 272_001, 100_000);
	assert!((long_context - 0.50).abs() < 1e-9);
	assert_eq!(long_cache_write_surcharge("gpt-6.2-sol", 100_000, 0), 0.0);
	// No published write charge.
	assert_eq!(long_cache_write_surcharge("gpt-6-astra-law", 100_000, 100_000), 0.0);
}

#[test]
fn test_gpt_5_6_cached_assistant_uses_output_text() {
	let mut summary = Message::assistant("Compressed task summary");
	summary.name = Some("plan_compression".to_string());
	summary.cached = true;

	let input = messages_to_input(&[summary], None, true, None, None).unwrap();

	assert_eq!(input[0]["role"], "assistant");
	assert_eq!(input[0]["content"][0]["type"], "output_text");
	assert_eq!(input[0]["content"][0]["prompt_cache_breakpoint"]["mode"], "explicit");
}

#[test]
fn test_explicit_cache_breakpoint_limit() {
	let mut request_body = serde_json::json!({});
	let error = apply_explicit_cache_options(&mut request_body, 5).unwrap_err();
	assert!(error.to_string().contains("at most 4"));
}

#[test]
fn test_pre_gpt_5_6_keeps_cached_messages_in_legacy_shape() {
	let messages = vec![Message::system("Stable instructions").with_cache_marker()];
	let input = messages_to_input(&messages, None, false, None, None).unwrap();

	assert_eq!(input[0]["content"], "Stable instructions");
	assert_eq!(count_explicit_cache_breakpoints(&input), 0);
}

#[test]
fn test_messages_to_input_with_tool_response() {
	// Scenario: Assistant made a tool call, we're sending the tool result back
	let messages = vec![
		Message {
			role: "user".to_string(),
			content: "What is the weather?".to_string(),
			timestamp: 0,
			images: None,
			videos: None,
			cached: false,
			cache_ttl: None,
			tool_calls: None,
			provider_items: None,
			tool_call_id: None,
			name: None,
			tool_result_status: None,
			thinking: None,
			id: None,
		},
		Message {
			role: "assistant".to_string(),
			content: "".to_string(),
			timestamp: 0,
			images: None,
			videos: None,
			cached: false,
			cache_ttl: None,
			tool_calls: Some(serde_json::json!([{
				"id": "call_12345",
				"type": "function",
				"function": {
					"name": "get_weather",
					"arguments": "{}"
				}
			}])),
			provider_items: None,
			tool_call_id: None,
			name: None,
			tool_result_status: None,
			thinking: None,
			id: Some("resp_abc123".to_string()),
		},
		Message {
			role: "tool".to_string(),
			content: "{\"temperature\": \"22C\", \"condition\": \"sunny\"}".to_string(),
			timestamp: 0,
			images: None,
			videos: None,
			cached: false,
			cache_ttl: None,
			tool_calls: None,
			provider_items: None,
			tool_call_id: Some("call_12345".to_string()),
			name: Some("get_weather".to_string()),
			tool_result_status: None,
			thinking: None,
			id: None,
		},
	];

	// When there are NEW tool responses after assistant, send only those tool outputs
	let input = messages_to_input(&messages, Some("resp_abc123"), false, None, None).unwrap();
	assert_eq!(input.len(), 1); // Only the NEW tool response

	// Tool response uses function_call_output format
	let tool_output = &input[0];
	assert_eq!(tool_output["type"], "function_call_output");
	assert_eq!(tool_output["call_id"], "call_12345");
	assert_eq!(
		tool_output["output"],
		"{\"temperature\": \"22C\", \"condition\": \"sunny\"}"
	);
}

#[test]
fn freeform_tools_use_custom_grammar_and_keep_function_tools_unchanged() {
	let function = FunctionDefinition {
		name: "view".to_owned(),
		description: "Read a file".to_owned(),
		parameters: serde_json::json!({"type": "object"}),
		cache_control: None,
		freeform: None,
	};
	let custom = FunctionDefinition {
		name: "code".to_owned(),
		description: "Run a script".to_owned(),
		parameters: serde_json::json!({"type": "object", "properties": {"script": {"type": "string"}}}),
		cache_control: None,
		freeform: Some("script".to_owned()),
	};
	assert_eq!(
		serde_json::json!(function_tools(Some(&[function, custom])).unwrap()),
		serde_json::json!([
			{
				"type": "custom",
				"name": "code",
				"description": "Run a script",
				"format": {
					"type": "grammar",
					"syntax": "lark",
					"definition": "start: plain_source\nplain_source: SOURCE\nSOURCE: /[\\s\\S]+/\n"
				}
			},
			{
				"type": "function",
				"name": "view",
				"description": "Read a file",
				"strict": false,
				"parameters": {"type": "object"}
			}
		])
	);
}

#[test]
fn freeform_history_rebuilds_calls_and_sends_only_results_on_continuation() {
	let input = "const value = \"quoted\";\n\tvalue";
	let mut assistant = Message::assistant("");
	assistant.id = Some("resp_script".to_owned());
	assistant.tool_calls = Some(serde_json::json!([
		{"id": "call_code", "name": "code", "arguments": {"script": input}},
		{"id": "call_view", "name": "code", "arguments": {"path": "a.rs"}},
		{"id": "call_number", "name": "code", "arguments": {"script": 42}}
	]));
	let mut messages = [
		assistant,
		Message::tool("done", "call_code", "code"),
		Message::tool("file", "call_view", "code"),
		Message::tool("number", "call_number", "code"),
	];
	messages[1].name = None;
	let tools = [FunctionDefinition {
		name: "code".to_owned(),
		description: "Run a script".to_owned(),
		parameters: serde_json::json!({"type": "object", "properties": {"script": {"type": "string"}}}),
		cache_control: None,
		freeform: Some("script".to_owned()),
	}];
	let full = messages_to_input(&messages, None, false, Some(&tools), None).unwrap();
	assert_eq!(
		serde_json::json!(full),
		serde_json::json!([
			{"type": "custom_tool_call", "call_id": "call_code", "name": "code", "input": input},
			{"type": "function_call", "call_id": "call_view", "name": "code", "arguments": "{\"path\":\"a.rs\"}"},
			{"type": "function_call", "call_id": "call_number", "name": "code", "arguments": "{\"script\":42}"},
			{"type": "custom_tool_call_output", "call_id": "call_code", "output": "done"},
			{"type": "function_call_output", "call_id": "call_view", "output": "file"},
			{"type": "function_call_output", "call_id": "call_number", "output": "number"}
		])
	);
	let continued = messages_to_input(&messages, Some("resp_script"), false, Some(&tools), None).unwrap();
	assert_eq!(continued.as_slice(), &full[3..]);
}

#[test]
fn captured_calls_type_continuation_results_and_rebuilt_history() {
	let tools = [FunctionDefinition {
		name: "code".to_owned(),
		description: "Run a script".to_owned(),
		parameters: serde_json::json!({"type": "object", "properties": {"script": {"type": "string"}}}),
		cache_control: None,
		freeform: Some("script".to_owned()),
	}];
	let response = parse_responses_api_response(
		serde_json::json!({"model": "gpt-4o"}),
		serde_json::json!({
			"id": "resp_script",
			"output": [
				{"type": "custom_tool_call", "id": "ctc_1", "call_id": "call_code", "name": "code", "input": "run()"},
				{"type": "function_call", "call_id": "call_legacy", "name": "code", "arguments": "{\"script\":\"legacy\"}"}
			],
			"usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
		}),
		"openai",
		0,
		HashMap::new(),
		Some(&tools),
	)
	.unwrap();
	let mut assistant = Message::assistant("");
	assistant.id = response.id;
	assistant.tool_calls = Some(response.exchange.response["tool_calls"].clone());
	assistant.provider_items = response.exchange.response.get("output_items").cloned();
	let mut unnamed_result = Message::tool("done", "call_code", "code");
	unnamed_result.name = None;
	let messages = [
		assistant,
		unnamed_result,
		Message::tool("legacy", "call_legacy", "code"),
	];
	let results = vec![
		serde_json::json!({"type": "custom_tool_call_output", "call_id": "call_code", "output": "done"}),
		serde_json::json!({"type": "function_call_output", "call_id": "call_legacy", "output": "legacy"}),
	];
	assert_eq!(
		messages_to_input(&messages, Some("resp_script"), false, None, None).unwrap(),
		results,
	);

	for tools in [None, Some(tools.as_slice())] {
		let input = messages_to_input(&messages, None, false, tools, Some("chatgpt")).unwrap();
		assert_eq!(
			input[0],
			serde_json::json!({"type": "custom_tool_call", "call_id": "call_code", "name": "code", "input": "run()"}),
		);
		assert_eq!(input[1]["type"], "function_call");
		assert_eq!(&input[2..], results.as_slice());
	}
}

#[test]
fn continuation_rejects_a_captured_custom_call_without_its_call_id() {
	let mut assistant = Message::assistant("");
	assistant.id = Some("resp_script".to_owned());
	assistant.provider_items = Some(serde_json::json!({
		"provider": "chatgpt",
		"items": [{"type": "custom_tool_call", "name": "code", "input": "run()"}]
	}));
	let messages = [assistant, Message::user("continue")];
	let error = messages_to_input(&messages, Some("resp_script"), false, None, None).unwrap_err();
	assert_eq!(error.to_string(), "Captured custom_tool_call is missing call_id");
}

#[test]
fn test_messages_to_input_continuation_without_tools() {
	// Scenario: Continuing conversation without tool calls (like "what else you can do?")
	let messages = vec![
		Message {
			role: "user".to_string(),
			content: "run date in shell".to_string(),
			timestamp: 0,
			images: None,
			videos: None,
			cached: false,
			cache_ttl: None,
			tool_calls: None,
			provider_items: None,
			tool_call_id: None,
			name: None,
			tool_result_status: None,
			thinking: None,
			id: None,
		},
		Message {
			role: "assistant".to_string(),
			content: "".to_string(),
			timestamp: 0,
			images: None,
			videos: None,
			cached: false,
			cache_ttl: None,
			tool_calls: Some(serde_json::json!([{
				"id": "call_old",
				"type": "function",
				"function": {
					"name": "shell",
					"arguments": "{\"command\": \"date\"}"
				}
			}])),
			provider_items: None,
			tool_call_id: None,
			name: None,
			tool_result_status: None,
			thinking: None,
			id: Some("resp_first".to_string()),
		},
		Message {
			role: "tool".to_string(),
			content: "Mon Jan 19 22:12:18 +07 2026".to_string(),
			timestamp: 0,
			images: None,
			videos: None,
			cached: false,
			cache_ttl: None,
			tool_calls: None,
			provider_items: None,
			tool_call_id: Some("call_old".to_string()),
			name: Some("shell".to_string()),
			tool_result_status: None,
			thinking: None,
			id: None,
		},
		Message {
			role: "assistant".to_string(),
			content: "The current date is Mon Jan 19 22:12:18 +07 2026".to_string(),
			timestamp: 0,
			images: None,
			videos: None,
			cached: false,
			cache_ttl: None,
			tool_calls: None,
			provider_items: None,
			tool_call_id: None,
			name: None,
			tool_result_status: None,
			thinking: None,
			id: Some("resp_second".to_string()),
		},
		Message {
			role: "user".to_string(),
			content: "what else you can do?".to_string(),
			timestamp: 0,
			images: None,
			videos: None,
			cached: false,
			cache_ttl: None,
			tool_calls: None,
			provider_items: None,
			tool_call_id: None,
			name: None,
			tool_result_status: None,
			thinking: None,
			id: None,
		},
	];

	// Should send only the NEW user message, NOT the old tool result
	let input = messages_to_input(&messages, Some("resp_second"), false, None, None).unwrap();
	assert_eq!(input.len(), 1);

	// Should be the new user message
	let user_msg = &input[0];
	assert_eq!(user_msg["role"], "user");
	assert_eq!(user_msg["content"], "what else you can do?");
}

/// Regression: after a multi-turn cancel that leaves a tool_result without
/// a follow-up assistant, the next user prompt must be sent alongside the
/// tool_result. Previously the function returned only the tool_result and
/// dropped the user message, causing the model to "drift" off-track.
#[test]
fn test_messages_to_input_tool_result_then_user_after_cancel() {
	let messages = vec![
		Message {
			role: "user".to_string(),
			content: "What is the weather?".to_string(),
			timestamp: 0,
			images: None,
			videos: None,
			cached: false,
			cache_ttl: None,
			tool_calls: None,
			provider_items: None,
			tool_call_id: None,
			name: None,
			tool_result_status: None,
			thinking: None,
			id: None,
		},
		Message {
			role: "assistant".to_string(),
			content: "".to_string(),
			timestamp: 0,
			images: None,
			videos: None,
			cached: false,
			cache_ttl: None,
			tool_calls: Some(serde_json::json!([{
				"id": "call_w",
				"type": "function",
				"function": {"name": "get_weather", "arguments": "{}"}
			}])),
			provider_items: None,
			tool_call_id: None,
			name: None,
			tool_result_status: None,
			thinking: None,
			id: Some("resp_x".to_string()),
		},
		Message {
			role: "tool".to_string(),
			content: "72°F sunny".to_string(),
			timestamp: 0,
			images: None,
			videos: None,
			cached: false,
			cache_ttl: None,
			tool_calls: None,
			provider_items: None,
			tool_call_id: Some("call_w".to_string()),
			name: Some("get_weather".to_string()),
			tool_result_status: None,
			thinking: None,
			id: None,
		},
		// User retried after cancelling the follow-up assistant.
		Message {
			role: "user".to_string(),
			content: "Now write me a poem about it.".to_string(),
			timestamp: 0,
			images: None,
			videos: None,
			cached: false,
			cache_ttl: None,
			tool_calls: None,
			provider_items: None,
			tool_call_id: None,
			name: None,
			tool_result_status: None,
			thinking: None,
			id: None,
		},
	];

	let input = messages_to_input(&messages, Some("resp_x"), false, None, None).unwrap();
	assert_eq!(input.len(), 2, "tool_result and follow-up user must both be sent");
	assert_eq!(input[0]["type"], "function_call_output");
	assert_eq!(input[0]["call_id"], "call_w");
	assert_eq!(input[1]["role"], "user");
	assert_eq!(input[1]["content"], "Now write me a poem about it.");
}

#[test]
fn test_codex_pricing() {
	// Verify gpt-5.3-codex pricing path exists
	let cost_53 = calculate_cost("gpt-5.3-codex", 1000, 500);
	assert!(cost_53.is_some());
	let cost_53_value = cost_53.unwrap();
	assert!((cost_53_value - 0.00875).abs() < 0.0000001);
}

#[test]
fn test_cache_pricing_for_gpt_5_2() {
	// (regular 1000 * 1.75 + cached 1000 * 0.175 + output 500 * 14) / 1M
	let cost = calculate_cost_with_cache("gpt-5.2", 1000, 0, 1000, 500).unwrap();
	assert!((cost - 0.008925).abs() < 0.0000001);
}

#[test]
fn test_gpt_5_6_pricing_and_alias() {
	let provider = OpenAiProvider::new();
	let cases = [
		("gpt-5.6", 5.00, 30.00, 6.25, 0.50),
		("gpt-5.6-sol", 5.00, 30.00, 6.25, 0.50),
		("gpt-5.6-terra", 2.00, 12.00, 2.50, 0.20),
		("gpt-5.6-luna", 0.20, 1.20, 0.25, 0.02),
	];

	for (model, input, output, cache_write, cache_read) in cases {
		let pricing = provider.get_model_pricing(model).unwrap();
		assert_eq!(pricing.input_price_per_1m, input);
		assert_eq!(pricing.output_price_per_1m, output);
		assert_eq!(pricing.cache_write_price_per_1m, cache_write);
		assert_eq!(pricing.cache_read_price_per_1m, cache_read);

		let reference = crate::llm::reference_models::get_reference_pricing(model).unwrap();
		assert_eq!(reference.input_price_per_1m, pricing.input_price_per_1m);
		assert_eq!(reference.output_price_per_1m, pricing.output_price_per_1m);
		assert_eq!(reference.cache_write_price_per_1m, pricing.cache_write_price_per_1m);
		assert_eq!(reference.cache_read_price_per_1m, pricing.cache_read_price_per_1m);
	}
}

#[test]
fn test_specialized_model_pricing() {
	let provider = OpenAiProvider::new();
	let cases = [
		("chat-latest", 5.00, 30.00, 5.00, 0.50),
		("gpt-rosalind-research", 5.00, 25.00, 5.00, 0.50),
		("gpt-rosalind-discovery", 5.00, 25.00, 5.00, 0.50),
		("gpt-5-search-api", 1.25, 10.00, 1.25, 0.125),
		// Daybreak aliases follow gpt-5.6-sol and gpt-5.6-cyber.
		("gpt-daybreak-blue-latest", 5.00, 30.00, 6.25, 0.50),
		("gpt-daybreak-red-latest", 12.50, 75.00, 15.625, 1.25),
	];

	for (model, input, output, cache_write, cache_read) in cases {
		let pricing = provider.get_model_pricing(model).unwrap();
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
		assert_eq!(pricing.cache_write_price_per_1m, cache_write, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, cache_read, "{model}");
	}
}

#[test]
fn test_o_series_pricing_specific_first() {
	let provider = OpenAiProvider::new();
	// Variant rows must win over their base name in the substring lookup.
	let cases = [("o3-pro", 20.00, 80.00, 20.00), ("o3", 2.00, 8.00, 0.50)];

	for (model, input, output, cache_read) in cases {
		let pricing = provider.get_model_pricing(model).unwrap();
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, cache_read, "{model}");
	}
}

#[test]
fn test_alias_capabilities_follow_underlying_model() {
	let provider = OpenAiProvider::new();

	// All four have a cached-input price on the pricing page.
	for model in [
		"chat-latest",
		"gpt-daybreak-blue-latest",
		"gpt-daybreak-red-latest",
		"gpt-rosalind-research",
	] {
		assert!(provider.supports_caching(model), "{model}");
	}

	// Daybreak aliases resolve to gpt-5.6 snapshots with explicit cache breakpoints
	// and `max` effort.
	assert!(is_gpt_5_6_or_later("gpt-daybreak-blue-latest"));
	assert!(is_gpt_5_6_or_later("gpt-daybreak-red-latest"));
	assert!(!is_gpt_5_6_or_later("chat-latest"));
	// Long-context tier: sol and daybreak-blue are tiered; cyber and daybreak-red are not.
	let sol = calculate_cost("gpt-5.6-sol", 300_000, 10_000).unwrap();
	let blue = calculate_cost("gpt-daybreak-blue-latest", 300_000, 10_000).unwrap();
	assert!((sol - 3.45).abs() < 0.0000001);
	assert!((blue - 3.45).abs() < 0.0000001);
	let cyber = calculate_cost("gpt-5.6-cyber", 300_000, 10_000).unwrap();
	let red = calculate_cost("gpt-daybreak-red-latest", 300_000, 10_000).unwrap();
	assert!((cyber - 4.5).abs() < 0.0000001);
	assert!((red - 4.5).abs() < 0.0000001);
	let cyber_5_5 = calculate_cost("gpt-5.5-cyber", 300_000, 10_000).unwrap();
	assert!((cyber_5_5 - 4.5).abs() < 0.0000001);
}

#[test]
fn test_gpt_5_4_and_pro_long_context_pricing() {
	// Below 272K input: standard rates.
	let standard = calculate_cost("gpt-5.4", 200_000, 10_000).unwrap();
	assert!((standard - 0.65).abs() < 0.0000001);

	// Above 272K input: 2x input and 1.5x output for gpt-5.4, gpt-5.4-pro, gpt-5.5-pro.
	let long = calculate_cost("gpt-5.4", 300_000, 10_000).unwrap();
	assert!((long - 1.725).abs() < 0.0000001);
	let long_pro = calculate_cost("gpt-5.4-pro", 300_000, 10_000).unwrap();
	assert!((long_pro - 20.7).abs() < 0.0000001);
	let long_55_pro = calculate_cost("gpt-5.5-pro", 300_000, 10_000).unwrap();
	assert!((long_55_pro - 20.7).abs() < 0.0000001);

	// gpt-5.4-mini and gpt-5.4-nano have no long-context tier.
	let mini = calculate_cost("gpt-5.4-mini", 300_000, 10_000).unwrap();
	assert!((mini - 0.27).abs() < 0.0000001);
	let nano = calculate_cost("gpt-5.4-nano", 300_000, 10_000).unwrap();
	assert!((nano - 0.0725).abs() < 0.0000001);
}

#[test]
fn test_gpt_5_6_long_context_and_cache_write_pricing() {
	// Standard tier: regular input + cache write + cache read + output.
	let standard = calculate_cost_with_cache("gpt-5.6-terra", 100_000, 50_000, 50_000, 10_000).unwrap();
	assert!((standard - 0.455).abs() < 0.0000001);

	// Above 272K total input: 2x every input/cache rate and 1.5x output.
	let long = calculate_cost_with_cache("gpt-5.6-terra", 200_000, 50_000, 50_001, 10_000).unwrap();
	assert!((long - 1.2500004).abs() < 0.0000001);
}

#[test]
fn test_gpt_6_astra() {
	let provider = OpenAiProvider::new();

	assert!(provider.supports_model("gpt-6-astra"));
	assert_eq!(provider.get_max_input_tokens("gpt-6-astra"), 922_000);
	assert!(provider.supports_vision("gpt-6-astra"));
	assert!(provider.supports_caching("gpt-6-astra"));
	let pricing = provider.get_model_pricing("gpt-6-astra").unwrap();
	assert_eq!(pricing.input_price_per_1m, 10.00);
	assert_eq!(pricing.output_price_per_1m, 50.00);
	assert_eq!(pricing.cache_write_price_per_1m, 12.50);
	assert_eq!(pricing.cache_read_price_per_1m, 1.00);

	let reference = crate::llm::reference_models::get_reference_pricing("gpt-6-astra").unwrap();
	assert_eq!(reference.input_price_per_1m, pricing.input_price_per_1m);
	assert_eq!(reference.output_price_per_1m, pricing.output_price_per_1m);

	// Standard tier: 100K input at $10 + 10K output at $50.
	let standard = calculate_cost_with_cache("gpt-6-astra", 100_000, 0, 0, 10_000).unwrap();
	assert!((standard - 1.5).abs() < 0.0000001);

	// Above 272K total input: 2x input/cache rates and 1.5x output.
	let long = calculate_cost_with_cache("gpt-6-astra", 300_000, 0, 0, 10_000).unwrap();
	assert!((long - 6.75).abs() < 0.0000001);
}

#[test]
fn test_reasoning_off_floors_to_each_family_lowest_level() {
	// GPT-6 rejects "none" (400: supported values are low..max).
	for model in [
		"gpt-6.3-astra",
		"gpt-6.2-astra",
		"gpt-6.2-sol",
		"gpt-6-astra",
		"gpt-6.1-sol",
		"gpt-6-luna",
	] {
		assert_eq!(reasoning_effort(model, Some(ReasoningEffort::None)), Some("low"));
	}
	assert_eq!(
		reasoning_effort("gpt-5.6-sol", Some(ReasoningEffort::None)),
		Some("none")
	);
	assert_eq!(reasoning_effort("o3", Some(ReasoningEffort::None)), Some("low"));
}

#[test]
fn test_unset_reasoning_effort_uses_model_default() {
	for model in ["gpt-5.1", "gpt-5.5-pro", "gpt-5.6-sol", "gpt-6-astra", "o3"] {
		assert_eq!(reasoning_effort(model, None), None, "{model}");
	}
}

#[test]
fn test_reasoning_effort_snaps_to_each_model_supported_levels() {
	use ReasoningEffort::{High, Low, Max, Medium, None as Off, XHigh};
	let levels = |model: &str| [Off, Low, Medium, High, XHigh, Max].map(|effort| reasoning_effort(model, Some(effort)));

	// gpt-5-pro only supports "high".
	for model in ["gpt-5-pro", "gpt-5-pro-2025-10-06"] {
		assert_eq!(levels(model), [Some("high"); 6], "{model}");
	}
	// Pro models from 5.2 support medium, high, xhigh.
	for model in ["gpt-5.2-pro", "gpt-5.4-pro", "gpt-5.5-pro"] {
		assert_eq!(
			levels(model),
			["medium", "medium", "medium", "high", "xhigh", "xhigh"].map(Some),
			"{model}"
		);
	}
	// gpt-5 supports minimal, low, medium, high.
	for model in ["gpt-5", "gpt-5-2025-08-07"] {
		assert_eq!(
			levels(model),
			["minimal", "low", "medium", "high", "high", "high"].map(Some),
			"{model}"
		);
	}
	// gpt-5.1 supports none, low, medium, high.
	for model in ["gpt-5.1", "gpt-5.1-2025-11-13"] {
		assert_eq!(
			levels(model),
			["none", "low", "medium", "high", "high", "high"].map(Some),
			"{model}"
		);
	}
	// Variants keep the general mapping.
	assert_eq!(
		levels("gpt-5.5"),
		["none", "low", "medium", "high", "xhigh", "xhigh"].map(Some)
	);
	assert_eq!(
		levels("gpt-5.6-sol"),
		["none", "low", "medium", "high", "xhigh", "max"].map(Some)
	);
	assert_eq!(
		levels("gpt-6-astra"),
		["low", "low", "medium", "high", "xhigh", "max"].map(Some)
	);
}

#[test]
fn test_gpt_6_models_provider_and_reference_support() {
	let provider = OpenAiProvider::new();
	for (model, input, output, cache_write, cache_read) in [
		("gpt-6.3-astra", 8.00, 40.00, 10.00, 0.40),
		("gpt-6.2-astra", 8.00, 40.00, 10.00, 0.40),
		("gpt-6.2-sol", 2.00, 10.00, 2.50, 0.10),
		("gpt-6.1-sol", 2.00, 10.00, 2.50, 0.10),
		("gpt-6-sol", 2.00, 10.00, 2.50, 0.20),
		("gpt-6-luna", 0.10, 0.50, 0.125, 0.01),
	] {
		assert!(provider.supports_model(model));
		assert!(provider.supports_vision(model));
		assert!(provider.supports_caching(model));
		assert!(provider.supports_structured_output(model));
		assert_eq!(provider.get_max_input_tokens(model), 922_000);
		assert!(is_gpt_5_6_or_later(model));

		// Check both public reference facades, including aggregator model IDs.
		let proxy_model = format!("openai/{model}");
		for pricing in [
			provider.get_model_pricing(model).unwrap(),
			crate::llm::reference_pricing::get_reference_pricing(&proxy_model).unwrap(),
		] {
			assert_eq!(pricing.input_price_per_1m, input, "{model}");
			assert_eq!(pricing.output_price_per_1m, output, "{model}");
			assert_eq!(pricing.cache_write_price_per_1m, cache_write, "{model}");
			assert_eq!(pricing.cache_read_price_per_1m, cache_read, "{model}");
		}
		let caps = crate::llm::reference_capabilities::get_reference_capabilities(&proxy_model).unwrap();
		assert!(caps.vision && caps.structured_output && !caps.video);
		assert_eq!(caps.max_input_tokens, 922_000);
	}
}

#[test]
fn test_gpt_6_1_terra_provider_and_reference_support() {
	let provider = OpenAiProvider::new();
	let model = "gpt-6.1-terra";
	// https://developers.openai.com/api/docs/models/gpt-6.1-terra
	assert!(provider.supports_model(model));
	assert!(provider.supports_vision(model));
	assert!(provider.supports_caching(model));
	assert!(provider.supports_structured_output(model));
	assert_eq!(provider.get_max_input_tokens(model), 922_000);

	let proxy_model = format!("openai/{model}");
	for pricing in [
		provider.get_model_pricing(model).unwrap(),
		crate::llm::reference_pricing::get_reference_pricing(&proxy_model).unwrap(),
	] {
		assert_eq!(pricing.input_price_per_1m, 1.00);
		assert_eq!(pricing.output_price_per_1m, 5.00);
		assert_eq!(pricing.cache_write_price_per_1m, 1.25);
		assert_eq!(pricing.cache_read_price_per_1m, 0.05);
	}
	let caps = crate::llm::reference_capabilities::get_reference_capabilities(&proxy_model).unwrap();
	assert!(caps.vision && caps.structured_output && !caps.video);
	assert_eq!(caps.max_input_tokens, 922_000);
}

/// Terra accepts "none" (its model page lists none..max), unlike the rest of
/// the GPT-6 family, which rejects "none" with a 400.
#[test]
fn test_gpt_6_1_terra_reasoning_effort_supports_none() {
	use ReasoningEffort::{High, Low, Max, Medium, None as Off, XHigh};
	let levels = |model: &str| [Off, Low, Medium, High, XHigh, Max].map(|effort| reasoning_effort(model, Some(effort)));
	assert_eq!(
		levels("gpt-6.1-terra"),
		["none", "low", "medium", "high", "xhigh", "max"].map(Some)
	);
	// The rest of the family still floors "none" to "low".
	assert_eq!(reasoning_effort("gpt-6.1-sol", Some(Off)), Some("low"));
}

#[test]
fn test_gpt_6_long_context_boundary_includes_cache_tokens() {
	for (model, standard_cost, long_cost) in [
		("gpt-6.3-astra", 2.3008, 4.4096008),
		("gpt-6.2-astra", 2.3008, 4.4096008),
		("gpt-6.2-sol", 0.5752, 1.1024002),
		("gpt-6.1-sol", 0.5752, 1.1024002),
		("gpt-6-sol", 0.5794, 1.1108004),
		("gpt-6-luna", 0.02897, 0.05554002),
	] {
		// Exactly 272K total input stays at standard rates, including cache writes/reads.
		let standard = calculate_cost_with_cache(model, 200_000, 30_000, 42_000, 9_600).unwrap();
		assert!((standard - standard_cost).abs() < 1e-9, "{model}");

		// One more cache-read token switches the full request to long-context rates.
		let long = calculate_cost_with_cache(model, 200_000, 30_000, 42_001, 9_600).unwrap();
		assert!((long - long_cost).abs() < 1e-9, "{model}");
	}
}

#[test]
fn test_gpt_5_6_usage_deserializes_cache_writes() {
	let usage: ResponseUsage = serde_json::from_value(serde_json::json!({
		"input_tokens": 3_000,
		"output_tokens": 500,
		"total_tokens": 3_500,
		"input_tokens_details": {
			"cached_tokens": 1_000,
			"cache_write_tokens": 500
		}
	}))
	.unwrap();

	let details = usage.input_tokens_details.unwrap();
	assert_eq!(details.cached_tokens, 1_000);
	assert_eq!(details.cache_write_tokens, 500);
	assert!(details.cache_write_tokens_details.is_none());
}

#[test]
fn test_gpt_5_5_cyber_does_not_fall_through_to_gpt_5_5() {
	let provider = OpenAiProvider::new();
	assert!(provider.supports_model("gpt-5.5-cyber"));
	for pricing in [
		provider.get_model_pricing("gpt-5.5-cyber").unwrap(),
		crate::llm::reference_pricing::get_reference_pricing("openai/gpt-5.5-cyber").unwrap(),
	] {
		assert_eq!(pricing.input_price_per_1m, 12.50);
		assert_eq!(pricing.output_price_per_1m, 75.00);
		assert_eq!(pricing.cache_write_price_per_1m, 12.50);
		assert_eq!(pricing.cache_read_price_per_1m, 1.25);
	}
}

#[test]
fn test_gpt_realtime_2_family() {
	let provider = OpenAiProvider::new();
	for pricing in [
		provider.get_model_pricing("gpt-realtime-2").unwrap(),
		crate::llm::reference_pricing::get_reference_pricing("openai/gpt-realtime-2").unwrap(),
	] {
		assert_eq!(pricing.input_price_per_1m, 4.00);
		assert_eq!(pricing.output_price_per_1m, 24.00);
		assert_eq!(pricing.cache_read_price_per_1m, 0.40);
	}
	// The gpt-realtime-2 row must not shadow the cheaper 2.1-mini row.
	let mini = provider.get_model_pricing("gpt-realtime-2.1-mini").unwrap();
	assert_eq!(mini.input_price_per_1m, 0.60);

	for model in ["gpt-realtime-2", "gpt-realtime-2.1", "gpt-realtime-2.1-mini"] {
		assert_eq!(provider.get_max_input_tokens(model), 128_000, "{model}");
		let caps = crate::llm::reference_capabilities::get_reference_capabilities(model).unwrap();
		assert!(caps.vision, "{model}");
		assert_eq!(caps.max_input_tokens, 128_000, "{model}");
	}
	assert_eq!(provider.get_max_input_tokens("gpt-realtime-1.5"), 32_000);
}

#[test]
fn tool_images_use_responses_output_blocks_in_replay_and_continuation() {
	for text in ["caption", ""] {
		let message = shared::tests::tool_image_message(text);
		for previous_id in [None, Some("resp_previous")] {
			let input = messages_to_input(std::slice::from_ref(&message), previous_id, false, None, None).unwrap();
			assert_eq!(input.len(), 1);
			assert_eq!(input[0]["type"], "function_call_output");
			assert_eq!(input[0]["call_id"], "call_image");
			assert_eq!(input[0]["output"][1]["type"], "input_image");
			assert_eq!(input[0]["output"][1]["image_url"], "data:image/png;base64,aW1hZ2U=");
			assert_eq!(input[0]["output"][2]["image_url"], "https://example.com/screenshot.jpg");
		}
	}
}

#[test]
fn cached_video_only_tool_results_do_not_emit_video_blocks() {
	use crate::llm::types::{SourceType, VideoAttachment};

	let message = Message::tool("body", "call_text", "view")
		.with_cache_marker()
		.with_videos(vec![VideoAttachment {
			data: VideoData::Url("https://example.com/clip.mp4".to_owned()),
			media_type: "video/mp4".to_owned(),
			source_type: SourceType::Url,
			dimensions: None,
			size_bytes: None,
			duration_secs: None,
		}]);
	let input = messages_to_input(&[message], None, true, None, None).unwrap();
	assert_eq!(
		input[0]["output"],
		serde_json::json!([{"type": "input_text", "text": "body", "prompt_cache_breakpoint": {"mode": "explicit"}}])
	);
}

#[test]
fn cache_lifetime_is_the_documented_minimum_from_gpt_5_6_on() {
	let provider = OpenAiProvider::new();
	let minimum = Some(std::time::Duration::from_secs(1800));
	assert_eq!(provider.cache_lifetime("gpt-6-luna", false), minimum);
	assert_eq!(provider.cache_lifetime("gpt-5.6-sol", true), minimum);
	assert_eq!(provider.cache_lifetime("gpt-5.1", false), None);
}

#[test]
fn gpt_5_6_sol_uses_standard_rates_after_promotion() {
	// 100K input at $5.00 + 10K output at $30.00 per 1M
	let cost = calculate_cost("gpt-5.6-sol", 100_000, 10_000).unwrap();
	assert!((cost - 0.8).abs() < 0.0000001);
}

#[test]
fn vertical_models_resolve_their_own_row_before_the_base_family() {
	let position = |name: &str| PRICING.iter().position(|row| row.0 == name).unwrap();
	for (vertical, base) in [
		("gpt-6.2-astra-law", "gpt-6.2-astra"),
		("gpt-6.2-astra-healthcare", "gpt-6.2-astra"),
		("gpt-6.2-sol-healthcare", "gpt-6.2-sol"),
		("gpt-6.1-sol-healthcare", "gpt-6.1-sol"),
		("gpt-6-astra-law", "gpt-6-astra"),
		("gpt-6-astra-healthcare", "gpt-6-astra"),
	] {
		assert!(position(vertical) < position(base), "{vertical} must precede {base}");
	}

	let provider = OpenAiProvider::new();
	let cases = [
		("gpt-6.2-cyber", 40.00, 200.00, 50.00, 2.00),
		("gpt-6-cyber", 20.00, 100.00, 25.00, 2.00),
		("gpt-6-rosalind", 10.00, 50.00, 12.50, 1.00),
		("gpt-6.2-astra-law", 8.00, 40.00, 10.00, 0.40),
		("gpt-6-astra-law", 10.00, 50.00, 10.00, 1.00),
		("gpt-6.2-astra-healthcare", 8.00, 40.00, 10.00, 0.40),
		("gpt-6.2-sol-healthcare", 2.00, 10.00, 2.50, 0.10),
		("gpt-6-astra-healthcare", 10.00, 50.00, 10.00, 1.00),
		("gpt-6.1-sol-healthcare", 2.00, 10.00, 2.00, 0.10),
	];
	for (model, input, output, cache_write, cache_read) in cases {
		let pricing = provider.get_model_pricing(model).unwrap();
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
		assert_eq!(pricing.cache_write_price_per_1m, cache_write, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, cache_read, "{model}");
		assert!(provider.supports_model(model), "{model}");
		assert_eq!(provider.get_max_input_tokens(model), 922_000, "{model}");
	}
}

#[test]
fn gpt_6_2_cyber_is_text_only_and_has_a_long_context_tier() {
	let provider = OpenAiProvider::new();
	assert!(!provider.supports_vision("gpt-6.2-cyber"));
	assert!(provider.supports_vision("gpt-6-cyber"));
	// 300K input at $80 + 10K output at $300 per 1M, above the 272K threshold
	let long = calculate_cost("gpt-6.2-cyber", 300_000, 10_000).unwrap();
	assert!((long - 27.0).abs() < 0.0000001);
}

#[test]
fn gpt_6_cyber_long_context_doubles_input_and_raises_output_by_half() {
	// 300K input at $40 + 10K output at $150 per 1M, above the 272K threshold
	let long = calculate_cost("gpt-6-cyber", 300_000, 10_000).unwrap();
	assert!((long - 13.5).abs() < 0.0000001);
	// 100K input at $20 + 10K output at $100 per 1M
	let short = calculate_cost("gpt-6-cyber", 100_000, 10_000).unwrap();
	assert!((short - 3.0).abs() < 0.0000001);
}

#[test]
fn shut_down_models_do_not_fall_through_to_a_shorter_row() {
	let provider = OpenAiProvider::new();
	for model in [
		"gpt-4.1-nano",
		"gpt-4.1-nano-2025-04-14",
		"o3-mini",
		"gpt-5.1-codex-mini",
		"gpt-5-chat-latest",
		"gpt-4o-2024-05-13",
	] {
		assert!(!provider.supports_model(model), "{model}");
		assert!(provider.get_model_pricing(model).is_none(), "{model}");
	}
	for model in ["gpt-4.1", "o3", "gpt-5.1", "chat-latest", "gpt-4o"] {
		assert!(provider.supports_model(model), "{model}");
	}
}

#[tokio::test]
#[serial]
async fn count_input_tokens_posts_the_text_to_input_tokens() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(
		200,
		r#"{"object":"response.input_tokens","input_tokens":11}"#.to_string(),
	)]);
	let _env = crate::test_support::env::EnvGuard::new()
		.set(OPENAI_API_URL_ENV, format!("{}/v1/responses", mock.base_url()))
		.set(OPENAI_API_KEY_ENV, "mock-key")
		.remove(OPENAI_OAUTH_ACCESS_TOKEN_ENV)
		.remove(OPENAI_OAUTH_ACCOUNT_ID_ENV);

	let count = OpenAiProvider::new()
		.count_input_tokens("gpt-4o", "hello there")
		.await
		.expect("mock count");

	assert_eq!(count, 11);
	let requests = mock.requests();
	assert_eq!(requests[0].path, "/v1/responses/input_tokens");
	let body: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(body, serde_json::json!({"model": "gpt-4o", "input": "hello there"}));
}

#[tokio::test]
async fn count_input_tokens_defaults_to_an_error_without_a_counting_endpoint() {
	let error = crate::llm::providers::deepseek::DeepSeekProvider::new()
		.count_input_tokens("deepseek-v4-flash", "hello")
		.await
		.expect_err("no counting endpoint");

	assert!(error.to_string().contains("has no token counting endpoint"), "{error}");
}
