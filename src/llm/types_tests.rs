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

#[test]
fn test_per_call_api_key_is_cloned_and_debug_redacted() {
	let params = ChatCompletionParams::new(&[], "model", 10).with_api_key("private-request-key".to_owned());
	let cloned = params.clone();
	assert_eq!(cloned.api_key.as_ref().unwrap().as_str(), "private-request-key");
	for debug in [
		format!("{params:?}"),
		format!("{cloned:#?}"),
		format!("{:?}", params.api_key),
	] {
		assert!(debug.contains("[REDACTED]"));
		assert!(!debug.contains("private-request-key"));
	}
	assert!(ChatCompletionParams::new(&[], "model", 10).api_key.is_none());
}

#[test]
fn test_message_constructors() {
	let user_msg = Message::user("Hello");
	assert_eq!(user_msg.role, "user");
	assert_eq!(user_msg.content, "Hello");
	assert!(!user_msg.cached);
	assert!(user_msg.tool_call_id.is_none());
	assert!(user_msg.images.is_none());

	let assistant_msg = Message::assistant("Hi there");
	assert_eq!(assistant_msg.role, "assistant");
	assert_eq!(assistant_msg.content, "Hi there");

	let system_msg = Message::system("You are helpful");
	assert_eq!(system_msg.role, "system");
	assert_eq!(system_msg.content, "You are helpful");

	let tool_msg = Message::tool("Result", "call_123", "test_tool");
	assert_eq!(tool_msg.role, "tool");
	assert_eq!(tool_msg.content, "Result");
	assert_eq!(tool_msg.tool_call_id, Some("call_123".to_string()));
	assert_eq!(tool_msg.name, Some("test_tool".to_string()));
}

#[test]
fn test_message_with_cache_marker() {
	let msg = Message::user("Test").with_cache_marker();
	assert!(msg.cached);
}

#[test]
fn test_chat_completion_params() {
	let messages = vec![Message::user("Hello")];
	let params = ChatCompletionParams::new(&messages, "openai:gpt-4o", 1000);

	assert_eq!(params.model, "openai:gpt-4o");
	assert_eq!(params.max_tokens, 1000);
	assert_eq!(params.max_retries, 3); // Default
	assert!(params.cancellation_token.is_none());
	assert!(params.tools.is_none()); // Default

	let params_with_retries = params.with_max_retries(5);
	assert_eq!(params_with_retries.max_retries, 5);

	// Test with tools
	let tools = vec![FunctionDefinition {
		name: "test_function".to_string(),
		description: "A test function".to_string(),
		parameters: serde_json::json!({"type": "object", "properties": {}}),
		cache_control: None,
		freeform: None,
	}];
	let params_with_tools = params_with_retries.with_tools(tools.clone());
	assert!(params_with_tools.tools.is_some());
	assert_eq!(params_with_tools.tools.unwrap().len(), 1);
}

#[test]
fn test_octohub_transport_defaults_to_http() {
	let params = ChatCompletionParams::new(&[], "auto", 100);
	assert_eq!(OctoHubTransport::default(), OctoHubTransport::Http);
	assert_eq!(params.octohub_transport, crate::OctoHubTransport::Http);
	assert_eq!(params.chatgpt_transport, ChatGptTransport::Http);
	assert_eq!(
		params
			.with_octohub_transport(crate::llm::OctoHubTransport::Http)
			.octohub_transport,
		OctoHubTransport::Http
	);
}

#[cfg(feature = "websockets")]
#[test]
fn test_octohub_transport_selection_is_independent_of_chatgpt() {
	let params = ChatCompletionParams::new(&[], "auto", 100)
		.with_prompt_cache_key("session")
		.with_octohub_transport(OctoHubTransport::WebSocket);
	assert_eq!(params.octohub_transport, OctoHubTransport::WebSocket);
	assert_eq!(params.chatgpt_transport, ChatGptTransport::Http);

	let params = params.clone().with_chatgpt_transport(ChatGptTransport::WebSocket);
	assert_eq!(params.octohub_transport, OctoHubTransport::WebSocket);
	assert_eq!(params.chatgpt_transport, ChatGptTransport::WebSocket);

	let params = params.with_octohub_transport(OctoHubTransport::Http);
	assert_eq!(params.octohub_transport, OctoHubTransport::Http);
	assert_eq!(params.chatgpt_transport, ChatGptTransport::WebSocket);
	assert_eq!(params.prompt_cache_key.as_deref(), Some("session"));
}

#[test]
fn test_token_usage() {
	let usage = TokenUsage {
		input_tokens: 100,
		cache_read_tokens: 50,
		cache_write_tokens: 25,
		output_tokens: 50,
		reasoning_tokens: 30,
		total_tokens: 255, // 100 + 50 + 25 + 50 + 30 (if provider includes reasoning)
		cost: Some(0.01),
		request_time_ms: Some(1500),
	};

	assert_eq!(usage.input_tokens, 100);
	assert_eq!(usage.cache_read_tokens, 50);
	assert_eq!(usage.cache_write_tokens, 25);
	assert_eq!(usage.output_tokens, 50);
	assert_eq!(usage.reasoning_tokens, 30);
	assert_eq!(usage.total_tokens, 255);
	assert_eq!(usage.cost, Some(0.01));
	assert_eq!(usage.request_time_ms, Some(1500));
}

#[test]
fn test_provider_exchange() {
	let request = serde_json::json!({"model": "test", "messages": []});
	let response = serde_json::json!({"choices": []});
	let usage = TokenUsage {
		input_tokens: 10,
		cache_read_tokens: 5,
		cache_write_tokens: 0,
		output_tokens: 5,
		reasoning_tokens: 3,
		total_tokens: 23,
		cost: None,
		request_time_ms: None,
	};

	let exchange = ProviderExchange::new(request.clone(), response.clone(), Some(usage.clone()), "test_provider");

	assert_eq!(exchange.request, request);
	assert_eq!(exchange.response, response);
	assert_eq!(exchange.provider, "test_provider");
	assert!(exchange.usage.is_some());
	assert!(exchange.timestamp > 0);
}

#[test]
fn test_tool_call() {
	let tool_call = ToolCall {
		id: "call_123".to_string(),
		name: "test_function".to_string(),
		arguments: serde_json::json!({"param": "value"}),
	};

	assert_eq!(tool_call.id, "call_123");
	assert_eq!(tool_call.name, "test_function");
	assert_eq!(tool_call.arguments["param"], "value");
}

#[test]
fn test_function_definition() {
	let func_def = FunctionDefinition {
		name: "test_function".to_string(),
		description: "A test function for demonstration".to_string(),
		parameters: serde_json::json!({
			"type": "object",
			"properties": {
				"param1": {"type": "string", "description": "First parameter"}
			},
			"required": ["param1"]
		}),
		cache_control: None,
		freeform: None,
	};

	assert_eq!(func_def.name, "test_function");
	assert_eq!(func_def.description, "A test function for demonstration");
	assert_eq!(func_def.parameters["type"], "object");
	assert!(func_def.parameters["properties"]["param1"].is_object());
	assert!(func_def.cache_control.is_none());
	let serialized = serde_json::to_value(&func_def).unwrap();
	assert!(serialized.get("freeform").is_none());
	let restored: FunctionDefinition = serde_json::from_value(serialized).unwrap();
	assert!(restored.freeform.is_none());

	// Test with cache control
	let func_def_with_cache = FunctionDefinition {
		name: "cached_function".to_string(),
		description: "A cached function".to_string(),
		parameters: serde_json::json!({"type": "object"}),
		cache_control: Some(serde_json::json!({
			"type": "ephemeral",
			"ttl": "5m"
		})),
		freeform: None,
	};

	assert!(func_def_with_cache.cache_control.is_some());
	assert_eq!(func_def_with_cache.cache_control.unwrap()["type"], "ephemeral");
}

#[test]
fn test_image_attachment() {
	let attachment = ImageAttachment {
		data: ImageData::Base64("base64data".to_string()),
		media_type: "image/png".to_string(),
		source_type: SourceType::File(std::path::PathBuf::from("/path/to/image.png")),
		dimensions: Some((800, 600)),
		size_bytes: Some(1024),
	};

	match &attachment.data {
		ImageData::Base64(data) => assert_eq!(data, "base64data"),
		_ => panic!("Expected Base64 data"),
	}

	assert_eq!(attachment.media_type, "image/png");
	assert_eq!(attachment.dimensions, Some((800, 600)));
	assert_eq!(attachment.size_bytes, Some(1024));

	match &attachment.source_type {
		SourceType::File(path) => {
			assert_eq!(path, &std::path::PathBuf::from("/path/to/image.png"))
		}
		_ => panic!("Expected File source type"),
	}
}

#[test]
fn test_thinking_block() {
	let thinking = ThinkingBlock::new("Let me solve this step by step...");
	assert_eq!(thinking.content, "Let me solve this step by step...");
	assert_eq!(thinking.tokens, 0);

	let thinking_with_tokens = ThinkingBlock::with_tokens("Reasoning...", 42);
	assert_eq!(thinking_with_tokens.content, "Reasoning...");
	assert_eq!(thinking_with_tokens.tokens, 42);
}

#[test]
fn test_message_with_thinking() {
	let thinking = ThinkingBlock::with_tokens("Let me solve this step by step...", 50);
	let msg = Message::assistant("The answer is 42.").with_thinking(thinking);

	assert!(msg.thinking.is_some());
	assert_eq!(
		msg.thinking.as_ref().unwrap().content,
		"Let me solve this step by step..."
	);
	assert_eq!(msg.thinking.as_ref().unwrap().tokens, 50);
	assert_eq!(msg.content, "The answer is 42.");
}

#[test]
fn test_message_builder_with_thinking() {
	let thinking = ThinkingBlock::new("First, I'll analyze the problem...");
	let msg = Message::builder()
		.role("assistant")
		.content("The answer is 42.")
		.thinking(thinking)
		.build()
		.unwrap();

	assert!(msg.thinking.is_some());
	assert_eq!(msg.thinking.unwrap().content, "First, I'll analyze the problem...");
}

#[test]
fn reasoning_effort_none_round_trips_through_serde() {
	let effort: ReasoningEffort = serde_json::from_str("\"none\"").unwrap();
	assert_eq!(effort, ReasoningEffort::None);
	assert_eq!(serde_json::to_string(&ReasoningEffort::None).unwrap(), "\"none\"");
}

#[test]
fn tool_result_status_round_trips_and_is_absent_unless_set() {
	for (status, wire) in [
		(ToolResultStatus::Running, "\"running\""),
		(ToolResultStatus::Completed, "\"completed\""),
		(ToolResultStatus::Failed, "\"failed\""),
	] {
		assert_eq!(serde_json::to_string(&status).unwrap(), wire);
		assert_eq!(serde_json::from_str::<ToolResultStatus>(wire).unwrap(), status);
		let message = Message::tool("partial", "toolu_01", "run_tests").with_tool_result_status(status);
		let sent = serde_json::to_string(&message).unwrap();
		assert!(sent.contains(&format!("\"tool_result_status\":{wire}")), "{sent}");
		let restored: Message = serde_json::from_str(&sent).unwrap();
		assert_eq!(restored.tool_result_status, Some(status));
	}
	assert!(serde_json::from_str::<ToolResultStatus>("\"done\"").is_err());

	// Set through the builder too, the way a caller assembles its messages.
	let built = Message::builder()
		.role("tool")
		.content("partial")
		.tool_call_id("toolu_01")
		.name("run_tests")
		.tool_result_status(ToolResultStatus::Running)
		.build()
		.unwrap();
	assert_eq!(built.tool_result_status, Some(ToolResultStatus::Running));

	// Unset, the field stays off the wire: a final result, as before.
	let built_plain = Message::builder()
		.role("tool")
		.content("done")
		.tool_call_id("toolu_01")
		.name("run_tests")
		.build()
		.unwrap();
	for plain in [
		Message::tool("done", "toolu_01", "run_tests"),
		Message::user("hi"),
		built_plain,
	] {
		assert_eq!(plain.tool_result_status, None);
		assert!(!serde_json::to_string(&plain).unwrap().contains("tool_result_status"));
	}
	// A message stored before the field existed still loads, as a final result.
	let stored: Message = serde_json::from_str(
		r#"{"role":"tool","content":"done","timestamp":7,"tool_call_id":"toolu_01","name":"run_tests"}"#,
	)
	.unwrap();
	assert_eq!(stored.tool_result_status, None);
}

#[test]
fn the_wait_tool_is_offered_only_when_set() {
	let params = ChatCompletionParams::new(&[], "model", 10);
	assert!(params.wait_tool.is_none());
	let params = params.with_wait_tool(WaitTool {
		max_wait_seconds: Some(600),
	});
	assert_eq!(
		params.wait_tool,
		Some(WaitTool {
			max_wait_seconds: Some(600)
		})
	);
}
