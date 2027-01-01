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
use crate::llm::types::FunctionDefinition;
use crate::test_support::env::EnvGuard;

#[test]
fn tool_choice_is_explicitly_mapped() {
	assert_eq!(
		openai_tool_choice_value(Some(&ToolChoice::Required)),
		serde_json::json!("required")
	);
	assert_eq!(
		openai_tool_choice_value(Some(&ToolChoice::Function("emit".to_string()))),
		serde_json::json!({"type": "function", "function": {"name": "emit"}})
	);
	assert_eq!(openai_tool_choice_value(None), serde_json::json!("auto"));
}

#[test]
fn test_gemini_thought_signature_round_trip() {
	// Response side: extra_content survives deserialization
	let call: OpenAiCompatToolCall = serde_json::from_value(serde_json::json!({
		"id": "call_1",
		"type": "function",
		"function": {"name": "search", "arguments": "{}"},
		"extra_content": {"google": {"thought_signature": "sig123"}}
	}))
	.unwrap();
	assert!(call.extra_content.is_some());

	// Replay side: meta.extra_content is emitted back on the tool call
	let tool_calls_json = serde_json::to_value(vec![crate::llm::tool_calls::GenericToolCall {
		id: "call_1".to_string(),
		name: "search".to_string(),
		arguments: serde_json::json!({}),
		meta: serde_json::json!({
			"extra_content": {"google": {"thought_signature": "sig123"}}
		})
		.as_object()
		.cloned(),
	}])
	.unwrap();

	let msg = Message {
		role: "assistant".to_string(),
		content: String::new(),
		timestamp: 0,
		cached: false,
		cache_ttl: None,
		tool_call_id: None,
		name: None,
		tool_result_status: None,
		tool_calls: Some(tool_calls_json),
		provider_items: None,
		images: None,
		videos: None,
		thinking: None,
		id: None,
	};
	let converted = convert_messages(std::slice::from_ref(&msg), "local", "test-model", None);
	let json = serde_json::to_value(&converted[0]).unwrap();
	assert_eq!(
		json["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
		"sig123"
	);

	// Tool calls without meta must not gain an extra_content field
	let plain = serde_json::to_value(vec![crate::llm::tool_calls::GenericToolCall {
		id: "call_2".to_string(),
		name: "search".to_string(),
		arguments: serde_json::json!({}),
		meta: None,
	}])
	.unwrap();
	let msg_plain = Message {
		tool_calls: Some(plain),
		..msg
	};
	let converted = convert_messages(std::slice::from_ref(&msg_plain), "local", "test-model", None);
	let json = serde_json::to_value(&converted[0]).unwrap();
	assert!(json["tool_calls"][0].get("extra_content").is_none());
}

#[test]
fn test_ollama_reasoning_is_stored_and_replayed() {
	let response_message: OpenAiCompatResponseMessage = serde_json::from_value(serde_json::json!({
		"content": "I need the repository state.",
		"reasoning": "The first step is to inspect git status.",
		"tool_calls": [{
			"id": "call_1",
			"type": "function",
			"function": {"name": "git_status", "arguments": "{}"}
		}]
	}))
	.unwrap();

	let thinking = extract_thinking(&response_message).expect("reasoning must be stored");
	assert_eq!(thinking.content, "The first step is to inspect git status.");

	let tool_calls = serde_json::to_value(vec![crate::llm::tool_calls::GenericToolCall {
		id: "call_1".to_string(),
		name: "git_status".to_string(),
		arguments: serde_json::json!({}),
		meta: None,
	}])
	.unwrap();
	let history = Message {
		role: "assistant".to_string(),
		content: "I need the repository state.".to_string(),
		timestamp: 0,
		cached: false,
		cache_ttl: None,
		tool_call_id: None,
		name: None,
		tool_result_status: None,
		tool_calls: Some(tool_calls),
		provider_items: None,
		images: None,
		videos: None,
		thinking: Some(thinking),
		id: None,
	};

	let converted = convert_messages(&[history], "ollama", "glm-5.2", None);
	let json = serde_json::to_value(&converted[0]).unwrap();
	assert_eq!(
		json.get("reasoning").and_then(serde_json::Value::as_str),
		Some("The first step is to inspect git status.")
	);
}

#[test]
fn test_ollama_reasoning_replays_only_on_last_assistant() {
	let assistant = |text: &str| Message {
		role: "assistant".to_string(),
		content: text.to_string(),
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
		thinking: Some(ThinkingBlock {
			content: format!("thinking for {text}"),
			tokens: 4,
		}),
		id: None,
	};
	let messages = [assistant("one"), assistant("two")];

	let converted = convert_messages(&messages, "ollama", "glm-5.2", None);
	assert!(converted[0].reasoning.is_none());
	assert_eq!(converted[1].reasoning.as_deref(), Some("thinking for two"));

	// Kimi preserve-thinking models keep reasoning on every assistant turn.
	let converted = convert_messages(&messages, "ollama", "kimi-k2.7-code", None);
	assert_eq!(converted[0].reasoning.as_deref(), Some("thinking for one"));
	assert_eq!(converted[1].reasoning.as_deref(), Some("thinking for two"));
}

#[test]
fn test_openai_compat_reasoning_field_variants_are_stored() {
	for (field, value) in [
		("reasoning_content", "reasoning-content trace"),
		("reasoning", "reasoning trace"),
		("thinking", "native Ollama trace"),
	] {
		let mut json = serde_json::json!({"content": "answer"});
		json[field] = serde_json::json!(value);
		let message: OpenAiCompatResponseMessage = serde_json::from_value(json).unwrap();
		assert_eq!(
			extract_thinking(&message).map(|thinking| thinking.content),
			Some(value.to_string())
		);
	}
}

/// Model Studio ignores historical `reasoning_content` for DeepSeek (its
/// `preserve_thinking` mechanism covers only Qwen/Kimi), so no assistant turn
/// carries reasoning fields on the Alibaba route.
#[test]
fn test_alibaba_deepseek_sends_no_reasoning_fields() {
	let assistant = |text: &str| {
		Message::assistant(text).with_thinking(ThinkingBlock {
			content: format!("thinking for {text}"),
			tokens: 4,
		})
	};
	let messages = [assistant("one"), assistant("two")];

	let converted = convert_messages(&messages, "alibaba", "deepseek-v4-flash-0731", None);
	assert!(converted
		.iter()
		.all(|message| message.reasoning.is_none() && message.reasoning_content.is_none()));
}

/// Model Studio's GLM models keep earlier turns' reasoning by default
/// (`clear_thinking` = false) and need it back complete and in order, so every
/// assistant turn, with or without tool calls, replays it as `reasoning_content`.
#[test]
fn test_alibaba_glm_replays_every_reasoning_turn_as_reasoning_content() {
	let thinking = |text: &str| ThinkingBlock {
		content: format!("thinking for {text}"),
		tokens: 4,
	};
	let call = crate::llm::tool_calls::GenericToolCall {
		id: "call_1".to_string(),
		name: "view".to_string(),
		arguments: serde_json::json!({"path": "src/lib.rs"}),
		meta: None,
	};
	let mut tool_turn = Message::assistant("").with_thinking(thinking("plan"));
	tool_turn.tool_calls = Some(serde_json::to_value([call]).unwrap());
	let messages = [
		Message::user("fix the bug"),
		tool_turn,
		Message::tool("fn main() {}", "call_1", "view"),
		Message::assistant("done").with_thinking(thinking("answer")),
	];

	let converted = convert_messages(&messages, "alibaba", "glm-5.3", None);
	let json: Vec<serde_json::Value> = converted
		.iter()
		.map(|message| serde_json::to_value(message).unwrap())
		.collect();
	let replayed: Vec<Option<&str>> = json
		.iter()
		.map(|message| message.get("reasoning_content").and_then(serde_json::Value::as_str))
		.collect();
	assert_eq!(
		replayed,
		[None, Some("thinking for plan"), None, Some("thinking for answer")]
	);
	assert!(json.iter().all(|message| message.get("reasoning").is_none()));

	// The field is Model Studio's: the same GLM model on Ollama keeps Ollama's rule.
	let converted = convert_messages(&messages, "ollama", "glm-5.3", None);
	assert!(converted.iter().all(|message| message.reasoning_content.is_none()));
}

#[test]
fn test_alibaba_deepseek_uses_json_object_guidance_not_json_schema() {
	let schema = serde_json::json!({
		"type": "object",
		"properties": {"answer": {"type": "integer"}},
		"required": ["answer"]
	});
	let response_format = crate::llm::types::StructuredOutputRequest::json_schema(schema.clone());
	let mut request_body = serde_json::json!({
		"messages": [{"role": "user", "content": "answer"}]
	});

	apply_response_format(&mut request_body, "alibaba", "deepseek-v4-flash-0731", &response_format);

	assert_eq!(
		request_body["response_format"],
		serde_json::json!({"type": "json_object"})
	);
	assert!(request_body["response_format"].get("json_schema").is_none());
	let guidance = request_body["messages"]
		.as_array()
		.and_then(|messages| messages.last())
		.and_then(|message| message["content"].as_str())
		.expect("schema guidance message");
	assert!(guidance.contains("JSON schema"));
	assert!(guidance.contains(&schema.to_string()));
}

/// Model Studio rejects json_object requests unless the word "JSON" appears
/// in the messages, so the Alibaba route injects a guidance line.
#[test]
fn test_alibaba_json_mode_injects_json_keyword() {
	let response_format = crate::llm::types::StructuredOutputRequest::json();
	let mut request_body = serde_json::json!({
		"messages": [{"role": "user", "content": "answer"}]
	});

	apply_response_format(&mut request_body, "alibaba", "qwen3.8-flash", &response_format);

	assert_eq!(
		request_body["response_format"],
		serde_json::json!({"type": "json_object"})
	);
	let guidance = request_body["messages"]
		.as_array()
		.and_then(|messages| messages.last())
		.and_then(|message| message["content"].as_str())
		.expect("JSON guidance message");
	assert!(guidance.contains("JSON"));

	// Other providers keep the request untouched.
	let mut other_body = serde_json::json!({
		"messages": [{"role": "user", "content": "answer"}]
	});
	apply_response_format(&mut other_body, "groq", "some-model", &response_format);
	assert_eq!(other_body["messages"].as_array().map(Vec::len), Some(1));
}

#[test]
fn test_alibaba_deepseek_reasoning_effort_preserves_supported_values() {
	use crate::llm::types::ReasoningEffort;

	// Model Studio accepts the standard values and performs each model's
	// documented equivalence mapping itself. Preserve caller intent verbatim.
	assert_eq!(
		reasoning_effort_value("alibaba", "deepseek-v4-flash", ReasoningEffort::Low),
		"low"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "deepseek-v4-flash", ReasoningEffort::Medium),
		"medium"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "deepseek-v4-flash", ReasoningEffort::XHigh),
		"xhigh"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "deepseek-v4-pro", ReasoningEffort::Max),
		"max"
	);

	// Snapshot aliases receive the same accepted values; Model Studio owns any
	// snapshot-specific equivalence between them.
	assert_eq!(
		reasoning_effort_value("alibaba", "deepseek-v4-flash-0731", ReasoningEffort::Low),
		"low"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "deepseek-v4-flash-0731", ReasoningEffort::Medium),
		"medium"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "deepseek-v4-flash-0731", ReasoningEffort::XHigh),
		"xhigh"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "deepseek-v4-flash-0731", ReasoningEffort::Max),
		"max"
	);
}

#[test]
fn test_alibaba_glm_reasoning_effort_follows_model_studio_ladder() {
	use crate::llm::types::ReasoningEffort;

	// glm-5.3 accepts only low/high/max; "medium" is an invalid_parameter_error.
	// It has no off level either, so no reasoning floors to low.
	assert_eq!(
		reasoning_effort_value("alibaba", "glm-5.3", ReasoningEffort::None),
		"low"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "glm-5.3", ReasoningEffort::Low),
		"low"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "glm-5.3", ReasoningEffort::Medium),
		"low"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "glm-5.3", ReasoningEffort::High),
		"high"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "glm-5.3", ReasoningEffort::XHigh),
		"high"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "glm-5.3", ReasoningEffort::Max),
		"max"
	);

	// glm-5.4 takes the same three levels.
	for (effort, expected) in [
		(ReasoningEffort::None, "low"),
		(ReasoningEffort::Low, "low"),
		(ReasoningEffort::Medium, "low"),
		(ReasoningEffort::High, "high"),
		(ReasoningEffort::XHigh, "high"),
		(ReasoningEffort::Max, "max"),
	] {
		assert_eq!(reasoning_effort_value("alibaba", "glm-5.4", effort), expected);
	}

	// glm-5.2 accepts the full ladder through max.
	assert_eq!(
		reasoning_effort_value("alibaba", "glm-5.2", ReasoningEffort::Medium),
		"medium"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "glm-5.2", ReasoningEffort::XHigh),
		"xhigh"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "glm-5.2-fast-preview", ReasoningEffort::Max),
		"max"
	);

	// glm-5.1 tops out at xhigh.
	assert_eq!(
		reasoning_effort_value("alibaba", "glm-5.1", ReasoningEffort::XHigh),
		"xhigh"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "glm-5.1", ReasoningEffort::Max),
		"xhigh"
	);

	// Undocumented GLM models and non-GLM models keep the generic ladder.
	assert_eq!(
		reasoning_effort_value("alibaba", "glm-4.7", ReasoningEffort::Max),
		"high"
	);
	assert_eq!(
		reasoning_effort_value("alibaba", "qwen3.8-max", ReasoningEffort::Max),
		"high"
	);
}

/// qwen4-max lists only low, high and xhigh on Model Studio.
#[test]
fn test_alibaba_qwen4_reasoning_effort_uses_listed_levels() {
	use crate::llm::types::ReasoningEffort;
	for (effort, expected) in [
		(ReasoningEffort::Low, "low"),
		(ReasoningEffort::Medium, "low"),
		(ReasoningEffort::High, "high"),
		(ReasoningEffort::XHigh, "xhigh"),
		(ReasoningEffort::Max, "xhigh"),
	] {
		assert_eq!(reasoning_effort_value("alibaba", "qwen4-max", effort), expected);
	}
}

/// Ollama Cloud resolves an unsupported effort name to the model default, which
/// is `max` for glm-5.3 (`/api/show` values `low|high|max`), so the generic
/// ladder must not send `medium` there.
#[test]
fn test_ollama_glm_5_3_reasoning_effort_floors_to_listed_levels() {
	use crate::llm::types::ReasoningEffort;

	for (effort, expected) in [
		(ReasoningEffort::None, "low"),
		(ReasoningEffort::Low, "low"),
		(ReasoningEffort::Medium, "low"),
		(ReasoningEffort::High, "high"),
		(ReasoningEffort::XHigh, "high"),
		(ReasoningEffort::Max, "max"),
	] {
		assert_eq!(reasoning_effort_value("ollama", "glm-5.3:cloud", effort), expected);
	}

	let mut body = serde_json::json!({});
	apply_reasoning_effort(&mut body, "ollama", "glm-5.3", Some(ReasoningEffort::None));
	assert_eq!(body["reasoning_effort"], "low");
}

#[test]
fn test_fireworks_glm_5_2_reasoning_effort_reaches_max_tier() {
	use crate::llm::types::ReasoningEffort;

	// Fireworks collapses low/medium to High and xhigh/max to Max itself.
	let model = "accounts/fireworks/models/glm-5p2";
	assert_eq!(
		reasoning_effort_value("fireworks", model, ReasoningEffort::Medium),
		"medium"
	);
	assert_eq!(
		reasoning_effort_value("fireworks", model, ReasoningEffort::XHigh),
		"xhigh"
	);
	assert_eq!(reasoning_effort_value("fireworks", model, ReasoningEffort::Max), "max");

	// Other Fireworks models keep the generic cap.
	assert_eq!(
		reasoning_effort_value("fireworks", "accounts/fireworks/models/glm-4p7", ReasoningEffort::Max),
		"high"
	);
}

#[test]
fn test_ollama_max_reasoning_effort_is_not_downgraded() {
	assert_eq!(
		reasoning_effort_value("ollama", "qwen3", crate::llm::types::ReasoningEffort::Max),
		"max"
	);
	assert_eq!(
		reasoning_effort_value("nvidia", "nemotron", crate::llm::types::ReasoningEffort::Max),
		"high"
	);
}

#[test]
fn test_opencode_kimi_k3_max_reasoning_effort_is_kept() {
	// OpenCode forwards verbatim to Moonshot: kimi-k3's top tier is "max"
	assert_eq!(
		reasoning_effort_value("opencode-go", "kimi-k3", crate::llm::types::ReasoningEffort::Max),
		"max"
	);
	assert_eq!(
		reasoning_effort_value("opencode-zen", "kimi-k3", crate::llm::types::ReasoningEffort::Max),
		"max"
	);
	// Non-Kimi models through OpenCode keep the generic downgrade
	assert_eq!(
		reasoning_effort_value("opencode-go", "gpt-5.5", crate::llm::types::ReasoningEffort::Max),
		"high"
	);
}

#[test]
fn test_meta_reasoning_effort_xhigh_ceiling() {
	// Muse Spark accepts minimal..xhigh ("none" is a 400): XHigh maps
	// through and Max collapses onto the same xhigh ceiling.
	assert_eq!(
		reasoning_effort_value("meta", "muse-spark-1.3", crate::llm::types::ReasoningEffort::Low),
		"low"
	);
	assert_eq!(
		reasoning_effort_value("meta", "muse-spark-1.3", crate::llm::types::ReasoningEffort::XHigh),
		"xhigh"
	);
	assert_eq!(
		reasoning_effort_value("meta", "muse-spark-1.3", crate::llm::types::ReasoningEffort::Max),
		"xhigh"
	);
}

#[test]
fn test_tinker_reasoning_effort_xhigh_ceiling() {
	// Tinker accepts the full OpenAI ladder including "xhigh" (0.99):
	// XHigh maps through and Max collapses onto the same ceiling.
	assert_eq!(
		reasoning_effort_value(
			"tinker",
			"thinkingmachines/Inkling",
			crate::llm::types::ReasoningEffort::Low
		),
		"low"
	);
	assert_eq!(
		reasoning_effort_value(
			"tinker",
			"thinkingmachines/Inkling",
			crate::llm::types::ReasoningEffort::XHigh
		),
		"xhigh"
	);
	assert_eq!(
		reasoning_effort_value(
			"tinker",
			"thinkingmachines/Inkling",
			crate::llm::types::ReasoningEffort::Max
		),
		"xhigh"
	);
}

#[test]
fn test_reasoning_effort_value_none_maps_to_the_none_level() {
	use crate::llm::types::ReasoningEffort;
	assert_eq!(
		reasoning_effort_value("alibaba", "deepseek-v4-flash-0731", ReasoningEffort::None),
		"none"
	);
	assert_eq!(
		reasoning_effort_value("openrouter", "any", ReasoningEffort::None),
		"none"
	);
}

/// Model Studio's GLM-5.3 and GLM-5.4 reject both `enable_thinking=false` and
/// `reasoning_effort="none"` with a 400, which turned octomind's reasoning-off
/// retry into a fatal error. No reasoning runs it at its lowest level; models
/// with a switch still get `enable_thinking=false`.
#[test]
fn test_alibaba_no_reasoning_uses_the_switch_or_the_lowest_level() {
	use crate::llm::types::ReasoningEffort;

	let body = |model: &str| {
		let mut request_body = serde_json::json!({});
		apply_reasoning_effort(&mut request_body, "alibaba", model, Some(ReasoningEffort::None));
		request_body
	};
	assert_eq!(body("glm-5.4"), serde_json::json!({ "reasoning_effort": "low" }));
	assert_eq!(body("glm-5.3"), serde_json::json!({ "reasoning_effort": "low" }));
	assert_eq!(body("glm-5.2"), serde_json::json!({ "enable_thinking": false }));
	assert_eq!(body("qwen3.7-plus"), serde_json::json!({ "enable_thinking": false }));
}

/// Request fields a requested effort produces on `provider_name`.
fn effort_body(provider_name: &str, model: &str, effort: Effort) -> serde_json::Value {
	let mut request_body = serde_json::json!({});
	apply_reasoning_effort(&mut request_body, provider_name, model, Some(effort));
	request_body
}

/// Asserts the `reasoning_effort` sent for each `(requested, sent)` pair.
fn assert_effort_ladder(provider_name: &str, model: &str, ladder: &[(Effort, &str)]) {
	for (effort, expected) in ladder {
		assert_eq!(
			effort_body(provider_name, model, *effort),
			serde_json::json!({ "reasoning_effort": expected }),
			"{provider_name} {model} {effort:?}"
		);
	}
}

#[test]
fn bedrock_ergo_preserves_the_five_documented_levels() {
	for model in ["global.amazon.ergo-1.0", "us.amazon.ergo-1.0"] {
		assert_effort_ladder(
			"amazon",
			model,
			&[
				(Effort::None, "low"),
				(Effort::Low, "low"),
				(Effort::Medium, "medium"),
				(Effort::High, "high"),
				(Effort::XHigh, "xhigh"),
				(Effort::Max, "max"),
			],
		);
	}
}

/// Ollama Cloud resolves an unlisted effort name to the model default, so
/// every request floors to a level `/api/show` lists, and no reasoning sends
/// "none" only where the model lists `false`.
#[test]
fn test_ollama_reasoning_effort_follows_api_show_levels() {
	use Effort::{High, Low, Max, Medium, None, XHigh};

	for model in ["kimi-k3", "deepseek-v4.1-flash", "deepseek-v4-pro"] {
		assert_effort_ladder(
			"ollama",
			model,
			&[
				(None, "none"),
				(Low, "low"),
				(Medium, "low"),
				(High, "high"),
				(XHigh, "high"),
				(Max, "max"),
			],
		);
	}
	assert_effort_ladder(
		"ollama",
		"glm-5.2",
		&[(None, "none"), (Low, "high"), (Medium, "high"), (Max, "max")],
	);
	// gpt-oss has no level above high: "max" ran at its medium default.
	assert_effort_ladder(
		"ollama",
		"gpt-oss:120b",
		&[(None, "none"), (Medium, "medium"), (XHigh, "high"), (Max, "high")],
	);
	// Boolean models map any recognized level to thinking on.
	for model in ["kimi-k2.6", "kimi-k2.7-code", "nemotron-3-super", "gemma4:31b"] {
		assert_effort_ladder("ollama", model, &[(None, "none"), (Max, "high")]);
	}
	// minimax-m2.7 lists only `true`: no reasoning keeps the default.
	assert_eq!(effort_body("ollama", "minimax-m2.7", None), serde_json::json!({}));
	// Models without thinking metadata keep the compatibility aliases.
	assert_eq!(effort_body("ollama", "minimax-m3", None), serde_json::json!({}));
	assert_effort_ladder("ollama", "minimax-m3", &[(Max, "max")]);
}

/// Fireworks collapses the five levels onto each model's tiers itself, so
/// they pass verbatim where documented, and "none" turns thinking off except
/// on gpt-oss and MiniMax M2, which reject it.
#[test]
fn test_fireworks_reasoning_effort_reaches_documented_tiers() {
	use Effort::{High, Low, Max, Medium, None, XHigh};

	for model in [
		"accounts/fireworks/models/kimi-k3",
		"accounts/fireworks/models/qwen3p8-max",
		"accounts/fireworks/models/deepseek-v4p1-flash",
		"accounts/fireworks/models/glm-5p2",
	] {
		assert_effort_ladder(
			"fireworks",
			model,
			&[(None, "none"), (Medium, "medium"), (XHigh, "xhigh"), (Max, "max")],
		);
	}
	assert_effort_ladder(
		"fireworks",
		"accounts/fireworks/models/glm-5p1",
		&[(None, "none"), (Max, "high")],
	);
	// glm-5p3 and qwen3p8-2p4t-a95b list no off toggle.
	assert_effort_ladder(
		"fireworks",
		"accounts/fireworks/models/glm-5p3-fast",
		&[(None, "low"), (Medium, "low"), (XHigh, "high"), (Max, "max")],
	);
	assert_effort_ladder(
		"fireworks",
		"accounts/fireworks/models/qwen3p8-2p4t-a95b",
		&[(None, "low"), (High, "medium"), (Max, "xhigh")],
	);
	for model in [
		"accounts/fireworks/models/gpt-oss-120b",
		"accounts/fireworks/models/minimax-m2p5",
	] {
		assert_eq!(effort_body("fireworks", model, None), serde_json::json!({}));
		assert_effort_ladder("fireworks", model, &[(Low, "low"), (Max, "high")]);
	}
}

#[test]
fn test_nvidia_reasoning_effort_follows_model_levels() {
	use Effort::{High, Low, Max, Medium, None, XHigh};

	// glm-5.3 cannot stop thinking and defaults to max.
	assert_effort_ladder(
		"nvidia",
		"z-ai/glm-5.3",
		&[
			(None, "low"),
			(Medium, "low"),
			(High, "high"),
			(XHigh, "high"),
			(Max, "max"),
		],
	);
	assert_effort_ladder(
		"nvidia",
		"deepseek-ai/deepseek-v4.1-flash",
		&[(None, "none"), (Medium, "low"), (Max, "max")],
	);
	assert_effort_ladder(
		"nvidia",
		"deepseek-ai/deepseek-v4-pro",
		&[(None, "none"), (Low, "high"), (Max, "max")],
	);
	// Nemotron 3 has no effort field; the chat template switches thinking off.
	assert_eq!(
		effort_body("nvidia", "nvidia/nemotron-3-super-120b-a12b", None),
		serde_json::json!({ "chat_template_kwargs": { "enable_thinking": false } })
	);
}

#[test]
fn test_opencode_reasoning_effort_follows_catalog_levels() {
	use Effort::{High, Low, Max, Medium, None, XHigh};

	for provider_name in ["opencode-zen", "opencode-go"] {
		assert_effort_ladder(
			provider_name,
			"glm-5.3",
			&[(None, "low"), (Medium, "low"), (XHigh, "high"), (Max, "max")],
		);
		assert_effort_ladder(
			provider_name,
			"deepseek-v4-pro",
			&[(Low, "high"), (Medium, "high"), (Max, "max")],
		);
		assert_effort_ladder(
			provider_name,
			"deepseek-v4.1-flash",
			&[(Medium, "low"), (High, "high"), (Max, "max")],
		);
		assert_effort_ladder(
			provider_name,
			"qwen3.8-max",
			&[(Medium, "medium"), (High, "medium"), (XHigh, "xhigh"), (Max, "xhigh")],
		);
		assert_effort_ladder(
			provider_name,
			"qwen4-max",
			&[(Medium, "low"), (High, "high"), (XHigh, "xhigh"), (Max, "xhigh")],
		);
		assert_effort_ladder(provider_name, "glm-5.2", &[(Low, "high"), (Max, "max")]);
		// No documented off level: nothing is sent.
		assert_eq!(
			effort_body(provider_name, "deepseek-v4-pro", None),
			serde_json::json!({})
		);
	}
}

/// AI Studio takes `xhigh` and `none` on gemini-4-hydrogen. gemini-4-carbon
/// answers 400 to `xhigh` and uses Google’s thinking_config instead.
#[test]
fn test_google_studio_hydrogen_reasoning_effort_reaches_xhigh() {
	assert_effort_ladder(
		"google-studio",
		"gemini-4-hydrogen",
		&[
			(Effort::None, "none"),
			(Effort::High, "high"),
			(Effort::XHigh, "xhigh"),
			(Effort::Max, "xhigh"),
		],
	);
}

/// AI Studio lists `none` and `xhigh` among gemini-helium's valid values and
/// answers 400 to `max` (live, 2026-12-19).
#[test]
fn test_google_studio_helium_reasoning_effort_reaches_xhigh() {
	for model in ["gemini-helium", "gemini-4-helium"] {
		assert_effort_ladder(
			"google-studio",
			model,
			&[
				(Effort::None, "none"),
				(Effort::High, "high"),
				(Effort::XHigh, "xhigh"),
				(Effort::Max, "xhigh"),
			],
		);
	}
}

/// Cerebras and Groq disable Qwen3.8 reasoning with "none"; gpt-oss has no
/// off level there, so nothing is sent.
#[test]
fn test_qwen_3_8_no_reasoning_sends_none_on_cerebras_and_groq() {
	assert_effort_ladder("cerebras", "qwen-3.8-27b", &[(Effort::None, "none")]);
	assert_effort_ladder(
		"cerebras",
		"inkling-2-small",
		&[(Effort::None, "none"), (Effort::Max, "max")],
	);
	assert_effort_ladder("groq", "qwen/qwen3.8-27b", &[(Effort::None, "none")]);
	assert_eq!(
		effort_body("cerebras", "gpt-oss-120b", Effort::None),
		serde_json::json!({})
	);
	assert_eq!(
		effort_body("groq", "openai/gpt-oss-120b", Effort::None),
		serde_json::json!({})
	);
}

/// Model Studio's thinking-only models reject the off switch: kimi-k3 and
/// qwen3.8-2.4t-a95b run at their lowest level, and the Qwen3.7 Max snapshots,
/// which document no effort level, keep their default.
#[test]
fn test_alibaba_thinking_only_models_never_send_the_off_switch() {
	for model in ["kimi-k3", "qwen3.8-2.4t-a95b"] {
		assert_eq!(
			effort_body("alibaba", model, Effort::None),
			serde_json::json!({ "reasoning_effort": "low" })
		);
	}
	for model in ["qwen3.7-max-preview", "qwen3.7-max-2026-05-17"] {
		assert_eq!(effort_body("alibaba", model, Effort::None), serde_json::json!({}));
	}
	assert_eq!(
		effort_body("alibaba", "qwen3.7-max", Effort::None),
		serde_json::json!({ "enable_thinking": false })
	);
}

#[test]
#[serial_test::serial]
fn test_openai_compat_transport_drops_thinking_by_default() {
	// The shared transport family (Alibaba except GLM, Ollama minus Kimi,
	// OpenRouter, OctoHub, ...) never replays historical reasoning, so callers
	// must not count it towards the prompt. An ambient Token Plan URL or API mode
	// switches Alibaba to its Messages transport, so clear the endpoint variables
	// for the duration of the test; the guard restores them when it drops.
	let _env = EnvGuard::new()
		.remove("ALIBABA_API_URL")
		.remove("ALIBABA_API_MODE")
		.remove("ALIBABA_WORKSPACE_ID");

	let provider = crate::llm::providers::alibaba::AlibabaProvider::new();
	assert!(!provider.replays_thinking("deepseek-v4-flash-0731"));
}

#[test]
fn tool_images_follow_plain_tool_content_in_an_attributed_user_turn() {
	for text in ["caption", ""] {
		let messages = [shared::tests::tool_image_message(text)];
		let value = serde_json::to_value(convert_messages(&messages, "openai", "vision-model", None)).unwrap();
		assert_eq!(value.as_array().unwrap().len(), 2);
		assert_eq!(value[0]["role"], "tool");
		assert_eq!(value[0]["tool_call_id"], "call_image");
		assert_eq!(value[0]["content"], text);
		assert_eq!(value[1]["role"], "user");
		assert!(value[1]["content"][0]["text"].as_str().unwrap().contains("call_image"));
		assert_eq!(
			value[1]["content"][1]["image_url"]["url"],
			"data:image/png;base64,aW1hZ2U="
		);
		assert_eq!(
			value[1]["content"][2]["image_url"]["url"],
			"https://example.com/screenshot.jpg"
		);
	}
}

#[test]
fn test_webwright_reasoning_effort_standard_ceiling() {
	// WebWright's Standard tier includes low and medium reasoning only, so a
	// higher request collapses onto "medium" and a no-reasoning request floors
	// to "low".
	let cases = [
		(crate::llm::types::ReasoningEffort::None, "low"),
		(crate::llm::types::ReasoningEffort::Low, "low"),
		(crate::llm::types::ReasoningEffort::Medium, "medium"),
		(crate::llm::types::ReasoningEffort::High, "medium"),
		(crate::llm::types::ReasoningEffort::XHigh, "medium"),
		(crate::llm::types::ReasoningEffort::Max, "medium"),
	];
	for (effort, expected) in cases {
		assert_eq!(reasoning_effort_value("webwright", "wren-r1", effort), expected);
	}
}

/// Xiaomi MiMo has no effort ladder: any level enables thinking, no reasoning
/// disables it, and `reasoning_effort` is never sent.
#[test]
fn test_xiaomi_reasoning_effort_maps_to_thinking_switch() {
	for effort in [Effort::Low, Effort::Medium, Effort::High, Effort::XHigh, Effort::Max] {
		assert_eq!(
			effort_body("xiaomi", "mimo-v2.6-pro", effort),
			serde_json::json!({ "thinking": { "type": "enabled" } }),
			"{effort:?}"
		);
	}
	assert_eq!(
		effort_body("xiaomi", "mimo-v2.6-pro", Effort::None),
		serde_json::json!({ "thinking": { "type": "disabled" } })
	);

	let mut request_body = serde_json::json!({});
	apply_reasoning_effort(&mut request_body, "xiaomi", "mimo-v2.6-pro", None);
	assert_eq!(request_body, serde_json::json!({}));
}

/// Tinker's Nemotron models take a boolean `reasoning_effort`; its other models
/// keep the named ladder.
#[test]
fn test_tinker_nemotron_reasoning_effort_is_a_boolean() {
	let nemotron = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16";
	for effort in [Effort::Low, Effort::Medium, Effort::High, Effort::XHigh, Effort::Max] {
		assert_eq!(
			effort_body("tinker", nemotron, effort),
			serde_json::json!({ "reasoning_effort": true }),
			"{effort:?}"
		);
	}
	assert_eq!(
		effort_body("tinker", nemotron, Effort::None),
		serde_json::json!({ "reasoning_effort": false })
	);
	let mut request_body = serde_json::json!({});
	apply_reasoning_effort(&mut request_body, "tinker", nemotron, None);
	assert_eq!(request_body, serde_json::json!({}));

	assert_eq!(
		effort_body("tinker", "openai/gpt-oss-120b", Effort::Low),
		serde_json::json!({ "reasoning_effort": "low" })
	);
}

/// Xiaomi MiMo returns 400 when a thinking-mode tool-call turn comes back
/// without its `reasoning_content`, so every assistant turn replays it.
#[test]
fn test_xiaomi_replays_every_reasoning_turn_as_reasoning_content() {
	let call = crate::llm::tool_calls::GenericToolCall {
		id: "call_1".to_string(),
		name: "view".to_string(),
		arguments: serde_json::json!({"path": "src/lib.rs"}),
		meta: None,
	};
	let thinking = |text: &str| ThinkingBlock {
		content: text.to_string(),
		tokens: 4,
	};
	let mut tool_turn = Message::assistant("").with_thinking(thinking("plan"));
	tool_turn.tool_calls = Some(serde_json::to_value([call]).unwrap());
	let messages = [
		Message::user("fix the bug"),
		tool_turn,
		Message::tool("fn main() {}", "call_1", "view"),
		Message::assistant("done").with_thinking(thinking("answer")),
	];

	let converted = convert_messages(&messages, "xiaomi", "mimo-v2.6-pro", None);
	let replayed: Vec<Option<&str>> = converted
		.iter()
		.map(|message| message.reasoning_content.as_deref())
		.collect();
	assert_eq!(replayed, [None, Some("plan"), None, Some("answer")]);
	assert!(converted.iter().all(|message| message.reasoning.is_none()));
}

/// Reflection answers 400 to an assistant turn without non-empty
/// `reasoning_content`, so a turn with none, or an empty one, gets a placeholder.
#[test]
fn test_reflection_sends_reasoning_content_on_every_assistant_turn() {
	let thinking = |text: &str| ThinkingBlock {
		content: text.to_string(),
		tokens: 4,
	};
	let messages = [
		Message::user("fix the bug"),
		Message::assistant("first").with_thinking(thinking("plan")),
		Message::assistant("second"),
		Message::assistant("third").with_thinking(thinking("")),
	];

	let converted = convert_messages(&messages, "reflection", "Beam-1.0-501B-A23B", None);
	let replayed: Vec<Option<&str>> = converted
		.iter()
		.map(|message| message.reasoning_content.as_deref())
		.collect();
	assert_eq!(
		replayed,
		[
			None,
			Some("plan"),
			Some(MISSING_REASONING_PLACEHOLDER),
			Some(MISSING_REASONING_PLACEHOLDER),
		]
	);
}

#[test]
fn test_reflection_reasoning_effort_never_sends_none() {
	use Effort::{High, Low, Max, Medium, None, XHigh};

	assert_effort_ladder(
		"reflection",
		"Beam-1.0-501B-A23B",
		&[
			(None, "low"),
			(Low, "low"),
			(Medium, "medium"),
			(High, "high"),
			(XHigh, "xhigh"),
			(Max, "max"),
		],
	);
}

#[test]
fn test_xiaomi_sends_native_json_schema() {
	let schema = serde_json::json!({
		"type": "object",
		"properties": {"answer": {"type": "integer"}},
		"required": ["answer"]
	});
	let response_format = crate::llm::types::StructuredOutputRequest::json_schema(schema.clone());
	let mut request_body = serde_json::json!({
		"messages": [{"role": "user", "content": "answer"}]
	});

	apply_response_format(&mut request_body, "xiaomi", "mimo-v2.6-flash", &response_format);

	assert_eq!(request_body["response_format"]["type"], "json_schema");
	assert_eq!(
		request_body["response_format"]["json_schema"]["schema"]["properties"],
		schema["properties"]
	);
	assert_eq!(
		request_body["messages"].as_array().map(Vec::len),
		Some(1),
		"no prompt guidance"
	);
}

#[test]
fn streaming_defaults_and_documented_exceptions() {
	for provider in [
		"alibaba",
		"amazon",
		"byteplus",
		"fireworks",
		"google-studio",
		"google-vertex",
		"groq",
		"inception",
		"isoquant",
		"local",
		"nvidia",
		"ollama",
		"opencode-zen",
		"opencode-go",
		"reflection",
		"featherless",
		"cerebras",
		"cloudflare",
		"meta",
		"xiaomi",
	] {
		let mut request = serde_json::json!({});
		configure_streaming(provider, "http://localhost/v1/chat/completions", &mut request).unwrap();
		assert_eq!(request["stream"], true, "{provider}");
	}
	for (provider, format, stream) in [
		("groq", "json_schema", false),
		("groq", "json_object", true),
		("cerebras", "json_object", false),
		("cerebras", "json_schema", true),
	] {
		let mut request = serde_json::json!({"response_format":{"type":format}});
		configure_streaming(provider, "http://localhost/v1/chat/completions", &mut request).unwrap();
		assert_eq!(request["stream"], stream, "{provider} {format}");
		if !stream {
			assert!(request.get("stream_options").is_none());
		}
	}
	for provider in ["ollama", "local"] {
		let mut request = serde_json::json!({});
		configure_streaming(provider, "http://localhost/api/chat?test=true", &mut request).unwrap();
		assert_eq!(request["stream"], false);
		assert!(request.get("stream_options").is_none());
	}
	for provider in ["tinker", "webwright", "hetzner"] {
		let mut request = serde_json::json!({});
		configure_streaming(provider, "https://example.com/v1/chat/completions", &mut request).unwrap();
		assert!(request.get("stream").is_none());
	}
}

#[test]
fn google_argon_and_studio_carbon_thinking_levels_and_summary_request() {
	for (provider, model) in [
		("google-studio", "gemini-4-argon"),
		("google-studio", "gemini-4-carbon"),
		("google-vertex", "gemini-4-argon"),
	] {
		for (effort, expected) in [
			(Effort::None, "low"),
			(Effort::Low, "low"),
			(Effort::Medium, "medium"),
			(Effort::High, "high"),
			(Effort::XHigh, "high"),
			(Effort::Max, "high"),
		] {
			let mut body = serde_json::json!({});
			apply_reasoning_effort(&mut body, provider, model, Some(effort));
			assert_eq!(
				body["extra_body"]["google"]["thinking_config"],
				serde_json::json!({
					"thinking_level": expected, "include_thoughts": true
				})
			);
			let marker = (provider == "google-vertex").then_some("think");
			assert_eq!(body["extra_body"]["google"]["thought_tag_marker"].as_str(), marker);
			assert!(body.get("reasoning_effort").is_none());
		}
		let mut body = serde_json::json!({});
		apply_reasoning_effort(&mut body, provider, model, None);
		assert_eq!(
			body["extra_body"]["google"]["thinking_config"],
			serde_json::json!({"include_thoughts":true})
		);
	}
	let mut body = serde_json::json!({});
	apply_reasoning_effort(&mut body, "google-studio", "gemini-2.5-flash", Some(Effort::High));
	assert_eq!(body, serde_json::json!({"reasoning_effort":"high"}));
}

/// Live on Jan 2, 2027 AI Studio took the opt-out under `extra_body.google` and
/// answered 400 to a top-level `cache_control`.
#[test]
fn cache_mode_off_reaches_gemini_4_on_ai_studio_only() {
	use crate::llm::types::CacheMode;
	let off = serde_json::json!({ "mode": "off" });
	for model in ["gemini-4-neon", "gemini-4-hydrogen", "Gemini-Helium"] {
		let mut body = serde_json::json!({ "model": model });
		apply_cache_mode(&mut body, "google-studio", model, Some(CacheMode::Off));
		let expected = serde_json::json!({ "model": model, "extra_body": { "google": { "cache_control": off } } });
		assert_eq!(body, expected, "{model}");
	}

	// Nothing is sent for the default, for older models, or to other providers.
	for (provider, model, mode) in [
		("google-studio", "gemini-4-neon", None),
		("google-studio", "gemini-4-neon", Some(CacheMode::Auto)),
		("google-studio", "gemini-3.8-flash", Some(CacheMode::Off)),
		("google-vertex", "gemini-4-neon", Some(CacheMode::Off)),
		("openrouter", "google/gemini-4-neon", Some(CacheMode::Off)),
	] {
		let mut body = serde_json::json!({ "model": model });
		apply_cache_mode(&mut body, provider, model, mode);
		let untouched = serde_json::json!({ "model": model });
		assert_eq!(body, untouched, "{provider} {model} {mode:?}");
	}
}

/// The opt-out travels in the object `apply_reasoning_effort` fills with the
/// thinking settings, and leaves them in place.
#[tokio::test]
async fn cache_mode_off_is_sent_beside_the_thinking_settings() {
	use crate::llm::types::CacheMode;
	use crate::test_support::mock_http::MockHttp;
	let wire = concat!(
		"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
		"data: [DONE]\n\n"
	);
	let mock = MockHttp::start(vec![(200, wire.to_owned())]);
	let mut params = ChatCompletionParams::new(&[], "gemini-4-carbon", 100).with_cache_mode(CacheMode::Off);
	params.max_retries = 0;
	chat_completion(
		OpenAiCompatConfig {
			provider_name: "google-studio",
			usage_fallback_cost: None,
			use_response_cost: true,
			enforces_response_schema: true,
			supports_required_tool_choice: false,
			supports_parallel_tool_calls: true,
			cache_marker: None,
		},
		"mock-key".to_owned(),
		mock.url.clone(),
		params,
	)
	.await
	.unwrap();
	let body: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).unwrap();
	let google = &body["extra_body"]["google"];
	assert_eq!(google["cache_control"], serde_json::json!({ "mode": "off" }));
	assert_eq!(
		google["thinking_config"],
		serde_json::json!({ "include_thoughts": true })
	);
	assert!(body.get("cache_control").is_none());
}

#[test]
fn google_thought_tags_preserve_answer_and_truncation() {
	for tag in ["think", "thought"] {
		let tagged = format!("<{tag}>first</{tag}><{tag}>second</{tag}> answer\n");
		let (answer, thinking) = extract_google_thoughts(&tagged, Some("stop"), tag).unwrap();
		assert_eq!(answer, " answer\n");
		assert_eq!(thinking.unwrap().content, "first\n\nsecond");
		let unfinished = format!("<{tag}>unfinished");
		let (answer, thinking) = extract_google_thoughts(&unfinished, Some("length"), tag).unwrap();
		assert!(answer.is_empty());
		assert_eq!(thinking.unwrap().content, "unfinished");
		assert!(extract_google_thoughts(&unfinished, Some("stop"), tag).is_err());
		let (answer, thinking) = extract_google_thoughts("plain", Some("stop"), tag).unwrap();
		assert_eq!(answer, "plain");
		assert!(thinking.is_none());
	}
	assert_eq!(google_thought_tag("google-studio"), "thought");
	assert_eq!(google_thought_tag("google-vertex"), "think");
}

#[tokio::test]
async fn google_argon_and_studio_carbon_stream_round_trips_tools_text_signatures_and_usage() {
	use crate::test_support::mock_http::MockHttp;
	use serde_json::json;
	for (provider, model) in [
		("google-studio", "gemini-4-argon"),
		("google-studio", "gemini-4-carbon"),
		("google-vertex", "gemini-4-argon"),
	] {
		let tag = google_thought_tag(provider);
		let (open, close) = (format!("<{tag}>"), format!("</{tag}>"));
		let (open_head, open_tail) = open.split_at(4);
		let events = [
			json!({"choices":[{"index":0,"delta":{"content":open_head}}]}),
			json!({"choices":[{"index":0,"delta":{"content":format!("{open_tail}inspect{close}ready"), "extra_content":{"google":{"thought_signature":"text-signature"}},"tool_calls":[
				{"index":0,"id":"call_a","type":"function","function":{"name":"lookup","arguments":"{\"key\":"},"extra_content":{"google":{"thought_signature":"tool-signature"}}},
				{"index":1,"id":"call_b","type":"function","function":{"name":"lookup","arguments":"{\"key\":\"b\"}"}}
			]}}]}),
			json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a\"}"}}]},"finish_reason":"tool_calls"}]}),
			json!({"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":50,"total_tokens":150,"prompt_tokens_details":{"cached_tokens":20},"completion_tokens_details":{"reasoning_tokens":40}}}),
		];
		let mut wire = events
			.iter()
			.map(|event| format!("data: {event}\n\n"))
			.collect::<String>();
		wire.push_str("data: [DONE]\n\n");
		let mock = MockHttp::start(vec![(200, wire)]);
		let mut params = ChatCompletionParams::new(&[], model, 100);
		params.reasoning_effort = Some(Effort::Max);
		params.max_retries = 0;
		let response = chat_completion(
			OpenAiCompatConfig {
				provider_name: provider,
				usage_fallback_cost: None,
				use_response_cost: true,
				enforces_response_schema: true,
				supports_required_tool_choice: false,
				supports_parallel_tool_calls: true,
				cache_marker: None,
			},
			"mock-key".to_owned(),
			mock.url.clone(),
			params,
		)
		.await
		.unwrap();
		assert_eq!(response.content, "ready");
		assert_eq!(response.thinking.as_ref().unwrap().content, "inspect");
		assert_eq!(response.thinking.as_ref().unwrap().tokens, 40);
		let usage = response.exchange.usage.as_ref().unwrap();
		assert_eq!(
			(
				usage.input_tokens,
				usage.cache_read_tokens,
				usage.output_tokens,
				usage.reasoning_tokens
			),
			(80, 20, 10, 40)
		);
		assert_eq!(usage.billable_output_tokens(), 50);
		let calls = crate::llm::tool_calls::ProviderToolCalls::extract_from_exchange(&response.exchange)
			.unwrap()
			.unwrap()
			.to_generic_tool_calls();
		assert_eq!(calls[0].arguments, json!({"key":"a"}));
		let mut history = Message::assistant(&response.content);
		history.tool_calls = Some(serde_json::to_value(calls).unwrap());
		history.provider_items = response.exchange.response.get("output_items").cloned();
		let replay = serde_json::to_value(convert_messages(&[history.clone()], provider, model, None)).unwrap();
		assert_eq!(
			replay[0]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
			"tool-signature"
		);
		assert!(replay[0]["tool_calls"][1].get("extra_content").is_none());
		assert_eq!(
			replay[0]["extra_content"]["google"]["thought_signature"],
			"text-signature"
		);
		history.tool_calls = None;
		let replay = serde_json::to_value(convert_messages(&[history.clone()], provider, model, None)).unwrap();
		assert_eq!(
			replay[0]["extra_content"]["google"]["thought_signature"],
			"text-signature"
		);
		let other = serde_json::to_value(convert_messages(&[history], "local", "test", None)).unwrap();
		assert!(other[0].get("extra_content").is_none());
		let request: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).unwrap();
		assert_eq!(request["model"], model);
		assert_eq!(request["stream_options"]["include_usage"], true);
		assert_eq!(
			request["extra_body"]["google"]["thinking_config"]["thinking_level"],
			"high"
		);
		assert!(request.get("temperature").is_none());
		assert!(request.get("top_p").is_none());
		assert!(request.get("top_k").is_none());
	}
}

/// Live AI Studio shape (gemini-4-neon, 2026-11-30): one chunk carries the whole
/// tool call without `index`, the last chunk ends the turn with "stop", and usage
/// counts thinking only in `total_tokens`.
#[tokio::test]
async fn gemini_stream_tool_turn_reports_tool_calls_and_bills_thinking() {
	use crate::test_support::mock_http::MockHttp;
	use serde_json::json;
	let usage = json!({"prompt_tokens":100,"completion_tokens":20,"total_tokens":150,"prompt_tokens_details":{"cached_tokens":40}});
	let tool_turn = [
		json!({"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"shell","arguments":"{\"command\":\"ls\"}"},"extra_content":{"google":{"thought_signature":"sig"}}}]}}],"usage":usage}),
		json!({"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":"stop"}],"usage":usage}),
	];
	let text_turn = [
		json!({"choices":[{"index":0,"delta":{"role":"assistant","content":"done"}}],"usage":usage}),
		json!({"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":"stop"}],"usage":usage}),
	];
	for provider in ["google-studio", "google-vertex"] {
		for (events, finish) in [(&tool_turn, "tool_calls"), (&text_turn, "stop")] {
			let mut wire = events
				.iter()
				.map(|event| format!("data: {event}\n\n"))
				.collect::<String>();
			wire.push_str("data: [DONE]\n\n");
			let mock = MockHttp::start(vec![(200, wire)]);
			let mut params = ChatCompletionParams::new(&[], "gemini-4-neon", 100);
			params.max_retries = 0;
			let response = chat_completion(
				OpenAiCompatConfig {
					provider_name: provider,
					usage_fallback_cost: None,
					use_response_cost: true,
					enforces_response_schema: true,
					supports_required_tool_choice: false,
					supports_parallel_tool_calls: true,
					cache_marker: None,
				},
				"mock-key".to_owned(),
				mock.url.clone(),
				params,
			)
			.await
			.unwrap();
			assert_eq!(response.finish_reason.as_deref(), Some(finish), "{provider}");
			let usage = response.exchange.usage.as_ref().unwrap();
			assert_eq!(
				(
					usage.input_tokens,
					usage.cache_read_tokens,
					usage.output_tokens,
					usage.reasoning_tokens
				),
				(60, 40, 20, 30)
			);
			assert_eq!(usage.billable_output_tokens(), 50);
		}
	}
}

#[tokio::test]
async fn sampling_fields_are_absent_from_the_request() {
	use crate::test_support::mock_http::MockHttp;
	let wire = concat!(
		"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
		"data: [DONE]\n\n"
	);
	let mock = MockHttp::start(vec![(200, wire.to_owned())]);
	let mut params = ChatCompletionParams::new(&[], "test-model", 100);
	params.max_retries = 0;
	chat_completion(
		OpenAiCompatConfig {
			provider_name: "local",
			usage_fallback_cost: None,
			use_response_cost: false,
			enforces_response_schema: false,
			supports_required_tool_choice: false,
			supports_parallel_tool_calls: true,
			cache_marker: None,
		},
		"mock-key".to_owned(),
		mock.url.clone(),
		params,
	)
	.await
	.unwrap();
	let body: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).unwrap();
	for field in ["temperature", "top_p", "top_k"] {
		assert!(body.get(field).is_none(), "{field} must not be sent");
	}
}

#[test]
fn a_cache_marker_goes_on_the_last_part_of_cached_messages_only() {
	let mut system = Message::system("rules");
	system.cached = true;
	system.cache_ttl = Some("1h".to_owned());
	let plain = Message::user("no breakpoint");
	let mut tool = Message::tool("result", "call_1", "lookup");
	tool.cached = true;
	let messages = [system, plain, tool];

	let marked = serde_json::to_value(convert_messages(
		&messages,
		"alibaba",
		"qwen4-max",
		Some(CacheMarker::EphemeralHour),
	))
	.unwrap();
	let hour = serde_json::json!({ "type": "ephemeral", "ttl": "1h" });
	assert_eq!(
		marked[0]["content"],
		serde_json::json!([{ "type": "text", "text": "rules", "cache_control": hour }])
	);
	assert_eq!(marked[1]["content"], "no breakpoint");
	// A cached message that asks for no TTL keeps the endpoint's default.
	assert_eq!(
		marked[2]["content"][0]["cache_control"],
		serde_json::json!({ "type": "ephemeral" })
	);

	let unmarked = serde_json::to_value(convert_messages(&messages, "alibaba", "qwen4-max", None)).unwrap();
	assert_eq!(unmarked[0]["content"], "rules");
}

/// Model Studio counts an explicit-cache write inside `prompt_tokens`.
#[tokio::test]
async fn a_reported_cache_write_leaves_input_clean() {
	use crate::test_support::mock_http::MockHttp;
	let body = serde_json::json!({
		"choices": [{ "index": 0, "message": { "role": "assistant", "content": "ok" }, "finish_reason": "stop" }],
		"usage": { "prompt_tokens": 100, "completion_tokens": 1, "prompt_tokens_details": { "cached_tokens": 30, "cache_creation_input_tokens": 60 } }
	});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let mut params = ChatCompletionParams::new(&[Message::user("hi")], "test-model", 10);
	params.max_retries = 0;
	let response = chat_completion(
		OpenAiCompatConfig {
			provider_name: "local",
			usage_fallback_cost: None,
			use_response_cost: false,
			enforces_response_schema: false,
			supports_required_tool_choice: false,
			supports_parallel_tool_calls: true,
			cache_marker: None,
		},
		"mock-key".to_owned(),
		mock.url.clone(),
		params,
	)
	.await
	.unwrap();
	let usage = response.exchange.usage.expect("usage");
	assert_eq!(
		(usage.input_tokens, usage.cache_read_tokens, usage.cache_write_tokens),
		(10, 30, 60)
	);
}
/// A transport built for one call: what it reports about itself and what it
/// sends when the caller pins the tool choice.
#[tokio::test]
async fn the_transport_reports_its_contract_and_sends_a_pinned_tool_choice() {
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(
		200,
		crate::test_support::mock_http::chat_completion_body("pinned"),
	)]);
	let transport = OpenAiCompatTransport {
		config: OpenAiCompatConfig {
			provider_name: "nvidia",
			usage_fallback_cost: None,
			use_response_cost: true,
			enforces_response_schema: false,
			supports_required_tool_choice: true,
			supports_parallel_tool_calls: true,
			cache_marker: None,
		},
		api_key: "mock-key".to_owned(),
		api_url: mock.url.clone(),
	};

	assert_eq!(transport.name(), "nvidia");
	assert!(transport.supports_model("any-model"));
	assert!(!transport.supports_model(""));
	assert_eq!(transport.get_api_key().unwrap(), "mock-key");
	assert!(transport.supports_required_tool_choice("any-model"));
	assert!(!transport.enforces_response_schema("any-model"));

	let tools = vec![
		FunctionDefinition {
			name: "zeta".to_owned(),
			description: "second".to_owned(),
			parameters: serde_json::json!({"type": "object"}),
			cache_control: None,
			freeform: None,
		},
		FunctionDefinition {
			name: "alpha".to_owned(),
			description: "first".to_owned(),
			parameters: serde_json::json!({"type": "object"}),
			cache_control: None,
			freeform: None,
		},
	];
	let params = ChatCompletionParams::new(&[Message::user("go")], "any-model", 10).with_tools(tools);
	let response = transport
		.chat_completion_with_tool_choice(params, ToolChoice::None)
		.await
		.unwrap();
	assert_eq!(response.content, "pinned");

	let request: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).unwrap();
	// Tools go out sorted by name, with the caller's choice and the parallel hint.
	assert_eq!(request["tools"][0]["function"]["name"], "alpha");
	assert_eq!(request["tools"][1]["function"]["name"], "zeta");
	assert_eq!(request["tool_choice"], "none");
	assert_eq!(request["parallel_tool_calls"], true);
}

/// A host that rejects the parallel hint must not receive it.
#[tokio::test]
async fn a_host_without_parallel_tool_calls_receives_no_hint() {
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(200, crate::test_support::mock_http::chat_completion_body("ok"))]);
	let tools = vec![FunctionDefinition {
		name: "alpha".to_owned(),
		description: "first".to_owned(),
		parameters: serde_json::json!({"type": "object"}),
		cache_control: None,
		freeform: None,
	}];
	let mut params = ChatCompletionParams::new(&[Message::user("go")], "any-model", 10).with_tools(tools);
	params.max_retries = 0;
	chat_completion(
		OpenAiCompatConfig {
			provider_name: "local",
			usage_fallback_cost: None,
			use_response_cost: false,
			enforces_response_schema: false,
			supports_required_tool_choice: false,
			supports_parallel_tool_calls: false,
			cache_marker: None,
		},
		"mock-key".to_owned(),
		mock.url.clone(),
		params,
	)
	.await
	.unwrap();
	let request: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).unwrap();
	assert_eq!(request["tool_choice"], "auto");
	assert!(request.get("parallel_tool_calls").is_none());
}

/// Every compatible adapter must state its streaming policy; an unlisted one
/// fails before anything is sent instead of guessing.
#[test]
fn a_provider_without_a_streaming_policy_is_refused() {
	let mut request = serde_json::json!({});
	let error = configure_streaming(
		"brand-new-host",
		"https://example.com/v1/chat/completions",
		&mut request,
	)
	.unwrap_err();
	assert!(
		error
			.to_string()
			.contains("Missing streaming policy for provider brand-new-host"),
		"unexpected error: {error}"
	);
	assert!(request.as_object().unwrap().is_empty());
}

/// Hosts without a per-model ladder get the generic low|medium|high one, with
/// XHigh downgraded to high.
#[test]
fn the_generic_ladder_keeps_medium_and_downgrades_xhigh() {
	use crate::llm::types::ReasoningEffort;
	assert_eq!(
		reasoning_effort_value("openrouter", "any/model", ReasoningEffort::Medium),
		"medium"
	);
	assert_eq!(
		reasoning_effort_value("openrouter", "any/model", ReasoningEffort::XHigh),
		"high"
	);
	assert_eq!(
		reasoning_effort_value("openrouter", "any/model", ReasoningEffort::Max),
		"high"
	);
}

/// Ollama and local servers take a top-level format field: the schema itself,
/// or the bare json mode when the caller asked for JSON without a schema.
#[test]
fn ollama_like_hosts_receive_the_format_field() {
	let schema = serde_json::json!({"type": "object", "properties": {"a": {"type": "integer"}}});
	for provider in ["ollama", "local"] {
		let mut body = serde_json::json!({});
		apply_response_format(
			&mut body,
			provider,
			"llama-3.1-8b",
			&crate::llm::types::StructuredOutputRequest::json(),
		);
		assert_eq!(body, serde_json::json!({"format": "json"}), "{provider}");

		let mut body = serde_json::json!({});
		apply_response_format(
			&mut body,
			provider,
			"llama-3.1-8b",
			&crate::llm::types::StructuredOutputRequest::json_schema(schema.clone()),
		);
		assert_eq!(body, serde_json::json!({"format": schema}), "{provider}");

		let mut without_schema = crate::llm::types::StructuredOutputRequest::json_schema(schema.clone());
		without_schema.schema = None;
		let mut body = serde_json::json!({});
		apply_response_format(&mut body, provider, "llama-3.1-8b", &without_schema);
		assert_eq!(body, serde_json::json!({"format": "json"}), "{provider} without schema");
	}
}

/// A strict schema reaches the host marked strict, with
/// additionalProperties:false on every nested object.
#[test]
fn a_strict_schema_is_normalized_and_marked_strict() {
	let schema = serde_json::json!({
		"type": "object",
		"properties": {
			"outer": {
				"type": "object",
				"properties": { "inner": { "type": "object", "properties": { "n": { "type": "integer" } } } }
			}
		}
	});
	let mut body = serde_json::json!({});
	apply_response_format(
		&mut body,
		"nvidia",
		"some-model",
		&crate::llm::types::StructuredOutputRequest::json_schema(schema).with_strict_mode(),
	);
	assert_eq!(body["response_format"]["type"], "json_schema");
	assert_eq!(body["response_format"]["json_schema"]["strict"], true);
	let sent = &body["response_format"]["json_schema"]["schema"];
	assert_eq!(sent["additionalProperties"], false);
	assert_eq!(sent["properties"]["outer"]["additionalProperties"], false);
	assert_eq!(
		sent["properties"]["outer"]["properties"]["inner"]["additionalProperties"],
		false
	);
}

/// Model Studio has no JSON Schema for DeepSeek V4: the request carries JSON
/// Object mode plus the schema as prompt guidance, and an explicit effort keeps
/// thinking on.
#[tokio::test]
async fn deepseek_v4_on_model_studio_gets_json_object_mode_and_guidance() {
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(
		200,
		crate::test_support::mock_http::chat_completion_body(r#"{"answer":4}"#),
	)]);
	let schema = serde_json::json!({
		"type": "object",
		"properties": { "answer": { "type": "integer" } },
		"required": ["answer"]
	});
	let mut params = ChatCompletionParams::new(&[Message::user("what is 2+2?")], "deepseek-v4-flash-0731", 10)
		.with_structured_output(crate::llm::types::StructuredOutputRequest::json_schema(schema.clone()))
		.with_reasoning_effort(crate::llm::types::ReasoningEffort::High);
	params.max_retries = 0;
	// The request shaping under test lives in the raw layer; the enforcement
	// wrapper would otherwise turn the schema into a forced tool call.
	let response = chat_completion_raw(
		OpenAiCompatConfig {
			provider_name: "alibaba",
			usage_fallback_cost: None,
			use_response_cost: true,
			enforces_response_schema: false,
			supports_required_tool_choice: false,
			supports_parallel_tool_calls: true,
			cache_marker: None,
		},
		"mock-key".to_owned(),
		mock.url.clone(),
		None,
		params,
	)
	.await
	.unwrap();
	assert_eq!(response.structured_output, Some(serde_json::json!({"answer": 4})));

	let request: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).unwrap();
	assert_eq!(request["response_format"], serde_json::json!({"type": "json_object"}));
	assert_eq!(request["reasoning_effort"], "high");
	assert_eq!(request["enable_thinking"], true);
	let guidance = request["messages"].as_array().unwrap().last().unwrap();
	assert_eq!(guidance["role"], "system");
	assert!(guidance["content"].as_str().unwrap().contains("\"answer\""));
}

/// A cached message whose content is already a parts array keeps its parts and
/// takes the marker on the last one.
#[test]
fn a_cached_parts_array_takes_the_marker_on_its_last_part() {
	use crate::llm::types::{ImageAttachment, ImageData, SourceType};
	let image = ImageAttachment {
		data: ImageData::Base64("aW1hZ2U=".to_owned()),
		media_type: "image/png".to_owned(),
		source_type: SourceType::Url,
		dimensions: None,
		size_bytes: None,
	};
	let mut message = Message::user("look").with_images(vec![image]);
	message.cached = true;
	let converted = serde_json::to_value(convert_messages(
		&[message],
		"alibaba",
		"qwen4-max",
		Some(CacheMarker::Ephemeral),
	))
	.unwrap();
	let parts = converted[0]["content"].as_array().unwrap();
	assert_eq!(parts.len(), 2);
	assert_eq!(parts[0]["type"], "text");
	assert!(parts[0].get("cache_control").is_none());
	assert_eq!(parts[1]["type"], "image_url");
	assert_eq!(parts[1]["cache_control"], serde_json::json!({"type": "ephemeral"}));
}

/// Videos go out as video_url parts, inline data as a data URL.
#[test]
fn videos_are_sent_as_video_url_parts() {
	use crate::llm::types::{SourceType, VideoAttachment, VideoData};
	let message = Message::user("watch").with_videos(vec![
		VideoAttachment {
			data: VideoData::Base64("dmlkZW8=".to_owned()),
			media_type: "video/mp4".to_owned(),
			source_type: SourceType::Url,
			dimensions: None,
			size_bytes: None,
			duration_secs: None,
		},
		VideoAttachment {
			data: VideoData::Url("https://example.com/clip.mp4".to_owned()),
			media_type: "video/mp4".to_owned(),
			source_type: SourceType::Url,
			dimensions: None,
			size_bytes: None,
			duration_secs: None,
		},
	]);
	let converted = serde_json::to_value(convert_messages(&[message], "openrouter", "any/model", None)).unwrap();
	let parts = converted[0]["content"].as_array().unwrap();
	assert_eq!(parts[1]["video_url"]["url"], "data:video/mp4;base64,dmlkZW8=");
	assert_eq!(parts[2]["video_url"]["url"], "https://example.com/clip.mp4");
}

/// A role no OpenAI-compatible host knows is dropped, not sent as a message.
#[test]
fn an_unknown_role_is_dropped_from_the_request() {
	let mut message = Message::user("x");
	message.role = "developer".to_owned();
	let converted = convert_messages(&[message, Message::user("kept")], "nvidia", "any-model", None);
	assert_eq!(converted.len(), 1);
	assert_eq!(converted[0].role, "user");
}

/// Structured reasoning becomes one thinking block with its parts joined, and
/// an empty list leaves no thinking behind.
#[test]
fn reasoning_details_become_one_thinking_block() {
	let message = |details: serde_json::Value| OpenAiCompatResponseMessage {
		content: Some("answer".to_owned()),
		refusal: None,
		tool_calls: None,
		reasoning_details: Some(details),
		reasoning: None,
		reasoning_content: None,
		thinking: None,
	};
	let thinking = extract_thinking(&message(serde_json::json!([
		{"type": "reasoning.text", "text": "first"},
		{"type": "reasoning.text", "text": "second"}
	])))
	.unwrap();
	assert_eq!(thinking.content, "first\n\nsecond");
	assert_eq!(thinking.tokens, (thinking.content.len() / 4) as u64);
	assert!(extract_thinking(&message(serde_json::json!([]))).is_none());
	assert!(extract_thinking(&message(serde_json::json!([{"type": "summary"}]))).is_none());
}

/// A host that needs no key must not receive an Authorization header.
#[tokio::test]
async fn an_empty_api_key_sends_no_authorization_header() {
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(
		200,
		crate::test_support::mock_http::chat_completion_body("anonymous"),
	)]);
	let mut params = ChatCompletionParams::new(&[Message::user("hi")], "test-model", 10);
	params.max_retries = 0;
	let response = chat_completion(
		OpenAiCompatConfig {
			provider_name: "local",
			usage_fallback_cost: None,
			use_response_cost: false,
			enforces_response_schema: false,
			supports_required_tool_choice: false,
			supports_parallel_tool_calls: true,
			cache_marker: None,
		},
		String::new(),
		mock.url.clone(),
		params,
	)
	.await
	.unwrap();
	assert_eq!(response.content, "anonymous");
	assert!(mock.requests()[0].header("authorization").is_none());
}

/// Ollama's native chat reply has message and done_reason instead of choices;
/// a reply with neither is an error, never an empty answer.
#[tokio::test]
async fn a_native_ollama_reply_is_read_from_message() {
	use crate::test_support::mock_http::MockHttp;
	let native = r#"{"message":{"role":"assistant","content":"native answer","thinking":"pondering"},"done_reason":"stop","prompt_eval_count":9,"eval_count":4}"#;
	let mock = MockHttp::start(vec![(200, native.to_string())]);
	let mut params = ChatCompletionParams::new(&[Message::user("hi")], "llama-3.1-8b", 10);
	params.max_retries = 0;
	let response = chat_completion(
		OpenAiCompatConfig {
			provider_name: "local",
			usage_fallback_cost: None,
			use_response_cost: false,
			enforces_response_schema: false,
			supports_required_tool_choice: false,
			supports_parallel_tool_calls: true,
			cache_marker: None,
		},
		String::new(),
		mock.url.clone(),
		params,
	)
	.await
	.unwrap();
	assert_eq!(response.content, "native answer");
	assert_eq!(response.thinking.unwrap().content, "pondering");
	assert_eq!(response.finish_reason.as_deref(), Some("stop"));
	let usage = response.exchange.usage.expect("usage from eval counts");
	// eval_count is the whole turn; the thinking estimate splits out of it.
	assert_eq!(
		(usage.input_tokens, usage.output_tokens, usage.reasoning_tokens),
		(9, 2, 2)
	);
	assert_eq!(usage.billable_output_tokens(), 4);

	let mock = MockHttp::start(vec![(200, r#"{"id":"x"}"#.to_string())]);
	let mut params = ChatCompletionParams::new(&[Message::user("hi")], "llama-3.1-8b", 10);
	params.max_retries = 0;
	let error = chat_completion(
		OpenAiCompatConfig {
			provider_name: "local",
			usage_fallback_cost: None,
			use_response_cost: false,
			enforces_response_schema: false,
			supports_required_tool_choice: false,
			supports_parallel_tool_calls: true,
			cache_marker: None,
		},
		String::new(),
		mock.url.clone(),
		params,
	)
	.await
	.unwrap_err();
	assert!(error.to_string().contains("No choices/message in response"), "{error}");
}

#[tokio::test]
async fn refusal_is_surfaced_when_content_is_null_or_empty() {
	use crate::test_support::mock_http::MockHttp;
	let body = r#"{"id":"chatcmpl-1","choices":[{"message":{"role":"assistant","content":null,"refusal":"I cannot assist with that."},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}"#;
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let mut params = ChatCompletionParams::new(&[Message::user("hi")], "gpt-4o", 10);
	params.max_retries = 0;
	let response = chat_completion(
		OpenAiCompatConfig {
			provider_name: "local",
			usage_fallback_cost: None,
			use_response_cost: false,
			enforces_response_schema: false,
			supports_required_tool_choice: false,
			supports_parallel_tool_calls: true,
			cache_marker: None,
		},
		"test-key".to_string(),
		mock.url.clone(),
		params,
	)
	.await
	.unwrap();
	assert_eq!(response.content, "I cannot assist with that.");
}

/// OpenAI streams a refusal as `delta.refusal` fragments with `content: null`
/// (Chat Completions streaming reference); the accumulated text is the content.
#[tokio::test]
async fn a_streamed_refusal_is_surfaced_as_content() {
	use crate::test_support::mock_http::MockHttp;
	let wire = concat!(
		"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null,\"refusal\":\"I cannot \"}}]}\n\n",
		"data: {\"choices\":[{\"index\":0,\"delta\":{\"refusal\":\"assist with that.\"},\"finish_reason\":\"stop\"}]}\n\n",
		"data: [DONE]\n\n"
	);
	let mock = MockHttp::start(vec![(200, wire.to_owned())]);
	let mut params = ChatCompletionParams::new(&[Message::user("hi")], "gpt-4o", 10);
	params.max_retries = 0;
	let response = chat_completion(
		OpenAiCompatConfig {
			provider_name: "local",
			usage_fallback_cost: None,
			use_response_cost: false,
			enforces_response_schema: false,
			supports_required_tool_choice: false,
			supports_parallel_tool_calls: true,
			cache_marker: None,
		},
		"test-key".to_string(),
		mock.url.clone(),
		params,
	)
	.await
	.unwrap();
	assert_eq!(response.content, "I cannot assist with that.");
}

/// A tool call of a type other than function is dropped, and the turn's
/// usable calls still come through.
#[tokio::test]
async fn a_non_function_tool_call_is_dropped() {
	use crate::test_support::mock_http::MockHttp;
	let body = serde_json::json!({
		"choices": [{
			"index": 0,
			"message": {
				"role": "assistant",
				"content": null,
				"tool_calls": [
					{"id": "call_1", "type": "custom", "function": {"name": "ignored", "arguments": "{}"}},
					{"id": "call_2", "type": "function", "function": {"name": "kept", "arguments": "{\"n\":1}"}}
				]
			},
			"finish_reason": "tool_calls"
		}]
	});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let mut params = ChatCompletionParams::new(&[Message::user("go")], "test-model", 10);
	params.max_retries = 0;
	let response = chat_completion(
		OpenAiCompatConfig {
			provider_name: "nvidia",
			usage_fallback_cost: None,
			use_response_cost: false,
			enforces_response_schema: false,
			supports_required_tool_choice: false,
			supports_parallel_tool_calls: true,
			cache_marker: None,
		},
		"mock-key".to_owned(),
		mock.url.clone(),
		params,
	)
	.await
	.unwrap();
	let calls = response.tool_calls.expect("tool calls");
	assert_eq!(calls.len(), 1);
	assert_eq!(calls[0].id, "call_2");
	assert_eq!(calls[0].arguments, serde_json::json!({"n": 1}));
}

/// Hosts that report the two halves of a request's cost separately bill the sum.
#[tokio::test]
async fn prompt_and_completion_costs_are_summed() {
	use crate::test_support::mock_http::MockHttp;
	let body = serde_json::json!({
		"choices": [{ "index": 0, "message": { "role": "assistant", "content": "ok" }, "finish_reason": "stop" }],
		"usage": { "prompt_tokens": 10, "completion_tokens": 5, "prompt_cost": 0.1, "completion_cost": 0.2 }
	});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let mut params = ChatCompletionParams::new(&[Message::user("hi")], "test-model", 10);
	params.max_retries = 0;
	let response = chat_completion(
		OpenAiCompatConfig {
			provider_name: "nvidia",
			usage_fallback_cost: None,
			use_response_cost: true,
			enforces_response_schema: false,
			supports_required_tool_choice: false,
			supports_parallel_tool_calls: true,
			cache_marker: None,
		},
		"mock-key".to_owned(),
		mock.url.clone(),
		params,
	)
	.await
	.unwrap();
	let cost = response.exchange.usage.expect("usage").cost.expect("cost");
	assert!((cost - 0.3).abs() < 1e-12, "unexpected cost: {cost}");
}

/// A local server's tool-call turn keeps its reasoning details in the unified
/// tool-call meta, so a later turn can replay them.
#[tokio::test]
async fn a_local_server_keeps_reasoning_details_on_its_tool_calls() {
	use crate::test_support::mock_http::MockHttp;
	let body = serde_json::json!({
		"choices": [{
			"index": 0,
			"message": {
				"role": "assistant",
				"content": null,
				"reasoning_details": [{"type": "reasoning.text", "text": "why"}],
				"tool_calls": [
					{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
				]
			},
			"finish_reason": "tool_calls"
		}]
	});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let mut params = ChatCompletionParams::new(&[Message::user("go")], "test-model", 10);
	params.max_retries = 0;
	let response = chat_completion(
		OpenAiCompatConfig {
			provider_name: "local",
			usage_fallback_cost: None,
			use_response_cost: false,
			enforces_response_schema: false,
			supports_required_tool_choice: false,
			supports_parallel_tool_calls: true,
			cache_marker: None,
		},
		String::new(),
		mock.url.clone(),
		params,
	)
	.await
	.unwrap();
	assert_eq!(response.thinking.unwrap().content, "why");
	let stored = &response.exchange.response["tool_calls"][0]["meta"]["reasoning_details"];
	assert_eq!(stored, &serde_json::json!([{"type": "reasoning.text", "text": "why"}]));
}

#[test]
#[serial_test::serial]
fn a_blank_api_url_falls_back_to_the_default() {
	for blank in ["", "  "] {
		let _env = EnvGuard::new().set("OCTOLIB_COMPAT_TEST_API_URL", blank);
		assert_eq!(
			get_api_url("OCTOLIB_COMPAT_TEST_API_URL", "https://provider.example"),
			"https://provider.example"
		);
	}
}
