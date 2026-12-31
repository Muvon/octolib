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
use crate::llm::types::{FunctionDefinition, StructuredOutputRequest};
use crate::test_support::env::EnvGuard;

#[test]
fn test_supports_model() {
	let provider = TogetherProvider::new();
	assert!(provider.supports_model("meta-llama/Llama-3.3-70B-Instruct-Turbo"));
	assert!(provider.supports_model("moonshotai/Kimi-K2.5"));
	assert!(provider.supports_model("any-model-name"));
	assert!(!provider.supports_model(""));
}

#[test]
fn only_live_verified_models_enforce_a_response_schema() {
	let provider = TogetherProvider::new();
	for model in [
		"deepseek-ai/DeepSeek-V4.1-Flash",
		"thinkingmachines/Inkling",
		"MiniMaxAI/MiniMax-M3",
		"openai/gpt-oss-120b",
	] {
		assert!(provider.enforces_response_schema(model), "{model}");
	}
	for model in ["moonshotai/Kimi-K3", "Qwen/Qwen3.7-Plus", "unknown/model"] {
		assert!(!provider.enforces_response_schema(model), "{model}");
	}
}

#[test]
fn current_serverless_pricing_uses_together_rates() {
	let provider = TogetherProvider::new();

	let qwen_max = provider.get_model_pricing("Qwen/Qwen3.7-Max").unwrap();
	assert_eq!(qwen_max.input_price_per_1m, 2.50);
	assert_eq!(qwen_max.cache_read_price_per_1m, 0.50);
	assert_eq!(qwen_max.output_price_per_1m, 7.50);
}

#[test]
fn newly_listed_serverless_models_use_together_rates() {
	let provider = TogetherProvider::new();

	let glm = provider.get_model_pricing("zai-org/GLM-5.3").unwrap();
	assert_eq!(glm.input_price_per_1m, 1.26);
	assert_eq!(glm.cache_read_price_per_1m, 0.234);
	assert_eq!(glm.output_price_per_1m, 3.96);
	assert_eq!(provider.get_max_input_tokens("zai-org/GLM-5.3"), 1_048_575);

	let glm_flash = provider.get_model_pricing("zai-org/GLM-5.3-Flash").unwrap();
	assert_eq!(glm_flash.input_price_per_1m, 0.15);
	assert_eq!(glm_flash.cache_read_price_per_1m, 0.03);
	assert_eq!(glm_flash.output_price_per_1m, 0.50);
	assert_eq!(provider.get_max_input_tokens("zai-org/GLM-5.3-Flash"), 1_048_575);

	let qwen_flash = provider.get_model_pricing("Qwen/Qwen3.8-Flash").unwrap();
	assert_eq!(qwen_flash.input_price_per_1m, 0.15);
	assert_eq!(qwen_flash.output_price_per_1m, 0.47);
	assert_eq!(provider.get_max_input_tokens("Qwen/Qwen3.8-Flash"), 1_000_000);

	let deepseek = provider.get_model_pricing("deepseek-ai/DeepSeek-V4.1-Flash").unwrap();
	assert_eq!(deepseek.input_price_per_1m, 0.30);
	assert_eq!(deepseek.cache_read_price_per_1m, 0.006);
	assert_eq!(deepseek.output_price_per_1m, 1.20);
	assert_eq!(
		provider.get_max_input_tokens("deepseek-ai/DeepSeek-V4.1-Flash"),
		1_000_000
	);

	let gpt_oss = provider.get_model_pricing("openai/gpt-oss-120b").unwrap();
	assert_eq!(gpt_oss.input_price_per_1m, 0.15);
	assert_eq!(gpt_oss.output_price_per_1m, 0.60);
	assert_eq!(provider.get_max_input_tokens("openai/gpt-oss-120b"), 131_072);

	let qwen_9b = provider.get_model_pricing("Qwen/Qwen3.5-9B").unwrap();
	assert_eq!(qwen_9b.input_price_per_1m, 0.17);
	assert_eq!(qwen_9b.output_price_per_1m, 0.25);
	assert_eq!(provider.get_max_input_tokens("Qwen/Qwen3.5-9B"), 262_144);

	let muse = provider.get_model_pricing("meta-models/Muse-Glimmer-30B").unwrap();
	assert_eq!(muse.input_price_per_1m, 0.35);
	assert_eq!(muse.cache_read_price_per_1m, 0.04);
	assert_eq!(muse.output_price_per_1m, 1.50);
	assert_eq!(provider.get_max_input_tokens("meta-models/Muse-Glimmer-30B"), 131_072);

	let bonsai = provider.get_model_pricing("Prism-ML/Ternary-Bonsai-27B").unwrap();
	assert_eq!(bonsai.input_price_per_1m, 0.0);
	assert_eq!(bonsai.output_price_per_1m, 0.0);
	assert_eq!(provider.get_max_input_tokens("Prism-ML/Ternary-Bonsai-27B"), 262_144);
}

#[test]
fn deepseek_v4_1_flash_1017_snapshot_uses_together_rates() {
	let provider = TogetherProvider::new();
	// https://docs.together.ai/docs/inference-models
	let pricing = provider
		.get_model_pricing("deepseek-ai/DeepSeek-V4.1-Flash-1017")
		.unwrap();
	assert_eq!(pricing.input_price_per_1m, 0.30);
	assert_eq!(pricing.cache_read_price_per_1m, 0.006);
	assert_eq!(pricing.output_price_per_1m, 1.20);
	assert_eq!(
		provider.get_max_input_tokens("deepseek-ai/DeepSeek-V4.1-Flash-1017"),
		1_000_000
	);
}

#[test]
fn deepseek_v4_1_flash_1017_fast_costs_more_than_the_standard_snapshot() {
	let provider = TogetherProvider::new();
	// https://www.together.ai/pricing (2026-12-05)
	let pricing = provider
		.get_model_pricing("deepseek-ai/DeepSeek-V4.1-Flash-1017-fast")
		.unwrap();
	assert_eq!(pricing.input_price_per_1m, 0.60);
	assert_eq!(pricing.cache_read_price_per_1m, 0.012);
	assert_eq!(pricing.output_price_per_1m, 2.40);
}

#[test]
fn deepseek_v4_1_flash_1017_spot_costs_less_than_the_standard_snapshot() {
	let provider = TogetherProvider::new();
	// https://docs.together.ai/docs/changelog (2026-12-10)
	let pricing = provider
		.get_model_pricing("deepseek-ai/DeepSeek-V4.1-Flash-1017-spot")
		.unwrap();
	assert_eq!(pricing.input_price_per_1m, 0.20);
	assert_eq!(pricing.cache_read_price_per_1m, 0.004);
	assert_eq!(pricing.output_price_per_1m, 0.80);
}

#[test]
fn deepseek_v4_1_flash_1214_routes_use_together_rates() {
	let provider = TogetherProvider::new();
	// Pricing page and /v1/models, 2026-12-16
	for (model, input, output, cache_read) in [
		("deepseek-ai/DeepSeek-V4.1-Flash-1214", 0.24, 0.96, 0.0048),
		("deepseek-ai/DeepSeek-V4.1-Flash-1214-spot", 0.075, 0.30, 0.0015),
		("deepseek-ai/DeepSeek-V4.1-Flash-1214-fast", 0.48, 1.92, 0.0096),
	] {
		let pricing = provider.get_model_pricing(model).unwrap();
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, cache_read, "{model}");
		assert_eq!(provider.get_max_input_tokens(model), 1_000_000, "{model}");
	}
}

#[test]
fn kimi_k3_1_pro_is_priced_below_kimi_k3() {
	let provider = TogetherProvider::new();
	// https://www.together.ai/pricing (2026-12-05)
	let pricing = provider.get_model_pricing("moonshotai/Kimi-K3.1-Pro").unwrap();
	assert_eq!(pricing.input_price_per_1m, 2.00);
	assert_eq!(pricing.cache_read_price_per_1m, 0.20);
	assert_eq!(pricing.output_price_per_1m, 10.00);
	assert_eq!(provider.get_max_input_tokens("moonshotai/Kimi-K3.1-Pro"), 1_048_576);
}

#[test]
fn inkling_2_small_is_priced_below_inkling() {
	let provider = TogetherProvider::new();
	// https://www.together.ai/pricing (2026-12-05)
	let pricing = provider.get_model_pricing("thinkingmachines/Inkling-2-Small").unwrap();
	assert_eq!(pricing.input_price_per_1m, 0.30);
	assert_eq!(pricing.cache_read_price_per_1m, 0.03);
	assert_eq!(pricing.output_price_per_1m, 1.00);
	assert_eq!(
		provider.get_max_input_tokens("thinkingmachines/Inkling-2-Small"),
		1_048_576
	);
}

#[test]
fn tev1_4b_experimental_uses_together_rates() {
	let provider = TogetherProvider::new();
	// https://www.together.ai/models/tev1-4b-experimental — no function calling
	// or structured outputs, so it must not be schema-trusted.
	let pricing = provider.get_model_pricing("Tev1-4B-experimental").unwrap();
	assert_eq!(pricing.input_price_per_1m, 0.042);
	assert_eq!(pricing.output_price_per_1m, 0.00);
	assert_eq!(provider.get_max_input_tokens("Tev1-4B-experimental"), 32_768);
	assert!(!provider.enforces_response_schema("Tev1-4B-experimental"));
}
#[test]
fn october_changelog_models_use_together_rates() {
	let provider = TogetherProvider::new();
	// https://docs.together.ai/docs/serverless-models (Dec 31, 2026); Beam's rate is
	// from https://www.together.ai/pricing (Dec 5, 2026).
	let m31 = provider.get_model_pricing("MiniMaxAI/MiniMax-M3.1-Flash").unwrap();
	assert_eq!(m31.input_price_per_1m, 0.15);
	assert_eq!(m31.cache_read_price_per_1m, 0.015);
	assert_eq!(m31.output_price_per_1m, 0.60);
	assert_eq!(provider.get_max_input_tokens("MiniMaxAI/MiniMax-M3.1-Flash"), 1_048_576);

	let muse = provider
		.get_model_pricing("meta-models/Muse-Spark-Open-816B-A42B")
		.unwrap();
	assert_eq!(muse.input_price_per_1m, 1.25);
	assert_eq!(muse.output_price_per_1m, 4.25);
	assert_eq!(
		provider.get_max_input_tokens("meta-models/Muse-Spark-Open-816B-A42B"),
		1_048_576
	);

	let beam = provider.get_model_pricing("reflection/Beam-1.0-501B-A23B").unwrap();
	assert_eq!(beam.input_price_per_1m, 0.40);
	assert_eq!(beam.cache_read_price_per_1m, 0.04);
	assert_eq!(beam.output_price_per_1m, 1.20);
	assert_eq!(
		provider.get_max_input_tokens("reflection/Beam-1.0-501B-A23B"),
		1_048_576
	);

	let nemotron = provider
		.get_model_pricing("nvidia/NVIDIA-Nemotron-3.5-Super-VL")
		.unwrap();
	assert_eq!(nemotron.input_price_per_1m, 0.15);
	assert_eq!(nemotron.output_price_per_1m, 0.50);
	assert_eq!(
		provider.get_max_input_tokens("nvidia/NVIDIA-Nemotron-3.5-Super-VL"),
		262_144
	);
	assert_eq!(
		provider.get_max_input_tokens("ricursive-ai/Ripple-65B-Preview"),
		131_072
	);
}

#[test]
fn retired_serverless_models_leave_together_table() {
	assert!(together_model_pricing("moonshotai/Kimi-K2.7-Code").is_none());
	assert!(together_model_context("moonshotai/Kimi-K2.7-Code").is_none());
	assert!(together_model_pricing("deepseek-ai/DeepSeek-V4-Pro").is_none());
	assert!(together_model_context("deepseek-ai/DeepSeek-V4-Pro").is_none());
	assert!(together_model_pricing("deepseek-ai/DeepSeek-V4-Pro-0813").is_some());
}

#[test]
fn test_extract_thinking_reasoning_field() {
	let (thinking, content) = extract_thinking("the answer is 42", Some("let me think...".to_string()));
	assert_eq!(thinking.unwrap().content, "let me think...");
	assert_eq!(content, "the answer is 42"); // content untouched
}

#[test]
fn test_extract_thinking_think_tags() {
	let (thinking, content) = extract_thinking("<think>internal</think>visible answer", None);
	assert_eq!(thinking.unwrap().content, "internal");
	assert_eq!(content, "visible answer"); // tags stripped
}

#[test]
fn test_extract_thinking_none() {
	let (thinking, content) = extract_thinking("plain answer", None);
	assert!(thinking.is_none());
	assert_eq!(content, "plain answer");
	// empty/whitespace reasoning is ignored
	let (thinking, _) = extract_thinking("x", Some("  ".to_string()));
	assert!(thinking.is_none());
}

#[test]
fn tool_images_follow_tool_results_without_losing_call_association() {
	let messages = [shared::tests::tool_image_message("")];
	let value = serde_json::to_value(convert_messages(&messages).unwrap()).unwrap();
	assert_eq!(value[0]["role"], "tool");
	assert_eq!(value[0]["tool_call_id"], "call_image");
	assert_eq!(value[0]["content"], "");
	assert_eq!(value[1]["role"], "user");
	assert_eq!(
		value[1]["content"][1]["image_url"]["url"],
		"data:image/png;base64,aW1hZ2U="
	);
}

fn reasoning_request(model: &str, effort: Option<ReasoningEffort>) -> serde_json::Value {
	let mut body = serde_json::json!({ "model": model });
	apply_reasoning_effort(&mut body, model, effort);
	body
}

#[test]
fn unset_effort_sends_no_reasoning_fields() {
	let body = reasoning_request("moonshotai/Kimi-K3", None);
	assert!(body.get("reasoning_effort").is_none());
	assert!(body.get("reasoning").is_none());
}

#[test]
fn reasoning_off_disables_thinking_on_hybrid_models() {
	for model in [
		"moonshotai/Kimi-K3",
		"deepseek-ai/DeepSeek-V4-Pro-0813",
		"deepseek-ai/DeepSeek-V4.1-Flash",
		"zai-org/GLM-5.2",
		"MiniMaxAI/MiniMax-M3",
		"Qwen/Qwen3.6-Plus",
		"Qwen/Qwen3.5-9B",
	] {
		let body = reasoning_request(model, Some(ReasoningEffort::None));
		assert_eq!(body["reasoning"], serde_json::json!({ "enabled": false }), "{model}");
		assert!(body.get("reasoning_effort").is_none(), "{model}");
	}
}

#[test]
fn reasoning_off_runs_glm_5_3_at_low_and_leaves_gpt_oss_alone() {
	// GLM-5.3 cannot stop thinking; low is the documented closest equivalent.
	for model in ["zai-org/GLM-5.3", "zai-org/GLM-5.3-Flash"] {
		let body = reasoning_request(model, Some(ReasoningEffort::None));
		assert_eq!(body["reasoning_effort"], "low", "{model}");
		assert!(body.get("reasoning").is_none(), "{model}");
	}
	// GPT-OSS cannot be disabled and has no switch: nothing is sent.
	let body = reasoning_request("openai/gpt-oss-120b", Some(ReasoningEffort::None));
	assert!(body.get("reasoning_effort").is_none());
	assert!(body.get("reasoning").is_none());
}

#[test]
fn effort_levels_follow_each_model_ladder() {
	let effort =
		|model: &str, level: ReasoningEffort| reasoning_request(model, Some(level))["reasoning_effort"].clone();

	// Kimi K3 and GLM-5.3: low|medium|high|max; xhigh floors to high.
	for model in ["moonshotai/Kimi-K3", "zai-org/GLM-5.3"] {
		assert_eq!(effort(model, ReasoningEffort::Low), "low");
		assert_eq!(effort(model, ReasoningEffort::Medium), "medium");
		assert_eq!(effort(model, ReasoningEffort::High), "high");
		assert_eq!(effort(model, ReasoningEffort::XHigh), "high");
		assert_eq!(effort(model, ReasoningEffort::Max), "max");
	}

	// DeepSeek V4 Pro: high|max only.
	let deepseek = "deepseek-ai/DeepSeek-V4-Pro-0813";
	assert_eq!(effort(deepseek, ReasoningEffort::Low), "high");
	assert_eq!(effort(deepseek, ReasoningEffort::High), "high");
	assert_eq!(effort(deepseek, ReasoningEffort::XHigh), "max");
	assert_eq!(effort(deepseek, ReasoningEffort::Max), "max");

	// DeepSeek V4.1 Flash: low|high|xhigh|max; medium floors to low.
	let flash = "deepseek-ai/DeepSeek-V4.1-Flash";
	assert_eq!(effort(flash, ReasoningEffort::Low), "low");
	assert_eq!(effort(flash, ReasoningEffort::Medium), "low");
	assert_eq!(effort(flash, ReasoningEffort::High), "high");
	assert_eq!(effort(flash, ReasoningEffort::XHigh), "xhigh");
	assert_eq!(effort(flash, ReasoningEffort::Max), "max");

	// GPT-OSS tops out at high.
	let gpt_oss = "openai/gpt-oss-120b";
	assert_eq!(effort(gpt_oss, ReasoningEffort::Medium), "medium");
	assert_eq!(effort(gpt_oss, ReasoningEffort::Max), "high");

	// Undocumented models keep the OpenAI low|medium|high ladder.
	assert_eq!(effort("Qwen/Qwen3.8-Flash", ReasoningEffort::Max), "high");
	let body = reasoning_request("Qwen/Qwen3.8-Flash", Some(ReasoningEffort::None));
	assert!(body.get("reasoning_effort").is_none());
	assert!(body.get("reasoning").is_none());
}

#[test]
fn test_together_model_pricing_known_and_unknown() {
	let priced = together_model_pricing("Qwen/Qwen3.7-Max").unwrap();
	assert!((priced.input_price_per_1m - 2.50).abs() < 1e-9);
	assert!((priced.output_price_per_1m - 7.50).abs() < 1e-9);
	assert!((priced.cache_read_price_per_1m - 0.50).abs() < 1e-9);
	// Free model prices at zero.
	let free = together_model_pricing("Prism-ML/Ternary-Bonsai-27B").unwrap();
	assert_eq!(free.input_price_per_1m, 0.0);
	assert_eq!(free.output_price_per_1m, 0.0);
	assert!(together_model_pricing("unknown/model").is_none());
}

#[test]
fn test_together_model_context_families() {
	assert_eq!(together_model_context("ThinkingMachines/Inkling-Base"), Some(524_288));
	assert_eq!(together_model_context("MiniMaxAI/MiniMax-M3"), Some(524_288));
	assert_eq!(together_model_context("moonshotai/kimi-k3"), Some(1_048_576));
	assert_eq!(together_model_context("zai-org/glm-5.3"), Some(1_048_575));
	assert_eq!(
		together_model_context("thinkingmachines/inkling-2-small"),
		Some(1_048_576)
	);
	assert_eq!(together_model_context("qwen/qwen3.8-flash"), Some(1_000_000));
	assert_eq!(together_model_context("openai/gpt-oss-120b"), Some(131_072));
	assert_eq!(together_model_context("totally/unknown"), None);
}

#[test]
fn test_together_apply_reasoning_effort_families() {
	let mut body = serde_json::json!({});
	apply_reasoning_effort(&mut body, "moonshotai/kimi-k3", Some(ReasoningEffort::None));
	assert_eq!(body["reasoning"]["enabled"], false);

	// GLM-5.3 cannot stop thinking: None floors to low.
	let mut body = serde_json::json!({});
	apply_reasoning_effort(&mut body, "zai-org/glm-5.3", Some(ReasoningEffort::None));
	assert_eq!(body["reasoning_effort"], "low");

	// GPT-OSS has no off switch: nothing is sent.
	let mut body = serde_json::json!({});
	apply_reasoning_effort(&mut body, "openai/gpt-oss-120b", Some(ReasoningEffort::None));
	assert!(body.as_object().unwrap().is_empty());

	// Max passes through on Kimi K3 and GLM-5.3.
	let mut body = serde_json::json!({});
	apply_reasoning_effort(&mut body, "moonshotai/kimi-k3", Some(ReasoningEffort::Max));
	assert_eq!(body["reasoning_effort"], "max");

	// DeepSeek V4 Pro: only high and max; lower levels floor to high.
	let mut body = serde_json::json!({});
	apply_reasoning_effort(&mut body, "deepseek-ai/deepseek-v4-pro", Some(ReasoningEffort::Low));
	assert_eq!(body["reasoning_effort"], "high");
	let mut body = serde_json::json!({});
	apply_reasoning_effort(&mut body, "deepseek-ai/deepseek-v4-pro", Some(ReasoningEffort::XHigh));
	assert_eq!(body["reasoning_effort"], "max");

	// Hybrid models turn thinking off with the reasoning switch.
	let mut body = serde_json::json!({});
	apply_reasoning_effort(&mut body, "minimaxai/minimax-m3", Some(ReasoningEffort::None));
	assert_eq!(body["reasoning"]["enabled"], false);

	// Other models use the generic ladder; XHigh collapses to high.
	let mut body = serde_json::json!({});
	apply_reasoning_effort(&mut body, "some/other-model", Some(ReasoningEffort::XHigh));
	assert_eq!(body["reasoning_effort"], "high");

	// No effort requested: nothing is sent.
	let mut body = serde_json::json!({});
	apply_reasoning_effort(&mut body, "moonshotai/kimi-k3", None);
	assert!(body.as_object().unwrap().is_empty());
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_via_mock_http_merges_sse_stream_and_prices_from_table() {
	// Together answers as an SSE stream; the provider folds `data:` chunks.
	let body = concat!(
		"data: {\"id\":\"t-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"together \"},\"finish_reason\":null}]}\n\n",
		"data: {\"id\":\"t-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"mocked answer\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":7,\"total_tokens\":19}}\n\n",
		"data: [DONE]\n\n"
	);
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("TOGETHER_API_URL", mock.url.clone());

	let provider = TogetherProvider::new();
	let params = ChatCompletionParams::new(&[], "Qwen/Qwen3.8-Flash", 10).with_api_key("mock-key".to_owned());
	let response = provider.chat_completion(params).await.expect("mock completion");

	// Deltas from both chunks are concatenated.
	assert_eq!(response.content, "together mocked answer");
	let usage = response.exchange.usage.expect("usage present");
	assert_eq!(usage.input_tokens, 12);
	assert_eq!(usage.output_tokens, 7);
	assert!(usage.cost.unwrap_or(0.0) > 0.0, "cost computed from the pricing table");

	let requests = mock.requests();
	let req_body: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(req_body["model"], "Qwen/Qwen3.8-Flash");
	for field in ["temperature", "top_p", "top_k"] {
		assert!(req_body.get(field).is_none(), "{field} must not be sent");
	}
}

#[tokio::test]
#[serial_test::serial]
async fn stream_without_usage_reports_no_usage_instead_of_zero_cost() {
	let body = concat!(
		"data: {\"id\":\"t-2\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"no usage\"},\"finish_reason\":\"stop\"}]}\n\n",
		"data: [DONE]\n\n"
	);
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("TOGETHER_API_URL", mock.url.clone());

	let provider = TogetherProvider::new();
	let params = ChatCompletionParams::new(&[], "Qwen/Qwen3.8-Flash", 10).with_api_key("mock-key".to_owned());
	let response = provider.chat_completion(params).await.expect("mock completion");

	assert_eq!(response.content, "no usage");
	assert!(response.exchange.usage.is_none());
}
/// What the provider says about itself before any call, and where an unlisted
/// model's context and price come from.
#[test]
#[serial_test::serial]
fn the_provider_states_its_contract() {
	let provider = TogetherProvider::new();
	assert_eq!(provider.name(), "together");
	assert!(provider.supports_caching("Qwen/Qwen3.8-Flash"));

	// A model Together does not list falls back to the reference tables.
	assert_eq!(provider.get_max_input_tokens("Qwen/Qwen3.7-Flash"), 1_000_000);
	assert_eq!(
		provider
			.get_model_pricing("Qwen/Qwen3.7-Flash")
			.unwrap()
			.input_price_per_1m,
		0.03
	);
	// A model listed nowhere gets the documented fallback.
	assert_eq!(provider.get_max_input_tokens("made-up/unlisted-model-xyz"), 262_144);

	let _missing = EnvGuard::new().remove(TOGETHER_API_KEY_ENV);
	let error = provider.get_api_key().unwrap_err();
	assert!(error.to_string().contains("TOGETHER_API_KEY"), "{error}");

	let _present = EnvGuard::new().set(TOGETHER_API_KEY_ENV, "from-env");
	assert_eq!(provider.get_api_key().unwrap(), "from-env");
}

/// Together always streams, sorts the tools it is given, and takes a strict
/// schema only with the marker and the closed objects it needs.
#[tokio::test]
#[serial_test::serial]
async fn tools_and_a_strict_schema_reach_together_in_request_shape() {
	let body = "data: {\"id\":\"t-4\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("TOGETHER_API_URL", mock.url.clone());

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
	let schema = serde_json::json!({
		"type": "object",
		"properties": { "outer": { "type": "object", "properties": { "n": { "type": "integer" } } } }
	});

	let json_mode = ChatCompletionParams::new(&[Message::user("go")], "moonshotai/Kimi-K3", 64)
		.with_tools(tools.clone())
		.with_structured_output(StructuredOutputRequest::json())
		.with_api_key("mock-key".to_owned());
	TogetherProvider::new().chat_completion(json_mode).await.unwrap();

	let strict = ChatCompletionParams::new(&[Message::user("go")], "moonshotai/Kimi-K3", 64)
		.with_tools(tools)
		.with_structured_output(StructuredOutputRequest::json_schema(schema).with_strict_mode())
		.with_reasoning_effort(ReasoningEffort::Max)
		.with_api_key("mock-key".to_owned());
	let response = TogetherProvider::new().chat_completion(strict).await.unwrap();
	assert_eq!(response.content, "ok");

	let requests = mock.requests();
	assert_eq!(requests.len(), 2);
	let json_mode_request: serde_json::Value = serde_json::from_str(&requests[0].body).unwrap();
	assert_eq!(
		json_mode_request["response_format"],
		serde_json::json!({"type": "json_object"})
	);

	let request: serde_json::Value = serde_json::from_str(&requests[1].body).unwrap();
	assert_eq!(request["stream"], true);
	assert_eq!(request["stream_options"], serde_json::json!({"include_usage": true}));
	assert_eq!(request["max_tokens"], 64);
	assert_eq!(request["messages"][0]["content"], "go");
	assert_eq!(request["tools"][0]["function"]["name"], "alpha");
	assert_eq!(request["tools"][1]["function"]["name"], "zeta");
	assert_eq!(request["tool_choice"], "auto");
	assert_eq!(request["reasoning_effort"], "max");
	assert_eq!(request["response_format"]["type"], "json_schema");
	assert_eq!(request["response_format"]["json_schema"]["strict"], true);
	let sent = &request["response_format"]["json_schema"]["schema"];
	assert_eq!(sent["additionalProperties"], false);
	assert_eq!(sent["properties"]["outer"]["additionalProperties"], false);
}

/// A replayed tool-call turn goes back as function calls with string arguments,
/// and a result keeps the id and name the model needs to match it.
#[test]
fn an_assistant_tool_call_turn_is_sent_back_as_function_calls() {
	let mut assistant = Message::assistant("calling");
	assistant.tool_calls = Some(serde_json::json!([
		{"id": "call_1", "name": "lookup", "arguments": {"n": 1}}
	]));
	let mut silent = Message::assistant("");
	silent.tool_calls = Some(serde_json::json!([
		{"id": "call_2", "name": "fetch", "arguments": {}}
	]));
	let messages = [
		Message::user("go"),
		assistant,
		Message::tool("42", "call_1", "lookup"),
		silent,
	];
	let value = serde_json::to_value(convert_messages(&messages).unwrap()).unwrap();

	// A text-only turn stays a plain string.
	assert_eq!(value[0]["content"], "go");
	assert_eq!(value[1]["role"], "assistant");
	assert_eq!(value[1]["content"], "calling");
	assert_eq!(value[1]["tool_calls"][0]["id"], "call_1");
	assert_eq!(value[1]["tool_calls"][0]["type"], "function");
	assert_eq!(value[1]["tool_calls"][0]["function"]["name"], "lookup");
	// Arguments go back as a JSON string, never as a nested object.
	assert_eq!(value[1]["tool_calls"][0]["function"]["arguments"], "{\"n\":1}");
	assert_eq!(value[2]["role"], "tool");
	assert_eq!(value[2]["tool_call_id"], "call_1");
	assert_eq!(value[2]["name"], "lookup");
	assert_eq!(value[2]["content"], "42");
	// A turn with no text carries a null content, as OpenAI-compatible hosts expect.
	assert!(value[3]["content"].is_null());
	assert_eq!(value[3]["tool_calls"][0]["function"]["arguments"], "{}");
}

/// History that is not in the unified tool-call format is refused instead of
/// being sent as a call the model cannot read.
#[test]
fn a_tool_call_turn_that_is_not_unified_tool_calls_is_refused() {
	let mut assistant = Message::assistant("");
	assistant.tool_calls = Some(serde_json::json!([{"id": "call_1"}]));
	let error = convert_messages(&[assistant]).unwrap_err();
	assert!(
		error.to_string().contains("tool_calls must be Vec<GenericToolCall>"),
		"{error}"
	);
}

/// Inline images and both kinds of video become content parts; a URL image is
/// left out, because Together only takes inline image data.
#[test]
fn media_turns_become_content_parts() {
	use crate::llm::types::{ImageAttachment, ImageData, SourceType, VideoAttachment, VideoData};
	let image = |data: ImageData| ImageAttachment {
		data,
		media_type: "image/png".to_owned(),
		source_type: SourceType::Url,
		dimensions: None,
		size_bytes: None,
	};
	let video = |data: VideoData| VideoAttachment {
		data,
		media_type: "video/mp4".to_owned(),
		source_type: SourceType::Url,
		dimensions: None,
		size_bytes: None,
		duration_secs: None,
	};
	let message = Message::user("watch")
		.with_images(vec![
			image(ImageData::Base64("aW1n".to_owned())),
			image(ImageData::Url("https://example.com/a.png".to_owned())),
		])
		.with_videos(vec![
			video(VideoData::Base64("dmlk".to_owned())),
			video(VideoData::Url("https://example.com/clip.mp4".to_owned())),
		]);
	let value = serde_json::to_value(convert_messages(&[message]).unwrap()).unwrap();
	let parts = value[0]["content"].as_array().unwrap();
	assert_eq!(parts.len(), 4);
	assert_eq!(parts[0], serde_json::json!({"type": "text", "text": "watch"}));
	assert_eq!(parts[1]["image_url"]["url"], "data:image/png;base64,aW1n");
	assert_eq!(parts[2]["video_url"]["url"], "data:video/mp4;base64,dmlk");
	assert_eq!(parts[3]["video_url"]["url"], "https://example.com/clip.mp4");
}

/// A rate-limited attempt is retried; a request the host refuses outright is
/// reported with its status and never sent again.
#[tokio::test]
#[serial_test::serial]
async fn a_rate_limited_request_is_retried_and_a_client_error_is_not() {
	let answered = "data: {\"id\":\"t-5\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"second try\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
	let mock = crate::test_support::mock_http::MockHttp::start(vec![
		(429, "{\"error\":\"slow down\"}".to_string()),
		(200, answered.to_string()),
	]);
	let _env = EnvGuard::new().set("TOGETHER_API_URL", mock.url.clone());
	let mut params = ChatCompletionParams::new(&[], "Qwen/Qwen3.8-Flash", 10).with_api_key("mock-key".to_owned());
	params.max_retries = 1;
	params.retry_timeout = std::time::Duration::from_millis(1);
	let response = TogetherProvider::new().chat_completion(params).await.unwrap();
	assert_eq!(response.content, "second try");
	assert_eq!(mock.requests().len(), 2);

	let mock = crate::test_support::mock_http::MockHttp::start(vec![(400, "{\"error\":\"bad model\"}".to_string())]);
	let _env = EnvGuard::new().set("TOGETHER_API_URL", mock.url.clone());
	let mut params = ChatCompletionParams::new(&[], "Qwen/Qwen3.8-Flash", 10).with_api_key("mock-key".to_owned());
	params.max_retries = 1;
	params.retry_timeout = std::time::Duration::from_millis(1);
	let error = TogetherProvider::new().chat_completion(params).await.unwrap_err();
	assert!(error.to_string().contains("Together.ai API error 400"), "{error}");
	assert_eq!(mock.requests().len(), 1);
}

/// A streamed tool-call turn keeps both parallel calls, their split arguments,
/// the reasoning, and the cached part of the prompt.
#[tokio::test]
#[serial_test::serial]
async fn a_streamed_tool_call_turn_is_parsed_and_priced_with_cache_reads() {
	let body = concat!(
		"data: {\"id\":\"t-3\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"abcd\",\"tool_calls\":[",
		"{\"index\":0,\"id\":\"call_a\",\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"n\\\":\"}},",
		"{\"index\":1,\"id\":\"call_b\",\"type\":\"function\",\"function\":{\"name\":\"fetch\",\"arguments\":\"{}\"}}",
		"]},\"finish_reason\":null}]}\n\n",
		"data: {\"id\":\"t-3\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"1}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
		"data: {\"id\":\"t-3\",\"choices\":[],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":20,\"total_tokens\":1020,\"prompt_tokens_details\":{\"cached_tokens\":400}}}\n\n",
		"data: [DONE]\n\n"
	);
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("TOGETHER_API_URL", mock.url.clone());

	let params =
		ChatCompletionParams::new(&[Message::user("go")], "Qwen/Qwen3.8-Flash", 10).with_api_key("mock-key".to_owned());
	let response = TogetherProvider::new().chat_completion(params).await.unwrap();

	assert_eq!(response.id.as_deref(), Some("t-3"));
	assert_eq!(response.finish_reason.as_deref(), Some("tool_calls"));
	assert_eq!(response.thinking.unwrap().content, "abcd");
	let calls = response.tool_calls.expect("tool calls");
	assert_eq!(calls.len(), 2);
	assert_eq!(calls[0].id, "call_a");
	assert_eq!(calls[0].name, "lookup");
	assert_eq!(calls[0].arguments, serde_json::json!({"n": 1}));
	assert_eq!(calls[1].arguments, serde_json::json!({}));

	let usage = response.exchange.usage.expect("usage");
	// The cached part of the prompt is not counted as fresh input.
	assert_eq!(
		(usage.input_tokens, usage.cache_read_tokens, usage.cache_write_tokens),
		(600, 400, 0)
	);
	// completion_tokens is the whole turn; the thinking estimate splits out of it.
	assert_eq!((usage.output_tokens, usage.reasoning_tokens), (19, 1));
	assert_eq!(usage.total_tokens, 1020);
	// 600 fresh + 400 cached at 0.15/M, 20 billed output at 0.47/M.
	let cost = usage.cost.expect("cost from the Together table");
	assert!((cost - 159.4e-6).abs() < 1e-9, "unexpected cost: {cost}");

	// The exchange log carries the calls back in unified format.
	assert_eq!(response.exchange.response["tool_calls"][0]["name"], "lookup");
	assert_eq!(response.exchange.response["usage"]["cached_tokens"], 400);
}

/// A host that answers a streamed request with a complete JSON body is read as
/// JSON; tool arguments that are not JSON are an error, never an empty call.
#[tokio::test]
#[serial_test::serial]
async fn a_complete_json_reply_with_unparsable_tool_arguments_is_an_error() {
	let reply = |arguments: &str| {
		serde_json::json!({
			"id": "t-6",
			"choices": [{
				"index": 0,
				"message": {
					"role": "assistant",
					"content": null,
					"tool_calls": [{
						"id": "call_1",
						"type": "function",
						"function": {"name": "lookup", "arguments": arguments}
					}]
				},
				"finish_reason": "tool_calls"
			}],
			"usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
		})
		.to_string()
	};

	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, reply("{\"n\":1}"))]);
	let _env = EnvGuard::new().set("TOGETHER_API_URL", mock.url.clone());
	let params = ChatCompletionParams::new(&[], "Qwen/Qwen3.8-Flash", 10).with_api_key("mock-key".to_owned());
	let response = TogetherProvider::new().chat_completion(params).await.unwrap();
	assert_eq!(response.tool_calls.unwrap()[0].arguments, serde_json::json!({"n": 1}));

	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, reply("not json"))]);
	let _env = EnvGuard::new().set("TOGETHER_API_URL", mock.url.clone());
	let params = ChatCompletionParams::new(&[], "Qwen/Qwen3.8-Flash", 10).with_api_key("mock-key".to_owned());
	assert!(TogetherProvider::new().chat_completion(params).await.is_err());
}
