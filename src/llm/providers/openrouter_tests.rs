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

fn catalog_fixture() -> Vec<CatalogModel> {
	serde_json::from_value::<CatalogResponse>(serde_json::json!({
		"data": [
			{
				"id": "google/gemini-3.5-flash-lite",
				"reasoning": {
					"mandatory": true,
					"default_enabled": true,
					"supported_efforts": ["high", "medium", "low", "minimal"],
					"default_effort": "minimal"
				}
			},
			{
				"id": "google/gemini-3.1-flash-lite",
				"reasoning": {
					"mandatory": false,
					"default_enabled": true,
					"supported_efforts": ["high", "medium", "low", "minimal"],
					"default_effort": "minimal"
				}
			},
			{
				"id": "deepseek/deepseek-v4.1-flash",
				"reasoning": {
					"mandatory": false,
					"default_enabled": true,
					"supported_efforts": ["max", "high", "low"],
					"default_effort": "high"
				}
			},
			{
				"id": "example/no-reasoning",
				"reasoning": null
			},
			{
				"id": "liquid/lfm-2.5-24b-a2b",
				"reasoning": {
					"mandatory": true
				}
			},
			{
				"id": "example/optional-reasoning-without-levels",
				"reasoning": {
					"mandatory": false
				}
			},
			{
				"id": "example/malformed-reasoning",
				"reasoning": {
					"mandatory": "unknown",
					"supported_efforts": "high"
				}
			}
		]
	}))
	.unwrap()
	.data
}

#[test]
fn catalog_effort_none_uses_mandatory_minimum_or_disables_reasoning() {
	let catalog = catalog_fixture();
	let mandatory = catalog_model(&catalog, "google/gemini-3.5-flash-lite").unwrap();
	assert_eq!(
		select_effort(mandatory, ReasoningEffort::None),
		Some(ReasoningSelection::Effort("minimal"))
	);

	let optional = catalog_model(&catalog, "google/gemini-3.1-flash-lite").unwrap();
	assert_eq!(
		select_effort(optional, ReasoningEffort::None),
		Some(ReasoningSelection::Disabled)
	);
}

#[test]
fn catalog_without_effort_levels_omits_or_disables_reasoning() {
	let catalog = catalog_fixture();
	assert_eq!(catalog.len(), 7);
	assert!(catalog_model(&catalog, "example/malformed-reasoning")
		.unwrap()
		.reasoning
		.is_none());

	let mut mandatory = serde_json::json!({});
	apply_reasoning_effort(
		&mut mandatory,
		Some(&catalog),
		"liquid/lfm-2.5-24b-a2b",
		ReasoningEffort::None,
	);
	assert_eq!(mandatory, serde_json::json!({}));

	let mut optional = serde_json::json!({});
	apply_reasoning_effort(
		&mut optional,
		Some(&catalog),
		"example/optional-reasoning-without-levels",
		ReasoningEffort::None,
	);
	assert_eq!(optional, serde_json::json!({"reasoning": {"enabled": false}}));

	let mut requested = serde_json::json!({});
	apply_reasoning_effort(
		&mut requested,
		Some(&catalog),
		"liquid/lfm-2.5-24b-a2b",
		ReasoningEffort::XHigh,
	);
	assert_eq!(requested, serde_json::json!({"reasoning_effort": "high"}));
}

#[test]
fn catalog_effort_maps_to_the_nearest_supported_level_ties_up() {
	let catalog = catalog_fixture();
	// low/high/max: the middle request lands on the middle level, not the lowest.
	let deepseek = catalog_model(&catalog, "deepseek/deepseek-v4.1-flash").unwrap();
	assert_eq!(
		select_effort(deepseek, ReasoningEffort::Medium),
		Some(ReasoningSelection::Effort("high"))
	);
	assert_eq!(
		select_effort(deepseek, ReasoningEffort::XHigh),
		Some(ReasoningSelection::Effort("max"))
	);
	// minimal..high: nothing above "high", so the top requests stay at it.
	let gemini = catalog_model(&catalog, "google/gemini-3.5-flash-lite").unwrap();
	assert_eq!(
		select_effort(gemini, ReasoningEffort::Max),
		Some(ReasoningSelection::Effort("high"))
	);
}

#[test]
fn catalog_lookup_strips_openrouter_routing_variant() {
	let catalog = catalog_fixture();
	assert_eq!(
		catalog_reasoning_selection(&catalog, "google/gemini-3.5-flash-lite:nitro", ReasoningEffort::None),
		Some(ReasoningSelection::Effort("minimal"))
	);
}

#[test]
fn absent_catalog_model_keeps_legacy_reasoning_mapping() {
	let catalog = catalog_fixture();
	let mut disabled = serde_json::json!({});
	apply_reasoning_effort(&mut disabled, Some(&catalog), "unknown/model", ReasoningEffort::None);
	assert_eq!(disabled, serde_json::json!({"reasoning": {"enabled": false}}));

	let mut capped = serde_json::json!({});
	apply_reasoning_effort(&mut capped, Some(&catalog), "unknown/model", ReasoningEffort::Max);
	assert_eq!(capped, serde_json::json!({"reasoning_effort": "high"}));
}

#[test]
fn null_supported_efforts_accepts_every_gateway_level() {
	// `supported_efforts: null` means all gateway efforts are accepted; it must
	// not drop the reasoning entry and with it the `mandatory` flag.
	let catalog = serde_json::from_value::<CatalogResponse>(serde_json::json!({
		"data": [
			{
				"id": "example/mandatory-any-effort",
				"reasoning": {"mandatory": true, "supported_efforts": null}
			},
			{
				"id": "example/optional-any-effort",
				"reasoning": {"mandatory": false, "supported_efforts": null}
			}
		]
	}))
	.unwrap()
	.data;

	let mandatory = catalog_model(&catalog, "example/mandatory-any-effort").unwrap();
	assert_eq!(mandatory.reasoning.as_ref().unwrap().supported_efforts, EFFORT_LADDER);
	assert_eq!(
		select_effort(mandatory, ReasoningEffort::None),
		Some(ReasoningSelection::Effort("minimal"))
	);
	assert_eq!(
		select_effort(mandatory, ReasoningEffort::Max),
		Some(ReasoningSelection::Effort("max"))
	);

	let optional = catalog_model(&catalog, "example/optional-any-effort").unwrap();
	assert_eq!(
		select_effort(optional, ReasoningEffort::None),
		Some(ReasoningSelection::Disabled)
	);
	assert_eq!(
		select_effort(optional, ReasoningEffort::XHigh),
		Some(ReasoningSelection::Effort("xhigh"))
	);
}

#[test]
fn october_2026_models_are_priced_on_the_aggregator_route() {
	let provider = OpenRouterProvider::new();

	let terra = provider
		.get_model_pricing("openai/gpt-6.1-terra")
		.expect("gpt-6.1-terra must be priced");
	assert_eq!(terra.input_price_per_1m, 1.00);
	assert_eq!(terra.output_price_per_1m, 5.00);
	assert_eq!(terra.cache_write_price_per_1m, 1.25);
	assert_eq!(terra.cache_read_price_per_1m, 0.05);

	let omni_plus = provider
		.get_model_pricing("qwen/qwen3.5-omni-plus")
		.expect("qwen3.5-omni-plus must be priced");
	assert_eq!(omni_plus.input_price_per_1m, 1.40);
	assert_eq!(omni_plus.output_price_per_1m, 8.30);
}

#[test]
fn gpt_6_2_models_are_priced_on_the_aggregator_route() {
	let provider = OpenRouterProvider::new();
	for (model, input, output, cache_write, cache_read) in [
		("openai/gpt-6.2-astra", 8.00, 40.00, 10.00, 0.40),
		("openai/gpt-6.2-sol", 2.00, 10.00, 2.50, 0.10),
	] {
		let pricing = provider
			.get_model_pricing(model)
			.unwrap_or_else(|| panic!("{model} must be priced"));
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
		assert_eq!(pricing.cache_write_price_per_1m, cache_write, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, cache_read, "{model}");
	}
}

#[test]
fn december_2026_router_pricing() {
	let provider = OpenRouterProvider::new();
	for (model, input, output, write, read) in [
		("google/gemini-4-neon:batch", 1.5, 7.5, 1.0 / 12.0, 0.075),
		("openai/gpt-6.2-astra:batch", 4.0, 20.0, 5.0, 0.20),
		("openai/gpt-6.2-astra-pro:batch", 4.0, 20.0, 5.0, 0.20),
		("openai/gpt-6.2-sol:batch", 1.0, 5.0, 1.25, 0.05),
		("openai/gpt-6.2-sol-pro:batch", 1.0, 5.0, 1.25, 0.05),
		("stepfun/step-5", 1.00, 2.70, 1.00, 0.10),
		("radixark/daisyrose-27b", 0.15, 1.875, 0.15, 0.0375),
		("inclusionai/ling-3.2-air", 0.50, 1.00, 0.50, 0.05),
		("inclusionai/lingsante-3.1-air-vl", 0.06, 0.18, 0.06, 0.012),
		("mistralai/pixtral-large-2502", 2.00, 6.00, 2.00, 2.00),
		("upstage/solar-pro-4-contributor", 0.09, 0.36, 0.09, 0.018),
		("upstage/solar-mini-4-5", 0.01, 0.04, 0.01, 0.001),
		("xiaomi/mimo-v2.6-flash-mopd", 0.25, 0.50, 0.25, 0.025),
		("recursive/flint-v1.1:free", 0.0, 0.0, 0.0, 0.0),
		("~recursive/flint-latest:free", 0.0, 0.0, 0.0, 0.0),
		("flint-40b-free", 0.0, 0.0, 0.0, 0.0),
		("scaledown/toolcall:free", 0.0, 0.0, 0.0, 0.0),
		("amazon/ergo-1.0", 1.0, 3.0, 1.25, 0.03),
		("~google/gemini-hydrogen-latest", 1.5, 7.5, 1.0 / 12.0, 0.075),
		("~google/gemini-carbon-latest", 4.0, 20.0, 0.375, 0.2),
		("~google/gemini-neon-latest", 3.0, 15.0, 1.0 / 12.0, 0.15),
		("~moonshotai/kimi-pro-latest", 0.2403, 8.1523, 0.2403, 0.2),
		("minimax/minimax-m4", 0.8, 3.1, 0.0, 0.05),
	] {
		let p = provider.get_model_pricing(model).unwrap();
		assert_eq!(
			(
				p.input_price_per_1m,
				p.output_price_per_1m,
				p.cache_write_price_per_1m,
				p.cache_read_price_per_1m
			),
			(input, output, write, read),
			"{model}"
		);
	}
}

#[test]
fn qwen4_max_is_priced_from_the_reference_row() {
	let pricing = OpenRouterProvider::new()
		.get_model_pricing("qwen/qwen4-max")
		.expect("qwen4-max must be priced");
	assert_eq!(pricing.input_price_per_1m, 1.50);
	assert_eq!(pricing.output_price_per_1m, 4.50);
	assert_eq!(pricing.cache_write_price_per_1m, 1.875);
	assert_eq!(pricing.cache_read_price_per_1m, 0.075);
}

#[test]
fn november_2026_models_are_priced_on_the_aggregator_route() {
	let provider = OpenRouterProvider::new();
	for (model, input, output, cache_read) in [
		("google/gemini-4-hydrogen", 1.50, 7.50, 0.075),
		("google/gemini-4-carbon", 4.00, 20.00, 0.20),
		("google/gemini-4-neon", 3.00, 15.00, 0.15),
		("google/gemini-omni-1.2-flash", 1.50, 9.00, 1.50),
		("google/gemini-nano-banana-2.1", 1.50, 7.50, 1.50),
		("google/gemini-2.5-flash-image", 0.30, 2.50, 0.30),
		("tencent/hy4", 0.834, 2.501, 0.042),
		("tencent/hy4-flash", 0.07, 0.281, 0.003),
		("nex-agi/nex-n2.6", 0.12, 0.40, 0.024),
		("liquid/lfm-3-1.7b", 0.08, 0.20, 0.02),
		("kt/midm-k-3.0-pro", 0.20, 0.80, 0.04),
		("ricursiveai/ripple-65b-preview", 0.20, 0.60, 0.02),
		("motif-technologies/motif-3", 0.30, 1.20, 0.06),
		("baidu/ernie-light-dt-1.0-intl", 1.13, 3.94, 0.113),
		("z-ai/glm-5.4", 1.40, 4.40, 0.26),
	] {
		let pricing = provider
			.get_model_pricing(model)
			.unwrap_or_else(|| panic!("{model} must be priced"));
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, cache_read, "{model}");
	}
}

#[test]
fn qwen3_omni_flash_is_priced_from_the_reference_row() {
	let pricing = OpenRouterProvider::new()
		.get_model_pricing("qwen/qwen3-omni-flash")
		.expect("qwen3-omni-flash must be priced");
	assert_eq!(pricing.input_price_per_1m, 0.43);
	assert_eq!(pricing.output_price_per_1m, 1.66);
}

#[test]
fn test_supports_model() {
	let provider = OpenRouterProvider::new();

	// OpenRouter supports many models
	assert!(provider.supports_model("anthropic/claude-3.5-sonnet"));
	assert!(provider.supports_model("openai/gpt-4o"));
	assert!(provider.supports_model("meta/llama-3.1-70b"));
	assert!(provider.supports_model("deepseek-chat"));

	// Should accept any non-empty model string as fallback
	assert!(provider.supports_model("any-model-name"));
}

#[test]
fn test_supports_model_case_insensitive() {
	let provider = OpenRouterProvider::new();

	// Test uppercase
	assert!(provider.supports_model("ANTHROPIC/CLAUDE-3.5-SONNET"));
	assert!(provider.supports_model("OPENAI/GPT-4O"));
	assert!(provider.supports_model("META/LLAMA-3.1-70B"));
	// Test mixed case
	assert!(provider.supports_model("Anthropic/Claude-3.5-Sonnet"));
	assert!(provider.supports_model("DEEPSEEK-CHAT"));
}

#[test]
fn test_supports_vision_case_insensitive() {
	let provider = OpenRouterProvider::new();

	// Test lowercase
	assert!(provider.supports_vision("gpt-4o"));
	assert!(provider.supports_vision("claude-3-haiku"));

	// Test uppercase
	assert!(provider.supports_vision("GPT-4O"));
	assert!(provider.supports_vision("CLAUDE-3-HAIKU"));
	// Test mixed case
	assert!(provider.supports_vision("Gemini-1.5-Pro"));
}

#[test]
fn test_supports_caching_case_insensitive() {
	let provider = OpenRouterProvider::new();

	// Test lowercase
	assert!(provider.supports_caching("anthropic/claude-3.5-sonnet"));
	assert!(provider.supports_caching("claude-3-haiku"));

	// Test uppercase
	assert!(provider.supports_caching("ANTHROPIC/CLAUDE-3.5-SONNET"));
	assert!(provider.supports_caching("CLAUDE-3-HAIKU"));
}

#[test]
fn test_anthropic_fast_route_doubles_pricing() {
	let provider = OpenRouterProvider::new();
	let base = provider.get_model_pricing("anthropic/claude-opus-5").unwrap();
	let fast = provider.get_model_pricing("anthropic/claude-opus-5-fast").unwrap();
	assert_eq!(fast.input_price_per_1m, base.input_price_per_1m * 2.0);
	assert_eq!(fast.output_price_per_1m, base.output_price_per_1m * 2.0);
	assert_eq!(fast.cache_write_price_per_1m, base.cache_write_price_per_1m * 2.0);
	assert_eq!(fast.cache_read_price_per_1m, base.cache_read_price_per_1m * 2.0);
}

#[test]
fn dotted_claude_versions_are_priced_as_their_own_model() {
	use crate::llm::providers::AnthropicProvider;
	let provider = OpenRouterProvider::new();
	let anthropic = AnthropicProvider::new();
	for (dotted, dashed) in [
		("anthropic/claude-sonnet-5.5", "claude-sonnet-5-5"),
		("anthropic/claude-opus-5.5", "claude-opus-5-5"),
		("anthropic/claude-fable-5.2", "claude-fable-5-2"),
	] {
		let routed = provider.get_model_pricing(dotted).unwrap();
		let direct = anthropic.get_model_pricing(dashed).unwrap();
		assert_eq!(routed.input_price_per_1m, direct.input_price_per_1m, "{dotted}");
		assert_eq!(
			routed.cache_read_price_per_1m, direct.cache_read_price_per_1m,
			"{dotted}"
		);
	}
	let fable = provider.get_model_pricing("anthropic/claude-fable-5.2").unwrap();
	assert_eq!(fable.input_price_per_1m, 8.0);
	assert_eq!(fable.output_price_per_1m, 40.0);
	assert_eq!(fable.cache_write_price_per_1m, 10.0);
	assert_eq!(fable.cache_read_price_per_1m, 0.20);
}

#[test]
fn test_models_without_a_maker_table_price_from_the_reference_table() {
	let provider = OpenRouterProvider::new();
	let flash = provider
		.get_model_pricing("xiaomi/mimo-v2.6-flash")
		.expect("MiMo is priced through the reference table");
	assert_eq!(flash.input_price_per_1m, 0.14);
	assert_eq!(flash.output_price_per_1m, 0.28);
	assert_eq!(flash.cache_read_price_per_1m, 0.0028);
	// Longest-match ordering: UltraSpeed is not priced as plain Pro.
	let ultraspeed = provider.get_model_pricing("xiaomi/mimo-v2.6-pro-ultraspeed").unwrap();
	assert_eq!(ultraspeed.input_price_per_1m, 4.35);
	// Inkling 2 Small is not priced as the Inkling it contains.
	let inkling_2_small = provider.get_model_pricing("thinkingmachines/inkling-2-small").unwrap();
	assert_eq!(inkling_2_small.input_price_per_1m, 0.30);
	assert_eq!(inkling_2_small.output_price_per_1m, 1.00);
	assert_eq!(inkling_2_small.cache_read_price_per_1m, 0.03);
	let ember = provider.get_model_pricing("meta/muse-ember").unwrap();
	assert_eq!(ember.input_price_per_1m, 0.10);
	assert_eq!(ember.output_price_per_1m, 0.50);
	assert_eq!(ember.cache_read_price_per_1m, 0.004);
	// Rates from OpenRouter's /api/v1/models on 2026-12-05.
	let ripple = provider.get_model_pricing("ricursiveai/ripple-65b-preview").unwrap();
	assert_eq!(ripple.input_price_per_1m, 0.20);
	assert_eq!(ripple.output_price_per_1m, 0.60);
	assert_eq!(ripple.cache_read_price_per_1m, 0.02);
	let lfm = provider.get_model_pricing("liquid/lfm-3-1.7b").unwrap();
	assert_eq!(lfm.input_price_per_1m, 0.08);
	assert_eq!(lfm.output_price_per_1m, 0.20);
	assert_eq!(lfm.cache_read_price_per_1m, 0.02);
	assert!(provider.get_model_pricing("nobody/unknown-model-x").is_none());
}

#[test]
fn schema_enforcement_follows_live_verified_routes() {
	let provider = OpenRouterProvider::new();
	for model in [
		"stepfun/step-5",
		"radixark/daisyrose-27b",
		"inclusionai/lingsante-3.1-air-vl",
		"upstage/solar-pro-4-contributor",
		"upstage/solar-mini-4-5",
		"xiaomi/mimo-v2.6-flash-mopd",
		"amazon/ergo-1.0",
		"~google/gemini-hydrogen-latest",
		"~google/gemini-carbon-latest",
		"~google/gemini-neon-latest",
		"~moonshotai/kimi-pro-latest",
		"openai/gpt-6-luna",
		"anthropic/claude-haiku-5.5",
		"xiaomi/mimo-v2.6-flash",
		"deepseek/deepseek-v4.1-flash",
		"qwen/qwen3.7-plus",
	] {
		assert!(provider.enforces_response_schema(model), "{model}");
	}
	// Advertised structured_outputs that did not hold the shape, and unknowns.
	for model in [
		"minimax/minimax-m4",
		"scaledown/toolcall:free",
		"recursive/flint-v1.1:free",
		"~recursive/flint-latest:free",
		"inclusionai/ling-3.2-air",
		"mistralai/pixtral-large-2502",
		"inception/mercury-3",
		"qwen/qwen3.8-omni-flash",
		"thinkingmachines/inkling-small",
		"unknown/provider-model",
	] {
		assert!(!provider.enforces_response_schema(model), "{model}");
	}
}

#[tokio::test]
#[serial_test::serial]
async fn schema_requests_omit_sampling_fields_and_keep_strict_routing() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![
		(
			200,
			serde_json::json!({"data": [
				{"id": "openai/gpt-6-luna", "supported_parameters": ["max_tokens", "response_format", "structured_outputs"]},
				{"id": "example/options", "supported_parameters": ["repetition_penalty"]}
			]})
			.to_string(),
		),
		(
			200,
			crate::test_support::mock_http::chat_completion_body(r#"{"ok":true}"#),
		),
	]);
	let _env = EnvGuard::new().set("OPENROUTER_API_URL", mock.url.clone());

	let mut params = ChatCompletionParams::new(&[], "openai/gpt-6-luna", 10).with_api_key("mock-key".to_owned());
	params.response_format = Some(crate::llm::types::StructuredOutputRequest {
		format: crate::llm::types::OutputFormat::JsonSchema,
		mode: crate::llm::types::ResponseMode::Strict,
		schema: Some(
			serde_json::json!({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}),
		),
	});
	OpenRouterProvider::new()
		.chat_completion(params)
		.await
		.expect("mock completion");

	let requests = mock.requests();
	let chat_request = requests.last().expect("chat request recorded");
	let req_body: serde_json::Value = serde_json::from_str(&chat_request.body).expect("request json");
	assert_eq!(req_body["provider"]["require_parameters"], true);
	assert_eq!(req_body["response_format"]["json_schema"]["strict"], true);
	for parameter in ["temperature", "top_p", "top_k", "repetition_penalty"] {
		assert!(
			req_body.get(parameter).is_none(),
			"unsupported {parameter} prevents strict routing"
		);
	}
}

fn strict_schema_params(model: &str) -> ChatCompletionParams {
	let mut params = ChatCompletionParams::new(&[], model, 10);
	params.response_format = Some(crate::llm::types::StructuredOutputRequest {
		format: crate::llm::types::OutputFormat::JsonSchema,
		mode: crate::llm::types::ResponseMode::Strict,
		schema: Some(serde_json::json!({
			"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]
		})),
	});
	params.tools = Some(vec![crate::llm::types::FunctionDefinition {
		name: "verify".to_string(),
		description: "Read verification evidence".to_string(),
		parameters: serde_json::json!({"type": "object", "properties": {}}),
		cache_control: None,
		freeform: None,
	}]);
	params.reasoning_effort = Some(ReasoningEffort::Low);
	params
}

fn assert_strict_requirements(body: &serde_json::Value) {
	assert_eq!(body["provider"]["require_parameters"], true);
	assert_eq!(body["response_format"]["type"], "json_schema");
	assert_eq!(body["response_format"]["json_schema"]["strict"], true);
	assert_eq!(
		body["response_format"]["json_schema"]["schema"],
		serde_json::json!({
			"type": "object", "properties": {"ok": {"type": "boolean"}},
			"required": ["ok"], "additionalProperties": false
		})
	);
	assert_eq!(body["tools"][0]["function"]["name"], "verify");
	assert_eq!(body["max_tokens"], 10);
}

fn assert_optional_hints_omitted(body: &serde_json::Value) {
	for parameter in [
		"temperature",
		"top_p",
		"top_k",
		"repetition_penalty",
		"reasoning",
		"reasoning_effort",
		"tool_choice",
		"parallel_tool_calls",
	] {
		assert!(
			body.get(parameter).is_none(),
			"unexpected routing constraint: {parameter}"
		);
	}
	assert_strict_requirements(body);
}

#[test]
fn strict_schema_without_catalog_omits_optional_hints() {
	for effort in [ReasoningEffort::Low, ReasoningEffort::None] {
		let mut params = strict_schema_params("example/model");
		params.reasoning_effort = Some(effort);
		assert_optional_hints_omitted(&build_request_body(&params, None).unwrap());
	}
}

#[tokio::test]
async fn strict_schema_after_catalog_fetch_failure_omits_optional_hints() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(503, "unavailable".to_owned())]);
	let catalog = fetch_catalog("mock-key", &mock.url, None).await;
	assert!(catalog.is_err());
	let body = build_request_body(&strict_schema_params("example/model"), catalog.as_deref().ok()).unwrap();
	assert_optional_hints_omitted(&body);
}

#[test]
fn strict_schema_with_model_absent_from_catalog_omits_optional_hints() {
	let catalog = catalog_fixture();
	let body = build_request_body(&strict_schema_params("example/unlisted"), Some(&catalog)).unwrap();
	assert_optional_hints_omitted(&body);
}

#[test]
fn strict_schema_with_unknown_or_unsupported_metadata_omits_optional_hints() {
	for metadata in [
		serde_json::json!({}),
		serde_json::json!({"supported_parameters": null}),
		serde_json::json!({"supported_parameters": []}),
	] {
		let mut entry = metadata;
		entry["id"] = serde_json::json!("example/model");
		let catalog = vec![serde_json::from_value::<CatalogModel>(entry).unwrap()];
		let body = build_request_body(&strict_schema_params("example/model"), Some(&catalog)).unwrap();
		assert_optional_hints_omitted(&body);
	}
}

#[test]
fn strict_schema_retains_only_supported_optional_parameters() {
	let optional = [
		"repetition_penalty",
		"reasoning",
		"reasoning_effort",
		"tool_choice",
		"parallel_tool_calls",
	];
	// Exercise every hint independently so one advertised field cannot enable another.
	for supported in optional {
		let catalog = vec![serde_json::from_value::<CatalogModel>(serde_json::json!({
			"id": "example/model", "supported_parameters": [supported]
		}))
		.unwrap()];
		let mut params = strict_schema_params("EXAMPLE/MODEL:nitro");
		if supported == "reasoning" {
			params.reasoning_effort = Some(ReasoningEffort::None);
		}
		let body = build_request_body(&params, Some(&catalog)).unwrap();
		assert_strict_requirements(&body);
		for parameter in optional {
			assert_eq!(
				body.get(parameter).is_some(),
				parameter == supported,
				"{supported}: {parameter}"
			);
		}
	}
	let catalog = vec![serde_json::from_value::<CatalogModel>(serde_json::json!({
		"id": "example/model", "supported_parameters": optional
	}))
	.unwrap()];
	let body = build_request_body(&strict_schema_params("example/model"), Some(&catalog)).unwrap();
	assert_strict_requirements(&body);
	for field in ["temperature", "top_p", "top_k"] {
		assert!(body.get(field).is_none(), "{field} must not be sent");
	}
	assert_eq!(body["repetition_penalty"], DEFAULT_REPETITION_PENALTY);
	assert_eq!(body["reasoning_effort"], "low");
	assert_eq!(body["tool_choice"], "auto");
	assert_eq!(body["parallel_tool_calls"], true);
}

#[test]
fn ordinary_requests_keep_reasoning_and_tool_hints_without_strict_routing() {
	let mut params = strict_schema_params("example/model");
	params.response_format = None;
	let body = build_request_body(&params, None).unwrap();
	assert!(body["provider"].get("require_parameters").is_none());
	assert_eq!(body["reasoning_effort"], "low");
	assert_eq!(body["tool_choice"], "auto");
	assert_eq!(body["parallel_tool_calls"], true);
}

#[test]
fn cache_prewarm_requests_one_token_and_normal_requests_keep_their_cap() {
	let mut params = strict_schema_params("example/model");
	params.response_format = None;
	assert_eq!(build_request_body(&params, None).unwrap()["max_tokens"], 10);

	let prewarm = params.with_cache_prewarm(true);
	assert_eq!(build_request_body(&prewarm, None).unwrap()["max_tokens"], 1);
}

#[test]
fn catalog_parameter_support_distinguishes_missing_and_empty_lists() {
	let catalog = serde_json::from_value::<CatalogResponse>(serde_json::json!({"data": [
		{"id": "example/none", "supported_parameters": []},
		{"id": "example/missing"},
		{"id": "example/null", "supported_parameters": null},
		{"id": "example/partial", "supported_parameters": ["repetition_penalty"]}
	]}))
	.unwrap()
	.data;
	assert_eq!(
		supports_parameter(Some(&catalog), "example/none", "repetition_penalty"),
		Some(false)
	);
	assert_eq!(
		supports_parameter(Some(&catalog), "example/missing", "repetition_penalty"),
		None
	);
	assert_eq!(
		supports_parameter(Some(&catalog), "example/null", "repetition_penalty"),
		None
	);
	assert_eq!(
		supports_parameter(Some(&catalog), "example/unknown", "repetition_penalty"),
		None
	);
	assert_eq!(supports_parameter(None, "example/partial", "repetition_penalty"), None);
	assert_eq!(
		supports_parameter(Some(&catalog), "EXAMPLE/PARTIAL:nitro", "repetition_penalty"),
		Some(true)
	);
	assert_eq!(
		supports_parameter(Some(&catalog), "example/partial", "tool_choice"),
		Some(false)
	);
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

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_via_mock_http_parses_text_and_usage() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(
		200,
		crate::test_support::mock_http::chat_completion_body("mocked openrouter answer"),
	)]);
	let _env = EnvGuard::new().set("OPENROUTER_API_URL", mock.url.clone());

	let provider = OpenRouterProvider::new();
	let params = ChatCompletionParams::new(&[], "openai/gpt-4o", 10).with_api_key("mock-key".to_owned());
	let response = provider.chat_completion(params).await.expect("mock completion");

	assert_eq!(response.content, "mocked openrouter answer");
	let usage = response.exchange.usage.expect("usage present");
	assert_eq!(usage.input_tokens, 12);
	assert_eq!(usage.output_tokens, 7);
	assert!(usage.total_tokens >= 19);

	// The last request is the chat call (an earlier one may be the catalog fetch).
	let requests = mock.requests();
	let chat_request = requests.last().expect("chat request recorded");
	let body: serde_json::Value = serde_json::from_str(&chat_request.body).expect("request json");
	assert_eq!(body["model"], "openai/gpt-4o");
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_via_mock_http_handles_tools_thinking_and_cache() {
	let body = r#"{"id":"mock-or","choices":[{"index":0,"message":{"role":"assistant","content":null,"reasoning_details":[{"type":"text","text":"step one"},{"type":"text","text":"step two"}],"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Oslo\"}"}},{"id":"call_2","type":"custom","function":{"name":"dropped","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":100,"completion_tokens":40,"total_tokens":140,"prompt_tokens_details":{"cached_tokens":30},"completion_tokens_details":{"reasoning_tokens":10},"cost":0.0125}}"#;
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("OPENROUTER_API_URL", mock.url.clone());

	let provider = OpenRouterProvider::new();
	let params = ChatCompletionParams::new(&[], "openai/gpt-4o", 10).with_api_key("mock-key".to_owned());
	let response = provider.chat_completion(params).await.expect("mock completion");

	// Only "function" tool calls survive; other types are dropped.
	let calls = response.tool_calls.expect("tool calls present");
	assert_eq!(calls.len(), 1);
	assert_eq!(calls[0].id, "call_1");
	assert_eq!(calls[0].name, "get_weather");
	assert_eq!(calls[0].arguments["city"], "Oslo");

	// reasoning_details texts are joined into the thinking block.
	let thinking = response.thinking.expect("thinking present");
	assert_eq!(thinking.content, "step one\n\nstep two");

	// input excludes cache reads; output excludes reasoning; cost comes from the API.
	let usage = response.exchange.usage.expect("usage present");
	assert_eq!(usage.input_tokens, 70);
	assert_eq!(usage.cache_read_tokens, 30);
	assert_eq!(usage.output_tokens, 30);
	assert_eq!(usage.reasoning_tokens, 10);
	assert_eq!(usage.cost, Some(0.0125));
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_via_mock_http_surfaces_http_error() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(
		400,
		r#"{"error":{"message":"bad request"}}"#.to_string(),
	)]);
	let _env = EnvGuard::new().set("OPENROUTER_API_URL", mock.url.clone());

	let provider = OpenRouterProvider::new();
	let params = ChatCompletionParams::new(&[], "openai/gpt-4o", 10).with_api_key("mock-key".to_owned());
	let err = provider.chat_completion(params).await.expect_err("http error surfaces");
	assert!(
		err.to_string().contains("OpenRouter API error"),
		"unexpected error: {err}"
	);
}

#[tokio::test]
#[serial_test::serial]
async fn argon_encrypted_reasoning_is_replayed_without_becoming_display_text() {
	use crate::llm::tool_calls::ProviderToolCalls;
	use serde_json::json;
	let details = json!([{"type":"reasoning.encrypted","data":"opaque-signed-state","id":"r1","index":0}]);
	for with_tool in [false, true] {
		let mut message = json!({"role":"assistant","content":"ready","reasoning_details":details});
		if with_tool {
			message["tool_calls"] =
				json!([{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]);
		}
		let body = json!({"id":"argon-test","choices":[{"index":0,"message":message,"finish_reason":if with_tool {"tool_calls"} else {"stop"}}],
			"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"completion_tokens_details":{"reasoning_tokens":0},"cost":0.0003}});
		let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
		let _env = EnvGuard::new().set("OPENROUTER_API_URL", mock.url.clone());
		let params = ChatCompletionParams::new(&[], "google/gemini-4-argon", 100).with_api_key("mock-key".to_owned());
		let response = OpenRouterProvider::new().chat_completion(params).await.unwrap();
		assert!(response.thinking.is_none());
		assert_eq!(response.content, "ready");
		assert_eq!(response.exchange.usage.as_ref().unwrap().reasoning_tokens, 0);
		let mut history = Message::assistant(&response.content);
		history.provider_items = response.exchange.response.get("output_items").cloned();
		if with_tool {
			let calls = ProviderToolCalls::extract_from_exchange(&response.exchange)
				.unwrap()
				.unwrap()
				.to_generic_tool_calls();
			history.tool_calls = Some(serde_json::to_value(calls).unwrap());
		}
		let replay = serde_json::to_value(convert_messages(&[history.clone()]).unwrap()).unwrap();
		assert_eq!(replay[0]["reasoning_details"], details);
		if !with_tool {
			history.provider_items.as_mut().unwrap()["provider"] = json!("another-provider");
			let replay = serde_json::to_value(convert_messages(&[history]).unwrap()).unwrap();
			assert!(replay[0].get("reasoning_details").is_none());
		}
	}
}

#[test]
fn argon_catalog_maps_all_efforts_to_its_supported_levels() {
	let catalog: Vec<CatalogModel> = serde_json::from_value(serde_json::json!([{
		"id":"google/gemini-4-argon", "reasoning":{"mandatory":true,"supported_efforts":["high","medium","low"],"default_effort":"medium"}
	}])).unwrap();
	for (effort, expected) in [
		(ReasoningEffort::None, "low"),
		(ReasoningEffort::Low, "low"),
		(ReasoningEffort::Medium, "medium"),
		(ReasoningEffort::High, "high"),
		(ReasoningEffort::XHigh, "high"),
		(ReasoningEffort::Max, "high"),
	] {
		let mut body = serde_json::json!({});
		apply_reasoning_effort(&mut body, Some(&catalog), "google/gemini-4-argon", effort);
		assert_eq!(body, serde_json::json!({"reasoning_effort":expected}));
	}
}

#[test]
fn cache_lifetime_is_known_only_on_claude_routes() {
	let provider = OpenRouterProvider::new();
	assert_eq!(
		provider.cache_lifetime("anthropic/claude-sonnet-5-5", true),
		Some(std::time::Duration::from_secs(3600))
	);
	assert_eq!(provider.cache_lifetime("openai/gpt-6-luna", false), None);
	assert!(provider.keepalive_policy("openai/gpt-6-luna", false).is_none());
}

/// Rates from OpenRouter's /api/v1/models and the makers' price pages on 2026-12-05.
/// `~` aliases and DeepSeek routes the maker's table does not list must reach the
/// reference table instead of returning no price.
#[test]
fn december_5_2026_routes_are_priced_on_the_aggregator_route() {
	let provider = OpenRouterProvider::new();
	for (model, input, output, cache_write, cache_read) in [
		("~openai/gpt-astra-latest", 8.00, 40.00, 10.00, 0.40),
		("~openai/gpt-sol-latest", 2.00, 10.00, 2.50, 0.10),
		("~openai/gpt-terra-latest", 1.00, 5.00, 1.25, 0.05),
		("~openai/gpt-luna-latest", 0.10, 0.50, 0.125, 0.01),
		("~deepseek/deepseek-pro-latest", 0.1307, 4.40, 0.1307, 0.13),
		("deepseek/deepseek-v4.1-flash-1017", 0.02, 0.20, 0.02, 0.001),
		("deepseek/deepseek-v4.1-flash", 0.30, 1.20, 0.30, 0.006),
		("openai/gpt-6-cyber", 20.00, 100.00, 25.00, 2.00),
		("openai/gpt-6-rosalind", 10.00, 50.00, 12.50, 1.00),
		("openai/gpt-6.2-astra-law", 8.00, 40.00, 10.00, 0.40),
		("openai/gpt-6-astra-law", 10.00, 50.00, 10.00, 1.00),
		("openai/gpt-6.2-astra-healthcare", 8.00, 40.00, 10.00, 0.40),
		("openai/gpt-6.2-sol-healthcare", 2.00, 10.00, 2.50, 0.10),
		("openai/gpt-6-astra-healthcare", 10.00, 50.00, 10.00, 1.00),
		("openai/gpt-6.1-sol-healthcare", 2.00, 10.00, 2.00, 0.10),
		("openai/gpt-5.6-sol", 5.00, 30.00, 6.25, 0.50),
		("qwen/qwen4-35b-a3b", 0.06, 0.36, 0.06, 0.003),
		("particle-ai/particle-1", 0.07, 0.50, 0.07, 0.03),
		("prism-ml/ternary-bonsai-2-9b", 0.08, 0.13, 0.08, 0.04),
		("scaledown/summarize", 0.04, 0.00, 0.04, 0.04),
		("scaledown/extract", 0.04, 0.00, 0.04, 0.04),
		("mistralai/mistral-large-4-0", 0.70, 2.10, 0.70, 0.07),
		("z-ai/glm-5.3-prime", 1.68, 5.28, 0.00, 0.336),
		("inclusionai/ling-3.1-flash", 0.30, 0.90, 0.30, 0.06),
		("inclusionai/ling-3.0-flash-vl", 0.06, 0.18, 0.06, 0.012),
	] {
		let pricing = provider
			.get_model_pricing(model)
			.unwrap_or_else(|| panic!("{model} must be priced"));
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
		assert_eq!(pricing.cache_write_price_per_1m, cache_write, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, cache_read, "{model}");
	}
}
