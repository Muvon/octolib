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
fn muse_spark_free_contributor_routes_are_zero_priced_on_the_aggregator() {
	let provider = OpenRouterProvider::new();
	for model in [
		"meta/muse-spark-1.3-contributor-free",
		"meta/muse-spark-1-3-contributor-free",
		"meta/muse-spark-1.2-contributor-free",
		"meta/muse-spark-1-2-contributor-free",
	] {
		let pricing = provider
			.get_model_pricing(model)
			.unwrap_or_else(|| panic!("{model} must be priced"));
		assert_eq!(pricing.input_price_per_1m, 0.0, "{model}");
		assert_eq!(pricing.output_price_per_1m, 0.0, "{model}");
		assert_eq!(pricing.cache_write_price_per_1m, 0.0, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, 0.0, "{model}");
	}
}

#[test]
fn gpt_6_2_models_are_priced_on_the_aggregator_route() {
	let provider = OpenRouterProvider::new();
	for (model, input, output, cache_write, cache_read) in [
		("openai/gpt-6.3-astra", 8.00, 40.00, 10.00, 0.40),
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
		("google/gemini-4-neon:batch", 1.5, 7.5, 1.5, 0.075),
		("openai/gpt-6.2-astra:batch", 4.0, 20.0, 5.0, 0.20),
		("openai/gpt-6.2-astra-pro:batch", 4.0, 20.0, 5.0, 0.20),
		("openai/gpt-6.2-sol:batch", 1.0, 5.0, 1.25, 0.05),
		("openai/gpt-6.2-sol-pro:batch", 1.0, 5.0, 1.25, 0.05),
		("stepfun/step-5", 1.00, 2.70, 1.00, 0.10),
		("radixark/daisyrose-27b", 0.20, 2.50, 0.20, 0.05),
		("inclusionai/ling-3.2-air", 0.50, 1.00, 0.50, 0.05),
		("inclusionai/lingsante-3.1-air-vl", 0.12, 0.36, 0.12, 0.024),
		("mistralai/pixtral-large-2502", 2.00, 6.00, 2.00, 2.00),
		("upstage/solar-pro-4-contributor", 0.09, 0.36, 0.09, 0.018),
		("upstage/solar-mini-4-5", 0.03, 0.12, 0.03, 0.003),
		("xiaomi/mimo-v2.6-flash-mopd", 0.50, 1.00, 0.50, 0.05),
		("recursive/flint-v1.1:free", 0.0, 0.0, 0.0, 0.0),
		("~recursive/flint-latest:free", 0.0, 0.0, 0.0, 0.0),
		("flint-40b-free", 0.0, 0.0, 0.0, 0.0),
		("scaledown/toolcall:free", 0.0, 0.0, 0.0, 0.0),
		("amazon/ergo-1.0", 1.0, 3.0, 1.25, 0.03),
		("~google/gemini-hydrogen-latest", 1.5, 7.5, 1.0 / 12.0, 0.075),
		("~google/gemini-carbon-latest", 4.0, 20.0, 0.375, 0.2),
		("~google/gemini-neon-latest", 3.0, 15.0, 1.0 / 12.0, 0.15),
		("~moonshotai/kimi-pro-latest", 0.30, 8.00, 0.30, 0.15),
		("minimax/minimax-m4", 0.8, 3.1, 0.0, 0.05),
		// Peak rates of DeepSeek's own card (catalog, Dec 16, 2026).
		("deepseek/deepseek-v4.1-flash-1214", 0.3, 1.2, 0.3, 0.006),
		("~deepseek/deepseek-flash-latest", 0.3, 1.2, 0.3, 0.006),
		// Routes sold below the maker's card (catalog, Dec 16, 2026).
		("deepseek/deepseek-v4-flash", 0.09, 0.18, 0.09, 0.018),
		("deepseek/deepseek-v4-flash-vision-exp", 0.2156, 0.6468, 0.2156, 0.00686),
		("deepseek/deepseek-v4-flash-0731", 0.06, 0.18, 0.06, 0.015),
		("~deepseek/deepseek-v4-flash-latest", 0.06, 0.18, 0.06, 0.015),
		("deepseek/deepseek-v4-pro", 0.888188, 1.5082, 0.888188, 0.2),
		// Catalog, Dec 19, 2026.
		("google/gemini-helium:batch", 0.75, 3.75, 0.75, 0.0375),
		("prime-intellect/intellect-4", 0.10, 0.40, 0.10, 0.01),
		("prime-intellect/intellect-4:free", 0.0, 0.0, 0.0, 0.0),
		("mistralai/mistral-5-flash", 0.084, 0.24, 0.084, 0.01),
		("mistralai/mistral-5-nano", 0.042, 0.12, 0.042, 0.005),
		("nex-agi/nex-ic", 0.60, 2.40, 0.60, 0.012),
		("tencent/hy4.1-flash", 0.035, 0.1405, 0.035, 0.0015),
		("tencent/hy4.1-flash:tee", 0.6, 2.4, 0.6, 0.06),
		("tencent/hy4-flash", 0.07, 0.281, 0.07, 0.003),
		("meta/muse-glimmer-1.5", 0.30, 1.20, 0.30, 0.04),
		("~x-ai/grok-latest", 2.00, 6.00, 2.00, 0.50),
		("mistralai/mistral-large-2512", 0.50, 1.50, 0.50, 0.05),
		("scaledown/toolcall-fast", 0.04, 0.0, 0.04, 0.04),
		("juice/juice-1", 4.00, 22.00, 4.00, 4.00),
		("scaledown/toolcall-fast:free", 0.0, 0.0, 0.0, 0.0),
		("amazon/ergo-1.0:batch", 0.5, 1.498, 0.5, 0.015),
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

/// Helium routes are priced from Google's table (catalog, Dec 19, 2026), so
/// their cache-write rate follows Google's: 1.25x input from Jan 12, 2027.
#[test]
fn helium_routes_follow_googles_cache_write_rate() {
	let provider = OpenRouterProvider::new();
	let now = std::time::SystemTime::now();
	for model in [
		"google/gemini-helium",
		"~google/gemini-helium-latest",
		"google/gemini-4-helium",
	] {
		let share = crate::llm::utils::gemini_cache_write_share_at(crate::llm::utils::GeminiApi::Vertex, model, now);
		let p = provider.get_model_pricing(model).unwrap();
		assert_eq!(p.input_price_per_1m, 1.5, "{model}");
		assert_eq!(p.output_price_per_1m, 7.5, "{model}");
		assert_eq!(p.cache_write_price_per_1m, 1.5 * share, "{model}");
		assert_eq!(p.cache_read_price_per_1m, 0.075, "{model}");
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
		// Cache read and write are OpenRouter's own rates for the route ($0.03 and
		// $0.0833 per 1M, catalog verified Dec 9, 2026), not the Vertex table's
		// cache-free image rate.
		("google/gemini-2.5-flash-image", 0.30, 2.50, 0.03),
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

	// OpenRouter's own cache-write rate for the route ($0.0833 per 1M, catalog
	// verified Dec 9, 2026); the Vertex table publishes none for the image model.
	let image = provider.get_model_pricing("google/gemini-2.5-flash-image").unwrap();
	assert_eq!(image.cache_write_price_per_1m, 0.0833333333333333);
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
		("anthropic/claude-sonnet-5.6", "claude-sonnet-5-6"),
		("anthropic/claude-sonnet-5.5", "claude-sonnet-5-5"),
		("anthropic/claude-opus-5.6", "claude-opus-5-6"),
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
		"google/gemini-helium",
		"~google/gemini-helium-latest",
		"prime-intellect/intellect-4",
		"mistralai/mistral-5-flash",
		"mistralai/mistral-5-nano",
		"nex-agi/nex-ic",
		"subquadratic/subq-savant-1.5",
		"anthropic/claude-sonnet-5.6",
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
		"scaledown/toolcall-fast:free",
		"juice/juice-1",
		"prime-intellect/intellect-4:free",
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
	// The catalog is fetched once per process, so the reply that serves it is
	// only queued when an earlier test has not filled it already.
	let mut replies = Vec::new();
	if CATALOG.get().is_none() {
		replies.push((
			200,
			serde_json::json!({"data": [
				{"id": "openai/gpt-6-luna", "supported_parameters": ["max_tokens", "response_format", "structured_outputs"]},
				{"id": "example/options", "supported_parameters": ["repetition_penalty"]}
			]})
			.to_string(),
		));
	}
	replies.push((
		200,
		crate::test_support::mock_http::chat_completion_body(r#"{"ok":true}"#),
	));
	let mock = crate::test_support::mock_http::MockHttp::start(replies);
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
	let value = serde_json::to_value(convert_messages(&messages, CacheMarker::Ephemeral).unwrap()).unwrap();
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
async fn chat_completion_uses_refusal_only_when_content_is_empty() {
	use serde_json::json;

	for (message, expected) in [
		(json!({"content": null, "refusal": "Cannot answer"}), "Cannot answer"),
		(json!({"content": "", "refusal": "Cannot answer"}), "Cannot answer"),
		(json!({"content": "Answer", "refusal": "Ignored"}), "Answer"),
		(json!({"content": null}), ""),
	] {
		let body = json!({"id":"mock-or","choices":[{"message":message,"finish_reason":"stop"}],"usage":{}});
		let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_string())]);
		let _env = EnvGuard::new().set("OPENROUTER_API_URL", mock.url.clone());
		let params = ChatCompletionParams::new(&[], "openai/gpt-4o", 10).with_api_key("mock-key".to_owned());
		let response = OpenRouterProvider::new().chat_completion(params).await.unwrap();
		assert_eq!(response.content, expected);
	}
}

#[tokio::test]
#[serial_test::serial]
async fn chat_completion_preserves_streamed_refusal() {
	let body = concat!(
		r#"data: {"id":"mock-or","choices":[{"index":0,"delta":{"role":"assistant","refusal":"Cannot "}}]}"#,
		"\n\n",
		r#"data: {"choices":[{"index":0,"delta":{"refusal":"answer"},"finish_reason":"stop"}],"usage":{}}"#,
		"\n\ndata: [DONE]\n\n"
	);
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, body.to_owned())]);
	let _env = EnvGuard::new().set("OPENROUTER_API_URL", mock.url.clone());
	let params = ChatCompletionParams::new(&[], "openai/gpt-4o", 10).with_api_key("mock-key".to_owned());
	let response = OpenRouterProvider::new().chat_completion(params).await.unwrap();
	assert_eq!(response.content, "Cannot answer");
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
		let replay =
			serde_json::to_value(convert_messages(&[history.clone()], CacheMarker::Ephemeral).unwrap()).unwrap();
		assert_eq!(replay[0]["reasoning_details"], details);
		if !with_tool {
			history.provider_items.as_mut().unwrap()["provider"] = json!("another-provider");
			let replay = serde_json::to_value(convert_messages(&[history], CacheMarker::Ephemeral).unwrap()).unwrap();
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

/// Rates from OpenRouter's /api/v1/models and the makers' price pages on 2026-12-05
/// (gpt-6.2-cyber and subq-savant-1.5: 2026-12-22; kimi-k3.2-flash: Moonshot's
/// price page, 2026-12-23, before OpenRouter listed it).
/// `~` aliases and DeepSeek routes the maker's table does not list must reach the
/// reference table instead of returning no price.
#[test]
fn december_2026_routes_are_priced_on_the_aggregator_route() {
	let provider = OpenRouterProvider::new();
	for (model, input, output, cache_write, cache_read) in [
		("~openai/gpt-astra-latest", 8.00, 40.00, 10.00, 0.40),
		("~openai/gpt-sol-latest", 2.00, 10.00, 2.50, 0.10),
		("~openai/gpt-terra-latest", 1.00, 5.00, 1.25, 0.05),
		("~openai/gpt-luna-latest", 0.10, 0.50, 0.125, 0.01),
		("~deepseek/deepseek-pro-latest", 1.32, 3.96, 1.32, 0.044),
		("~z-ai/glm-latest", 1.4, 4.4, 1.4, 0.26),
		("~z-ai/glm-flash-latest", 0.075, 0.25, 0.075, 0.015),
		("~moonshotai/kimi-latest", 0.192, 15.9, 0.192, 0.182),
		("~anthropic/claude-fable-latest", 8.0, 40.0, 10.0, 0.2),
		("~anthropic/claude-opus-latest", 4.0, 20.0, 5.0, 0.2),
		("~anthropic/claude-sonnet-latest", 2.0, 10.0, 2.5, 0.1),
		("~anthropic/claude-haiku-latest", 0.1, 0.5, 0.125, 0.01),
		("~openai/gpt-mini-latest", 0.75, 4.5, 0.75, 0.075),
		("~google/gemini-pro-latest", 4.0, 20.0, 4.0, 0.2),
		("~google/gemini-flash-latest", 1.5, 7.5, 1.5, 0.075),
		("inclusionai/ling-3.2-flash", 0.30, 0.90, 0.30, 0.06),
		("baidu/ernie-5.5-flash-preview", 0.28, 1.13, 0.28, 0.028),
		("deepseek/deepseek-v4.1-flash-1017", 0.045, 0.25, 0.045, 0.0025),
		("deepseek/deepseek-v4.1-flash", 0.05, 0.24, 0.05, 0.018),
		("openai/gpt-6.2-cyber", 40.00, 200.00, 50.00, 2.00),
		("subquadratic/subq-savant-1.5", 0.05, 0.25, 0.05, 0.005),
		("moonshotai/kimi-k3.2-flash", 0.30, 1.20, 0.30, 0.006),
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

/// Rates from OpenRouter's /api/v1/models on 2026-12-09 for routes whose catalog
/// price differs from what the maker's table returns.
/// google/gemini-3-pro-image and its -preview id carry the catalog's own cache
/// rates (write $0.375, read $0.20 per 1M); google/gemini-2.5-flash-image has a
/// catalog cache-write rate; the remaining three publish none, so their write
/// rate is the input rate.
#[test]
fn december_9_2026_catalog_routes_are_priced_before_maker_delegation() {
	let provider = OpenRouterProvider::new();
	for (model, input, output, cache_write, cache_read) in [
		("openai/gpt-5-image", 10.00, 10.00, 10.00, 1.25),
		("openai/gpt-5.4-image-2", 8.00, 15.00, 8.00, 2.00),
		("google/gemini-2.5-flash-image", 0.30, 2.50, 0.0833333333333333, 0.03),
		("meta/muse-glimmer-30b", 0.30, 1.20, 0.30, 0.04),
		("google/gemini-3-pro-image", 2.00, 12.00, 0.375, 0.20),
		("google/gemini-3-pro-image-preview", 2.00, 12.00, 0.375, 0.20),
	] {
		let pricing = provider
			.get_model_pricing(model)
			.unwrap_or_else(|| panic!("{model} must be priced"));
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
		assert_eq!(pricing.cache_write_price_per_1m, cache_write, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, cache_read, "{model}");
	}

	// The route match runs on the lowercased id, so casing cannot bypass it.
	let upper = provider.get_model_pricing("OpenAI/GPT-5-Image").unwrap();
	assert_eq!(upper.input_price_per_1m, 10.00);
	assert_eq!(upper.cache_read_price_per_1m, 1.25);
}

/// Every `:batch`, `:free` and `:tee` id in OpenRouter's catalog, pinned to the rates
/// the catalog published on 2026-12-31 (93, 14 and 27 ids): a later catalog
/// change or a dropped row fails here. The rows are embedded rather than read from
/// `SUFFIXED_PRICING`, so the table and this expectation can drift apart.
#[test]
fn every_suffixed_catalog_id_is_priced_from_the_catalog() {
	let provider = OpenRouterProvider::new();
	for (model, input, output, cache_write, cache_read) in [
		("amazon/ergo-1.0:batch", 0.5, 1.498, 0.5, 0.015),
		("amazon/ergo-1.0:tee", 1.6, 5.05, 1.6, 0.0544),
		("anthropic/claude-fable-5.1:batch", 5.0, 25.0, 6.25, 0.125),
		("anthropic/claude-fable-5.2:batch", 4.0, 20.0, 5.0, 0.1),
		("anthropic/claude-fable-5:batch", 5.0, 25.0, 6.25, 0.5),
		("anthropic/claude-haiku-4.5:batch", 0.5, 2.5, 0.625, 0.05),
		("anthropic/claude-haiku-5.5:batch", 0.05, 0.25, 0.0625, 0.005),
		("anthropic/claude-opus-4.1:batch", 7.5, 37.5, 9.375, 0.75),
		("anthropic/claude-opus-4.5:batch", 2.5, 12.5, 3.125, 0.25),
		("anthropic/claude-opus-4.6:batch", 2.5, 12.5, 3.125, 0.25),
		("anthropic/claude-opus-4.7:batch", 2.5, 12.5, 3.125, 0.25),
		("anthropic/claude-opus-4.8:batch", 2.5, 12.5, 3.125, 0.25),
		("anthropic/claude-opus-5.5:batch", 2.0, 10.0, 2.5, 0.1),
		("anthropic/claude-opus-5.6:batch", 2.0, 10.0, 2.5, 0.1),
		("anthropic/claude-opus-5:batch", 2.5, 12.5, 3.125, 0.25),
		("anthropic/claude-sonnet-4.6:batch", 1.5, 7.5, 1.875, 0.15),
		("anthropic/claude-sonnet-5.5:batch", 1.0, 5.0, 1.25, 0.05),
		("anthropic/claude-sonnet-5.6:batch", 1.0, 5.0, 1.25, 0.05),
		("anthropic/claude-sonnet-5:batch", 1.0, 5.0, 1.25, 0.1),
		("deepseek/deepseek-v4-flash-0731:batch", 0.048, 0.144, 0.048, 0.012),
		("deepseek/deepseek-v4.1-flash-1017:batch", 0.035, 0.149, 0.035, 0.0029),
		("deepseek/deepseek-v4.1-flash-1017:tee", 0.3, 1.2, 0.3, 0.006),
		("deepseek/deepseek-v4.1-flash-1214:batch", 0.05, 0.15, 0.05, 0.0),
		("deepseek/deepseek-v4.1-flash-1214:tee", 0.21, 1.1, 0.21, 0.0021),
		("deepseek/deepseek-v4.1-flash:batch", 0.05, 0.15, 0.05, 0.004),
		("deepseek/deepseek-v3.2:tee", 1.42, 4.7, 1.42, 0.2982),
		("meta/muse-glimmer-1.5:tee", 0.3, 1.2, 0.3, 0.039),
		("mistralai/mistral-nemo:tee", 0.03, 0.03, 0.03, 0.015),
		("openai/gpt-oss-120b:tee", 0.12, 0.5, 0.12, 0.042),
		("qwen/qwen3-30b-a3b-instruct-2507:tee", 0.1, 0.32, 0.1, 0.05),
		("qwen/qwen3-coder-next:tee", 0.11, 0.8, 0.11, 0.0495),
		("qwen/qwen3-vl-30b-a3b-instruct:tee", 0.17, 0.65, 0.17, 0.085),
		("google/gemini-3-flash-preview:batch", 0.25, 1.5, 0.25, 0.25),
		("google/gemini-3.1-flash-lite-image:batch", 0.125, 0.75, 0.0, 0.0125),
		("google/gemini-3.1-flash-lite:batch", 0.125, 0.75, 0.125, 0.0125),
		("google/gemini-3.1-pro-preview:batch", 1.0, 6.0, 1.0, 1.0),
		("google/gemini-3.5-flash-lite:batch", 0.15, 1.25, 0.15, 0.015),
		("google/gemini-3.5-flash:batch", 0.75, 4.5, 0.75, 0.075),
		(
			"google/gemini-3.6-flash:batch",
			0.375,
			1.875,
			0.0416666666666667,
			0.0375,
		),
		(
			"google/gemini-3.7-flash:batch",
			0.375,
			1.875,
			0.0416666666666667,
			0.0375,
		),
		(
			"google/gemini-3.8-flash:batch",
			0.375,
			1.875,
			0.0416666666666667,
			0.0375,
		),
		("google/gemini-4-argon:batch", 2.0, 10.0, 2.0, 0.1),
		("google/gemini-4-carbon:batch", 2.0, 10.0, 2.0, 0.1),
		("google/gemini-4-hydrogen:batch", 0.75, 3.75, 0.75, 0.0375),
		("google/gemini-4-neon:batch", 1.5, 7.5, 1.5, 0.075),
		("google/gemini-helium:batch", 0.75, 3.75, 0.75, 0.0375),
		("google/gemini-nano-banana-2.1:batch", 0.75, 3.75, 0.0, 0.075),
		("google/gemini-nano-banana-3:batch", 0.75, 3.75, 0.0, 0.075),
		("google/gemma-4-26b-a4b-it:free", 0.0, 0.0, 0.0, 0.0),
		("google/gemma-4-26b-a4b-it:tee", 0.032, 0.117, 0.032, 0.00864),
		("google/gemma-4-31b-it:free", 0.0, 0.0, 0.0, 0.0),
		("google/gemma-4-31b-it:tee", 0.095, 0.29, 0.095, 0.05605),
		("liquid/lfm-3-1.7b:free", 0.0, 0.0, 0.0, 0.0),
		("meta/muse-ember-1.1:free", 0.0, 0.0, 0.0, 0.0),
		("meta/muse-glimmer-30b:batch", 0.24, 0.96, 0.24, 0.032),
		("minimax/minimax-m3:batch", 0.224, 0.88, 0.224, 0.0448),
		("mistralai/codestral-2508:batch", 0.15, 0.45, 0.15, 0.015),
		("mistralai/ministral-8b-2512:batch", 0.075, 0.075, 0.075, 0.0075),
		("mistralai/mistral-large-2512:batch", 0.25, 0.75, 0.25, 0.025),
		("mistralai/mistral-medium-3-5:batch", 0.75, 3.75, 0.75, 0.75),
		("mistralai/mistral-small-2603:batch", 0.075, 0.3, 0.075, 0.0075),
		("moonshotai/kimi-k3.1-pro:batch", 0.372, 5.583, 0.372, 0.1),
		("moonshotai/kimi-k3.1-pro:tee", 2.7, 13.5, 2.7, 0.27),
		("moonshotai/kimi-k3:batch", 2.28, 11.4, 2.28, 0.228),
		("moonshotai/kimi-k3:tee", 2.3, 12.0, 2.3, 0.17411),
		("morph/morph-v3-fast:batch", 0.4, 0.6, 0.4, 0.4),
		("morph/morph-v3-large:batch", 0.45, 0.95, 0.45, 0.45),
		("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", 0.0, 0.0, 0.0, 0.0),
		("nvidia/nemotron-3-ultra-550b-a55b:free", 0.0, 0.0, 0.0, 0.0),
		("nvidia/nemotron-3.5-lightning:free", 0.0, 0.0, 0.0, 0.0),
		("nvidia/nemotron-3.5-super-vl:free", 0.0, 0.0, 0.0, 0.0),
		("openai/gpt-4.1-mini:batch", 0.2, 0.8, 0.2, 0.2),
		("openai/gpt-4.1:batch", 1.0, 4.0, 1.0, 1.0),
		("openai/gpt-4o-mini:batch", 0.075, 0.3, 0.075, 0.075),
		("openai/gpt-4o:batch", 1.25, 5.0, 1.25, 1.25),
		("openai/gpt-5.1:batch", 0.625, 5.0, 0.625, 0.0625),
		("openai/gpt-5.2-pro:batch", 10.5, 84.0, 10.5, 10.5),
		("openai/gpt-5.2:batch", 0.875, 7.0, 0.875, 0.0875),
		("openai/gpt-5.4-mini:batch", 0.375, 2.25, 0.375, 0.0375),
		("openai/gpt-5.4-nano:batch", 0.1, 0.625, 0.1, 0.01),
		("openai/gpt-5.4-pro:batch", 15.0, 90.0, 15.0, 15.0),
		("openai/gpt-5.4:batch", 1.25, 7.5, 1.25, 0.125),
		("openai/gpt-5.5-pro:batch", 15.0, 90.0, 15.0, 15.0),
		("openai/gpt-5.5:batch", 2.5, 15.0, 2.5, 0.25),
		("openai/gpt-5.6-luna-pro:batch", 0.1, 0.6, 0.125, 0.01),
		("openai/gpt-5.6-luna:batch", 0.1, 0.6, 0.125, 0.01),
		("openai/gpt-5.6-sol-pro:batch", 2.5, 15.0, 3.125, 0.25),
		("openai/gpt-5.6-sol:batch", 2.5, 15.0, 3.125, 0.25),
		("openai/gpt-5.6-terra-pro:batch", 1.0, 6.0, 1.25, 0.1),
		("openai/gpt-5.6-terra:batch", 1.0, 6.0, 1.25, 0.1),
		("openai/gpt-6-astra-pro:batch", 5.0, 25.0, 6.25, 0.5),
		("openai/gpt-6-astra:batch", 5.0, 25.0, 6.25, 0.5),
		("openai/gpt-6-luna-pro:batch", 0.05, 0.25, 0.0625, 0.005),
		("openai/gpt-6-luna:batch", 0.05, 0.25, 0.0625, 0.005),
		("openai/gpt-6-sol-pro:batch", 1.0, 5.0, 1.25, 0.1),
		("openai/gpt-6-sol:batch", 1.0, 5.0, 1.25, 0.1),
		("openai/gpt-6.1-sol-pro:batch", 1.0, 5.0, 1.25, 0.05),
		("openai/gpt-6.1-sol:batch", 1.0, 5.0, 1.25, 0.05),
		("openai/gpt-6.1-terra-pro:batch", 0.5, 2.5, 0.625, 0.025),
		("openai/gpt-6.1-terra:batch", 0.5, 2.5, 0.625, 0.025),
		("openai/gpt-6.2-astra-pro:batch", 4.0, 20.0, 5.0, 0.2),
		("openai/gpt-6.2-astra:batch", 4.0, 20.0, 5.0, 0.2),
		("openai/gpt-6.2-sol-pro:batch", 1.0, 5.0, 1.25, 0.05),
		("openai/gpt-6.2-sol:batch", 1.0, 5.0, 1.25, 0.05),
		("openai/gpt-6.3-astra:batch", 4.0, 20.0, 5.0, 0.2),
		("openai/gpt-oss-120b:batch", 0.0296, 0.136, 0.0296, 0.0148),
		("openai/gpt-oss-20b:batch", 0.024, 0.112, 0.024, 0.012),
		("particle-ai/particle-1:free", 0.0, 0.0, 0.0, 0.0),
		("qwen/qwen3.5-27b:tee", 0.225, 1.88, 0.225, 0.05625),
		("qwen/qwen3.6-27b:tee", 0.31, 3.04, 0.31, 0.1178),
		("qwen/qwen3.7-plus:batch", 0.23, 0.92, 0.23, 0.23),
		("qwen/qwen3.8-27b:batch", 0.12, 1.5, 0.12, 0.03),
		("prime-intellect/intellect-4:free", 0.0, 0.0, 0.0, 0.0),
		("qwen/qwen3.8-27b:tee", 0.04, 1.25, 0.04, 0.01632),
		("qwen/qwen3.8-max-0902:batch", 1.15, 3.45, 1.15, 1.15),
		("qwen/qwen4-35b-a3b:batch", 0.03, 0.18, 0.03, 0.002),
		("qwen/qwen4-35b-a3b:tee", 0.029, 0.175, 0.029, 0.00145),
		("recursive/flint-v1.1:free", 0.0, 0.0, 0.0, 0.0),
		("scaledown/toolcall-fast:free", 0.0, 0.0, 0.0, 0.0),
		("scaledown/toolcall:free", 0.0, 0.0, 0.0, 0.0),
		("thinkingmachines/inkling-2-mini:tee", 0.06, 0.24, 0.06, 0.02838),
		("thinkingmachines/inkling-2-small:tee", 0.3, 1.0, 0.3, 0.03),
		("thinkingmachines/inkling-small:batch", 0.36, 0.96, 0.36, 0.08),
		("x-ai/grok-4.3:batch", 1.0, 2.0, 1.0, 0.16),
		("x-ai/grok-4.6:batch", 1.6, 4.8, 1.6, 0.4),
		("x-ai/grok-4.7:batch", 1.6, 4.8, 1.6, 0.4),
		("z-ai/glm-5.1:tee", 1.95, 6.2, 1.95, 0.312),
		("z-ai/glm-5.3-flash:batch", 0.023, 0.068, 0.023, 0.009),
		("z-ai/glm-5.3-flash:tee", 0.08, 0.5, 0.08, 0.012),
		("z-ai/glm-5.3:batch", 0.28, 1.249, 0.28, 0.061),
		("z-ai/glm-5.3:free", 0.0, 0.0, 0.0, 0.0),
		("z-ai/glm-5.3:tee", 1.8, 5.75, 1.8, 0.45),
		("~deepseek/deepseek-flash-latest:tee", 0.21, 1.1, 0.21, 0.0021),
		("~moonshotai/kimi-latest:tee", 2.3, 12.0, 2.3, 0.17411),
		("~moonshotai/kimi-pro-latest:tee", 2.7, 13.5, 2.7, 0.27),
		("~recursive/flint-latest:free", 0.0, 0.0, 0.0, 0.0),
		("~z-ai/glm-flash-latest:tee", 0.08, 0.5, 0.08, 0.012),
		("~z-ai/glm-latest:free", 0.0, 0.0, 0.0, 0.0),
		("~z-ai/glm-latest:tee", 1.8, 5.75, 1.8, 0.45),
	] {
		let pricing = provider
			.get_model_pricing(model)
			.unwrap_or_else(|| panic!("{model} must be priced"));
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
		assert_eq!(pricing.cache_write_price_per_1m, cache_write, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, cache_read, "{model}");
	}

	// The non-suffixed ids keep the price they had before the suffixed table.
	for (model, input, output, cache_write, cache_read) in [
		("meta/muse-glimmer-30b", 0.30, 1.20, 0.30, 0.04),
		("meta/muse-ember-1.1", 0.07, 0.35, 0.07, 0.002),
		("openai/gpt-6.2-astra", 8.00, 40.00, 10.00, 0.40),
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

/// Ids OpenRouter serves that the maker's table does not price must reach the
/// reference table instead of returning no price at all. Catalog ids as of
/// 2026-12-09.
#[test]
fn maker_table_gaps_fall_back_to_the_reference_table() {
	let provider = OpenRouterProvider::new();
	for model in [
		"anthropic/claude-sonnet-4.5",
		"anthropic/claude-opus-4.1",
		"openai/gpt-oss-120b",
		"openai/gpt-oss-20b",
		"openai/gpt-oss-safeguard-20b",
		"openai/gpt-5.1-codex",
		"openai/gpt-5.1-codex-mini",
		"openai/gpt-5.1-codex-max",
		"openai/gpt-5.2-codex",
		"openai/gpt-4.1-nano",
		"openai/gpt-4o-2024-05-13",
		"google/gemma-4-26b-a4b-it",
		"google/gemma-4-31b-it",
		"google/gemma-3-4b-it",
		"google/gemma-3-12b-it",
		"google/gemma-3-27b-it",
		"google/gemini-3-pro-image",
		"google/gemini-3.1-flash-image",
		"google/gemini-3.1-flash-lite-image",
		"google/gemini-nano-banana-3",
	] {
		assert!(provider.get_model_pricing(model).is_some(), "{model} must be priced");
	}

	// Google's own API no longer serves these two, OpenRouter still sells them.
	for (model, input, output, cache_read) in [
		("google/gemini-3.5-flash", 1.50, 9.00, 0.15),
		("google/gemini-2.5-pro", 1.25, 10.00, 0.125),
		("paperinstruments/ultramarine-1.5-flash", 0.30, 1.00, 0.03),
	] {
		let pricing = provider.get_model_pricing(model).unwrap();
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, cache_read, "{model}");
	}

	// A route the maker table prices keeps the maker's rate.
	let sonnet = provider.get_model_pricing("anthropic/claude-sonnet-5").unwrap();
	assert_eq!(sonnet.input_price_per_1m, 2.00);
	assert_eq!(sonnet.output_price_per_1m, 10.00);
	assert_eq!(sonnet.cache_read_price_per_1m, 0.20);
}
#[test]
fn the_default_provider_is_the_openrouter_provider() {
	let provider = OpenRouterProvider::default();
	assert_eq!(provider.name(), "openrouter");
}

#[test]
#[serial_test::serial]
fn the_api_key_comes_from_the_environment_and_its_absence_is_named() {
	let _env = EnvGuard::new().remove(OPENROUTER_API_KEY_ENV);
	let error = match OpenRouterProvider::new().get_api_key() {
		Ok(_) => panic!("a missing key must be an error"),
		Err(error) => error,
	};
	assert!(error.to_string().contains(OPENROUTER_API_KEY_ENV), "{error}");

	let _env = EnvGuard::new().set(OPENROUTER_API_KEY_ENV, "env-key");
	assert_eq!(OpenRouterProvider::new().get_api_key().unwrap(), "env-key");
}

/// A model the reference table lists answers from its row; one it does not
/// list falls back to the family heuristics and the router defaults.
#[test]
fn capabilities_come_from_the_reference_row_and_fall_back_for_unlisted_models() {
	let provider = OpenRouterProvider::new();

	assert!(provider.supports_video("perceptron-ai/perceptron-mk1.5"));
	assert_eq!(provider.get_max_input_tokens("perceptron-ai/perceptron-mk1.5"), 36_864);
	assert!(!provider.supports_video("schematron-v2-turbo"));
	assert_eq!(provider.get_max_input_tokens("schematron-v2-turbo"), 128_000);
	assert!(provider.supports_structured_output("schematron-v2-turbo"));
	assert!(!provider.supports_structured_output("nvidia/nemotron-3.5-lightning-30b-a3b"));

	// Unlisted: no row, so the heuristics answer.
	assert_eq!(provider.get_max_input_tokens("example/unlisted-claude-zz"), 200_000);
	assert_eq!(provider.get_max_input_tokens("example/unlisted-model"), 262_144);
	assert!(!provider.supports_video("example/unlisted-model"));
	// OpenRouter routes structured output by default unless a row says otherwise.
	assert!(provider.supports_structured_output("example/unlisted-model"));
	// The Flint routes are known to take a schema.
	assert!(provider.supports_structured_output("recursive/flint-v1.1:free"));
	assert!(provider.supports_structured_output("~recursive/flint-latest:free"));
}

#[tokio::test]
#[serial_test::serial]
async fn cached_messages_media_and_tool_calls_reach_the_request_as_content_parts() {
	use crate::llm::types::{ImageAttachment, ImageData, SourceType, VideoAttachment, VideoData};
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(
		200,
		crate::test_support::mock_http::chat_completion_body("ok"),
	)]);
	let _env = EnvGuard::new().set("OPENROUTER_API_URL", mock.url.clone());

	let mut user = Message::user("look at this");
	user.cached = true;
	user.images = Some(vec![ImageAttachment {
		data: ImageData::Base64("aW1hZ2U=".to_owned()),
		media_type: "image/png".to_owned(),
		source_type: SourceType::Url,
		dimensions: None,
		size_bytes: None,
	}]);
	user.videos = Some(vec![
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

	let mut cached_assistant = Message::assistant("calling");
	cached_assistant.cached = true;
	cached_assistant.tool_calls = Some(serde_json::json!([
		{"id": "call_1", "name": "lookup", "arguments": {"q": "x"}}
	]));

	let mut plain_assistant = Message::assistant("calling again");
	plain_assistant.tool_calls = Some(serde_json::json!([
		{"id": "call_2", "name": "lookup", "arguments": {}}
	]));

	let mut silent_assistant = Message::assistant("");
	silent_assistant.tool_calls = Some(serde_json::json!([
		{"id": "call_3", "name": "lookup", "arguments": {}}
	]));

	let mut tool = Message::tool("result", "call_1", "lookup");
	tool.cached = true;

	let params = ChatCompletionParams::new(
		&[user, cached_assistant, plain_assistant, silent_assistant, tool],
		"openai/gpt-4o",
		10,
	)
	.with_api_key("mock-key".to_owned());
	OpenRouterProvider::new().chat_completion(params).await.unwrap();

	let requests = mock.requests();
	let body: serde_json::Value = serde_json::from_str(&requests.last().unwrap().body).unwrap();
	let messages = body["messages"].as_array().unwrap();

	// The cached user turn is a parts array: text with a cache marker, then
	// the image and both videos.
	let user_content = &messages[0]["content"];
	assert_eq!(user_content[0]["text"], "look at this");
	assert_eq!(
		user_content[0]["cache_control"],
		serde_json::json!({"type": "ephemeral"})
	);
	assert_eq!(user_content[1]["image_url"]["url"], "data:image/png;base64,aW1hZ2U=");
	assert_eq!(user_content[2]["video_url"]["url"], "data:video/mp4;base64,dmlkZW8=");
	assert_eq!(user_content[3]["video_url"]["url"], "https://example.com/clip.mp4");

	// A cached assistant turn keeps its text as a marked part beside its calls.
	assert_eq!(messages[1]["content"][0]["text"], "calling");
	assert_eq!(
		messages[1]["content"][0]["cache_control"],
		serde_json::json!({"type": "ephemeral"})
	);
	assert_eq!(messages[1]["tool_calls"][0]["function"]["name"], "lookup");
	assert_eq!(messages[1]["tool_calls"][0]["function"]["arguments"], "{\"q\":\"x\"}");

	// An uncached assistant turn with text sends the text itself.
	assert_eq!(messages[2]["content"], "calling again");

	// An assistant turn with calls and no text sends no content at all.
	assert!(messages[3]["content"].is_null());

	// A cached tool result is a marked text part.
	assert_eq!(messages[4]["content"][0]["text"], "result");
	assert_eq!(
		messages[4]["content"][0]["cache_control"],
		serde_json::json!({"type": "ephemeral"})
	);
	assert_eq!(messages[4]["tool_call_id"], "call_1");
	assert_eq!(messages[4]["name"], "lookup");
}

/// `cache_lifetime` promises an hour for a long Claude cache, so the marker has
/// to ask for it.
#[test]
fn only_claude_routes_get_the_hour_a_cached_message_asks_for() {
	let mut system = Message::system("rules").with_cache_marker();
	system.cache_ttl = Some("1h".to_owned());
	let tail = Message::user("hi").with_cache_marker();
	let short = serde_json::json!({"type": "ephemeral"});
	let hour = serde_json::json!({"type": "ephemeral", "ttl": "1h"});
	for (model, expected) in [
		("anthropic/claude-opus-5.6", &hour),
		("openai/gpt-6.2-sol", &short),
		("qwen/qwen4-max", &short),
	] {
		let params = ChatCompletionParams::new(&[system.clone(), tail.clone()], model, 10);
		let body = build_request_body(&params, None).unwrap();
		assert_eq!(&body["messages"][0]["content"][0]["cache_control"], expected, "{model}");
		assert_eq!(body["messages"][1]["content"][0]["cache_control"], short, "{model}");
	}
}

#[tokio::test]
#[serial_test::serial]
async fn a_json_object_request_is_sent_as_response_format_json_object() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(
		200,
		crate::test_support::mock_http::chat_completion_body("{}"),
	)]);
	let _env = EnvGuard::new().set("OPENROUTER_API_URL", mock.url.clone());

	let mut params = ChatCompletionParams::new(&[], "openai/gpt-4o", 10).with_api_key("mock-key".to_owned());
	params.response_format = Some(crate::llm::types::StructuredOutputRequest::json());
	OpenRouterProvider::new().chat_completion(params).await.unwrap();

	let requests = mock.requests();
	let body: serde_json::Value = serde_json::from_str(&requests.last().unwrap().body).unwrap();
	assert_eq!(body["response_format"], serde_json::json!({"type": "json_object"}));
}

#[tokio::test]
#[serial_test::serial]
async fn a_retryable_status_is_retried_with_the_same_request() {
	let mut replies = Vec::new();
	// The catalog is fetched once per process; a test that runs before this
	// one may already have filled it.
	if CATALOG.get().is_none() {
		replies.push((200, serde_json::json!({"data": []}).to_string()));
	}
	replies.push((503, serde_json::json!({"error": {"message": "overloaded"}}).to_string()));
	replies.push((200, crate::test_support::mock_http::chat_completion_body("recovered")));
	let mock = crate::test_support::mock_http::MockHttp::start(replies);
	let _env = EnvGuard::new().set("OPENROUTER_API_URL", mock.url.clone());

	let params = ChatCompletionParams::new(&[], "openai/gpt-4o", 10)
		.with_api_key("mock-key".to_owned())
		.with_max_retries(2)
		.with_retry_timeout(std::time::Duration::from_millis(1));
	let response = OpenRouterProvider::new().chat_completion(params).await.unwrap();
	assert_eq!(response.content, "recovered");

	let chat_requests: Vec<_> = mock
		.requests()
		.into_iter()
		.filter(|request| request.path == "/v1/chat/completions")
		.collect();
	assert_eq!(chat_requests.len(), 2);
	assert_eq!(chat_requests[0].body, chat_requests[1].body);
}
