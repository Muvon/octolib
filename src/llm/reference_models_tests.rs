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

/// A router keeps a request on the same model when it moves between hosts, so
/// every host's spelling of one model must resolve to one id — and a name that
/// only fuzzily matches an entry must not claim to be that model.
#[test]
fn reference_model_id_names_one_model_across_hosts() {
	for model in [
		"kimi-k2.7-code",
		"kimi-2.7-code",
		"@cf/moonshotai/kimi-k2.7-code",
		"moonshotai/Kimi-K2.7-Code",
	] {
		assert_eq!(reference_model_id(model), Some("kimi-k2.7-code"), "{model}");
	}
	assert_eq!(reference_model_id("kimi-2.6"), Some("kimi-k2.6"));
	assert_eq!(reference_model_id("gemini-4-helium"), Some("gemini-helium"));
	for model in ["muse-wonder-1.0", "meta/muse-wonder"] {
		assert_eq!(reference_model_id(model), Some("muse-wonder-1.0"));
	}
	for model in ["muse-ember-1.0", "meta/muse-ember"] {
		assert_eq!(reference_model_id(model), Some("muse-ember-1.0"));
	}
	assert_eq!(
		reference_model_id("kimi-k2.7-code-highspeed"),
		Some("kimi-k2.7-code-highspeed")
	);
	assert_eq!(reference_model_id("deepseek-v4.1-flash:cloud"), None);
	assert_eq!(reference_model_id("no-such-model"), None);
}

#[test]
fn december_2026_models_resolve_with_documented_capabilities_and_pricing() {
	for (model, capabilities, pricing) in [
		(
			"stepfun/step-5",
			caps(true, true, true, 1_048_576),
			pricing(1.00, 2.70, 1.00, 0.10),
		),
		(
			"radixark/daisyrose-27b",
			caps(true, false, true, 262_144),
			pricing(0.20, 2.50, 0.20, 0.05),
		),
		(
			"inclusionai/ling-3.2-air",
			caps(true, false, false, 262_144),
			pricing(0.50, 1.00, 0.50, 0.05),
		),
		(
			"inclusionai/lingsante-3.1-air-vl",
			caps(true, false, true, 131_072),
			pricing(0.12, 0.36, 0.12, 0.024),
		),
		(
			"mistralai/pixtral-large-2502",
			caps(true, false, false, 128_000),
			pricing(2.00, 6.00, 2.00, 2.00),
		),
		(
			"upstage/solar-pro-4-contributor",
			caps(false, false, true, 524_288),
			pricing(0.09, 0.36, 0.09, 0.018),
		),
		(
			"upstage/solar-mini-4-5",
			caps(false, false, true, 524_288),
			pricing(0.03, 0.12, 0.03, 0.003),
		),
		(
			"xiaomi/mimo-v2.6-flash-mopd",
			caps(true, true, true, 1_048_576),
			pricing(0.50, 1.00, 0.50, 0.05),
		),
		(
			"recursive/flint-v1.1:free",
			caps(false, false, false, 262_144),
			pricing(0.0, 0.0, 0.0, 0.0),
		),
		(
			"~recursive/flint-latest:free",
			caps(false, false, false, 262_144),
			pricing(0.0, 0.0, 0.0, 0.0),
		),
		(
			"flint-40b-free",
			caps(false, false, false, 262_144),
			pricing(0.0, 0.0, 0.0, 0.0),
		),
		(
			"scaledown/toolcall:free",
			caps(false, false, false, 1_000_000),
			pricing(0.0, 0.0, 0.0, 0.0),
		),
		(
			"amazon/ergo-1.0",
			caps(false, false, true, 1_048_576),
			pricing(1.0, 3.0, 1.25, 0.03),
		),
		(
			"Amazon-FMR/Ergo",
			caps(false, false, true, 1_048_576),
			pricing(1.0, 3.0, 1.25, 0.03),
		),
		(
			"~google/gemini-hydrogen-latest",
			caps(true, true, true, 1_048_576),
			pricing(1.5, 7.5, 1.0 / 12.0, 0.075),
		),
		(
			"~google/gemini-carbon-latest",
			caps(true, true, true, 1_048_576),
			pricing(4.0, 20.0, 0.375, 0.2),
		),
		(
			"~google/gemini-neon-latest",
			caps(true, true, true, 1_048_576),
			pricing(3.0, 15.0, 1.0 / 12.0, 0.15),
		),
		(
			"~moonshotai/kimi-pro-latest",
			caps(true, true, true, 1_048_576),
			pricing(0.30, 8.00, 0.30, 0.15),
		),
		(
			"minimax/minimax-m4",
			caps(true, true, false, 1_000_000),
			pricing(0.8, 3.1, 0.0, 0.05),
		),
	] {
		assert_same_capabilities(get_reference_capabilities(model).unwrap(), capabilities.unwrap());
		assert_same_pricing(get_reference_pricing(model).unwrap(), pricing.unwrap());
		assert!(reference_model_id(model).is_some(), "{model}");
	}
}

#[test]
fn october_2026_models_resolve_with_documented_capabilities_and_pricing() {
	for (model, capabilities, pricing) in [
		(
			"meta/muse-wonder",
			caps(true, true, true, 1_048_576),
			pricing(4.00, 20.00, 4.00, 0.20),
		),
		(
			"meta/muse-spark-open",
			caps(true, true, true, 1_048_576),
			pricing(1.25, 4.25, 1.25, 0.15),
		),
		(
			"nvidia/nemotron-3.5-super-vl",
			caps(true, true, true, 1_048_576),
			pricing(0.15, 0.50, 0.15, 0.02),
		),
		(
			"liquid/lfm-2.5-24b-a2b",
			caps(false, false, true, 128_000),
			pricing(0.05, 0.70, 0.05, 0.025),
		),
		(
			"stepfun/step-5-preview",
			caps(true, true, true, 1_048_576),
			pricing(1.00, 2.70, 1.00, 0.10),
		),
		(
			"moondream/moondream3.1-9b-a2b",
			caps(true, false, false, 32_000),
			pricing(0.30, 2.50, 0.30, 0.30),
		),
		(
			"moondream/moondream3-preview",
			caps(true, false, false, 32_000),
			pricing(0.30, 2.50, 0.30, 0.30),
		),
		(
			"thinkingmachines/Inkling-2-Small",
			caps(true, false, false, 262_144),
			pricing(0.30, 1.00, 0.00, 0.03),
		),
		(
			"thinkingmachines/Inkling-2-Mini",
			caps(true, false, false, 262_144),
			pricing(0.15, 0.50, 0.00, 0.015),
		),
	] {
		assert_same_capabilities(get_reference_capabilities(model).unwrap(), capabilities.unwrap());
		assert_same_pricing(get_reference_pricing(model).unwrap(), pricing.unwrap());
		assert_eq!(
			proxy_route_enforces_response_schema(model),
			capabilities.unwrap().structured_output,
		);
		assert!(reference_model_id(model).is_some(), "{model}");
	}
}

#[test]
fn late_2026_models_resolve_with_documented_capabilities_and_pricing() {
	for (model, capabilities, pricing) in [
		(
			"meta/muse-ember",
			caps(true, true, true, 1_048_576),
			pricing(0.10, 0.50, 0.10, 0.004),
		),
		(
			"anthropic/claude-fable-5.2",
			caps(true, false, true, 1_000_000),
			pricing(8.00, 40.00, 10.00, 0.20),
		),
		(
			"claude-mythos-5-2",
			caps(true, false, true, 1_000_000),
			pricing(8.00, 40.00, 10.00, 0.20),
		),
		(
			"moonshotai/kimi-k3.2-flash",
			caps(true, true, true, 1_048_576),
			pricing(0.30, 1.20, 0.30, 0.006),
		),
		(
			"anthropic/claude-sonnet-5.6",
			caps(true, false, true, 1_000_000),
			pricing(2.00, 10.00, 2.50, 0.10),
		),
		(
			"openai/gpt-6.2-cyber",
			caps(false, false, true, 922_000),
			pricing(40.00, 200.00, 50.00, 2.00),
		),
		(
			"subquadratic/subq-savant-1.5",
			caps(true, false, true, 4_194_304),
			pricing(0.05, 0.25, 0.05, 0.005),
		),
		(
			"anthropic/claude-opus-5.6",
			caps(true, false, true, 1_000_000),
			pricing(4.00, 20.00, 5.00, 0.20),
		),
	] {
		assert_same_capabilities(get_reference_capabilities(model).unwrap(), capabilities.unwrap());
		assert_same_pricing(get_reference_pricing(model).unwrap(), pricing.unwrap());
		assert!(reference_model_id(model).is_some(), "{model}");
	}
}

/// The verifier route the completion gate runs on. The openrouter catalogue
/// advertises structured_outputs=false for this model while the live route
/// honours a strict json_schema, so the entry is measured rather than
/// inherited — and an entry that never matches would silently fall back to
/// the optimistic "unknown models enforce" default.
#[test]
fn qwen_3_7_flash_resolves_for_the_openrouter_route() {
	let caps =
		get_reference_capabilities("qwen/qwen3.7-flash").expect("qwen3.7-flash must resolve to a reference entry");
	assert!(caps.structured_output);
	assert_eq!(caps.max_input_tokens, 1_000_000);
	assert!(proxy_route_enforces_response_schema("qwen/qwen3.7-flash"));
	let pricing = get_reference_pricing("qwen/qwen3.7-flash").expect("qwen3.7-flash must resolve to reference pricing");
	assert_eq!(pricing.input_price_per_1m, 0.03);
	assert_eq!(pricing.output_price_per_1m, 0.13);
}

/// Ollama names V4.1 Flash by its model card, not by DeepSeek's `deepseek-flash`
/// route, and that spelling also contains the generic `deepseek-v4` pattern — a
/// miss here bills V4 Flash's rate and reports the model as blind.
#[test]
fn deepseek_v4_1_flash_resolves_by_its_model_card_name() {
	for model in ["deepseek-v4.1-flash:cloud", "deepseek-v4.1-flash"] {
		let caps = get_reference_capabilities(model).expect("deepseek-v4.1-flash must resolve to a reference entry");
		assert!(caps.vision);
		assert_eq!(caps.max_input_tokens, 1_000_000);
		let pricing = get_reference_pricing(model).expect("deepseek-v4.1-flash must resolve to reference pricing");
		assert_eq!(pricing.input_price_per_1m, 0.3);
		assert_eq!(pricing.output_price_per_1m, 1.2);
		assert_eq!(pricing.cache_read_price_per_1m, 0.006);
	}
}

/// The 1214 snapshot and Zen's free route each need their own row: both ids
/// contain `deepseek-v4.1-flash`, whose row would bill the free route and
/// report 1214 as a fuzzy match rather than its own model.
#[test]
fn deepseek_v4_1_flash_1214_and_free_routes_resolve_their_own_rows() {
	let snapshot = get_reference_pricing("deepseek/deepseek-v4.1-flash-1214").unwrap();
	assert_eq!(
		(
			snapshot.input_price_per_1m,
			snapshot.output_price_per_1m,
			snapshot.cache_write_price_per_1m,
			snapshot.cache_read_price_per_1m
		),
		(0.3, 1.2, 0.3, 0.006)
	);
	let caps = get_reference_capabilities("deepseek-v4.1-flash-1214").unwrap();
	assert!(caps.vision);
	assert_eq!(caps.max_input_tokens, 1_048_576);
	assert_eq!(
		reference_model_id("deepseek-ai/DeepSeek-V4.1-Flash-1214"),
		Some("deepseek-v4.1-flash-1214")
	);

	let free = get_reference_pricing("deepseek-v4.1-flash-free").unwrap();
	assert_eq!(free.input_price_per_1m, 0.0);
	assert_eq!(free.output_price_per_1m, 0.0);
	assert_eq!(
		get_reference_capabilities("deepseek-v4.1-flash-free")
			.unwrap()
			.max_input_tokens,
		200_000
	);
}

fn assert_same_capabilities(left: ModelCapabilities, right: ModelCapabilities) {
	assert_eq!(left.vision, right.vision);
	assert_eq!(left.video, right.video);
	assert_eq!(left.structured_output, right.structured_output);
	assert_eq!(left.max_input_tokens, right.max_input_tokens);
}

fn assert_same_pricing(left: ModelPricing, right: ModelPricing) {
	assert_eq!(left.input_price_per_1m, right.input_price_per_1m);
	assert_eq!(left.output_price_per_1m, right.output_price_per_1m);
	assert_eq!(left.cache_write_price_per_1m, right.cache_write_price_per_1m);
	assert_eq!(left.cache_read_price_per_1m, right.cache_read_price_per_1m);
}

/// The reference table is the pricing fallback for aggregator routes
/// (OpenCode Zen, Ollama, NVIDIA, local). Drift from the first-party
/// provider tables silently misbills those routes, so they must agree.
#[test]
fn reference_pricing_matches_first_party_provider_tables() {
	use crate::llm::providers::{AnthropicProvider, GoogleVertexProvider, MinimaxProvider};
	use crate::llm::traits::AiProvider;

	let anthropic = AnthropicProvider::new();
	for model in [
		"claude-fable-5",
		"claude-fable-5-2",
		"claude-mythos-5-2",
		"claude-opus-5-6",
		"claude-opus-5-5",
		"claude-opus-5",
		"claude-sonnet-5",
		"claude-sonnet-5-6",
		"claude-sonnet-5-5",
		"claude-opus-4-8",
		"claude-haiku-4-5",
	] {
		assert_same_pricing(
			get_reference_pricing(model).unwrap(),
			anthropic.get_model_pricing(model).unwrap(),
		);
	}

	let google = GoogleVertexProvider::new();
	for model in [
		"gemini-4-argon",
		"gemini-4-carbon",
		"gemini-4-hydrogen",
		"gemini-helium",
		"gemini-4-helium",
		"gemini-3.8-flash",
		"gemini-3.7-flash",
		"gemini-3.6-flash",
		"gemini-3.5-flash-lite",
		"gemini-3.1-pro",
		"gemini-3.1-flash-lite",
		"gemini-3-flash",
	] {
		assert_same_pricing(
			get_reference_pricing(model).unwrap(),
			google.get_model_pricing(model).unwrap(),
		);
	}

	let minimax = MinimaxProvider::new();
	for model in ["MiniMax-M4", "MiniMax-M3.1-Flash-Preview"] {
		assert_same_pricing(
			get_reference_pricing(model).unwrap(),
			minimax.get_model_pricing(model).unwrap(),
		);
	}
}

#[test]
fn unified_properties_can_return_capabilities_and_pricing() {
	let props = get_reference_model_properties("llama3.1:8b").unwrap();
	assert!(props.capabilities.unwrap().structured_output);
	assert_eq!(props.pricing.unwrap().input_price_per_1m, 0.10);
}

#[test]
fn opus_5_properties_match_anthropic_model_facts() {
	let props = get_reference_model_properties("claude-opus-5").unwrap();
	assert_eq!(props.capability_pattern, Some("claude-opus-5"));
	assert_eq!(props.pricing_pattern, Some("claude-opus-5"));

	let capabilities = props.capabilities.unwrap();
	assert!(capabilities.vision);
	assert!(!capabilities.video);
	assert!(capabilities.structured_output);
	assert_eq!(capabilities.max_input_tokens, 1_000_000);

	let pricing = props.pricing.unwrap();
	assert_eq!(pricing.input_price_per_1m, 5.0);
	assert_eq!(pricing.output_price_per_1m, 25.0);
	assert_eq!(pricing.cache_write_price_per_1m, 6.25);
	assert_eq!(pricing.cache_read_price_per_1m, 0.50);
}

#[test]
fn pricing_only_entries_do_not_imply_capabilities() {
	let props = get_reference_model_properties("qwen-plus-latest").unwrap();
	assert!(props.pricing.is_some());
	assert_eq!(props.pricing_pattern, Some("qwen-plus"));
	assert_eq!(props.capability_pattern, None);
	assert!(get_reference_capabilities("qwen-plus-latest").is_none());
}

#[test]
fn unified_properties_merge_independent_best_matches() {
	// Capabilities come from the specific variant, pricing from the family entry.
	let props = get_reference_model_properties("phi-4-multimodal").unwrap();
	assert_eq!(props.capability_pattern, Some("phi-4-multimodal"));
	assert_eq!(props.pricing_pattern, Some("phi-4"));
	assert_eq!(
		props.capabilities.unwrap().max_input_tokens,
		get_reference_capabilities("phi-4-multimodal").unwrap().max_input_tokens
	);
	assert_eq!(
		props.pricing.unwrap().input_price_per_1m,
		get_reference_pricing("phi-4-multimodal").unwrap().input_price_per_1m
	);
}

#[test]
fn proxy_policy_uses_known_structured_output_and_keeps_unknowns_optimistic() {
	assert!(proxy_route_enforces_response_schema("deepseek-v4-pro"));
	assert!(!proxy_route_enforces_response_schema("mistral-7b"));
	assert!(proxy_route_enforces_response_schema("unknown/provider-model"));
}

#[test]
fn every_capability_entry_is_reachable() {
	for entry in REFERENCE_MODELS {
		if let Some(expected) = entry.capabilities {
			let actual = get_reference_capabilities(entry.pattern)
				.unwrap_or_else(|| panic!("missing capabilities for {}", entry.pattern));
			assert_same_capabilities(actual, expected);

			let props = get_reference_model_properties(entry.pattern)
				.unwrap_or_else(|| panic!("missing properties for {}", entry.pattern));
			assert_eq!(props.capability_pattern, Some(entry.pattern));
			assert_same_capabilities(props.capabilities.unwrap(), expected);
		}
	}
}

#[test]
fn every_pricing_entry_is_reachable() {
	for entry in REFERENCE_MODELS {
		if let Some(standard) = entry.pricing {
			// Rows hold standard rates; lookups apply Google's dated rates.
			let now = std::time::SystemTime::now();
			let expected = gemini_pricing_at(GeminiApi::Vertex, entry.pattern, standard, now);
			let actual =
				get_reference_pricing(entry.pattern).unwrap_or_else(|| panic!("missing pricing for {}", entry.pattern));
			assert_same_pricing(actual, expected);

			let props = get_reference_model_properties(entry.pattern)
				.unwrap_or_else(|| panic!("missing properties for {}", entry.pattern));
			assert_eq!(props.pricing_pattern, Some(entry.pattern));
			assert_same_pricing(props.pricing.unwrap(), expected);
		}
	}
}

/// The October 2026 model watch: every new family resolves through the
/// reference table, so aggregators and proxies can price it too.
#[test]
fn october_2026_additions_resolve_with_documented_capabilities_and_pricing() {
	for (model, capabilities, pricing) in [
		(
			"openai/gpt-6.1-terra",
			caps(true, false, true, 922_000),
			pricing(1.00, 5.00, 1.25, 0.05),
		),
		(
			"qwen/qwen3.5-omni-plus",
			caps(true, true, false, 196_608),
			pricing(1.40, 8.30, 1.40, 1.40),
		),
	] {
		assert_same_capabilities(get_reference_capabilities(model).unwrap(), capabilities.unwrap());
		assert_same_pricing(get_reference_pricing(model).unwrap(), pricing.unwrap());
		assert_eq!(
			proxy_route_enforces_response_schema(model),
			capabilities.unwrap().structured_output,
		);
		assert!(reference_model_id(model).is_some(), "{model}");
	}
}

/// GPT-6.2 (Nov 2026) resolves through the reference table, so aggregators
/// and proxies can price it too.
#[test]
fn gpt_6_2_models_resolve_with_documented_capabilities_and_pricing() {
	for (model, capabilities, pricing) in [
		(
			"openai/gpt-6.3-astra",
			caps(true, false, true, 922_000),
			pricing(8.00, 40.00, 10.00, 0.40),
		),
		(
			"openai/gpt-6.2-astra",
			caps(true, false, true, 922_000),
			pricing(8.00, 40.00, 10.00, 0.40),
		),
		(
			"openai/gpt-6.2-sol",
			caps(true, false, true, 922_000),
			pricing(2.00, 10.00, 2.50, 0.10),
		),
	] {
		assert_same_capabilities(get_reference_capabilities(model).unwrap(), capabilities.unwrap());
		assert_same_pricing(get_reference_pricing(model).unwrap(), pricing.unwrap());
		assert!(proxy_route_enforces_response_schema(model), "{model}");
		assert!(reference_model_id(model).is_some(), "{model}");
	}
}

/// qwen-long has no published international USD rate, so it carries
/// capabilities only and must not report a price.
#[test]
fn qwen_long_resolves_capabilities_without_pricing() {
	let caps = get_reference_capabilities("qwen-long").expect("qwen-long must resolve to a reference entry");
	assert!(!caps.vision);
	assert!(!caps.video);
	assert!(!caps.structured_output);
	assert_eq!(caps.max_input_tokens, 1_000_000);
	assert!(get_reference_pricing("qwen-long").is_none());
	assert!(reference_model_id("qwen-long").is_some());
}

#[test]
fn august_2026_additions_resolve() {
	// Seed 2.1 family (ByteDance, Aug 2026)
	let p = get_reference_pricing("seed-2-1-turbo").unwrap();
	assert_eq!(p.input_price_per_1m, 0.50);
	assert_eq!(p.output_price_per_1m, 2.50);
	let caps = get_reference_capabilities("seed-2-1-turbo").unwrap();
	assert!(caps.vision);
	assert_eq!(caps.max_input_tokens, 262_144);

	let p = get_reference_pricing("seed-2-1-pro").unwrap();
	assert_eq!(p.input_price_per_1m, 0.85);
	assert_eq!(p.cache_read_price_per_1m, 0.17);

	// Qwen3.8-Flash production API (Aug 2026)
	let p = get_reference_pricing("qwen3.8-flash").unwrap();
	assert_eq!(p.input_price_per_1m, 0.15);
	assert_eq!(p.output_price_per_1m, 0.47);
	assert_eq!(p.cache_read_price_per_1m, 0.016);
	let caps = get_reference_capabilities("qwen3.8-flash").unwrap();
	assert!(caps.vision);
	assert!(caps.structured_output);
	assert_eq!(caps.max_input_tokens, 1_000_000);

	// Qwen3.8-27B open weights (Aug 2026)
	let p = get_reference_pricing("Qwen/Qwen3.8-27B").unwrap();
	assert_eq!(p.input_price_per_1m, 0.35);
	assert_eq!(p.output_price_per_1m, 2.75);
	let caps = get_reference_capabilities("qwen/qwen3.8-27b").unwrap();
	assert!(caps.vision);
	assert!(caps.video);
	assert_eq!(caps.max_input_tokens, 262_144);

	// Meta Muse family (Aug 2026)
	let p = get_reference_pricing("meta/muse-spark-1.2").unwrap();
	assert_eq!(p.input_price_per_1m, 1.25);
	assert_eq!(p.cache_read_price_per_1m, 0.15);
	let p = get_reference_pricing("meta-models/Muse-Glimmer-30B").unwrap();
	assert_eq!(p.input_price_per_1m, 0.35);
	assert_eq!(p.output_price_per_1m, 1.50);
	assert!(proxy_route_enforces_response_schema("meta/muse-spark-1.2"));
}

/// Bedrock's Nova family resolves pricing and capabilities through the
/// reference table. Before these entries the whole family fell to the
/// 32_768 context default and unpriced usage, and the provider-level
/// `contains("nova")` vision shortcut claimed vision for text-only Micro.
#[test]
fn nova_family_resolves_pricing_and_capabilities() {
	// (Bedrock model ID, input, output, cache_read per 1M — us-east-1 rates)
	for (model, input, output, cache_read) in [
		("amazon.nova-2-lite-v1:0", 0.30, 2.50, 0.075),
		("global.amazon.nova-2-lite-v1:0", 0.30, 2.50, 0.075),
		// US geo cross-region routing bills 10% above the global tier.
		("us.amazon.nova-2-lite-v1:0", 0.33, 2.75, 0.0825),
		("amazon.nova-premier-v1:0", 2.50, 12.50, 0.625),
		("amazon.nova-pro-v1:0", 0.80, 3.20, 0.20),
		("amazon.nova-lite-v1:0", 0.06, 0.24, 0.015),
		("amazon.nova-micro-v1:0", 0.035, 0.14, 0.00875),
	] {
		let pricing =
			get_reference_pricing(model).unwrap_or_else(|| panic!("{model} must resolve to reference pricing"));
		assert_eq!(pricing.input_price_per_1m, input);
		assert_eq!(pricing.output_price_per_1m, output);
		assert_eq!(pricing.cache_read_price_per_1m, cache_read);
		// AWS charges nothing for Nova cache writes.
		assert_eq!(pricing.cache_write_price_per_1m, 0.0);
	}

	let micro = get_reference_capabilities("amazon.nova-micro-v1:0")
		.expect("nova-micro must resolve to reference capabilities");
	assert!(!micro.vision);
	assert!(!micro.structured_output);
	assert_eq!(micro.max_input_tokens, 128_000);

	let two_lite = get_reference_capabilities("amazon.nova-2-lite-v1:0")
		.expect("nova-2-lite must resolve to reference capabilities");
	assert!(two_lite.vision);
	assert!(!two_lite.structured_output);
	assert_eq!(two_lite.max_input_tokens, 1_000_000);
}

/// Models added to live provider catalogs in Aug-Sep 2026. Before these rows
/// the aggregator routes served them with no pricing and the 32K context
/// default, and `muse-spark-1.2-contributor` inherited the 12x-higher base rate.
#[test]
fn september_2026_additions_resolve() {
	// Contributor tiers must win over their base version.
	let p = get_reference_pricing("meta/muse-spark-1.2-contributor").unwrap();
	assert_eq!(p.input_price_per_1m, 0.10);
	let p = get_reference_pricing("meta/muse-spark-1.3").unwrap();
	assert_eq!(p.input_price_per_1m, 1.25);
	assert_eq!(p.cache_read_price_per_1m, 0.15);

	// Short aggregator ID resolves without stealing the NVIDIA-hosted route.
	let p = get_reference_pricing("nvidia/nemotron-3.5-lightning").unwrap();
	assert_eq!(p.input_price_per_1m, 0.08);
	let p = get_reference_pricing("nvidia/nemotron-3.5-lightning-30b-a3b").unwrap();
	assert_eq!(p.input_price_per_1m, 0.05);

	// Qwen 3.6 35B A3B: free on Hetzner, priced on OpenRouter.
	let caps = get_reference_capabilities("Qwen/Qwen3.6-35B-A3B-FP8").unwrap();
	assert!(caps.vision);
	assert!(caps.video);
	assert_eq!(caps.max_input_tokens, 262_144);
	let p = get_reference_pricing("qwen/qwen3.6-35b-a3b").unwrap();
	assert_eq!(p.output_price_per_1m, 0.90);

	// New families that previously fell through to the unpriced default.
	for (model, input, output) in [
		("inception/mercury-3", 0.10, 0.35),
		("inception/mercury-2.5", 0.20, 0.75),
		("inception/mercury-2", 0.25, 0.75),
		("tencent/hy4-preview", 0.834, 2.501),
		("ibm-granite/granite-4.2-8b", 0.06, 0.25),
		("inclusionai/ling-3.0-tiny", 0.015, 0.045),
		("inclusionai/ling-3.0-flash", 0.021, 0.063),
		("inclusionai/ling-3.0-flash-fin", 0.06, 0.18),
		("inclusionai/ling-3.1-flash", 0.30, 0.90),
		("reflection/beam-1.0-501b-a23b", 0.30, 1.00),
		("elorian/glimpse", 0.60, 3.00),
		("minimax/minimax-m3.1-flash", 0.15, 0.60),
		("sakana/sakana-namazu", 1.90, 6.00),
		("upstage/solar-pro4", 0.30, 1.20),
		("poolside/laguna-s-2.1", 0.09, 0.18),
		("poolside/laguna-xs-2.1", 0.06, 0.12),
		("meituan/longcat-2.0", 0.30, 1.20),
		("kwaipilot/kat-coder-pro-v2.5", 0.74, 2.96),
		("xiaomi/mimo-v2.5", 0.14, 0.28),
		("xiaomi/mimo-v2.5-pro", 0.435, 0.87),
		("qwen/qwen3.8-2.4t-a95b", 2.00, 6.00),
		("qwen/qwen3.8-max-0902", 2.00, 6.00),
		("nvidia/nemotron-3-super-120b-a12b", 0.085, 0.40),
	] {
		let pricing =
			get_reference_pricing(model).unwrap_or_else(|| panic!("{model} must resolve to reference pricing"));
		assert_eq!(pricing.input_price_per_1m, input);
		assert_eq!(pricing.output_price_per_1m, output);
	}
}

/// The reference table matches by ordered substring, so a model whose name
/// extends another model's name must resolve to its own row instead of the
/// broader one that shadows it.
#[test]
fn specific_patterns_win_over_the_broader_rows_they_extend() {
	for (model, pattern, input, output) in [
		("kimi-k3.2-flash", "kimi-k3.2-flash", 0.30, 1.20),
		("kimi-k3.1-pro", "kimi-k3.1-pro", 2.00, 10.00),
		("kimi-k3.1-pro-highspeed", "kimi-k3.1-pro-highspeed", 4.00, 20.00),
		("kimi-k3.1-pro-prime", "kimi-k3.1-pro-prime", 4.00, 20.00),
		("kimi-k3", "kimi-k3", 3.00, 15.00),
		("glm-5.3-flashx-legal", "glm-5.3-flashx-legal", 0.37, 1.25),
		("glm-5.3-flashx", "glm-5.3-flashx", 0.37, 1.25),
		("qwen3.8-max-0902", "qwen-3.8-max-0902", 2.00, 6.00),
		("qwen3.8-max", "qwen-3.8-max", 2.00, 6.00),
		("qwen3.5-omni-flash", "qwen-3.5-omni-flash", 0.40, 2.20),
		("qwen3.5-omni-plus", "qwen-3.5-omni-plus", 1.40, 8.30),
		("hy4-preview", "hy4-preview", 0.834, 2.501),
		("hy4-flash", "hy4-flash", 0.07, 0.281),
		("hy4", "hy4", 0.834, 2.501),
	] {
		let props = get_reference_model_properties(model)
			.unwrap_or_else(|| panic!("{model} must resolve to a reference entry"));
		assert_eq!(props.pricing_pattern, Some(pattern), "{model}");
		assert_eq!(props.capability_pattern, Some(pattern), "{model}");
		let pricing = props.pricing.expect("reference pricing");
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
	}
}

#[test]
fn muse_spark_free_contributor_routes_resolve_to_zero_not_paid_rates() {
	for (model, pattern) in [
		("muse-spark-1.3-contributor-free", "muse-spark-1-3-contributor-free"),
		("muse-spark-1-3-contributor-free", "muse-spark-1-3-contributor-free"),
		("muse-spark-1.2-contributor-free", "muse-spark-1-2-contributor-free"),
		("muse-spark-1-2-contributor-free", "muse-spark-1-2-contributor-free"),
	] {
		let props = get_reference_model_properties(model).expect("free contributor reference entry");
		assert_eq!(props.pricing_pattern, Some(pattern), "{model}");
		assert_eq!(props.capability_pattern, Some(pattern), "{model}");
		let pricing = props.pricing.expect("zero pricing");
		assert_eq!(pricing.input_price_per_1m, 0.0, "{model}");
		assert_eq!(pricing.output_price_per_1m, 0.0, "{model}");
		assert_eq!(pricing.cache_write_price_per_1m, 0.0, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, 0.0, "{model}");
	}

	for model in [
		"muse-spark-1.3-contributor",
		"meta/muse-spark-1.3-contributor",
		"muse-spark-1.2-contributor",
	] {
		let pricing = get_reference_pricing(model).expect("paid contributor pricing");
		assert_eq!(pricing.input_price_per_1m, 0.10, "{model}");
		assert_eq!(pricing.output_price_per_1m, 0.20, "{model}");
		assert_eq!(pricing.cache_write_price_per_1m, 0.10, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, 0.002, "{model}");
	}

	let standard = get_reference_pricing("muse-spark-1.3").expect("standard pricing");
	assert_eq!(standard.input_price_per_1m, 1.25);
	assert_eq!(standard.output_price_per_1m, 4.25);
	assert_eq!(standard.cache_write_price_per_1m, 1.25);
	assert_eq!(standard.cache_read_price_per_1m, 0.15);
}

/// qwen4-max carries the Model Studio international list price.
#[test]
fn qwen4_max_resolves_to_its_list_price_row() {
	let props = get_reference_model_properties("qwen/qwen4-max").expect("reference entry");
	assert_eq!(props.capability_pattern, Some("qwen-4-max"));
	assert_eq!(props.pricing_pattern, Some("qwen-4-max"));
	let pricing = props.pricing.expect("reference pricing");
	assert_eq!(pricing.input_price_per_1m, 1.50);
	assert_eq!(pricing.output_price_per_1m, 4.50);
	assert_eq!(pricing.cache_write_price_per_1m, 1.875);
	assert_eq!(pricing.cache_read_price_per_1m, 0.075);
	let capabilities = props.capabilities.expect("reference capabilities");
	assert!(capabilities.vision && capabilities.video && capabilities.structured_output);
	assert_eq!(capabilities.max_input_tokens, 1_000_000);
}

/// The November 2026 model watch: new OpenRouter and Model Studio families
/// resolve through the reference table, so aggregators and proxies can price
/// them too.
#[test]
fn november_2026_additions_resolve_with_documented_capabilities_and_pricing() {
	for (model, capabilities, pricing) in [
		(
			"tencent/hy4",
			caps(true, false, true, 1_048_576),
			pricing(0.834, 2.501, 0.834, 0.042),
		),
		(
			"tencent/hy4-flash",
			caps(true, false, true, 1_048_576),
			pricing(0.07, 0.281, 0.07, 0.003),
		),
		(
			"nex-agi/nex-n2.6",
			caps(true, false, true, 262_144),
			pricing(0.12, 0.40, 0.12, 0.024),
		),
		(
			"liquid/lfm-3-1.7b",
			caps(false, false, true, 262_144),
			pricing(0.08, 0.20, 0.08, 0.02),
		),
		(
			"kt/midm-k-3.0-pro",
			caps(false, false, true, 261_795),
			pricing(0.20, 0.80, 0.20, 0.04),
		),
		(
			"ricursiveai/ripple-65b-preview",
			caps(false, false, true, 1_048_576),
			pricing(0.20, 0.60, 0.20, 0.02),
		),
		(
			"motif-technologies/motif-3",
			caps(false, false, true, 262_144),
			pricing(0.30, 1.20, 0.30, 0.06),
		),
		(
			"baidu/ernie-light-dt-1.0-intl",
			caps(false, false, true, 1_024_000),
			pricing(1.13, 3.94, 1.13, 0.113),
		),
		(
			"google/gemini-4-hydrogen",
			caps(true, true, true, 1_048_576),
			pricing(1.50, 7.50, 1.50, 0.075),
		),
		(
			"google/gemini-4-carbon",
			caps(true, true, true, 1_048_576),
			pricing(4.00, 20.00, 4.00, 0.20),
		),
		(
			"mindlab/macaron-v1.1-coding-venti",
			caps(true, false, true, 1_048_576),
			pricing(1.19, 3.74, 1.19, 0.22),
		),
		(
			"mindlab/macaron-v1.1-venti",
			caps(false, false, true, 1_048_576),
			pricing(1.19, 3.74, 1.19, 0.22),
		),
		(
			"mindlab/macaron-v1.1-venti-pro",
			caps(true, false, true, 1_048_576),
			pricing(2.00, 10.00, 2.00, 0.10),
		),
		(
			"mindlab/macaron-v1.1-venti-max",
			caps(true, true, true, 1_048_576),
			pricing(4.00, 20.00, 4.00, 0.20),
		),
		(
			"mindlab/macaron-v1.1-venti-ultra",
			caps(true, true, true, 1_048_576),
			pricing(4.00, 20.00, 4.00, 0.20),
		),
		(
			"paperinstruments/ultramarine-1.5-flash",
			caps(true, false, true, 1_040_000),
			pricing(0.30, 1.00, 0.30, 0.03),
		),
		(
			"paperinstruments/ultramarine-1-flash",
			caps(true, false, true, 1_040_000),
			pricing(0.15, 0.50, 0.15, 0.03),
		),
		(
			"x-ai/grok-latest",
			caps(true, false, true, 500_000),
			pricing(2.00, 6.00, 2.00, 0.50),
		),
		(
			"openai/gpt-5.4-pro",
			caps(true, false, true, 1_050_000),
			pricing(30.00, 180.00, 30.00, 30.00),
		),
		(
			"mindlab/macaron-v1-tall",
			caps(false, false, true, 262_144),
			pricing(0.45, 2.60, 0.45, 0.08),
		),
		(
			"z-ai/glm-5.4",
			caps(true, true, true, 1_000_000),
			pricing(1.40, 4.40, 0.00, 0.26),
		),
		// Free routes only until OpenRouter listed paid ones (catalog, Dec 23, 2026).
		(
			"inclusionai/ling-3.2-flash",
			caps(true, false, true, 1_048_576),
			pricing(0.30, 0.90, 0.30, 0.06),
		),
		(
			"baidu/ernie-5.5-flash-preview",
			caps(false, false, true, 1_024_000),
			pricing(0.28, 1.13, 0.28, 0.028),
		),
	] {
		assert_same_capabilities(get_reference_capabilities(model).unwrap(), capabilities.unwrap());
		// Rows hold standard rates; lookups apply Google's dated rates.
		let now = std::time::SystemTime::now();
		let dated = gemini_pricing_at(GeminiApi::Vertex, model, pricing.unwrap(), now);
		assert_same_pricing(get_reference_pricing(model).unwrap(), dated);
	}
}

/// Gemini models added Nov 26, 2026 from Google's pricing and model pages: 4 Neon,
/// Omni 1.2 Flash, Nano Banana 2.1 and the deprecated Nano Banana.
#[test]
fn late_november_2026_gemini_models_resolve_with_documented_capabilities_and_pricing() {
	for (model, capabilities, pricing) in [
		(
			"google/gemini-4-neon",
			caps(true, true, true, 1_048_576),
			pricing(3.00, 15.00, 3.00, 0.15),
		),
		(
			"google/gemini-omni-1.2-flash",
			caps(true, true, false, 131_072),
			pricing(1.50, 9.00, 1.50, 1.50),
		),
		(
			"google/gemini-nano-banana-2.1",
			caps(true, true, false, 131_072),
			pricing(1.50, 7.50, 1.50, 1.50),
		),
		(
			"google/gemini-2.5-flash-image",
			caps(true, false, false, 32_768),
			pricing(0.30, 2.50, 0.30, 0.30),
		),
	] {
		assert_same_capabilities(get_reference_capabilities(model).unwrap(), capabilities.unwrap());
		// Rows hold standard rates; lookups apply Google's dated rates.
		let now = std::time::SystemTime::now();
		let dated = gemini_pricing_at(GeminiApi::Vertex, model, pricing.unwrap(), now);
		assert_same_pricing(get_reference_pricing(model).unwrap(), dated);
	}
}

/// Reference rows follow Vertex's cache-write rate: 1.25x input from Jan 12, 2027
/// on Neon, Hydrogen and Helium, none on Carbon and Argon.
#[test]
fn gemini_4_reference_cache_writes_cost_more_from_january_12_2027() {
	// 2027-01-11 23:59:59 UTC and the second after it.
	let last_free_second = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_799_711_999);
	let start = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_799_712_000);
	for (model, input, write_from_start) in [
		("google/gemini-4-neon", 3.00, 3.75),
		("google/gemini-4-hydrogen", 1.50, 1.875),
		("google/gemini-helium", 1.50, 1.875),
		("~google/gemini-helium-latest", 1.50, 1.875),
		("gemini-4-helium", 1.50, 1.875),
		("google/gemini-4-carbon", 4.00, 4.00),
		("google/gemini-4-argon", 4.00, 4.00),
	] {
		let before = get_reference_pricing_at(model, last_free_second).unwrap();
		let after = get_reference_pricing_at(model, start).unwrap();
		assert_eq!(before.cache_write_price_per_1m, input, "{model}");
		assert_eq!(after.cache_write_price_per_1m, write_from_start, "{model}");
		assert_eq!(after.input_price_per_1m, input, "{model}");
	}
}

/// Ids OpenRouter's catalog listed between Dec 15 and Dec 19, 2026.
#[test]
fn mid_december_2026_models_resolve_with_documented_capabilities_and_pricing() {
	for (model, capabilities, pricing) in [
		(
			"google/gemini-helium",
			caps(true, true, true, 1_048_576),
			pricing(1.50, 7.50, 1.50, 0.075),
		),
		(
			"~google/gemini-helium-latest",
			caps(true, true, true, 1_048_576),
			pricing(1.50, 7.50, 1.50, 0.075),
		),
		(
			"prime-intellect/intellect-4",
			caps(false, false, true, 1_048_576),
			pricing(0.10, 0.40, 0.10, 0.01),
		),
		(
			"mistralai/mistral-5-flash",
			caps(true, false, true, 1_048_576),
			pricing(0.21, 0.60, 0.21, 0.025),
		),
		(
			"mistralai/mistral-5-nano",
			caps(true, false, true, 1_048_576),
			pricing(0.105, 0.30, 0.105, 0.0125),
		),
		(
			"tencent/hy4.1-flash",
			caps(true, false, true, 1_048_576),
			pricing(0.07, 0.281, 0.07, 0.003),
		),
		(
			"meta/muse-glimmer-1.5",
			caps(true, true, true, 1_048_576),
			pricing(0.30, 1.20, 0.30, 0.04),
		),
		(
			"nex-agi/nex-ic",
			caps(true, false, true, 262_144),
			pricing(0.60, 2.40, 0.60, 0.012),
		),
		(
			"juice/juice-1",
			caps(true, false, false, 32_000),
			pricing(4.00, 22.00, 4.00, 4.00),
		),
		(
			"scaledown/toolcall-fast:free",
			caps(false, false, false, 100_000),
			pricing(0.0, 0.0, 0.0, 0.0),
		),
	] {
		assert_same_capabilities(get_reference_capabilities(model).unwrap(), capabilities.unwrap());
		// Rows hold standard rates; lookups apply Google's dated rates.
		let now = std::time::SystemTime::now();
		let dated = gemini_pricing_at(GeminiApi::Vertex, model, pricing.unwrap(), now);
		assert_same_pricing(get_reference_pricing(model).unwrap(), dated);
	}
}

/// qwen3-omni-flash must land on its own row, not on a qwen3.5 omni row.
#[test]
fn qwen3_omni_flash_resolves_to_its_own_pricing_row() {
	let props = get_reference_model_properties("qwen/qwen3-omni-flash").expect("reference entry");
	assert_eq!(props.pricing_pattern, Some("qwen-3-omni-flash"));
	let pricing = props.pricing.expect("reference pricing");
	assert_eq!(pricing.input_price_per_1m, 0.43);
	assert_eq!(pricing.output_price_per_1m, 1.66);
	assert_eq!(pricing.cache_read_price_per_1m, 0.43);
}

/// Dotted and dashed version spellings sanitize identically, so both must land
/// on the versioned row rather than the family fallback.
#[test]
fn dotted_versions_resolve_to_the_dashed_entry() {
	for (model, pattern) in [
		("anthropic/claude-opus-4.8", "claude-opus-4-8"),
		("anthropic/claude-haiku-4.5", "claude-haiku-4-5"),
		("bytedance-seed/seed-2.0-code", "seed-2-0-code"),
		("o3", "o3"),
		("openai/o3-2025-04-16", "o3"),
	] {
		let props = get_reference_model_properties(model)
			.unwrap_or_else(|| panic!("{model} must resolve to a reference entry"));
		assert_eq!(props.pricing_pattern, Some(pattern), "{model}");
		assert_eq!(props.capability_pattern, Some(pattern), "{model}");
	}
}

/// Bare patterns such as `o3` and `o1` only match on separator boundaries,
/// so they no longer fire inside `nano-3-30b` or `unslopnemo-12b`.
#[test]
fn bare_patterns_do_not_match_inside_unrelated_names() {
	for (model, bare) in [
		("nvidia/nemotron-3-nano-30b-a3b", "o3"),
		("upstage/solar-pro-3", "o3"),
		("thedrummer/unslopnemo-12b", "o1"),
		("sao10k/l3.3-euryale-70b", "o1"),
	] {
		let props = get_reference_model_properties(model);
		assert_ne!(props.and_then(|p| p.pricing_pattern), Some(bare), "{model}");
		assert_ne!(props.and_then(|p| p.capability_pattern), Some(bare), "{model}");
	}
}

/// Families confirmed on the live OpenRouter, Mistral and Bedrock catalogs in
/// late Sep 2026. Bedrock spells several IDs differently from the aggregator
/// routes (`nemotron-super-3-120b`, `ministral-3-14b-instruct`), so those
/// resolve through their own rows.
#[test]
fn late_september_2026_additions_resolve() {
	for (model, input, output) in [
		("amazon.nova-2-pro-v1:0", 1.25, 10.00),
		("amazon.nova-2-omni-v1:0", 0.30, 2.50),
		("amazon.nova-2-sonic-v1:0", 0.33, 2.75),
		("qwen.qwen3-next-80b-a3b", 0.15, 1.20),
		("qwen.qwen3-vl-235b-a22b-instruct", 0.53, 2.66),
		("qwen.qwen3-coder-30b-a3b-v1:0", 0.15, 0.60),
		("mistral.devstral-2-123b", 0.40, 2.00),
		("mistral.magistral-small-2509", 0.50, 1.50),
		("mistral.ministral-3-14b-instruct", 0.20, 0.20),
		("mistral.ministral-3-8b-instruct", 0.15, 0.15),
		("mistral.ministral-3-3b-instruct", 0.10, 0.10),
		("mistralai/ministral-14b-2512", 0.20, 0.20),
		("ministral-8b-2512", 0.15, 0.15),
		("ministral-3b-2512", 0.10, 0.10),
		("mistral-small-2603", 0.15, 0.60),
		("mistral-small-4", 0.15, 0.60),
		("nvidia.nemotron-super-3-120b", 0.15, 0.65),
		("nvidia.nemotron-nano-3-30b", 0.06, 0.24),
		("nvidia.nemotron-nano-12b-v2", 0.20, 0.60),
		("nvidia.nemotron-nano-9b-v2", 0.06, 0.23),
		("openai.gpt-oss-safeguard-120b", 0.15, 0.60),
		("openai.gpt-oss-safeguard-20b", 0.07, 0.20),
		("writer.palmyra-vision-7b", 0.15, 0.60),
		("ai21.jamba-1-5-large-v1:0", 2.00, 8.00),
		("nvidia/nemotron-3.5-content-safety", 0.20, 0.20),
		("xiaomi/mimo-v2.6-pro-ultraspeed", 4.35, 8.70),
		("xiaomi/mimo-v2.6-pro", 0.435, 0.87),
		("xiaomi/mimo-v2.6-flash", 0.14, 0.28),
		("sakana/fugu-max", 2.00, 6.00),
		("sakana/fugu-ultra", 5.00, 30.00),
		("sakana/fugu-ultra-v2", 5.00, 30.00),
		("tencent/hy3", 0.132, 0.528),
		("tencent/hy3-preview", 0.18, 0.60),
		("tencent/hy-mt2-1.8b", 0.044, 0.177),
		("tencent/hy-mt2-7b", 0.074, 0.295),
		("tencent/hy-mt2-30b-a3b", 0.074, 0.295),
		("nex-agi/nex-n2.5-pro", 0.075, 0.25),
		("nex-agi/nex-n2.5-mini", 0.025, 0.10),
		("stepfun/step-3.7-flash", 0.20, 1.15),
		("aion-labs/aion-3.0", 3.00, 6.00),
		("aion-labs/aion-3.0-mini", 0.70, 1.40),
		("unbiased/pareto", 2.50, 7.50),
		("prism-ml/ternary-bonsai-2-27b", 0.075, 0.50),
		("inference-net/schematron-v2-small", 0.05, 0.23),
		("inference-net/schematron-v2-turbo", 0.03, 0.15),
		("perceptron/perceptron-mk1", 0.15, 1.50),
		("nvidia/nemotron-3-nano-30b-a3b", 0.05, 0.20),
		("stepfun/step-3.5-flash", 0.10, 0.30),
		("aion-labs/aion-2.0", 0.80, 1.60),
		("mistralai/devstral-2512", 0.40, 2.00),
		("fireworks/ember-1", 3.00, 15.00),
		("accounts/fireworks/models/ember-1", 3.00, 15.00),
		("cohere/command-a-plus", 0.30, 1.50),
		("aion-labs/aion-3.5", 3.00, 6.00),
		("aion-labs/aion-3.5-mini", 0.70, 1.40),
		("upstage/solar-mini4", 0.10, 0.40),
		("qwen/qwen3.8-omni-flash", 0.15, 0.47),
		("qwen/qwen3.5-122b-a10b", 0.26, 2.08),
		("qwen/qwen3.5-35b-a3b", 0.15, 1.00),
		("qwen/qwen3.5-27b", 0.195, 1.56),
		("openai/gpt-chat-latest", 5.00, 30.00),
		// Variants that fell through to their cheaper base row.
		("qwen/qwen3.8-max-prime", 4.00, 12.00),
		("z-ai/glm-5.3-prime", 1.68, 5.28),
		("z-ai/glm-5.3-flashx", 0.37, 1.25),
		("inclusionai/ling-3.0-flash-vl", 0.06, 0.18),
		("mistralai/mistral-medium-3-5", 1.50, 7.50),
		("unbiased/pareto-26.10-preview", 0.80, 3.20),
	] {
		let pricing =
			get_reference_pricing(model).unwrap_or_else(|| panic!("{model} must resolve to reference pricing"));
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
	}
	let caps = get_reference_capabilities("inclusionai/ling-3.0-flash-vl").unwrap();
	assert!(caps.vision && caps.video && caps.structured_output);
	let medium = get_reference_capabilities("mistralai/mistral-medium-3-5").unwrap();
	assert!(medium.vision);
	assert_eq!(medium.max_input_tokens, 262_144);
	assert_eq!(
		get_reference_capabilities("perceptron/perceptron-mk1.5")
			.unwrap()
			.max_input_tokens,
		36_864
	);

	// Preview Nova 2 models publish a rate but no context window.
	assert!(get_reference_capabilities("amazon.nova-2-pro-v1:0").is_none());
	assert!(get_reference_capabilities("amazon.nova-2-omni-v1:0").is_none());
	assert_eq!(
		get_reference_capabilities("amazon.nova-2-sonic-v1:0")
			.unwrap()
			.max_input_tokens,
		1_000_000
	);

	// Nemotron 3 Nano Omni only has a free route, so it carries capabilities
	// but no rate.
	let omni = get_reference_model_properties("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free").unwrap();
	assert_eq!(omni.capability_pattern, Some("nemotron-3-nano-omni-30b-a3b"));
	assert!(omni.capabilities.unwrap().video);
	assert!(omni.pricing.is_none());

	// Bedrock serves Ministral 3 at 128K while the Mistral API serves 256K.
	assert_eq!(
		get_reference_capabilities("mistral.ministral-3-14b-instruct")
			.unwrap()
			.max_input_tokens,
		131_072
	);
	assert_eq!(
		get_reference_capabilities("ministral-14b-2512")
			.unwrap()
			.max_input_tokens,
		262_144
	);
	assert_eq!(
		get_reference_pricing("ministral-14b-2512")
			.unwrap()
			.cache_read_price_per_1m,
		0.02
	);

	let mimo = get_reference_capabilities("xiaomi/mimo-v2.6-pro").unwrap();
	assert!(mimo.vision);
	assert!(mimo.video);
	assert!(proxy_route_enforces_response_schema("tencent/hy3"));
	assert!(!proxy_route_enforces_response_schema("tencent/hy3-preview"));
	let palmyra = get_reference_capabilities("writer.palmyra-vision-7b").unwrap();
	assert!(palmyra.vision);
	assert_eq!(palmyra.max_input_tokens, 4_096);

	// Existing rows keep their own routes.
	let p = get_reference_pricing("nvidia/nemotron-3-super-120b-a12b").unwrap();
	assert_eq!(p.input_price_per_1m, 0.085);
	let p = get_reference_pricing("mistralai/mistral-small-3.2-24b-instruct").unwrap();
	assert_eq!(p.input_price_per_1m, 0.10);
}

/// Mistral Large 4 must not fall through to the generic `mistral-large` row
/// (Large 2: 2.00/6.00, text-only, 131K).
#[test]
fn mistral_large_4_resolves_to_its_own_row() {
	let pricing = get_reference_pricing("mistral-large-4:cloud").unwrap();
	assert_eq!(pricing.input_price_per_1m, 0.70);
	assert_eq!(pricing.output_price_per_1m, 2.10);
	assert_eq!(pricing.cache_read_price_per_1m, 0.07);
	let caps = get_reference_capabilities("mistral-large-4:cloud").unwrap();
	assert!(caps.vision);
	assert_eq!(caps.max_input_tokens, 1_000_000);

	// OpenRouter's id spells the version with a trailing `-0`.
	let props = get_reference_model_properties("mistralai/mistral-large-4-0").unwrap();
	assert_eq!(props.pricing_pattern, Some("mistral-large-4"));
}

/// OpenAI's launch promo on GPT-5.6 Sol ended; the bare alias follows it.
#[test]
fn gpt_5_6_sol_reference_uses_standard_rates() {
	for model in ["gpt-5.6-sol", "gpt-5.6"] {
		assert_same_pricing(
			get_reference_pricing(model).unwrap(),
			pricing(5.00, 30.00, 6.25, 0.50).unwrap(),
		);
	}
}

/// December 5, 2026 additions: OpenAI vertical models, OpenRouter ~ aliases and
/// catalog models. Variants must beat the base rows they extend.
#[test]
fn december_5_2026_additions_resolve_with_documented_capabilities_and_pricing() {
	let gpt = caps(true, false, true, 922_000);
	for (model, pattern, capabilities, pricing) in [
		(
			"openai/gpt-6-cyber",
			"gpt-6-cyber",
			gpt,
			pricing(20.00, 100.00, 25.00, 2.00),
		),
		(
			"openai/gpt-6-rosalind",
			"gpt-6-rosalind",
			gpt,
			pricing(10.00, 50.00, 12.50, 1.00),
		),
		(
			"openai/gpt-6.2-astra-law",
			"gpt-6.2-astra-law",
			gpt,
			pricing(8.00, 40.00, 10.00, 0.40),
		),
		(
			"openai/gpt-6-astra-law",
			"gpt-6-astra-law",
			gpt,
			pricing(10.00, 50.00, 10.00, 1.00),
		),
		(
			"openai/gpt-6.2-astra-healthcare",
			"gpt-6.2-astra-healthcare",
			gpt,
			pricing(8.00, 40.00, 10.00, 0.40),
		),
		(
			"openai/gpt-6.2-sol-healthcare",
			"gpt-6.2-sol-healthcare",
			gpt,
			pricing(2.00, 10.00, 2.50, 0.10),
		),
		(
			"openai/gpt-6-astra-healthcare",
			"gpt-6-astra-healthcare",
			gpt,
			pricing(10.00, 50.00, 10.00, 1.00),
		),
		(
			"openai/gpt-6.1-sol-healthcare",
			"gpt-6.1-sol-healthcare",
			gpt,
			pricing(2.00, 10.00, 2.00, 0.10),
		),
		(
			"~openai/gpt-astra-latest",
			"gpt-astra-latest",
			gpt,
			pricing(8.00, 40.00, 10.00, 0.40),
		),
		(
			"~openai/gpt-sol-latest",
			"gpt-sol-latest",
			gpt,
			pricing(2.00, 10.00, 2.50, 0.10),
		),
		(
			"~openai/gpt-terra-latest",
			"gpt-terra-latest",
			gpt,
			pricing(1.00, 5.00, 1.25, 0.05),
		),
		(
			"~openai/gpt-luna-latest",
			"gpt-luna-latest",
			gpt,
			pricing(0.10, 0.50, 0.125, 0.01),
		),
		(
			"~deepseek/deepseek-pro-latest",
			"deepseek-pro-latest",
			caps(false, false, true, 1_048_576),
			pricing(1.32, 3.96, 1.32, 0.044),
		),
		(
			"deepseek/deepseek-v4.1-flash-1017",
			"deepseek-v4.1-flash-1017",
			caps(true, false, true, 1_048_576),
			pricing(0.045, 0.25, 0.045, 0.0025),
		),
		(
			"qwen/qwen4-35b-a3b",
			"qwen4-35b-a3b",
			caps(true, false, true, 1_048_576),
			pricing(0.06, 0.36, 0.06, 0.003),
		),
		(
			"qwen-flash-character",
			"qwen-flash-character",
			caps(false, false, false, 32_768),
			pricing(0.05, 0.40, 0.05, 0.01),
		),
		(
			"particle-ai/particle-1",
			"particle-1",
			caps(true, false, true, 1_048_576),
			pricing(0.07, 0.50, 0.07, 0.03),
		),
		(
			"prism-ml/ternary-bonsai-2-9b",
			"ternary-bonsai-2-9b",
			caps(true, false, true, 262_144),
			pricing(0.08, 0.13, 0.08, 0.04),
		),
		(
			"scaledown/summarize",
			"scaledown/summarize",
			caps(true, false, false, 1_000_000),
			pricing(0.04, 0.00, 0.04, 0.04),
		),
		(
			"scaledown/extract",
			"scaledown/extract",
			caps(true, false, false, 1_000_000),
			pricing(0.04, 0.00, 0.04, 0.04),
		),
		(
			"meituan/longcat-2.5",
			"longcat-2.5",
			caps(true, false, false, 1_000_000),
			pricing(0.30, 1.20, 0.30, 0.006),
		),
	] {
		let props = get_reference_model_properties(model).unwrap_or_else(|| panic!("{model} must resolve"));
		assert_eq!(props.pricing_pattern, Some(pattern), "{model}");
		assert_eq!(props.capability_pattern, Some(pattern), "{model}");
		assert_same_capabilities(props.capabilities.unwrap(), capabilities.unwrap());
		assert_same_pricing(props.pricing.unwrap(), pricing.unwrap());
	}
}
#[test]
fn openai_chat_latest_reference_matches_native_and_host_alias() {
	use crate::llm::providers::{NvidiaProvider, OpenAiProvider};
	use crate::llm::traits::AiProvider;

	let native = OpenAiProvider::new();
	let proxy = NvidiaProvider::new();
	for model in ["chat-latest", "openai/chat-latest", "openai/gpt-chat-latest"] {
		assert_eq!(reference_model_id(model), Some("chat-latest"), "{model}");
		let capabilities = crate::llm::reference_capabilities::get_reference_capabilities(model)
			.expect("Chat Latest must have reference capabilities");
		assert!(capabilities.vision, "{model}");
		assert!(!capabilities.video, "{model}");
		assert!(capabilities.structured_output, "{model}");
		assert_eq!(capabilities.max_input_tokens, 272_000, "{model}");
		assert!(proxy.supports_vision(model), "{model}");
		assert!(proxy.supports_structured_output(model), "{model}");
		assert_eq!(proxy.get_max_input_tokens(model), 272_000, "{model}");
		let expected = native.get_model_pricing("chat-latest").unwrap();
		assert_same_pricing(
			crate::llm::reference_pricing::get_reference_pricing(model).unwrap(),
			expected,
		);
		assert_same_pricing(proxy.get_model_pricing(model).unwrap(), expected);
	}
	for model in ["gpt-5.3-chat-latest", "gpt-5.2-chat-latest", "gpt-5.1-chat-latest"] {
		assert_eq!(
			get_reference_model_properties(model).unwrap().pricing_pattern,
			Some(model)
		);
	}
}

#[test]
fn openai_rosalind_reference_has_verified_pricing_only() {
	use crate::llm::providers::{NvidiaProvider, OpenAiProvider};
	use crate::llm::traits::AiProvider;

	let native = OpenAiProvider::new();
	let proxy = NvidiaProvider::new();
	for model in ["gpt-rosalind-research", "openai/gpt-rosalind-research"] {
		let properties = get_reference_model_properties(model).expect("Rosalind must have reference pricing");
		assert_eq!(properties.pricing_pattern, Some("gpt-rosalind-research"));
		assert!(properties.capabilities.is_none());
		assert!(crate::llm::reference_capabilities::get_reference_capabilities(model).is_none());
		let expected = native.get_model_pricing("gpt-rosalind-research").unwrap();
		assert_same_pricing(
			crate::llm::reference_pricing::get_reference_pricing(model).unwrap(),
			expected,
		);
		assert_same_pricing(proxy.get_model_pricing(model).unwrap(), expected);
		let cost =
			crate::llm::reference_pricing::calculate_reference_cost(model, 1_000_000, 1_000_000, 1_000_000).unwrap();
		assert_eq!(cost, 30.50);
	}
}

#[test]
fn haiku_5_5_reference_metadata_and_aliases() {
	for model in [
		"claude-haiku-5-5",
		"anthropic/claude-haiku-5.5",
		"Anthropic/Claude-Haiku-5-5",
	] {
		let properties = get_reference_model_properties(model).unwrap();
		assert_eq!(properties.pricing_pattern, Some("claude-haiku-5-5"));
		assert_eq!(properties.capability_pattern, Some("claude-haiku-5-5"));
		assert_eq!(reference_model_id(model), Some("claude-haiku-5-5"));
		let pricing = crate::llm::reference_pricing::get_reference_pricing(model).unwrap();
		assert_eq!(pricing.input_price_per_1m, 0.10);
		assert_eq!(pricing.output_price_per_1m, 0.50);
		assert_eq!(pricing.cache_write_price_per_1m, 0.125);
		assert_eq!(pricing.cache_read_price_per_1m, 0.01);
		let capabilities = properties.capabilities.unwrap();
		assert!(capabilities.vision);
		assert!(!capabilities.video);
		assert!(capabilities.structured_output);
		assert_eq!(capabilities.max_input_tokens, 1_000_000);

		// Cache reads count toward the tier; output never does.
		let base = pricing.calculate_cost(10_000, 0, 90_000, 200_000);
		assert!(
			(crate::llm::reference_pricing::calculate_reference_cost(model, 10_000, 90_000, 200_000,).unwrap() - base)
				.abs() < 1e-12
		);
		let long = pricing.calculate_cost(10_001, 0, 90_000, 200_000) * 5.0;
		assert!((calculate_reference_cost(model, 10_001, 90_000, 200_000).unwrap() - long).abs() < 1e-12);

		// Cache writes also select the long-context tier.
		let base = pricing.calculate_cost(10_000, 90_000, 0, 20_000);
		assert!((calculate_reference_cost_with_cache(model, 10_000, 90_000, 0, 20_000).unwrap() - base).abs() < 1e-12);
		let long = pricing.calculate_cost(10_000, 90_001, 0, 20_000) * 5.0;
		assert!((calculate_reference_cost_with_cache(model, 10_000, 90_001, 0, 20_000).unwrap() - long).abs() < 1e-12);
	}
}

/// Rows added from the Meta and Google pricing pages on Dec 9, 2026.
#[test]
fn december_9_2026_reference_rows_resolve() {
	use crate::llm::providers::OpenRouterProvider;
	use crate::llm::traits::AiProvider;

	let ember = get_reference_pricing("muse-ember-1.1").unwrap();
	assert_eq!(ember.input_price_per_1m, 0.07);
	assert_eq!(ember.output_price_per_1m, 0.35);
	assert_eq!(ember.cache_write_price_per_1m, 0.07);
	assert_eq!(ember.cache_read_price_per_1m, 0.002);
	let ember_caps = get_reference_capabilities("muse-ember-1.1").unwrap();
	assert!(ember_caps.vision);
	assert!(ember_caps.video);
	assert!(ember_caps.structured_output);
	assert_eq!(ember_caps.max_input_tokens, 1_048_576);

	// 1.0 and its unversioned alias keep their own row and rates.
	assert_eq!(
		get_reference_pricing("muse-ember-1.0").unwrap().input_price_per_1m,
		0.10
	);
	assert_eq!(
		get_reference_pricing("meta/muse-ember").unwrap().input_price_per_1m,
		0.10
	);

	let banana = get_reference_pricing("gemini-nano-banana-3").unwrap();
	assert_eq!(banana.input_price_per_1m, 1.50);
	assert_eq!(banana.output_price_per_1m, 7.50);
	assert_eq!(banana.cache_write_price_per_1m, 1.50);
	assert_eq!(banana.cache_read_price_per_1m, 1.50);
	let banana_caps = get_reference_capabilities("gemini-nano-banana-3").unwrap();
	assert!(banana_caps.vision);
	assert!(banana_caps.video);
	assert!(!banana_caps.structured_output);
	assert_eq!(banana_caps.max_input_tokens, 131_072);
	// Nano Banana 2.1 is untouched.
	assert_eq!(
		get_reference_pricing("gemini-nano-banana-2.1")
			.unwrap()
			.output_price_per_1m,
		7.50
	);

	// The OpenRouter routes of both models are priced.
	let openrouter = OpenRouterProvider::new();
	assert!(openrouter.get_model_pricing("meta/muse-ember-1.1").is_some());
	assert!(openrouter.get_model_pricing("google/gemini-nano-banana-3").is_some());
}
