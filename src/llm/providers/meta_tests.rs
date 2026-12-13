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
fn test_supports_model() {
	let provider = MetaProvider::new();
	assert!(provider.supports_model("muse-wonder-1.0"));
	assert!(provider.supports_model("muse-ember-1.0"));
	assert!(provider.supports_model("muse-spark-1.3"));
	assert!(provider.supports_model("muse-spark-1.3-contributor"));
	assert!(provider.supports_model("muse-spark-1.2"));
	assert!(provider.supports_model("muse-spark-1.2-contributor"));
	assert!(provider.supports_model("muse-spark-1.1"));
	// Closed catalog: unknown and legacy models are rejected
	assert!(!provider.supports_model("muse-spark-1.4"));
	assert!(!provider.supports_model("muse-spark-open"));
	assert!(!provider.supports_model("muse-wonder-full"));
	assert!(!provider.supports_model("llama-4-maverick"));
	assert!(!provider.supports_model(""));
}

#[test]
fn test_capabilities() {
	let provider = MetaProvider::new();
	assert_eq!(provider.name(), "meta");
	for model in ["muse-wonder-1.0", "muse-ember-1.0", "muse-spark-1.3", "muse-spark-1.1"] {
		assert!(provider.supports_caching(model));
		assert!(provider.supports_vision(model));
		assert!(provider.supports_video(model));
		assert!(provider.supports_structured_output(model));
		assert!(provider.enforces_response_schema(model));
		assert!(!provider.supports_required_tool_choice(model));
		assert_eq!(provider.get_max_input_tokens(model), 1_048_576);
	}
}

#[test]
fn test_pricing_standard_tier() {
	let provider = MetaProvider::new();
	for model in ["muse-spark-1.3", "muse-spark-1.2", "muse-spark-1.1"] {
		let p = provider.get_model_pricing(model).unwrap();
		assert_eq!(p.input_price_per_1m, 1.25);
		assert_eq!(p.output_price_per_1m, 4.25);
		assert_eq!(p.cache_write_price_per_1m, 1.25);
		assert_eq!(p.cache_read_price_per_1m, 0.15);
	}
}

#[test]
fn test_muse_wonder_pricing_matches_reference() {
	let provider = MetaProvider::new();
	let pricing = provider.get_model_pricing("muse-wonder-1.0").unwrap();
	assert_eq!(pricing.input_price_per_1m, 4.00);
	assert_eq!(pricing.output_price_per_1m, 20.00);
	assert_eq!(pricing.cache_write_price_per_1m, 4.00);
	assert_eq!(pricing.cache_read_price_per_1m, 0.20);
	let cost = pricing.calculate_cost(500_000, 0, 500_000, 100_000);
	assert!((cost - 4.10).abs() < 1e-10);

	for model in ["muse-wonder-1.0", "meta/muse-wonder"] {
		let reference = crate::llm::reference_models::get_reference_pricing(model).unwrap();
		assert_eq!(reference.input_price_per_1m, pricing.input_price_per_1m);
		assert_eq!(reference.output_price_per_1m, pricing.output_price_per_1m);
		assert_eq!(reference.cache_write_price_per_1m, pricing.cache_write_price_per_1m);
		assert_eq!(reference.cache_read_price_per_1m, pricing.cache_read_price_per_1m);
	}
}

#[test]
fn test_muse_ember_pricing_and_long_context_tier() {
	let provider = MetaProvider::new();
	let model = "muse-ember-1.0";
	let pricing = provider.get_model_pricing(model).unwrap();
	assert_eq!(pricing.input_price_per_1m, 0.10);
	assert_eq!(pricing.output_price_per_1m, 0.50);
	assert_eq!(pricing.cache_write_price_per_1m, 0.10);
	assert_eq!(pricing.cache_read_price_per_1m, 0.004);

	for alias in [model, "meta/muse-ember"] {
		let reference = crate::llm::reference_models::get_reference_pricing(alias).unwrap();
		assert_eq!(reference.input_price_per_1m, pricing.input_price_per_1m);
		assert_eq!(reference.output_price_per_1m, pricing.output_price_per_1m);
		assert_eq!(reference.cache_write_price_per_1m, pricing.cache_write_price_per_1m);
		assert_eq!(reference.cache_read_price_per_1m, pricing.cache_read_price_per_1m);
	}

	// Exactly 200K input tokens, cached ones included, stays on the base tier.
	let base = request_cost(model, &pricing, 150_000, 0, 50_000, 100_000);
	assert!((base - (0.15 * 0.10 + 0.05 * 0.004 + 0.1 * 0.50)).abs() < 1e-12);
	// One token more triples every rate for the whole request.
	let long = request_cost(model, &pricing, 150_001, 0, 50_000, 100_000);
	assert!((long - 3.0 * pricing.calculate_cost(150_001, 0, 50_000, 100_000)).abs() < 1e-12);

	// The tier is Muse Ember's alone.
	let spark = provider.get_model_pricing("muse-spark-1.3").unwrap();
	assert_eq!(
		request_cost("muse-spark-1.3", &spark, 300_000, 0, 0, 0),
		spark.calculate_cost(300_000, 0, 0, 0)
	);
}

#[test]
fn test_pricing_contributor_tier_wins_over_base_pattern() {
	let provider = MetaProvider::new();
	for model in [
		"muse-spark-1.3-contributor",
		"meta/muse-spark-1.3-contributor",
		"muse-spark-1.2-contributor",
	] {
		let p = provider.get_model_pricing(model).unwrap();
		assert_eq!(p.input_price_per_1m, 0.10);
		assert_eq!(p.output_price_per_1m, 0.20);
		assert_eq!(p.cache_write_price_per_1m, 0.10);
		assert_eq!(p.cache_read_price_per_1m, 0.002);
	}
}

#[test]
fn test_pricing_deprecated_free_contributor_routes_win_over_paid_pattern() {
	let provider = MetaProvider::new();
	for model in [
		"muse-spark-1.3-contributor-free",
		"muse-spark-1-3-contributor-free",
		"muse-spark-1.2-contributor-free",
		"muse-spark-1-2-contributor-free",
	] {
		let p = provider.get_model_pricing(model).unwrap();
		assert_eq!(p.input_price_per_1m, 0.0, "{model}");
		assert_eq!(p.output_price_per_1m, 0.0, "{model}");
		assert_eq!(p.cache_write_price_per_1m, 0.0, "{model}");
		assert_eq!(p.cache_read_price_per_1m, 0.0, "{model}");
	}
}

#[test]
fn test_cost_calculation_cached_input() {
	let provider = MetaProvider::new();
	let pricing = provider.get_model_pricing("muse-spark-1.3").unwrap();

	// 1M input + 500K output (reasoning tokens bill at the output rate)
	let cost = pricing.calculate_cost(1_000_000, 0, 0, 500_000);
	let expected = 1.25 + 0.5 * 4.25;
	assert!((cost - expected).abs() < 0.001);

	// 500K regular + 500K cached input + 500K output → caching saves money
	let cost_cached = pricing.calculate_cost(500_000, 0, 500_000, 500_000);
	let expected_cached = 0.5 * 1.25 + 0.5 * 0.15 + 0.5 * 4.25;
	assert!((cost_cached - expected_cached).abs() < 0.001);
	assert!(cost_cached < cost);
}

/// Rates from https://dev.meta.ai/docs/pricing-rate-limits on Dec 9, 2026:
/// Muse Ember 1.1 bills the same rate at any context length.
#[test]
fn muse_ember_1_1_is_supported_and_flat_at_every_context_length() {
	let provider = MetaProvider::new();
	assert!(provider.supports_model("muse-ember-1.1"));

	let pricing = provider.get_model_pricing("muse-ember-1.1").unwrap();
	assert_eq!(pricing.input_price_per_1m, 0.07);
	assert_eq!(pricing.output_price_per_1m, 0.35);
	assert_eq!(pricing.cache_write_price_per_1m, 0.07);
	assert_eq!(pricing.cache_read_price_per_1m, 0.002);

	// 200K prompt tokens, cached ones included, and well past it: same rates.
	let base = request_cost("muse-ember-1.1", &pricing, 150_000, 0, 50_000, 100_000);
	assert!((base - (0.15 * 0.07 + 0.05 * 0.002 + 0.1 * 0.35)).abs() < 1e-12);
	let long = request_cost("muse-ember-1.1", &pricing, 300_000, 0, 50_000, 100_000);
	assert!((long - (0.30 * 0.07 + 0.05 * 0.002 + 0.1 * 0.35)).abs() < 1e-12);

	// Muse Ember 1.0 keeps its 3x long-context tier and its own rates.
	let ember = provider.get_model_pricing("muse-ember-1.0").unwrap();
	assert_eq!(ember.input_price_per_1m, 0.10);
	assert_eq!(ember.output_price_per_1m, 0.50);
	assert_eq!(ember.cache_write_price_per_1m, 0.10);
	assert_eq!(ember.cache_read_price_per_1m, 0.004);
	let tiered = request_cost("muse-ember-1.0", &ember, 300_000, 0, 0, 100_000);
	assert!((tiered - 3.0 * (0.30 * 0.10 + 0.1 * 0.50)).abs() < 1e-12);

	// The 200K boundary itself is unchanged: one token past it starts the tier
	// on 1.0 and changes nothing on 1.1.
	let at_threshold = request_cost("muse-ember-1.0", &ember, 200_000, 0, 0, 0);
	assert!((at_threshold - 0.20 * 0.10).abs() < 1e-12);
	let past_threshold = request_cost("muse-ember-1.0", &ember, 200_001, 0, 0, 0);
	assert!((past_threshold - 3.0 * 0.200001 * 0.10).abs() < 1e-12);
	let ember_past = request_cost("muse-ember-1.1", &pricing, 200_001, 0, 0, 0);
	assert!((ember_past - 0.200001 * 0.07).abs() < 1e-12);
}

/// The unversioned `muse-ember` id is Muse Ember 1.0 (reference_models.rs maps it
/// there), so it keeps the 3x tier above 200K prompt tokens; 1.1 stays flat.
#[test]
fn unversioned_muse_ember_keeps_the_long_context_tier() {
	let provider = MetaProvider::new();
	let ember = provider.get_model_pricing("muse-ember-1.0").unwrap();
	let flat = provider.get_model_pricing("muse-ember-1.1").unwrap();

	let unversioned = request_cost("muse-ember", &ember, 300_000, 0, 0, 100_000);
	assert!((unversioned - 3.0 * (0.30 * 0.10 + 0.1 * 0.50)).abs() < 1e-12);

	let versioned = request_cost("muse-ember-1.0", &ember, 300_000, 0, 0, 100_000);
	assert!((versioned - unversioned).abs() < 1e-12);

	let ember_flat = request_cost("muse-ember-1.1", &flat, 300_000, 0, 0, 100_000);
	assert!((ember_flat - (0.30 * 0.07 + 0.1 * 0.35)).abs() < 1e-12);
}
