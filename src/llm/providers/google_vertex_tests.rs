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
fn test_supports_model_before_cache() {
	let provider = GoogleVertexProvider::new();

	// Before cache is populated, accept any non-empty model
	assert!(provider.supports_model("gemini-1.5-pro"));
	assert!(provider.supports_model("gemini-3.5-flash"));
	assert!(provider.supports_model("anything-goes"));
	assert!(!provider.supports_model(""));
}

#[test]
fn test_supports_caching() {
	let provider = GoogleVertexProvider::new();
	assert!(provider.supports_caching("gemini-3-flash"));
	assert!(provider.supports_caching("gemini-2.5-pro"));
	assert!(provider.supports_caching("gemini-2.5-flash"));
	assert!(!provider.supports_caching("gemini-1.5-pro"));
}

#[test]
fn test_model_pricing() {
	let provider = GoogleVertexProvider::new();

	// Standard rate from Dec 1, 2026
	let p = provider.get_model_pricing("gemini-4-argon").unwrap();
	assert_eq!(p.input_price_per_1m, 4.00);
	assert_eq!(p.output_price_per_1m, 20.00);
	assert_eq!(p.cache_read_price_per_1m, 0.20);

	// Carbon shares Argon's rate; Hydrogen has its own flat rate.
	let p = provider.get_model_pricing("gemini-4-carbon").unwrap();
	assert_eq!(p.input_price_per_1m, 4.00);
	assert_eq!(p.output_price_per_1m, 20.00);
	assert_eq!(p.cache_read_price_per_1m, 0.20);

	let p = provider.get_model_pricing("gemini-4-hydrogen").unwrap();
	assert_eq!(p.input_price_per_1m, 1.50);
	assert_eq!(p.output_price_per_1m, 7.50);
	assert_eq!(p.cache_read_price_per_1m, 0.075);

	// Flat rate, no time limit
	let p = provider.get_model_pricing("gemini-4-neon").unwrap();
	assert_eq!(p.input_price_per_1m, 3.00);
	assert_eq!(p.output_price_per_1m, 15.00);
	assert_eq!(p.cache_read_price_per_1m, 0.15);

	let p = provider.get_model_pricing("gemini-3.1-pro").unwrap();
	assert_eq!(p.input_price_per_1m, 2.00);
	assert_eq!(p.output_price_per_1m, 12.00);

	let p = provider.get_model_pricing("gemini-3.5-flash").unwrap();
	assert_eq!(p.input_price_per_1m, 1.50);
	assert_eq!(p.output_price_per_1m, 9.00);

	let p = provider.get_model_pricing("gemini-3.8-flash").unwrap();
	assert_eq!(p.input_price_per_1m, 0.75);
	assert_eq!(p.output_price_per_1m, 3.75);

	let p = provider.get_model_pricing("gemini-3.7-flash").unwrap();
	assert_eq!(p.input_price_per_1m, 0.75);
	assert_eq!(p.output_price_per_1m, 3.75);

	// Intro rate applies to 3.6 Flash too, through Dec 31, 2026
	let p = provider.get_model_pricing("gemini-3.6-flash").unwrap();
	assert_eq!(p.input_price_per_1m, 0.75);
	assert_eq!(p.output_price_per_1m, 3.75);

	let p = provider.get_model_pricing("gemini-2.5-flash").unwrap();
	assert_eq!(p.input_price_per_1m, 0.30);
	assert_eq!(p.output_price_per_1m, 2.50);

	// "-lite" variants must not be shadowed by their shorter prefixes
	let p = provider.get_model_pricing("gemini-3.1-flash-lite").unwrap();
	assert_eq!(p.input_price_per_1m, 0.25);
	assert_eq!(p.output_price_per_1m, 1.50);

	let p = provider.get_model_pricing("gemini-3.5-flash-lite").unwrap();
	assert_eq!(p.input_price_per_1m, 0.30);
	assert_eq!(p.output_price_per_1m, 2.50);

	let p = provider.get_model_pricing("gemini-3-flash").unwrap();
	assert_eq!(p.input_price_per_1m, 0.50);
	assert_eq!(p.output_price_per_1m, 3.00);

	let p = provider.get_model_pricing("gemini-omni-1.1-flash").unwrap();
	assert_eq!(p.input_price_per_1m, 1.50);
	assert_eq!(p.output_price_per_1m, 9.00);
	assert!(provider.get_model_pricing("gemini-omni-flash-preview").is_some());

	let p = provider.get_model_pricing("gemini-robotics-er-2-preview").unwrap();
	assert_eq!(p.input_price_per_1m, 1.00);
	assert_eq!(p.output_price_per_1m, 5.00);
	assert_eq!(p.cache_read_price_per_1m, 0.10);
	assert!(provider
		.get_model_pricing("gemini-robotics-er-2-streaming-preview")
		.is_some());

	// Removed from the live pricing page; must not fall through to a neighbouring row
	assert!(provider.get_model_pricing("gemini-3.1-flash").is_none());
	assert!(provider.get_model_pricing("gemini-3-pro").is_none());
	assert!(provider.get_model_pricing("gemini-3-pro-preview").is_none());
	assert!(provider.get_model_pricing("gemini-2.0-flash").is_none());

	// Unknown models return None (no fallback to zero)
	assert!(provider.get_model_pricing("gemma-3-27b").is_none());
}

#[test]
fn image_and_video_models_price_text_tokens_without_a_cache_rate() {
	let provider = GoogleVertexProvider::new();

	// Nano Banana 2.1: no context caching, so cache rates equal the input rate
	let p = provider.get_model_pricing("gemini-nano-banana-2.1").unwrap();
	assert_eq!(p.input_price_per_1m, 1.50);
	assert_eq!(p.output_price_per_1m, 7.50);
	assert_eq!(p.cache_read_price_per_1m, 1.50);
	assert!(!provider.supports_caching("gemini-nano-banana-2.1"));

	// Must resolve to its own row, not gemini-2.5-flash ($0.03 cache read)
	let p = provider.get_model_pricing("gemini-2.5-flash-image").unwrap();
	assert_eq!(p.input_price_per_1m, 0.30);
	assert_eq!(p.output_price_per_1m, 2.50);
	assert_eq!(p.cache_read_price_per_1m, 0.30);

	let p = provider.get_model_pricing("gemini-omni-1.2-flash").unwrap();
	assert_eq!(p.input_price_per_1m, 1.50);
	assert_eq!(p.output_price_per_1m, 9.00);
}

#[test]
fn test_max_input_tokens_fallback() {
	let provider = GoogleVertexProvider::new();
	assert_eq!(provider.get_max_input_tokens("gemini-4-argon"), 1_048_576);
	assert_eq!(provider.get_max_input_tokens("gemini-4-neon"), 1_048_576);
	assert_eq!(provider.get_max_input_tokens("gemini-nano-banana-2.1"), 131_072);
	assert_eq!(provider.get_max_input_tokens("gemini-2.5-flash-image"), 32_768);
	assert_eq!(provider.get_max_input_tokens("gemini-3-flash"), 1_048_576);
	assert_eq!(provider.get_max_input_tokens("gemini-2.5-pro"), 1_048_576);
	assert_eq!(provider.get_max_input_tokens("gemini-1.5-pro"), 1_000_000);
	assert_eq!(provider.get_max_input_tokens("text-bison"), 8_192);
	assert_eq!(provider.get_max_input_tokens("gemini-3-pro-image"), 65_536);
	assert_eq!(provider.get_max_input_tokens("gemini-3-pro-image-preview"), 65_536);
	assert_eq!(provider.get_max_input_tokens("gemini-3.1-flash-image"), 131_072);
	assert_eq!(provider.get_max_input_tokens("gemini-3.1-flash-lite-image"), 65_536);
	assert_eq!(provider.get_max_input_tokens("gemini-nano-banana-3"), 131_072);
}

#[test]
fn gemini_4_defaults_to_a_supported_vertex_location() {
	assert_eq!(default_vertex_location("gemini-4-argon"), "global");
	assert_eq!(default_vertex_location("google/gemini-4-argon"), "global");
	assert_eq!(default_vertex_location("gemini-4-carbon"), "global");
	assert_eq!(default_vertex_location("gemini-4-hydrogen"), "global");
	assert_eq!(default_vertex_location("gemini-4-neon"), "global");
	assert_eq!(default_vertex_location("gemini-2.5-pro"), "us-central1");
	assert_eq!(
		default_vertex_api_url("project", "global"),
		"https://aiplatform.googleapis.com/v1/projects/project/locations/global/endpoints/openapi/chat/completions"
	);
	assert!(default_vertex_api_url("project", "eu").contains("/locations/eu/"));
}

/// Rates from the AI Studio and Vertex pricing pages on Dec 9, 2026.
#[test]
fn december_2026_rows_are_priced_without_shadowing_existing_rows() {
	let provider = GoogleVertexProvider::new();

	// Vertex-only allowlisted id at the standard rates: the introductory
	// discount on gemini-3.8-flash does not apply to it.
	let p = provider.get_model_pricing("gemini-3.8-flash-cyber").unwrap();
	assert_eq!(p.input_price_per_1m, 1.50);
	assert_eq!(p.output_price_per_1m, 7.50);
	assert_eq!(p.cache_write_price_per_1m, 1.50);
	assert_eq!(p.cache_read_price_per_1m, 0.15);

	// Image-generation models: text-token rates only, no context caching, so
	// both cache rates equal the input rate.
	for (model, input, output) in [
		("gemini-3-pro-image", 2.00, 12.00),
		("gemini-3.1-flash-image", 0.50, 3.00),
		("gemini-nano-banana-3", 1.50, 7.50),
	] {
		let p = provider.get_model_pricing(model).unwrap();
		assert_eq!(p.input_price_per_1m, input, "{model}");
		assert_eq!(p.output_price_per_1m, output, "{model}");
		assert_eq!(p.cache_write_price_per_1m, input, "{model}");
		assert_eq!(p.cache_read_price_per_1m, input, "{model}");
	}

	// The rows the new entries sit next to keep their rates.
	for (model, input, output, cache_read) in [
		("gemini-3.8-flash", 0.75, 3.75, 0.075),
		("gemini-3.1-pro", 2.00, 12.00, 0.20),
		("gemini-3.1-flash-lite", 0.25, 1.50, 0.025),
		("gemini-3-flash", 0.50, 3.00, 0.05),
		("gemini-nano-banana-2.1", 1.50, 7.50, 1.50),
		("gemini-2.5-flash-image", 0.30, 2.50, 0.30),
		// Still priced as the flash-lite text row, as before.
		("gemini-3.1-flash-lite-image", 0.25, 1.50, 0.025),
	] {
		let p = provider.get_model_pricing(model).unwrap();
		assert_eq!(p.input_price_per_1m, input, "{model}");
		assert_eq!(p.output_price_per_1m, output, "{model}");
		assert_eq!(p.cache_read_price_per_1m, cache_read, "{model}");
	}

	// Models removed from the live pricing page still resolve to nothing.
	assert!(provider.get_model_pricing("gemini-3-pro").is_none());
	assert!(provider.get_model_pricing("gemini-3.1-flash").is_none());
}

#[test]
fn gemini4_cache_control_supports_both_api_shapes_and_ttl_precedence() {
	use crate::llm::types::{CacheMode, MessageBuilder};

	let disabled = ChatCompletionParams::new(&[], "gemini-4-neon", 100).with_cache_mode(CacheMode::Off);
	for (url, field, mode) in [
		("https://example.invalid/interactions", "cache_control", "off"),
		(
			"https://example.invalid/models/gemini-4-neon:generateContent",
			"cacheControl",
			"OFF",
		),
	] {
		let mut body = serde_json::json!({"model": disabled.model});
		apply_openai_compat_cache_control("google-studio", url, &mut body, &disabled);
		assert_eq!(
			body,
			serde_json::json!({"model": "gemini-4-neon", field: {"mode": mode}})
		);
	}

	let default_params = ChatCompletionParams::new(&[], "gemini-4-neon", 100);
	let mut default_body = serde_json::json!({"model": default_params.model});
	apply_openai_compat_cache_control("google-vertex", "interactions", &mut default_body, &default_params);
	assert_eq!(default_body, serde_json::json!({"model": "gemini-4-neon"}));

	for mode in [None, Some(CacheMode::Auto)] {
		let cached_params = ChatCompletionParams::new(
			&[MessageBuilder::user("cached").cached().build().expect("cached message")],
			"gemini-4-neon",
			100,
		);
		let cached_params = match mode {
			Some(mode) => cached_params.with_cache_mode(mode),
			None => cached_params,
		};
		let mut cached_body = serde_json::json!({});
		apply_openai_compat_cache_control("google-studio", "interactions", &mut cached_body, &cached_params);
		assert_eq!(cached_body, serde_json::json!({}));
	}

	let explicit_params = ChatCompletionParams::new(
		&[MessageBuilder::user("cached")
			.cached()
			.cache_ttl("1h")
			.build()
			.expect("cached message")],
		"gemini-4-neon",
		100,
	);
	let mut explicit_body = serde_json::json!({});
	apply_openai_compat_cache_control("google-studio", "interactions", &mut explicit_body, &explicit_params);
	assert_eq!(explicit_body, serde_json::json!({}));

	let old_params = ChatCompletionParams::new(&[], "gemini-3.8-flash", 100).with_cache_mode(CacheMode::Off);
	let mut old_body = serde_json::json!({"model": old_params.model});
	apply_openai_compat_cache_control("google-studio", "interactions", &mut old_body, &old_params);
	assert_eq!(old_body, serde_json::json!({"model": "gemini-3.8-flash"}));
}

#[test]
fn gemini4_pricing_is_free_before_boundary_then_uses_125_percent_writes() {
	use crate::llm::reference_models::GEMINI_4_CACHE_WRITE_EFFECTIVE_UNIX_SECONDS;
	use std::time::{Duration, UNIX_EPOCH};

	let before = UNIX_EPOCH + Duration::from_secs(GEMINI_4_CACHE_WRITE_EFFECTIVE_UNIX_SECONDS - 1);
	let effective = UNIX_EPOCH + Duration::from_secs(GEMINI_4_CACHE_WRITE_EFFECTIVE_UNIX_SECONDS);
	assert_eq!(
		calculate_usage_cost_at(
			"gemini-4-neon",
			1_000_000,
			1_000_000,
			1_000_000,
			1_000_000,
			false,
			before
		),
		Some(18.15)
	);
	assert_eq!(
		calculate_usage_cost_at(
			"gemini-4-neon",
			1_000_000,
			1_000_000,
			1_000_000,
			1_000_000,
			false,
			effective
		),
		Some(21.90)
	);
	let after = gemini_model_pricing_at("gemini-4-neon", effective).unwrap();
	assert_eq!(after.cache_write_price_per_1m, 3.75);
	assert!((after.cache_read_price_per_1m - 0.15).abs() < f64::EPSILON);
	assert!((after.cache_read_price_per_1m - after.input_price_per_1m * 0.05).abs() < f64::EPSILON);
}

#[test]
fn gemini4_disabled_writes_bill_as_regular_input_and_old_pricing_is_unchanged() {
	use crate::llm::reference_models::GEMINI_4_CACHE_WRITE_EFFECTIVE_UNIX_SECONDS;
	use std::time::{Duration, SystemTime, UNIX_EPOCH};
	let effective = UNIX_EPOCH + Duration::from_secs(GEMINI_4_CACHE_WRITE_EFFECTIVE_UNIX_SECONDS);
	assert_eq!(
		calculate_usage_cost_at("gemini-4-neon", 0, 1_000_000, 0, 0, true, SystemTime::now()),
		Some(3.0)
	);
	assert_eq!(
		calculate_usage_cost_at("gemini-4-neon", 0, 1_000_000, 0, 0, false, effective),
		Some(3.75)
	);
	assert_eq!(
		calculate_usage_cost_at("gemini-3.8-flash", 0, 1_000_000, 0, 0, false, SystemTime::now()),
		Some(0.75)
	);
	assert_eq!(
		gemini_model_pricing_at("gemini-3.8-flash", SystemTime::now())
			.unwrap()
			.cache_write_price_per_1m,
		0.75
	);
}

#[test]
fn gemini4_default_cache_lifetime_is_five_minutes() {
	let provider = GoogleVertexProvider::new();
	assert_eq!(
		provider.cache_lifetime("gemini-4-neon", false),
		Some(GEMINI_4_DEFAULT_CACHE_LIFETIME)
	);
	assert_eq!(GEMINI_4_DEFAULT_CACHE_LIFETIME, std::time::Duration::from_secs(300));
}
