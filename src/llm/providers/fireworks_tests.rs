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
	let provider = FireworksProvider::new();
	assert!(provider.supports_model("accounts/fireworks/models/kimi-k2-instruct-0905"));
	assert!(provider.supports_model("accounts/fireworks/models/deepseek-v3"));
	assert!(provider.supports_model("accounts/fireworks/models/qwen3-coder-480b-a35b-instruct"));
	assert!(provider.supports_model("any-future-model"));
	assert!(!provider.supports_model(""));
}

#[test]
fn test_default_capabilities() {
	let provider = FireworksProvider::new();
	assert_eq!(provider.name(), "fireworks");
	assert!(provider.supports_caching("any-model"));
	assert!(provider.supports_structured_output("any-model"));
}

#[test]
fn test_pricing_reference_fallback() {
	let provider = FireworksProvider::new();
	assert!(provider
		.get_model_pricing("accounts/fireworks/models/deepseek-v3")
		.is_some());
}

#[test]
fn current_serverless_routes_use_fireworks_pricing_and_context() {
	let provider = FireworksProvider::new();

	// No longer serverless: context stays known, pricing leaves the table.
	assert_eq!(
		provider.get_max_input_tokens("accounts/fireworks/models/qwen3p8-2p4t-a95b"),
		262_144
	);

	let kimi = provider.get_model_pricing("accounts/fireworks/models/kimi-k3").unwrap();
	assert_eq!(kimi.input_price_per_1m, 3.00);
	assert_eq!(kimi.cache_read_price_per_1m, 0.30);
	assert_eq!(kimi.output_price_per_1m, 15.00);
	assert_eq!(
		provider.get_max_input_tokens("accounts/fireworks/models/kimi-k3"),
		1_040_000
	);

	let qwen_max = provider
		.get_model_pricing("accounts/fireworks/models/qwen3p8-max")
		.unwrap();
	assert_eq!(qwen_max.input_price_per_1m, 2.00);
	assert_eq!(qwen_max.cache_read_price_per_1m, 0.25);
	assert_eq!(qwen_max.output_price_per_1m, 6.00);
}

#[test]
fn newly_listed_serverless_routes_use_fireworks_pricing_and_context() {
	let provider = FireworksProvider::new();

	let glm = provider.get_model_pricing("accounts/fireworks/models/glm-5p3").unwrap();
	assert_eq!(glm.input_price_per_1m, 1.40);
	assert_eq!(glm.cache_read_price_per_1m, 0.26);
	assert_eq!(glm.output_price_per_1m, 4.40);
	assert_eq!(
		provider.get_max_input_tokens("accounts/fireworks/models/glm-5p3"),
		1_040_000
	);

	for (model, input, output, cache_read, context) in [
		("accounts/fireworks/models/glm-5p4", 1.40, 4.40, 0.26, 1_040_000),
		("accounts/fireworks/models/hy4p1-flash", 0.07, 0.281, 0.003, 524_288),
	] {
		let pricing = provider.get_model_pricing(model).unwrap();
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, cache_read, "{model}");
		assert_eq!(provider.get_max_input_tokens(model), context, "{model}");
	}

	let glm_flash = provider
		.get_model_pricing("accounts/fireworks/models/glm-5p3-flash")
		.unwrap();
	assert_eq!(glm_flash.input_price_per_1m, 0.15);
	assert_eq!(glm_flash.cache_read_price_per_1m, 0.03);
	assert_eq!(glm_flash.output_price_per_1m, 0.50);

	// No longer serverless: context stays known, pricing leaves the table.
	assert_eq!(
		provider.get_max_input_tokens("accounts/fireworks/models/kimi-k2p6"),
		262_144
	);

	let gpt_oss = provider
		.get_model_pricing("accounts/fireworks/models/gpt-oss-120b")
		.unwrap();
	assert_eq!(gpt_oss.input_price_per_1m, 0.15);
	assert_eq!(gpt_oss.cache_read_price_per_1m, 0.015);
	assert_eq!(gpt_oss.output_price_per_1m, 0.60);
	assert_eq!(
		provider.get_max_input_tokens("accounts/fireworks/models/gpt-oss-120b"),
		131_072
	);

	let nemotron = provider
		.get_model_pricing("accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b")
		.unwrap();
	assert_eq!(nemotron.input_price_per_1m, 0.05);
	assert_eq!(nemotron.cache_read_price_per_1m, 0.01);
	assert_eq!(nemotron.output_price_per_1m, 0.20);
	assert_eq!(
		provider.get_max_input_tokens("accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b"),
		262_144
	);

	assert_eq!(
		provider.get_max_input_tokens("accounts/fireworks/models/muse-glimmer-30b"),
		131_072
	);
}

#[test]
fn fast_and_us_routers_use_their_own_rates() {
	let provider = FireworksProvider::new();

	for router in [
		"accounts/fireworks/routers/kimi-k3-fast",
		"accounts/fireworks/routers/kimi-k3-us",
	] {
		let kimi = provider.get_model_pricing(router).unwrap();
		assert_eq!(kimi.input_price_per_1m, 4.50, "{router}");
		assert_eq!(kimi.cache_read_price_per_1m, 0.45, "{router}");
		assert_eq!(kimi.output_price_per_1m, 22.50, "{router}");
	}

	for router in [
		"accounts/fireworks/routers/glm-5p3-fast",
		"accounts/fireworks/routers/glm-5p3-us",
	] {
		let glm = provider.get_model_pricing(router).unwrap();
		assert_eq!(glm.input_price_per_1m, 2.10, "{router}");
		assert_eq!(glm.cache_read_price_per_1m, 0.39, "{router}");
		assert_eq!(glm.output_price_per_1m, 6.60, "{router}");
	}

	let glm_flash = provider
		.get_model_pricing("accounts/fireworks/routers/glm-5p3-flash-us")
		.unwrap();
	assert_eq!(glm_flash.input_price_per_1m, 0.225);
	assert_eq!(glm_flash.output_price_per_1m, 0.75);

	let deepseek_us = provider
		.get_model_pricing("accounts/fireworks/routers/deepseek-v4p1-flash-us")
		.unwrap();
	assert_eq!(deepseek_us.input_price_per_1m, 0.45);
	assert_eq!(deepseek_us.cache_read_price_per_1m, 0.009);
	assert_eq!(deepseek_us.output_price_per_1m, 1.80);
}

#[test]
fn october_serverless_models_use_fireworks_pricing_and_context() {
	let provider = FireworksProvider::new();

	let deepseek = provider
		.get_model_pricing("accounts/fireworks/models/deepseek-v4p1-flash")
		.unwrap();
	assert_eq!(deepseek.input_price_per_1m, 0.30);
	assert_eq!(deepseek.cache_read_price_per_1m, 0.006);
	assert_eq!(deepseek.output_price_per_1m, 1.20);
	assert_eq!(
		provider.get_max_input_tokens("accounts/fireworks/models/deepseek-v4p1-flash"),
		1_040_000
	);

	let nemotron = provider
		.get_model_pricing("accounts/fireworks/models/nemotron-3-ultra-nvfp4")
		.unwrap();
	assert_eq!(nemotron.input_price_per_1m, 0.60);
	assert_eq!(nemotron.cache_read_price_per_1m, 0.12);
	assert_eq!(nemotron.output_price_per_1m, 2.40);
	assert_eq!(
		provider.get_max_input_tokens("accounts/fireworks/models/nemotron-3-ultra-nvfp4"),
		262_144
	);

	// Inkling prices correctly via the reference table; only its context is local.
	assert_eq!(
		provider.get_max_input_tokens("accounts/fireworks/models/inkling"),
		1_040_000
	);
}

#[test]
fn deepseek_v4p1_flash_1017_spot_snapshot_uses_fireworks_rates() {
	let provider = FireworksProvider::new();
	// Standard rate card of the 1017 snapshot, unchanged since Oct 2026; its own
	// Spot, Flex, US and Ultra-fast routes are priced separately.
	let pricing = provider
		.get_model_pricing("accounts/fireworks/models/deepseek-v4p1-flash-1017")
		.unwrap();
	assert_eq!(pricing.input_price_per_1m, 0.30);
	assert_eq!(pricing.cache_read_price_per_1m, 0.006);
	assert_eq!(pricing.output_price_per_1m, 1.20);
	assert_eq!(
		provider.get_max_input_tokens("accounts/fireworks/models/deepseek-v4p1-flash-1017"),
		1_040_000
	);
}

#[test]
fn november_serverless_models_use_fireworks_pricing_and_context() {
	let provider = FireworksProvider::new();

	// Kimi K3.1 Pro must not fall through to the kimi-k3 rate.
	let kimi = provider
		.get_model_pricing("accounts/fireworks/models/kimi-k3p1-pro")
		.unwrap();
	assert_eq!(kimi.input_price_per_1m, 2.00);
	assert_eq!(kimi.cache_read_price_per_1m, 0.20);
	assert_eq!(kimi.output_price_per_1m, 10.00);

	let ultramarine = provider
		.get_model_pricing("accounts/fireworks/models/ultramarine-1-flash-us")
		.unwrap();
	assert_eq!(ultramarine.input_price_per_1m, 0.15);
	assert_eq!(ultramarine.cache_read_price_per_1m, 0.03);
	assert_eq!(ultramarine.output_price_per_1m, 0.50);

	let muse = provider
		.get_model_pricing("accounts/fireworks/models/muse-spark-open")
		.unwrap();
	assert_eq!(muse.input_price_per_1m, 1.25);
	assert_eq!(muse.cache_read_price_per_1m, 0.15);
	assert_eq!(muse.output_price_per_1m, 4.25);
	assert_eq!(
		provider.get_max_input_tokens("accounts/fireworks/models/muse-spark-open"),
		1_040_000
	);

	// MiniMax M3.1 Flash must not fall through to the minimax-m3 rate or context
	let minimax = provider
		.get_model_pricing("accounts/fireworks/models/minimax-m3p1-flash")
		.unwrap();
	assert_eq!(minimax.input_price_per_1m, 0.15);
	assert_eq!(minimax.cache_read_price_per_1m, 0.015);
	assert_eq!(minimax.output_price_per_1m, 0.60);
	assert_eq!(
		provider.get_max_input_tokens("accounts/fireworks/models/minimax-m3p1-flash"),
		1_040_000
	);
}

/// These model pages show "Serverless Not supported" (Nov 3, 2026): on-demand
/// deployments bill per GPU-hour, so they carry no token rate.
#[test]
fn on_demand_only_models_have_no_fireworks_rate() {
	for model in [
		"accounts/fireworks/models/nemotron-3-ultra-bf16",
		"accounts/fireworks/models/nvidia-nemotron-3p5-super-vl-120b-a12b-nvfp4",
		"accounts/fireworks/models/nvidia-nemotron-3p5-super-vl-120b-a12b-bf16",
		"accounts/fireworks/models/qwen3p7-max",
	] {
		assert!(fireworks_model_pricing(model).is_none(), "{model}");
	}
}

/// Mode and US routes from https://docs.fireworks.ai/serverless/pricing.md
/// (Dec 15, 2026): each has its own row, so none may fall through to the base
/// model it shares a prefix with.
#[test]
fn mode_and_us_routes_use_their_own_rates() {
	for (model, input, output, cached_input) in [
		("accounts/fireworks/routers/kimi-k3p1-pro-us", 2.50, 12.50, 0.25),
		("accounts/fireworks/routers/kimi-k3p1-pro-ultrafast", 5.00, 25.00, 0.50),
		("accounts/fireworks/models/kimi-k3-spot", 1.50, 7.50, 0.15),
		("accounts/fireworks/models/deepseek-v4p1-flash-spot", 0.15, 0.60, 0.003),
		(
			"accounts/fireworks/routers/deepseek-v4p1-flash-1017-us",
			0.45,
			1.80,
			0.009,
		),
		(
			"accounts/fireworks/routers/deepseek-v4p1-flash-1017-ultrafast",
			1.20,
			4.80,
			0.024,
		),
		(
			"accounts/fireworks/routers/deepseek-v4p1-flash-1017-flex",
			0.15,
			0.60,
			0.003,
		),
		(
			"accounts/fireworks/models/deepseek-v4p1-flash-1017-spot",
			0.15,
			0.60,
			0.003,
		),
		("accounts/fireworks/routers/glm-5p3-flex", 0.70, 2.20, 0.13),
		("accounts/fireworks/routers/glm-5p3-flash-flex", 0.075, 0.25, 0.015),
		("accounts/fireworks/models/glm-5p3-spot", 0.70, 2.20, 0.13),
		("accounts/fireworks/models/deepseek-v4p1-flash-1214", 0.15, 0.60, 0.003),
		(
			"accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast",
			0.375,
			1.50,
			0.0075,
		),
		(
			"accounts/fireworks/routers/deepseek-v4p1-flash-us-spot",
			0.225,
			0.90,
			0.0045,
		),
		(
			"accounts/fireworks/routers/deepseek-v4p1-flash-1017-us-spot",
			0.225,
			0.90,
			0.0045,
		),
		(
			"accounts/fireworks/routers/deepseek-v4p1-flash-1017-flex-spot",
			0.075,
			0.30,
			0.0015,
		),
		("accounts/fireworks/routers/kimi-k3p1-pro-us-spot", 1.25, 6.25, 0.125),
		("accounts/fireworks/routers/kimi-k3p1-pro-spot", 1.00, 5.00, 0.10),
		("accounts/fireworks/routers/kimi-k3-us-spot", 2.25, 11.25, 0.225),
		(
			"accounts/fireworks/routers/glm-5p3-flash-us-spot",
			0.1125,
			0.375,
			0.0225,
		),
		(
			"accounts/fireworks/routers/glm-5p3-flash-flex-spot",
			0.0375,
			0.125,
			0.0075,
		),
		("accounts/fireworks/routers/glm-5p3-flash-spot", 0.075, 0.25, 0.015),
		("accounts/fireworks/routers/glm-5p3-us-spot", 1.05, 3.30, 0.195),
		("accounts/fireworks/routers/glm-5p3-flex-spot", 0.35, 1.10, 0.065),
		(
			"accounts/fireworks/routers/nemotron-lightning-3p5-30b-a3b-spot",
			0.025,
			0.10,
			0.005,
		),
		(
			"accounts/fireworks/routers/nemotron-3-ultra-nvfp4-spot",
			0.30,
			1.20,
			0.06,
		),
		("accounts/fireworks/routers/muse-spark-open-spot", 0.625, 2.125, 0.075),
		(
			"accounts/fireworks/routers/muse-spark-open-ultrafast",
			3.125,
			10.625,
			0.375,
		),
		("accounts/fireworks/models/kimi-k3p2-flash", 0.30, 1.20, 0.006),
		("accounts/fireworks/routers/kimi-k3p2-flash-spot", 0.15, 0.60, 0.003),
		("accounts/fireworks/routers/kimi-k3p2-flash-flex", 0.15, 0.60, 0.003),
		("accounts/fireworks/routers/kimi-k3p1-pro-flex", 1.00, 5.00, 0.10),
		("accounts/fireworks/routers/glm-5p4-spot", 0.70, 2.20, 0.13),
		("accounts/fireworks/models/ultramarine-1p5-flash", 0.30, 1.00, 0.03),
		("accounts/fireworks/models/nemotron-3p5-super-vl", 0.20, 0.50, 0.04),
		("accounts/fireworks/routers/ember-1-spot", 1.50, 7.50, 0.15),
		("accounts/fireworks/routers/hy4-flash-spot", 0.035, 0.1405, 0.0015),
		("accounts/fireworks/routers/inkling-2-mini-spot", 0.075, 0.25, 0.0075),
		("accounts/fireworks/routers/qwen4-max-spot", 0.75, 2.25, 0.0375),
	] {
		let pricing = fireworks_model_pricing(model).unwrap();
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
		assert_eq!(pricing.cache_write_price_per_1m, input, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, cached_input, "{model}");
	}
}

/// The rows the mode and US routes precede keep their own Standard rates.
#[test]
fn base_rows_keep_their_rates_under_the_new_routes() {
	for (model, input, output, cached_input) in [
		("accounts/fireworks/models/kimi-k3p1-pro", 2.00, 10.00, 0.20),
		("accounts/fireworks/models/kimi-k3", 3.00, 15.00, 0.30),
		("accounts/fireworks/models/deepseek-v4p1-flash-1017", 0.30, 1.20, 0.006),
		("accounts/fireworks/models/deepseek-v4p1-flash", 0.30, 1.20, 0.006),
		("accounts/fireworks/models/glm-5p3-flash", 0.15, 0.50, 0.03),
		("accounts/fireworks/models/glm-5p3", 1.40, 4.40, 0.26),
		("accounts/fireworks/models/glm-5p4", 1.40, 4.40, 0.26),
		("accounts/fireworks/models/muse-spark-open", 1.25, 4.25, 0.15),
	] {
		let pricing = fireworks_model_pricing(model).unwrap();
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
		assert_eq!(pricing.cache_write_price_per_1m, input, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, cached_input, "{model}");
	}
}

#[test]
fn late_december_routes_and_aliases_use_their_own_rates() {
	for (route, input, output, cached_input) in [
		("routers/deepseek-v4p1-flash-1214-us-spot", 0.09375, 0.375, 0.001875),
		("routers/deepseek-v4p1-flash-1214-us", 0.1875, 0.75, 0.00375),
		("routers/deepseek-v4p1-flash-1214-flex-spot", 0.0375, 0.3, 0.0),
		("routers/deepseek-v4p1-flash-1214-flex", 0.075, 0.6, 0.0),
		("routers/deepseek-v4p1-flash-1214-spot", 0.075, 0.3, 0.0015),
		("models/deepseek-v4p1-flash-1214", 0.15, 0.6, 0.003),
		("routers/minimax-m3p1-flash-spot", 0.075, 0.3, 0.0075),
		("models/minimax-m3p1-flash", 0.15, 0.6, 0.015),
		("models/ultramarine-1-flash", 0.15, 0.5, 0.03),
		("routers/glm-5p3-flash-ultrafast", 0.375, 1.25, 0.075),
		("routers/kimi-latest", 2.0, 10.0, 0.2),
		("routers/kimi-fast-latest", 4.5, 22.5, 0.45),
		("routers/glm-latest", 1.4, 4.4, 0.26),
		("routers/glm-fast-latest", 2.1, 6.6, 0.39),
		("routers/glm-flash-latest", 0.15, 0.5, 0.03),
		("routers/minimax-latest", 0.3, 1.2, 0.06),
		("routers/qwen-max-latest", 2.0, 6.0, 0.25),
	] {
		let pricing = fireworks_model_pricing(&format!("accounts/fireworks/{route}")).unwrap();
		assert_eq!(pricing.input_price_per_1m, input, "{route}");
		assert_eq!(pricing.output_price_per_1m, output, "{route}");
		assert_eq!(pricing.cache_write_price_per_1m, input, "{route}");
		assert_eq!(pricing.cache_read_price_per_1m, cached_input, "{route}");
	}
}

/// "Supporting image input" on each model page, 2026-12-31.
#[test]
fn image_support_follows_the_model_pages() {
	let provider = FireworksProvider::new();
	for (model, reads_images) in [
		("kimi-k2p6", true),
		("kimi-k2p7-code", true),
		("kimi-k3p1-pro", true),
		("glm-5p4", true),
		("glm-5p3-flash", true),
		("glm-5p3", false),
		("glm-5p1", false),
		("qwen3p8-27b", true),
		("qwen3p8-2p4t-a95b", false),
		("minimax-m3p1-flash", true),
		("minimax-m3", false),
		("nemotron-3p5-super-vl", true),
		("ultramarine-1p5-flash", true),
		("ultramarine-1-flash-us", true),
		("gpt-oss-120b", false),
		("not-a-model", false),
	] {
		let id = format!("accounts/fireworks/models/{model}");
		assert_eq!(provider.supports_vision(&id), reads_images, "{model}");
	}
}

#[test]
fn only_a_p_between_digits_is_a_version_dot() {
	for (model, dotted) in [
		("qwen3p8-2p4t-a95b", "qwen3.8-2.4t-a95b"),
		("gpt-oss-120b", "gpt-oss-120b"),
		("p5", "p5"),
		("5p", "5p"),
		("", ""),
	] {
		assert_eq!(dotted_version(model), dotted);
	}
}

#[test]
fn retired_routes_leave_fireworks_table() {
	for model in [
		"accounts/fireworks/models/qwen3p7-plus",
		"accounts/fireworks/models/qwen3p8-2p4t-a95b",
		"accounts/fireworks/models/deepseek-v4-pro-0813",
		"accounts/fireworks/models/deepseek-v4-pro",
		"accounts/fireworks/models/deepseek-v4-flash",
		"accounts/fireworks/models/kimi-k2p7-code",
		"accounts/fireworks/models/kimi-k2p6",
		"accounts/fireworks/models/muse-glimmer-30b",
	] {
		assert!(fireworks_model_pricing(model).is_none(), "{model}");
	}
}
