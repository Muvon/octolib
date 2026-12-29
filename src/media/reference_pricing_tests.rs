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
use serde_json::json;

#[test]
fn minimax_rates_match_each_model_and_billing_unit() {
	for (model, unit, rate) in [
		("MiniMax-H3-Max", UsageUnit::VideoSeconds, 0.08),
		("MiniMax-H3-Max-Turbo", UsageUnit::VideoSeconds, 0.08),
		("MiniMax-H3-MG", UsageUnit::VideoSeconds, 0.12),
		("MiniMax-H3-NC", UsageUnit::VideoSeconds, 0.03),
		("MiniMax-H3-Highspeed", UsageUnit::VideoSeconds, 0.06),
		("MiniMax-H3-Lite", UsageUnit::VideoSeconds, 0.04),
		("MiniMax-H3", UsageUnit::VideoSeconds, 0.13),
		("MiniMax-H3-Image", UsageUnit::Images, 0.02179),
		("MiniMax-H3-Image-Highspeed", UsageUnit::Images, 0.03529),
		("image-01", UsageUnit::Images, 0.0035),
		("image-01-live", UsageUnit::Images, 0.0035),
		("asr-1.0", UsageUnit::AudioSeconds, 0.38 / 3_600.0),
		("speech-2.8-hd", UsageUnit::Characters, 0.0001),
		("speech-2.8-turbo", UsageUnit::Characters, 0.00006),
		("speech-02-hd", UsageUnit::Characters, 0.0001),
		("speech-02-turbo", UsageUnit::Characters, 0.00006),
	] {
		let pricing = get_reference_pricing("minimax", model).unwrap();
		assert_eq!(pricing.pattern, model.to_ascii_lowercase());
		assert_eq!(pricing.unit, unit);
		assert_eq!(pricing.usd_per_unit, rate);
	}
}

/// The model ids these providers actually take, so the table is exercised
/// against real shapes rather than the tidy names in the patterns.
#[test]
fn resolves_real_world_media_model_id_shapes() {
	assert!(get_reference_pricing("fal", "fal-ai/flux/dev").is_some());
	assert!(get_reference_pricing("replicate", "black-forest-labs/flux-1.1-pro").is_some());
	assert!(get_reference_pricing("runway", "gen4_turbo").is_some());
	assert!(get_reference_pricing("elevenlabs", "eleven_flash_v2_5").is_some());
	assert!(get_reference_pricing("elevenlabs", "eleven_multilingual_v2").is_some());
}

/// `sanitize_model_name` inserts a dash at every letter/digit boundary but
/// leaves underscores alone, so `gen4_turbo` normalizes to `gen-4_turbo`. A
/// pattern written `gen4-turbo` would sanitize to `gen-4-turbo` and silently
/// never match — this test is the guard against writing patterns that way.
#[test]
fn patterns_survive_the_shared_sanitizer() {
	let turbo = get_reference_pricing("runway", "gen4_turbo").unwrap();
	assert_eq!(turbo.pattern, "gen4_turbo");
	let aleph = get_reference_pricing("runway", "gen4_aleph").unwrap();
	assert_eq!(aleph.pattern, "gen4_aleph");
	// gen4_image is an image model; a per-second video rate must not reach it.
	assert!(get_reference_pricing("runway", "gen4_image").is_none());
	// gen3a_turbo must not be captured by the gen4 entries.
	let legacy = get_reference_pricing("runway", "gen3a_turbo").unwrap();
	assert_eq!(legacy.pattern, "gen3a_turbo");
}

#[test]
fn provider_scopes_the_lookup() {
	// Same family, different host, different billing unit — the whole reason
	// the table is keyed by provider first.
	let fal = get_reference_pricing("fal", "fal-ai/veo/3.1").unwrap();
	let replicate = get_reference_pricing("replicate", "google/veo-3.1").unwrap();
	assert_eq!(fal.unit, UsageUnit::VideoSeconds);
	assert_eq!(replicate.unit, UsageUnit::VideoSeconds);
	assert_ne!(fal.usd_per_unit, replicate.usd_per_unit);

	// A model priced on one host is not silently priced on another.
	assert!(get_reference_pricing("runway", "google/veo-3.1").is_none());
	assert!(get_reference_pricing("openrouter", "google/veo-3.1").is_none());
}

#[test]
fn provider_match_is_case_insensitive_but_not_fuzzy() {
	assert!(get_reference_pricing("FAL", "fal-ai/flux/dev").is_some());
	assert!(get_reference_pricing("fal-ai", "fal-ai/flux/dev").is_none());
}

#[test]
fn unknown_model_is_unpriced() {
	assert!(get_reference_pricing("fal", "").is_none());
	assert!(get_reference_pricing("replicate", "some-owner/never-heard-of-it").is_none());
	assert!(reference_cost_estimate("replicate", "some-owner/never-heard-of-it", None, None).is_none());
}

#[test]
fn specific_patterns_beat_broader_ones() {
	let ultra = get_reference_pricing("replicate", "black-forest-labs/flux-1.1-pro-ultra").unwrap();
	assert_eq!(ultra.pattern, "flux-1.1-pro-ultra");
	let pro = get_reference_pricing("replicate", "black-forest-labs/flux-1.1-pro").unwrap();
	assert_eq!(pro.pattern, "flux-1.1-pro");

	// fal's trailing catch-all must not swallow the named video endpoints.
	let veo = get_reference_pricing("fal", "fal-ai/veo/3.1").unwrap();
	assert_eq!(veo.pattern, "veo");
	let other = get_reference_pricing("fal", "fal-ai/some-unlisted-endpoint").unwrap();
	assert_eq!(other.pattern, "fal-ai");

	// Runway has no catch-all at all, so an unlisted model stays unpriced
	// rather than inheriting a sibling's billing unit.
	assert!(get_reference_pricing("runway", "gen5_something").is_none());
}

#[test]
fn estimate_carries_the_units_billable_quantity() {
	// 8 seconds of gen4_turbo at $0.05/s — the adapter multiplies this out.
	let estimate = reference_cost_estimate("runway", "gen4_turbo", None, Some((UsageUnit::VideoSeconds, 8.0))).unwrap();
	assert_eq!(estimate.unit, UsageUnit::VideoSeconds);
	assert_eq!(estimate.quantity, Some(8.0));
	assert!((estimate.quantity.unwrap() * estimate.usd_per_unit - 0.40).abs() < 1e-9);
}

/// A quantity in the wrong unit is ignored rather than multiplied by the
/// model's rate — an image count is not a GPU-second count. The slot stays
/// open so the adapter's `rate.quantity.or(<metric>)` fallback fills it.
#[test]
fn estimate_leaves_provider_reported_quantities_open() {
	let estimate = reference_cost_estimate("fal", "fal-ai/flux/dev", None, Some((UsageUnit::Images, 2.0))).unwrap();
	assert_eq!(estimate.unit, UsageUnit::ComputeSeconds);
	assert_eq!(estimate.quantity, None);
}

/// A nonsense quantity must not become a nonsense charge; the adapters' own
/// validators reject non-finite rates, and this is the same guard for the
/// amount. A missing quantity must likewise stay open rather than bill zero.
#[test]
fn estimate_rejects_an_unusable_quantity() {
	let nan = reference_cost_estimate("runway", "gen4_turbo", None, Some((UsageUnit::VideoSeconds, f64::NAN))).unwrap();
	assert_eq!(nan.quantity, None);
	let negative =
		reference_cost_estimate("runway", "gen4_turbo", None, Some((UsageUnit::VideoSeconds, -1.0))).unwrap();
	assert_eq!(negative.quantity, None);
	// An unknown video duration must leave the slot open, not charge 0 seconds.
	let unknown = reference_cost_estimate("runway", "gen4_turbo", None, None).unwrap();
	assert_eq!(unknown.quantity, None);
}

/// Ordering is load-bearing: lookup is a first-match substring scan, so a
/// broad pattern above a narrow one silently shadows it. This is the media
/// counterpart of `every_pricing_entry_is_reachable` on the LLM table, keyed
/// by (provider, pattern) because the media table is provider-scoped.
#[test]
fn every_entry_is_reachable() {
	for entry in REFERENCE_MEDIA_MODELS {
		let resolved = get_reference_pricing(entry.provider, entry.pattern)
			.unwrap_or_else(|| panic!("{}:{} resolves to nothing", entry.provider, entry.pattern));
		assert_eq!(
			resolved.pattern, entry.pattern,
			"{}:{} is shadowed by the earlier, less specific pattern {}",
			entry.provider, entry.pattern, resolved.pattern
		);
	}
}

/// Only units an adapter can actually observe or supply may carry a rate —
/// otherwise the table advertises coverage that can never be applied.
#[test]
fn every_rate_is_usable() {
	for entry in REFERENCE_MEDIA_MODELS {
		let pricing = get_reference_pricing(entry.provider, entry.pattern).unwrap();
		assert!(
			pricing.usd_per_unit.is_finite() && pricing.usd_per_unit >= 0.0,
			"{}:{} has an unusable rate",
			entry.provider,
			entry.pattern
		);
		assert!(
			matches!(
				pricing.unit,
				UsageUnit::Images
					| UsageUnit::ComputeSeconds
					| UsageUnit::Characters
					| UsageUnit::VideoSeconds
					| UsageUnit::AudioSeconds
			),
			"{}:{} prices a unit no adapter reports",
			entry.provider,
			entry.pattern
		);
	}
}

fn price(provider: &str, model: &str, body: Value) -> CostEstimate {
	reference_cost_estimate(provider, model, Some(body.as_object().unwrap()), None)
		.unwrap_or_else(|| panic!("{provider}:{model} has no price"))
}

fn assert_usd(actual: f64, expected: f64) {
	assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
}

/// One unit of the estimate: a whole clip or text, or one image.
fn job_cost(estimate: &CostEstimate) -> f64 {
	estimate.usd_per_unit * estimate.billable_quantity(None).unwrap_or(1.0)
}

/// The two ways a rule states an amount: settled by the request, or at most.
const fn set(amount: f64) -> (Option<f64>, Option<f64>) {
	(Some(amount), None)
}

const fn up_to(most: f64) -> (Option<f64>, Option<f64>) {
	(None, Some(most))
}

fn amount(estimate: &CostEstimate) -> (Option<f64>, Option<f64>) {
	(estimate.quantity, estimate.max_quantity)
}

/// Every media lane octohub routes, copied from octomind-api's
/// docker/containers/octohub/octohub.toml `[media_models]` (2026-10-27). A lane
/// added there without a price here fails this test, not a customer's bill.
const ROUTED_MEDIA_LANES: &[(&str, &str)] = &[
	("fal", "fal-ai/nano-banana-2"),
	("fal", "fal-ai/nano-banana-pro"),
	("fal", "fal-ai/flux-2-pro"),
	("fal", "fal-ai/flux-2-flex"),
	("fal", "fal-ai/flux-2-max"),
	("fal", "fal-ai/flux-2/klein/4b"),
	("fal", "openai/gpt-image-2"),
	("fal", "openai/gpt-image-2.6/sunburst/text-to-image"),
	("fal", "openai/gpt-image-2.6/flare/text-to-image"),
	("fal", "openai/gpt-image-2/edit"),
	("fal", "fal-ai/ideogram/v3"),
	("fal", "google/nano-banana-2.1"),
	("fal", "google/nano-banana-3"),
	("fal", "meta/muse-image-2"),
	("fal", "blackforestlabs/flux-3.1/text-to-image"),
	("fal", "ideogram/v4.6"),
	("fal", "blackforestlabs/flux-3/text-to-image"),
	("fal", "ideogram/v4"),
	("fal", "fal-ai/recraft/v4.1/text-to-image"),
	("fal", "bytedance/seedance-2.0/text-to-video"),
	("fal", "bytedance/seedance-2.0/fast/text-to-video"),
	("fal", "bytedance/seedance-2.0/mini/text-to-video"),
	("fal", "bytedance/seedance-2.5/text-to-video"),
	("fal", "bytedance/seedance-2.6/text-to-video"),
	("fal", "bytedance/seedance-2.6/flash/text-to-video"),
	("fal", "blackforestlabs/flux-3.1/text-to-video"),
	("fal", "meta/muse-video-2/text-to-video"),
	("fal", "alibaba/happy-wan/text-to-video"),
	("fal", "kling/v4.5-preview/text-to-video"),
	("fal", "fal-ai/kling-video/v2/master/text-to-video"),
	("fal", "minimax/h3/text-to-video"),
	("fal", "minimax/h3-max/text-to-video"),
	("fal", "fal-ai/kling-video/v3/standard/text-to-video"),
	("fal", "fal-ai/elevenlabs/music"),
	("fal", "fal-ai/minimax/speech-02-hd"),
	("fal", "fal-ai/minimax/speech-2.8-hd"),
	("fal", "fal-ai/minimax/speech-2.8-turbo"),
	("fal", "fal-ai/mmaudio-v2"),
	("fal", "fal-ai/mmaudio-v2/text-to-audio"),
	("openrouter", "black-forest-labs/flux.2-pro"),
	("openrouter", "black-forest-labs/flux.2-flex"),
	("openrouter", "black-forest-labs/flux.2-max"),
	("openrouter", "black-forest-labs/flux.2-klein-4b"),
	("higgsfield", "higgsfield-ai/soul/v2/standard"),
	("higgsfield", "ideogram/v4.0"),
	("higgsfield", "recraft/v4.1/text-to-image"),
	("higgsfield", "bytedance/seedance-2.0/text-to-video"),
	("higgsfield", "minimax/h3/text-to-video"),
	("higgsfield", "kling-video/v3.0/std/text-to-video"),
	("higgsfield", "alibaba/wan-3.0/text-to-video"),
	("minimax", "image-01"),
	("minimax", "MiniMax-H3"),
	("minimax", "MiniMax-H3-Max"),
	("minimax", "MiniMax-H3-Max-Turbo"),
	("minimax", "MiniMax-H3-MG"),
	("minimax", "MiniMax-H3-NC"),
	("minimax", "MiniMax-H3-Lite"),
	("minimax", "MiniMax-H3-Highspeed"),
	("minimax", "MiniMax-H3-Image"),
	("minimax", "MiniMax-H3-Image-Highspeed"),
	("minimax", "image-01-live"),
	("minimax", "asr-1.0"),
	("minimax", "speech-02-hd"),
	("minimax", "speech-2.8-hd"),
	("minimax", "speech-2.8-turbo"),
];

/// Every routed lane carries a positive price for its default request, and a
/// request whose cost-moving fields cannot be read (a length the model picks,
/// an unknown tier, an `auto` size) is priced at least as high, never at zero.
/// fal, Higgsfield and OpenRouter bill by parameters, so each of their lanes
/// needs a per-request rule; MiniMax bills per model, from the flat table.
#[test]
fn every_routed_media_lane_has_a_positive_worst_case_price() {
	let unreadable = json!({
		"resolution": "unlisted-tier",
		"duration": "auto",
		"image_size": "auto",
		"size": "auto",
		"quality": "auto",
		"rendering_speed": "unlisted",
		"thinking_level": "unlisted"
	});
	for &(provider, model) in ROUTED_MEDIA_LANES {
		let own = get_reference_pricing(provider, model).map(|pricing| pricing.pattern);
		assert!(
			own.is_some_and(|pattern| pattern.eq_ignore_ascii_case(model)),
			"{provider}:{model} has no price of its own (matched {own:?})"
		);
		let default = job_cost(&price(provider, model, json!({})));
		let worst = job_cost(&price(provider, model, unreadable.clone()));
		assert!(
			default.is_finite() && default > 0.0,
			"{provider}:{model} default costs {default}"
		);
		assert!(
			worst.is_finite() && worst >= default,
			"{provider}:{model} worst case {worst} < default {default}"
		);
	}
}

/// fal tells how many units it billed; a routed lane without the price of one
/// would ignore that and bill the rule's guess.
#[test]
fn every_routed_fal_lane_prices_the_units_fal_bills() {
	for &(provider, model) in ROUTED_MEDIA_LANES {
		let unit_price = price(provider, model, json!({})).usd_per_billed_unit;
		if provider == "fal" {
			assert!(
				unit_price.is_some_and(|usd| usd.is_finite() && usd > 0.0),
				"fal:{model} has no price per billed unit"
			);
		} else {
			assert_eq!(unit_price, None, "{provider}:{model} reports no billed units");
		}
	}
}

/// A job submitted before these fields existed resumes at the rate it froze.
#[test]
fn a_rate_frozen_without_the_newer_fields_still_reads() {
	let frozen: CostEstimate =
		serde_json::from_value(json!({"unit": "video_seconds", "usd_per_unit": 0.5, "quantity": 5.0})).unwrap();
	assert_eq!(frozen, CostEstimate::new(UsageUnit::VideoSeconds, 0.5, Some(5.0)));
}

#[test]
fn an_amount_is_settled_then_measured_then_the_most_allowed() {
	let estimate = |quantity, max_quantity| CostEstimate {
		max_quantity,
		..CostEstimate::new(UsageUnit::VideoSeconds, 1.0, quantity)
	};
	for (quantity, max_quantity, measured, expected) in [
		(Some(5.0), None, Some(9.0), Some(5.0)),
		(None, Some(15.0), Some(14.0), Some(14.0)),
		(None, Some(15.0), Some(15.0), Some(15.0)),
		(None, Some(15.0), Some(16.0), Some(15.0)),
		(None, Some(15.0), None, Some(15.0)),
		(None, None, Some(9.0), Some(9.0)),
		(None, None, None, None),
	] {
		assert_eq!(
			estimate(quantity, max_quantity).billable_quantity(measured),
			expected,
			"{quantity:?} {max_quantity:?} {measured:?}"
		);
	}
}

/// The 2026-10-27 incident: a 1080p Seedance clip sent through provider options
/// is priced at 1080p, and a length the model picks is priced at the longest.
#[test]
fn seedance_prices_the_tier_and_duration_the_request_sets() {
	const SEEDANCE: &str = "bytedance/seedance-2.0/text-to-video";
	let default = price("fal", SEEDANCE, json!({"duration": "5"}));
	assert_eq!((default.unit, amount(&default)), (UsageUnit::VideoSeconds, set(5.0)));
	assert_usd(default.usd_per_unit, 0.3034);
	assert_usd(
		price("fal", SEEDANCE, json!({"duration": "8", "resolution": "1080p"})).usd_per_unit,
		0.682,
	);
	assert_eq!(
		amount(&price("fal", SEEDANCE, json!({}))),
		up_to(15.0),
		"fal's default is \"auto\""
	);
	for unreadable in [json!("auto"), json!("0"), json!(-5), json!(""), json!(true)] {
		let body = json!({"duration": unreadable});
		assert_eq!(amount(&price("fal", SEEDANCE, body.clone())), up_to(15.0), "{body}");
	}
	// fal's calculator: $0.708932 for 5 seconds at 480p, $0.5671456 on Fast.
	let short = json!({"duration": "5", "resolution": "480p"});
	assert_usd(job_cost(&price("fal", SEEDANCE, short.clone())), 0.708_932);
	assert_usd(
		job_cost(&price(
			"fal",
			"bytedance/seedance-2.0/fast/text-to-video",
			short.clone(),
		)),
		0.567_145_6,
	);
	assert_usd(
		job_cost(&price("fal", "bytedance/seedance-2.5/text-to-video", short)),
		1.036_551_8,
	);
	// 4k is ByteDance's token meter: (h * w * duration * 24) / 1024 at $0.008 per 1,000.
	let four_k = 3840.0 * 2160.0 * 24.0 / 1024.0 * 0.008 / 1000.0;
	assert_usd(
		price("fal", SEEDANCE, json!({"duration": "5", "resolution": "4k"})).usd_per_unit,
		four_k,
	);
	assert_usd(
		price("fal", SEEDANCE, json!({"duration": "5", "resolution": "8k"})).usd_per_unit,
		four_k,
	);
	let longest = price(
		"fal",
		"bytedance/seedance-2.5/text-to-video",
		json!({"resolution": "1080p"}),
	);
	assert_usd(longest.usd_per_unit, 1.164);
	assert_eq!(amount(&longest), up_to(30.0));
	// 4K costs more than 1080p, which was the dearest tier the table knew.
	assert_usd(
		price(
			"fal",
			"bytedance/seedance-2.5/text-to-video",
			json!({"resolution": "4k"}),
		)
		.usd_per_unit,
		194.4 * 0.0094,
	);
	// Higgsfield defaults to 5 s at 720p on the same meter.
	let higgsfield_default = price("higgsfield", SEEDANCE, json!({}));
	assert_eq!(amount(&higgsfield_default), set(5.0));
	assert_usd(higgsfield_default.usd_per_unit, 0.3034);
}

#[test]
fn video_rates_follow_audio_voice_and_resolution() {
	let kling = "fal-ai/kling-video/v3/standard/text-to-video";
	assert_usd(price("fal", kling, json!({})).usd_per_unit, 0.126);
	assert_usd(
		price("fal", kling, json!({"generate_audio": false})).usd_per_unit,
		0.084,
	);
	// A cloned voice on any element costs more, unless the sound is off.
	let voiced = |audio: bool| json!({"generate_audio": audio, "elements": [{}, {"voice_id": "v-1"}]});
	assert_usd(price("fal", kling, voiced(true)).usd_per_unit, 0.154);
	assert_usd(price("fal", kling, voiced(false)).usd_per_unit, 0.084);
	for silent in [json!([]), json!([{}]), json!([{"voice_id": null}]), json!("elements")] {
		assert_usd(price("fal", kling, json!({"elements": silent})).usd_per_unit, 0.126);
	}
	let shots = price(
		"fal",
		kling,
		json!({"multi_prompt": [{"prompt": "a", "duration": "5"}]}),
	);
	assert_eq!(amount(&shots), up_to(15.0));
	assert_eq!(
		price(
			"fal",
			"fal-ai/kling-video/v2/master/text-to-video",
			json!({"duration": "10"})
		)
		.quantity,
		Some(10.0)
	);
	assert_usd(price("fal", "minimax/h3/text-to-video", json!({})).usd_per_unit, 0.13);
	let max = price(
		"fal",
		"minimax/h3-max/text-to-video",
		json!({"duration": 5, "resolution": "1080P"}),
	);
	assert_usd(max.usd_per_unit, 0.16);
	assert_eq!(amount(&max), set(5.0));
	assert_usd(
		job_cost(&price("higgsfield", "alibaba/wan-3.0/text-to-video", json!({}))),
		1.0,
	);
	assert_eq!(
		amount(&price(
			"higgsfield",
			"alibaba/wan-3.0/text-to-video",
			json!({"duration": "auto"})
		)),
		up_to(30.0)
	);
}

/// fal's and OpenRouter's own worked examples, recomputed from the requested
/// size, and FLUX.2's 4 MP maximum when the size cannot be read.
#[test]
fn megapixel_images_round_up_the_requested_size() {
	// The default landscape_4_3 is 1024x768: one megapixel.
	assert_usd(price("fal", "fal-ai/flux-2-pro", json!({})).usd_per_unit, 0.03);
	let full_hd = json!({"image_size": {"width": 1920, "height": 1080}});
	assert_usd(price("fal", "fal-ai/flux-2-pro", full_hd.clone()).usd_per_unit, 0.045);
	assert_usd(price("fal", "fal-ai/flux-2-flex", full_hd).usd_per_unit, 0.10);
	assert_usd(
		price("fal", "fal-ai/flux-2-flex", json!({"image_size": "square"})).usd_per_unit,
		0.05,
	);
	assert_usd(
		price("fal", "fal-ai/flux-2-pro", json!({"image_size": "auto"})).usd_per_unit,
		0.03 + 3.0 * 0.015,
	);
	assert_usd(
		price(
			"openrouter",
			"black-forest-labs/flux.2-pro",
			json!({"size": "1920x1080"}),
		)
		.usd_per_unit,
		0.045,
	);
	assert_usd(
		price("openrouter", "black-forest-labs/flux.2-klein-4b", json!({})).usd_per_unit,
		0.014 + 3.0 * 0.001,
	);
	// Ideogram 4: "a 2048 x 2048 image will cost ... $0.10" in QUALITY mode.
	let quality = json!({
		"expansion_model": "None",
		"rendering_speed": "QUALITY",
		"image_size": {"width": 2048, "height": 2048}
	});
	assert_usd(price("fal", "ideogram/v4", quality).usd_per_unit, 0.10);
	// Prompt expansion is on by default and carries its fee.
	assert_usd(price("fal", "ideogram/v4", json!({})).usd_per_unit, 0.015 + 0.01);
	// FLUX 3 publishes one price per resolution.
	assert_usd(
		price("fal", "blackforestlabs/flux-3/text-to-image", json!({})).usd_per_unit,
		0.048,
	);
	assert_usd(
		price(
			"fal",
			"blackforestlabs/flux-3/text-to-image",
			json!({"resolution": "2k"}),
		)
		.usd_per_unit,
		0.10,
	);
	assert_usd(
		price(
			"fal",
			"blackforestlabs/flux-3/text-to-image",
			json!({"resolution": "8k"}),
		)
		.usd_per_unit,
		0.607,
	);
}

#[test]
fn tiered_images_add_their_published_surcharges() {
	let image = price("fal", "fal-ai/nano-banana-2", json!({}));
	assert_eq!((image.unit, image.quantity), (UsageUnit::Images, None));
	assert_usd(image.usd_per_unit, 0.08);
	let loaded = json!({"resolution": "4K", "enable_web_search": true, "thinking_level": "high"});
	assert_usd(price("fal", "fal-ai/nano-banana-2", loaded).usd_per_unit, 0.177);
	assert_usd(
		price("fal", "fal-ai/nano-banana-2", json!({"enable_image_search": true})).usd_per_unit,
		0.095,
	);
	assert_usd(
		price("fal", "fal-ai/nano-banana-pro", json!({"resolution": "4K"})).usd_per_unit,
		0.30,
	);
	assert_usd(
		price("fal", "google/nano-banana-2.1", json!({"thinking_level": "high"})).usd_per_unit,
		0.040 + 32_768.0 * 8.823 / 1_000_000.0,
	);
	assert_usd(
		price("fal", "fal-ai/gpt-image-2", json!({"prompt": "cat"})).usd_per_unit,
		0.145 + 3.0 * 5.0 / 1_000_000.0,
	);
	assert_usd(
		price(
			"fal",
			"fal-ai/gpt-image-2",
			json!({"quality": "low", "image_size": "square_hd"}),
		)
		.usd_per_unit,
		0.006,
	);
	// 576x1024 is not in the table: the square that covers it is 1024x1024.
	assert_usd(
		price("fal", "fal-ai/gpt-image-2", json!({"image_size": "portrait_16_9"})).usd_per_unit,
		0.211,
	);
	assert_usd(
		price(
			"higgsfield",
			"higgsfield-ai/soul/v2/standard",
			json!({"resolution": "1080p"}),
		)
		.usd_per_unit,
		0.0057,
	);
}

#[test]
fn audio_bills_started_minutes_and_the_billed_text() {
	let music = |body: Value| job_cost(&price("fal", "fal-ai/elevenlabs/music", body));
	assert_usd(music(json!({"music_length_ms": 30_000})), 0.60);
	assert_usd(music(json!({"music_length_ms": 61_000})), 1.20);
	// Without a length the model picks one: the schema's 600,000 ms maximum.
	assert_usd(music(json!({"prompt": "jazz"})), 6.00);
	let speech = price("fal", "fal-ai/minimax/speech-02-hd", json!({"text": "hello"}));
	assert_eq!(speech.quantity, Some(5.0));
	assert_usd(speech.usd_per_unit, 0.0001);
	// The 2.8 endpoints take and bill `prompt`.
	assert_eq!(
		price("fal", "fal-ai/minimax/speech-2.8-hd", json!({"prompt": "hello"})).quantity,
		Some(5.0)
	);
	assert_eq!(
		amount(&price("fal", "fal-ai/minimax/speech-2.8-hd", json!({}))),
		up_to(10_000.0)
	);
	for (body, seconds) in [
		(json!({"duration": 1.0}), 1.0),
		(json!({"duration": 2.5}), 3.0),
		(json!({"duration": 30.0}), 30.0),
		(json!({}), 8.0),
	] {
		for route in ["fal-ai/mmaudio-v2", "fal-ai/mmaudio-v2/text-to-audio"] {
			let cost = price("fal", route, body.clone());
			assert_eq!(cost.quantity, Some(seconds), "{route} {body}");
			assert_usd(cost.usd_per_unit, 0.001);
		}
	}
}

/// A route without a rule of its own falls to its family's row, or to nothing.
#[test]
fn sibling_routes_do_not_borrow_a_rule() {
	assert_eq!(
		get_reference_pricing("fal", "fal-ai/whisper").unwrap().pattern,
		"fal-ai"
	);
	assert!(get_reference_pricing("replicate", "black-forest-labs/flux.2-pro").is_none());
}

/// The new lanes at their documented defaults, read 2026-12-26.
#[test]
fn december_2026_lanes_cost_what_their_pages_say() {
	const PER_IMAGE: (Option<f64>, Option<f64>) = (None, None);
	for (model, body, per_unit, expected) in [
		("google/nano-banana-3", json!({}), 0.040, PER_IMAGE),
		("google/nano-banana-3", json!({"resolution": "8K"}), 0.401, PER_IMAGE),
		(
			"google/nano-banana-3",
			json!({"background": "transparent"}),
			0.080,
			PER_IMAGE,
		),
		("meta/muse-image-2", json!({}), 0.01, PER_IMAGE),
		("meta/muse-image-2/edit", json!({}), 0.01, PER_IMAGE),
		("blackforestlabs/flux-3.1/text-to-image", json!({}), 0.03, PER_IMAGE),
		(
			"blackforestlabs/flux-3.1/edit-image",
			json!({"resolution": "4k"}),
			0.28,
			PER_IMAGE,
		),
		("meta/muse-video-2/text-to-video", json!({}), 0.08, set(5.0)),
		(
			"blackforestlabs/flux-3.1/image-to-video",
			json!({"duration": 5}),
			0.12,
			set(5.0),
		),
		(
			"blackforestlabs/flux-3.1/text-to-video",
			json!({"resolution": "2160p"}),
			0.41,
			up_to(20.0),
		),
	] {
		let estimate = price("fal", model, body.clone());
		assert_usd(estimate.usd_per_unit, per_unit);
		assert_eq!(amount(&estimate), expected, "{model} {body}");
	}
}

/// "2K tier covers up to 4,194,304 pixels": both sides of that line, the size the
/// model picks, and an edit, whose size follows a source the request cannot show.
#[test]
fn ideogram_4_6_changes_price_above_2048_squared() {
	const MODEL: &str = "ideogram/v4.6";
	let size = |width: u64, height: u64| json!({"image_size": {"width": width, "height": height}});
	assert_usd(price("fal", MODEL, json!({})).usd_per_unit, 0.06);
	assert_usd(price("fal", MODEL, json!({"image_size": "auto"})).usd_per_unit, 0.06);
	assert_usd(
		price("fal", MODEL, json!({"image_size": "square_hd"})).usd_per_unit,
		0.06,
	);
	assert_usd(price("fal", MODEL, size(2048, 2048)).usd_per_unit, 0.06);
	assert_usd(price("fal", MODEL, size(2080, 2048)).usd_per_unit, 0.12);
	assert_usd(price("fal", MODEL, json!({"quality": "very_low"})).usd_per_unit, 0.008);
	let edit = json!({"image_url": "https://example.test/a.png"});
	assert_usd(price("fal", "ideogram/v4.6/edit", edit).usd_per_unit, 0.20);
}

/// A length left out is the endpoint's default; an explicit `null` lets the model
/// choose, which costs the longest clip.
#[test]
fn a_null_duration_is_priced_at_the_longest_clip() {
	for (model, default_secs) in [
		("alibaba/happy-wan/text-to-video", 5.0),
		("kling/v4.5-preview/text-to-video", 10.0),
	] {
		assert_eq!(amount(&price("fal", model, json!({}))), set(default_secs));
		assert_eq!(amount(&price("fal", model, json!({"duration": null}))), up_to(45.0));
		assert_eq!(amount(&price("fal", model, json!({"duration": 3}))), set(3.0));
	}
}

/// A size GPT Image's table does not list costs no more than the listed square
/// that covers it; past the largest square, the dearest listed size.
#[test]
fn an_unlisted_gpt_image_size_is_priced_as_the_square_that_covers_it() {
	const MODEL: &str = "openai/gpt-image-2.6/flare/text-to-image";
	let usd = |width: u64, height: u64| {
		price("fal", MODEL, json!({"image_size": {"width": width, "height": height}})).usd_per_unit
	};
	assert_usd(usd(768, 1360), 0.05268);
	assert_usd(usd(1024, 1024), 0.05268);
	assert_usd(usd(1040, 1024), 0.07533);
	assert_usd(usd(2880, 2880), 0.17790);
	assert_usd(usd(2896, 2880), 0.17790);
	let landscape = json!({"image_size": {"width": 1360, "height": 768}});
	assert_usd(price("fal", "openai/gpt-image-2", landscape).usd_per_unit, 0.211);
}

/// Seedance 2.6 has its own token rates on the meter 2.0 uses.
#[test]
fn seedance_2_6_bills_its_own_token_rates() {
	const MODEL: &str = "bytedance/seedance-2.6/text-to-video";
	const FLASH: &str = "bytedance/seedance-2.6/flash/text-to-video";
	assert_usd(price("fal", MODEL, json!({})).usd_per_unit, 0.3034 / 0.014 * 0.0234);
	assert_eq!(amount(&price("fal", MODEL, json!({}))), up_to(30.0));
	assert_usd(
		price("fal", MODEL, json!({"resolution": "4k"})).usd_per_unit,
		194.4 * 0.0104,
	);
	assert_usd(price("fal", FLASH, json!({})).usd_per_unit, 0.3034 / 0.014 * 0.0094);
}

/// An edit bills its input images too, on every model that meters them.
#[test]
fn an_edit_costs_at_least_as_much_as_a_generation() {
	let one = json!({"image_urls": ["https://example.test/a.png"]});
	let two = json!({"image_urls": ["https://example.test/a.png", "https://example.test/b.png"]});
	for model in [
		"fal-ai/flux-2-pro",
		"fal-ai/flux-2-flex",
		"fal-ai/flux-2-max",
		"fal-ai/flux-2/klein/4b",
		"google/nano-banana-2.1",
		"google/nano-banana-3",
		"openai/gpt-image-2",
	] {
		let edit = format!("{model}/edit");
		let generated = price("fal", model, json!({})).usd_per_unit;
		let edited = price("fal", &edit, one.clone()).usd_per_unit;
		assert!(edited > generated, "{edit}: {edited} <= {generated}");
		assert!(price("fal", &edit, two.clone()).usd_per_unit > edited, "{edit}");
	}
	// "including one input image", at the size the table lists.
	let listed = json!({"image_urls": ["https://example.test/a.png"], "image_size": "square_hd", "quality": "medium"});
	assert_usd(price("fal", "openai/gpt-image-2/edit", listed).usd_per_unit, 0.061);
}

/// GPT Image 2.6 at both ends of its quality scale, and what it cannot read.
#[test]
fn gpt_image_2_6_prices_size_and_quality() {
	for version in ["sunburst", "flare"] {
		let model = format!("openai/gpt-image-2.6/{version}/text-to-image");
		let usd = |body: Value| price("fal", &model, body).usd_per_unit;
		assert_usd(usd(json!({})), 0.03612);
		assert_usd(usd(json!({"quality": "low"})), 0.01689);
		assert_usd(usd(json!({"quality": "max"})), 0.14445);
		assert_usd(usd(json!({"quality": "auto"})), 0.14445);
		assert_usd(usd(json!({"image_size": "square_hd"})), 0.05268);
		// The model picks the size: the dearest one at that quality.
		assert_usd(usd(json!({"image_size": "auto"})), 0.17790);

		let edit = format!("openai/gpt-image-2.6/{version}/edit");
		let one = json!({"image_urls": ["https://example.test/a.png"], "image_size": "landscape_4_3"});
		assert_usd(price("fal", &edit, one).usd_per_unit, 0.03612 + 0.013);
	}
}
