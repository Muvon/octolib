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

//! What a fal job costs and how long its clip is, read from the units fal bills.
//! A caller charges its own customers by both, so nothing a request merely claims
//! may reach them.

use super::lifecycle_tests::{listing, openapi_document};
use super::*;
use crate::media::reference_pricing::reference_cost_estimate;
use crate::test_support::env::EnvGuard;
use crate::test_support::mock_http::MockHttp;
use reqwest::header::{HeaderMap, HeaderValue};

const SEEDANCE: &str = "bytedance/seedance-2.0/text-to-video";

fn list_price(model: &str, body: &Value) -> CostEstimate {
	reference_cost_estimate(PROVIDER, model, body.as_object(), None).unwrap_or_else(|| panic!("{model} has no price"))
}

fn usage(estimate: &CostEstimate, units: Option<f64>, outputs: Option<f64>) -> MediaUsage {
	queue_usage(&json!({}), units, Some(estimate), outputs, &mut Vec::new())
}

fn seconds(usage: &MediaUsage) -> Option<f64> {
	usage
		.line_items
		.iter()
		.find(|item| matches!(item.unit, UsageUnit::VideoSeconds | UsageUnit::AudioSeconds))
		.map(|item| item.quantity)
}

fn assert_usd(actual: Option<f64>, expected: f64, case: &str) {
	let actual = actual.unwrap_or_else(|| panic!("{case} has no cost"));
	assert!((actual - expected).abs() < 1e-6, "{case}: {actual} != {expected}");
}

/// Requests fal ran for us on 2026-12-28 and the units it returned for each. The
/// list price a rule works out on its own is the same money, at most rounded up,
/// so a unit priced at a promotion or at the wrong size fails here.
#[test]
fn the_units_fal_billed_cost_what_its_pages_say() {
	for (model, body, units, outputs, usd, length) in [
		(
			"fal-ai/nano-banana-2",
			json!({"resolution": "0.5K"}),
			0.75,
			Some(1.0),
			0.06,
			None,
		),
		(
			"fal-ai/flux-2/klein/4b",
			json!({"image_size": {"width": 1536, "height": 1536}}),
			2.25,
			Some(1.0),
			0.011_25,
			None,
		),
		(
			"openai/gpt-image-2.6/flare/text-to-image",
			json!({"quality": "low"}),
			0.017,
			Some(1.0),
			0.017,
			None,
		),
		(
			"meta/muse-image-2",
			json!({"num_images": 2}),
			2.0,
			Some(2.0),
			0.02,
			None,
		),
		(
			"bytedance/seedance-2.0/mini/text-to-video",
			json!({"resolution": "480p", "duration": "4"}),
			40.594,
			None,
			0.284_158,
			Some(4.0),
		),
		(
			"meta/muse-video-2/text-to-video",
			json!({"duration": 4}),
			4.0,
			None,
			0.32,
			Some(4.0),
		),
		(
			"minimax/h3-max/text-to-video",
			json!({"duration": 5, "resolution": "480P"}),
			5.0,
			None,
			0.25,
			Some(5.0),
		),
		(
			"fal-ai/minimax/speech-2.8-hd",
			json!({"prompt": "eighteen character"}),
			0.018,
			None,
			0.0018,
			None,
		),
		(
			"fal-ai/mmaudio-v2/text-to-audio",
			json!({"duration": 3}),
			3.0,
			None,
			0.003,
			Some(3.0),
		),
	] {
		let estimate = list_price(model, &body);
		let billed = usage(&estimate, Some(units), outputs);
		assert_usd(billed.estimated_cost, usd, model);
		assert_eq!(seconds(&billed), length, "{model}");
		assert_eq!(billed.metadata["billable_units"], json!(units), "{model}");
		assert_eq!(billed.provider_reported_cost, None, "fal reports units, not dollars");

		let ruled = usage(&estimate, None, outputs).estimated_cost.expect("a list price");
		assert!(
			(0.99..1.35).contains(&(ruled / usd)),
			"{model}: the rule says {ruled}, the billed units {usd}"
		);
	}
}

/// The request leaves the length open, so the bill is the only thing that tells it.
/// Token counts are fal's calculator's; the others are its per-second list prices.
#[test]
fn a_length_the_model_picked_is_read_back_from_the_units() {
	for (model, body, units, usd, length) in [
		(SEEDANCE, json!({}), 108.9, 1.5246, 5.0),
		(SEEDANCE, json!({"resolution": "480p"}), 50.638, 0.708_932, 5.0),
		(SEEDANCE, json!({"duration": "auto"}), 326.7, 4.5738, 15.0),
		(
			"bytedance/seedance-2.5/text-to-video",
			json!({}),
			653.4,
			13.982_76,
			30.0,
		),
		("blackforestlabs/flux-3.1/text-to-video", json!({}), 8.0, 0.96, 8.0),
		(
			"alibaba/happy-wan/text-to-video",
			json!({"duration": null}),
			80.0,
			4.0,
			20.0,
		),
		(
			"kling/v4.5-preview/text-to-video",
			json!({"duration": null}),
			30.0,
			7.38,
			30.0,
		),
		(
			"fal-ai/kling-video/v3/standard/text-to-video",
			json!({"multi_prompt": [{"prompt": "a", "duration": "3"}, {"prompt": "b", "duration": "4"}]}),
			6.3,
			0.882,
			7.0,
		),
		("fal-ai/elevenlabs/music", json!({}), 3.0, 1.80, 180.0),
	] {
		let case = format!("{model} {body}");
		let billed = usage(&list_price(model, &body), Some(units), None);
		assert_usd(billed.estimated_cost, usd, &case);
		assert_eq!(seconds(&billed), Some(length), "{case}");
	}
}

#[test]
fn a_length_the_request_set_is_kept_whatever_the_token_count() {
	let estimate = list_price(SEEDANCE, &json!({"duration": "5"}));
	for units in [None, Some(0.0), Some(108.9), Some(112.0)] {
		assert_eq!(seconds(&usage(&estimate, units, None)), Some(5.0), "{units:?}");
	}
}

/// Without a count the rule prices the request, at its longest when that is open.
#[test]
fn without_billed_units_the_list_price_applies() {
	let priced = |body: Value| usage(&list_price(SEEDANCE, &body), None, None);
	let set = priced(json!({"duration": "5"}));
	assert_usd(set.estimated_cost, 1.517, "5 seconds");
	assert_eq!(set.metadata, Value::Null);
	let open = priced(json!({}));
	assert_usd(open.estimated_cost, 15.0 * 0.3034, "auto");
	assert_eq!(seconds(&open), Some(15.0));

	let image = list_price("fal-ai/nano-banana-2", &json!({"resolution": "4K"}));
	assert_usd(usage(&image, None, Some(3.0)).estimated_cost, 0.48, "three 4K images");
}

#[test]
fn an_open_length_never_leaves_the_range_the_endpoint_allows() {
	let open = list_price(SEEDANCE, &json!({}));
	// Nothing billed says nothing about the length.
	let free = usage(&open, Some(0.0), None);
	assert_eq!((free.estimated_cost, seconds(&free)), (Some(0.0), Some(15.0)));
	assert_eq!(seconds(&usage(&open, Some(10_000.0), None)), Some(15.0));
}

/// A rate the caller supplied has no unit price, so fal's count cannot replace it.
#[test]
fn a_supplied_rate_wins_over_the_billed_units() {
	let supplied = CostEstimate::new(UsageUnit::Images, 0.25, None);
	let priced = usage(&supplied, Some(7.0), Some(2.0));
	assert_eq!(priced.estimated_cost, Some(0.5));
	assert_eq!(priced.metadata["billable_units"], json!(7.0));

	let metrics = json!({"metrics": {"inference_time": 3.0}});
	let kept = queue_usage(&metrics, Some(1.0), Some(&supplied), Some(1.0), &mut Vec::new());
	assert_eq!(kept.metadata, json!({"inference_time": 3.0, "billable_units": 1.0}));
}

#[test]
fn only_a_real_count_is_read_from_the_header() {
	assert_eq!(billable_units(&HeaderMap::new()), None);
	for (sent, expected) in [
		("0.75", Some(0.75)),
		(" 3.0 ", Some(3.0)),
		("0", Some(0.0)),
		("-0.1", None),
		("", None),
		("two", None),
		("NaN", None),
		("inf", None),
	] {
		let mut headers = HeaderMap::new();
		headers.insert(BILLABLE_UNITS_HEADER, HeaderValue::from_static(sent));
		assert_eq!(billable_units(&headers), expected, "{sent:?}");
	}
}

#[test]
fn speech_carries_the_length_fal_measured() {
	for (duration_ms, expected) in [
		(json!(1656), Some(1.656)),
		(json!(1), Some(0.001)),
		(json!(0), None),
		(json!(-1), None),
		(json!("1656"), None),
		(Value::Null, None),
	] {
		let finished = FinishedRequest {
			payload: json!({"audio": {"url": "https://v3.fal.media/files/a.mp3"}, "duration_ms": duration_ms}),
			billable_units: None,
		};
		let result = parse_speech_result(&finished, &json!({}), None, &mut Vec::new()).expect("speech");
		assert_eq!(result.artifact.duration_secs, expected, "{duration_ms}");
	}
}

/// fal's queue for one job: its catalog and schema, then submit, status and result.
struct Job {
	_env: EnvGuard,
	_mocks: [MockHttp; 3],
}

fn start_job(model: &str, category: &str, fields: Value, result: Value, units: Option<&str>) -> Job {
	let headers = units
		.map(|units| (BILLABLE_UNITS_HEADER.to_string(), units.to_string()))
		.into_iter()
		.collect();
	let queue = MockHttp::start_with_headers(
		vec![
			(200, r#"{"request_id":"req-1"}"#.to_string()),
			(200, r#"{"status":"COMPLETED"}"#.to_string()),
			(200, result.to_string()),
		],
		headers,
	);
	let catalog = MockHttp::start(vec![listing(model, category)]);
	let openapi = MockHttp::start(vec![(200, openapi_document(model, fields, json!({})))]);
	let env = EnvGuard::new()
		.set(API_BASE_ENV, queue.base_url())
		.set(MODELS_URL_ENV, catalog.base_url())
		.set(OPENAPI_URL_ENV, openapi.base_url())
		.set(API_KEY_ENV, "mock-key");
	Job {
		_env: env,
		_mocks: [queue, catalog, openapi],
	}
}

/// However a request states its length, the usage carries the one fal received.
#[tokio::test]
#[serial_test::serial]
async fn a_clip_is_as_long_as_the_request_fal_received() {
	const MODEL: &str = "fal-ai/kling-video/v2/master/text-to-video/billing";
	let native = json!({"input": {"duration": "10"}});
	// The portable length lands in another field, so the endpoint's default runs.
	let redirected = json!({"field_map": {"duration": "cfg_scale"}});
	for (portable, options, units, length, usd) in [
		(Some(10.0), json!({}), Some("10"), 10.0, 2.80),
		(None, native.clone(), Some("10"), 10.0, 2.80),
		(None, native, None, 10.0, 2.80),
		(Some(10.0), redirected, Some("5"), 5.0, 1.40),
		(None, json!({}), Some("5"), 5.0, 1.40),
	] {
		let case = format!("{portable:?} {options} {units:?}");
		let _job = start_job(
			MODEL,
			"text-to-video",
			json!({
				"prompt": {"type": "string"},
				"duration": {"type": "string", "enum": ["5", "10"]},
				"cfg_scale": {"type": "number"}
			}),
			json!({"video": {"url": "https://v3.fal.media/files/a.mp4"}}),
			units,
		);
		let provider = FalMediaProvider::new();
		let mut request = VideoGenerationRequest::new("a wave");
		request.model = MODEL.to_string();
		request.duration_secs = portable;
		request.provider_options.insert(PROVIDER.to_string(), options);
		let handle = provider
			.submit_video(request)
			.await
			.expect("queued")
			.handle
			.expect("handle");
		let result = provider
			.poll_video(&handle)
			.await
			.expect("polled")
			.result
			.expect("result");
		let usage = result.usage.expect("usage");
		assert_eq!(seconds(&usage), Some(length), "{case}");
		assert_usd(usage.estimated_cost, usd, &case);
	}
}

/// MiniMax speech takes no length. One the caller claims is dropped with a warning,
/// and the result carries the length of the audio itself.
#[tokio::test]
#[serial_test::serial]
async fn a_claimed_speech_length_does_not_replace_the_measured_one() {
	const MODEL: &str = "fal-ai/minimax/speech-2.8-hd/billing";
	let _job = start_job(
		MODEL,
		"text-to-speech",
		json!({"prompt": {"type": "string"}, "voice_setting": {"type": "object"}}),
		json!({"audio": {"url": "https://v3.fal.media/files/a.mp3"}, "duration_ms": 75_500}),
		Some("0.005"),
	);
	let provider = FalMediaProvider::new();
	let mut request = SpeechSynthesisRequest::new("hello", "default").with_model(MODEL);
	request.duration_secs = Some(1.0);
	request.request_options.unsupported_parameter_policy = UnsupportedParameterPolicy::WarnAndDrop;
	let handle = provider
		.submit_speech(request)
		.await
		.expect("queued")
		.handle
		.expect("handle");
	let result = provider
		.poll_speech(&handle)
		.await
		.expect("polled")
		.result
		.expect("result");
	assert_eq!(result.artifact.duration_secs, Some(75.5));
	let usage = result.usage.expect("usage");
	assert_eq!(seconds(&usage), None);
	assert_usd(usage.estimated_cost, 0.0005, "five characters");
}
