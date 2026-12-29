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

//! Behaviour tests for the fal queue adapter beyond the submit/poll/cancel
//! paths in `fal_http_tests.rs`: what every lane's descriptor promises, how a
//! completed job's payload is normalized, which stored failures become a failed
//! job instead of an error, and what the input upload refuses.

use super::*;
use crate::test_support::env::EnvGuard;
use crate::test_support::mock_http::MockHttp;
use std::time::Instant;

/// Every lane is one queue route, so each test keeps its own endpoint id: the
/// discovery cache is process-wide and keyed by model.
const IMAGE_MODEL: &str = "fal-ai/flux/lifecycle-image";
const VIDEO_MODEL: &str = "fal-ai/flux/lifecycle-video";
const FRAME_START_MODEL: &str = "fal-ai/flux/lifecycle-frame-start";
const FRAME_FALLBACK_MODEL: &str = "fal-ai/flux/lifecycle-frame-fallback";
const DURATION_ENUM_MODEL: &str = "fal-ai/flux/lifecycle-duration-enum";
const DURATION_MISSING_MODEL: &str = "fal-ai/flux/lifecycle-duration-missing";
const SPEECH_MODEL: &str = "fal-ai/flux/lifecycle-speech";
const TEXT_MODEL: &str = "fal-ai/flux/lifecycle-text";
/// Queue URLs address the owner/app pair, dropping deeper segments.
const APP: &str = "fal-ai/flux";

/// What a test keeps alive besides the queue mock it inspects: the environment
/// (restored when the test ends, pass or fail) and the discovery/storage mocks.
struct Scope {
	_env: EnvGuard,
	_catalog: Option<MockHttp>,
	_openapi: Option<MockHttp>,
	_storage: Option<MockHttp>,
}

pub(super) fn listing(model: &str, category: &str) -> (u16, String) {
	(
		200,
		json!({"models": [{"endpoint_id": model, "metadata": {"category": category}}]}).to_string(),
	)
}

/// A fal OpenAPI document whose request schema carries `properties`, plus any
/// component schemas those properties reference.
pub(super) fn openapi_document(model: &str, properties: Value, components: Value) -> String {
	let mut paths = serde_json::Map::new();
	paths.insert(
		format!("/{model}"),
		json!({
			"post": {
				"requestBody": {
					"content": {
						"application/json": {"schema": {"$ref": "#/components/schemas/Input"}}
					}
				}
			}
		}),
	);
	let mut schemas = serde_json::Map::new();
	schemas.insert("Input".to_string(), json!({"properties": properties}));
	if let Value::Object(extra) = components {
		for (name, schema) in extra {
			schemas.insert(name, schema);
		}
	}
	json!({
		"paths": Value::Object(paths),
		"components": {"schemas": Value::Object(schemas)}
	})
	.to_string()
}

/// Point the adapter at its own queue, catalog, OpenAPI and storage mocks so no
/// test can reach fal.
fn start(
	replies: Vec<(u16, String)>,
	catalog: (u16, String),
	openapi: Option<String>,
	storage: Option<Vec<(u16, String)>>,
) -> (MockHttp, Scope) {
	let queue = MockHttp::start(replies);
	let catalog_mock = MockHttp::start(vec![catalog]);
	let openapi_mock = MockHttp::start(vec![(200, openapi.unwrap_or_else(|| "{}".to_string()))]);
	let storage_mock = storage.map(MockHttp::start);
	let mut env = EnvGuard::new()
		.set(API_BASE_ENV, queue.base_url())
		.set(MODELS_URL_ENV, catalog_mock.base_url())
		.set(OPENAPI_URL_ENV, openapi_mock.base_url())
		.set(API_KEY_ENV, "mock-key");
	if let Some(storage_mock) = storage_mock.as_ref() {
		env = env.set(STORAGE_BASE_ENV, storage_mock.base_url());
	}
	(
		queue,
		Scope {
			_env: env,
			_catalog: Some(catalog_mock),
			_openapi: Some(openapi_mock),
			_storage: storage_mock,
		},
	)
}

/// Polling and cancelling only use the queue routes (`queue_status`,
/// `fetch_result`, `cancel_request` read the API base and the key, nothing
/// else), so those tests run one listener. The catalog and OpenAPI variables
/// point at the queue mock, which keeps an unexpected discovery call local and
/// visible in `requests()` instead of reaching fal, and the run holds one
/// socket instead of three.
fn start_queue(replies: Vec<(u16, String)>) -> (MockHttp, Scope) {
	let queue = MockHttp::start(replies);
	let env = EnvGuard::new()
		.set(API_BASE_ENV, queue.base_url())
		.set(MODELS_URL_ENV, queue.base_url())
		.set(OPENAPI_URL_ENV, queue.base_url())
		.set(API_KEY_ENV, "mock-key");
	(
		queue,
		Scope {
			_env: env,
			_catalog: None,
			_openapi: None,
			_storage: None,
		},
	)
}

fn request_body(mock: &MockHttp, index: usize) -> Value {
	serde_json::from_str(&mock.requests()[index].body).expect("request json")
}

fn fal_options(value: Value) -> ProviderOptions {
	let mut options = ProviderOptions::new();
	options.insert(PROVIDER.to_string(), value);
	options
}

fn image_handle(model: &str) -> JobHandle {
	JobHandle {
		provider: PROVIDER.to_string(),
		model: model.to_string(),
		task: MediaTask::TextToImage,
		remote_id: "req-1".to_string(),
		cost_estimate: None,
		warnings: Vec::new(),
		expected_outputs: None,
	}
}

fn video_handle(model: &str, task: MediaTask) -> JobHandle {
	JobHandle {
		provider: PROVIDER.to_string(),
		model: model.to_string(),
		task,
		remote_id: "req-1".to_string(),
		cost_estimate: None,
		warnings: Vec::new(),
		expected_outputs: None,
	}
}

// ------------------------------------------------------------- descriptors

#[test]
fn every_lane_promises_the_same_persistent_resumable_queue_job() {
	let provider = FalMediaProvider::new();

	let image = ImageGenerationProvider::capabilities(&provider, IMAGE_MODEL);
	assert_eq!(image.provider, PROVIDER);
	assert_eq!(image.model, IMAGE_MODEL);
	assert_eq!(image.tasks, vec![MediaTask::TextToImage]);
	assert_eq!(image.input_modalities, vec![Modality::Text, Modality::Image]);
	assert_eq!(image.output_modalities, vec![Modality::Image]);
	assert_eq!(image.execution.immediate, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.persistent_jobs, CapabilitySupport::Supported);
	assert_eq!(image.execution.polling, CapabilitySupport::Supported);
	assert_eq!(image.execution.cancellation, CapabilitySupport::Supported);
	assert_eq!(image.execution.webhooks, CapabilitySupport::Supported);
	assert_eq!(image.execution.binary_streaming, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.resumable, CapabilitySupport::Supported);
	assert_eq!(image.parameters.count, CapabilitySupport::Unknown);
	assert_eq!(image.parameters.mask, CapabilitySupport::Unknown);
	assert_eq!(image.provider_options_schema, Some(fal_options_schema()));

	let video = VideoGenerationProvider::capabilities(&provider, VIDEO_MODEL);
	assert_eq!(video.tasks, vec![MediaTask::TextToVideo]);
	assert_eq!(
		video.input_modalities,
		vec![Modality::Text, Modality::Image, Modality::Video]
	);
	assert_eq!(video.output_modalities, vec![Modality::Video, Modality::Audio]);

	let speech = SpeechSynthesisProvider::capabilities(&provider, SPEECH_MODEL);
	assert_eq!(speech.tasks, vec![MediaTask::TextToSpeech]);
	assert_eq!(speech.input_modalities, vec![Modality::Text]);
	assert_eq!(speech.output_modalities, vec![Modality::Audio]);

	let transcription = TranscriptionProvider::capabilities(&provider, TEXT_MODEL);
	assert_eq!(transcription.tasks, vec![MediaTask::SpeechToText]);
	assert_eq!(transcription.input_modalities, vec![Modality::Audio]);
	assert_eq!(transcription.output_modalities, vec![Modality::Text]);
}

#[test]
fn a_task_fal_does_not_route_promises_no_modalities() {
	let provider = FalMediaProvider::new();

	let descriptor = provider.descriptor(IMAGE_MODEL, MediaTask::SpeechTranslation);

	assert!(descriptor.input_modalities.is_empty());
	assert!(descriptor.output_modalities.is_empty());
}

#[test]
fn every_lane_names_fal_and_accepts_only_endpoint_paths() {
	let provider = FalMediaProvider::new();

	assert_eq!(ImageGenerationProvider::name(&provider), PROVIDER);
	assert_eq!(VideoGenerationProvider::name(&provider), PROVIDER);
	assert_eq!(SpeechSynthesisProvider::name(&provider), PROVIDER);
	assert_eq!(TranscriptionProvider::name(&provider), PROVIDER);

	assert!(ImageGenerationProvider::supports_model(&provider, "fal-ai/flux/dev"));
	assert!(VideoGenerationProvider::supports_model(&provider, "fal-ai/flux/dev"));
	assert!(SpeechSynthesisProvider::supports_model(&provider, "fal-ai/flux/dev"));
	assert!(TranscriptionProvider::supports_model(&provider, "fal-ai/flux/dev"));

	assert!(!ImageGenerationProvider::supports_model(&provider, "flux"));
	assert!(!VideoGenerationProvider::supports_model(&provider, "fal-ai/flux/.."));
	assert!(!SpeechSynthesisProvider::supports_model(&provider, "fal-ai//flux"));
	assert!(!TranscriptionProvider::supports_model(&provider, "fal-ai/flux/de v"));
}

// ------------------------------------------------------------ pure helpers

#[test]
fn a_blank_prompt_is_refused_before_anything_is_queued() {
	let error = validate_nonempty(IMAGE_MODEL, "   ").expect_err("blank prompt");

	assert!(matches!(error, MediaError::InvalidRequest(message) if message == "prompt/text must not be empty"));
}

#[test]
fn every_video_mode_that_needs_an_input_is_refused_without_it() {
	let mut request = VideoGenerationRequest::new("a wave");
	request.model = VIDEO_MODEL.to_string();

	request.mode = VideoGenerationMode::ImageToVideo;
	let error = validate_video_mode(&request).expect_err("no first frame");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message == "image-to-video requires first_frame"));

	request.mode = VideoGenerationMode::ReferenceToVideo;
	let error = validate_video_mode(&request).expect_err("no reference images");
	assert!(
		matches!(error, MediaError::InvalidRequest(message) if message == "reference-to-video requires reference_images")
	);

	request.mode = VideoGenerationMode::Extend;
	let error = validate_video_mode(&request).expect_err("no source video");
	assert!(
		matches!(error, MediaError::InvalidRequest(message) if message == "video extension/edit requires source_video")
	);

	request.mode = VideoGenerationMode::Edit;
	let error = validate_video_mode(&request).expect_err("no source video");
	assert!(
		matches!(error, MediaError::InvalidRequest(message) if message == "video extension/edit requires source_video")
	);

	request.mode = VideoGenerationMode::TextToVideo;
	assert!(validate_video_mode(&request).is_ok());
}

#[test]
fn each_mode_maps_to_the_task_that_names_it() {
	assert_eq!(
		task_for_image_mode(ImageGenerationMode::Generate),
		MediaTask::TextToImage
	);
	assert_eq!(task_for_image_mode(ImageGenerationMode::Edit), MediaTask::ImageEdit);
	assert_eq!(task_for_image_mode(ImageGenerationMode::Inpaint), MediaTask::Inpainting);
	assert_eq!(
		task_for_image_mode(ImageGenerationMode::Variation),
		MediaTask::ImageVariation
	);

	assert_eq!(
		task_for_video_mode(VideoGenerationMode::TextToVideo),
		MediaTask::TextToVideo
	);
	assert_eq!(
		task_for_video_mode(VideoGenerationMode::ImageToVideo),
		MediaTask::ImageToVideo
	);
	assert_eq!(
		task_for_video_mode(VideoGenerationMode::ReferenceToVideo),
		MediaTask::ReferenceToVideo
	);
	assert_eq!(task_for_video_mode(VideoGenerationMode::Extend), MediaTask::VideoExtend);
	assert_eq!(task_for_video_mode(VideoGenerationMode::Edit), MediaTask::VideoEdit);
}

#[test]
fn an_unknown_extension_falls_back_to_the_requested_kind() {
	assert_eq!(default_media_type(MediaKind::Image), "image/*");
	assert_eq!(default_media_type(MediaKind::Video), "video/*");
	assert_eq!(default_media_type(MediaKind::Audio), "audio/*");
}

#[test]
fn fal_options_are_validated_before_a_request_is_built() {
	let http_webhook = FalMediaOptions {
		webhook: Some("http://hooks.example.test/fal".to_string()),
		..Default::default()
	};
	let error = validate_fal_options(&http_webhook).expect_err("plain http webhook");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message.contains("fal webhook")));

	let mut empty_field = FalMediaOptions::default();
	empty_field.field_map.insert("prompt".to_string(), String::new());
	let error = validate_fal_options(&empty_field).expect_err("empty field name");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message == "fal field_map target names must not be empty"
	));

	let negative_rate = FalMediaOptions {
		cost_estimate: Some(CostEstimate::new(UsageUnit::Images, -1.0, None)),
		..Default::default()
	};
	let error = validate_fal_options(&negative_rate).expect_err("negative rate");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message == "cost_estimate.usd_per_unit must be finite and non-negative"
	));

	let negative_quantity = FalMediaOptions {
		cost_estimate: Some(CostEstimate::new(UsageUnit::Images, 1.0, Some(f64::NAN))),
		..Default::default()
	};
	let error = validate_fal_options(&negative_quantity).expect_err("nan quantity");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message == "cost_estimate.quantity must be finite and non-negative"
	));

	for (field, estimate) in [
		(
			"max_quantity",
			CostEstimate {
				max_quantity: Some(-1.0),
				..CostEstimate::new(UsageUnit::VideoSeconds, 1.0, None)
			},
		),
		(
			"usd_per_billed_unit",
			CostEstimate {
				usd_per_billed_unit: Some(f64::INFINITY),
				..CostEstimate::new(UsageUnit::VideoSeconds, 1.0, None)
			},
		),
	] {
		let options = FalMediaOptions {
			cost_estimate: Some(estimate),
			..Default::default()
		};
		let error = validate_fal_options(&options).expect_err(field);
		assert!(matches!(error, MediaError::InvalidRequest(message) if message.contains(field)));
	}

	let valid = FalMediaOptions {
		webhook: Some("https://hooks.example.test/fal".to_string()),
		cost_estimate: Some(CostEstimate::new(UsageUnit::Images, 0.0, Some(0.0))),
		..Default::default()
	};
	assert!(validate_fal_options(&valid).is_ok());
}

#[test]
fn a_duration_is_shaped_like_the_endpoint_schema_declares_it() {
	let string_schema = json!({"anyOf": [{"type": "string"}, {"type": "null"}]});
	assert_eq!(
		duration_for_schema(VIDEO_MODEL, &string_schema, 5.0).expect("string"),
		Some(json!("5"))
	);
	assert_eq!(
		duration_for_schema(VIDEO_MODEL, &string_schema, 5.5).expect("string"),
		Some(json!("5.5"))
	);

	let null_only = json!({"anyOf": [{"type": "null"}]});
	assert_eq!(
		duration_for_schema(VIDEO_MODEL, &null_only, 5.0).expect("no usable branch"),
		None
	);

	let missing = json!({"type": "object"});
	assert_eq!(
		duration_for_schema(VIDEO_MODEL, &missing, 5.0).expect("no duration field"),
		None
	);
}

#[test]
fn an_images_rate_is_multiplied_by_the_normalized_output_count() {
	let mut warnings = Vec::new();
	let estimate = CostEstimate::new(UsageUnit::Images, 0.25, None);

	let usage = queue_usage(
		&json!({"metrics": {"inference_time": 3.0}}),
		None,
		Some(&estimate),
		Some(2.0),
		&mut warnings,
	);

	assert_eq!(usage.estimated_cost, Some(0.5));
	assert_eq!(usage.provider_reported_cost, None);
	assert!(warnings.is_empty(), "a priced usage must not warn: {warnings:?}");
	assert_eq!(usage.line_items.len(), 2);
	assert_eq!(usage.line_items[0].unit, UsageUnit::ComputeSeconds);
	assert_eq!(usage.line_items[0].quantity, 3.0);
	assert_eq!(usage.line_items[1].unit, UsageUnit::Images);
	assert_eq!(usage.line_items[1].quantity, 2.0);
}

#[test]
fn a_compute_seconds_rate_is_multiplied_by_the_reported_inference_time() {
	let mut warnings = Vec::new();
	let estimate = CostEstimate::new(UsageUnit::ComputeSeconds, 0.01, None);

	let usage = queue_usage(
		&json!({"metrics": {"inference_time": 10.0}}),
		None,
		Some(&estimate),
		None,
		&mut warnings,
	);

	assert_eq!(usage.estimated_cost, Some(0.1));
	assert!(warnings.is_empty());
}

#[test]
fn a_usage_without_a_rate_says_the_cost_is_unavailable() {
	let mut warnings = Vec::new();

	let usage = queue_usage(&json!({}), None, None, None, &mut warnings);

	assert_eq!(usage.estimated_cost, None);
	assert!(usage.line_items.is_empty());
	assert!(warnings
		.iter()
		.any(|warning| warning.code == WarningCode::CostUnavailable));
}

#[test]
fn inline_and_oversized_media_never_reach_provider_metadata() {
	let payload = json!({
		"image": "data:image/png;base64,aGVsbG8=",
		"caption": "x".repeat(16 * 1024 + 1),
		"nested": [{"small": "kept"}],
		"count": 2
	});

	let sanitized = sanitize_media_value(&payload);

	assert_eq!(sanitized["image"]["inline_media_omitted"], json!(true));
	assert_eq!(sanitized["image"]["encoding"], json!("data:image/png;base64"));
	assert_eq!(sanitized["image"]["encoded_bytes"], json!(30));
	assert_eq!(sanitized["caption"]["large_string_omitted"], json!(true));
	assert_eq!(sanitized["caption"]["bytes"], json!(16 * 1024 + 1));
	assert_eq!(sanitized["nested"][0]["small"], json!("kept"));
	assert_eq!(sanitized["count"], json!(2));
}

#[test]
fn a_failure_message_prefers_the_detail_field_and_keeps_the_body_bounded() {
	assert_eq!(failure_message(br#"{"detail":"nsfw content"}"#), "nsfw content");
	assert_eq!(failure_message(br#"{"error":"boom"}"#), r#"{"error":"boom"}"#);
	assert_eq!(failure_message(b"plain text failure"), "plain text failure");

	let oversized = format!("{{\"detail\":\"{}\"}}", "x".repeat(32 * 1024));
	let message = failure_message(oversized.as_bytes());
	assert!(
		message.len() <= 16 * 1024 + 64,
		"a failure message must stay bounded, got {} bytes",
		message.len()
	);
}

#[test]
fn an_idempotency_key_fal_does_not_document_is_reported_as_dropped() {
	let mut options = RequestOptions {
		idempotency_key: Some("key-1".to_string()),
		..RequestOptions::default()
	};

	assert!(
		request_warnings(&options).is_empty(),
		"the default policy refuses the key elsewhere"
	);

	options.unsupported_parameter_policy = UnsupportedParameterPolicy::WarnAndDrop;
	let warnings = request_warnings(&options);

	assert_eq!(warnings.len(), 1);
	assert_eq!(warnings[0].code, WarningCode::UnsupportedParameterDropped);
	assert_eq!(
		warnings[0].parameter.as_deref(),
		Some("request_options.idempotency_key")
	);
}

#[test]
fn a_video_request_keeps_its_audio_track_but_not_an_unrelated_image() {
	let payload = json!({
		"video": {"url": "https://v3.fal.media/files/a.mp4"},
		"audio": {"url": "https://v3.fal.media/files/a.mp3"},
		"thumbnail": {"url": "https://v3.fal.media/files/a.png"}
	});

	let artifacts = collect_artifacts(&payload, MediaKind::Video).expect("artifacts");

	let urls: Vec<&str> = artifacts
		.iter()
		.filter_map(|artifact| match &artifact.source {
			ArtifactSource::Url(url) => Some(url.as_str()),
			_ => None,
		})
		.collect();
	assert_eq!(
		urls,
		vec!["https://v3.fal.media/files/a.mp3", "https://v3.fal.media/files/a.mp4"]
	);
	assert!(artifacts.iter().all(|artifact| artifact.kind != MediaKind::Image));
}

#[test]
fn an_inline_artifact_carries_its_decoded_bytes_and_size() {
	let payload = json!({"images": [{"url": "data:image/png;base64,aGVsbG8="}]});

	let artifacts = collect_artifacts(&payload, MediaKind::Image).expect("artifacts");

	assert_eq!(artifacts.len(), 1);
	assert_eq!(artifacts[0].media_type, "image/png");
	assert_eq!(artifacts[0].size_bytes, Some(5));
	assert!(matches!(&artifacts[0].source, ArtifactSource::Inline(bytes) if bytes == b"hello"));
}

#[test]
fn an_artifact_url_without_a_known_extension_keeps_the_requested_kind() {
	let payload = json!({"images": [{"url": "https://v3.fal.media/files/opaque"}]});

	let artifacts = collect_artifacts(&payload, MediaKind::Image).expect("artifacts");

	assert_eq!(artifacts.len(), 1);
	assert_eq!(artifacts[0].kind, MediaKind::Image);
	assert_eq!(artifacts[0].media_type, "image/*");
}

// Serial: the discovery cache is process-wide, so a `cache_discovery` from
// another fal test running alongside this one evicts a second entry below and
// fails the assertion inside the guard, which poisons the lock for every later
// test that reads it.
#[test]
#[serial_test::serial]
fn the_discovery_cache_evicts_its_oldest_entry_when_it_is_full() {
	const PREFIX: &str = "lifecycle-eviction:";
	// Older than anything another test just stored, but still inside the TTL, so
	// the production eviction picks one of ours.
	let stored_at = Instant::now() - (DISCOVERY_CACHE_TTL - std::time::Duration::from_secs(1));
	{
		let mut cache = DISCOVERY_CACHE.write().expect("cache lock");
		for index in 0..DISCOVERY_CACHE_CAPACITY {
			cache.insert(
				format!("{PREFIX}{index}"),
				CachedDiscovery {
					stored_at,
					value: json!(index),
				},
			);
		}
	}
	let ours = |cache: &HashMap<String, CachedDiscovery>| cache.keys().filter(|key| key.starts_with(PREFIX)).count();

	cache_discovery(format!("{PREFIX}newest"), json!("newest"));

	{
		let cache = DISCOVERY_CACHE.read().expect("cache lock");
		assert_eq!(
			ours(&cache),
			DISCOVERY_CACHE_CAPACITY,
			"one entry must have been evicted"
		);
		assert!(cache.contains_key(&format!("{PREFIX}newest")));
	}
	// Read again on its own: a second read lock taken inside the guard above can
	// deadlock against a writer waiting in another test.
	assert_eq!(cached_discovery(&format!("{PREFIX}newest")), Some(json!("newest")));
}

// -------------------------------------------------------------- queue wire

#[tokio::test]
#[serial_test::serial]
async fn a_queue_submission_without_a_request_id_is_an_invalid_response() {
	let (queue, _scope) = start(
		vec![(200, "{}".to_string())],
		listing(IMAGE_MODEL, "text-to-image"),
		None,
		None,
	);
	let provider = FalMediaProvider::new();

	let error = provider
		.submit_image(ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL))
		.await
		.expect_err("no request id");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref provider, ref message }
			if provider == PROVIDER && message == "queue submission returned no request_id"
	));
	assert_eq!(queue.requests().len(), 1, "the submission itself was sent");
}

#[tokio::test]
#[serial_test::serial]
async fn a_webhook_is_sent_as_a_query_parameter_not_a_body_field() {
	let (queue, _scope) = start(
		vec![(200, r#"{"request_id":"req-1"}"#.to_string())],
		listing(IMAGE_MODEL, "text-to-image"),
		None,
		None,
	);
	let provider = FalMediaProvider::new();
	let mut request = ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL);
	request.provider_options = fal_options(json!({"webhook": "https://hooks.example.test/fal"}));

	provider.submit_image(request).await.expect("queued");

	let requests = queue.requests();
	assert!(
		requests[0]
			.path
			.contains("fal_webhook=https%3A%2F%2Fhooks.example.test%2Ffal"),
		"webhook query missing: {}",
		requests[0].path
	);
	let body = request_body(&queue, 0);
	assert!(body.get("webhook").is_none());
}

#[tokio::test]
#[serial_test::serial]
async fn dimensions_are_sent_as_image_size_and_an_aspect_ratio_as_its_string() {
	let (queue, _scope) = start(
		vec![
			(200, r#"{"request_id":"req-1"}"#.to_string()),
			(200, r#"{"request_id":"req-2"}"#.to_string()),
		],
		listing(IMAGE_MODEL, "text-to-image"),
		Some(openapi_document(
			IMAGE_MODEL,
			json!({"aspect_ratio": {"type": "string"}}),
			json!({}),
		)),
		None,
	);
	let provider = FalMediaProvider::new();

	let mut sized = ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL);
	sized.geometry = Some(OutputGeometry::Dimensions {
		width: 1024,
		height: 768,
	});
	provider.submit_image(sized).await.expect("queued");

	let mut ratio = ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL);
	ratio.geometry = Some(OutputGeometry::AspectRatio { width: 16, height: 9 });
	provider.submit_image(ratio).await.expect("queued");

	assert_eq!(
		request_body(&queue, 0)["image_size"],
		json!({"width": 1024, "height": 768})
	);
	assert_eq!(request_body(&queue, 1)["aspect_ratio"], json!("16:9"));
	assert!(request_body(&queue, 1).get("image_size").is_none());
}

/// fal ignores a field an endpoint does not have, so a ratio sent to one that
/// sizes its output in pixels has to arrive as pixels.
#[tokio::test]
#[serial_test::serial]
async fn an_aspect_ratio_becomes_pixels_where_the_endpoint_takes_only_image_size() {
	const MODEL: &str = "fal-test/pixels-only";
	for (ratio, pixels) in [
		((1, 1), (1024, 1024)),
		((9, 16), (768, 1360)),
		((16, 9), (1360, 768)),
		((3, 2), (1248, 832)),
	] {
		let (queue, _scope) = start(
			vec![(200, r#"{"request_id":"req-1"}"#.to_string())],
			listing(MODEL, "text-to-image"),
			Some(openapi_document(
				MODEL,
				json!({"image_size": {"type": "string"}}),
				json!({}),
			)),
			None,
		);
		let mut request = ImageGenerationRequest::new("a poster").with_model(MODEL);
		request.geometry = Some(OutputGeometry::AspectRatio {
			width: ratio.0,
			height: ratio.1,
		});
		FalMediaProvider::new().submit_image(request).await.expect("queued");

		let body = request_body(&queue, 0);
		assert_eq!(body["image_size"], json!({"width": pixels.0, "height": pixels.1}));
		assert!(body.get("aspect_ratio").is_none());
	}
}

/// An endpoint with no field for the shape: refused before anything is billed, or
/// dropped with a warning when the caller asked for that.
#[tokio::test]
#[serial_test::serial]
async fn an_aspect_ratio_with_no_field_to_go_in_follows_the_unsupported_policy() {
	const MODEL: &str = "fal-test/no-shape";
	let (queue, _scope) = start(
		vec![(200, r#"{"request_id":"req-1"}"#.to_string())],
		listing(MODEL, "text-to-image"),
		Some(openapi_document(
			MODEL,
			json!({"prompt": {"type": "string"}}),
			json!({}),
		)),
		None,
	);
	let provider = FalMediaProvider::new();
	let mut request = ImageGenerationRequest::new("a castle").with_model(MODEL);
	request.geometry = Some(OutputGeometry::AspectRatio { width: 16, height: 9 });

	let error = provider.submit_image(request.clone()).await.expect_err("no field");
	assert!(matches!(error, MediaError::UnsupportedParameter { ref parameter, .. } if parameter == "aspect_ratio"));
	assert!(queue.requests().is_empty(), "nothing was submitted");

	request.request_options.unsupported_parameter_policy = UnsupportedParameterPolicy::WarnAndDrop;
	let operation = provider.submit_image(request).await.expect("queued");
	assert!(operation
		.handle
		.expect("a queued job has a handle")
		.warnings
		.iter()
		.any(|warning| warning.parameter.as_deref() == Some("aspect_ratio")));
	assert!(request_body(&queue, 0).get("aspect_ratio").is_none());
}

#[tokio::test]
#[serial_test::serial]
async fn a_completed_image_job_with_fewer_artifacts_than_requested_warns_about_it() {
	let (queue, _scope) = start(
		vec![
			(200, r#"{"request_id":"req-1"}"#.to_string()),
			(200, r#"{"status":"COMPLETED"}"#.to_string()),
			(
				200,
				r#"{"images":[{"url":"https://v3.fal.media/files/a.png"}]}"#.to_string(),
			),
		],
		listing(IMAGE_MODEL, "text-to-image"),
		None,
		None,
	);
	let provider = FalMediaProvider::new();
	let mut request = ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL);
	request.count = Some(2);
	let handle = provider
		.submit_image(request)
		.await
		.expect("queued")
		.handle
		.expect("handle");
	assert_eq!(handle.expected_outputs, Some(2));

	let operation = provider.poll_image(&handle).await.expect("polled");

	assert_eq!(operation.status, OperationStatus::Succeeded);
	let result = operation.result.expect("result");
	assert_eq!(result.artifacts.len(), 1);
	let partial = result
		.warnings
		.iter()
		.find(|warning| warning.code == WarningCode::PartialOutput)
		.expect("partial output warning");
	assert_eq!(partial.parameter.as_deref(), Some("count"));
	assert_eq!(partial.provider_metadata, json!({"expected": 2, "actual": 1}));
	assert_eq!(queue.requests()[2].path, format!("/{APP}/requests/req-1"));
}

#[tokio::test]
#[serial_test::serial]
async fn a_completed_job_without_a_readable_artifact_is_a_failed_job_not_an_error() {
	let (_queue, _scope) = start_queue(vec![
		(200, r#"{"status":"COMPLETED"}"#.to_string()),
		(200, r#"{"images":[]}"#.to_string()),
	]);
	let provider = FalMediaProvider::new();

	let operation = provider
		.poll_image(&image_handle(IMAGE_MODEL))
		.await
		.expect("a finished job always resolves");

	assert_eq!(operation.status, OperationStatus::Failed);
	let failure = operation.error.expect("failure");
	assert_eq!(failure.category, FailureCategory::InvalidResponse);
	assert_eq!(failure.request_id.as_deref(), Some("req-1"));
	assert!(failure.provider_metadata.get("raw_output").is_some());
}

#[tokio::test]
#[serial_test::serial]
async fn a_stored_generation_error_becomes_a_failed_job_with_its_own_category() {
	let (_queue, _scope) = start_queue(vec![
		(200, r#"{"status":"COMPLETED"}"#.to_string()),
		(422, r#"{"detail":"nsfw content"}"#.to_string()),
	]);
	let provider = FalMediaProvider::new();

	let operation = provider.poll_image(&image_handle(IMAGE_MODEL)).await.expect("polled");

	assert_eq!(operation.status, OperationStatus::Failed);
	let failure = operation.error.expect("failure");
	assert_eq!(failure.category, FailureCategory::InvalidInput);
	assert_eq!(failure.message, "nsfw content");
	assert_eq!(failure.http_status, Some(422));
	assert_eq!(failure.request_id.as_deref(), Some("req-1"));
}

#[tokio::test]
#[serial_test::serial]
async fn a_stored_remote_error_becomes_a_remote_job_failure() {
	let (_queue, _scope) = start_queue(vec![
		(200, r#"{"status":"COMPLETED"}"#.to_string()),
		(400, r#"{"error":"model crashed"}"#.to_string()),
	]);
	let provider = FalMediaProvider::new();

	let operation = provider.poll_image(&image_handle(IMAGE_MODEL)).await.expect("polled");

	let failure = operation.error.expect("failure");
	assert_eq!(failure.category, FailureCategory::RemoteJob);
	assert_eq!(failure.message, r#"{"error":"model crashed"}"#);
	assert_eq!(failure.http_status, Some(400));
}

#[tokio::test]
#[serial_test::serial]
async fn an_account_error_while_fetching_a_result_is_an_error_not_a_failed_job() {
	let (_queue, _scope) = start_queue(vec![
		(200, r#"{"status":"COMPLETED"}"#.to_string()),
		(403, r#"{"detail":"forbidden"}"#.to_string()),
	]);
	let provider = FalMediaProvider::new();

	let error = provider
		.poll_image(&image_handle(IMAGE_MODEL))
		.await
		.expect_err("account errors propagate");

	assert!(
		format!("{error}").contains("permission denied by provider fal"),
		"unexpected error: {error}"
	);
}

#[tokio::test]
#[serial_test::serial]
async fn a_cancelled_queue_request_reports_cancellation_and_keeps_its_handle() {
	let (queue, _scope) = start_queue(vec![(200, r#"{"status":"CANCELLED"}"#.to_string())]);
	let provider = FalMediaProvider::new();
	let handle = video_handle(VIDEO_MODEL, MediaTask::TextToVideo);

	let operation = provider.poll_video(&handle).await.expect("polled");

	assert_eq!(operation.status, OperationStatus::Cancelled);
	assert_eq!(operation.handle.expect("handle").remote_id, "req-1");
	let failure = operation.error.expect("cancellation failure");
	assert_eq!(failure.category, FailureCategory::Cancelled);
	assert_eq!(failure.provider_code.as_deref(), Some("CANCELLED"));
	assert_eq!(operation.provider_metadata["native_status"], json!("CANCELLED"));
	assert_eq!(queue.requests().len(), 1, "a cancelled job must not fetch a result");
}

#[tokio::test]
#[serial_test::serial]
async fn a_completed_video_job_returns_its_video_and_audio_artifacts() {
	let (queue, _scope) = start(
		vec![
			(200, r#"{"request_id":"req-1"}"#.to_string()),
			(200, r#"{"status":"COMPLETED","metrics":{"inference_time":12.5}}"#.to_string()),
			(
				200,
				r#"{"video":{"url":"https://v3.fal.media/files/a.mp4"},"audio":{"url":"https://v3.fal.media/files/a.mp3"}}"#
					.to_string(),
			),
		],
		listing(VIDEO_MODEL, "text-to-video"),
		None,
		None,
	);
	let provider = FalMediaProvider::new();
	let mut request = VideoGenerationRequest::new("a wave");
	request.model = VIDEO_MODEL.to_string();

	let handle = provider
		.submit_video(request)
		.await
		.expect("queued")
		.handle
		.expect("handle");
	let operation = provider.poll_video(&handle).await.expect("polled");

	assert_eq!(operation.status, OperationStatus::Succeeded);
	let result = operation.result.expect("result");
	assert_eq!(result.artifacts.len(), 2);
	assert!(result
		.artifacts
		.iter()
		.any(|artifact| artifact.kind == MediaKind::Video && artifact.media_type == "video/mp4"));
	assert!(result
		.artifacts
		.iter()
		.any(|artifact| artifact.kind == MediaKind::Audio && artifact.media_type == "audio/mpeg"));
	let usage = result.usage.expect("usage");
	assert!(usage
		.line_items
		.iter()
		.any(|item| item.unit == UsageUnit::ComputeSeconds && item.quantity == 12.5));
	assert_eq!(usage.provider_reported_cost, None);

	let requests = queue.requests();
	assert_eq!(requests[1].path, format!("/{APP}/requests/req-1/status"));
	assert_eq!(requests[2].path, format!("/{APP}/requests/req-1"));
}

#[tokio::test]
#[serial_test::serial]
async fn cancelling_a_video_job_puts_the_cancel_route() {
	let (queue, _scope) = start_queue(vec![(200, "{}".to_string())]);
	let provider = FalMediaProvider::new();

	provider
		.cancel_video(&video_handle(VIDEO_MODEL, MediaTask::TextToVideo))
		.await
		.expect("cancelled");

	let requests = queue.requests();
	assert_eq!(requests[0].method, "PUT");
	assert_eq!(requests[0].path, format!("/{APP}/requests/req-1/cancel"));
	assert_eq!(requests[0].header("authorization"), Some("Key mock-key"));
}

#[tokio::test]
#[serial_test::serial]
async fn an_endpoint_that_names_only_a_start_image_takes_the_first_frame_there() {
	let openapi = openapi_document(
		FRAME_START_MODEL,
		json!({"start_image_url": {"type": "string"}}),
		json!({}),
	);
	let (queue, _scope) = start(
		vec![(200, r#"{"request_id":"req-1"}"#.to_string())],
		listing(FRAME_START_MODEL, "image-to-video"),
		Some(openapi),
		None,
	);
	let provider = FalMediaProvider::new();
	let mut request = VideoGenerationRequest::new("a wave");
	request.model = FRAME_START_MODEL.to_string();
	request.mode = VideoGenerationMode::ImageToVideo;
	request.first_frame = Some(MediaSource::Url {
		url: "https://cdn.example.test/first.png".to_string(),
		media_type: None,
	});

	provider.submit_video(request).await.expect("queued");

	let body = request_body(&queue, 0);
	assert_eq!(body["start_image_url"], json!("https://cdn.example.test/first.png"));
	assert!(body.get("image_url").is_none());
}

#[tokio::test]
#[serial_test::serial]
async fn an_endpoint_that_names_neither_frame_field_falls_back_to_image_url() {
	let openapi = openapi_document(FRAME_FALLBACK_MODEL, json!({"prompt": {"type": "string"}}), json!({}));
	let (queue, _scope) = start(
		vec![(200, r#"{"request_id":"req-1"}"#.to_string())],
		listing(FRAME_FALLBACK_MODEL, "image-to-video"),
		Some(openapi),
		None,
	);
	let provider = FalMediaProvider::new();
	let mut request = VideoGenerationRequest::new("a wave");
	request.model = FRAME_FALLBACK_MODEL.to_string();
	request.mode = VideoGenerationMode::ImageToVideo;
	request.first_frame = Some(MediaSource::Url {
		url: "https://cdn.example.test/first.png".to_string(),
		media_type: None,
	});

	provider.submit_video(request).await.expect("queued");

	assert_eq!(
		request_body(&queue, 0)["image_url"],
		json!("https://cdn.example.test/first.png")
	);
}

#[tokio::test]
#[serial_test::serial]
async fn a_duration_is_sent_as_the_enum_string_the_endpoint_declares() {
	let openapi = openapi_document(
		DURATION_ENUM_MODEL,
		json!({"duration": {"anyOf": [{"$ref": "#/components/schemas/Duration"}, {"type": "null"}]}}),
		json!({"Duration": {"type": "string", "enum": ["5", "8s"]}}),
	);
	let (queue, _scope) = start(
		vec![(200, r#"{"request_id":"req-1"}"#.to_string())],
		listing(DURATION_ENUM_MODEL, "text-to-video"),
		Some(openapi),
		None,
	);
	let provider = FalMediaProvider::new();
	let mut request = VideoGenerationRequest::new("a wave");
	request.model = DURATION_ENUM_MODEL.to_string();
	request.duration_secs = Some(5.0);

	provider.submit_video(request).await.expect("queued");

	assert_eq!(request_body(&queue, 0)["duration"], json!("5"));
}

#[tokio::test]
#[serial_test::serial]
async fn a_duration_the_endpoint_does_not_offer_follows_the_unsupported_policy() {
	let openapi = openapi_document(DURATION_MISSING_MODEL, json!({"prompt": {"type": "string"}}), json!({}));
	let (queue, _scope) = start(
		vec![
			(200, r#"{"request_id":"req-1"}"#.to_string()),
			(200, r#"{"request_id":"req-2"}"#.to_string()),
		],
		listing(DURATION_MISSING_MODEL, "text-to-video"),
		Some(openapi),
		None,
	);
	let provider = FalMediaProvider::new();

	let mut strict = VideoGenerationRequest::new("a wave");
	strict.model = DURATION_MISSING_MODEL.to_string();
	strict.duration_secs = Some(5.0);
	let error = provider.submit_video(strict).await.expect_err("strict policy refuses");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, .. } if parameter == "duration_secs"
	));

	let mut lenient = VideoGenerationRequest::new("a wave");
	lenient.model = DURATION_MISSING_MODEL.to_string();
	lenient.duration_secs = Some(5.0);
	lenient.request_options.unsupported_parameter_policy = UnsupportedParameterPolicy::WarnAndDrop;
	let operation = provider.submit_video(lenient).await.expect("warn and drop");
	let warning = operation
		.handle
		.expect("handle")
		.warnings
		.into_iter()
		.find(|warning| warning.parameter.as_deref() == Some("duration_secs"))
		.expect("dropped duration warning");
	assert_eq!(warning.code, WarningCode::UnsupportedParameterDropped);
	assert!(
		request_body(&queue, 0).get("duration").is_none(),
		"only the lenient request was sent"
	);
}

#[tokio::test]
#[serial_test::serial]
async fn a_speech_job_sends_a_fal_audio_format_and_returns_its_first_artifact() {
	let (queue, _scope) = start(
		vec![
			(200, r#"{"request_id":"req-1"}"#.to_string()),
			(200, r#"{"status":"COMPLETED"}"#.to_string()),
			(
				200,
				r#"{"audio":{"url":"https://v3.fal.media/files/a.mp3"},"audio_extra":{"url":"https://v3.fal.media/files/b.mp3"}}"#
					.to_string(),
			),
		],
		listing(SPEECH_MODEL, "text-to-speech"),
		Some(openapi_document(
			SPEECH_MODEL,
			json!({
				"text": {"type": "string"},
				"voice": {"type": "string"},
				"speed": {"type": "number"},
				"output_format": {"type": "string", "enum": ["mp3_44100_128", "pcm_44100"]}
			}),
			json!({}),
		)),
		None,
	);
	let provider = FalMediaProvider::new();
	let mut request = SpeechSynthesisRequest::new("hello", "alloy").with_model(SPEECH_MODEL);
	request.output.format = AudioFormat::Mp3;
	request.speed = Some(1.25);

	let handle = provider
		.submit_speech(request)
		.await
		.expect("queued")
		.handle
		.expect("handle");
	let body = request_body(&queue, 0);
	assert_eq!(body["text"], json!("hello"));
	assert_eq!(body["voice"], json!("alloy"));
	assert_eq!(body["speed"], json!(1.25));
	assert_eq!(body["output_format"], json!("mp3_44100_128"));

	let operation = provider.poll_speech(&handle).await.expect("polled");

	assert_eq!(operation.status, OperationStatus::Succeeded);
	let result = operation.result.expect("result");
	assert!(matches!(
		&result.artifact.source,
		ArtifactSource::Url(url) if url == "https://v3.fal.media/files/a.mp3"
	));
	let extra = result
		.warnings
		.iter()
		.find(|warning| warning.code == WarningCode::PartialOutput)
		.expect("multiple output warning");
	assert_eq!(extra.provider_metadata, json!({"artifact_count": 2}));
}

/// The input fields of fal's audio endpoints, as their OpenAPI documents
/// declared them on 2026-12-26.
fn eleven_music_fields() -> Value {
	json!({
		"prompt": {"type": "string"},
		"music_length_ms": {"anyOf": [{"type": "integer", "minimum": 3000, "maximum": 600000}, {"type": "null"}]},
		"force_instrumental": {"type": "boolean"},
		"output_format": {"type": "string", "enum": ["mp3_44100_128", "pcm_44100"]}
	})
}

fn mmaudio_fields() -> Value {
	json!({"prompt": {"type": "string"}, "duration": {"type": "number", "minimum": 1, "maximum": 30}})
}

fn minimax_speech_fields() -> Value {
	json!({
		"prompt": {"type": "string"},
		"voice_setting": {"type": "object"},
		"output_format": {"type": "string", "enum": ["url", "hex"]}
	})
}

/// Submit one audio request against an endpoint that declares `fields`: the
/// queued body, or the error and proof that nothing was queued.
async fn submit_audio(model: &str, fields: Value, request: SpeechSynthesisRequest) -> MediaResult<Value> {
	let (queue, _scope) = start(
		vec![(200, r#"{"request_id":"req-1"}"#.to_string())],
		listing(model, "text-to-audio"),
		Some(openapi_document(model, fields, json!({}))),
		None,
	);
	let submitted = FalMediaProvider::new().submit_speech(request.with_model(model)).await;
	assert_eq!(queue.requests().len(), usize::from(submitted.is_ok()));
	submitted.map(|_| request_body(&queue, 0))
}

#[tokio::test]
#[serial_test::serial]
async fn music_is_sent_as_a_prompt_with_its_length_in_milliseconds() {
	for (index, (seconds, millis)) in [(3.0, 3_000), (30.0, 30_000), (12.3456, 12_346), (600.0, 600_000)]
		.into_iter()
		.enumerate()
	{
		let model = format!("fal-ai/flux/lifecycle-music-{index}");
		let mut request = SpeechSynthesisRequest::new("calm piano", "default");
		request.duration_secs = Some(seconds);
		let body = submit_audio(&model, eleven_music_fields(), request)
			.await
			.expect("queued");
		assert_eq!(
			body,
			json!({"prompt": "calm piano", "music_length_ms": millis, "output_format": "mp3_44100_128"})
		);
	}
}

#[tokio::test]
#[serial_test::serial]
async fn a_sound_effect_is_sent_as_a_prompt_with_its_length_in_seconds() {
	let mut request = SpeechSynthesisRequest::new("rain on a tin roof", "default");
	request.duration_secs = Some(8.0);
	let body = submit_audio("fal-ai/flux/lifecycle-sound", mmaudio_fields(), request)
		.await
		.expect("queued");
	assert_eq!(body["prompt"], json!("rain on a tin roof"));
	assert_eq!(body["duration"], json!(8.0));
	assert!(body.get("text").is_none() && body.get("voice").is_none());
}

#[tokio::test]
#[serial_test::serial]
async fn minimax_speech_gets_its_voice_and_speed_in_voice_setting() {
	let model = "fal-ai/flux/lifecycle-voice-setting";
	let mut request = SpeechSynthesisRequest::new("hello", "Wise_Woman");
	request.speed = Some(1.25);
	let body = submit_audio(model, minimax_speech_fields(), request)
		.await
		.expect("queued");
	assert_eq!(
		body,
		json!({"prompt": "hello", "voice_setting": {"voice_id": "Wise_Woman", "speed": 1.25}})
	);

	// No preference: the endpoint keeps its own voice.
	let body = submit_audio(
		model,
		minimax_speech_fields(),
		SpeechSynthesisRequest::new("hello", "default"),
	)
	.await
	.expect("queued");
	assert_eq!(body, json!({"prompt": "hello"}));
}

#[tokio::test]
#[serial_test::serial]
async fn audio_refuses_what_the_endpoint_cannot_take() {
	let named_voice = SpeechSynthesisRequest::new("calm piano", "Wise_Woman");
	let error = submit_audio("fal-ai/flux/lifecycle-refuse-voice", eleven_music_fields(), named_voice)
		.await
		.expect_err("music has no voice");
	assert!(matches!(error, MediaError::UnsupportedParameter { ref parameter, .. } if parameter == "voice"));

	let mut timed_speech = SpeechSynthesisRequest::new("hello", "default");
	timed_speech.duration_secs = Some(5.0);
	let error = submit_audio(
		"fal-ai/flux/lifecycle-refuse-length",
		minimax_speech_fields(),
		timed_speech,
	)
	.await
	.expect_err("speech has no length");
	assert!(matches!(error, MediaError::UnsupportedParameter { ref parameter, .. } if parameter == "duration_secs"));

	for seconds in [0.0, -1.0, f64::NAN, f64::INFINITY] {
		let mut request = SpeechSynthesisRequest::new("calm piano", "default");
		request.duration_secs = Some(seconds);
		let error = submit_audio("fal-ai/flux/lifecycle-refuse-zero", eleven_music_fields(), request)
			.await
			.expect_err("not a length");
		assert!(matches!(error, MediaError::InvalidRequest(_)), "{seconds}: {error}");
	}
}

/// A caller's `field_map` wins, so an app fal's public schema does not cover still works.
#[tokio::test]
#[serial_test::serial]
async fn a_field_map_names_the_audio_fields_without_a_schema() {
	let mut request = SpeechSynthesisRequest::new("hello", "alloy");
	request.provider_options = fal_options(json!({
		"field_map": {"text": "script", "voice": "speaker", "output_format": "codec"}
	}));
	let body = submit_audio("fal-ai/flux/lifecycle-mapped", json!({}), request)
		.await
		.expect("queued");
	assert_eq!(
		body,
		json!({"script": "hello", "speaker": "alloy", "codec": "mp3_44100_128"})
	);
}

#[tokio::test]
#[serial_test::serial]
async fn cancelling_a_speech_job_puts_the_cancel_route() {
	let (queue, _scope) = start_queue(vec![(200, "{}".to_string())]);
	let provider = FalMediaProvider::new();
	let mut handle = image_handle(SPEECH_MODEL);
	handle.task = MediaTask::TextToSpeech;

	provider.cancel_speech(&handle).await.expect("cancelled");

	assert_eq!(queue.requests()[0].method, "PUT");
	assert_eq!(queue.requests()[0].path, format!("/{APP}/requests/req-1/cancel"));
}

#[tokio::test]
#[serial_test::serial]
async fn a_transcription_job_passes_a_url_source_through_and_returns_its_segments() {
	let (queue, _scope) = start(
		vec![
			(200, r#"{"request_id":"req-1"}"#.to_string()),
			(200, r#"{"status":"COMPLETED"}"#.to_string()),
			(
				200,
				r#"{
					"text": "hello world",
					"language": "en",
					"duration": 1.5,
					"segments": [{"start": 0.0, "end": 1.0, "text": "hello world", "speaker": "A"}],
					"words": [
						{"start": 0.0, "end": 0.5, "word": "hello"},
						{"start": 0.5, "end": 1.0, "text": "world"}
					]
				}"#
				.to_string(),
			),
		],
		listing(TEXT_MODEL, "speech-to-text"),
		None,
		None,
	);
	let provider = FalMediaProvider::new();
	let mut request = TranscriptionRequest::new(MediaSource::Url {
		url: "https://cdn.example.test/a.wav".to_string(),
		media_type: None,
	});
	request.model = TEXT_MODEL.to_string();
	request.language = Some("en".to_string());
	request.timestamp_granularities = vec![TimestampGranularity::Word];

	let handle = provider
		.submit_transcription(request)
		.await
		.expect("queued")
		.handle
		.expect("handle");
	let body = request_body(&queue, 0);
	assert_eq!(body["audio_url"], json!("https://cdn.example.test/a.wav"));
	assert_eq!(body["language"], json!("en"));
	assert_eq!(body["timestamp_granularities"], json!(["word"]));

	let operation = provider.poll_transcription(&handle).await.expect("polled");

	let result = operation.result.expect("result");
	assert_eq!(result.text, "hello world");
	assert_eq!(result.language.as_deref(), Some("en"));
	assert_eq!(result.duration_secs, Some(1.5));
	assert_eq!(result.segments.len(), 1);
	assert_eq!(result.segments[0].speaker.as_deref(), Some("A"));
	assert_eq!(result.words.len(), 2);
	assert_eq!(result.words[0].word, "hello");
	assert_eq!(result.words[1].word, "world");
}

#[tokio::test]
#[serial_test::serial]
async fn cancelling_a_transcription_job_puts_the_cancel_route() {
	let (queue, _scope) = start_queue(vec![(200, "{}".to_string())]);
	let provider = FalMediaProvider::new();
	let mut handle = image_handle(TEXT_MODEL);
	handle.task = MediaTask::SpeechToText;

	provider.cancel_transcription(&handle).await.expect("cancelled");

	assert_eq!(queue.requests()[0].method, "PUT");
	assert_eq!(queue.requests()[0].path, format!("/{APP}/requests/req-1/cancel"));
}

// ------------------------------------------------------------ input upload

#[tokio::test]
#[serial_test::serial]
async fn an_upload_ticket_without_the_expected_fields_is_an_invalid_response() {
	let (queue, scope) = start(
		vec![(200, r#"{"request_id":"req-1"}"#.to_string())],
		listing(TEXT_MODEL, "speech-to-text"),
		None,
		Some(vec![(200, "{}".to_string())]),
	);
	let provider = FalMediaProvider::new();
	let mut request = TranscriptionRequest::new(MediaSource::Bytes {
		data: b"audio".to_vec(),
		media_type: "audio/wav".to_string(),
	});
	request.model = TEXT_MODEL.to_string();

	let error = provider
		.submit_transcription(request)
		.await
		.expect_err("incomplete ticket");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. } if message == "upload response is missing upload_url"
	));
	assert!(queue.requests().is_empty(), "a refused input must not be queued");
	let storage = scope._storage.expect("storage mock");
	assert_eq!(
		storage.requests()[0].path,
		"/storage/upload/initiate?storage_type=fal-cdn-v3"
	);
}

#[tokio::test]
#[serial_test::serial]
async fn an_upload_ticket_with_a_plain_http_upload_url_is_refused() {
	let (queue, _scope) = start(
		vec![(200, r#"{"request_id":"req-1"}"#.to_string())],
		listing(TEXT_MODEL, "speech-to-text"),
		None,
		Some(vec![(
			200,
			r#"{"upload_url":"http://storage.example.test/up","file_url":"https://storage.example.test/f"}"#
				.to_string(),
		)]),
	);
	let provider = FalMediaProvider::new();
	let mut request = TranscriptionRequest::new(MediaSource::Bytes {
		data: b"audio".to_vec(),
		media_type: "audio/wav".to_string(),
	});
	request.model = TEXT_MODEL.to_string();

	let error = provider
		.submit_transcription(request)
		.await
		.expect_err("plain http upload url");

	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("fal upload_url must be an HTTPS URL")
	));
	assert!(queue.requests().is_empty());
}

#[tokio::test]
#[serial_test::serial]
async fn an_upload_ticket_with_a_plain_http_file_url_is_refused() {
	let (queue, _scope) = start(
		vec![(200, r#"{"request_id":"req-1"}"#.to_string())],
		listing(TEXT_MODEL, "speech-to-text"),
		None,
		Some(vec![(
			200,
			r#"{"upload_url":"https://storage.example.test/up","file_url":"http://storage.example.test/f"}"#
				.to_string(),
		)]),
	);
	let provider = FalMediaProvider::new();
	let mut request = TranscriptionRequest::new(MediaSource::Bytes {
		data: b"audio".to_vec(),
		media_type: "audio/wav".to_string(),
	});
	request.model = TEXT_MODEL.to_string();

	let error = provider
		.submit_transcription(request)
		.await
		.expect_err("plain http file url");

	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("fal file_url must be an HTTPS URL")
	));
	assert!(queue.requests().is_empty());
}
