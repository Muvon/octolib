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

//! Behaviour tests for the Replicate adapter beyond the submit/poll/cancel
//! paths in `replicate_http_tests.rs`: what every lane's descriptor promises,
//! how provider options are parsed and refused, what a succeeded prediction's
//! output is allowed to claim, and how the wire body is shaped per lane.

use super::*;
use crate::test_support::env::EnvGuard;
use crate::test_support::mock_http::MockHttp;
use std::time::Instant;

const MODEL: &str = "owner/model";

/// A schema discovery reply whose `Input` schema has no field list, so
/// portable fields are never refused as unknown.
fn schema_reply() -> String {
	r#"{"latest_version":{"openapi_schema":{"components":{}}}}"#.to_string()
}

/// Point the adapter at a loopback mock; the guard restores the environment
/// when the test ends, pass or fail.
fn start_mock(replies: Vec<(u16, String)>) -> (MockHttp, EnvGuard) {
	let mock = MockHttp::start(replies);
	let env = EnvGuard::new()
		.set(API_BASE_ENV, mock.base_url())
		.set(API_KEY_ENV, "mock-key");
	(mock, env)
}

fn replicate_options(value: Value) -> ProviderOptions {
	let mut options = ProviderOptions::new();
	options.insert(PROVIDER.to_string(), value);
	options
}

fn request_body(mock: &MockHttp, index: usize) -> Value {
	serde_json::from_str(&mock.requests()[index].body).expect("request json")
}

fn handle(task: MediaTask) -> JobHandle {
	JobHandle {
		provider: PROVIDER.to_string(),
		model: MODEL.to_string(),
		task,
		remote_id: "pred-42".to_string(),
		cost_estimate: None,
		warnings: Vec::new(),
		expected_outputs: None,
	}
}

// ------------------------------------------------------------- descriptors

#[test]
fn every_lane_promises_a_persistent_resumable_prediction() {
	let provider = ReplicateMediaProvider::new();

	let image = ImageGenerationProvider::capabilities(&provider, MODEL);
	assert_eq!(image.provider, PROVIDER);
	assert_eq!(image.model, MODEL);
	assert_eq!(image.tasks, vec![MediaTask::TextToImage]);
	assert_eq!(image.input_modalities, vec![Modality::Text, Modality::Image]);
	assert_eq!(image.output_modalities, vec![Modality::Image]);
	assert_eq!(image.execution.immediate, CapabilitySupport::Unknown);
	assert_eq!(image.execution.persistent_jobs, CapabilitySupport::Supported);
	assert_eq!(image.execution.polling, CapabilitySupport::Supported);
	assert_eq!(image.execution.cancellation, CapabilitySupport::Supported);
	assert_eq!(image.execution.webhooks, CapabilitySupport::Supported);
	assert_eq!(image.execution.binary_streaming, CapabilitySupport::Unknown);
	assert_eq!(image.execution.resumable, CapabilitySupport::Supported);
	assert_eq!(image.parameters.count, CapabilitySupport::Unknown);
	assert_eq!(image.parameters.seed, CapabilitySupport::Unknown);
	assert_eq!(image.provider_options_schema, Some(replicate_options_schema()));

	let video = VideoGenerationProvider::capabilities(&provider, MODEL);
	assert_eq!(video.tasks, vec![MediaTask::TextToVideo]);
	assert_eq!(
		video.input_modalities,
		vec![Modality::Text, Modality::Image, Modality::Video]
	);
	assert_eq!(video.output_modalities, vec![Modality::Video, Modality::Audio]);

	let speech = SpeechSynthesisProvider::capabilities(&provider, MODEL);
	assert_eq!(speech.tasks, vec![MediaTask::TextToSpeech]);
	assert_eq!(speech.input_modalities, vec![Modality::Text]);
	assert_eq!(speech.output_modalities, vec![Modality::Audio]);

	let transcription = TranscriptionProvider::capabilities(&provider, MODEL);
	assert_eq!(transcription.tasks, vec![MediaTask::SpeechToText]);
	assert_eq!(transcription.input_modalities, vec![Modality::Audio]);
	assert_eq!(transcription.output_modalities, vec![Modality::Text]);
}

#[test]
fn a_task_replicate_does_not_route_promises_no_modalities() {
	let provider = ReplicateMediaProvider::new();

	let descriptor = provider.descriptor(MODEL, MediaTask::SpeechTranslation);

	assert!(descriptor.input_modalities.is_empty());
	assert!(descriptor.output_modalities.is_empty());
}

#[test]
fn every_lane_names_replicate_and_accepts_only_owner_name_models() {
	let provider = ReplicateMediaProvider::new();

	assert_eq!(ImageGenerationProvider::name(&provider), PROVIDER);
	assert_eq!(VideoGenerationProvider::name(&provider), PROVIDER);
	assert_eq!(SpeechSynthesisProvider::name(&provider), PROVIDER);
	assert_eq!(TranscriptionProvider::name(&provider), PROVIDER);

	assert!(ImageGenerationProvider::supports_model(&provider, "owner/model"));
	assert!(VideoGenerationProvider::supports_model(&provider, "owner/model"));
	assert!(SpeechSynthesisProvider::supports_model(&provider, "owner/model"));
	assert!(TranscriptionProvider::supports_model(&provider, "owner/model"));

	assert!(!ImageGenerationProvider::supports_model(&provider, "model"));
	assert!(!VideoGenerationProvider::supports_model(&provider, "owner/name/extra"));
	assert!(!SpeechSynthesisProvider::supports_model(&provider, "owner/na me"));
	assert!(!TranscriptionProvider::supports_model(&provider, "/model"));
}

// ------------------------------------------------------------ pure helpers

#[test]
fn a_model_must_be_exactly_one_owner_name_pair() {
	assert_eq!(split_model("owner/model").expect("pair"), ("owner", "model"));

	for (model, expected) in [
		(
			"model",
			"Replicate model must be owner/name; put a community version in provider_options.replicate.version",
		),
		("owner/", "Replicate model must contain exactly one owner/name pair"),
		(
			"owner/name/extra",
			"Replicate model must contain exactly one owner/name pair",
		),
		(
			"own er/model",
			"Replicate owner/name contains unsupported URL path characters",
		),
	] {
		let error = split_model(model).expect_err("refused model");
		assert!(
			matches!(error, MediaError::InvalidRequest(ref message) if message == expected),
			"{model}: {error}"
		);
	}
}

#[test]
fn a_blank_prompt_is_refused_before_anything_is_submitted() {
	let error = validate_nonempty(MODEL, "   ").expect_err("blank prompt");

	assert!(matches!(error, MediaError::InvalidRequest(message) if message == "prompt/text must not be empty"));
}

#[test]
fn every_video_mode_that_needs_an_input_is_refused_without_it() {
	let mut request = VideoGenerationRequest::new("a wave");
	request.model = MODEL.to_string();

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
fn provider_options_of_the_wrong_shape_are_refused_by_name() {
	for (value, expected) in [
		(
			json!({"input": 1}),
			"provider_options.replicate.input must be an object",
		),
		(
			json!({"field_map": 1}),
			"provider_options.replicate.field_map must be an object",
		),
		(json!({"field_map": {"prompt": 1}}), "field_map.prompt must be a string"),
		(
			json!({"webhook": 1}),
			"provider_options.replicate.webhook must be a string",
		),
		(
			json!({"cancel_after": 1}),
			"provider_options.replicate.cancel_after must be a string",
		),
		(
			json!({"webhook_events_filter": "start"}),
			"webhook_events_filter must be an array",
		),
		(
			json!({"webhook_events_filter": [1]}),
			"webhook_events_filter entries must be strings",
		),
		(
			json!({"cost_estimate": {"unit": "nope"}}),
			"invalid cost_estimate: unknown variant `nope`",
		),
		(json!({"extra": true}), "unknown Replicate provider options: extra"),
	] {
		let error = parse_options(&replicate_options(value.clone())).expect_err("refused options");
		let message = format!("{error}");
		assert!(
			message.contains(expected.split("unknown variant").next().unwrap_or(expected).trim()),
			"{value}: {message}"
		);
	}
}

#[test]
fn a_complete_option_set_is_parsed_into_typed_fields() {
	let parsed = parse_options(&replicate_options(json!({
		"version": "v1",
		"input": {"prompt": "raw"},
		"field_map": {"prompt": "text_prompt"},
		"webhook": "https://hooks.example.test/replicate",
		"webhook_events_filter": ["start", "completed"],
		"cancel_after": "5m",
		"cost_estimate": {"unit": "compute_seconds", "usd_per_unit": 0.01}
	})))
	.expect("valid options");

	assert_eq!(parsed.version.as_deref(), Some("v1"));
	assert_eq!(parsed.input.get("prompt").and_then(Value::as_str), Some("raw"));
	assert_eq!(parsed.field_map.get("prompt").map(String::as_str), Some("text_prompt"));
	assert_eq!(parsed.webhook.as_deref(), Some("https://hooks.example.test/replicate"));
	assert_eq!(
		parsed.webhook_events_filter.as_deref(),
		Some(["start".to_string(), "completed".to_string()].as_slice())
	);
	assert_eq!(parsed.cancel_after.as_deref(), Some("5m"));
	assert_eq!(parsed.cost_estimate.expect("estimate").usd_per_unit, 0.01);
}

#[test]
fn replicate_options_are_validated_before_a_request_is_built() {
	let version = parse_options(&replicate_options(json!({"version": "v 1"}))).expect_err("version");
	assert!(matches!(
		version,
		MediaError::InvalidRequest(message)
			if message == "provider_options.replicate.version contains unsupported URL path characters"
	));

	let webhook =
		parse_options(&replicate_options(json!({"webhook": "http://hooks.example.test"}))).expect_err("webhook");
	assert!(matches!(webhook, MediaError::InvalidRequest(message) if message.contains("Replicate webhook")));

	let events = parse_options(&replicate_options(json!({"webhook_events_filter": ["started"]}))).expect_err("events");
	assert!(matches!(
		events,
		MediaError::InvalidRequest(message)
			if message == "Replicate webhook events must be start, output, logs, or completed"
	));

	for cancel_after in ["", "5 minutes", "5m!"] {
		let error = parse_options(&replicate_options(json!({"cancel_after": cancel_after}))).expect_err("cancel_after");
		assert!(
			matches!(
				error,
				MediaError::InvalidRequest(ref message)
					if message == "Replicate cancel_after must be a compact duration such as 5m or 1h"
			),
			"{cancel_after}: {error}"
		);
	}

	let empty_field = parse_options(&replicate_options(json!({"field_map": {"prompt": ""}}))).expect_err("field_map");
	assert!(matches!(
		empty_field,
		MediaError::InvalidRequest(message) if message == "Replicate field_map target names must not be empty"
	));

	let negative_rate = parse_options(&replicate_options(
		json!({"cost_estimate": {"unit": "images", "usd_per_unit": -1.0}}),
	))
	.expect_err("rate");
	assert!(matches!(
		negative_rate,
		MediaError::InvalidRequest(message) if message == "cost_estimate.usd_per_unit must be finite and non-negative"
	));

	let nan_quantity = parse_options(&replicate_options(
		json!({"cost_estimate": {"unit": "images", "usd_per_unit": 1.0, "quantity": -2.0}}),
	))
	.expect_err("quantity");
	assert!(matches!(
		nan_quantity,
		MediaError::InvalidRequest(message) if message == "cost_estimate.quantity must be finite and non-negative"
	));
}

#[test]
fn a_portable_field_supplied_twice_is_refused() {
	let mut options = ReplicateMediaOptions {
		input: serde_json::Map::from_iter([("prompt".to_string(), json!("raw"))]),
		..Default::default()
	};

	let error = insert_semantic(&mut options, "prompt", "prompt", json!("portable")).expect_err("supplied twice");

	assert!(matches!(
		error,
		MediaError::InvalidRequest(message)
			if message == "Replicate input field 'prompt' was supplied both portably and in provider_options.replicate.input"
	));
}

#[test]
fn dimensions_are_sent_as_width_and_height_and_an_aspect_ratio_as_its_string() {
	let mut sized = ReplicateMediaOptions::default();
	insert_geometry(
		&mut sized,
		OutputGeometry::Dimensions {
			width: 1024,
			height: 768,
		},
	)
	.expect("dimensions");
	assert_eq!(sized.input.get("width"), Some(&json!(1024)));
	assert_eq!(sized.input.get("height"), Some(&json!(768)));

	let mut ratio = ReplicateMediaOptions::default();
	insert_geometry(&mut ratio, OutputGeometry::AspectRatio { width: 16, height: 9 }).expect("aspect ratio");
	assert_eq!(ratio.input.get("aspect_ratio"), Some(&json!("16:9")));
}

#[test]
fn an_unknown_prediction_status_is_an_invalid_response() {
	let error = prediction_state(&json!({"status": "thinking"})).expect_err("unknown status");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. } if message == "unknown prediction status 'thinking'"
	));

	let missing = prediction_state(&json!({"id": "pred-1"})).expect_err("no status");
	assert!(matches!(
		missing,
		MediaError::InvalidResponse { ref message, .. } if message == "prediction is missing status"
	));
}

#[test]
fn a_prediction_without_an_id_is_an_invalid_response() {
	let error = prediction_id(&json!({"status": "starting"})).expect_err("no id");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. } if message == "prediction is missing id"
	));
}

#[test]
fn a_succeeded_prediction_without_a_normalized_result_is_an_invalid_response() {
	let value = json!({"id": "pred-1", "status": "succeeded"});

	let error =
		base_operation::<ImageGenerationResult>(&value, MODEL, MediaTask::TextToImage, None, Vec::new(), None, None)
			.expect_err("no outcome");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. } if message == "succeeded prediction has no normalized result"
	));
}

#[test]
fn a_terminal_prediction_keeps_its_handle_and_reports_why_it_ended() {
	for (native, expected_status, expected_category) in [
		("failed", OperationStatus::Failed, FailureCategory::RemoteJob),
		("canceled", OperationStatus::Cancelled, FailureCategory::Cancelled),
		("aborted", OperationStatus::Expired, FailureCategory::Expired),
	] {
		let value = json!({"id": "pred-1", "status": native, "error": "boom"});
		let mut warnings = Vec::new();

		let operation =
			parse_image_operation(&value, MODEL, MediaTask::TextToImage, None, None, &mut warnings).expect("operation");

		assert_eq!(operation.status, expected_status);
		let failure = operation.error.expect("failure");
		assert_eq!(failure.category, expected_category);
		assert_eq!(failure.message, "boom");
		assert_eq!(failure.provider_code.as_deref(), Some(native));
		assert_eq!(failure.request_id.as_deref(), Some("pred-1"));
		assert_eq!(operation.handle.expect("handle").remote_id, "pred-1");
		assert_eq!(operation.provider_metadata["native_status"], json!(native));
	}
}

#[test]
fn a_provider_reported_cost_is_kept_and_never_estimated_away() {
	let mut warnings = Vec::new();

	let usage = prediction_usage(
		&json!({"metrics": {"predict_time": 4.0, "cost": 0.12}}),
		None,
		Some(2.0),
		&mut warnings,
	);

	assert_eq!(usage.provider_reported_cost, Some(0.12));
	assert_eq!(usage.estimated_cost, None);
	assert!(warnings.is_empty(), "a reported cost must not warn: {warnings:?}");
	assert_eq!(usage.line_items.len(), 2);
}

#[test]
fn an_images_rate_is_multiplied_by_the_normalized_output_count() {
	let mut warnings = Vec::new();
	let estimate = CostEstimate {
		unit: UsageUnit::Images,
		usd_per_unit: 0.5,
		quantity: None,
	};

	let usage = prediction_usage(
		&json!({"metrics": {"predict_time": 1.0}}),
		Some(&estimate),
		Some(3.0),
		&mut warnings,
	);

	assert_eq!(usage.estimated_cost, Some(1.5));
	assert!(warnings.is_empty());
}

#[test]
fn a_prediction_without_any_cost_says_so() {
	let mut warnings = Vec::new();

	let usage = prediction_usage(&json!({}), None, None, &mut warnings);

	assert_eq!(usage.provider_reported_cost, None);
	assert_eq!(usage.estimated_cost, None);
	assert!(warnings
		.iter()
		.any(|warning| warning.code == WarningCode::CostUnavailable));
}

#[test]
fn artifacts_keep_object_storage_and_inline_media_and_drop_everything_else() {
	assert!(collect_artifacts(None, MediaKind::Image).expect("no output").is_empty());

	let output = json!({
		"url": "https://replicate.delivery/a.png",
		"duplicate": "https://replicate.delivery/a.png",
		"inline": "data:image/png;base64,aGVsbG8=",
		"bucket": "s3://bucket/key",
		"note": "not media",
		"sound": "https://replicate.delivery/a.mp3"
	});

	let artifacts = collect_artifacts(Some(&output), MediaKind::Image).expect("artifacts");

	assert_eq!(artifacts.len(), 3, "{artifacts:?}");
	assert!(artifacts.iter().any(
		|artifact| matches!(&artifact.source, ArtifactSource::Url(url) if url == "https://replicate.delivery/a.png")
	));
	let inline = artifacts
		.iter()
		.find(|artifact| matches!(&artifact.source, ArtifactSource::Inline(_)))
		.expect("inline artifact");
	assert_eq!(inline.media_type, "image/png");
	assert_eq!(inline.size_bytes, Some(5));
	let bucket = artifacts
		.iter()
		.find(|artifact| matches!(&artifact.source, ArtifactSource::ObjectStorageUri(_)))
		.expect("object storage artifact");
	assert_eq!(bucket.media_type, "image/*");
	assert!(artifacts.iter().all(|artifact| artifact.kind == MediaKind::Image));
	assert!(artifacts
		.iter()
		.all(|artifact| artifact.metadata["requires_auth"] == json!(true)));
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
	assert_eq!(sanitized["caption"]["large_string_omitted"], json!(true));
	assert_eq!(sanitized["nested"][0]["small"], json!("kept"));
	assert_eq!(sanitized["count"], json!(2));
}

#[test]
fn an_idempotency_key_replicate_does_not_document_is_reported_as_dropped() {
	let mut options = RequestOptions {
		idempotency_key: Some("key-1".to_string()),
		..RequestOptions::default()
	};
	assert!(request_warnings(&options).is_empty());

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
fn a_model_schema_that_forbids_extra_inputs_refuses_unknown_fields() {
	let strict = json!({
		"components": {
			"schemas": {
				"Input": {"properties": {"prompt": {"type": "string"}}, "additionalProperties": false}
			}
		}
	});
	let input = serde_json::Map::from_iter([
		("prompt".to_string(), json!("a castle")),
		("style".to_string(), json!("raw")),
	]);

	let error = validate_known_input_fields(&strict, &input).expect_err("unknown field");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("Replicate model schema does not define input fields: style")
	));

	let known_only = serde_json::Map::from_iter([("prompt".to_string(), json!("a castle"))]);
	assert!(validate_known_input_fields(&strict, &known_only).is_ok());

	let open = json!({"components": {"schemas": {"Input": {"properties": {"prompt": {}}}}}});
	assert!(validate_known_input_fields(&open, &input).is_ok());

	let no_input = json!({"components": {}});
	assert!(validate_known_input_fields(&no_input, &input).is_ok());
}

#[test]
fn the_schema_cache_evicts_its_oldest_entry_when_it_is_full() {
	const PREFIX: &str = "lifecycle-eviction:";
	// Older than anything another test just stored, but still inside the TTL, so
	// the production eviction picks one of ours.
	let stored_at = Instant::now() - (SCHEMA_CACHE_TTL - std::time::Duration::from_secs(1));
	{
		let mut cache = SCHEMA_CACHE.write().expect("cache lock");
		for index in 0..SCHEMA_CACHE_CAPACITY {
			cache.insert(
				format!("{PREFIX}{index}"),
				CachedSchema {
					stored_at,
					schema: json!(index),
				},
			);
		}
	}
	let ours = |cache: &HashMap<String, CachedSchema>| cache.keys().filter(|key| key.starts_with(PREFIX)).count();

	cache_schema(format!("{PREFIX}newest"), json!("newest"));

	{
		let cache = SCHEMA_CACHE.read().expect("cache lock");
		assert_eq!(ours(&cache), SCHEMA_CACHE_CAPACITY, "one entry must have been evicted");
		assert!(cache.contains_key(&format!("{PREFIX}newest")));
	}
	// Read again on its own: a second read lock taken inside the guard above can
	// deadlock against a writer waiting in another test.
	assert_eq!(cached_schema(&format!("{PREFIX}newest")), Some(json!("newest")));
}

// ---------------------------------------------------------- discovery wire

#[tokio::test]
#[serial_test::serial]
async fn a_versioned_schema_is_read_from_the_version_route_and_then_cached() {
	let (mock, _env) = start_mock(vec![(
		200,
		r#"{"openapi_schema":{"components":{"schemas":{"Input":{}}}}}"#.to_string(),
	)]);
	let provider = ReplicateMediaProvider::new();

	let schema = provider
		.discover_openapi_schema(MODEL, Some("v1"))
		.await
		.expect("versioned schema");
	assert_eq!(schema["components"]["schemas"]["Input"], json!({}));
	assert_eq!(mock.requests()[0].path, "/models/owner/model/versions/v1");

	let cached = provider
		.discover_openapi_schema(MODEL, Some("v1"))
		.await
		.expect("cached schema");
	assert_eq!(cached, schema);
	assert_eq!(mock.requests().len(), 1, "a cached schema must not be fetched again");
}

#[tokio::test]
#[serial_test::serial]
async fn a_model_response_without_a_schema_is_an_invalid_response() {
	let (mock, _env) = start_mock(vec![(200, r#"{"latest_version":{}}"#.to_string())]);
	let provider = ReplicateMediaProvider::new();

	let error = provider
		.discover_openapi_schema(MODEL, None)
		.await
		.expect_err("no schema");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. } if message == "model response did not contain an OpenAPI schema"
	));
	assert_eq!(mock.requests()[0].path, "/models/owner/model");
}

#[tokio::test]
#[serial_test::serial]
async fn a_version_with_path_characters_is_refused_before_any_request() {
	let (mock, _env) = start_mock(vec![(200, schema_reply())]);
	let provider = ReplicateMediaProvider::new();

	let error = provider
		.discover_openapi_schema(MODEL, Some("v 1"))
		.await
		.expect_err("bad version");

	assert!(matches!(
		error,
		MediaError::InvalidRequest(message)
			if message == "Replicate version contains unsupported URL path characters"
	));
	assert!(mock.requests().is_empty());
}

// --------------------------------------------------------------- submission

#[tokio::test]
#[serial_test::serial]
async fn a_versioned_submission_posts_to_the_predictions_route_with_its_controls() {
	let (mock, _env) = start_mock(vec![
		(200, r#"{"openapi_schema":{"components":{}}}"#.to_string()),
		(200, r#"{"id":"pred-42","status":"starting"}"#.to_string()),
	]);
	let provider = ReplicateMediaProvider::new();
	let mut request = ImageGenerationRequest::new("a castle").with_model(MODEL);
	request.provider_options = replicate_options(json!({
		"version": "v1",
		"webhook": "https://hooks.example.test/replicate",
		"webhook_events_filter": ["start", "completed"],
		"cancel_after": "5m"
	}));

	let operation = provider.submit_image(request).await.expect("submitted");

	assert_eq!(operation.status, OperationStatus::Queued);
	let requests = mock.requests();
	assert_eq!(requests[0].path, "/models/owner/model/versions/v1");
	assert_eq!(requests[1].method, "POST");
	assert_eq!(requests[1].path, "/predictions");
	assert_eq!(requests[1].header("cancel-after"), Some("5m"));
	let body = request_body(&mock, 1);
	assert_eq!(body["version"], json!("v1"));
	assert_eq!(body["webhook"], json!("https://hooks.example.test/replicate"));
	assert_eq!(body["webhook_events_filter"], json!(["start", "completed"]));
	assert_eq!(body["input"]["prompt"], json!("a castle"));
}

#[tokio::test]
#[serial_test::serial]
async fn a_submission_without_an_id_is_an_invalid_response() {
	let (mock, _env) = start_mock(vec![(200, schema_reply()), (200, "{}".to_string())]);
	let provider = ReplicateMediaProvider::new();

	let error = provider
		.submit_image(ImageGenerationRequest::new("a castle").with_model(MODEL))
		.await
		.expect_err("no id");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. }
			if message == "prediction submission for TextToImage returned no id"
	));
	assert_eq!(mock.requests().len(), 2);
}

#[tokio::test]
#[serial_test::serial]
async fn a_model_schema_that_forbids_extra_inputs_refuses_an_unknown_provider_field() {
	let (mock, _env) = start_mock(vec![(
		200,
		r#"{"latest_version":{"openapi_schema":{"components":{"schemas":{"Input":{"properties":{"prompt":{}},"additionalProperties":false}}}}}}"#
			.to_string(),
	)]);
	let provider = ReplicateMediaProvider::new();
	let mut request = ImageGenerationRequest::new("a castle").with_model(MODEL);
	request.provider_options = replicate_options(json!({"input": {"style": "raw"}}));

	let error = provider.submit_image(request).await.expect_err("unknown input field");

	assert!(matches!(
		error,
		MediaError::InvalidRequest(message)
			if message.contains("Replicate model schema does not define input fields: style")
	));
	assert_eq!(
		mock.requests().len(),
		1,
		"nothing may be submitted after a refused input"
	);
}

#[tokio::test]
#[serial_test::serial]
async fn an_image_edit_sends_its_sources_and_mask_and_a_partial_result_is_reported() {
	let (mock, _env) = start_mock(vec![
		(200, schema_reply()),
		(200, r#"{"id":"pred-42","status":"starting"}"#.to_string()),
	]);
	let provider = ReplicateMediaProvider::new();
	let mut request = ImageGenerationRequest::new("make the sky blue").with_model(MODEL);
	request.mode = ImageGenerationMode::Edit;
	request.source_images = vec![
		MediaSource::Url {
			url: "https://cdn.example.test/a.png".to_string(),
			media_type: None,
		},
		MediaSource::Url {
			url: "https://cdn.example.test/b.png".to_string(),
			media_type: None,
		},
	];
	request.mask = Some(MediaSource::Url {
		url: "https://cdn.example.test/mask.png".to_string(),
		media_type: None,
	});
	request.count = Some(2);
	request.seed = Some(7);
	request.negative_prompt = Some("blurry".to_string());
	request.output_format = Some(ImageFormat::Webp);

	let operation = provider.submit_image(request).await.expect("submitted");
	let body = request_body(&mock, 1);
	assert_eq!(
		body["input"]["input_images"],
		json!(["https://cdn.example.test/a.png", "https://cdn.example.test/b.png"])
	);
	assert_eq!(body["input"]["mask"], json!("https://cdn.example.test/mask.png"));
	assert_eq!(body["input"]["num_outputs"], json!(2));
	assert_eq!(body["input"]["seed"], json!(7));
	assert_eq!(body["input"]["negative_prompt"], json!("blurry"));
	assert_eq!(body["input"]["output_format"], json!("webp"));

	let handle = operation.handle.expect("handle");
	assert_eq!(handle.expected_outputs, Some(2));
	let (poll_mock, _poll_env) = start_mock(vec![(
		200,
		r#"{"id":"pred-42","status":"succeeded","output":["https://replicate.delivery/a.webp"]}"#.to_string(),
	)]);

	let operation = provider.poll_image(&handle).await.expect("polled");

	let result = operation.result.expect("result");
	assert_eq!(result.artifacts.len(), 1);
	let partial = result
		.warnings
		.iter()
		.find(|warning| warning.code == WarningCode::PartialOutput)
		.expect("partial output warning");
	assert_eq!(partial.provider_metadata, json!({"expected": 2, "actual": 1}));
	assert_eq!(poll_mock.requests()[0].path, "/predictions/pred-42");
}

#[tokio::test]
#[serial_test::serial]
async fn an_inpaint_without_a_mask_and_an_edit_without_a_source_are_refused() {
	let (mock, _env) = start_mock(vec![(200, schema_reply())]);
	let provider = ReplicateMediaProvider::new();

	let mut inpaint = ImageGenerationRequest::new("a castle").with_model(MODEL);
	inpaint.mode = ImageGenerationMode::Inpaint;
	let error = provider.submit_image(inpaint).await.expect_err("no mask");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message == "inpainting requires a mask"));

	let mut edit = ImageGenerationRequest::new("a castle").with_model(MODEL);
	edit.mode = ImageGenerationMode::Edit;
	let error = provider.submit_image(edit).await.expect_err("no source image");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message == "image edit/variation requires a source image"
	));

	assert!(
		mock.requests().is_empty(),
		"a refused request must not discover or submit"
	);
}

#[tokio::test]
#[serial_test::serial]
async fn a_video_submission_sends_every_portable_field_it_was_given() {
	let (mock, _env) = start_mock(vec![
		(200, schema_reply()),
		(200, r#"{"id":"pred-42","status":"starting"}"#.to_string()),
	]);
	let provider = ReplicateMediaProvider::new();
	let mut request = VideoGenerationRequest::new("a wave");
	request.model = MODEL.to_string();
	request.mode = VideoGenerationMode::ImageToVideo;
	request.first_frame = Some(MediaSource::Url {
		url: "https://cdn.example.test/first.png".to_string(),
		media_type: None,
	});
	request.last_frame = Some(MediaSource::Url {
		url: "https://cdn.example.test/last.png".to_string(),
		media_type: None,
	});
	request.reference_images = vec![MediaSource::Url {
		url: "https://cdn.example.test/ref.png".to_string(),
		media_type: None,
	}];
	request.count = Some(2);
	request.seed = Some(11);
	request.duration_secs = Some(5.0);
	request.negative_prompt = Some("blurry".to_string());
	request.geometry = Some(OutputGeometry::AspectRatio { width: 16, height: 9 });

	provider.submit_video(request).await.expect("submitted");

	let body = request_body(&mock, 1);
	assert_eq!(
		body["input"]["first_frame_image"],
		json!("https://cdn.example.test/first.png")
	);
	assert_eq!(
		body["input"]["last_frame_image"],
		json!("https://cdn.example.test/last.png")
	);
	assert_eq!(
		body["input"]["reference_images"],
		json!(["https://cdn.example.test/ref.png"])
	);
	assert_eq!(body["input"]["num_outputs"], json!(2));
	assert_eq!(body["input"]["seed"], json!(11));
	assert_eq!(body["input"]["duration"], json!(5.0));
	assert_eq!(body["input"]["negative_prompt"], json!("blurry"));
	assert_eq!(body["input"]["aspect_ratio"], json!("16:9"));
}

#[tokio::test]
#[serial_test::serial]
async fn a_video_duration_must_be_positive_and_a_source_video_is_needed_to_extend() {
	let (mock, _env) = start_mock(vec![(200, schema_reply())]);
	let provider = ReplicateMediaProvider::new();

	let mut negative = VideoGenerationRequest::new("a wave");
	negative.model = MODEL.to_string();
	negative.duration_secs = Some(0.0);
	let error = provider.submit_video(negative).await.expect_err("zero duration");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message == "video duration must be positive"));

	let mut extend = VideoGenerationRequest::new("a wave");
	extend.model = MODEL.to_string();
	extend.mode = VideoGenerationMode::Extend;
	let error = provider.submit_video(extend).await.expect_err("no source video");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message == "video extension/edit requires source_video"
	));

	assert!(mock.requests().is_empty());
}

#[tokio::test]
#[serial_test::serial]
async fn a_completed_video_prediction_returns_its_video_and_audio_artifacts() {
	let (_submit_mock, _submit_env) = start_mock(vec![
		(200, schema_reply()),
		(200, r#"{"id":"pred-42","status":"processing"}"#.to_string()),
	]);
	let provider = ReplicateMediaProvider::new();
	let mut request = VideoGenerationRequest::new("a wave");
	request.model = MODEL.to_string();
	let handle = provider
		.submit_video(request)
		.await
		.expect("submitted")
		.handle
		.expect("handle");

	let (poll_mock, _poll_env) = start_mock(vec![(
		200,
		r#"{"id":"pred-42","status":"succeeded","metrics":{"predict_time":8.5},"output":["https://replicate.delivery/a.mp4","https://replicate.delivery/a.mp3"]}"#
			.to_string(),
	)]);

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
		.any(|item| item.unit == UsageUnit::ComputeSeconds && item.quantity == 8.5));
	assert_eq!(poll_mock.requests()[0].method, "GET");
}

#[tokio::test]
#[serial_test::serial]
async fn cancelling_a_video_prediction_posts_the_cancel_route() {
	let (mock, _env) = start_mock(vec![(200, "{}".to_string())]);
	let provider = ReplicateMediaProvider::new();

	provider
		.cancel_video(&handle(MediaTask::TextToVideo))
		.await
		.expect("cancelled");

	let requests = mock.requests();
	assert_eq!(requests[0].method, "POST");
	assert_eq!(requests[0].path, "/predictions/pred-42/cancel");
	assert_eq!(requests[0].header("authorization"), Some("Bearer mock-key"));
}

#[tokio::test]
#[serial_test::serial]
async fn a_speech_prediction_refuses_a_blank_voice_and_selects_its_first_artifact() {
	let (mock, _env) = start_mock(vec![
		(200, schema_reply()),
		(200, r#"{"id":"pred-42","status":"starting"}"#.to_string()),
	]);
	let provider = ReplicateMediaProvider::new();

	let blank = SpeechSynthesisRequest::new("hello", "  ").with_model(MODEL);
	let error = provider.submit_speech(blank).await.expect_err("blank voice");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message == "speech voice must not be empty"));

	let mut request = SpeechSynthesisRequest::new("hello", "alloy").with_model(MODEL);
	request.output.format = AudioFormat::Mp3;
	request.speed = Some(1.5);
	let handle = provider
		.submit_speech(request)
		.await
		.expect("submitted")
		.handle
		.expect("handle");
	let body = request_body(&mock, 1);
	assert_eq!(body["input"]["text"], json!("hello"));
	assert_eq!(body["input"]["voice"], json!("alloy"));
	assert_eq!(body["input"]["speed"], json!(1.5));
	assert_eq!(body["input"]["output_format"], json!("mp3"));

	let (_poll_mock, _poll_env) = start_mock(vec![(
		200,
		r#"{"id":"pred-42","status":"succeeded","output":["https://replicate.delivery/a.mp3","https://replicate.delivery/b.mp3"]}"#
			.to_string(),
	)]);

	let operation = provider.poll_speech(&handle).await.expect("polled");

	let result = operation.result.expect("result");
	assert!(matches!(
		&result.artifact.source,
		ArtifactSource::Url(url) if url == "https://replicate.delivery/a.mp3"
	));
	assert!(result
		.warnings
		.iter()
		.any(|warning| warning.code == WarningCode::PartialOutput
			&& warning.provider_metadata == json!({"artifact_count": 2})));
}

#[tokio::test]
#[serial_test::serial]
async fn cancelling_a_speech_prediction_posts_the_cancel_route() {
	let (mock, _env) = start_mock(vec![(200, "{}".to_string())]);
	let provider = ReplicateMediaProvider::new();

	provider
		.cancel_speech(&handle(MediaTask::TextToSpeech))
		.await
		.expect("cancelled");

	assert_eq!(mock.requests()[0].path, "/predictions/pred-42/cancel");
}

#[tokio::test]
#[serial_test::serial]
async fn a_transcription_prediction_returns_its_segments_and_words() {
	let (mock, _env) = start_mock(vec![
		(200, schema_reply()),
		(200, r#"{"id":"pred-42","status":"starting"}"#.to_string()),
	]);
	let provider = ReplicateMediaProvider::new();

	let mut blank = TranscriptionRequest::new(MediaSource::Url {
		url: "https://cdn.example.test/a.wav".to_string(),
		media_type: None,
	});
	blank.model = "  ".to_string();
	let error = provider.submit_transcription(blank).await.expect_err("blank model");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message == "model must not be empty"));

	let mut request = TranscriptionRequest::new(MediaSource::Url {
		url: "https://cdn.example.test/a.wav".to_string(),
		media_type: None,
	});
	request.model = MODEL.to_string();
	request.language = Some("en".to_string());
	request.prompt = Some("a meeting".to_string());
	request.timestamp_granularities = vec![TimestampGranularity::Word];
	let handle = provider
		.submit_transcription(request)
		.await
		.expect("submitted")
		.handle
		.expect("handle");
	let body = request_body(&mock, 1);
	assert_eq!(body["input"]["audio"], json!("https://cdn.example.test/a.wav"));
	assert_eq!(body["input"]["language"], json!("en"));
	assert_eq!(body["input"]["prompt"], json!("a meeting"));
	assert_eq!(body["input"]["timestamp_granularities"], json!(["word"]));

	let (_poll_mock, _poll_env) = start_mock(vec![(
		200,
		r#"{"id":"pred-42","status":"succeeded","output":{
			"text": "hello world",
			"language": "en",
			"duration": 1.5,
			"segments": [{"start": 0.0, "end": 1.0, "text": "hello world", "speaker": "A"}],
			"words": [
				{"start": 0.0, "end": 0.5, "word": "hello"},
				{"start": 0.5, "end": 1.0, "text": "world"}
			]
		}}"#
		.to_string(),
	)]);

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
async fn a_transcription_output_without_text_is_a_failed_job_not_an_error() {
	let (_poll_mock, _poll_env) = start_mock(vec![(
		200,
		r#"{"id":"pred-42","status":"succeeded","output":{"segments":[]}}"#.to_string(),
	)]);
	let provider = ReplicateMediaProvider::new();

	let operation = provider
		.poll_transcription(&handle(MediaTask::SpeechToText))
		.await
		.expect("a finished prediction always resolves");

	assert_eq!(operation.status, OperationStatus::Failed);
	let failure = operation.error.expect("failure");
	assert_eq!(failure.category, FailureCategory::InvalidResponse);
	assert_eq!(failure.request_id.as_deref(), Some("pred-42"));
	assert!(failure.provider_metadata.get("raw_output").is_some());
}

#[tokio::test]
#[serial_test::serial]
async fn cancelling_a_transcription_prediction_posts_the_cancel_route() {
	let (mock, _env) = start_mock(vec![(200, "{}".to_string())]);
	let provider = ReplicateMediaProvider::new();

	provider
		.cancel_transcription(&handle(MediaTask::SpeechToText))
		.await
		.expect("cancelled");

	assert_eq!(mock.requests()[0].path, "/predictions/pred-42/cancel");
}
