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

//! Behaviour tests for the Runway adapter beyond the image endpoint tests in
//! `runway_http_tests.rs` and the parser cases in `runway.rs`: what each
//! lane's descriptor promises, how the two video endpoints are shaped, which
//! task outputs become artifacts, and what a task response must contain.

use super::*;
use crate::test_support::env::EnvGuard;
use crate::test_support::mock_http::MockHttp;

const MODEL: &str = "gen4_turbo";

/// Start the mock and point the adapter at it. The guard restores the
/// environment when the test ends, pass or fail.
fn start_mock(replies: Vec<(u16, String)>) -> (MockHttp, EnvGuard) {
	let mock = MockHttp::start(replies);
	let env = EnvGuard::new()
		.set(API_BASE_ENV, mock.base_url())
		.set(API_KEY_ENV, "mock-key");
	(mock, env)
}

fn image_request() -> ImageGenerationRequest {
	let mut request = ImageGenerationRequest::new("a castle").with_model(MODEL);
	request.geometry = Some(OutputGeometry::AspectRatio {
		width: 1280,
		height: 720,
	});
	request
}

fn video_request() -> VideoGenerationRequest {
	let mut request = VideoGenerationRequest::new("a wave");
	request.model = MODEL.to_string();
	request.geometry = Some(OutputGeometry::AspectRatio {
		width: 1280,
		height: 720,
	});
	request
}

fn handle(task: MediaTask) -> JobHandle {
	JobHandle {
		provider: PROVIDER.to_string(),
		model: MODEL.to_string(),
		task,
		remote_id: "task-1".to_string(),
		cost_estimate: None,
		warnings: Vec::new(),
		expected_outputs: None,
	}
}

fn request_body(mock: &MockHttp, index: usize) -> Value {
	serde_json::from_str(&mock.requests()[index].body).expect("request json")
}

// ------------------------------------------------------------- descriptors

#[test]
fn an_image_lane_and_a_video_lane_differ_where_the_api_does() {
	let provider = RunwayMediaProvider::new();

	let image = ImageGenerationProvider::capabilities(&provider, MODEL);
	assert_eq!(image.provider, PROVIDER);
	assert_eq!(image.model, MODEL);
	assert_eq!(image.tasks, vec![MediaTask::TextToImage]);
	assert_eq!(image.input_modalities, vec![Modality::Text, Modality::Image]);
	assert_eq!(image.output_modalities, vec![Modality::Image]);
	assert_eq!(image.execution.immediate, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.persistent_jobs, CapabilitySupport::Supported);
	assert_eq!(image.execution.polling, CapabilitySupport::Supported);
	assert_eq!(image.execution.cancellation, CapabilitySupport::Supported);
	assert_eq!(image.execution.progress, CapabilitySupport::Supported);
	assert_eq!(image.execution.webhooks, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.binary_streaming, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.resumable, CapabilitySupport::Supported);
	assert_eq!(image.parameters.seed, CapabilitySupport::Supported);
	assert_eq!(image.parameters.dimensions, CapabilitySupport::Supported);
	assert_eq!(image.parameters.aspect_ratio, CapabilitySupport::Supported);
	assert_eq!(image.parameters.duration, CapabilitySupport::Unsupported);
	assert_eq!(image.parameters.count, CapabilitySupport::Unsupported);
	assert_eq!(image.parameters.mask, CapabilitySupport::Unsupported);
	assert_eq!(image.parameters.output_format, CapabilitySupport::Unsupported);
	assert_eq!(image.provider_options_schema, Some(runway_options_schema()));

	let video = VideoGenerationProvider::capabilities(&provider, MODEL);
	assert_eq!(video.tasks, vec![MediaTask::TextToVideo]);
	assert_eq!(video.input_modalities, vec![Modality::Text, Modality::Image]);
	assert_eq!(video.output_modalities, vec![Modality::Video, Modality::Audio]);
	assert_eq!(video.parameters.duration, CapabilitySupport::Supported);
}

#[test]
fn every_routed_image_and_video_task_promises_its_own_modalities() {
	let provider = RunwayMediaProvider::new();

	for task in [MediaTask::TextToImage, MediaTask::ImageEdit, MediaTask::ImageVariation] {
		let descriptor = provider.descriptor(MODEL, task);
		assert_eq!(descriptor.input_modalities, vec![Modality::Text, Modality::Image]);
		assert_eq!(descriptor.output_modalities, vec![Modality::Image]);
		assert_eq!(descriptor.parameters.duration, CapabilitySupport::Unsupported);
	}

	for task in [MediaTask::TextToVideo, MediaTask::ImageToVideo] {
		let descriptor = provider.descriptor(MODEL, task);
		assert_eq!(descriptor.output_modalities, vec![Modality::Video, Modality::Audio]);
		assert_eq!(descriptor.parameters.duration, CapabilitySupport::Supported);
	}

	let unrouted = provider.descriptor(MODEL, MediaTask::TextToSpeech);
	assert!(unrouted.input_modalities.is_empty());
	assert!(unrouted.output_modalities.is_empty());
}

#[test]
fn both_lanes_name_runway_and_refuse_malformed_models() {
	let provider = RunwayMediaProvider::new();

	assert_eq!(ImageGenerationProvider::name(&provider), PROVIDER);
	assert_eq!(VideoGenerationProvider::name(&provider), PROVIDER);
	assert!(ImageGenerationProvider::supports_model(&provider, MODEL));
	assert!(VideoGenerationProvider::supports_model(&provider, MODEL));

	for model in [
		"",
		"   ",
		&"m".repeat(129),
		"gen4
turbo",
		"gen4
turbo",
	] {
		assert!(!ImageGenerationProvider::supports_model(&provider, model), "{model:?}");
		assert!(!VideoGenerationProvider::supports_model(&provider, model), "{model:?}");
	}
}

// ------------------------------------------------------------ pure helpers

#[test]
fn a_blank_prompt_is_refused_before_anything_is_sent() {
	let error = validate_nonempty(MODEL, "   ").expect_err("blank prompt");

	assert!(matches!(error, MediaError::InvalidRequest(message) if message == "prompt/text must not be empty"));
}

#[test]
fn each_image_mode_maps_to_the_task_that_names_it() {
	assert_eq!(
		task_for_image_mode(ImageGenerationMode::Generate),
		MediaTask::TextToImage
	);
	assert_eq!(task_for_image_mode(ImageGenerationMode::Edit), MediaTask::ImageEdit);
	assert_eq!(
		task_for_image_mode(ImageGenerationMode::Variation),
		MediaTask::ImageVariation
	);
	assert_eq!(task_for_image_mode(ImageGenerationMode::Inpaint), MediaTask::Inpainting);
}

#[test]
fn an_unknown_extension_falls_back_to_the_requested_kind() {
	assert_eq!(default_media_type(MediaKind::Image), "image/*");
	assert_eq!(default_media_type(MediaKind::Video), "video/*");
	assert_eq!(default_media_type(MediaKind::Audio), "audio/*");
}

#[test]
fn an_images_rate_prices_the_normalized_output_count() {
	let mut warnings = Vec::new();
	let estimate = CostEstimate {
		unit: UsageUnit::Images,
		usd_per_unit: 0.25,
		quantity: None,
	};

	let usage = task_usage(Some(&estimate), Some(2.0), &mut warnings);

	assert_eq!(usage.estimated_cost, Some(0.5));
	assert_eq!(usage.line_items.len(), 1);
	assert!(warnings.is_empty());

	let mut warnings = Vec::new();
	let usage = task_usage(None, None, &mut warnings);
	assert_eq!(usage.estimated_cost, None);
	assert!(warnings
		.iter()
		.any(|warning| warning.code == WarningCode::CostUnavailable));
}

#[test]
fn an_idempotency_key_is_only_warned_about_under_the_lenient_policy() {
	let lenient = RequestOptions {
		idempotency_key: Some("key-1".to_string()),
		unsupported_parameter_policy: UnsupportedParameterPolicy::WarnAndDrop,
		..RequestOptions::default()
	};
	let warnings = request_warnings(&lenient);
	assert_eq!(warnings.len(), 1);
	assert_eq!(warnings[0].code, WarningCode::UnsupportedParameterDropped);
	assert_eq!(
		warnings[0].parameter.as_deref(),
		Some("request_options.idempotency_key")
	);

	let strict = RequestOptions {
		idempotency_key: Some("key-1".to_string()),
		..RequestOptions::default()
	};
	assert!(request_warnings(&strict).is_empty());
	assert!(request_warnings(&RequestOptions::default()).is_empty());
}

#[test]
fn the_options_schema_is_closed_and_lists_every_documented_field() {
	let schema = runway_options_schema();

	assert_eq!(schema["type"], json!("object"));
	assert_eq!(schema["additionalProperties"], json!(false));
	let properties = schema["properties"].as_object().expect("properties");
	assert_eq!(properties.len(), 2);
	for field in ["body", "cost_estimate"] {
		assert!(properties.contains_key(field), "missing {field}");
	}
}

#[test]
fn only_https_string_outputs_become_artifacts() {
	let value = json!({
		"status": "SUCCEEDED",
		"output": [
			"http://cdn.example.test/plain.png",
			{"url": "https://cdn.example.test/object.png"},
			42,
			"https://cdn.example.test/good.png"
		]
	});

	let artifacts = collect_artifacts(&value, MediaKind::Image).expect("artifacts");

	assert_eq!(artifacts.len(), 1);
	assert_eq!(artifacts[0].media_type, "image/png");
	assert!(matches!(
		&artifacts[0].source,
		ArtifactSource::Url(url) if url == "https://cdn.example.test/good.png"
	));

	let missing = collect_artifacts(&json!({"status": "SUCCEEDED"}), MediaKind::Image).expect_err("no output array");
	assert!(matches!(
		missing,
		MediaError::InvalidResponse { ref message, .. } if message == "succeeded task has no output array"
	));
}

// --------------------------------------------------------------- requests

#[tokio::test]
#[serial_test::serial]
async fn a_submission_without_a_task_id_is_an_invalid_response() {
	let (mock, _env) = start_mock(vec![(200, r#"{"status":"PENDING"}"#.to_string())]);
	let provider = RunwayMediaProvider::new();

	let error = provider.submit_image(image_request()).await.expect_err("no id");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. } if message == "task submission returned no id"
	));
	assert_eq!(mock.requests().len(), 1);
}

#[tokio::test]
#[serial_test::serial]
async fn an_image_request_carries_its_reference_images() {
	let (mock, _env) = start_mock(vec![(200, r#"{"id":"task-1"}"#.to_string())]);
	let provider = RunwayMediaProvider::new();
	let mut request = image_request();
	request.mode = ImageGenerationMode::Edit;
	request.source_images = vec![
		MediaSource::Bytes {
			data: b"png-bytes".to_vec(),
			media_type: "image/png".to_string(),
		},
		MediaSource::Url {
			url: "https://cdn.example.test/ref.png".to_string(),
			media_type: None,
		},
	];

	let operation = provider.submit_image(request).await.expect("task submitted");

	assert_eq!(operation.handle.expect("handle").task, MediaTask::ImageEdit);
	let body = request_body(&mock, 0);
	let references = body["referenceImages"].as_array().expect("referenceImages");
	assert_eq!(references.len(), 2);
	assert!(
		references[0]["uri"]
			.as_str()
			.expect("uri")
			.starts_with("data:image/png;base64,"),
		"{:?}",
		references[0]
	);
	assert_eq!(references[1]["uri"], json!("https://cdn.example.test/ref.png"));
}

#[tokio::test]
#[serial_test::serial]
async fn a_text_to_video_request_posts_the_dated_contract_body() {
	let (mock, _env) = start_mock(vec![(200, r#"{"id":"task-1"}"#.to_string())]);
	let provider = RunwayMediaProvider::new();
	let mut request = video_request();
	request.duration_secs = Some(5.0);
	request.seed = Some(11);

	let operation = provider.submit_video(request).await.expect("task submitted");

	let handle = operation.handle.expect("handle");
	assert_eq!(handle.task, MediaTask::TextToVideo);
	assert_eq!(handle.remote_id, "task-1");

	let requests = mock.requests();
	assert_eq!(requests[0].path, "/text_to_video");
	assert_eq!(requests[0].header("x-runway-version"), Some(API_VERSION));
	let body = request_body(&mock, 0);
	assert_eq!(body["model"], json!(MODEL));
	assert_eq!(body["promptText"], json!("a wave"));
	assert_eq!(body["ratio"], json!("1280:720"));
	assert_eq!(body["duration"], json!(5));
	assert_eq!(body["seed"], json!(11));
	assert!(body.get("promptImage").is_none());
}

#[tokio::test]
#[serial_test::serial]
async fn an_image_to_video_request_sends_the_first_and_last_frame() {
	let (mock, _env) = start_mock(vec![(200, r#"{"id":"task-1"}"#.to_string())]);
	let provider = RunwayMediaProvider::new();
	let mut request = video_request();
	request.mode = VideoGenerationMode::ImageToVideo;
	request.first_frame = Some(MediaSource::Url {
		url: "https://cdn.example.test/first.png".to_string(),
		media_type: None,
	});
	request.last_frame = Some(MediaSource::Url {
		url: "https://cdn.example.test/last.png".to_string(),
		media_type: None,
	});

	let operation = provider.submit_video(request).await.expect("task submitted");

	assert_eq!(operation.handle.expect("handle").task, MediaTask::ImageToVideo);
	assert_eq!(mock.requests()[0].path, "/image_to_video");
	assert_eq!(
		request_body(&mock, 0)["promptImage"],
		json!([
			{"uri": "https://cdn.example.test/first.png", "position": "first"},
			{"uri": "https://cdn.example.test/last.png", "position": "last"}
		])
	);
}

#[tokio::test]
#[serial_test::serial]
async fn a_first_frame_without_a_last_frame_is_sent_as_a_bare_uri() {
	let (mock, _env) = start_mock(vec![(200, r#"{"id":"task-1"}"#.to_string())]);
	let provider = RunwayMediaProvider::new();
	let mut request = video_request();
	request.mode = VideoGenerationMode::ImageToVideo;
	request.first_frame = Some(MediaSource::Url {
		url: "https://cdn.example.test/first.png".to_string(),
		media_type: None,
	});

	provider.submit_video(request).await.expect("task submitted");

	assert_eq!(
		request_body(&mock, 0)["promptImage"],
		json!("https://cdn.example.test/first.png")
	);
}

#[tokio::test]
#[serial_test::serial]
async fn a_completed_video_task_returns_its_video_artifact() {
	let (mock, _env) = start_mock(vec![(
		200,
		r#"{"id":"task-1","status":"SUCCEEDED","progress":1,"output":["https://cdn.example.test/a.mp4"]}"#.to_string(),
	)]);
	let provider = RunwayMediaProvider::new();

	let operation = provider
		.poll_video(&handle(MediaTask::TextToVideo))
		.await
		.expect("task polled");

	assert_eq!(operation.status, OperationStatus::Succeeded);
	assert_eq!(operation.progress, Some(1.0));
	let result = operation.result.expect("result");
	assert_eq!(result.artifacts.len(), 1);
	assert_eq!(result.artifacts[0].kind, MediaKind::Video);
	assert_eq!(result.artifacts[0].media_type, "video/mp4");
	assert_eq!(operation.provider_metadata["native_status"], json!("SUCCEEDED"));
	assert_eq!(mock.requests()[0].path, "/tasks/task-1");
}

#[tokio::test]
#[serial_test::serial]
async fn a_succeeded_video_task_with_no_usable_output_is_a_failed_job() {
	let (_mock, _env) = start_mock(vec![(
		200,
		r#"{"id":"task-1","status":"SUCCEEDED","output":["http://cdn.example.test/a.mp4"]}"#.to_string(),
	)]);
	let provider = RunwayMediaProvider::new();

	let operation = provider
		.poll_video(&handle(MediaTask::TextToVideo))
		.await
		.expect("a finished task always resolves");

	assert_eq!(operation.status, OperationStatus::Failed);
	let error = operation.error.expect("failure");
	assert_eq!(error.category, FailureCategory::InvalidResponse);
	assert_eq!(error.request_id.as_deref(), Some("task-1"));
}

#[tokio::test]
#[serial_test::serial]
async fn a_running_video_task_reports_progress_without_a_result() {
	let (mock, _env) = start_mock(vec![(
		200,
		r#"{"id":"task-1","status":"RUNNING","progress":0.4}"#.to_string(),
	)]);
	let provider = RunwayMediaProvider::new();

	let operation = provider
		.poll_video(&handle(MediaTask::TextToVideo))
		.await
		.expect("task polled");

	assert_eq!(operation.status, OperationStatus::Running);
	assert_eq!(operation.progress, Some(0.4));
	assert!(operation.result.is_none());
	assert!(operation.error.is_none());
	assert_eq!(mock.requests().len(), 1);
}

#[tokio::test]
#[serial_test::serial]
async fn an_images_rate_prices_a_polled_image_task() {
	let (_mock, _env) = start_mock(vec![(
		200,
		r#"{"id":"task-1","status":"SUCCEEDED","output":["https://cdn.example.test/a.png","https://cdn.example.test/b.png"]}"#
			.to_string(),
	)]);
	let provider = RunwayMediaProvider::new();
	let mut job = handle(MediaTask::TextToImage);
	job.cost_estimate = Some(CostEstimate {
		unit: UsageUnit::Images,
		usd_per_unit: 0.25,
		quantity: None,
	});

	let operation = provider.poll_image(&job).await.expect("task polled");

	let result = operation.result.expect("result");
	assert_eq!(result.artifacts.len(), 2);
	let usage = result.usage.expect("usage");
	assert_eq!(usage.estimated_cost, Some(0.5));
	assert_eq!(usage.line_items[0].quantity, 2.0);
	assert!(result.warnings.is_empty());
}

#[tokio::test]
#[serial_test::serial]
async fn cancelling_a_video_task_deletes_it() {
	let (mock, _env) = start_mock(vec![(200, "{}".to_string())]);
	let provider = RunwayMediaProvider::new();

	provider
		.cancel_video(&handle(MediaTask::ImageToVideo))
		.await
		.expect("task cancelled");

	let requests = mock.requests();
	assert_eq!(requests[0].method, "DELETE");
	assert_eq!(requests[0].path, "/tasks/task-1");
	assert_eq!(requests[0].header("authorization"), Some("Bearer mock-key"));
}

#[tokio::test]
#[serial_test::serial]
async fn a_task_that_runway_does_not_route_for_a_lane_is_refused_before_any_request() {
	let (mock, _env) = start_mock(vec![(200, "{}".to_string())]);
	let provider = RunwayMediaProvider::new();

	let error = provider
		.poll_video(&handle(MediaTask::TextToImage))
		.await
		.expect_err("wrong lane");

	assert!(
		matches!(
			error,
			MediaError::WrongJobHandle { ref expected_provider, expected_task }
				if expected_provider == PROVIDER && expected_task == MediaTask::TextToVideo
		),
		"{error}"
	);
	assert!(mock.requests().is_empty());
}
