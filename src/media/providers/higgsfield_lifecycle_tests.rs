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

//! Behaviour tests for the Higgsfield adapter beyond the submit/poll/cancel
//! paths in `higgsfield_http_tests.rs`: what each lane's descriptor promises,
//! how the submission carries a webhook and an idempotency key, which terminal
//! statuses explain themselves, and what the presigned upload refuses.

use super::*;
use crate::test_support::env::EnvGuard;
use crate::test_support::mock_http::MockHttp;

const IMAGE_MODEL: &str = "higgsfield-ai/soul";
const VIDEO_MODEL: &str = "higgsfield-ai/soul-video";

/// Start the mock and point the adapter at it. The guard restores the
/// environment when the test ends, pass or fail.
fn start_mock(replies: Vec<(u16, String)>) -> (MockHttp, EnvGuard) {
	let mock = MockHttp::start(replies);
	let env = EnvGuard::new()
		.set(API_BASE_ENV, mock.base_url())
		.set(API_KEY_ENV, "key-id:key-secret");
	(mock, env)
}

fn higgsfield_options(value: Value) -> ProviderOptions {
	let mut options = ProviderOptions::new();
	options.insert(PROVIDER.to_string(), value);
	options
}

fn request_body(mock: &MockHttp, index: usize) -> Value {
	serde_json::from_str(&mock.requests()[index].body).expect("request json")
}

fn handle(model: &str, task: MediaTask) -> JobHandle {
	JobHandle {
		provider: PROVIDER.to_string(),
		model: model.to_string(),
		task,
		remote_id: "req-9".to_string(),
		cost_estimate: None,
		warnings: Vec::new(),
		expected_outputs: None,
	}
}

fn video_request() -> VideoGenerationRequest {
	let mut request = VideoGenerationRequest::new("a wave");
	request.model = VIDEO_MODEL.to_string();
	request
}

// ------------------------------------------------------------- descriptors

#[test]
fn an_image_lane_and_a_video_lane_differ_where_the_api_does() {
	let provider = HiggsfieldMediaProvider::new();

	let image = ImageGenerationProvider::capabilities(&provider, IMAGE_MODEL);
	assert_eq!(image.provider, PROVIDER);
	assert_eq!(image.tasks, vec![MediaTask::TextToImage]);
	assert_eq!(image.input_modalities, vec![Modality::Text, Modality::Image]);
	assert_eq!(image.output_modalities, vec![Modality::Image]);
	assert_eq!(image.execution.immediate, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.persistent_jobs, CapabilitySupport::Supported);
	assert_eq!(image.execution.polling, CapabilitySupport::Supported);
	assert_eq!(image.execution.cancellation, CapabilitySupport::Supported);
	assert_eq!(image.execution.progress, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.resumable, CapabilitySupport::Supported);
	assert_eq!(image.parameters.count, CapabilitySupport::Unknown);
	assert_eq!(image.parameters.duration, CapabilitySupport::Unsupported);
	assert_eq!(image.parameters.dimensions, CapabilitySupport::Unsupported);
	assert_eq!(image.parameters.mask, CapabilitySupport::Unsupported);
	assert_eq!(image.parameters.output_format, CapabilitySupport::Unsupported);
	assert_eq!(image.provider_options_schema, Some(higgsfield_options_schema()));

	let video = VideoGenerationProvider::capabilities(&provider, VIDEO_MODEL);
	assert_eq!(video.tasks, vec![MediaTask::TextToVideo]);
	assert_eq!(
		video.input_modalities,
		vec![Modality::Text, Modality::Image, Modality::Video]
	);
	assert_eq!(video.output_modalities, vec![Modality::Video, Modality::Audio]);
	assert_eq!(video.parameters.count, CapabilitySupport::Unsupported);
	assert_eq!(video.parameters.duration, CapabilitySupport::Unknown);
}

#[test]
fn a_task_higgsfield_does_not_route_promises_image_modalities() {
	let provider = HiggsfieldMediaProvider::new();

	let descriptor = provider.descriptor(IMAGE_MODEL, MediaTask::TextToSpeech);

	assert_eq!(descriptor.input_modalities, vec![Modality::Text, Modality::Image]);
	assert_eq!(descriptor.output_modalities, vec![Modality::Image]);
}

#[test]
fn both_lanes_name_higgsfield_and_refuse_reserved_or_malformed_models() {
	let provider = HiggsfieldMediaProvider::new();

	assert_eq!(ImageGenerationProvider::name(&provider), PROVIDER);
	assert_eq!(VideoGenerationProvider::name(&provider), PROVIDER);
	assert!(ImageGenerationProvider::supports_model(&provider, IMAGE_MODEL));
	assert!(VideoGenerationProvider::supports_model(&provider, VIDEO_MODEL));

	assert!(!ImageGenerationProvider::supports_model(&provider, "requests/req-9"));
	assert!(!VideoGenerationProvider::supports_model(&provider, "soul"));
	assert!(!ImageGenerationProvider::supports_model(
		&provider,
		"higgsfield-ai/so ul"
	));
}

#[test]
fn a_model_that_collides_with_an_api_route_is_refused() {
	let error = validate_model("requests/req-9").expect_err("reserved root");

	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message == "Higgsfield model 'requests/req-9' collides with a reserved API route"
	));
}

// ------------------------------------------------------------ pure helpers

#[test]
fn a_blank_prompt_is_refused_before_anything_is_submitted() {
	let error = validate_nonempty(IMAGE_MODEL, "   ").expect_err("blank prompt");

	assert!(matches!(error, MediaError::InvalidRequest(message) if message == "prompt/text must not be empty"));
}

#[test]
fn every_video_mode_that_needs_an_input_is_refused_without_it() {
	let mut request = video_request();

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
	assert_eq!(
		task_for_image_mode(ImageGenerationMode::Variation),
		MediaTask::ImageVariation
	);
	assert_eq!(task_for_image_mode(ImageGenerationMode::Inpaint), MediaTask::Inpainting);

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
fn higgsfield_options_are_validated_before_a_request_is_built() {
	let webhook =
		parse_options(&higgsfield_options(json!({"webhook": "http://hooks.example.test"}))).expect_err("webhook");
	assert!(matches!(webhook, MediaError::InvalidRequest(message) if message.contains("Higgsfield webhook")));

	let field_map = parse_options(&higgsfield_options(json!({"field_map": {"prompt": ""}}))).expect_err("field_map");
	assert!(matches!(
		field_map,
		MediaError::InvalidRequest(message) if message == "Higgsfield field_map target names must not be empty"
	));

	let rate = parse_options(&higgsfield_options(
		json!({"cost_estimate": {"unit": "images", "usd_per_unit": -1.0}}),
	))
	.expect_err("rate");
	assert!(matches!(
		rate,
		MediaError::InvalidRequest(message) if message == "cost_estimate.usd_per_unit must be finite and non-negative"
	));

	let quantity = parse_options(&higgsfield_options(
		json!({"cost_estimate": {"unit": "images", "usd_per_unit": 1.0, "quantity": -1.0}}),
	))
	.expect_err("quantity");
	assert!(matches!(
		quantity,
		MediaError::InvalidRequest(message) if message == "cost_estimate.quantity must be finite and non-negative"
	));

	let unknown = parse_options(&higgsfield_options(json!({"extra": 1}))).expect_err("unknown key");
	assert!(matches!(
		unknown,
		MediaError::InvalidRequest(message) if message.contains("invalid Higgsfield provider options")
	));
}

#[test]
fn a_portable_field_supplied_twice_is_refused() {
	let mut options = HiggsfieldMediaOptions {
		input: serde_json::Map::from_iter([("prompt".to_string(), json!("raw"))]),
		..Default::default()
	};

	let error = insert_semantic(&mut options, "prompt", "prompt", json!("portable")).expect_err("supplied twice");

	assert!(matches!(
		error,
		MediaError::InvalidRequest(message)
			if message == "Higgsfield input field 'prompt' was supplied both portably and in provider_options.higgsfield.input"
	));
}

#[test]
fn a_duration_must_be_a_whole_number_of_seconds() {
	assert_eq!(whole_seconds(5.0).expect("whole"), 5);

	for duration in [0.0, -1.0, 5.5, f64::NAN] {
		let error = whole_seconds(duration).expect_err("not whole");
		assert!(
			matches!(
				error,
				MediaError::InvalidRequest(ref message) if message == "Higgsfield duration must be a whole number of seconds"
			),
			"{duration}: {error}"
		);
	}
}

#[test]
fn credentials_must_be_a_key_id_and_secret_pair() {
	assert!(validate_credentials("id:secret").is_ok());

	for key in ["id", "id:", ":secret", " : "] {
		let error = validate_credentials(key).expect_err("malformed credentials");
		assert!(
			matches!(
				error,
				MediaError::Authentication { ref message, .. }
					if message == "HIGGSFIELD_API_KEY must be <key_id>:<key_secret>"
			),
			"{key}: {error}"
		);
	}
}

#[test]
fn an_idempotency_key_must_be_visible_ascii_within_the_documented_length() {
	assert!(validate_idempotency_key("key-1").is_ok());

	for key in [
		"",
		"key 1",
		"key
1",
		&"k".repeat(MAX_IDEMPOTENCY_KEY_LEN + 1),
	] {
		let error = validate_idempotency_key(key).expect_err("refused key");
		assert!(
			matches!(
				error,
				MediaError::InvalidRequest(ref message)
					if message == "Higgsfield idempotency keys must be 1-255 visible ASCII characters without whitespace"
			),
			"{key:?}: {error}"
		);
	}
}

#[test]
fn a_terminal_request_status_explains_why_it_ended() {
	for (native, status, category, message) in [
		(
			"failed",
			OperationStatus::Failed,
			FailureCategory::RemoteJob,
			"generation failed",
		),
		(
			"nsfw",
			OperationStatus::Failed,
			FailureCategory::ContentPolicy,
			"content moderation rejected the input or output",
		),
		(
			"canceled",
			OperationStatus::Cancelled,
			FailureCategory::Cancelled,
			"request was canceled",
		),
	] {
		let value = json!({"status": native, "request_id": "req-9"});
		let (parsed, failure) = request_state(&value).expect("state");

		assert_eq!(parsed, status);
		let failure = failure.expect("failure");
		assert_eq!(failure.category, category);
		assert_eq!(failure.message, message);
		assert_eq!(failure.provider_code.as_deref(), Some(native));
		assert_eq!(failure.request_id.as_deref(), Some("req-9"));
	}

	let custom = json!({"status": "failed", "error": "model crashed"});
	assert_eq!(
		request_state(&custom).expect("state").1.expect("failure").message,
		"model crashed"
	);

	let unknown = request_state(&json!({"status": "thinking"})).expect_err("unknown status");
	assert!(matches!(
		unknown,
		MediaError::InvalidResponse { ref message, .. } if message == "unknown request status 'thinking'"
	));

	let missing = request_state(&json!({"request_id": "req-9"})).expect_err("no status");
	assert!(matches!(
		missing,
		MediaError::InvalidResponse { ref message, .. } if message == "request is missing status"
	));
}

#[test]
fn an_output_without_an_https_url_is_an_invalid_response() {
	let error = artifact(&json!({"url": "http://cdn.example.test/a.png"}), MediaKind::Image).expect_err("plain http");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. } if message == "output is missing an HTTPS url"
	));
}

#[test]
fn an_output_content_type_wins_over_the_url_extension() {
	let typed = artifact(
		&json!({"url": "https://cdn.example.test/a", "content_type": "image/webp"}),
		MediaKind::Image,
	)
	.expect("artifact");
	assert_eq!(typed.media_type, "image/webp");

	let inferred = artifact(&json!({"url": "https://cdn.example.test/a.mp4"}), MediaKind::Video).expect("artifact");
	assert_eq!(inferred.media_type, "video/mp4");
}

#[test]
fn a_completed_request_without_the_expected_output_is_an_invalid_response() {
	let image = image_artifacts(&json!({"images": []})).expect_err("no images");
	assert!(matches!(
		image,
		MediaError::InvalidResponse { ref message, .. } if message == "completed Higgsfield request contained no image output"
	));

	let video = video_artifacts(&json!({"status": "completed"})).expect_err("no video");
	assert!(matches!(
		video,
		MediaError::InvalidResponse { ref message, .. } if message == "completed Higgsfield request contained no video output"
	));
}

#[test]
fn an_images_rate_prices_the_normalized_output_count() {
	let mut warnings = Vec::new();
	let estimate = CostEstimate {
		unit: UsageUnit::Images,
		usd_per_unit: 0.25,
		quantity: None,
	};

	let usage = request_usage(Some(&estimate), Some(3.0), &mut warnings);

	assert_eq!(usage.estimated_cost, Some(0.75));
	assert_eq!(usage.line_items.len(), 1);
	assert!(warnings.is_empty());

	let mut warnings = Vec::new();
	let usage = request_usage(None, None, &mut warnings);
	assert_eq!(usage.estimated_cost, None);
	assert!(warnings
		.iter()
		.any(|warning| warning.code == WarningCode::CostUnavailable));
}

// --------------------------------------------------------------- submission

#[tokio::test]
#[serial_test::serial]
async fn a_webhook_and_an_idempotency_key_reach_the_wire() {
	let (mock, _env) = start_mock(vec![(200, r#"{"request_id":"req-9","status":"queued"}"#.to_string())]);
	let provider = HiggsfieldMediaProvider::new();
	let mut request = ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL);
	request.provider_options = higgsfield_options(json!({"webhook": "https://hooks.example.test/hf"}));
	request.request_options.idempotency_key = Some("key-1".to_string());

	provider.submit_image(request).await.expect("submitted");

	let requests = mock.requests();
	assert!(requests[0]
		.path
		.contains("hf_webhook=https%3A%2F%2Fhooks.example.test%2Fhf"));
	assert_eq!(requests[0].header("idempotency-key"), Some("key-1"));
}

#[tokio::test]
#[serial_test::serial]
async fn an_invalid_idempotency_key_is_refused_before_any_request() {
	let (mock, _env) = start_mock(vec![(200, r#"{"request_id":"req-9"}"#.to_string())]);
	let provider = HiggsfieldMediaProvider::new();
	let mut request = ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL);
	request.request_options.idempotency_key = Some("key 1".to_string());

	let error = provider.submit_image(request).await.expect_err("whitespace key");

	assert!(matches!(error, MediaError::InvalidRequest(message) if message.contains("idempotency keys")));
	assert!(mock.requests().is_empty());
}

#[tokio::test]
#[serial_test::serial]
async fn a_submission_without_a_request_id_is_an_invalid_response() {
	let (mock, _env) = start_mock(vec![(200, r#"{"status":"queued"}"#.to_string())]);
	let provider = HiggsfieldMediaProvider::new();

	let error = provider
		.submit_image(ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL))
		.await
		.expect_err("no request id");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. } if message == "submission returned no request_id"
	));
	assert_eq!(mock.requests().len(), 1);
}

#[tokio::test]
#[serial_test::serial]
async fn an_unfunded_balance_is_reported_as_insufficient_credits() {
	let (_mock, _env) = start_mock(vec![(403, r#"{"detail":"insufficient credits"}"#.to_string())]);
	let provider = HiggsfieldMediaProvider::new();

	let error = provider
		.submit_image(ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL))
		.await
		.expect_err("unfunded balance");

	assert!(
		matches!(error, MediaError::InsufficientCredits { ref provider, ref message }
			if provider == PROVIDER && message.contains("insufficient credits")),
		"{error}"
	);
}

#[tokio::test]
#[serial_test::serial]
async fn a_media_source_must_be_an_https_url_or_inline_media() {
	let (mock, _env) = start_mock(vec![(200, r#"{"request_id":"req-9"}"#.to_string())]);
	let provider = HiggsfieldMediaProvider::new();

	let mut edit = ImageGenerationRequest::new("make the sky blue").with_model(IMAGE_MODEL);
	edit.mode = ImageGenerationMode::Edit;
	edit.source_images = vec![MediaSource::ProviderFile {
		id: "file-1".to_string(),
		media_type: None,
	}];
	let error = provider.submit_image(edit).await.expect_err("provider file");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message)
			if message == "Higgsfield media sources must be HTTPS URLs, inline bytes, or local files"
	));

	let mut plain = ImageGenerationRequest::new("make the sky blue").with_model(IMAGE_MODEL);
	plain.mode = ImageGenerationMode::Edit;
	plain.source_images = vec![MediaSource::Url {
		url: "http://cdn.example.test/a.png".to_string(),
		media_type: None,
	}];
	let error = provider.submit_image(plain).await.expect_err("plain http source");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("Higgsfield media source URL")
	));

	assert!(
		mock.requests().is_empty(),
		"a refused source must not be uploaded or submitted"
	);
}

#[tokio::test]
#[serial_test::serial]
async fn an_upload_ticket_without_the_expected_fields_is_an_invalid_response() {
	for (ticket, expected) in [
		("{}", "upload URL response is missing upload_url"),
		(
			r#"{"upload_url":"https://storage.example.test/up"}"#,
			"upload URL response is missing public_url",
		),
		(
			r#"{"upload_url":"http://storage.example.test/up","public_url":"https://storage.example.test/f"}"#,
			"Higgsfield upload_url must be an HTTPS URL",
		),
		(
			r#"{"upload_url":"https://storage.example.test/up","public_url":"http://storage.example.test/f"}"#,
			"Higgsfield public_url must be an HTTPS URL",
		),
		(
			r#"{"upload_url":"https://storage.example.test/up","public_url":"https://storage.example.test/f"}"#,
			"upload URL response is missing upload_headers",
		),
		(
			r#"{"upload_url":"https://storage.example.test/up","public_url":"https://storage.example.test/f","upload_headers":{"X-Amz":1}}"#,
			"upload header 'X-Amz' is not a string",
		),
	] {
		let (mock, _env) = start_mock(vec![(200, ticket.to_string())]);
		let provider = HiggsfieldMediaProvider::new();
		let mut request = ImageGenerationRequest::new("make the sky blue").with_model(IMAGE_MODEL);
		request.mode = ImageGenerationMode::Edit;
		request.source_images = vec![MediaSource::Bytes {
			data: b"png-bytes".to_vec(),
			media_type: "image/png".to_string(),
		}];

		let error = provider.submit_image(request).await.expect_err("refused ticket");
		let message = format!("{error}");
		assert!(message.contains(expected), "{ticket}: {message}");

		let requests = mock.requests();
		assert_eq!(requests.len(), 1, "only the upload URL request may be sent: {ticket}");
		assert_eq!(requests[0].path, "/files/generate-upload-url");
		assert_eq!(request_body(&mock, 0)["content_type"], json!("image/png"));
	}
}

#[tokio::test]
#[serial_test::serial]
async fn portable_parameters_higgsfield_does_not_document_follow_the_policy() {
	let (mock, _env) = start_mock(vec![
		(200, r#"{"request_id":"req-9","status":"queued"}"#.to_string()),
		(200, r#"{"request_id":"req-10","status":"queued"}"#.to_string()),
	]);
	let provider = HiggsfieldMediaProvider::new();

	let mut strict = ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL);
	strict.geometry = Some(OutputGeometry::Dimensions {
		width: 1024,
		height: 768,
	});
	strict.output_format = Some(ImageFormat::Webp);
	let error = provider.submit_image(strict).await.expect_err("strict policy");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, .. } if parameter == "dimensions"
	));
	assert!(mock.requests().is_empty(), "a refused request must not be submitted");

	let mut lenient = ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL);
	lenient.output_format = Some(ImageFormat::Webp);
	lenient.request_options.unsupported_parameter_policy = UnsupportedParameterPolicy::WarnAndDrop;
	let operation = provider.submit_image(lenient).await.expect("warn and drop");
	let warnings = operation.handle.expect("handle").warnings;
	assert!(warnings
		.iter()
		.any(|warning| warning.code == WarningCode::UnsupportedParameterDropped
			&& warning.parameter.as_deref() == Some("output_format")));
	assert!(request_body(&mock, 0).get("output_format").is_none());
}

#[tokio::test]
#[serial_test::serial]
async fn a_video_submission_sends_every_portable_field_it_was_given() {
	let (mock, _env) = start_mock(vec![(200, r#"{"request_id":"req-9","status":"queued"}"#.to_string())]);
	let provider = HiggsfieldMediaProvider::new();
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
	request.reference_images = vec![MediaSource::Url {
		url: "https://cdn.example.test/ref.png".to_string(),
		media_type: None,
	}];
	request.source_video = Some(MediaSource::Url {
		url: "https://cdn.example.test/in.mp4".to_string(),
		media_type: None,
	});
	request.duration_secs = Some(5.0);
	request.seed = Some(11);
	request.negative_prompt = Some("blurry".to_string());
	request.geometry = Some(OutputGeometry::AspectRatio { width: 16, height: 9 });

	provider.submit_video(request).await.expect("submitted");

	let body = request_body(&mock, 0);
	assert_eq!(body["prompt"], json!("a wave"));
	assert_eq!(body["duration"], json!(5));
	assert_eq!(body["seed"], json!(11));
	assert_eq!(body["negative_prompt"], json!("blurry"));
	assert_eq!(body["aspect_ratio"], json!("16:9"));
	assert_eq!(body["image_url"], json!("https://cdn.example.test/first.png"));
	assert_eq!(body["end_image_url"], json!("https://cdn.example.test/last.png"));
	assert_eq!(body["image_urls"], json!(["https://cdn.example.test/ref.png"]));
	assert_eq!(body["video_url"], json!("https://cdn.example.test/in.mp4"));
}

#[tokio::test]
#[serial_test::serial]
async fn a_fractional_video_duration_is_refused_before_anything_is_sent() {
	let (mock, _env) = start_mock(vec![(200, r#"{"request_id":"req-9"}"#.to_string())]);
	let provider = HiggsfieldMediaProvider::new();
	let mut request = video_request();
	request.duration_secs = Some(5.5);

	let error = provider.submit_video(request).await.expect_err("fractional duration");

	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message == "Higgsfield duration must be a whole number of seconds"
	));
	assert!(mock.requests().is_empty());
}

#[tokio::test]
#[serial_test::serial]
async fn a_completed_video_request_returns_its_video_artifact() {
	let (mock, _env) = start_mock(vec![(
		200,
		r#"{"status":"completed","request_id":"req-9","video":{"url":"https://cdn.example.test/a.mp4"}}"#.to_string(),
	)]);
	let provider = HiggsfieldMediaProvider::new();

	let operation = provider
		.poll_video(&handle(VIDEO_MODEL, MediaTask::TextToVideo))
		.await
		.expect("polled");

	assert_eq!(operation.status, OperationStatus::Succeeded);
	let result = operation.result.expect("result");
	assert_eq!(result.artifacts.len(), 1);
	assert_eq!(result.artifacts[0].kind, MediaKind::Video);
	assert_eq!(result.artifacts[0].media_type, "video/mp4");
	assert_eq!(operation.provider_metadata["native_status"], json!("completed"));
	assert_eq!(mock.requests()[0].path, "/requests/req-9/status");
}

#[tokio::test]
#[serial_test::serial]
async fn a_content_policy_rejection_is_a_failed_job_with_its_reason() {
	let (mock, _env) = start_mock(vec![(200, r#"{"status":"nsfw","request_id":"req-9"}"#.to_string())]);
	let provider = HiggsfieldMediaProvider::new();

	let operation = provider
		.poll_video(&handle(VIDEO_MODEL, MediaTask::TextToVideo))
		.await
		.expect("polled");

	assert_eq!(operation.status, OperationStatus::Failed);
	let failure = operation.error.expect("failure");
	assert_eq!(failure.category, FailureCategory::ContentPolicy);
	assert_eq!(failure.message, "content moderation rejected the input or output");
	assert_eq!(mock.requests().len(), 1);
}

#[tokio::test]
#[serial_test::serial]
async fn a_completed_video_request_without_a_video_is_a_failed_job_not_an_error() {
	let (_mock, _env) = start_mock(vec![(
		200,
		r#"{"status":"completed","request_id":"req-9"}"#.to_string(),
	)]);
	let provider = HiggsfieldMediaProvider::new();

	let operation = provider
		.poll_video(&handle(VIDEO_MODEL, MediaTask::TextToVideo))
		.await
		.expect("a finished request always resolves");

	assert_eq!(operation.status, OperationStatus::Failed);
	assert_eq!(
		operation.error.expect("failure").category,
		FailureCategory::InvalidResponse
	);
}

#[tokio::test]
#[serial_test::serial]
async fn cancelling_a_video_request_posts_the_cancel_route() {
	let (mock, _env) = start_mock(vec![(200, "{}".to_string())]);
	let provider = HiggsfieldMediaProvider::new();

	provider
		.cancel_video(&handle(VIDEO_MODEL, MediaTask::TextToVideo))
		.await
		.expect("cancelled");

	let requests = mock.requests();
	assert_eq!(requests[0].method, "POST");
	assert_eq!(requests[0].path, "/requests/req-9/cancel");
	assert_eq!(requests[0].header("authorization"), Some("Key key-id:key-secret"));
}

#[tokio::test]
#[serial_test::serial]
async fn a_partial_image_result_warns_about_the_missing_outputs() {
	let (mock, _env) = start_mock(vec![(
		200,
		r#"{"status":"completed","request_id":"req-9","images":[{"url":"https://cdn.example.test/a.png"}]}"#
			.to_string(),
	)]);
	let provider = HiggsfieldMediaProvider::new();
	let mut job = handle(IMAGE_MODEL, MediaTask::TextToImage);
	job.expected_outputs = Some(2);

	let operation = provider.poll_image(&job).await.expect("polled");

	let result = operation.result.expect("result");
	assert_eq!(result.artifacts.len(), 1);
	let partial = result
		.warnings
		.iter()
		.find(|warning| warning.code == WarningCode::PartialOutput)
		.expect("partial output warning");
	assert_eq!(partial.provider_metadata, json!({"expected": 2, "actual": 1}));
	assert_eq!(mock.requests()[0].path, "/requests/req-9/status");
}
