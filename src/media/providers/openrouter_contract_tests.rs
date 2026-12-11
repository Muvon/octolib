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

//! Contract tests for the OpenRouter media adapter: what each task's
//! descriptor promises, which portable parameters are refused, the wire shape
//! of every request body, how a queued video job is polled, and what a
//! response without a cost is allowed to claim.

use super::*;
use crate::test_support::env::EnvGuard;
use crate::test_support::mock_http::MockHttp;
use std::io::{Read as _, Write as _};

fn start_mock(replies: Vec<(u16, String)>) -> (MockHttp, EnvGuard) {
	start_mock_with_headers(replies, Vec::new())
}

fn start_mock_with_headers(replies: Vec<(u16, String)>, headers: Vec<(String, String)>) -> (MockHttp, EnvGuard) {
	let mock = MockHttp::start_with_headers(replies, headers);
	let env = EnvGuard::new()
		.set(API_BASE_ENV, mock.base_url())
		.set(API_KEY_ENV, "mock-key");
	(mock, env)
}

/// Answer one connection with `reply`, then close. Used where the mock's
/// fixed JSON framing cannot express the response (no Content-Type).
fn serve_raw(reply: &'static [u8]) -> String {
	let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
	let address = listener.local_addr().expect("local addr");
	std::thread::spawn(move || {
		if let Ok((mut stream, _)) = listener.accept() {
			let mut received = Vec::new();
			let mut buffer = [0_u8; 2048];
			loop {
				match stream.read(&mut buffer) {
					Ok(0) | Err(_) => break,
					Ok(read) => received.extend_from_slice(&buffer[..read]),
				}
				if received.windows(4).any(|window| window == b"\r\n\r\n") {
					break;
				}
			}
			let _ = stream.write_all(reply);
			let _ = stream.flush();
		}
	});
	format!("http://{address}")
}

fn handle(task: MediaTask, remote_id: &str) -> JobHandle {
	JobHandle {
		provider: PROVIDER.to_string(),
		model: "owner/model".to_string(),
		task,
		remote_id: remote_id.to_string(),
		cost_estimate: None,
		warnings: Vec::new(),
		expected_outputs: None,
	}
}

fn openrouter_options(value: Value) -> ProviderOptions {
	let mut options = ProviderOptions::new();
	options.insert(PROVIDER.to_string(), value);
	options
}

fn image_request(model: &str, prompt: &str) -> ImageGenerationRequest {
	ImageGenerationRequest::new(prompt).with_model(model)
}

fn video_request(model: &str, prompt: &str) -> VideoGenerationRequest {
	let mut request = VideoGenerationRequest::new(prompt);
	request.model = model.to_string();
	request
}

fn speech_request(model: &str, text: &str) -> SpeechSynthesisRequest {
	SpeechSynthesisRequest::new(text, "alloy").with_model(model)
}

fn transcription_request(model: &str) -> TranscriptionRequest {
	let mut request = TranscriptionRequest::new(MediaSource::Bytes {
		data: b"audio-bytes".to_vec(),
		media_type: "audio/wav".to_string(),
	});
	request.model = model.to_string();
	request
}

fn request_body(mock: &MockHttp, index: usize) -> Value {
	serde_json::from_str(&mock.requests()[index].body).expect("request json")
}

// --------------------------------------------------------------- descriptors

#[test]
fn a_video_descriptor_promises_a_persistent_pollable_job_and_no_cancellation() {
	let provider = OpenRouterMediaProvider::new();
	let capabilities = VideoGenerationProvider::capabilities(&provider, "google/veo-3.1");

	assert_eq!(capabilities.provider, PROVIDER);
	assert_eq!(capabilities.model, "google/veo-3.1");
	assert_eq!(capabilities.tasks, vec![MediaTask::TextToVideo]);
	assert!(capabilities.input_modalities.contains(&Modality::Video));
	assert!(capabilities.input_modalities.contains(&Modality::Audio));
	assert_eq!(capabilities.output_modalities, vec![Modality::Video, Modality::Audio]);
	assert_eq!(capabilities.execution.immediate, CapabilitySupport::Unsupported);
	assert_eq!(capabilities.execution.persistent_jobs, CapabilitySupport::Supported);
	assert_eq!(capabilities.execution.polling, CapabilitySupport::Supported);
	assert_eq!(capabilities.execution.cancellation, CapabilitySupport::Unsupported);
	assert_eq!(capabilities.execution.resumable, CapabilitySupport::Supported);
	assert_eq!(capabilities.parameters.count, CapabilitySupport::Unsupported);
	assert_eq!(capabilities.parameters.negative_prompt, CapabilitySupport::Unsupported);

	let schema = capabilities.provider_options_schema.expect("video schema");
	assert_eq!(schema["additionalProperties"], json!(false));
	assert!(schema["properties"].get("generate_audio").is_some());
	assert!(schema["properties"].get("callback_url").is_some());
	assert!(
		schema["properties"].get("quality").is_none(),
		"an image option is not a video option"
	);
}

#[test]
fn a_speech_descriptor_promises_immediate_audio_with_webhooks() {
	let provider = OpenRouterMediaProvider::new();
	let capabilities = SpeechSynthesisProvider::capabilities(&provider, "openai/tts-1");

	assert_eq!(capabilities.input_modalities, vec![Modality::Text]);
	assert_eq!(capabilities.output_modalities, vec![Modality::Audio]);
	assert_eq!(capabilities.execution.immediate, CapabilitySupport::Supported);
	assert_eq!(capabilities.execution.persistent_jobs, CapabilitySupport::Unsupported);
	assert_eq!(capabilities.execution.polling, CapabilitySupport::Unsupported);
	assert_eq!(capabilities.execution.webhooks, CapabilitySupport::Supported);
	assert_eq!(
		capabilities.limits.supported_formats,
		vec!["mp3".to_string(), "pcm".to_string()]
	);
	assert_eq!(capabilities.parameters.count, CapabilitySupport::Unsupported);
	assert_eq!(capabilities.parameters.output_format, CapabilitySupport::Unknown);
}

#[test]
fn a_transcription_descriptor_promises_immediate_text_and_no_generation_parameters() {
	let provider = OpenRouterMediaProvider::new();
	let capabilities = TranscriptionProvider::capabilities(&provider, "openai/whisper-1");

	assert_eq!(capabilities.input_modalities, vec![Modality::Audio]);
	assert_eq!(capabilities.output_modalities, vec![Modality::Text]);
	assert_eq!(capabilities.execution.immediate, CapabilitySupport::Supported);
	assert_eq!(capabilities.execution.webhooks, CapabilitySupport::Unsupported);
	assert_eq!(capabilities.parameters.seed, CapabilitySupport::Unsupported);
	assert_eq!(capabilities.parameters.duration, CapabilitySupport::Unsupported);
	assert!(capabilities.limits.supported_formats.is_empty());
}

#[test]
fn the_adapter_accepts_any_named_model_and_no_blank_one() {
	let provider = OpenRouterMediaProvider::new();
	assert_eq!(VideoGenerationProvider::name(&provider), PROVIDER);
	assert!(VideoGenerationProvider::supports_model(&provider, "google/veo-3.1"));
	assert!(!VideoGenerationProvider::supports_model(&provider, "   "));
}

// ------------------------------------------------------------- image submit

#[tokio::test]
#[serial_test::serial]
async fn an_image_edit_sends_its_source_images_as_input_references() {
	let (mock, _env) = start_mock(vec![(200, r#"{"data":[{"b64_json":"aW1hZ2U="}]}"#.to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut request = image_request("openai/gpt-image-1", "make the sky blue");
	request.mode = ImageGenerationMode::Edit;
	request.source_images = vec![MediaSource::Bytes {
		data: b"src".to_vec(),
		media_type: "image/png".to_string(),
	}];
	request.count = Some(2);
	request.seed = Some(7);
	request.output_format = Some(ImageFormat::Webp);
	request.geometry = Some(OutputGeometry::Dimensions {
		width: 1024,
		height: 768,
	});

	let operation = provider.submit_image(request).await.expect("image completed");
	assert_eq!(operation.status, OperationStatus::Succeeded);

	let body = request_body(&mock, 0);
	assert_eq!(body["input_references"][0]["type"], "image_url");
	assert_eq!(
		body["input_references"][0]["image_url"]["url"],
		"data:image/png;base64,c3Jj"
	);
	assert_eq!(body["n"], 2);
	assert_eq!(body["seed"], 7);
	assert_eq!(body["output_format"], "webp");
	assert_eq!(body["size"], "1024x768");
}

#[tokio::test]
#[serial_test::serial]
async fn an_aspect_ratio_is_sent_as_aspect_ratio_not_as_size() {
	let (mock, _env) = start_mock(vec![(200, r#"{"data":[{"b64_json":"aW1hZ2U="}]}"#.to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut request = image_request("openai/gpt-image-1", "a castle");
	request.geometry = Some(OutputGeometry::AspectRatio { width: 16, height: 9 });
	provider.submit_image(request).await.expect("image completed");

	let body = request_body(&mock, 0);
	assert_eq!(body["aspect_ratio"], "16:9");
	assert!(body.get("size").is_none());
}

#[tokio::test]
#[serial_test::serial]
async fn a_transparent_background_needs_a_format_that_can_carry_it() {
	let (_mock, _env) = start_mock(vec![(200, r#"{"data":[{"b64_json":"aW1hZ2U="}]}"#.to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut request = image_request("openai/gpt-image-1", "a castle");
	request.provider_options = openrouter_options(json!({"background": "transparent"}));
	request.output_format = Some(ImageFormat::Jpeg);
	let error = provider
		.submit_image(request)
		.await
		.expect_err("jpeg cannot be transparent");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("transparent background requires png or webp")
	));
}

#[tokio::test]
#[serial_test::serial]
async fn an_image_request_without_a_model_or_prompt_is_refused() {
	let (_mock, _env) = start_mock(vec![(200, "{}".to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let error = provider
		.submit_image(image_request("  ", "a castle"))
		.await
		.expect_err("blank model");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message.contains("model must not be empty")));

	let error = provider
		.submit_image(image_request("openai/gpt-image-1", "   "))
		.await
		.expect_err("blank prompt");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message.contains("prompt/text must not be empty")));
}

#[tokio::test]
#[serial_test::serial]
async fn image_modes_and_parameters_the_endpoint_does_not_document_are_refused() {
	let (mock, _env) = start_mock(vec![(200, "{}".to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut inpaint = image_request("openai/gpt-image-1", "a castle");
	inpaint.mode = ImageGenerationMode::Inpaint;
	let error = provider.submit_image(inpaint).await.expect_err("inpainting");
	assert!(matches!(
		error,
		MediaError::UnsupportedTask {
			task: MediaTask::Inpainting,
			..
		}
	));

	for (mode, expected) in [
		(
			ImageGenerationMode::Edit,
			"image edit requires at least one source image",
		),
		(
			ImageGenerationMode::Variation,
			"image variation requires at least one source image",
		),
	] {
		let mut request = image_request("openai/gpt-image-1", "a castle");
		request.mode = mode;
		let error = provider.submit_image(request).await.expect_err("no source image");
		assert!(matches!(error, MediaError::InvalidRequest(message) if message == expected));
	}

	let mut masked = image_request("openai/gpt-image-1", "a castle");
	masked.mask = Some(MediaSource::Bytes {
		data: b"mask".to_vec(),
		media_type: "image/png".to_string(),
	});
	let error = provider.submit_image(masked).await.expect_err("mask");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. } if parameter == "mask"
	));

	let mut negative = image_request("openai/gpt-image-1", "a castle");
	negative.negative_prompt = Some("blurry".to_string());
	let error = provider.submit_image(negative).await.expect_err("negative prompt");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. } if parameter == "negative_prompt"
	));

	assert!(mock.requests().is_empty(), "a refused request must not be sent");
}

/// Under the warn-and-drop policy the same request is sent and the caller is
/// told what was dropped, instead of failing the whole generation.
#[tokio::test]
#[serial_test::serial]
async fn a_dropped_image_parameter_is_warned_about_not_fatal() {
	let (mock, _env) = start_mock(vec![(200, r#"{"data":[{"b64_json":"aW1hZ2U="}]}"#.to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut request = image_request("openai/gpt-image-1", "a castle");
	request.negative_prompt = Some("blurry".to_string());
	request.request_options.unsupported_parameter_policy = UnsupportedParameterPolicy::WarnAndDrop;
	let operation = provider.submit_image(request).await.expect("image completed");

	let result = operation.result.expect("result");
	assert!(
		result
			.warnings
			.iter()
			.any(|warning| warning.code == WarningCode::UnsupportedParameterDropped
				&& warning.parameter.as_deref() == Some("negative_prompt")),
		"the dropped parameter must be named: {:?}",
		result.warnings
	);
	let body = request_body(&mock, 0);
	assert!(
		body.get("negative_prompt").is_none(),
		"a dropped parameter must not be sent"
	);
}

#[tokio::test]
#[serial_test::serial]
async fn a_succeeded_image_without_a_result_payload_is_an_invalid_response() {
	for (body, expected) in [
		(r#"{}"#, "missing image data array"),
		(
			r#"{"data":[{"media_type":"image/png"}]}"#,
			"image item is missing b64_json",
		),
		(r#"{"data":[]}"#, "image response contained no artifacts"),
	] {
		let (_mock, _env) = start_mock(vec![(200, body.to_string())]);
		let provider = OpenRouterMediaProvider::new();
		let error = provider
			.submit_image(image_request("openai/gpt-image-1", "a castle"))
			.await
			.expect_err(body);
		assert!(
			matches!(&error, MediaError::InvalidResponse { message, .. } if message == expected),
			"{body} gave {error}"
		);
	}
}

/// Fewer images than requested is a partial result the caller must be told
/// about, not a failure and not a silent success.
#[tokio::test]
#[serial_test::serial]
async fn fewer_images_than_requested_are_a_partial_result() {
	let (_mock, _env) = start_mock(vec![(200, r#"{"data":[{"b64_json":"aW1hZ2U="}]}"#.to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut request = image_request("openai/gpt-image-1", "a castle");
	request.count = Some(3);
	let operation = provider.submit_image(request).await.expect("partial result");
	let result = operation.result.expect("result");
	assert_eq!(result.artifacts.len(), 1);
	assert!(result
		.warnings
		.iter()
		.any(|warning| warning.code == WarningCode::PartialOutput && warning.parameter.as_deref() == Some("count")));
}

// -------------------------------------------------------------- video submit

#[tokio::test]
#[serial_test::serial]
async fn video_frames_and_references_are_sent_with_their_roles() {
	let (mock, _env) = start_mock(vec![(200, r#"{"id":"job-1","status":"queued"}"#.to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let frame = |bytes: &'static [u8]| MediaSource::Bytes {
		data: bytes.to_vec(),
		media_type: "image/png".to_string(),
	};
	let mut request = video_request("google/veo-3.1", "a lighthouse");
	request.mode = VideoGenerationMode::ImageToVideo;
	request.first_frame = Some(frame(b"first"));
	request.last_frame = Some(frame(b"last"));
	request.seed = Some(11);
	request.duration_secs = Some(6.0);
	request.geometry = Some(OutputGeometry::AspectRatio { width: 9, height: 16 });
	request.provider_options = openrouter_options(json!({
		"generate_audio": true,
		"callback_url": "https://hooks.example.test/done"
	}));

	let operation = provider.submit_video(request).await.expect("queued");
	assert_eq!(operation.status, OperationStatus::Queued);
	let handle = operation.handle.expect("a queued job is resumable");
	assert_eq!(handle.remote_id, "job-1");
	assert_eq!(handle.task, MediaTask::ImageToVideo);

	let body = request_body(&mock, 0);
	assert_eq!(body["frame_images"][0]["frame_type"], "first_frame");
	assert_eq!(
		body["frame_images"][0]["image_url"]["url"],
		"data:image/png;base64,Zmlyc3Q="
	);
	assert_eq!(body["frame_images"][1]["frame_type"], "last_frame");
	assert_eq!(body["seed"], 11);
	assert_eq!(body["duration"], 6);
	assert_eq!(body["aspect_ratio"], "9:16");
	assert_eq!(body["generate_audio"], true);
	assert_eq!(body["callback_url"], "https://hooks.example.test/done");
}

#[tokio::test]
#[serial_test::serial]
async fn reference_images_are_sent_without_a_frame_role() {
	let (mock, _env) = start_mock(vec![(200, r#"{"id":"job-1","status":"queued"}"#.to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut request = video_request("google/veo-3.1", "a lighthouse");
	request.mode = VideoGenerationMode::ReferenceToVideo;
	request.reference_images = vec![MediaSource::Bytes {
		data: b"ref".to_vec(),
		media_type: "image/png".to_string(),
	}];
	provider.submit_video(request).await.expect("queued");

	let body = request_body(&mock, 0);
	assert_eq!(
		body["input_references"][0]["image_url"]["url"],
		"data:image/png;base64,cmVm"
	);
	assert!(body["input_references"][0].get("frame_type").is_none());
	assert!(body.get("frame_images").is_none());
}

#[tokio::test]
#[serial_test::serial]
async fn video_modes_that_need_input_are_refused_without_it() {
	let (mock, _env) = start_mock(vec![(200, "{}".to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut image_to_video = video_request("google/veo-3.1", "a lighthouse");
	image_to_video.mode = VideoGenerationMode::ImageToVideo;
	let error = provider.submit_video(image_to_video).await.expect_err("no first frame");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message.contains("requires first_frame")));

	let mut reference = video_request("google/veo-3.1", "a lighthouse");
	reference.mode = VideoGenerationMode::ReferenceToVideo;
	let error = provider.submit_video(reference).await.expect_err("no references");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("requires reference_images")
	));

	for (mode, task) in [
		(VideoGenerationMode::Extend, MediaTask::VideoExtend),
		(VideoGenerationMode::Edit, MediaTask::VideoEdit),
	] {
		let mut request = video_request("google/veo-3.1", "a lighthouse");
		request.mode = mode;
		let error = provider.submit_video(request).await.expect_err("mode not served");
		assert!(matches!(error, MediaError::UnsupportedTask { task: expected, .. } if expected == task));
	}
	assert!(mock.requests().is_empty(), "a refused request must not be sent");
}

#[tokio::test]
#[serial_test::serial]
async fn video_parameters_the_endpoint_does_not_document_are_refused() {
	let (mock, _env) = start_mock(vec![(200, "{}".to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut counted = video_request("google/veo-3.1", "a lighthouse");
	counted.count = Some(2);
	let error = provider.submit_video(counted).await.expect_err("count");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. } if parameter == "count"
	));

	let mut negative = video_request("google/veo-3.1", "a lighthouse");
	negative.negative_prompt = Some("blurry".to_string());
	let error = provider.submit_video(negative).await.expect_err("negative prompt");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. } if parameter == "negative_prompt"
	));

	let mut formatted = video_request("google/veo-3.1", "a lighthouse");
	formatted.output_format = Some(VideoFormat::Webm);
	let error = provider.submit_video(formatted).await.expect_err("output format");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. } if parameter == "output_format"
	));

	let mut sourced = video_request("google/veo-3.1", "a lighthouse");
	sourced.source_video = Some(MediaSource::Bytes {
		data: b"clip".to_vec(),
		media_type: "video/mp4".to_string(),
	});
	let error = provider.submit_video(sourced).await.expect_err("source video");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. } if parameter == "source_video"
	));

	let mut image_option = video_request("google/veo-3.1", "a lighthouse");
	image_option.provider_options = openrouter_options(json!({"quality": "high"}));
	let error = provider
		.submit_video(image_option)
		.await
		.expect_err("image option on video");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. }
			if parameter == "provider_options.openrouter.quality"
	));

	assert!(mock.requests().is_empty(), "a refused request must not be sent");
}

#[tokio::test]
#[serial_test::serial]
async fn a_video_duration_must_be_a_whole_number_of_seconds() {
	let (_mock, _env) = start_mock(vec![(200, "{}".to_string())]);
	let provider = OpenRouterMediaProvider::new();

	for duration in [2.5, 0.0, -1.0] {
		let mut request = video_request("google/veo-3.1", "a lighthouse");
		request.duration_secs = Some(duration);
		let error = provider.submit_video(request).await.expect_err("fractional duration");
		assert!(
			matches!(&error, MediaError::InvalidRequest(message) if message.contains("positive whole number")),
			"{duration} gave {error}"
		);
	}
}

// ---------------------------------------------------------------- video poll

#[tokio::test]
#[serial_test::serial]
async fn polling_a_video_job_reads_its_handle_and_keeps_the_submission_warnings() {
	let (mock, _env) = start_mock(vec![(
		200,
		r#"{"id":"job-1","status":"in_progress","progress":0.5}"#.to_string(),
	)]);
	let provider = OpenRouterMediaProvider::new();

	let mut job = handle(MediaTask::TextToVideo, "job-1");
	job.warnings = vec![ProviderWarning {
		code: WarningCode::UnsupportedParameterDropped,
		message: "dropped earlier".to_string(),
		parameter: Some("count".to_string()),
		provider_metadata: Value::Null,
	}];

	let operation = provider.poll_video(&job).await.expect("polled");
	assert_eq!(operation.status, OperationStatus::Running);
	assert!(operation.result.is_none());
	assert_eq!(operation.provider_metadata["native_status"], "in_progress");
	let polled = operation.handle.expect("still resumable");
	assert_eq!(polled.warnings, job.warnings, "warnings survive a poll");

	assert_eq!(mock.requests()[0].method, "GET");
	assert_eq!(mock.requests()[0].path, "/videos/job-1");
}

#[tokio::test]
#[serial_test::serial]
async fn a_poll_or_cancel_only_accepts_a_handle_from_this_adapter() {
	let (_mock, _env) = start_mock(vec![(200, "{}".to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut foreign = handle(MediaTask::TextToVideo, "job-1");
	foreign.provider = "replicate".to_string();
	assert!(matches!(
		provider.poll_video(&foreign).await,
		Err(MediaError::WrongJobHandle { expected_provider, .. }) if expected_provider == PROVIDER
	));
	assert!(matches!(
		provider.cancel_video(&foreign).await,
		Err(MediaError::WrongJobHandle { .. })
	));

	let mut wrong_task = handle(MediaTask::TextToImage, "job-1");
	wrong_task.task = MediaTask::TextToImage;
	assert!(matches!(
		provider.poll_video(&wrong_task).await,
		Err(MediaError::WrongJobHandle {
			expected_task: MediaTask::TextToVideo,
			..
		})
	));

	let mut unsafe_id = handle(MediaTask::TextToVideo, "job-1/../../other");
	assert!(matches!(
		provider.poll_video(&unsafe_id).await,
		Err(MediaError::InvalidRequest(_))
	));
	unsafe_id.remote_id = "job 1".to_string();
	assert!(matches!(
		provider.poll_video(&unsafe_id).await,
		Err(MediaError::InvalidRequest(_))
	));
}

#[tokio::test]
#[serial_test::serial]
async fn openrouter_has_no_video_cancellation_endpoint() {
	let (_mock, _env) = start_mock(vec![(200, "{}".to_string())]);
	let provider = OpenRouterMediaProvider::new();
	let error = provider
		.cancel_video(&handle(MediaTask::TextToVideo, "job-1"))
		.await
		.expect_err("no cancellation endpoint");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. } if parameter == "cancel"
	));
}

/// Every terminal state the provider can report must end the job with a
/// failure a caller can act on, never as a missing result.
#[tokio::test]
#[serial_test::serial]
async fn every_failed_video_status_carries_its_own_category() {
	for (status, expected_status, category, message) in [
		(
			"failed",
			OperationStatus::Failed,
			FailureCategory::RemoteJob,
			"video generation failed",
		),
		(
			"cancelled",
			OperationStatus::Cancelled,
			FailureCategory::Cancelled,
			"video generation failed",
		),
		(
			"expired",
			OperationStatus::Expired,
			FailureCategory::Expired,
			"video generation failed",
		),
	] {
		let (_mock, _env) = start_mock(vec![(200, format!("{{\"id\":\"job-1\",\"status\":\"{status}\"}}"))]);
		let provider = OpenRouterMediaProvider::new();
		let operation = provider
			.submit_video(video_request("google/veo-3.1", "a lighthouse"))
			.await
			.expect("terminal operation");
		assert_eq!(operation.status, expected_status, "{status}");
		let failure = operation.error.expect("terminal operation carries a failure");
		assert_eq!(failure.category, category, "{status}");
		assert_eq!(failure.message, message);
		assert_eq!(failure.provider_code.as_deref(), Some(status));
	}
}

#[tokio::test]
#[serial_test::serial]
async fn a_video_response_that_cannot_be_read_is_an_invalid_response() {
	for (body, expected) in [
		(r#"{"status":"queued"}"#, "video response is missing id"),
		(
			r#"{"id":"job-1","status":"rendering"}"#,
			"unknown video status 'rendering'",
		),
		(
			r#"{"id":"job-1","status":"completed"}"#,
			"completed video response is missing unsigned_urls",
		),
		(
			r#"{"id":"job-1","status":"completed","unsigned_urls":[]}"#,
			"completed video response contained no artifact URLs",
		),
	] {
		let (_mock, _env) = start_mock(vec![(200, body.to_string())]);
		let provider = OpenRouterMediaProvider::new();
		let error = provider
			.submit_video(video_request("google/veo-3.1", "a lighthouse"))
			.await
			.expect_err(body);
		assert!(
			matches!(&error, MediaError::InvalidResponse { message, .. } if message == expected),
			"{body} gave {error}"
		);
	}
}

#[tokio::test]
#[serial_test::serial]
async fn a_completed_video_without_a_cost_says_so_instead_of_guessing() {
	let (_mock, _env) = start_mock(vec![(
		200,
		r#"{"id":"job-1","status":"completed","unsigned_urls":["https://cdn.example.test/clip.mp4"]}"#.to_string(),
	)]);
	let provider = OpenRouterMediaProvider::new();

	let operation = provider
		.submit_video(video_request("google/veo-3.1", "a lighthouse"))
		.await
		.expect("completed");
	let result = operation.result.expect("result");
	assert!(
		result.usage.is_none(),
		"a response without a usage block must not invent one: {:?}",
		result.usage
	);
	assert!(result
		.warnings
		.iter()
		.any(|warning| warning.code == WarningCode::CostUnavailable));
}

// ------------------------------------------------------------------- speech

#[tokio::test]
#[serial_test::serial]
async fn a_generation_id_is_followed_to_the_provider_reported_cost() {
	let (mock, _env) = start_mock_with_headers(
		vec![
			(200, "audio-bytes".to_string()),
			(200, r#"{"data":{"total_cost":0.25}}"#.to_string()),
		],
		vec![("x-generation-id".to_string(), "gen-1".to_string())],
	);
	let provider = OpenRouterMediaProvider::new();

	let operation = provider
		.submit_speech(speech_request("openai/tts-1", "hello there"))
		.await
		.expect("speech completed");
	let result = operation.result.expect("result");
	assert_eq!(result.usage.expect("usage").provider_reported_cost, Some(0.25));
	assert!(result.warnings.is_empty(), "a reported cost needs no warning");
	assert_eq!(result.provider_metadata["generation_id"], "gen-1");

	let requests = mock.requests();
	assert_eq!(requests.len(), 2);
	assert_eq!(requests[1].path, "/generation?id=gen-1");
}

/// A cost lookup that fails must leave the charge unknown, not zero.
#[tokio::test]
#[serial_test::serial]
async fn a_failed_cost_lookup_leaves_the_charge_unknown() {
	let (_mock, _env) = start_mock_with_headers(
		vec![
			(200, "audio-bytes".to_string()),
			(404, r#"{"error":{"message":"unknown generation"}}"#.to_string()),
		],
		vec![("x-generation-id".to_string(), "gen-1".to_string())],
	);
	let provider = OpenRouterMediaProvider::new();

	let operation = provider
		.submit_speech(speech_request("openai/tts-1", "hello there"))
		.await
		.expect("speech still completed");
	let result = operation.result.expect("result");
	let usage = result.usage.expect("usage");
	assert_eq!(usage.provider_reported_cost, None);
	assert_eq!(usage.line_items[0].cost, None);
	assert!(result
		.warnings
		.iter()
		.any(|warning| warning.code == WarningCode::CostUnavailable));
}

#[tokio::test]
#[serial_test::serial]
async fn speech_parameters_the_endpoint_does_not_document_are_refused() {
	let (mock, _env) = start_mock(vec![(200, "audio".to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut no_voice = speech_request("openai/tts-1", "hello");
	no_voice.voice = "  ".to_string();
	let error = provider.submit_speech(no_voice).await.expect_err("blank voice");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message.contains("voice must not be empty")));

	let mut language = speech_request("openai/tts-1", "hello");
	language.language = Some("en".to_string());
	let error = provider.submit_speech(language).await.expect_err("language");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. } if parameter == "language"
	));

	let mut sampled = speech_request("openai/tts-1", "hello");
	sampled.output.sample_rate_hz = Some(44_100);
	let error = provider.submit_speech(sampled).await.expect_err("sample rate");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. } if parameter == "output sample rate/channels"
	));

	let mut slow = speech_request("openai/tts-1", "hello");
	slow.speed = Some(0.0);
	let error = provider.submit_speech(slow).await.expect_err("speed");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("speed must be greater than zero")
	));

	assert!(mock.requests().is_empty(), "a refused request must not be sent");
}

#[tokio::test]
#[serial_test::serial]
async fn a_supported_speech_format_and_speed_are_sent_as_documented() {
	let (mock, _env) = start_mock(vec![(200, "audio".to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut request = speech_request("openai/tts-1", "hello");
	request.output.format = AudioFormat::Pcm;
	request.speed = Some(1.25);
	provider.submit_speech(request).await.expect("speech completed");

	let body = request_body(&mock, 0);
	assert_eq!(body["response_format"], "pcm");
	assert_eq!(body["speed"], 1.25);
}

/// Portable instructions are only verified for OpenAI TTS routes, so they are
/// carried in that upstream's own options object and nowhere else.
#[tokio::test]
#[serial_test::serial]
async fn portable_instructions_are_routed_to_the_openai_upstream_options() {
	let (mock, _env) = start_mock(vec![(200, "audio".to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut request = speech_request("openai/tts-1", "hello");
	request.instructions = Some("whisper".to_string());
	provider.submit_speech(request).await.expect("speech completed");
	let body = request_body(&mock, 0);
	assert_eq!(body["provider"]["options"]["openai"]["instructions"], "whisper");
	assert!(
		body.get("instructions").is_none(),
		"the portable field is not an endpoint parameter"
	);

	let mut other = speech_request("elevenlabs/eleven-turbo", "hello");
	other.instructions = Some("whisper".to_string());
	let error = provider.submit_speech(other).await.expect_err("unverified route");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. } if parameter == "instructions"
	));
}

#[tokio::test]
#[serial_test::serial]
async fn instructions_cannot_be_supplied_twice_or_into_a_non_object() {
	let (_mock, _env) = start_mock(vec![(200, "audio".to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut twice = speech_request("openai/tts-1", "hello");
	twice.instructions = Some("whisper".to_string());
	twice.provider_options = openrouter_options(json!({
		"provider": {"options": {"openai": {"instructions": "shout"}}}
	}));
	let error = provider.submit_speech(twice).await.expect_err("supplied twice");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("both portably and in provider options")
	));

	let mut malformed = speech_request("openai/tts-1", "hello");
	malformed.instructions = Some("whisper".to_string());
	malformed.provider_options = openrouter_options(json!({"provider": {"options": "not-an-object"}}));
	let error = provider
		.submit_speech(malformed)
		.await
		.expect_err("options not an object");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("provider.options must be an object")
	));

	let mut malformed_upstream = speech_request("openai/tts-1", "hello");
	malformed_upstream.instructions = Some("whisper".to_string());
	malformed_upstream.provider_options = openrouter_options(json!({
		"provider": {"options": {"openai": "not-an-object"}}
	}));
	let error = provider
		.submit_speech(malformed_upstream)
		.await
		.expect_err("upstream options not an object");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("provider.options.openai must be an object")
	));
}

/// A stream without a Content-Type falls back to the format the request asked
/// for, so the caller still knows how to decode the bytes.
#[tokio::test]
#[serial_test::serial]
async fn a_stream_without_a_content_type_falls_back_to_the_requested_format() {
	let base = serve_raw(
		// Wire CRLF must be written as escapes: rustc normalizes a source
		// file's own CRLF line endings to LF, and hyper refuses an LF-framed
		// chunked body.
		b"HTTP/1.1 200 OK\r\nx-generation-id: gen-9\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n5\r\nhello\r\n0\r\n\r\n",
	);
	let _env = EnvGuard::new().set(API_BASE_ENV, base).set(API_KEY_ENV, "mock-key");
	let provider = OpenRouterMediaProvider::new();

	let mut request = speech_request("openai/tts-1", "hello");
	request.output.format = AudioFormat::Mp3;
	let mut stream = provider.stream_speech(request).await.expect("stream opened");
	assert_eq!(stream.media_type, "audio/mpeg");
	assert_eq!(stream.generation_id.as_deref(), Some("gen-9"));
	assert_eq!(stream.next_chunk().await.expect("chunk"), Some(b"hello".to_vec()));
	assert_eq!(stream.next_chunk().await.expect("end of body"), None);
}

#[tokio::test]
#[serial_test::serial]
async fn immediate_endpoints_have_no_poll_or_cancel() {
	let (_mock, _env) = start_mock(vec![(200, "{}".to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let image = handle(MediaTask::TextToImage, "job-1");
	assert!(matches!(
		provider.poll_image(&image).await,
		Err(MediaError::UnsupportedTask {
			task: MediaTask::TextToImage,
			..
		})
	));
	assert!(matches!(
		provider.cancel_image(&image).await,
		Err(MediaError::UnsupportedTask {
			task: MediaTask::TextToImage,
			..
		})
	));

	let speech = handle(MediaTask::TextToSpeech, "job-1");
	assert!(matches!(
		provider.poll_speech(&speech).await,
		Err(MediaError::UnsupportedTask {
			task: MediaTask::TextToSpeech,
			..
		})
	));
	assert!(matches!(
		provider.cancel_speech(&speech).await,
		Err(MediaError::UnsupportedTask {
			task: MediaTask::TextToSpeech,
			..
		})
	));

	let transcription = handle(MediaTask::SpeechToText, "job-1");
	assert!(matches!(
		provider.poll_transcription(&transcription).await,
		Err(MediaError::UnsupportedTask {
			task: MediaTask::SpeechToText,
			..
		})
	));
	assert!(matches!(
		provider.cancel_transcription(&transcription).await,
		Err(MediaError::UnsupportedTask {
			task: MediaTask::SpeechToText,
			..
		})
	));
}

// ------------------------------------------------------------ transcription

#[tokio::test]
#[serial_test::serial]
async fn transcription_sends_language_and_timestamp_granularities_as_documented() {
	let (mock, _env) = start_mock(vec![(
		200,
		r#"{"text":"hello","language":"en","segments":[{"start":0.0,"end":0.5,"text":"hello","speaker":"A"},{"start":1.0}],"words":[{"start":0.0,"end":0.2,"text":"hello"},{"start":0.3,"end":0.5,"word":"there"}]}"#
			.to_string(),
	)]);
	let provider = OpenRouterMediaProvider::new();

	let mut request = transcription_request("openai/whisper-1");
	request.language = Some("en".to_string());
	request.timestamp_granularities = vec![TimestampGranularity::Segment, TimestampGranularity::Word];
	let operation = provider.submit_transcription(request).await.expect("transcribed");

	let result = operation.result.expect("result");
	assert_eq!(result.text, "hello");
	assert_eq!(result.segments.len(), 1, "a segment without an end is not a segment");
	assert_eq!(result.segments[0].speaker.as_deref(), Some("A"));
	assert_eq!(result.words.len(), 2);
	assert_eq!(
		result.words[0].word, "hello",
		"the documented text key is accepted for a word"
	);
	assert_eq!(result.words[1].word, "there");

	let body = request_body(&mock, 0);
	assert_eq!(body["language"], "en");
	assert_eq!(body["response_format"], "verbose_json");
	assert_eq!(body["timestamp_granularities"], json!(["segment", "word"]));
}

#[tokio::test]
#[serial_test::serial]
async fn transcription_refuses_what_its_base64_path_cannot_carry() {
	let (mock, _env) = start_mock(vec![(200, r#"{"text":"hello"}"#.to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut prompted = transcription_request("openai/whisper-1");
	prompted.prompt = Some("names: Ada".to_string());
	let error = provider.submit_transcription(prompted).await.expect_err("prompt");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. } if parameter == "prompt"
	));

	let mut blank = transcription_request("   ");
	let error = provider
		.submit_transcription(blank.clone())
		.await
		.expect_err("blank model");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message.contains("model must not be empty")));
	blank.model = "openai/whisper-1".to_string();
	blank.audio = MediaSource::Bytes {
		data: b"clip".to_vec(),
		media_type: "video/mp4".to_string(),
	};
	let error = provider.submit_transcription(blank).await.expect_err("not audio");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("unsupported transcription media type 'video/mp4'")
	));

	assert!(mock.requests().is_empty(), "a refused request must not be sent");
}

/// A media type carrying parameters is refused at the source boundary before
/// any request is built, so the adapter never has to guess a format from one.
#[tokio::test]
#[serial_test::serial]
async fn a_parameterized_audio_media_type_is_refused_at_the_source_boundary() {
	let (mock, _env) = start_mock(vec![(200, r#"{"text":"hello"}"#.to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut request = transcription_request("openai/whisper-1");
	request.audio = MediaSource::Bytes {
		data: b"audio".to_vec(),
		media_type: "audio/wav; charset=binary".to_string(),
	};
	let error = provider.submit_transcription(request).await.expect_err("parameters");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message.contains("invalid media type")));
	assert!(mock.requests().is_empty(), "a refused request must not be sent");
}

#[tokio::test]
#[serial_test::serial]
async fn a_transcription_response_without_text_is_an_invalid_response() {
	let (_mock, _env) = start_mock(vec![(200, r#"{"language":"en"}"#.to_string())]);
	let provider = OpenRouterMediaProvider::new();
	let error = provider
		.submit_transcription(transcription_request("openai/whisper-1"))
		.await
		.expect_err("no text");
	assert!(matches!(
		error,
		MediaError::InvalidResponse { message, .. } if message == "transcription response is missing text"
	));
}

#[tokio::test]
#[serial_test::serial]
async fn every_documented_audio_type_is_accepted_for_transcription() {
	for (media_type, format) in [
		("audio/wav", "wav"),
		("audio/x-wav", "wav"),
		("audio/mpeg", "mp3"),
		("audio/mp3", "mp3"),
		("audio/flac", "flac"),
		("audio/mp4", "m4a"),
		("audio/m4a", "m4a"),
		("audio/ogg", "ogg"),
		("audio/webm", "webm"),
		("audio/aac", "aac"),
	] {
		let (mock, _env) = start_mock(vec![(200, r#"{"text":"hello"}"#.to_string())]);
		let provider = OpenRouterMediaProvider::new();
		let mut request = transcription_request("openai/whisper-1");
		request.audio = MediaSource::Bytes {
			data: b"audio".to_vec(),
			media_type: media_type.to_string(),
		};
		provider
			.submit_transcription(request)
			.await
			.unwrap_or_else(|error| panic!("{media_type} must be accepted: {error}"));
		assert_eq!(request_body(&mock, 0)["input_audio"]["format"], format, "{media_type}");
	}
}

// ------------------------------------------------------ options and warnings

#[test]
fn typed_options_are_validated_before_they_become_provider_options() {
	for (options, expected) in [
		(
			OpenRouterMediaOptions {
				quality: Some("ultra".to_string()),
				..OpenRouterMediaOptions::default()
			},
			"quality must be auto, low, medium, or high",
		),
		(
			OpenRouterMediaOptions {
				background: Some("clear".to_string()),
				..OpenRouterMediaOptions::default()
			},
			"background must be auto, transparent, or opaque",
		),
		(
			OpenRouterMediaOptions {
				provider: Some(json!("fastest")),
				..OpenRouterMediaOptions::default()
			},
			"provider routing options must be an object",
		),
		(
			OpenRouterMediaOptions {
				callback_url: Some("http://hooks.example.test".to_string()),
				..OpenRouterMediaOptions::default()
			},
			"callback_url must be an HTTPS URL",
		),
	] {
		let error = options.into_provider_options().expect_err(expected);
		assert!(
			matches!(&error, MediaError::InvalidRequest(message) if message.contains(expected)),
			"expected {expected}, got {error}"
		);
	}
}

#[test]
fn unset_typed_options_are_dropped_instead_of_sent_as_null() {
	let options = OpenRouterMediaOptions {
		quality: Some("high".to_string()),
		..OpenRouterMediaOptions::default()
	}
	.into_provider_options()
	.expect("valid options");
	let value = options.get(PROVIDER).expect("own namespace");
	assert_eq!(value, &json!({"quality": "high"}));
}

#[tokio::test]
#[serial_test::serial]
async fn an_idempotency_key_is_refused_by_default_and_warned_about_when_dropped() {
	let (mock, _env) = start_mock(vec![(200, r#"{"data":[{"b64_json":"aW1hZ2U="}]}"#.to_string())]);
	let provider = OpenRouterMediaProvider::new();

	let mut strict = image_request("openai/gpt-image-1", "a castle");
	strict.request_options.idempotency_key = Some("key-1".to_string());
	let error = provider.submit_image(strict).await.expect_err("idempotency key");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. } if parameter == "request_options.idempotency_key"
	));
	assert!(mock.requests().is_empty());

	let mut lenient = image_request("openai/gpt-image-1", "a castle");
	lenient.request_options.idempotency_key = Some("key-1".to_string());
	lenient.request_options.unsupported_parameter_policy = UnsupportedParameterPolicy::WarnAndDrop;
	let operation = provider.submit_image(lenient).await.expect("image completed");
	let result = operation.result.expect("result");
	assert!(result.warnings.iter().any(|warning| {
		warning.code == WarningCode::UnsupportedParameterDropped
			&& warning.parameter.as_deref() == Some("request_options.idempotency_key")
	}));
	assert_eq!(mock.requests().len(), 1);
}
