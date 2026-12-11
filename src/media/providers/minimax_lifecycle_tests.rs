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

//! Behaviour tests for the MiniMax adapter beyond the endpoint tests in
//! `minimax_http_tests.rs`: what each lane's descriptor promises, which
//! request shapes are refused before HTTP, and how the documented status
//! codes and malformed image fields surface.

use super::*;
use crate::test_support::env::EnvGuard;
use crate::test_support::mock_http::MockHttp;

const IMAGE_MODEL: &str = "image-01";
const H3_IMAGE_MODEL: &str = "MiniMax-H3-Image";
const VIDEO_MODEL: &str = "MiniMax-H3";
const SPEECH_MODEL: &str = "speech-2.8-hd";

/// Start the mock and point the adapter at it. The guard restores the
/// environment when the test ends, pass or fail.
fn start_mock(replies: Vec<(u16, String)>) -> (MockHttp, EnvGuard) {
	let mock = MockHttp::start(replies);
	let env = EnvGuard::new()
		.set(API_BASE_ENV, mock.base_url())
		.set(API_KEY_ENV, "mock-key");
	(mock, env)
}

fn minimax_options(value: Value) -> ProviderOptions {
	let mut options = ProviderOptions::new();
	options.insert(PROVIDER.to_string(), value);
	options
}

fn handle(task: MediaTask) -> JobHandle {
	JobHandle {
		provider: PROVIDER.to_string(),
		model: VIDEO_MODEL.to_string(),
		task,
		remote_id: "task-1".to_string(),
		cost_estimate: None,
		warnings: Vec::new(),
		expected_outputs: Some(1),
	}
}

fn success_envelope() -> Value {
	json!({"base_resp": {"status_code": 0, "status_msg": "success"}})
}

// ------------------------------------------------------------- descriptors

#[test]
fn every_lane_names_minimax_and_accepts_only_its_documented_models() {
	let provider = MinimaxMediaProvider::new();

	assert_eq!(ImageGenerationProvider::name(&provider), PROVIDER);
	assert_eq!(VideoGenerationProvider::name(&provider), PROVIDER);
	assert_eq!(SpeechSynthesisProvider::name(&provider), PROVIDER);
	assert_eq!(TranscriptionProvider::name(&provider), PROVIDER);

	for model in IMAGE_MODELS {
		assert!(ImageGenerationProvider::supports_model(&provider, model), "{model}");
	}
	for model in VIDEO_MODELS {
		assert!(VideoGenerationProvider::supports_model(&provider, model), "{model}");
	}
	for model in SPEECH_MODELS {
		assert!(SpeechSynthesisProvider::supports_model(&provider, model), "{model}");
	}
	assert!(TranscriptionProvider::supports_model(&provider, TRANSCRIPTION_MODEL));

	assert!(!ImageGenerationProvider::supports_model(&provider, VIDEO_MODEL));
	assert!(!VideoGenerationProvider::supports_model(&provider, IMAGE_MODEL));
	assert!(!SpeechSynthesisProvider::supports_model(&provider, IMAGE_MODEL));
	assert!(!TranscriptionProvider::supports_model(&provider, SPEECH_MODEL));
}

#[test]
fn a_descriptor_promises_only_what_the_selected_lane_supports() {
	let provider = MinimaxMediaProvider::new();

	let image = ImageGenerationProvider::capabilities(&provider, IMAGE_MODEL);
	assert_eq!(image.tasks, vec![MediaTask::TextToImage]);
	assert_eq!(image.input_modalities, vec![Modality::Text]);
	assert_eq!(image.output_modalities, vec![Modality::Image]);
	assert_eq!(image.execution.immediate, CapabilitySupport::Supported);
	assert_eq!(image.execution.persistent_jobs, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.polling, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.cancellation, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.progress, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.webhooks, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.binary_streaming, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.resumable, CapabilitySupport::Unsupported);
	assert_eq!(image.parameters.count, CapabilitySupport::Supported);
	assert_eq!(image.parameters.dimensions, CapabilitySupport::Supported);
	assert_eq!(image.parameters.aspect_ratio, CapabilitySupport::Supported);
	assert_eq!(image.parameters.duration, CapabilitySupport::Unsupported);
	assert_eq!(image.parameters.seed, CapabilitySupport::Unsupported);
	assert_eq!(image.parameters.mask, CapabilitySupport::Unsupported);
	assert_eq!(image.parameters.negative_prompt, CapabilitySupport::Unsupported);
	assert_eq!(image.parameters.output_format, CapabilitySupport::Unsupported);
	assert_eq!(image.limits.max_outputs, Some(MAX_IMAGES));
	assert_eq!(image.limits.max_duration_secs, None);
	assert_eq!(
		image.provider_options_schema,
		Some(json!({"type": "object", "additionalProperties": false}))
	);

	let h3_image = ImageGenerationProvider::capabilities(&provider, H3_IMAGE_MODEL);
	assert_eq!(h3_image.limits.max_outputs, Some(MAX_H3_IMAGES));

	let video = VideoGenerationProvider::capabilities(&provider, VIDEO_MODEL);
	assert_eq!(
		video.tasks,
		vec![
			MediaTask::TextToVideo,
			MediaTask::ImageToVideo,
			MediaTask::ReferenceToVideo
		]
	);
	assert_eq!(
		video.input_modalities,
		vec![Modality::Text, Modality::Image, Modality::Video]
	);
	assert_eq!(video.output_modalities, vec![Modality::Video]);
	assert_eq!(video.execution.immediate, CapabilitySupport::Unsupported);
	assert_eq!(video.execution.persistent_jobs, CapabilitySupport::Supported);
	assert_eq!(video.execution.polling, CapabilitySupport::Supported);
	assert_eq!(video.execution.resumable, CapabilitySupport::Supported);
	assert_eq!(video.execution.cancellation, CapabilitySupport::Unsupported);
	assert_eq!(video.parameters.aspect_ratio, CapabilitySupport::Supported);
	assert_eq!(video.parameters.duration, CapabilitySupport::Supported);
	assert_eq!(video.parameters.count, CapabilitySupport::Unsupported);
	assert_eq!(video.parameters.output_format, CapabilitySupport::Unsupported);
	assert_eq!(video.limits.max_outputs, Some(1));
	assert_eq!(video.limits.max_duration_secs, Some(MAX_VIDEO_SECONDS));
	assert_eq!(
		video.provider_options_schema,
		Some(json!({"type": "object", "additionalProperties": false, "properties": {
			"resolution": {"type": "string", "enum": ["480P", "768P", "2K"]}
		}}))
	);

	let speech = SpeechSynthesisProvider::capabilities(&provider, SPEECH_MODEL);
	assert_eq!(speech.input_modalities, vec![Modality::Text]);
	assert_eq!(speech.output_modalities, vec![Modality::Audio]);
	assert_eq!(speech.execution.immediate, CapabilitySupport::Supported);
	assert_eq!(speech.parameters.output_format, CapabilitySupport::Supported);
	assert_eq!(speech.parameters.count, CapabilitySupport::Unsupported);
	assert_eq!(speech.limits.max_outputs, Some(1));

	let transcription = TranscriptionProvider::capabilities(&provider, TRANSCRIPTION_MODEL);
	assert_eq!(transcription.input_modalities, vec![Modality::Audio]);
	assert_eq!(transcription.output_modalities, vec![Modality::Text]);
	assert_eq!(transcription.parameters.output_format, CapabilitySupport::Unsupported);

	let unrouted = provider.descriptor(IMAGE_MODEL, MediaTask::ImageEdit);
	assert_eq!(unrouted.tasks, vec![MediaTask::ImageEdit]);
	assert_eq!(unrouted.input_modalities, vec![Modality::Text]);
	assert_eq!(unrouted.parameters.count, CapabilitySupport::Unsupported);
}

// ------------------------------------------------------------ pure helpers

#[test]
fn a_non_video_lane_refuses_provider_options() {
	let error = validate_options(&minimax_options(json!({"resolution": "2K"})), false).expect_err("no options");

	assert!(matches!(
		error,
		MediaError::InvalidRequest(message)
			if message == "MiniMax image, speech and transcription have no provider options"
	));

	assert_eq!(validate_options(&ProviderOptions::new(), false).ok().flatten(), None);
}

#[test]
fn a_video_lane_reads_its_resolution_and_refuses_unknown_options() {
	assert_eq!(
		validate_options(&minimax_options(json!({"resolution": "2K"})), true)
			.ok()
			.flatten(),
		Some("2K".to_string())
	);
	assert_eq!(validate_options(&minimax_options(json!({})), true).ok().flatten(), None);

	let error = validate_options(&minimax_options(json!({"steps": 4})), true).expect_err("unknown option");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("invalid MiniMax provider options")
	));
}

#[test]
fn an_unsupported_task_or_blank_text_is_refused_before_http() {
	let error = validate_request(IMAGE_MODEL, "a castle", MediaTask::ImageEdit).expect_err("unsupported task");
	assert!(matches!(
		error,
		MediaError::UnsupportedTask { ref model, task, .. }
			if model == IMAGE_MODEL && task == MediaTask::ImageEdit
	));

	let error = validate_request(IMAGE_MODEL, "   ", MediaTask::TextToImage).expect_err("blank prompt");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message == "MiniMax prompt/text must not be empty"
	));

	assert!(validate_request(IMAGE_MODEL, "a castle", MediaTask::TextToImage).is_ok());
}

#[test]
fn video_geometry_must_be_an_aspect_ratio() {
	let error = aspect_ratio(
		Some(OutputGeometry::Dimensions {
			width: 1280,
			height: 720,
		}),
		"16:9",
		VIDEO_RATIOS,
	)
	.expect_err("dimensions");

	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "geometry"
				&& reason == "MiniMax video requires an aspect ratio; select resolution with provider_options.minimax.resolution"
	));

	assert_eq!(aspect_ratio(None, "16:9", VIDEO_RATIOS).ok(), Some("16:9".to_string()));
	assert_eq!(
		aspect_ratio(
			Some(OutputGeometry::AspectRatio { width: 4, height: 3 }),
			"16:9",
			VIDEO_RATIOS
		)
		.ok(),
		Some("4:3".to_string())
	);
	assert!(aspect_ratio(
		Some(OutputGeometry::AspectRatio { width: 5, height: 4 }),
		"16:9",
		VIDEO_RATIOS
	)
	.is_err());
}

#[test]
fn an_unknown_task_status_is_an_invalid_response() {
	let error =
		task_state(&json!({"status": "thinking"}), &handle(MediaTask::TextToVideo)).expect_err("unknown status");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. } if message == "unknown task.status 'thinking'"
	));
}

#[test]
fn an_h3_output_format_must_be_one_minimax_reports() {
	assert_eq!(h3_image_media_type("png").ok(), Some("image/png"));
	assert_eq!(h3_image_media_type("jpeg").ok(), Some("image/jpeg"));
	assert_eq!(h3_image_media_type("jpg").ok(), Some("image/jpeg"));
	assert_eq!(h3_image_media_type("webp").ok(), Some("image/webp"));

	let error = h3_image_media_type("gif").expect_err("unknown format");
	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. } if message == "unknown data.output_format 'gif'"
	));
}

#[test]
fn the_image_container_is_read_from_the_bytes() {
	assert_eq!(image_media_type(b"\x89PNG\r\n\x1a\nimage").ok(), Some("image/png"));
	assert_eq!(image_media_type(b"\xff\xd8\xff\xe0jpeg").ok(), Some("image/jpeg"));
	assert_eq!(image_media_type(b"RIFF0000WEBPdata").ok(), Some("image/webp"));

	let error = image_media_type(b"not-an-image").expect_err("unknown container");
	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. }
			if message == "data.image_base64 contains no recognizable image"
	));
}

// --------------------------------------------------------------- requests

#[tokio::test]
#[serial_test::serial]
async fn a_permission_status_code_is_reported_as_a_permission_error() {
	let (mock, _env) = start_mock(vec![(
		200,
		json!({"base_resp": {"status_code": 2038, "status_msg": "no permission"}}).to_string(),
	)]);
	let provider = MinimaxMediaProvider::new();

	let error = provider
		.submit_image(ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL))
		.await
		.expect_err("permission");

	assert!(
		matches!(error, MediaError::Permission { ref provider, ref message }
			if provider == PROVIDER && message == "no permission"),
		"{error}"
	);
	assert_eq!(mock.requests().len(), 1);
}

#[tokio::test]
#[serial_test::serial]
async fn an_unknown_status_code_is_reported_as_an_api_error() {
	let (_mock, _env) = start_mock(vec![(
		200,
		json!({"base_resp": {"status_code": 9999, "status_msg": "boom"}}).to_string(),
	)]);
	let provider = MinimaxMediaProvider::new();

	let error = provider
		.submit_image(ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL))
		.await
		.expect_err("unknown code");

	assert!(
		matches!(error, MediaError::Api { status: 200, ref message, .. } if message == "boom (9999)"),
		"{error}"
	);
}

#[tokio::test]
#[serial_test::serial]
async fn a_missing_metadata_field_is_an_invalid_response() {
	let encoded = base64::engine::general_purpose::STANDARD.encode(b"\x89PNG\r\n\x1a\nimage");
	let mut reply = success_envelope();
	reply["data"] = json!({"image_base64": [encoded]});
	let (_mock, _env) = start_mock(vec![(200, reply.to_string())]);
	let provider = MinimaxMediaProvider::new();

	let error = provider
		.submit_image(ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL))
		.await
		.expect_err("no metadata");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. } if message == "missing metadata"
	));
}

#[tokio::test]
#[serial_test::serial]
async fn a_non_string_image_entry_is_an_invalid_response() {
	let mut reply = success_envelope();
	reply["data"] = json!({"image_base64": [42]});
	reply["metadata"] = json!({"success_count": "1", "failed_count": "0"});
	let (_mock, _env) = start_mock(vec![(200, reply.to_string())]);
	let provider = MinimaxMediaProvider::new();

	let error = provider
		.submit_image(ImageGenerationRequest::new("a castle").with_model(IMAGE_MODEL))
		.await
		.expect_err("non-string image");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. }
			if message == "data.image_base64 contains a non-string image"
	));
}

#[tokio::test]
async fn an_immediate_provider_refuses_transcription_polling_and_cancellation() {
	let provider = MinimaxMediaProvider::new();
	let job = handle(MediaTask::SpeechToText);

	let error = provider
		.poll_transcription(&job)
		.await
		.expect_err("no transcription jobs");
	assert!(matches!(
		error,
		MediaError::UnsupportedTask {
			task: MediaTask::SpeechToText,
			..
		}
	));
	assert!(matches!(
		provider
			.cancel_transcription(&job)
			.await
			.expect_err("no transcription jobs"),
		MediaError::UnsupportedTask {
			task: MediaTask::SpeechToText,
			..
		}
	));
}
