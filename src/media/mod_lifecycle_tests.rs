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

//! Lifecycle tests for the shared media entry points: the `generate_*` and
//! `transcribe` helpers that submit and wait, the four waiters' local
//! timeout/cancellation contracts, and the artifact download trust boundary.

use super::*;
use crate::test_support::env::EnvGuard;
use crate::test_support::mock_http::MockHttp;
use base64::Engine as _;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

// ------------------------------------------------------------ generate_* API

fn openrouter_mock(replies: Vec<(u16, String)>) -> (MockHttp, EnvGuard) {
	let mock = MockHttp::start(replies);
	let env = EnvGuard::new()
		.set("OPENROUTER_MEDIA_API_URL", mock.base_url())
		.set("OPENROUTER_API_KEY", "mock-key");
	(mock, env)
}

#[tokio::test]
#[serial_test::serial]
async fn generate_image_submits_and_returns_inline_artifacts_with_the_provider_cost() {
	let encoded = base64::engine::general_purpose::STANDARD.encode(b"image-bytes");
	let (mock, _env) = openrouter_mock(vec![(
		200,
		format!(r#"{{"data":[{{"b64_json":"{encoded}","media_type":"image/png"}}],"usage":{{"cost":0.02}}}}"#),
	)]);

	let result = generate_image("openrouter:openai/gpt-image-1", ImageGenerationRequest::new("a castle"))
		.await
		.expect("image generated");
	assert_eq!(result.artifacts.len(), 1);
	assert_eq!(result.artifacts[0].media_type, "image/png");
	assert!(matches!(&result.artifacts[0].source, ArtifactSource::Inline(bytes) if bytes == b"image-bytes"));
	let usage = result.usage.expect("usage present");
	assert_eq!(usage.provider_reported_cost, Some(0.02));
	assert!(result.warnings.is_empty(), "a reported cost needs no warning");

	let requests = mock.requests();
	assert_eq!(requests.len(), 1);
	assert_eq!(requests[0].method, "POST");
	assert_eq!(requests[0].path, "/images");
	let body: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(body["model"], "openai/gpt-image-1");
	assert_eq!(body["prompt"], "a castle");
}

#[tokio::test]
#[serial_test::serial]
async fn generate_video_submits_then_polls_the_handle_it_received() {
	let (mock, _env) = openrouter_mock(vec![
		(200, r#"{"id":"job-1","status":"queued"}"#.to_string()),
		(
			200,
			r#"{"id":"job-1","status":"completed","unsigned_urls":["https://cdn.example.test/clip.mp4"],"usage":{"cost":0.5},"generation_id":"gen-1"}"#
				.to_string(),
		),
	]);

	let mut request = VideoGenerationRequest::new("a lighthouse");
	request.duration_secs = Some(4.0);
	request.request_options.polling_interval = Duration::from_millis(1);

	let result = generate_video("openrouter:google/veo-3.1", request)
		.await
		.expect("video generated");
	assert_eq!(result.artifacts.len(), 1);
	assert_eq!(result.artifacts[0].media_type, "video/mp4");
	assert!(matches!(
		&result.artifacts[0].source,
		ArtifactSource::Url(url) if url == "https://cdn.example.test/clip.mp4"
	));
	assert_eq!(
		result.artifacts[0]
			.metadata
			.get("requires_auth")
			.and_then(serde_json::Value::as_bool),
		Some(true),
		"an unsigned OpenRouter URL needs the provider key to download"
	);
	let usage = result.usage.expect("usage present");
	assert_eq!(usage.provider_reported_cost, Some(0.5));
	assert_eq!(result.provider_metadata["generation_id"], "gen-1");

	let requests = mock.requests();
	assert_eq!(requests.len(), 2, "submit then one poll");
	assert_eq!(
		(requests[0].method.as_str(), requests[0].path.as_str()),
		("POST", "/videos")
	);
	assert_eq!(
		(requests[1].method.as_str(), requests[1].path.as_str()),
		("GET", "/videos/job-1")
	);
	let body: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(body["model"], "google/veo-3.1");
	assert_eq!(body["duration"], 4);
}

/// A job the provider reports failed must surface as the provider's failure,
/// not as a local timeout or a lost handle.
#[tokio::test]
#[serial_test::serial]
async fn generate_video_returns_the_remote_failure_the_poll_reported() {
	let (_mock, _env) = openrouter_mock(vec![
		(200, r#"{"id":"job-1","status":"queued"}"#.to_string()),
		(
			200,
			r#"{"id":"job-1","status":"failed","error":"content policy"}"#.to_string(),
		),
	]);

	let mut request = VideoGenerationRequest::new("a lighthouse");
	request.request_options.polling_interval = Duration::from_millis(1);
	let error = generate_video("openrouter:google/veo-3.1", request)
		.await
		.expect_err("a failed job is an error");
	assert!(matches!(
		error,
		MediaError::RemoteFailure(ref failure)
			if failure.category == FailureCategory::RemoteJob
				&& failure.message == "content policy"
				&& failure.provider_code.as_deref() == Some("failed")
	));
}

#[tokio::test]
#[serial_test::serial]
async fn synthesize_speech_bills_the_input_characters_it_sent() {
	let (mock, _env) = openrouter_mock(vec![(200, r#"{"audio":"ignored"}"#.to_string())]);

	let result = synthesize_speech(
		"openrouter:openai/tts-1",
		SpeechSynthesisRequest::new("hello there", "alloy"),
	)
	.await
	.expect("speech synthesized");
	assert_eq!(result.artifact.kind, MediaKind::Audio);
	assert!(
		matches!(&result.artifact.source, ArtifactSource::Inline(bytes) if bytes == br#"{"audio":"ignored"}"#),
		"the audio body is returned as it arrived"
	);
	let usage = result.usage.expect("usage present");
	assert_eq!(usage.line_items.len(), 1);
	assert_eq!(usage.line_items[0].unit, UsageUnit::Characters);
	assert_eq!(usage.line_items[0].quantity, 11.0);
	assert_eq!(usage.provider_reported_cost, None);
	assert!(
		result
			.warnings
			.iter()
			.any(|warning| warning.code == WarningCode::CostUnavailable),
		"a response without a generation id cannot report a cost"
	);

	let requests = mock.requests();
	assert_eq!(requests[0].path, "/audio/speech");
	let body: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(body["model"], "openai/tts-1");
	assert_eq!(body["input"], "hello there");
	assert_eq!(body["voice"], "alloy");
}

#[tokio::test]
#[serial_test::serial]
async fn transcribe_sends_inline_audio_and_returns_the_parsed_transcript() {
	let (mock, _env) = openrouter_mock(vec![(
		200,
		r#"{"text":"hello world","language":"en","duration":1.5,"usage":{"cost":0.01,"seconds":1.5}}"#.to_string(),
	)]);

	let request = TranscriptionRequest::new(MediaSource::Bytes {
		data: b"audio-bytes".to_vec(),
		media_type: "audio/wav".to_string(),
	});
	let result = transcribe("openrouter:openai/whisper-1", request)
		.await
		.expect("transcribed");
	assert_eq!(result.text, "hello world");
	assert_eq!(result.language.as_deref(), Some("en"));
	assert_eq!(result.duration_secs, Some(1.5));
	assert_eq!(result.usage.and_then(|usage| usage.provider_reported_cost), Some(0.01));

	let requests = mock.requests();
	assert_eq!(requests[0].path, "/audio/transcriptions");
	let body: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(body["model"], "openai/whisper-1");
	assert_eq!(body["input_audio"]["format"], "wav");
	assert_eq!(
		body["input_audio"]["data"],
		base64::engine::general_purpose::STANDARD.encode(b"audio-bytes")
	);
}

#[tokio::test]
async fn an_unknown_provider_is_refused_before_a_request_is_built() {
	let error = generate_image("nope:model", ImageGenerationRequest::new("a castle"))
		.await
		.expect_err("unknown provider");
	assert!(matches!(error, MediaError::UnsupportedProvider(name) if name == "nope"));

	let error = transcribe(
		"nope:model",
		TranscriptionRequest::new(MediaSource::Bytes {
			data: Vec::new(),
			media_type: "audio/wav".to_string(),
		}),
	)
	.await
	.expect_err("unknown provider");
	assert!(matches!(error, MediaError::UnsupportedProvider(name) if name == "nope"));
}

// ------------------------------------------------------------------ waiters

fn descriptor(model: &str, task: MediaTask) -> MediaModelDescriptor {
	MediaModelDescriptor {
		provider: "scripted".to_string(),
		model: model.to_string(),
		tasks: vec![task],
		input_modalities: vec![Modality::Text],
		output_modalities: vec![Modality::Image],
		execution: ExecutionCapabilities {
			immediate: CapabilitySupport::Supported,
			persistent_jobs: CapabilitySupport::Supported,
			polling: CapabilitySupport::Supported,
			cancellation: CapabilitySupport::Unsupported,
			progress: CapabilitySupport::Unknown,
			webhooks: CapabilitySupport::Unsupported,
			binary_streaming: CapabilitySupport::Unsupported,
			resumable: CapabilitySupport::Supported,
		},
		parameters: ParameterCapabilities {
			count: CapabilitySupport::Unknown,
			seed: CapabilitySupport::Unknown,
			dimensions: CapabilitySupport::Unknown,
			aspect_ratio: CapabilitySupport::Unknown,
			duration: CapabilitySupport::Unknown,
			mask: CapabilitySupport::Unsupported,
			negative_prompt: CapabilitySupport::Unknown,
			output_format: CapabilitySupport::Unknown,
		},
		limits: MediaLimits::default(),
		provider_options_schema: None,
	}
}

fn scripted_handle(task: MediaTask) -> JobHandle {
	JobHandle {
		provider: "scripted".to_string(),
		model: "model".to_string(),
		task,
		remote_id: "job-1".to_string(),
		cost_estimate: None,
		warnings: Vec::new(),
		expected_outputs: None,
	}
}

fn operation<T>(
	status: OperationStatus,
	handle: Option<JobHandle>,
	result: Option<T>,
	error: Option<GenerationFailure>,
) -> Operation<T> {
	Operation {
		handle,
		status,
		progress: None,
		result,
		error,
		created_at: None,
		started_at: None,
		completed_at: None,
		provider_metadata: serde_json::Value::Null,
	}
}

fn artifact(kind: MediaKind, media_type: &str, source: ArtifactSource) -> MediaArtifact {
	MediaArtifact {
		kind,
		media_type: media_type.to_string(),
		source,
		size_bytes: None,
		dimensions: None,
		duration_secs: None,
		frame_rate: None,
		sample_rate_hz: None,
		channels: None,
		expires_at: None,
		metadata: serde_json::Value::Null,
	}
}

fn image_result() -> ImageGenerationResult {
	ImageGenerationResult {
		artifacts: vec![artifact(
			MediaKind::Image,
			"image/png",
			ArtifactSource::Inline(b"png".to_vec()),
		)],
		usage: None,
		warnings: Vec::new(),
		safety: SafetyReport::default(),
		provider_metadata: serde_json::Value::Null,
	}
}

fn speech_result() -> SpeechSynthesisResult {
	SpeechSynthesisResult {
		artifact: artifact(MediaKind::Audio, "audio/mpeg", ArtifactSource::Inline(b"mp3".to_vec())),
		usage: None,
		warnings: Vec::new(),
		provider_metadata: serde_json::Value::Null,
	}
}

fn transcription_result() -> TranscriptionResult {
	TranscriptionResult {
		text: "hello".to_string(),
		language: None,
		duration_secs: None,
		segments: Vec::new(),
		words: Vec::new(),
		usage: None,
		warnings: Vec::new(),
		provider_metadata: serde_json::Value::Null,
	}
}

fn video_result() -> VideoGenerationResult {
	VideoGenerationResult {
		artifacts: vec![artifact(
			MediaKind::Video,
			"video/mp4",
			ArtifactSource::Url("https://cdn.example.test/clip.mp4".to_string()),
		)],
		usage: None,
		warnings: Vec::new(),
		safety: SafetyReport::default(),
		provider_metadata: serde_json::Value::Null,
	}
}

#[derive(Default)]
struct ScriptedProvider {
	image: Mutex<VecDeque<Operation<ImageGenerationResult>>>,
	speech: Mutex<VecDeque<Operation<SpeechSynthesisResult>>>,
	transcription: Mutex<VecDeque<Operation<TranscriptionResult>>>,
	video: Mutex<VecDeque<Operation<VideoGenerationResult>>>,
	polls: AtomicUsize,
}

impl ScriptedProvider {
	fn queued<T>(queue: &Mutex<VecDeque<Operation<T>>>) -> MediaResult<Operation<T>> {
		queue
			.lock()
			.map_err(|_| MediaError::InvalidRequest("scripted queue poisoned".to_string()))?
			.pop_front()
			.ok_or_else(|| MediaError::InvalidRequest("no scripted poll response".to_string()))
	}
}

#[async_trait::async_trait]
impl ImageGenerationProvider for ScriptedProvider {
	fn name(&self) -> &str {
		"scripted"
	}

	fn supports_model(&self, _model: &str) -> bool {
		true
	}

	fn capabilities(&self, model: &str) -> ImageCapabilities {
		descriptor(model, MediaTask::TextToImage)
	}

	async fn submit_image(&self, _request: ImageGenerationRequest) -> MediaResult<Operation<ImageGenerationResult>> {
		Err(MediaError::InvalidRequest("not used".to_string()))
	}

	async fn poll_image(&self, _handle: &JobHandle) -> MediaResult<Operation<ImageGenerationResult>> {
		self.polls.fetch_add(1, Ordering::Relaxed);
		Self::queued(&self.image)
	}

	async fn cancel_image(&self, _handle: &JobHandle) -> MediaResult<()> {
		Ok(())
	}
}

#[async_trait::async_trait]
impl SpeechSynthesisProvider for ScriptedProvider {
	fn name(&self) -> &str {
		"scripted"
	}

	fn supports_model(&self, _model: &str) -> bool {
		true
	}

	fn capabilities(&self, model: &str) -> SpeechCapabilities {
		descriptor(model, MediaTask::TextToSpeech)
	}

	async fn submit_speech(&self, _request: SpeechSynthesisRequest) -> MediaResult<Operation<SpeechSynthesisResult>> {
		Err(MediaError::InvalidRequest("not used".to_string()))
	}

	async fn poll_speech(&self, _handle: &JobHandle) -> MediaResult<Operation<SpeechSynthesisResult>> {
		self.polls.fetch_add(1, Ordering::Relaxed);
		Self::queued(&self.speech)
	}

	async fn cancel_speech(&self, _handle: &JobHandle) -> MediaResult<()> {
		Ok(())
	}
}

#[async_trait::async_trait]
impl TranscriptionProvider for ScriptedProvider {
	fn name(&self) -> &str {
		"scripted"
	}

	fn supports_model(&self, _model: &str) -> bool {
		true
	}

	fn capabilities(&self, model: &str) -> TranscriptionCapabilities {
		descriptor(model, MediaTask::SpeechToText)
	}

	async fn submit_transcription(
		&self,
		_request: TranscriptionRequest,
	) -> MediaResult<Operation<TranscriptionResult>> {
		Err(MediaError::InvalidRequest("not used".to_string()))
	}

	async fn poll_transcription(&self, _handle: &JobHandle) -> MediaResult<Operation<TranscriptionResult>> {
		self.polls.fetch_add(1, Ordering::Relaxed);
		Self::queued(&self.transcription)
	}

	async fn cancel_transcription(&self, _handle: &JobHandle) -> MediaResult<()> {
		Ok(())
	}
}

#[async_trait::async_trait]
impl VideoGenerationProvider for ScriptedProvider {
	fn name(&self) -> &str {
		"scripted"
	}

	fn supports_model(&self, _model: &str) -> bool {
		true
	}

	fn capabilities(&self, model: &str) -> VideoCapabilities {
		descriptor(model, MediaTask::TextToVideo)
	}

	async fn submit_video(&self, _request: VideoGenerationRequest) -> MediaResult<Operation<VideoGenerationResult>> {
		Err(MediaError::InvalidRequest("not used".to_string()))
	}

	async fn poll_video(&self, _handle: &JobHandle) -> MediaResult<Operation<VideoGenerationResult>> {
		self.polls.fetch_add(1, Ordering::Relaxed);
		Self::queued(&self.video)
	}

	async fn cancel_video(&self, _handle: &JobHandle) -> MediaResult<()> {
		Ok(())
	}
}

fn fast_options() -> RequestOptions {
	RequestOptions {
		polling_interval: Duration::from_millis(1),
		wait_timeout: Some(Duration::from_secs(5)),
		..RequestOptions::default()
	}
}

#[tokio::test]
async fn a_terminal_success_is_returned_without_polling() {
	let provider = ScriptedProvider::default();

	let image = wait_image(
		&provider,
		operation(OperationStatus::Succeeded, None, Some(image_result()), None),
		&fast_options(),
	)
	.await
	.expect("image result");
	assert_eq!(image.artifacts.len(), 1);

	let speech = wait_speech(
		&provider,
		operation(OperationStatus::Succeeded, None, Some(speech_result()), None),
		&fast_options(),
	)
	.await
	.expect("speech result");
	assert_eq!(speech.artifact.media_type, "audio/mpeg");

	let transcription = wait_transcription(
		&provider,
		operation(OperationStatus::Succeeded, None, Some(transcription_result()), None),
		&fast_options(),
	)
	.await
	.expect("transcription result");
	assert_eq!(transcription.text, "hello");

	let video = wait_video(
		&provider,
		operation(OperationStatus::Succeeded, None, Some(video_result()), None),
		&fast_options(),
	)
	.await
	.expect("video result");
	assert_eq!(video.artifacts[0].media_type, "video/mp4");

	assert_eq!(provider.polls.load(Ordering::Relaxed), 0);
}

/// The provider's own failure is what the caller acts on: category, message
/// and code are carried through, never replaced by a local one.
#[tokio::test]
async fn a_remote_failure_is_returned_as_the_provider_reported_it() {
	let provider = ScriptedProvider::default();
	let failure = GenerationFailure {
		category: FailureCategory::ContentPolicy,
		message: "prompt blocked".to_string(),
		provider_code: Some("content_policy".to_string()),
		http_status: Some(400),
		request_id: Some("req-1".to_string()),
		provider_metadata: serde_json::json!({"reason": "safety"}),
	};

	let error = wait_image(
		&provider,
		operation(
			OperationStatus::Failed,
			Some(scripted_handle(MediaTask::TextToImage)),
			None,
			Some(failure.clone()),
		),
		&fast_options(),
	)
	.await
	.expect_err("a failed job is an error");
	assert!(matches!(error, MediaError::RemoteFailure(ref returned) if *returned == failure));
	assert_eq!(provider.polls.load(Ordering::Relaxed), 0);
}

/// A terminal status without an error payload still ends the wait with a
/// failure, so a caller never keeps polling a job the provider has closed.
#[tokio::test]
async fn a_terminal_status_without_an_error_still_reports_a_failure() {
	let provider = ScriptedProvider::default();

	let error = wait_speech(
		&provider,
		operation(
			OperationStatus::Cancelled,
			Some(scripted_handle(MediaTask::TextToSpeech)),
			None,
			None,
		),
		&fast_options(),
	)
	.await
	.expect_err("cancelled is terminal");
	assert!(matches!(
		error,
		MediaError::RemoteFailure(ref failure)
			if failure.category == FailureCategory::RemoteJob && failure.message.contains("Cancelled")
	));

	let error = wait_transcription(
		&provider,
		operation(
			OperationStatus::Expired,
			Some(scripted_handle(MediaTask::SpeechToText)),
			None,
			None,
		),
		&fast_options(),
	)
	.await
	.expect_err("expired is terminal");
	assert!(matches!(
		error,
		MediaError::RemoteFailure(ref failure)
			if failure.category == FailureCategory::RemoteJob && failure.message.contains("Expired")
	));
}

#[tokio::test]
async fn a_non_terminal_operation_without_a_handle_is_an_invalid_response() {
	let provider = ScriptedProvider::default();
	let error = wait_transcription(
		&provider,
		operation(OperationStatus::Queued, None, None, None),
		&fast_options(),
	)
	.await
	.expect_err("no handle to poll with");
	assert!(matches!(
		error,
		MediaError::InvalidResponse { message, .. } if message.contains("no resumable handle")
	));
	assert_eq!(provider.polls.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn a_timeout_returns_the_resumable_handle_without_polling() {
	let provider = ScriptedProvider::default();
	let handle = scripted_handle(MediaTask::TextToVideo);
	let options = RequestOptions {
		wait_timeout: Some(Duration::ZERO),
		..fast_options()
	};

	let error = wait_video(
		&provider,
		operation(OperationStatus::Queued, Some(handle.clone()), None, None),
		&options,
	)
	.await
	.expect_err("timed out");
	assert!(matches!(error, MediaError::WaitTimeout { handle: returned } if *returned == handle));
	assert_eq!(
		provider.polls.load(Ordering::Relaxed),
		0,
		"a timeout must not create traffic"
	);
}

#[tokio::test]
async fn a_timeout_that_elapses_during_the_poll_interval_stops_the_wait() {
	let provider = ScriptedProvider::default();
	let options = RequestOptions {
		polling_interval: Duration::from_secs(5),
		wait_timeout: Some(Duration::from_millis(20)),
		..RequestOptions::default()
	};
	let started = Instant::now();

	let error = wait_image(
		&provider,
		operation(
			OperationStatus::Running,
			Some(scripted_handle(MediaTask::TextToImage)),
			None,
			None,
		),
		&options,
	)
	.await
	.expect_err("timed out");
	assert!(matches!(error, MediaError::WaitTimeout { .. }));
	assert!(
		started.elapsed() < Duration::from_secs(2),
		"the wait must end at the timeout, not after the full polling interval"
	);
	assert_eq!(provider.polls.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn cancellation_during_the_poll_interval_stops_the_wait() {
	let provider = ScriptedProvider::default();
	let (sender, receiver) = tokio::sync::watch::channel(false);
	let options = RequestOptions {
		polling_interval: Duration::from_secs(5),
		wait_timeout: Some(Duration::from_secs(30)),
		cancellation_token: Some(receiver),
		..RequestOptions::default()
	};
	tokio::spawn(async move {
		tokio::time::sleep(Duration::from_millis(20)).await;
		let _ = sender.send(true);
	});
	let started = Instant::now();

	let error = wait_speech(
		&provider,
		operation(
			OperationStatus::Running,
			Some(scripted_handle(MediaTask::TextToSpeech)),
			None,
			None,
		),
		&options,
	)
	.await
	.expect_err("cancelled");
	assert!(matches!(error, MediaError::LocalWaitCancelled { .. }));
	assert!(started.elapsed() < Duration::from_secs(2));
	assert_eq!(
		provider.polls.load(Ordering::Relaxed),
		0,
		"a local cancellation must not reach the provider"
	);
}

#[tokio::test]
async fn a_token_update_that_is_not_a_cancellation_does_not_stop_the_wait() {
	let provider = ScriptedProvider::default();
	provider.transcription.lock().expect("queue").push_back(operation(
		OperationStatus::Succeeded,
		Some(scripted_handle(MediaTask::SpeechToText)),
		Some(transcription_result()),
		None,
	));
	let (sender, receiver) = tokio::sync::watch::channel(false);
	let options = RequestOptions {
		polling_interval: Duration::from_secs(5),
		wait_timeout: Some(Duration::from_secs(30)),
		cancellation_token: Some(receiver),
		..RequestOptions::default()
	};
	tokio::spawn(async move {
		tokio::time::sleep(Duration::from_millis(20)).await;
		let _ = sender.send(false);
	});
	let started = Instant::now();

	let result = wait_transcription(
		&provider,
		operation(
			OperationStatus::Queued,
			Some(scripted_handle(MediaTask::SpeechToText)),
			None,
			None,
		),
		&options,
	)
	.await
	.expect("the wait continues");
	assert_eq!(result.text, "hello");
	assert!(started.elapsed() < Duration::from_secs(2));
	assert_eq!(provider.polls.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn the_waiter_polls_until_the_provider_reports_success() {
	let provider = ScriptedProvider::default();
	{
		let mut queue = provider.image.lock().expect("queue");
		queue.push_back(operation(
			OperationStatus::Running,
			Some(scripted_handle(MediaTask::TextToImage)),
			None,
			None,
		));
		queue.push_back(operation(
			OperationStatus::Succeeded,
			Some(scripted_handle(MediaTask::TextToImage)),
			Some(image_result()),
			None,
		));
	}

	let result = wait_image(
		&provider,
		operation(
			OperationStatus::Queued,
			Some(scripted_handle(MediaTask::TextToImage)),
			None,
			None,
		),
		&fast_options(),
	)
	.await
	.expect("image result");
	assert_eq!(result.artifacts.len(), 1);
	assert_eq!(provider.polls.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn the_speech_waiter_polls_until_the_provider_reports_success() {
	let provider = ScriptedProvider::default();
	{
		let mut queue = provider.speech.lock().expect("queue");
		queue.push_back(operation(
			OperationStatus::Running,
			Some(scripted_handle(MediaTask::TextToSpeech)),
			None,
			None,
		));
		queue.push_back(operation(
			OperationStatus::Succeeded,
			Some(scripted_handle(MediaTask::TextToSpeech)),
			Some(speech_result()),
			None,
		));
	}

	let result = wait_speech(
		&provider,
		operation(
			OperationStatus::Queued,
			Some(scripted_handle(MediaTask::TextToSpeech)),
			None,
			None,
		),
		&fast_options(),
	)
	.await
	.expect("speech result");

	assert!(matches!(
		result.artifact.source,
		ArtifactSource::Inline(ref bytes) if bytes == b"mp3"
	));
	assert_eq!(provider.polls.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn a_poll_failure_stops_the_wait_with_the_provider_error() {
	let provider = ScriptedProvider::default();
	let error = wait_image(
		&provider,
		operation(
			OperationStatus::Queued,
			Some(scripted_handle(MediaTask::TextToImage)),
			None,
			None,
		),
		&fast_options(),
	)
	.await
	.expect_err("the poll failed");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message == "no scripted poll response"));
	assert_eq!(provider.polls.load(Ordering::Relaxed), 1);
}

// -------------------------------------------------------- artifact download

#[tokio::test]
async fn an_inline_artifact_is_copied_within_the_limit() {
	let artifact = artifact(MediaKind::Image, "image/png", ArtifactSource::Inline(b"abc".to_vec()));

	let source = download_artifact(&artifact, 3, None).await.expect("within limit");
	assert!(matches!(
		source,
		MediaSource::Bytes { data, media_type } if data == b"abc" && media_type == "image/png"
	));

	let error = download_artifact(&artifact, 2, None).await.expect_err("over the limit");
	assert!(matches!(error, MediaError::ArtifactTooLarge { maximum: 2 }));
}

#[tokio::test]
async fn a_url_artifact_must_pass_the_trust_boundary_before_any_request() {
	for url in [
		"http://cdn.example.test/a.png",
		"https://127.0.0.1/a.png",
		"https://user:secret@cdn.example.test/a.png",
		"not a url",
	] {
		let artifact = artifact(MediaKind::Image, "image/png", ArtifactSource::Url(url.to_string()));
		let error = download_artifact(&artifact, 1024, None).await.expect_err(url);
		assert!(matches!(error, MediaError::InvalidRequest(_)), "{url} gave {error}");
	}
}

#[tokio::test]
async fn provider_file_and_object_storage_artifacts_need_an_application_fetcher() {
	for source in [
		ArtifactSource::ProviderFileId("file-1".to_string()),
		ArtifactSource::ObjectStorageUri("s3://bucket/a.png".to_string()),
	] {
		let artifact = artifact(MediaKind::Image, "image/png", source);
		let error = download_artifact(&artifact, 1024, None).await.expect_err("no fetcher");
		assert!(matches!(
			error,
			MediaError::InvalidRequest(message) if message.contains("application-owned fetcher")
		));
	}
}

#[tokio::test]
#[serial_test::serial]
async fn an_authenticated_artifact_needs_a_recognized_provider_and_its_key() {
	let mut unknown = artifact(
		MediaKind::Image,
		"image/png",
		ArtifactSource::Url("https://cdn.example.test/a.png".to_string()),
	);
	unknown.metadata = serde_json::json!({"requires_auth": true});
	let error = download_artifact(&unknown, 1024, None).await.expect_err("no provider");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("no recognized provider")
	));

	for (provider, environment) in [("openrouter", "OPENROUTER_API_KEY"), ("replicate", "REPLICATE_API_KEY")] {
		let mut authenticated = artifact(
			MediaKind::Image,
			"image/png",
			ArtifactSource::Url("https://cdn.example.test/a.png".to_string()),
		);
		authenticated.metadata = serde_json::json!({"requires_auth": true, "provider": provider});
		let _env = EnvGuard::new().remove(environment);
		let error = download_artifact(&authenticated, 1024, None).await.expect_err("no key");
		assert!(
			matches!(error, MediaError::MissingApiKey(ref name) if name == environment),
			"{provider} gave {error}"
		);

		let _env = EnvGuard::new().set(environment, "  ");
		let error = download_artifact(&authenticated, 1024, None)
			.await
			.expect_err("blank key");
		assert!(
			matches!(error, MediaError::MissingApiKey(ref name) if name == environment),
			"{provider} with a blank key gave {error}"
		);
	}
}

#[test]
fn artifact_urls_must_be_public_https_without_credentials() {
	for accepted in [
		"https://cdn.example.test/a.png",
		"https://8.8.8.8/a.png",
		"https://[2606:4700::1111]/a.png",
	] {
		validate_artifact_url(accepted).unwrap_or_else(|error| panic!("{accepted} must be accepted: {error}"));
	}
	for refused in [
		"http://cdn.example.test/a.png",
		"https://user:pw@cdn.example.test/a.png",
		"https://user@cdn.example.test/a.png",
		"https://localhost/a.png",
		"https://api.localhost/a.png",
		"https://printer.local/a.png",
		"https://127.0.0.1/a.png",
		"https://10.1.2.3/a.png",
		"https://192.168.1.1/a.png",
		"https://172.16.0.1/a.png",
		"https://169.254.169.254/latest/meta-data",
		"https://0.0.0.0/a.png",
		"https://255.255.255.255/a.png",
		"https://224.0.0.1/a.png",
		"https://[::1]/a.png",
		"https://[::ffff:127.0.0.1]/a.png",
		"https://[::ffff:10.1.2.3]/a.png",
		"https://[::ffff:169.254.169.254]/latest/meta-data",
		"https://[::]/a.png",
		"https://[fd00::1]/a.png",
		"https://[fe80::1]/a.png",
		"https://[ff02::1]/a.png",
		"ftp://cdn.example.test/a.png",
	] {
		assert!(validate_artifact_url(refused).is_err(), "{refused} must be refused");
	}
}

#[test]
fn media_type_compatibility_fails_closed() {
	assert!(compatible_media_types("image/png", "image/png"));
	assert!(compatible_media_types("application/octet-stream", "text/html"));
	assert!(compatible_media_types("image/*", "image/jpeg"));
	assert!(!compatible_media_types("image/png", "image/jpeg"));
	assert!(!compatible_media_types("image/*", "video/mp4"));
	assert!(
		!compatible_media_types("image", "image/png"),
		"an expected type without a subtype"
	);
	assert!(
		!compatible_media_types("image/png", "image"),
		"an actual type without a subtype"
	);
}
