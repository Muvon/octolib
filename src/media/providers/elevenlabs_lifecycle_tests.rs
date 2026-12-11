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

//! Behaviour tests for the ElevenLabs adapter beyond the parser cases in
//! `elevenlabs.rs` and the endpoint tests in `elevenlabs_http_tests.rs`:
//! what each lane's descriptor promises, what a speech request puts on the
//! wire, how the streaming route differs, and what an immediate provider
//! refuses.

use super::*;
use crate::test_support::env::EnvGuard;
use crate::test_support::mock_http::MockHttp;

const VOICE: &str = "voice_1";
const SPEECH_MODEL: &str = "eleven_multilingual_v2";
const SCRIBE_MODEL: &str = "scribe_v1";

/// Start the mock and point the adapter at it. The guard restores the
/// environment when the test ends, pass or fail.
fn start_mock(replies: Vec<(u16, String)>) -> (MockHttp, EnvGuard) {
	let mock = MockHttp::start(replies);
	let env = EnvGuard::new()
		.set(API_BASE_ENV, mock.base_url())
		.set(API_KEY_ENV, "mock-key");
	(mock, env)
}

fn elevenlabs_options(value: Value) -> ProviderOptions {
	let mut options = ProviderOptions::new();
	options.insert(PROVIDER.to_string(), value);
	options
}

fn speech_request() -> SpeechSynthesisRequest {
	SpeechSynthesisRequest::new("hello", VOICE).with_model(SPEECH_MODEL)
}

fn handle(model: &str, task: MediaTask) -> JobHandle {
	JobHandle {
		provider: PROVIDER.to_string(),
		model: model.to_string(),
		task,
		remote_id: "immediate".to_string(),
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
fn speech_and_transcription_descriptors_differ_where_the_api_does() {
	let provider = ElevenLabsMediaProvider::new();

	let speech = SpeechSynthesisProvider::capabilities(&provider, SPEECH_MODEL);
	assert_eq!(speech.provider, PROVIDER);
	assert_eq!(speech.model, SPEECH_MODEL);
	assert_eq!(speech.tasks, vec![MediaTask::TextToSpeech]);
	assert_eq!(speech.input_modalities, vec![Modality::Text]);
	assert_eq!(speech.output_modalities, vec![Modality::Audio]);
	assert_eq!(speech.execution.immediate, CapabilitySupport::Supported);
	assert_eq!(speech.execution.persistent_jobs, CapabilitySupport::Unsupported);
	assert_eq!(speech.execution.polling, CapabilitySupport::Unsupported);
	assert_eq!(speech.execution.cancellation, CapabilitySupport::Unsupported);
	assert_eq!(speech.execution.progress, CapabilitySupport::Unsupported);
	assert_eq!(speech.execution.webhooks, CapabilitySupport::Unsupported);
	assert_eq!(speech.execution.binary_streaming, CapabilitySupport::Supported);
	assert_eq!(speech.execution.resumable, CapabilitySupport::Unsupported);
	assert_eq!(speech.parameters.seed, CapabilitySupport::Supported);
	assert_eq!(speech.parameters.output_format, CapabilitySupport::Supported);
	assert_eq!(speech.parameters.count, CapabilitySupport::Unsupported);
	assert_eq!(speech.parameters.duration, CapabilitySupport::Unsupported);
	assert_eq!(
		speech.limits.supported_formats,
		vec!["mp3".to_string(), "pcm".to_string(), "ogg".to_string()]
	);
	assert_eq!(speech.provider_options_schema, Some(elevenlabs_options_schema()));

	let transcription = TranscriptionProvider::capabilities(&provider, SCRIBE_MODEL);
	assert_eq!(transcription.tasks, vec![MediaTask::SpeechToText]);
	assert_eq!(transcription.input_modalities, vec![Modality::Audio]);
	assert_eq!(transcription.output_modalities, vec![Modality::Text]);
	assert_eq!(transcription.execution.binary_streaming, CapabilitySupport::Unsupported);
}

#[test]
fn a_task_elevenlabs_does_not_route_promises_no_modalities() {
	let provider = ElevenLabsMediaProvider::new();

	let descriptor = provider.descriptor(SPEECH_MODEL, MediaTask::TextToImage);

	assert!(descriptor.input_modalities.is_empty());
	assert!(descriptor.output_modalities.is_empty());
	assert_eq!(descriptor.execution.binary_streaming, CapabilitySupport::Unsupported);
}

#[test]
fn both_lanes_name_elevenlabs_and_refuse_malformed_models() {
	let provider = ElevenLabsMediaProvider::new();

	assert_eq!(SpeechSynthesisProvider::name(&provider), PROVIDER);
	assert_eq!(TranscriptionProvider::name(&provider), PROVIDER);
	assert!(SpeechSynthesisProvider::supports_model(&provider, SPEECH_MODEL));
	assert!(TranscriptionProvider::supports_model(&provider, SCRIBE_MODEL));

	for model in [
		"",
		"   ",
		&"m".repeat(129),
		"eleven
v2",
	] {
		assert!(!SpeechSynthesisProvider::supports_model(&provider, model), "{model:?}");
		assert!(!TranscriptionProvider::supports_model(&provider, model), "{model:?}");
	}
}

// ------------------------------------------------------------ pure helpers

#[test]
fn an_audio_spec_must_be_something_elevenlabs_offers() {
	let stereo = AudioOutputSpec {
		channels: Some(2),
		..AudioOutputSpec::default()
	};
	let error = resolve_audio(&stereo).expect_err("stereo");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "output.channels" && reason == "ElevenLabs renders mono audio only"
	));

	let mp3 = AudioOutputSpec {
		sample_rate_hz: Some(48000),
		..AudioOutputSpec::default()
	};
	let error = resolve_audio(&mp3).expect_err("mp3 at 48 kHz");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "output.sample_rate_hz" && reason == "48000 Hz is not offered for this container"
	));

	let pcm = AudioOutputSpec {
		format: AudioFormat::Pcm,
		..AudioOutputSpec::default()
	};
	let error = resolve_audio(&pcm).expect_err("headerless pcm");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message)
			if message == "PCM output requires an explicit output.sample_rate_hz because raw samples carry no header"
	));

	let pcm = AudioOutputSpec {
		format: AudioFormat::Pcm,
		sample_rate_hz: Some(11025),
		..AudioOutputSpec::default()
	};
	let error = resolve_audio(&pcm).expect_err("pcm at 11025 Hz");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, .. } if parameter == "output.sample_rate_hz"
	));

	let ogg = AudioOutputSpec {
		format: AudioFormat::Ogg,
		sample_rate_hz: Some(44100),
		..AudioOutputSpec::default()
	};
	let error = resolve_audio(&ogg).expect_err("ogg at 44.1 kHz");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "output.sample_rate_hz" && reason == "44100 Hz is not offered for this container"
	));

	let wav = AudioOutputSpec {
		format: AudioFormat::Wav,
		..AudioOutputSpec::default()
	};
	let error = resolve_audio(&wav).expect_err("wav");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "output.format"
				&& reason == "ElevenLabs returns mp3, pcm, or opus-in-ogg; wav is not offered"
	));
}

#[test]
fn every_uploaded_media_type_gets_the_file_name_scribe_expects() {
	for (media_type, expected) in [
		("audio/mpeg", "audio.mp3"),
		("audio/wav", "audio.wav"),
		("audio/x-wav", "audio.wav"),
		("audio/flac", "audio.flac"),
		("audio/ogg", "audio.ogg"),
		("audio/aac", "audio.aac"),
		("audio/mp4", "audio.m4a"),
		("audio/m4a", "audio.m4a"),
		("audio/webm", "audio.webm"),
		("video/mp4", "video.mp4"),
		("application/octet-stream", "audio.bin"),
	] {
		assert_eq!(file_name(media_type), expected, "{media_type}");
	}
}

#[test]
fn a_character_rate_prices_the_requested_text() {
	let mut warnings = Vec::new();
	let estimate = CostEstimate {
		unit: UsageUnit::Characters,
		usd_per_unit: 0.25,
		quantity: None,
	};

	let usage = character_usage(5.0, Some(&estimate), &mut warnings);

	assert_eq!(usage.estimated_cost, Some(1.25));
	assert_eq!(usage.line_items.len(), 1);
	assert_eq!(usage.line_items[0].unit, UsageUnit::Characters);
	assert_eq!(usage.line_items[0].quantity, 5.0);
	assert!(warnings.is_empty());

	let mut warnings = Vec::new();
	let usage = character_usage(5.0, None, &mut warnings);
	assert_eq!(usage.estimated_cost, None);
	assert!(warnings
		.iter()
		.any(|warning| warning.code == WarningCode::CostUnavailable));
}

#[test]
fn elevenlabs_options_are_validated_before_a_request_is_built() {
	let rate = parse_options(&elevenlabs_options(
		json!({"cost_estimate": {"unit": "characters", "usd_per_unit": -1.0}}),
	))
	.expect_err("rate");
	assert!(matches!(
		rate,
		MediaError::InvalidRequest(message) if message == "cost_estimate.usd_per_unit must be finite and non-negative"
	));

	let quantity = parse_options(&elevenlabs_options(
		json!({"cost_estimate": {"unit": "characters", "usd_per_unit": 1.0, "quantity": -1.0}}),
	))
	.expect_err("quantity");
	assert!(matches!(
		quantity,
		MediaError::InvalidRequest(message) if message == "cost_estimate.quantity must be finite and non-negative"
	));

	let unknown = parse_options(&elevenlabs_options(json!({"voice": "x"}))).expect_err("unknown key");
	assert!(matches!(
		unknown,
		MediaError::InvalidRequest(message) if message.contains("invalid ElevenLabs provider options")
	));
}

#[test]
fn the_options_schema_is_closed_and_lists_every_documented_field() {
	let schema = elevenlabs_options_schema();

	assert_eq!(schema["type"], json!("object"));
	assert_eq!(schema["additionalProperties"], json!(false));
	let properties = schema["properties"].as_object().expect("properties");
	for field in [
		"voice_settings",
		"seed",
		"previous_text",
		"next_text",
		"diarize",
		"cost_estimate",
	] {
		assert!(properties.contains_key(field), "missing {field}");
	}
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

// --------------------------------------------------------------- requests

#[tokio::test]
#[serial_test::serial]
async fn a_blank_text_is_refused_before_anything_is_sent() {
	let (mock, _env) = start_mock(vec![(200, "audio".to_string())]);
	let provider = ElevenLabsMediaProvider::new();
	let mut request = speech_request();
	request.text = "   ".to_string();

	let error = provider.submit_speech(request).await.expect_err("blank text");

	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message == "prompt/text must not be empty"
	));
	assert!(mock.requests().is_empty());
}

#[tokio::test]
#[serial_test::serial]
async fn a_speech_request_carries_every_documented_field_and_prices_its_characters() {
	let (mock, _env) = start_mock(vec![(200, "audio-bytes".to_string())]);
	let provider = ElevenLabsMediaProvider::new();
	let mut request = speech_request();
	request.language = Some("en".to_string());
	request.speed = Some(1.25);
	request.instructions = Some("be cheerful".to_string());
	request.output = AudioOutputSpec {
		format: AudioFormat::Ogg,
		..AudioOutputSpec::default()
	};
	request.provider_options = elevenlabs_options(json!({
		"voice_settings": {"stability": 0.5},
		"seed": 7,
		"previous_text": "before",
		"next_text": "after",
		"cost_estimate": {"unit": "characters", "usd_per_unit": 0.25}
	}));
	request.request_options.unsupported_parameter_policy = UnsupportedParameterPolicy::WarnAndDrop;
	request.request_options.idempotency_key = Some("key-1".to_string());

	let operation = provider.submit_speech(request).await.expect("speech completed");

	let requests = mock.requests();
	assert_eq!(requests[0].path, "/text-to-speech/voice_1?output_format=opus_48000_128");
	assert_eq!(requests[0].header("xi-api-key"), Some("mock-key"));
	let body = request_body(&mock, 0);
	assert_eq!(body["text"], json!("hello"));
	assert_eq!(body["model_id"], json!(SPEECH_MODEL));
	assert_eq!(body["language_code"], json!("en"));
	assert_eq!(body["voice_settings"]["stability"], json!(0.5));
	assert_eq!(body["voice_settings"]["speed"], json!(1.25));
	assert_eq!(body["seed"], json!(7));
	assert_eq!(body["previous_text"], json!("before"));
	assert_eq!(body["next_text"], json!("after"));
	assert!(body.get("instructions").is_none());

	let result = operation.result.expect("result");
	assert_eq!(result.artifact.media_type, "application/json");
	assert_eq!(result.artifact.sample_rate_hz, Some(48000));
	assert_eq!(result.artifact.channels, Some(1));
	let usage = result.usage.expect("usage");
	assert_eq!(usage.estimated_cost, Some(1.25));
	assert_eq!(usage.line_items[0].quantity, 5.0);

	let dropped: Vec<&str> = result
		.warnings
		.iter()
		.filter(|warning| warning.code == WarningCode::UnsupportedParameterDropped)
		.filter_map(|warning| warning.parameter.as_deref())
		.collect();
	assert!(dropped.contains(&"instructions"), "{dropped:?}");
	assert!(dropped.contains(&"request_options.idempotency_key"), "{dropped:?}");
}

#[tokio::test]
#[serial_test::serial]
async fn instructions_are_refused_under_the_strict_policy() {
	let (mock, _env) = start_mock(vec![(200, "audio-bytes".to_string())]);
	let provider = ElevenLabsMediaProvider::new();
	let mut request = speech_request();
	request.instructions = Some("be cheerful".to_string());

	let error = provider.submit_speech(request).await.expect_err("instructions");

	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "instructions"
				&& reason == "ElevenLabs steers delivery through voice_settings and audio tags, not a free-form instruction field"
	));
	assert!(mock.requests().is_empty());
}

#[tokio::test]
#[serial_test::serial]
async fn a_streaming_request_uses_the_stream_route_and_yields_the_body() {
	let (mock, _env) = start_mock(vec![(200, "audio-bytes".to_string())]);
	let provider = ElevenLabsMediaProvider::new();

	let mut stream = provider.stream_speech(speech_request()).await.expect("stream opened");

	assert_eq!(stream.media_type, "application/json");
	assert_eq!(stream.generation_id, None);
	let mut collected = Vec::new();
	while let Some(chunk) = stream.next_chunk().await.expect("chunk") {
		collected.extend_from_slice(&chunk);
	}
	assert_eq!(collected, b"audio-bytes");
	assert_eq!(
		mock.requests()[0].path,
		"/text-to-speech/voice_1/stream?output_format=mp3_44100_128"
	);
}

#[tokio::test]
#[serial_test::serial]
async fn a_streaming_request_is_refused_before_the_stream_is_opened() {
	let (mock, _env) = start_mock(vec![(200, "audio-bytes".to_string())]);
	let provider = ElevenLabsMediaProvider::new();
	let mut request = speech_request();
	request.voice = "../admin".to_string();

	let error = provider.stream_speech(request).await.expect_err("unsafe voice");

	assert!(matches!(error, MediaError::InvalidRequest(message) if message.contains("voice id")));
	assert!(mock.requests().is_empty());
}

#[tokio::test]
async fn an_immediate_provider_refuses_polling_and_cancellation_on_both_lanes() {
	let provider = ElevenLabsMediaProvider::new();

	let speech = handle(SPEECH_MODEL, MediaTask::TextToSpeech);
	let error = provider.poll_speech(&speech).await.expect_err("no speech jobs");
	assert!(matches!(
		error,
		MediaError::UnsupportedTask { ref provider, ref model, task }
			if provider == PROVIDER && model == SPEECH_MODEL && task == MediaTask::TextToSpeech
	));
	assert!(matches!(
		provider.cancel_speech(&speech).await.expect_err("no speech jobs"),
		MediaError::UnsupportedTask { .. }
	));

	let transcription = handle(SCRIBE_MODEL, MediaTask::SpeechToText);
	let error = provider
		.poll_transcription(&transcription)
		.await
		.expect_err("no transcription jobs");
	assert!(matches!(
		error,
		MediaError::UnsupportedTask { ref model, task, .. }
			if model == SCRIBE_MODEL && task == MediaTask::SpeechToText
	));
	assert!(matches!(
		provider
			.cancel_transcription(&transcription)
			.await
			.expect_err("no transcription jobs"),
		MediaError::UnsupportedTask { .. }
	));
}
