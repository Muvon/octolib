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

//! Behaviour tests for the Cloudflare Workers AI adapter beyond the image
//! endpoint tests in `cloudflare_http_tests.rs` and the parser cases in
//! `cloudflare.rs`: what each lane's descriptor promises, what a plan
//! refuses, how the binary and JSON response shapes are read, and what an
//! immediate provider refuses.

use super::*;
use crate::test_support::env::EnvGuard;
use crate::test_support::mock_http::MockHttp;

const FLUX: &str = "@cf/black-forest-labs/flux-1-schnell";
const LUCID: &str = "@cf/leonardo/lucid-origin";
const PHOENIX: &str = "@cf/leonardo/phoenix-1.0";
const AURA: &str = "@cf/deepgram/aura-1";
const MELO: &str = "@cf/myshell-ai/melotts";
const WHISPER: &str = "@cf/openai/whisper";
const NOVA3: &str = "@cf/deepgram/nova-3";

/// Start the mock and point the adapter at it. The guard restores the
/// environment when the test ends, pass or fail.
fn start_mock(replies: Vec<(u16, String)>) -> (MockHttp, EnvGuard) {
	let mock = MockHttp::start(replies);
	let env = EnvGuard::new()
		.set(API_BASE_ENV, mock.base_url())
		.set(API_KEY_ENV, "mock-key");
	(mock, env)
}

fn cloudflare_options(value: Value) -> ProviderOptions {
	let mut options = ProviderOptions::new();
	options.insert(PROVIDER.to_string(), value);
	options
}

fn lenient() -> RequestOptions {
	RequestOptions {
		unsupported_parameter_policy: UnsupportedParameterPolicy::WarnAndDrop,
		..RequestOptions::default()
	}
}

fn strict() -> RequestOptions {
	RequestOptions {
		unsupported_parameter_policy: UnsupportedParameterPolicy::Error,
		..RequestOptions::default()
	}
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

fn audio() -> MediaSource {
	MediaSource::Bytes {
		data: b"fake-mp3".to_vec(),
		media_type: "audio/mpeg".to_string(),
	}
}

// ------------------------------------------------------------- descriptors

#[test]
fn every_lane_names_cloudflare_and_accepts_only_its_documented_models() {
	let provider = CloudflareMediaProvider::new();

	assert_eq!(ImageGenerationProvider::name(&provider), PROVIDER);
	assert_eq!(SpeechSynthesisProvider::name(&provider), PROVIDER);
	assert_eq!(TranscriptionProvider::name(&provider), PROVIDER);

	for model in [FLUX, LUCID, PHOENIX] {
		assert!(ImageGenerationProvider::supports_model(&provider, model), "{model}");
	}
	for model in [AURA, MELO] {
		assert!(SpeechSynthesisProvider::supports_model(&provider, model), "{model}");
	}
	for model in [WHISPER, NOVA3, "@cf/openai/whisper-large-v3-turbo"] {
		assert!(TranscriptionProvider::supports_model(&provider, model), "{model}");
	}

	assert!(!ImageGenerationProvider::supports_model(&provider, AURA));
	assert!(!SpeechSynthesisProvider::supports_model(&provider, PHOENIX));
	assert!(!TranscriptionProvider::supports_model(&provider, MELO));
}

#[test]
fn each_lane_promises_the_modalities_and_parameters_its_endpoint_returns() {
	let provider = CloudflareMediaProvider::new();

	let image = ImageGenerationProvider::capabilities(&provider, PHOENIX);
	assert_eq!(image.tasks, vec![MediaTask::TextToImage]);
	assert_eq!(image.input_modalities, vec![Modality::Text]);
	assert_eq!(image.output_modalities, vec![Modality::Image]);
	assert_eq!(image.execution.immediate, CapabilitySupport::Supported);
	assert_eq!(image.execution.persistent_jobs, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.polling, CapabilitySupport::Unsupported);
	assert_eq!(image.execution.cancellation, CapabilitySupport::Unsupported);
	assert_eq!(image.parameters.seed, CapabilitySupport::Supported);
	assert_eq!(image.parameters.dimensions, CapabilitySupport::Supported);
	assert_eq!(image.parameters.negative_prompt, CapabilitySupport::Supported);
	assert_eq!(image.parameters.output_format, CapabilitySupport::Unsupported);
	assert_eq!(image.provider_options_schema, Some(options_schema()));

	let flux = ImageGenerationProvider::capabilities(&provider, FLUX);
	assert_eq!(flux.parameters.seed, CapabilitySupport::Unsupported);
	assert_eq!(flux.parameters.dimensions, CapabilitySupport::Unsupported);
	assert_eq!(flux.parameters.negative_prompt, CapabilitySupport::Unsupported);

	let aura = SpeechSynthesisProvider::capabilities(&provider, AURA);
	assert_eq!(aura.input_modalities, vec![Modality::Text]);
	assert_eq!(aura.output_modalities, vec![Modality::Audio]);
	assert_eq!(aura.parameters.output_format, CapabilitySupport::Supported);
	assert_eq!(
		aura.limits.supported_formats,
		vec!["mp3", "wav", "flac", "ogg", "aac", "pcm"]
			.into_iter()
			.map(str::to_string)
			.collect::<Vec<_>>()
	);

	let melo = SpeechSynthesisProvider::capabilities(&provider, MELO);
	assert_eq!(melo.parameters.output_format, CapabilitySupport::Unsupported);
	assert_eq!(melo.limits.supported_formats, vec!["mp3".to_string()]);

	let transcription = TranscriptionProvider::capabilities(&provider, WHISPER);
	assert_eq!(transcription.tasks, vec![MediaTask::SpeechToText]);
	assert_eq!(transcription.input_modalities, vec![Modality::Audio]);
	assert_eq!(transcription.output_modalities, vec![Modality::Text]);
	assert!(transcription.limits.supported_formats.is_empty());

	let unrouted = provider.descriptor(PHOENIX, MediaTask::TextToVideo);
	assert!(unrouted.input_modalities.is_empty());
	assert!(unrouted.output_modalities.is_empty());
}

// ------------------------------------------------------------ pure helpers

#[test]
fn an_image_plan_refuses_what_workers_ai_cannot_do() {
	let phoenix = image_model(PHOENIX).expect("phoenix");
	let flux = image_model(FLUX).expect("flux");
	let lucid = image_model(LUCID).expect("lucid");

	let mut blank = ImageGenerationRequest::new("   ").with_model(PHOENIX);
	blank.request_options = strict();
	let error = plan_image(phoenix, &blank).err().expect("blank prompt");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message == "prompt must not be empty"));

	for (mode, task) in [
		(ImageGenerationMode::Inpaint, MediaTask::Inpainting),
		(ImageGenerationMode::Variation, MediaTask::ImageVariation),
		(ImageGenerationMode::Edit, MediaTask::ImageEdit),
	] {
		let mut request = ImageGenerationRequest::new("a castle").with_model(PHOENIX);
		request.mode = mode;
		request.request_options = strict();
		let error = plan_image(phoenix, &request).err().expect("unsupported mode");
		assert!(
			matches!(error, MediaError::UnsupportedTask { task: actual, .. } if actual == task),
			"{mode:?}: {error}"
		);
	}

	let mut counted = ImageGenerationRequest::new("a castle").with_model(PHOENIX);
	counted.count = Some(2);
	counted.request_options = strict();
	let error = plan_image(phoenix, &counted).err().expect("count");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "count" && reason == "Workers AI renders one image per request"
	));

	let mut formatted = ImageGenerationRequest::new("a castle").with_model(PHOENIX);
	formatted.output_format = Some(ImageFormat::Webp);
	formatted.request_options = strict();
	let error = plan_image(phoenix, &formatted).err().expect("output_format");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, .. } if parameter == "output_format"
	));

	let mut negative = ImageGenerationRequest::new("a castle").with_model(LUCID);
	negative.negative_prompt = Some("blurry".to_string());
	negative.request_options = strict();
	let error = plan_image(lucid, &negative).err().expect("negative_prompt");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "negative_prompt" && reason == "only phoenix-1.0 accepts a negative prompt"
	));

	let mut seeded = ImageGenerationRequest::new("a castle").with_model(FLUX);
	seeded.seed = Some(7);
	seeded.request_options = strict();
	let error = plan_image(flux, &seeded).err().expect("seed");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, .. } if parameter == "seed"
	));

	let mut sized = ImageGenerationRequest::new("a castle").with_model(FLUX);
	sized.geometry = Some(OutputGeometry::Dimensions {
		width: 512,
		height: 512,
	});
	sized.request_options = strict();
	let error = plan_image(flux, &sized).err().expect("dimensions");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "geometry" && reason == "this model has no width/height fields"
	));

	let mut ratio = ImageGenerationRequest::new("a castle").with_model(PHOENIX);
	ratio.geometry = Some(OutputGeometry::AspectRatio { width: 16, height: 9 });
	ratio.request_options = strict();
	let error = plan_image(phoenix, &ratio).err().expect("aspect ratio");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "geometry" && reason == "Workers AI takes explicit width/height, not an aspect ratio"
	));
}

#[test]
fn a_supplied_rate_prices_only_images() {
	let phoenix = image_model(PHOENIX).expect("phoenix");

	let mut per_image = ImageGenerationRequest::new("a castle").with_model(PHOENIX);
	per_image.provider_options =
		cloudflare_options(json!({"cost_estimate": {"unit": "images", "usd_per_unit": 0.5, "quantity": 2.0}}));
	let plan = plan_image(phoenix, &per_image).expect("plan");
	assert_eq!(image_cost(&plan), Some(1.0));

	let mut per_character = ImageGenerationRequest::new("a castle").with_model(PHOENIX);
	per_character.provider_options =
		cloudflare_options(json!({"cost_estimate": {"unit": "characters", "usd_per_unit": 0.5}}));
	let plan = plan_image(phoenix, &per_character).expect("plan");
	assert_eq!(image_cost(&plan), None);
}

#[test]
fn a_speech_plan_refuses_what_workers_ai_cannot_do() {
	let mut blank = SpeechSynthesisRequest::new("   ", "asteria").with_model(AURA);
	blank.request_options = strict();
	let error = plan_speech(SpeechApi::Aura, &blank).err().expect("blank text");
	assert!(matches!(error, MediaError::InvalidRequest(message) if message == "prompt/text must not be empty"));

	let mut fast = SpeechSynthesisRequest::new("hello", "asteria").with_model(AURA);
	fast.speed = Some(1.5);
	fast.request_options = strict();
	let error = plan_speech(SpeechApi::Aura, &fast).err().expect("speed");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "speed" && reason == "Workers AI speech models have no speed control"
	));

	let mut instructed = SpeechSynthesisRequest::new("hello", "asteria").with_model(AURA);
	instructed.instructions = Some("be cheerful".to_string());
	instructed.request_options = strict();
	let error = plan_speech(SpeechApi::Aura, &instructed).err().expect("instructions");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, .. } if parameter == "instructions"
	));

	let mut stereo = SpeechSynthesisRequest::new("hello", "asteria").with_model(AURA);
	stereo.output.channels = Some(2);
	stereo.request_options = strict();
	let error = plan_speech(SpeechApi::Aura, &stereo).err().expect("stereo");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "output.channels" && reason == "Workers AI renders mono audio only"
	));

	let mut unsafe_voice = SpeechSynthesisRequest::new("hello", "asteria/../admin").with_model(AURA);
	unsafe_voice.request_options = strict();
	let error = plan_speech(SpeechApi::Aura, &unsafe_voice).err().expect("voice");
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message == "Aura voice must be a speaker name such as asteria or luna"
	));

	let mut localized = SpeechSynthesisRequest::new("hello", "asteria").with_model(AURA);
	localized.language = Some("en".to_string());
	localized.request_options = strict();
	let error = plan_speech(SpeechApi::Aura, &localized).err().expect("language");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "language"
				&& reason == "Aura models are single-language; pick aura-2-en or aura-2-es instead"
	));

	let mut m4a = SpeechSynthesisRequest::new("hello", "asteria").with_model(AURA);
	m4a.output.format = AudioFormat::M4a;
	m4a.request_options = strict();
	let error = plan_speech(SpeechApi::Aura, &m4a).err().expect("m4a");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "output.format" && reason == "m4a is not an Aura encoding"
	));

	let mut melo_wav = SpeechSynthesisRequest::new("hello", "").with_model(MELO);
	melo_wav.output.format = AudioFormat::Wav;
	melo_wav.request_options = strict();
	let error = plan_speech(SpeechApi::Melo, &melo_wav).err().expect("melo wav");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "output.format" && reason == "MeloTTS renders MP3 only"
	));

	let mut melo_voice = SpeechSynthesisRequest::new("hello", "asteria").with_model(MELO);
	melo_voice.request_options = strict();
	let error = plan_speech(SpeechApi::Melo, &melo_voice).err().expect("melo voice");
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { ref parameter, ref reason, .. }
			if parameter == "voice" && reason == "MeloTTS has a single voice per language"
	));
}

#[test]
fn every_aura_encoding_maps_to_its_documented_container() {
	for (format, encoding, container, media_type) in [
		(AudioFormat::Mp3, "mp3", None, "audio/mpeg"),
		(AudioFormat::Wav, "linear16", Some("wav"), "audio/wav"),
		(AudioFormat::Flac, "flac", None, "audio/flac"),
		(AudioFormat::Ogg, "opus", Some("ogg"), "audio/ogg"),
		(AudioFormat::Aac, "aac", None, "audio/aac"),
		(AudioFormat::Pcm, "linear16", Some("none"), "audio/pcm"),
	] {
		let mut request = SpeechSynthesisRequest::new("hello", "asteria").with_model(AURA);
		request.output.format = format;
		request.output.sample_rate_hz = Some(24000);
		request.request_options = strict();

		let plan = plan_speech(SpeechApi::Aura, &request).expect("plan");

		assert_eq!(plan.media_type, media_type, "{format:?}");
		assert_eq!(plan.sample_rate_hz, Some(24000), "{format:?}");
		assert_eq!(plan.body["encoding"], json!(encoding), "{format:?}");
		assert_eq!(plan.body["sample_rate"], json!(24000), "{format:?}");
		match container {
			Some(container) => assert_eq!(plan.body["container"], json!(container), "{format:?}"),
			None => assert!(plan.body.get("container").is_none(), "{format:?}"),
		}
	}
}

#[test]
fn a_transcription_rate_prices_only_audio_seconds() {
	let result = json!({
		"text": "one two",
		"transcription_info": {"language": "en", "duration": 10.0},
		"segments": []
	});
	let per_second = CostEstimate {
		unit: UsageUnit::AudioSeconds,
		usd_per_unit: 0.25,
		quantity: None,
	};
	let parsed =
		parse_transcription(TranscriptionApi::WhisperTurbo, &result, Some(&per_second), Vec::new()).expect("parsed");
	assert_eq!(parsed.usage.expect("usage").estimated_cost, Some(2.5));

	let per_character = CostEstimate {
		unit: UsageUnit::Characters,
		usd_per_unit: 0.25,
		quantity: None,
	};
	let parsed = parse_transcription(
		TranscriptionApi::WhisperTurbo,
		&result,
		Some(&per_character),
		Vec::new(),
	)
	.expect("parsed");
	assert_eq!(parsed.usage.expect("usage").estimated_cost, None);
}

#[test]
fn cloudflare_options_are_validated_before_a_request_is_built() {
	let rate = parse_options(&cloudflare_options(
		json!({"cost_estimate": {"unit": "images", "usd_per_unit": -1.0}}),
	))
	.expect_err("rate");
	assert!(matches!(
		rate,
		MediaError::InvalidRequest(message) if message == "cost_estimate.usd_per_unit must be finite and non-negative"
	));

	let quantity = parse_options(&cloudflare_options(
		json!({"cost_estimate": {"unit": "images", "usd_per_unit": 1.0, "quantity": -1.0}}),
	))
	.expect_err("quantity");
	assert!(matches!(
		quantity,
		MediaError::InvalidRequest(message) if message == "cost_estimate.quantity must be finite and non-negative"
	));

	let unknown = parse_options(&cloudflare_options(json!({"width": 512}))).expect_err("unknown key");
	assert!(matches!(
		unknown,
		MediaError::InvalidRequest(message) if message.contains("invalid Cloudflare provider options")
	));
}

#[test]
fn an_idempotency_key_is_only_warned_about_under_the_lenient_policy() {
	let mut options = lenient();
	options.idempotency_key = Some("key-1".to_string());
	let warnings = request_warnings(&options);
	assert_eq!(warnings.len(), 1);
	assert_eq!(warnings[0].code, WarningCode::UnsupportedParameterDropped);
	assert_eq!(
		warnings[0].parameter.as_deref(),
		Some("request_options.idempotency_key")
	);

	let mut options = strict();
	options.idempotency_key = Some("key-1".to_string());
	assert!(request_warnings(&options).is_empty());
	assert!(request_warnings(&RequestOptions::default()).is_empty());
}

#[test]
fn the_options_schema_is_closed_and_lists_every_documented_field() {
	let schema = options_schema();

	assert_eq!(schema["type"], json!("object"));
	assert_eq!(schema["additionalProperties"], json!(false));
	let properties = schema["properties"].as_object().expect("properties");
	for field in [
		"steps",
		"guidance",
		"detect_language",
		"diarize",
		"punctuate",
		"smart_format",
		"cost_estimate",
	] {
		assert!(properties.contains_key(field), "missing {field}");
	}
	assert_eq!(properties["steps"]["minimum"], json!(1));
}

// --------------------------------------------------------------- requests

#[tokio::test]
#[serial_test::serial]
async fn a_binary_image_model_returns_the_bytes_it_received() {
	let (mock, _env) = start_mock(vec![(200, "RIFF0000WEBPdata".to_string())]);
	let provider = CloudflareMediaProvider::new();
	let mut request = ImageGenerationRequest::new("a castle").with_model(PHOENIX);
	request.geometry = Some(OutputGeometry::Dimensions {
		width: 1024,
		height: 768,
	});
	request.seed = Some(7);
	request.negative_prompt = Some("blurry".to_string());
	request.provider_options = cloudflare_options(json!({"steps": 30, "guidance": 7.5}));

	let operation = provider.submit_image(request).await.expect("image completed");

	let result = operation.result.expect("result");
	let artifact = &result.artifacts[0];
	assert_eq!(artifact.media_type, "image/webp");
	assert_eq!(artifact.size_bytes, Some("RIFF0000WEBPdata".len() as u64));
	assert_eq!(
		artifact.dimensions,
		Some(Dimensions {
			width: 1024,
			height: 768
		})
	);
	assert!(matches!(&artifact.source, ArtifactSource::Inline(bytes) if bytes == b"RIFF0000WEBPdata"));

	let body: Value = serde_json::from_str(&mock.requests()[0].body).expect("request json");
	assert_eq!(body["prompt"], json!("a castle"));
	assert_eq!(body["num_steps"], json!(30));
	assert_eq!(body["guidance"], json!(7.5));
	assert_eq!(body["width"], json!(1024));
	assert_eq!(body["height"], json!(768));
	assert_eq!(body["seed"], json!(7));
	assert_eq!(body["negative_prompt"], json!("blurry"));

	let usage = result.usage.expect("usage");
	assert_eq!(usage.metadata["steps"], json!(30));
	assert_eq!(usage.metadata["tiles"], json!(4));
	// 4 tiles at $0.00583 plus 30 steps at $0.00011.
	let expected = 4.0 * 0.005_83 + 30.0 * 0.000_11;
	assert!((usage.estimated_cost.expect("cost") - expected).abs() < 1e-12);
}

#[tokio::test]
#[serial_test::serial]
async fn an_unrecognized_image_container_falls_back_to_the_response_content_type() {
	let (_mock, _env) = start_mock(vec![(200, "plain-bytes".to_string())]);
	let provider = CloudflareMediaProvider::new();

	let operation = provider
		.submit_image(ImageGenerationRequest::new("a castle").with_model(PHOENIX))
		.await
		.expect("image completed");

	let result = operation.result.expect("result");
	assert_eq!(result.artifacts[0].media_type, "application/json");
	assert_eq!(
		result.artifacts[0].dimensions,
		Some(Dimensions {
			width: 1024,
			height: 1024
		})
	);
}

#[tokio::test]
#[serial_test::serial]
async fn a_json_image_model_without_result_image_is_an_invalid_response() {
	let (_mock, _env) = start_mock(vec![(200, r#"{"result":{}}"#.to_string())]);
	let provider = CloudflareMediaProvider::new();

	let error = provider
		.submit_image(ImageGenerationRequest::new("a castle").with_model(FLUX))
		.await
		.expect_err("no image");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. } if message == "image response is missing result.image"
	));
}

#[tokio::test]
#[serial_test::serial]
async fn a_response_without_a_result_field_is_an_invalid_response() {
	let (_mock, _env) = start_mock(vec![(200, r#"{"success":true}"#.to_string())]);
	let provider = CloudflareMediaProvider::new();

	let error = provider
		.submit_image(ImageGenerationRequest::new("a castle").with_model(FLUX))
		.await
		.expect_err("no result");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. } if message == "response has no result field"
	));
}

#[tokio::test]
#[serial_test::serial]
async fn a_melo_speech_response_is_decoded_from_base64_json() {
	let encoded = base64::engine::general_purpose::STANDARD.encode(b"mp3-bytes");
	let (mock, _env) = start_mock(vec![(200, format!(r#"{{"result":{{"audio":"{encoded}"}}}}"#))]);
	let provider = CloudflareMediaProvider::new();
	let mut request = SpeechSynthesisRequest::new("hello", "").with_model(MELO);
	request.language = Some("en".to_string());

	let operation = provider.submit_speech(request).await.expect("speech completed");

	let result = operation.result.expect("result");
	assert_eq!(result.artifact.media_type, "audio/mpeg");
	assert_eq!(result.artifact.channels, Some(1));
	assert!(matches!(&result.artifact.source, ArtifactSource::Inline(bytes) if bytes == b"mp3-bytes"));
	let usage = result.usage.expect("usage");
	assert_eq!(usage.line_items[0].quantity, 5.0);

	let body: Value = serde_json::from_str(&mock.requests()[0].body).expect("request json");
	assert_eq!(body["prompt"], json!("hello"));
	assert_eq!(body["lang"], json!("en"));
	assert_eq!(mock.requests()[0].path, format!("/{MELO}"));
}

#[tokio::test]
#[serial_test::serial]
async fn a_melo_speech_response_without_result_audio_is_an_invalid_response() {
	let (_mock, _env) = start_mock(vec![(200, r#"{"result":{}}"#.to_string())]);
	let provider = CloudflareMediaProvider::new();

	let error = provider
		.submit_speech(SpeechSynthesisRequest::new("hello", "").with_model(MELO))
		.await
		.expect_err("no audio");

	assert!(matches!(
		error,
		MediaError::InvalidResponse { ref message, .. } if message == "speech response is missing result.audio"
	));
}

#[tokio::test]
#[serial_test::serial]
async fn a_whisper_transcription_uploads_the_audio_bytes() {
	let (mock, _env) = start_mock(vec![(
		200,
		r#"{"result":{"text":"hello world","word_count":2,"words":[{"word":"hello","start":0.0,"end":0.4}]}}"#
			.to_string(),
	)]);
	let provider = CloudflareMediaProvider::new();

	let operation = provider
		.submit_transcription(TranscriptionRequest::new(audio()).with_model(WHISPER))
		.await
		.expect("transcription completed");

	let result = operation.result.expect("result");
	assert_eq!(result.text, "hello world");
	assert_eq!(result.words.len(), 1);

	let requests = mock.requests();
	assert_eq!(requests[0].path, format!("/{WHISPER}"));
	assert_eq!(requests[0].header("content-type"), Some("audio/mpeg"));
	assert_eq!(requests[0].body, "fake-mp3");
}

#[tokio::test]
#[serial_test::serial]
async fn a_nova3_transcription_uploads_the_audio_bytes_with_its_flags() {
	let (mock, _env) = start_mock(vec![(
		200,
		r#"{"result":{"results":{"channels":[{"alternatives":[{"transcript":"good morning","confidence":0.98,"languages":["en"],"words":[{"word":"good","start":0.1,"end":0.3,"speaker":0}]}]}]},"usage":{"neurons":24.0}}}"#
			.to_string(),
	)]);
	let provider = CloudflareMediaProvider::new();
	let mut request = TranscriptionRequest::new(audio()).with_model(NOVA3);
	request.language = Some("en".to_string());
	request.provider_options = cloudflare_options(json!({"diarize": true, "punctuate": false}));

	let operation = provider
		.submit_transcription(request)
		.await
		.expect("transcription completed");

	let result = operation.result.expect("result");
	assert_eq!(result.text, "good morning");
	assert_eq!(result.language.as_deref(), Some("en"));
	assert_eq!(result.words[0].speaker.as_deref(), Some("0"));

	let requests = mock.requests();
	assert_eq!(
		requests[0].path,
		format!("/{NOVA3}?language=en&diarize=true&punctuate=false")
	);
	assert_eq!(requests[0].body, "fake-mp3");
}

#[tokio::test]
#[serial_test::serial]
async fn an_immediate_provider_refuses_polling_and_cancellation_on_every_lane() {
	let provider = CloudflareMediaProvider::new();

	let image = handle(PHOENIX, MediaTask::TextToImage);
	let error = provider.poll_image(&image).await.expect_err("no image jobs");
	assert!(matches!(
		error,
		MediaError::UnsupportedTask { ref provider, ref model, task }
			if provider == PROVIDER && model == PHOENIX && task == MediaTask::TextToImage
	));
	assert!(matches!(
		provider.cancel_image(&image).await.expect_err("no image jobs"),
		MediaError::UnsupportedTask { .. }
	));

	let speech = handle(AURA, MediaTask::TextToSpeech);
	assert!(matches!(
		provider.poll_speech(&speech).await.expect_err("no speech jobs"),
		MediaError::UnsupportedTask {
			task: MediaTask::TextToSpeech,
			..
		}
	));
	assert!(matches!(
		provider.cancel_speech(&speech).await.expect_err("no speech jobs"),
		MediaError::UnsupportedTask { .. }
	));

	let transcription = handle(WHISPER, MediaTask::SpeechToText);
	assert!(matches!(
		provider
			.poll_transcription(&transcription)
			.await
			.expect_err("no transcription jobs"),
		MediaError::UnsupportedTask {
			task: MediaTask::SpeechToText,
			..
		}
	));
	assert!(matches!(
		provider
			.cancel_transcription(&transcription)
			.await
			.expect_err("no transcription jobs"),
		MediaError::UnsupportedTask { .. }
	));
}
