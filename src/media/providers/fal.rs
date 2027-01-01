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

//! fal.ai queue adapter for model-specific image, video, speech, and
//! transcription endpoints.

use super::shared;
use crate::media::errors::{MediaError, MediaResult};
use crate::media::traits::*;
use crate::media::types::*;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, RwLock};
use std::time::{Duration, Instant};

const PROVIDER: &str = "fal";
const API_KEY_ENV: &str = "FAL_API_KEY";
const API_BASE_ENV: &str = "FAL_API_URL";
const API_BASE: &str = "https://queue.fal.run";
/// fal's upload API. Data URIs are not recommended for files above a few KB,
/// so input media goes to the fal CDN and the model receives its URL.
const STORAGE_BASE_ENV: &str = "FAL_STORAGE_URL";
const STORAGE_BASE: &str = "https://rest.fal.ai";
const STORAGE_TYPE: &str = "fal-cdn-v3";
const LIFECYCLE_HEADER: &str = "X-Fal-Object-Lifecycle-Preference";
/// "Billing units charged for this request", on the result response.
const BILLABLE_UNITS_HEADER: &str = "x-fal-billable-units";
/// An input only has to outlive its queued job; fal deletes it after this, so a
/// user's photo is not kept on the CDN beyond the generation that needed it.
const INPUT_TTL_SECS: u64 = 3_600;
const OPENAPI_URL_ENV: &str = "FAL_OPENAPI_URL";
const OPENAPI_URL: &str = "https://fal.ai/api/openapi/queue/openapi.json";
/// The voice a caller sends when it has no preference.
const DEFAULT_VOICE_SENTINEL: &str = "default";
const MILLIS_PER_SECOND: f64 = 1000.0;
const SCHEMA_REF_PREFIX: &str = "#/components/schemas/";
/// How many `$ref` hops a schema may take before it is read as unresolvable.
const SCHEMA_REF_DEPTH: u8 = 8;
const MODELS_URL_ENV: &str = "FAL_MODELS_URL";
const MODELS_URL: &str = "https://api.fal.ai/v1/models";

/// What fal's discovery endpoints said about an endpoint — its catalog category
/// and its OpenAPI field schemas — kept like Replicate's schema cache: bounded,
/// and re-read after the TTL so a catalog change reaches a long-running process.
/// Failed reads are never cached.
const DISCOVERY_CACHE_TTL: Duration = Duration::from_secs(600);
const DISCOVERY_CACHE_CAPACITY: usize = 256;

#[derive(Debug, Clone)]
struct CachedDiscovery {
	stored_at: Instant,
	value: Value,
}

static DISCOVERY_CACHE: LazyLock<RwLock<HashMap<String, CachedDiscovery>>> =
	LazyLock::new(|| RwLock::new(HashMap::new()));

#[derive(Debug, Clone, Default)]
pub struct FalMediaProvider;

/// A finished queue request: its output, and how many of the endpoint's billing
/// units fal charged for it. Results from before late 2026 carry no count.
struct FinishedRequest {
	payload: Value,
	billable_units: Option<f64>,
}

/// Stable fal adapter controls. Model-native fields belong in `input`;
/// `field_map` maps portable semantic names such as `prompt`, `source_image`,
/// or `duration` to the selected endpoint's field names.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FalMediaOptions {
	#[serde(default)]
	pub input: Map<String, Value>,
	#[serde(default)]
	pub field_map: HashMap<String, String>,
	pub webhook: Option<String>,
	pub cost_estimate: Option<CostEstimate>,
}

impl FalMediaOptions {
	pub fn into_provider_options(self) -> MediaResult<ProviderOptions> {
		validate_fal_options(&self)?;
		let mut options = ProviderOptions::new();
		options.insert(PROVIDER.to_string(), serde_json::to_value(self)?);
		Ok(options)
	}
}

impl FalMediaProvider {
	pub fn new() -> Self {
		Self
	}

	fn api_base(&self) -> String {
		crate::http::url_from_env(API_BASE_ENV)
			.unwrap_or_else(|| API_BASE.to_string())
			.trim_end_matches('/')
			.to_string()
	}

	fn storage_base(&self) -> String {
		crate::http::url_from_env(STORAGE_BASE_ENV)
			.unwrap_or_else(|| STORAGE_BASE.to_string())
			.trim_end_matches('/')
			.to_string()
	}

	fn key(&self) -> MediaResult<String> {
		shared::api_key(API_KEY_ENV)
	}

	fn descriptor(&self, model: &str, task: MediaTask) -> MediaModelDescriptor {
		let (inputs, outputs) = match task {
			MediaTask::TextToImage | MediaTask::ImageEdit | MediaTask::Inpainting | MediaTask::ImageVariation => {
				(vec![Modality::Text, Modality::Image], vec![Modality::Image])
			}
			MediaTask::TextToVideo
			| MediaTask::ImageToVideo
			| MediaTask::ReferenceToVideo
			| MediaTask::VideoExtend
			| MediaTask::VideoEdit => (
				vec![Modality::Text, Modality::Image, Modality::Video],
				vec![Modality::Video, Modality::Audio],
			),
			MediaTask::TextToSpeech => (vec![Modality::Text], vec![Modality::Audio]),
			MediaTask::SpeechToText => (vec![Modality::Audio], vec![Modality::Text]),
			_ => (Vec::new(), Vec::new()),
		};
		MediaModelDescriptor {
			provider: PROVIDER.to_string(),
			model: model.to_string(),
			tasks: vec![task],
			input_modalities: inputs,
			output_modalities: outputs,
			execution: ExecutionCapabilities {
				immediate: CapabilitySupport::Unsupported,
				persistent_jobs: CapabilitySupport::Supported,
				polling: CapabilitySupport::Supported,
				cancellation: CapabilitySupport::Supported,
				progress: CapabilitySupport::Unknown,
				webhooks: CapabilitySupport::Supported,
				binary_streaming: CapabilitySupport::Unsupported,
				resumable: CapabilitySupport::Supported,
			},
			parameters: ParameterCapabilities {
				count: CapabilitySupport::Unknown,
				seed: CapabilitySupport::Unknown,
				dimensions: CapabilitySupport::Unknown,
				aspect_ratio: CapabilitySupport::Unknown,
				duration: CapabilitySupport::Unknown,
				mask: CapabilitySupport::Unknown,
				negative_prompt: CapabilitySupport::Unknown,
				output_format: CapabilitySupport::Unknown,
			},
			limits: MediaLimits::default(),
			provider_options_schema: Some(fal_options_schema()),
		}
	}

	async fn submit_queue(
		&self,
		model: &str,
		input: Map<String, Value>,
		options: &FalMediaOptions,
		request_options: &RequestOptions,
	) -> MediaResult<Value> {
		validate_model(model)?;
		let url = format!("{}/{model}", self.api_base());
		let key = self.key()?;
		let webhook = options.webhook.clone();
		let body = Value::Object(input);
		let response = shared::send(PROVIDER, request_options, || {
			let mut builder = crate::http::http_client()
				.post(&url)
				.header("Authorization", format!("Key {key}"))
				.json(&body);
			if let Some(webhook) = webhook.as_ref() {
				builder = builder.query(&[("fal_webhook", webhook)]);
			}
			builder
		})
		.await?;
		let value = shared::parse_json(PROVIDER, &response)?;
		if value.get("request_id").and_then(Value::as_str).is_none() {
			return Err(MediaError::InvalidResponse {
				provider: PROVIDER.to_string(),
				message: "queue submission returned no request_id".to_string(),
			});
		}
		Ok(value)
	}

	async fn queue_status(&self, handle: &JobHandle) -> MediaResult<Value> {
		let key = self.key()?;
		let url = format!(
			"{}/{}/requests/{}/status",
			self.api_base(),
			app_alias(&handle.model)?,
			handle.remote_id
		);
		let options = RequestOptions::default();
		let response = shared::send_idempotent(PROVIDER, &options, || {
			crate::http::http_client()
				.get(&url)
				.header("Authorization", format!("Key {key}"))
		})
		.await?;
		shared::parse_json(PROVIDER, &response)
	}

	/// Fetch the stored outcome of a COMPLETED queue request. Account and
	/// infrastructure errors propagate; other error statuses are the stored
	/// result of the failed generation itself.
	async fn fetch_result(&self, handle: &JobHandle) -> MediaResult<Result<FinishedRequest, GenerationFailure>> {
		let key = self.key()?;
		let url = format!(
			"{}/{}/requests/{}",
			self.api_base(),
			app_alias(&handle.model)?,
			handle.remote_id
		);
		let options = RequestOptions::default();
		let response = shared::send_idempotent(PROVIDER, &options, || {
			crate::http::http_client()
				.get(&url)
				.header("Authorization", format!("Key {key}"))
		})
		.await?;
		if response.status.is_success() {
			return Ok(Ok(FinishedRequest {
				payload: shared::parse_json(PROVIDER, &response)?,
				billable_units: billable_units(&response.headers),
			}));
		}
		if matches!(response.status.as_u16(), 401 | 402 | 403 | 429) || response.status.is_server_error() {
			shared::require_success(PROVIDER, &response)?;
		}
		Ok(Err(GenerationFailure {
			category: if response.status.as_u16() == 422 {
				FailureCategory::InvalidInput
			} else {
				FailureCategory::RemoteJob
			},
			message: failure_message(&response.body),
			provider_code: None,
			http_status: Some(response.status.as_u16()),
			request_id: Some(handle.remote_id.clone()),
			provider_metadata: Value::Null,
		}))
	}

	async fn cancel_request(&self, handle: &JobHandle) -> MediaResult<()> {
		let key = self.key()?;
		let url = format!(
			"{}/{}/requests/{}/cancel",
			self.api_base(),
			app_alias(&handle.model)?,
			handle.remote_id
		);
		let options = RequestOptions::default();
		let response = shared::send(PROVIDER, &options, || {
			crate::http::http_client()
				.put(&url)
				.header("Authorization", format!("Key {key}"))
		})
		.await?;
		shared::require_success(PROVIDER, &response)
	}

	/// Inline and local media go through fal's CDN upload first; URLs pass
	/// through unchanged.
	async fn resolve_source(&self, source: &MediaSource, request_options: &RequestOptions) -> MediaResult<String> {
		match source {
			MediaSource::Bytes { .. } | MediaSource::File { .. } => {
				let (data, media_type) = shared::source_to_bytes(source, request_options.max_source_bytes)?;
				self.upload(data, &media_type, request_options).await
			}
			_ => shared::source_to_data_or_uri(source, request_options.max_source_bytes),
		}
	}

	async fn upload(&self, data: Vec<u8>, media_type: &str, request_options: &RequestOptions) -> MediaResult<String> {
		let key = self.key()?;
		let url = format!("{}/storage/upload/initiate", self.storage_base());
		// fal documents no idempotency key; the queue submit reports one on its own.
		let mut transport = request_options.clone();
		transport.idempotency_key = None;
		let extension = media_type
			.split_once('/')
			.map_or(media_type, |(_, subtype)| subtype)
			.split(['+', ';'])
			.next()
			.unwrap_or_default();
		let body = json!({"file_name": format!("input.{extension}"), "content_type": media_type});
		// Inputs are user content: the stored object answers 403 to everyone (fal's
		// CDN default is public to anyone holding the link); the model reads it
		// through the signed link minted below. A forbid object passed as a plain
		// URL fails the job with file_download_error (verified live 2026-10-31).
		let lifecycle = json!({
			"initial_acl": {"default": "forbid", "rules": []},
			"expiration_duration_seconds": INPUT_TTL_SECS,
		})
		.to_string();
		let response = shared::send_idempotent(PROVIDER, &transport, || {
			crate::http::http_client()
				.post(&url)
				.query(&[("storage_type", STORAGE_TYPE)])
				.header("Authorization", format!("Key {key}"))
				.header(LIFECYCLE_HEADER, &lifecycle)
				.json(&body)
		})
		.await?;
		let ticket = shared::parse_json(PROVIDER, &response)?;
		let field = |name: &str| {
			ticket
				.get(name)
				.and_then(Value::as_str)
				.ok_or_else(|| MediaError::InvalidResponse {
					provider: PROVIDER.to_string(),
					message: format!("upload response is missing {name}"),
				})
		};
		let upload_url = field("upload_url")?;
		let file_url = field("file_url")?;
		shared::validate_https_url(upload_url, "fal upload_url")?;
		shared::validate_https_url(file_url, "fal file_url")?;
		// Caller headers belong to the fal API, not the storage bucket.
		transport.extra_headers = None;
		let response = shared::send_idempotent(PROVIDER, &transport, || {
			crate::http::http_client()
				.put(upload_url)
				.header("Content-Type", media_type)
				.body(data.clone())
		})
		.await?;
		shared::require_success(PROVIDER, &response)?;
		self.signed_read_url(file_url, &transport).await
	}

	/// A read-only link to one locked input, valid only as long as the input
	/// itself: fal signs with a CDN token, not with the API key.
	async fn signed_read_url(&self, file_url: &str, transport: &RequestOptions) -> MediaResult<String> {
		let key = self.key()?;
		let token_url = format!("{}/storage/auth/token", self.storage_base());
		let response = shared::send_idempotent(PROVIDER, transport, || {
			crate::http::http_client()
				.post(&token_url)
				.query(&[("storage_type", STORAGE_TYPE)])
				.header("Authorization", format!("Key {key}"))
				.json(&json!({}))
		})
		.await?;
		let token = shared::parse_json(PROVIDER, &response)?
			.get("token")
			.and_then(Value::as_str)
			.map(str::to_string)
			.ok_or_else(|| MediaError::InvalidResponse {
				provider: PROVIDER.to_string(),
				message: "CDN token response is missing token".to_string(),
			})?;
		let sign_url = format!("{file_url}/sign");
		let body = json!({"duration": INPUT_TTL_SECS, "scope": ["read"]});
		let response = shared::send_idempotent(PROVIDER, transport, || {
			crate::http::http_client()
				.post(&sign_url)
				.header("Authorization", format!("Bearer {token}"))
				.json(&body)
		})
		.await?;
		shared::require_success(PROVIDER, &response)?;
		// fal answers with the bare URL as the body, not JSON.
		let signed = String::from_utf8_lossy(&response.body).trim().to_string();
		shared::validate_https_url(&signed, "fal signed url")?;
		Ok(signed)
	}
}

#[async_trait::async_trait]
impl ImageGenerationProvider for FalMediaProvider {
	fn name(&self) -> &str {
		PROVIDER
	}
	fn supports_model(&self, model: &str) -> bool {
		validate_model(model).is_ok()
	}
	fn capabilities(&self, model: &str) -> ImageCapabilities {
		self.descriptor(model, MediaTask::TextToImage)
	}

	async fn submit_image(&self, request: ImageGenerationRequest) -> MediaResult<Operation<ImageGenerationResult>> {
		validate_nonempty(&request.model, &request.prompt)?;
		let mut options = parse_options(&request.provider_options)?;
		let mut warnings = request_warnings(&request.request_options);
		insert_semantic(&mut options, "prompt", "prompt", json!(request.prompt))?;
		if let Some(count) = request.count {
			insert_semantic(&mut options, "count", "num_images", json!(count))?;
		}
		if let Some(seed) = request.seed {
			insert_semantic(&mut options, "seed", "seed", json!(seed))?;
		}
		if let Some(negative) = request.negative_prompt.as_ref() {
			insert_semantic(&mut options, "negative_prompt", "negative_prompt", json!(negative))?;
		}
		if let Some(format) = request.output_format {
			insert_semantic(&mut options, "output_format", "output_format", json!(format.as_str()))?;
		}
		if request.mode == ImageGenerationMode::Inpaint && request.mask.is_none() {
			return Err(MediaError::InvalidRequest("inpainting requires a mask".to_string()));
		}
		if matches!(request.mode, ImageGenerationMode::Edit | ImageGenerationMode::Variation)
			&& request.source_images.is_empty()
		{
			return Err(MediaError::InvalidRequest(
				"image edit/variation requires a source image".to_string(),
			));
		}
		let task = task_for_image_mode(request.mode);
		let route = if request.source_images.is_empty() {
			ImageRoute::as_named(&request.model, SourceField::One)
		} else {
			image_source_route(&request.model, task, request.source_images.len(), &options).await?
		};
		ensure_endpoint_produces(&route.endpoint, task).await?;
		if let Some(geometry) = request.geometry {
			insert_geometry(
				&route.endpoint,
				&mut options,
				geometry,
				&request.request_options,
				&mut warnings,
			)
			.await?;
		}
		// Uploaded last: a request refused above never puts the user's image on fal.
		if !request.source_images.is_empty() {
			let mut sources = Vec::with_capacity(request.source_images.len());
			for source in &request.source_images {
				sources.push(self.resolve_source(source, &request.request_options).await?);
			}
			match route.field {
				SourceField::One => insert_semantic(&mut options, "source_image", "image_url", json!(sources[0]))?,
				SourceField::Many => insert_semantic(&mut options, "source_images", "image_urls", json!(sources))?,
			}
		}
		if let Some(mask) = request.mask.as_ref() {
			let mask = self.resolve_source(mask, &request.request_options).await?;
			insert_semantic(&mut options, "mask", "mask_url", json!(mask))?;
		}
		let value = self
			.submit_queue(
				&route.endpoint,
				options.input.clone(),
				&options,
				&request.request_options,
			)
			.await?;
		Ok(queued_operation(
			&route.endpoint,
			task,
			&value,
			shared::resolved_cost_estimate(
				PROVIDER,
				&route.endpoint,
				options.cost_estimate,
				Some(&options.input),
				None,
			),
			warnings,
			request.count,
		)?)
	}

	async fn poll_image(&self, handle: &JobHandle) -> MediaResult<Operation<ImageGenerationResult>> {
		shared::validate_handle(
			handle,
			PROVIDER,
			&[
				MediaTask::TextToImage,
				MediaTask::ImageEdit,
				MediaTask::Inpainting,
				MediaTask::ImageVariation,
			],
		)?;
		let status_value = self.queue_status(handle).await?;
		let status = queue_state(&status_value)?;
		if status != OperationStatus::Succeeded {
			return Ok(non_terminal_operation(handle, status, &status_value));
		}
		let mut warnings = handle.warnings.clone();
		match self.fetch_result(handle).await? {
			Ok(finished) => completed_operation(
				handle,
				&finished.payload,
				parse_image_result(
					&finished,
					&status_value,
					handle.cost_estimate.as_ref(),
					handle.expected_outputs,
					&mut warnings,
				),
			),
			Err(failure) => Ok(failed_operation(handle, failure)),
		}
	}

	async fn cancel_image(&self, handle: &JobHandle) -> MediaResult<()> {
		shared::validate_handle(
			handle,
			PROVIDER,
			&[
				MediaTask::TextToImage,
				MediaTask::ImageEdit,
				MediaTask::Inpainting,
				MediaTask::ImageVariation,
			],
		)?;
		self.cancel_request(handle).await
	}
}

#[async_trait::async_trait]
impl VideoGenerationProvider for FalMediaProvider {
	fn name(&self) -> &str {
		PROVIDER
	}
	fn supports_model(&self, model: &str) -> bool {
		validate_model(model).is_ok()
	}
	fn capabilities(&self, model: &str) -> VideoCapabilities {
		self.descriptor(model, MediaTask::TextToVideo)
	}

	async fn submit_video(&self, request: VideoGenerationRequest) -> MediaResult<Operation<VideoGenerationResult>> {
		let request = VideoGenerationRequest {
			model: shared::video_endpoint(&request.model, request.mode),
			..request
		};
		validate_nonempty(&request.model, &request.prompt)?;
		let mut options = parse_options(&request.provider_options)?;
		let mut warnings = request_warnings(&request.request_options);
		insert_semantic(&mut options, "prompt", "prompt", json!(request.prompt))?;
		if let Some(count) = request.count {
			insert_semantic(&mut options, "count", "num_videos", json!(count))?;
		}
		if let Some(seed) = request.seed {
			insert_semantic(&mut options, "seed", "seed", json!(seed))?;
		}
		if let Some(duration) = request.duration_secs {
			if duration <= 0.0 {
				return Err(MediaError::InvalidRequest(
					"video duration must be positive".to_string(),
				));
			}
			let field = options
				.field_map
				.get("duration")
				.map_or("duration", String::as_str)
				.to_string();
			let schema = fetch_field_schema(&request.model, &field).await?;
			match duration_for_schema(&request.model, &schema, duration)? {
				Some(value) => insert_semantic(&mut options, "duration", "duration", value)?,
				None => unsupported(
					&request.request_options,
					&mut warnings,
					"duration_secs",
					&format!(
						"fal endpoint {} does not declare a usable '{field}' field",
						request.model
					),
				)?,
			}
		}
		if let Some(negative) = request.negative_prompt.as_ref() {
			insert_semantic(&mut options, "negative_prompt", "negative_prompt", json!(negative))?;
		}
		if let Some(format) = request.output_format {
			insert_semantic(&mut options, "output_format", "output_format", json!(format.as_str()))?;
		}
		if let Some(geometry) = request.geometry {
			insert_geometry(
				&request.model,
				&mut options,
				geometry,
				&request.request_options,
				&mut warnings,
			)
			.await?;
		}
		let task = task_for_video_mode(request.mode);
		validate_video_mode(&request)?;
		ensure_endpoint_produces(&request.model, task).await?;
		// Uploaded last: a request refused above never puts the user's media on fal.
		if let Some(source) = request.first_frame.as_ref() {
			let field = first_frame_field(&request.model, &options).await?;
			let source = self.resolve_source(source, &request.request_options).await?;
			insert_semantic(&mut options, "first_frame", field, json!(source))?;
		}
		if let Some(source) = request.last_frame.as_ref() {
			let source = self.resolve_source(source, &request.request_options).await?;
			insert_semantic(&mut options, "last_frame", "end_image_url", json!(source))?;
		}
		if !request.reference_images.is_empty() {
			let mut sources = Vec::with_capacity(request.reference_images.len());
			for source in &request.reference_images {
				sources.push(self.resolve_source(source, &request.request_options).await?);
			}
			insert_semantic(&mut options, "reference_images", "reference_image_urls", json!(sources))?;
		}
		if let Some(source) = request.source_video.as_ref() {
			let source = self.resolve_source(source, &request.request_options).await?;
			insert_semantic(&mut options, "source_video", "video_url", json!(source))?;
		}
		let value = self
			.submit_queue(
				&request.model,
				options.input.clone(),
				&options,
				&request.request_options,
			)
			.await?;
		Ok(queued_operation(
			&request.model,
			task,
			&value,
			shared::resolved_cost_estimate(
				PROVIDER,
				&request.model,
				options.cost_estimate,
				Some(&options.input),
				request
					.duration_secs
					.map(|seconds| (UsageUnit::VideoSeconds, seconds * f64::from(request.count.unwrap_or(1)))),
			),
			warnings,
			request.count,
		)?)
	}

	async fn poll_video(&self, handle: &JobHandle) -> MediaResult<Operation<VideoGenerationResult>> {
		shared::validate_handle(
			handle,
			PROVIDER,
			&[
				MediaTask::TextToVideo,
				MediaTask::ImageToVideo,
				MediaTask::ReferenceToVideo,
				MediaTask::VideoExtend,
				MediaTask::VideoEdit,
			],
		)?;
		let status_value = self.queue_status(handle).await?;
		let status = queue_state(&status_value)?;
		if status != OperationStatus::Succeeded {
			return Ok(non_terminal_operation(handle, status, &status_value));
		}
		let mut warnings = handle.warnings.clone();
		match self.fetch_result(handle).await? {
			Ok(finished) => completed_operation(
				handle,
				&finished.payload,
				parse_video_result(
					&finished,
					&status_value,
					handle.cost_estimate.as_ref(),
					handle.expected_outputs,
					&mut warnings,
				),
			),
			Err(failure) => Ok(failed_operation(handle, failure)),
		}
	}

	async fn cancel_video(&self, handle: &JobHandle) -> MediaResult<()> {
		shared::validate_handle(
			handle,
			PROVIDER,
			&[
				MediaTask::TextToVideo,
				MediaTask::ImageToVideo,
				MediaTask::ReferenceToVideo,
				MediaTask::VideoExtend,
				MediaTask::VideoEdit,
			],
		)?;
		self.cancel_request(handle).await
	}
}

/// Map octolib's coarse [`AudioFormat`] to a fal `output_format` value, or `None`
/// to omit it (fal then uses the model's own default). fal audio endpoints reject
/// a bare codec like `"mp3"`; they expect `{codec}_{sample_rate}_{bitrate}` (or
/// `{codec}_{sample_rate}` for PCM). Fixed, known-valid values are used rather
/// than composing from `sample_rate_hz`, because fal only accepts specific
/// rate/bitrate combinations per codec.
fn fal_audio_output_format(format: AudioFormat) -> Option<&'static str> {
	match format {
		AudioFormat::Mp3 => Some("mp3_44100_128"),
		AudioFormat::Pcm => Some("pcm_44100"),
		AudioFormat::Wav | AudioFormat::Flac | AudioFormat::Aac | AudioFormat::Ogg | AudioFormat::M4a => None,
	}
}

#[async_trait::async_trait]
impl SpeechSynthesisProvider for FalMediaProvider {
	fn name(&self) -> &str {
		PROVIDER
	}
	fn supports_model(&self, model: &str) -> bool {
		validate_model(model).is_ok()
	}
	fn capabilities(&self, model: &str) -> SpeechCapabilities {
		self.descriptor(model, MediaTask::TextToSpeech)
	}

	async fn submit_speech(&self, request: SpeechSynthesisRequest) -> MediaResult<Operation<SpeechSynthesisResult>> {
		validate_nonempty(&request.model, &request.text)?;
		if request.voice.trim().is_empty() {
			return Err(MediaError::InvalidRequest("speech voice must not be empty".to_string()));
		}
		let mut options = parse_options(&request.provider_options)?;
		let mut warnings = request_warnings(&request.request_options);
		let text_field = audio_field(&request.model, &options, "text", &["text", "prompt"]).await?;
		insert_semantic(&mut options, "text", text_field.unwrap_or("text"), json!(request.text))?;
		insert_voice(&request, &mut options, &mut warnings).await?;
		if let Some(duration) = request.duration_secs {
			insert_audio_duration(&request, duration, &mut options, &mut warnings).await?;
		}
		if let Some(language) = request.language.as_ref() {
			insert_semantic(&mut options, "language", "language", json!(language))?;
		}
		if let Some(instructions) = request.instructions.as_ref() {
			insert_semantic(&mut options, "instructions", "instructions", json!(instructions))?;
		}
		// fal audio models take a codec+rate+bitrate enum (e.g. "mp3_44100_128"),
		// not the bare codec `AudioFormat::as_str()` spells — a bare "mp3" is
		// rejected by every fal audio model. Map the common codecs to a known-valid
		// fal value and omit the rest so fal falls back to the model's own default.
		// (Verified live against fal-ai/elevenlabs/music: bare "mp3" 422s;
		// "mp3_44100_128" and omitting both succeed.) MiniMax's endpoints use the
		// same field for "url" or "hex", so a value the enum lacks is omitted too.
		if let Some(fal_format) = fal_audio_output_format(request.output.format) {
			if options.field_map.contains_key("output_format")
				|| fetch_field_schema(&request.model, "output_format")
					.await?
					.get("enum")
					.and_then(Value::as_array)
					.is_none_or(|allowed| allowed.contains(&json!(fal_format)))
			{
				insert_semantic(&mut options, "output_format", "output_format", json!(fal_format))?;
			}
		}
		ensure_endpoint_produces(&request.model, MediaTask::TextToSpeech).await?;
		let value = self
			.submit_queue(
				&request.model,
				options.input.clone(),
				&options,
				&request.request_options,
			)
			.await?;
		Ok(queued_operation(
			&request.model,
			MediaTask::TextToSpeech,
			&value,
			shared::resolved_cost_estimate(
				PROVIDER,
				&request.model,
				options.cost_estimate,
				Some(&options.input),
				Some((UsageUnit::Characters, request.text.chars().count() as f64)),
			),
			warnings,
			None,
		)?)
	}

	async fn poll_speech(&self, handle: &JobHandle) -> MediaResult<Operation<SpeechSynthesisResult>> {
		shared::validate_handle(handle, PROVIDER, &[MediaTask::TextToSpeech])?;
		let status_value = self.queue_status(handle).await?;
		let status = queue_state(&status_value)?;
		if status != OperationStatus::Succeeded {
			return Ok(non_terminal_operation(handle, status, &status_value));
		}
		let mut warnings = handle.warnings.clone();
		match self.fetch_result(handle).await? {
			Ok(finished) => completed_operation(
				handle,
				&finished.payload,
				parse_speech_result(&finished, &status_value, handle.cost_estimate.as_ref(), &mut warnings),
			),
			Err(failure) => Ok(failed_operation(handle, failure)),
		}
	}

	async fn cancel_speech(&self, handle: &JobHandle) -> MediaResult<()> {
		shared::validate_handle(handle, PROVIDER, &[MediaTask::TextToSpeech])?;
		self.cancel_request(handle).await
	}
}

#[async_trait::async_trait]
impl TranscriptionProvider for FalMediaProvider {
	fn name(&self) -> &str {
		PROVIDER
	}
	fn supports_model(&self, model: &str) -> bool {
		validate_model(model).is_ok()
	}
	fn capabilities(&self, model: &str) -> TranscriptionCapabilities {
		self.descriptor(model, MediaTask::SpeechToText)
	}

	async fn submit_transcription(&self, request: TranscriptionRequest) -> MediaResult<Operation<TranscriptionResult>> {
		validate_model(&request.model)?;
		let mut options = parse_options(&request.provider_options)?;
		let warnings = request_warnings(&request.request_options);
		if let Some(language) = request.language.as_ref() {
			insert_semantic(&mut options, "language", "language", json!(language))?;
		}
		if let Some(prompt) = request.prompt.as_ref() {
			insert_semantic(&mut options, "prompt", "prompt", json!(prompt))?;
		}
		if !request.timestamp_granularities.is_empty() {
			insert_semantic(
				&mut options,
				"timestamp_granularities",
				"timestamp_granularities",
				json!(request.timestamp_granularities),
			)?;
		}
		ensure_endpoint_produces(&request.model, MediaTask::SpeechToText).await?;
		// Uploaded last: a request refused above never puts the user's audio on fal.
		let audio = self.resolve_source(&request.audio, &request.request_options).await?;
		insert_semantic(&mut options, "audio", "audio_url", json!(audio))?;
		let value = self
			.submit_queue(
				&request.model,
				options.input.clone(),
				&options,
				&request.request_options,
			)
			.await?;
		Ok(queued_operation(
			&request.model,
			MediaTask::SpeechToText,
			&value,
			shared::resolved_cost_estimate(
				PROVIDER,
				&request.model,
				options.cost_estimate,
				Some(&options.input),
				None,
			),
			warnings,
			None,
		)?)
	}

	async fn poll_transcription(&self, handle: &JobHandle) -> MediaResult<Operation<TranscriptionResult>> {
		shared::validate_handle(handle, PROVIDER, &[MediaTask::SpeechToText])?;
		let status_value = self.queue_status(handle).await?;
		let status = queue_state(&status_value)?;
		if status != OperationStatus::Succeeded {
			return Ok(non_terminal_operation(handle, status, &status_value));
		}
		let mut warnings = handle.warnings.clone();
		match self.fetch_result(handle).await? {
			Ok(finished) => completed_operation(
				handle,
				&finished.payload,
				parse_transcription_result(&finished, &status_value, handle.cost_estimate.as_ref(), &mut warnings),
			),
			Err(failure) => Ok(failed_operation(handle, failure)),
		}
	}

	async fn cancel_transcription(&self, handle: &JobHandle) -> MediaResult<()> {
		shared::validate_handle(handle, PROVIDER, &[MediaTask::SpeechToText])?;
		self.cancel_request(handle).await
	}
}

fn parse_options(options: &ProviderOptions) -> MediaResult<FalMediaOptions> {
	let raw = shared::provider_options(options, PROVIDER)?;
	let parsed: FalMediaOptions = serde_json::from_value(Value::Object(raw))
		.map_err(|error| MediaError::InvalidRequest(format!("invalid fal provider options: {error}")))?;
	validate_fal_options(&parsed)?;
	Ok(parsed)
}

fn validate_fal_options(options: &FalMediaOptions) -> MediaResult<()> {
	if let Some(webhook) = options.webhook.as_deref() {
		shared::validate_https_url(webhook, "fal webhook")?;
	}
	if options.field_map.values().any(|field| field.is_empty()) {
		return Err(MediaError::InvalidRequest(
			"fal field_map target names must not be empty".to_string(),
		));
	}
	shared::validate_cost_estimate(options.cost_estimate.as_ref())
}

fn insert_semantic(
	options: &mut FalMediaOptions,
	semantic: &str,
	default_field: &str,
	value: Value,
) -> MediaResult<()> {
	let field = options
		.field_map
		.get(semantic)
		.cloned()
		.unwrap_or_else(|| default_field.to_string());
	if options.input.contains_key(&field) {
		return Err(MediaError::InvalidRequest(format!(
			"fal input field '{field}' was supplied both portably and in provider_options.fal.input"
		)));
	}
	options.input.insert(field, value);
	Ok(())
}

/// Convert the portable `duration_secs` into the type the endpoint's own schema
/// declares for its duration field. fal endpoints disagree: some take enum
/// strings (`"5"`, `"8s"`), some integers, some numbers, and a float such as
/// `5.0` is rejected by the string and integer ones. `None` means the schema
/// has no usable duration field (caller applies the unsupported-parameter policy).
fn duration_for_schema(model: &str, schema: &Value, duration: f64) -> MediaResult<Option<Value>> {
	// Optional fields arrive as `anyOf [T, null]`; pydantic v1 wraps an Enum
	// reference in `allOf`. The duration shape is the first non-null branch.
	let mut schema = schema;
	while let Some(branches) = schema
		.get("anyOf")
		.or_else(|| schema.get("allOf"))
		.and_then(Value::as_array)
	{
		match branches
			.iter()
			.find(|branch| branch.get("type").and_then(Value::as_str) != Some("null"))
		{
			Some(branch) => schema = branch,
			None => return Ok(None),
		}
	}
	let whole = (duration.fract() == 0.0).then_some(duration as i64);
	if let Some(allowed) = schema.get("enum").and_then(Value::as_array) {
		// Enums hold strings (`"5"`, `"8s"`) or plain integers.
		let matched = whole.and_then(|n| {
			[json!(n.to_string()), json!(format!("{n}s")), json!(n)]
				.into_iter()
				.find(|candidate| allowed.contains(candidate))
		});
		return match matched {
			Some(value) => Ok(Some(value)),
			None => Err(MediaError::InvalidRequest(format!(
				"fal model {model} does not accept a {duration}s duration; allowed values: {}",
				allowed
					.iter()
					.map(|value| value.as_str().map_or_else(|| value.to_string(), str::to_string))
					.collect::<Vec<_>>()
					.join(", ")
			))),
		};
	}
	match schema.get("type").and_then(Value::as_str) {
		Some("integer") => match whole {
			Some(n) => Ok(Some(json!(n))),
			None => Err(MediaError::InvalidRequest(format!(
				"fal model {model} takes a whole number of seconds, got {duration}"
			))),
		},
		Some("number") => Ok(Some(json!(duration))),
		Some("string") => Ok(Some(json!(
			whole.map_or_else(|| duration.to_string(), |n| n.to_string())
		))),
		_ => Ok(None),
	}
}

/// fal runs any endpoint on any queue route, so the route alone cannot tell a
/// music model from an image one: the pair is generated, billed, and finishes
/// with nothing the route can return. fal's own catalog says what each endpoint
/// makes, so a route it does not make is refused before anything is queued —
/// including every route for a category that makes no media a route returns
/// (`image-to-3d`, `training`). An endpoint the catalog does not list (a private
/// app) or lists without a category cannot be checked.
async fn ensure_endpoint_produces(model: &str, task: MediaTask) -> MediaResult<()> {
	let Some(category) = endpoint_category(model).await? else {
		return Ok(());
	};
	if category_output(&category) == Some(task_output(task)) {
		return Ok(());
	}
	Err(MediaError::UnsupportedTask {
		provider: PROVIDER.to_string(),
		model: model.to_string(),
		task,
	})
}

/// The endpoint's catalog category (`text-to-audio`, `image-to-video`, …), or
/// `None` when fal's catalog does not list it.
async fn endpoint_category(model: &str) -> MediaResult<Option<String>> {
	validate_model(model)?;
	let cache_key = format!("category:{model}");
	if let Some(cached) = cached_discovery(&cache_key) {
		return Ok(cached.as_str().map(str::to_string));
	}
	let response = discovery_get(MODELS_URL_ENV, MODELS_URL, model).await?;
	let category = if response.status.as_u16() == 404 {
		Value::Null
	} else {
		let listing = shared::parse_json(PROVIDER, &response)?;
		listing["models"]
			.as_array()
			.and_then(|models| models.iter().find(|entry| entry["endpoint_id"] == model))
			.map_or(Value::Null, |entry| entry["metadata"]["category"].clone())
	};
	cache_discovery(cache_key, category.clone());
	Ok(category.as_str().map(str::to_string))
}

/// GET one of fal's discovery endpoints for an endpoint id. Anonymous reads are
/// rate limited after a handful of calls; the account key lifts that limit.
async fn discovery_get(url_env: &str, default_url: &str, model: &str) -> MediaResult<shared::CapturedResponse> {
	let url = crate::http::url_from_env(url_env).unwrap_or_else(|| default_url.to_string());
	let key = shared::api_key(API_KEY_ENV)?;
	shared::send_idempotent(PROVIDER, &RequestOptions::default(), || {
		crate::http::http_client()
			.get(&url)
			.header("Authorization", format!("Key {key}"))
			.query(&[("endpoint_id", model)])
	})
	.await
}

fn cached_discovery(key: &str) -> Option<Value> {
	let cache = DISCOVERY_CACHE.read().ok()?;
	let cached = cache.get(key)?;
	(cached.stored_at.elapsed() <= DISCOVERY_CACHE_TTL).then(|| cached.value.clone())
}

fn cache_discovery(key: String, value: Value) {
	let Some(mut cache) = DISCOVERY_CACHE.write().ok() else {
		tracing::warn!("fal discovery cache lock is poisoned; skipping cache write");
		return;
	};
	cache.retain(|_, entry| entry.stored_at.elapsed() <= DISCOVERY_CACHE_TTL);
	if cache.len() >= DISCOVERY_CACHE_CAPACITY {
		if let Some(oldest) = cache
			.iter()
			.min_by_key(|(_, entry)| entry.stored_at)
			.map(|(key, _)| key.clone())
		{
			cache.remove(&oldest);
		}
	}
	cache.insert(
		key,
		CachedDiscovery {
			stored_at: Instant::now(),
			value,
		},
	);
}

/// The output half of a fal category: `text-to-audio` makes audio.
fn category_output(category: &str) -> Option<Modality> {
	match category.rsplit_once("-to-")?.1 {
		"image" => Some(Modality::Image),
		"video" => Some(Modality::Video),
		"audio" | "speech" => Some(Modality::Audio),
		"text" => Some(Modality::Text),
		_ => None,
	}
}

fn task_output(task: MediaTask) -> Modality {
	match task {
		MediaTask::TextToImage | MediaTask::ImageEdit | MediaTask::Inpainting | MediaTask::ImageVariation => {
			Modality::Image
		}
		MediaTask::TextToVideo
		| MediaTask::ImageToVideo
		| MediaTask::ReferenceToVideo
		| MediaTask::VideoExtend
		| MediaTask::VideoEdit => Modality::Video,
		MediaTask::TextToSpeech => Modality::Audio,
		MediaTask::SpeechToText | MediaTask::SpeechTranslation => Modality::Text,
	}
}

/// How an endpoint takes the pictures to edit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceField {
	/// `image_url`, a single picture.
	One,
	/// `image_urls`, a list even for one picture.
	Many,
}

/// Where an image request is submitted, and the field its pictures go in.
#[derive(Debug, PartialEq, Eq)]
struct ImageRoute {
	endpoint: String,
	field: SourceField,
}

impl ImageRoute {
	fn as_named(model: &str, field: SourceField) -> Self {
		Self {
			endpoint: model.to_string(),
			field,
		}
	}
}

/// The endpoint that edits pictures for `model`. A media face names a model's
/// text-to-image endpoint, which has no field for a picture: one sent there was
/// dropped and the image billed anyway. fal serves editing from a sibling route,
/// so the catalog decides which sibling exists and its schema which field it
/// takes; a model that has none is refused before anything is uploaded. The
/// siblings come before the named endpoint because Ideogram V3's own
/// `image_urls` are style references. A caller that maps the field itself has
/// already chosen the endpoint.
async fn image_source_route(
	model: &str,
	task: MediaTask,
	pictures: usize,
	options: &FalMediaOptions,
) -> MediaResult<ImageRoute> {
	if options.field_map.contains_key("source_image") || options.field_map.contains_key("source_images") {
		let field = if pictures == 1 {
			SourceField::One
		} else {
			SourceField::Many
		};
		return Ok(ImageRoute::as_named(model, field));
	}
	let stem = model.strip_suffix("/text-to-image").unwrap_or(model);
	let siblings = ["edit", "edit-image", "image-to-image"].map(|route| format!("{stem}/{route}"));
	for endpoint in siblings.into_iter().chain([model.to_string()]) {
		if endpoint_category(&endpoint).await?.is_none() {
			continue;
		}
		if !fetch_field_schema(&endpoint, "image_url").await?.is_null() {
			if pictures > 1 {
				return Err(MediaError::InvalidRequest(format!(
					"{endpoint} edits one image at a time, not {pictures}"
				)));
			}
			return Ok(ImageRoute {
				endpoint,
				field: SourceField::One,
			});
		}
		if !fetch_field_schema(&endpoint, "image_urls").await?.is_null() {
			return Ok(ImageRoute {
				endpoint,
				field: SourceField::Many,
			});
		}
	}
	Err(MediaError::UnsupportedTask {
		provider: PROVIDER.to_string(),
		model: model.to_string(),
		task,
	})
}

/// The field this endpoint takes the first frame in. fal's image-to-video
/// routes name it `image_url`, except Kling v3 Standard, which takes only
/// `start_image_url` and refuses a request without it. A caller's `field_map`
/// entry still wins (`insert_semantic` applies it).
async fn first_frame_field(model: &str, options: &FalMediaOptions) -> MediaResult<&'static str> {
	if options.field_map.contains_key("first_frame") || !fetch_field_schema(model, "image_url").await?.is_null() {
		return Ok("image_url");
	}
	Ok(if fetch_field_schema(model, "start_image_url").await?.is_null() {
		"image_url"
	} else {
		"start_image_url"
	})
}

/// The first of `fields` this endpoint declares. fal's audio endpoints name the
/// same input differently: ElevenLabs speech takes `text`, its music and MMAudio
/// take `prompt`. A caller's `field_map` entry still wins (`insert_semantic`
/// applies it), so the schema is not read then.
async fn audio_field(
	model: &str,
	options: &FalMediaOptions,
	semantic: &str,
	fields: &[&'static str],
) -> MediaResult<Option<&'static str>> {
	if options.field_map.contains_key(semantic) {
		return Ok(fields.first().copied());
	}
	for field in fields {
		if !fetch_field_schema(model, field).await?.is_null() {
			return Ok(Some(field));
		}
	}
	Ok(None)
}

/// Send the voice and its speed the way the endpoint takes them: as `voice` and
/// `speed`, or as MiniMax's `voice_setting` object. The portable "default" names
/// no fal voice, so it leaves the choice to the endpoint. Music and sound
/// endpoints have neither field.
async fn insert_voice(
	request: &SpeechSynthesisRequest,
	options: &mut FalMediaOptions,
	warnings: &mut Vec<ProviderWarning>,
) -> MediaResult<()> {
	let voice = (request.voice != DEFAULT_VOICE_SENTINEL).then_some(request.voice.as_str());
	if voice.is_none() && request.speed.is_none() {
		return Ok(());
	}
	match audio_field(&request.model, options, "voice", &["voice", "voice_setting"]).await? {
		Some("voice_setting") => {
			let mut setting = Map::new();
			if let Some(voice) = voice {
				setting.insert("voice_id".to_string(), json!(voice));
			}
			if let Some(speed) = request.speed {
				setting.insert("speed".to_string(), json!(speed));
			}
			insert_semantic(options, "voice_setting", "voice_setting", Value::Object(setting))
		}
		Some(field) => {
			if let Some(voice) = voice {
				insert_semantic(options, "voice", field, json!(voice))?;
			}
			if let Some(speed) = request.speed {
				insert_semantic(options, "speed", "speed", json!(speed))?;
			}
			Ok(())
		}
		None => {
			let reason = format!("fal endpoint {} takes no voice", request.model);
			for (parameter, given) in [("voice", voice.is_some()), ("speed", request.speed.is_some())] {
				if given {
					unsupported(&request.request_options, warnings, parameter, &reason)?;
				}
			}
			Ok(())
		}
	}
}

/// Send the clip length in the endpoint's own field: seconds, or milliseconds
/// for Eleven Music.
async fn insert_audio_duration(
	request: &SpeechSynthesisRequest,
	duration: f64,
	options: &mut FalMediaOptions,
	warnings: &mut Vec<ProviderWarning>,
) -> MediaResult<()> {
	if !duration.is_finite() || duration <= 0.0 {
		return Err(MediaError::InvalidRequest(
			"audio duration must be positive".to_string(),
		));
	}
	let field = match options.field_map.get("duration") {
		Some(field) => Some(field.clone()),
		None => audio_field(
			&request.model,
			options,
			"duration",
			&["duration", "duration_seconds", "music_length_ms"],
		)
		.await?
		.map(str::to_string),
	};
	let value = match &field {
		Some(field) => {
			let schema = fetch_field_schema(&request.model, field).await?;
			let length = if field.ends_with("_ms") {
				(duration * MILLIS_PER_SECOND).round()
			} else {
				duration
			};
			duration_for_schema(&request.model, &schema, length)?
		}
		None => None,
	};
	match (field, value) {
		(Some(field), Some(value)) => insert_semantic(options, "duration", &field, value),
		_ => unsupported(
			&request.request_options,
			warnings,
			"duration_secs",
			&format!(
				"fal endpoint {} does not declare a usable duration field",
				request.model
			),
		),
	}
}

/// Read one input field's schema from the endpoint's public OpenAPI document.
/// `Value::Null` means the endpoint does not declare the field.
async fn fetch_field_schema(model: &str, field: &str) -> MediaResult<Value> {
	validate_model(model)?;
	let cache_key = format!("schema:{model}:{field}");
	if let Some(cached) = cached_discovery(&cache_key) {
		return Ok(cached);
	}
	let response = discovery_get(OPENAPI_URL_ENV, OPENAPI_URL, model).await?;
	let document = shared::parse_json(PROVIDER, &response)?;
	let invalid = |message: String| MediaError::InvalidResponse {
		provider: PROVIDER.to_string(),
		message,
	};
	// JSON-pointer escaping: the path key is "/<model>", whose slashes become "~1".
	let path_key = format!("/{model}").replace('~', "~0").replace('/', "~1");
	let reference = document
		.pointer(&format!(
			"/paths/{path_key}/post/requestBody/content/application~1json/schema/$ref"
		))
		.and_then(Value::as_str)
		.and_then(|reference| reference.strip_prefix(SCHEMA_REF_PREFIX))
		.ok_or_else(|| invalid(format!("OpenAPI for {model} has no request schema reference")))?;
	let input = document
		.pointer(&format!("/components/schemas/{reference}"))
		.ok_or_else(|| invalid(format!("OpenAPI for {model} is missing schema {reference}")))?;
	let schema = input
		.pointer(&format!("/properties/{field}"))
		.map_or(Value::Null, |property| {
			inline_refs(&document, property, SCHEMA_REF_DEPTH)
		});
	cache_discovery(cache_key, schema.clone());
	Ok(schema)
}

/// The schema with every local `$ref` replaced by what it points at, so the
/// caller reads one self-contained shape: FastAPI writes an Enum field as a
/// reference to its own component schema. A reference past `depth` hops (a
/// cycle) stays as it is, which reads as an unusable field.
fn inline_refs(document: &Value, schema: &Value, depth: u8) -> Value {
	match schema {
		Value::Object(map) => {
			let target = map
				.get("$ref")
				.and_then(Value::as_str)
				.and_then(|reference| reference.strip_prefix(SCHEMA_REF_PREFIX))
				.and_then(|name| document.pointer(&format!("/components/schemas/{name}")));
			match target {
				Some(target) if depth > 0 => inline_refs(document, target, depth - 1),
				_ => Value::Object(
					map.iter()
						.map(|(key, value)| (key.clone(), inline_refs(document, value, depth)))
						.collect(),
				),
			}
		}
		Value::Array(items) => Value::Array(items.iter().map(|item| inline_refs(document, item, depth)).collect()),
		other => other.clone(),
	}
}

fn unsupported(
	options: &RequestOptions,
	warnings: &mut Vec<ProviderWarning>,
	parameter: &str,
	reason: &str,
) -> MediaResult<()> {
	match options.unsupported_parameter_policy {
		UnsupportedParameterPolicy::Error => Err(MediaError::UnsupportedParameter {
			provider: PROVIDER.to_string(),
			parameter: parameter.to_string(),
			reason: reason.to_string(),
		}),
		UnsupportedParameterPolicy::WarnAndDrop => {
			warnings.push(ProviderWarning {
				code: WarningCode::UnsupportedParameterDropped,
				message: reason.to_string(),
				parameter: Some(parameter.to_string()),
				provider_metadata: Value::Null,
			});
			Ok(())
		}
	}
}

/// Send the output's shape in the field `endpoint` has for it. GPT Image, FLUX.2
/// and Ideogram take no `aspect_ratio`, only `image_size`, and fal ignores a field
/// it does not know: a 9:16 poster came back 4:3. Those get pixels in that ratio.
async fn insert_geometry(
	endpoint: &str,
	options: &mut FalMediaOptions,
	geometry: OutputGeometry,
	request_options: &RequestOptions,
	warnings: &mut Vec<ProviderWarning>,
) -> MediaResult<()> {
	let (width, height) = match geometry {
		OutputGeometry::Dimensions { width, height } => (width, height),
		OutputGeometry::AspectRatio { width, height } => {
			if options.field_map.contains_key("aspect_ratio")
				|| !fetch_field_schema(endpoint, "aspect_ratio").await?.is_null()
			{
				return insert_semantic(options, "aspect_ratio", "aspect_ratio", json!(geometry.as_api_string()));
			}
			if fetch_field_schema(endpoint, "image_size").await?.is_null() {
				return unsupported(
					request_options,
					warnings,
					"aspect_ratio",
					&format!("fal endpoint {endpoint} has no field for the shape of its output"),
				);
			}
			one_megapixel(width, height)
		}
	};
	insert_semantic(
		options,
		"dimensions",
		"image_size",
		json!({"width": width, "height": height}),
	)
}

/// The largest size in this ratio within one megapixel, the unit fal bills image
/// sizes in. Both sides are multiples of 16, which GPT Image requires.
fn one_megapixel(width: u32, height: u32) -> (u32, u32) {
	const MEGAPIXEL: f64 = 1024.0 * 1024.0;
	const SIDE_STEP: f64 = 16.0;
	let ratio = f64::from(width) / f64::from(height);
	let side = |pixels: f64| ((pixels / SIDE_STEP).floor().max(1.0) * SIDE_STEP) as u32;
	(side((MEGAPIXEL * ratio).sqrt()), side((MEGAPIXEL / ratio).sqrt()))
}

fn queue_state(value: &Value) -> MediaResult<OperationStatus> {
	let native = value
		.get("status")
		.and_then(Value::as_str)
		.ok_or_else(|| MediaError::InvalidResponse {
			provider: PROVIDER.to_string(),
			message: "queue response is missing status".to_string(),
		})?;
	match native {
		"IN_QUEUE" => Ok(OperationStatus::Queued),
		"IN_PROGRESS" => Ok(OperationStatus::Running),
		"COMPLETED" => Ok(OperationStatus::Succeeded),
		"CANCELLATION_REQUESTED" => Ok(OperationStatus::CancellationRequested),
		"CANCELLED" => Ok(OperationStatus::Cancelled),
		other => Err(MediaError::InvalidResponse {
			provider: PROVIDER.to_string(),
			message: format!("unknown queue status '{other}'"),
		}),
	}
}

fn make_handle(
	model: &str,
	task: MediaTask,
	remote_id: &str,
	estimate: Option<CostEstimate>,
	warnings: Vec<ProviderWarning>,
	expected_outputs: Option<u32>,
) -> JobHandle {
	JobHandle {
		provider: PROVIDER.to_string(),
		model: model.to_string(),
		task,
		remote_id: remote_id.to_string(),
		cost_estimate: estimate,
		warnings,
		expected_outputs,
	}
}

fn queued_operation<T>(
	model: &str,
	task: MediaTask,
	submit_response: &Value,
	estimate: Option<CostEstimate>,
	warnings: Vec<ProviderWarning>,
	expected_outputs: Option<u32>,
) -> MediaResult<Operation<T>> {
	let remote_id = submit_response
		.get("request_id")
		.and_then(Value::as_str)
		.ok_or_else(|| MediaError::InvalidResponse {
			provider: PROVIDER.to_string(),
			message: "queue submission returned no request_id".to_string(),
		})?;
	Ok(Operation {
		handle: Some(make_handle(
			model,
			task,
			remote_id,
			estimate,
			warnings,
			expected_outputs,
		)),
		status: OperationStatus::Queued,
		progress: None,
		result: None,
		error: None,
		created_at: None,
		started_at: None,
		completed_at: None,
		provider_metadata: json!({
			"queue_position": submit_response.get("queue_position")
		}),
	})
}

fn non_terminal_operation<T>(handle: &JobHandle, status: OperationStatus, status_value: &Value) -> Operation<T> {
	let error = (status == OperationStatus::Cancelled).then(|| GenerationFailure {
		category: FailureCategory::Cancelled,
		message: "fal queue request was cancelled".to_string(),
		provider_code: status_value.get("status").and_then(Value::as_str).map(str::to_string),
		http_status: None,
		request_id: Some(handle.remote_id.clone()),
		provider_metadata: Value::Null,
	});
	Operation {
		handle: Some(handle.clone()),
		status,
		progress: None,
		result: None,
		error,
		created_at: None,
		started_at: None,
		completed_at: None,
		provider_metadata: json!({
			"native_status": status_value.get("status"),
			"queue_position": status_value.get("queue_position")
		}),
	}
}

fn succeeded_operation<T>(handle: &JobHandle, result: T, payload: &Value) -> Operation<T> {
	Operation {
		handle: Some(handle.clone()),
		status: OperationStatus::Succeeded,
		progress: Some(1.0),
		result: Some(result),
		error: None,
		created_at: None,
		started_at: None,
		completed_at: None,
		provider_metadata: json!({"raw_output": sanitize_media_value(payload)}),
	}
}

fn failed_operation<T>(handle: &JobHandle, failure: GenerationFailure) -> Operation<T> {
	Operation {
		handle: Some(handle.clone()),
		status: OperationStatus::Failed,
		progress: None,
		result: None,
		error: Some(failure),
		created_at: None,
		started_at: None,
		completed_at: None,
		provider_metadata: Value::Null,
	}
}

/// Finish a COMPLETED request: its result, or a failed generation when the output
/// cannot be read (see [`shared::readable_output`]).
fn completed_operation<T>(handle: &JobHandle, payload: &Value, parsed: MediaResult<T>) -> MediaResult<Operation<T>> {
	let output = json!({"raw_output": sanitize_media_value(payload)});
	Ok(match shared::readable_output(parsed, &handle.remote_id, output)? {
		Ok(result) => succeeded_operation(handle, result, payload),
		Err(failure) => failed_operation(handle, failure),
	})
}

fn parse_image_result(
	finished: &FinishedRequest,
	status_value: &Value,
	estimate: Option<&CostEstimate>,
	expected_outputs: Option<u32>,
	warnings: &mut Vec<ProviderWarning>,
) -> MediaResult<ImageGenerationResult> {
	let payload = &finished.payload;
	let artifacts = collect_artifacts(payload, MediaKind::Image)?;
	if artifacts.is_empty() {
		return Err(no_artifacts("image"));
	}
	warn_if_partial(expected_outputs, artifacts.len(), warnings);
	let usage = queue_usage(
		status_value,
		finished.billable_units,
		estimate,
		Some(artifacts.len() as f64),
		warnings,
	);
	Ok(ImageGenerationResult {
		artifacts,
		usage: Some(usage),
		warnings: std::mem::take(warnings),
		safety: SafetyReport::default(),
		provider_metadata: json!({"raw_output": sanitize_media_value(payload)}),
	})
}

fn parse_video_result(
	finished: &FinishedRequest,
	status_value: &Value,
	estimate: Option<&CostEstimate>,
	expected_outputs: Option<u32>,
	warnings: &mut Vec<ProviderWarning>,
) -> MediaResult<VideoGenerationResult> {
	let payload = &finished.payload;
	let artifacts = collect_artifacts(payload, MediaKind::Video)?;
	if artifacts.is_empty() {
		return Err(no_artifacts("video"));
	}
	warn_if_partial(expected_outputs, artifacts.len(), warnings);
	let usage = queue_usage(status_value, finished.billable_units, estimate, None, warnings);
	Ok(VideoGenerationResult {
		artifacts,
		usage: Some(usage),
		warnings: std::mem::take(warnings),
		safety: SafetyReport::default(),
		provider_metadata: json!({"raw_output": sanitize_media_value(payload)}),
	})
}

fn parse_speech_result(
	finished: &FinishedRequest,
	status_value: &Value,
	estimate: Option<&CostEstimate>,
	warnings: &mut Vec<ProviderWarning>,
) -> MediaResult<SpeechSynthesisResult> {
	let payload = &finished.payload;
	let mut artifacts = collect_artifacts(payload, MediaKind::Audio)?;
	if artifacts.is_empty() {
		return Err(no_artifacts("audio"));
	}
	if artifacts.len() > 1 {
		warnings.push(ProviderWarning {
			code: WarningCode::PartialOutput,
			message: "speech result contained multiple media outputs; the first artifact was selected".to_string(),
			parameter: None,
			provider_metadata: json!({"artifact_count": artifacts.len()}),
		});
	}
	let usage = queue_usage(status_value, finished.billable_units, estimate, None, warnings);
	let mut artifact = artifacts.remove(0);
	// MiniMax speech reports how long the audio is; music and sound effects do not.
	artifact.duration_secs = payload
		.get("duration_ms")
		.and_then(Value::as_f64)
		.filter(|millis| *millis > 0.0)
		.map(|millis| millis / MILLIS_PER_SECOND);
	Ok(SpeechSynthesisResult {
		artifact,
		usage: Some(usage),
		warnings: std::mem::take(warnings),
		provider_metadata: json!({"raw_output": sanitize_media_value(payload)}),
	})
}

fn parse_transcription_result(
	finished: &FinishedRequest,
	status_value: &Value,
	estimate: Option<&CostEstimate>,
	warnings: &mut Vec<ProviderWarning>,
) -> MediaResult<TranscriptionResult> {
	let payload = &finished.payload;
	let text = payload
        .get("text")
        .and_then(Value::as_str)
        .or_else(|| payload.get("transcription").and_then(Value::as_str))
        .ok_or_else(|| MediaError::InvalidResponse {
            provider: PROVIDER.to_string(),
            message: "fal output does not contain transcription text; preserve the raw output from provider_metadata for model-specific handling".to_string(),
        })?;
	let usage = queue_usage(status_value, finished.billable_units, estimate, None, warnings);
	Ok(TranscriptionResult {
		text: text.to_string(),
		language: payload.get("language").and_then(Value::as_str).map(str::to_string),
		duration_secs: payload.get("duration").and_then(Value::as_f64),
		segments: transcript_segments(payload.get("segments")),
		words: transcript_words(payload.get("words")),
		usage: Some(usage),
		warnings: std::mem::take(warnings),
		provider_metadata: json!({"raw_output": sanitize_media_value(payload)}),
	})
}

fn collect_artifacts(payload: &Value, kind: MediaKind) -> MediaResult<Vec<MediaArtifact>> {
	let mut candidates = Vec::new();
	collect_strings(payload, &mut candidates);
	let mut seen = HashSet::new();
	let mut artifacts = Vec::new();
	for candidate in candidates {
		if !seen.insert(candidate.to_string()) {
			continue;
		}
		let (source, media_type, size) = if candidate.starts_with("data:") {
			let (bytes, media_type) = shared::decode_data_url(candidate)?;
			let size = Some(bytes.len() as u64);
			(ArtifactSource::Inline(bytes), media_type, size)
		} else if candidate.starts_with("http://") || candidate.starts_with("https://") {
			(
				ArtifactSource::Url(candidate.to_string()),
				shared::media_type_from_url(candidate, default_media_type(kind)),
				None,
			)
		} else {
			continue;
		};
		let artifact_kind = media_kind_for_type(&media_type).unwrap_or(kind);
		if !artifact_kind_compatible(kind, artifact_kind) {
			continue;
		}
		artifacts.push(MediaArtifact {
			kind: artifact_kind,
			media_type,
			source,
			size_bytes: size,
			dimensions: None,
			duration_secs: None,
			frame_rate: None,
			sample_rate_hz: None,
			channels: None,
			expires_at: None,
			metadata: json!({"provider": PROVIDER}),
		});
	}
	Ok(artifacts)
}

fn collect_strings<'a>(value: &'a Value, output: &mut Vec<&'a str>) {
	match value {
		Value::String(value) => output.push(value),
		Value::Array(values) => values.iter().for_each(|value| collect_strings(value, output)),
		Value::Object(values) => values.values().for_each(|value| collect_strings(value, output)),
		_ => {}
	}
}

fn media_kind_for_type(media_type: &str) -> Option<MediaKind> {
	if media_type.starts_with("image/") {
		Some(MediaKind::Image)
	} else if media_type.starts_with("video/") {
		Some(MediaKind::Video)
	} else if media_type.starts_with("audio/") {
		Some(MediaKind::Audio)
	} else {
		None
	}
}

fn artifact_kind_compatible(requested: MediaKind, actual: MediaKind) -> bool {
	requested == actual || (requested == MediaKind::Video && actual == MediaKind::Audio)
}

fn warn_if_partial(expected_outputs: Option<u32>, actual_outputs: usize, warnings: &mut Vec<ProviderWarning>) {
	if expected_outputs.is_some_and(|expected| actual_outputs < expected as usize) {
		warnings.push(ProviderWarning {
			code: WarningCode::PartialOutput,
			message: "provider returned fewer media artifacts than requested".to_string(),
			parameter: Some("count".to_string()),
			provider_metadata: json!({
				"expected": expected_outputs,
				"actual": actual_outputs
			}),
		});
	}
}

/// The count fal sends with a result, or `None` when it sent none that can be read.
fn billable_units(headers: &reqwest::header::HeaderMap) -> Option<f64> {
	headers
		.get(BILLABLE_UNITS_HEADER)?
		.to_str()
		.ok()?
		.trim()
		.parse::<f64>()
		.ok()
		.filter(|units| units.is_finite() && *units >= 0.0)
}

/// What a finished request used and cost. The units fal billed set the cost when
/// their price is known. Without them it is the rate times the amount the request
/// settled, the result shows, or the request allows at most, in that order.
fn queue_usage(
	status_value: &Value,
	billable_units: Option<f64>,
	estimate: Option<&CostEstimate>,
	output_count: Option<f64>,
	warnings: &mut Vec<ProviderWarning>,
) -> MediaUsage {
	let mut metadata = status_value.get("metrics").cloned().unwrap_or(Value::Null);
	let inference_time = metadata.get("inference_time").and_then(Value::as_f64);
	if let Some(units) = billable_units {
		match metadata.as_object_mut() {
			Some(metrics) => {
				metrics.insert("billable_units".to_string(), json!(units));
			}
			None => metadata = json!({"billable_units": units}),
		}
	}
	let mut line_items = Vec::new();
	if let Some(seconds) = inference_time {
		line_items.push(UsageLineItem {
			unit: UsageUnit::ComputeSeconds,
			quantity: seconds,
			cost: None,
			description: Some("fal queue inference time".to_string()),
		});
	}
	if let Some(count) = output_count {
		line_items.push(UsageLineItem {
			unit: UsageUnit::Images,
			quantity: count,
			cost: None,
			description: Some("normalized output images".to_string()),
		});
	}
	let estimated_cost = estimate.and_then(|rate| {
		let billed_cost = rate
			.usd_per_billed_unit
			.zip(billable_units)
			.map(|(usd, units)| usd * units);
		let quantity = rate.billable_quantity(match rate.unit {
			UsageUnit::ComputeSeconds => inference_time,
			UsageUnit::Images => output_count,
			UsageUnit::VideoSeconds | UsageUnit::AudioSeconds => {
				billed_cost.and_then(|usd| billed_seconds(usd, rate.usd_per_unit))
			}
			_ => None,
		});
		line_items.extend(shared::seconds_item(rate, quantity));
		billed_cost.or(quantity.map(|quantity| quantity * rate.usd_per_unit))
	});
	if estimated_cost.is_none() {
		warnings.push(ProviderWarning {
            code: WarningCode::CostUnavailable,
            message: "fal queue metrics do not report dollar cost; supply a verified cost_estimate rate when the endpoint's billing unit is known".to_string(),
            parameter: None,
            provider_metadata: Value::Null,
        });
	}
	MediaUsage {
		line_items,
		provider_reported_cost: None,
		estimated_cost,
		currency: "USD".to_string(),
		metadata,
	}
}

/// The length of a clip the model chose, read back from its cost. The models pick
/// whole seconds, while a token-billed rate moves a little with the aspect ratio,
/// so this takes the nearest second.
fn billed_seconds(cost: f64, usd_per_second: f64) -> Option<f64> {
	let seconds = (cost / usd_per_second).round();
	(seconds.is_finite() && seconds > 0.0).then_some(seconds)
}

fn transcript_segments(value: Option<&Value>) -> Vec<TranscriptSegment> {
	value
		.and_then(Value::as_array)
		.into_iter()
		.flatten()
		.filter_map(|item| {
			Some(TranscriptSegment {
				start_secs: item.get("start")?.as_f64()?,
				end_secs: item.get("end")?.as_f64()?,
				text: item.get("text")?.as_str()?.to_string(),
				speaker: item.get("speaker").and_then(Value::as_str).map(str::to_string),
			})
		})
		.collect()
}

fn transcript_words(value: Option<&Value>) -> Vec<TranscriptWord> {
	value
		.and_then(Value::as_array)
		.into_iter()
		.flatten()
		.filter_map(|item| {
			Some(TranscriptWord {
				start_secs: item.get("start")?.as_f64()?,
				end_secs: item.get("end")?.as_f64()?,
				word: item.get("word").or_else(|| item.get("text"))?.as_str()?.to_string(),
				speaker: item.get("speaker").and_then(Value::as_str).map(str::to_string),
			})
		})
		.collect()
}

fn sanitize_media_value(value: &Value) -> Value {
	match value {
		Value::String(value) if value.starts_with("data:") => {
			let header = value.split_once(',').map_or(value.as_str(), |(header, _)| header);
			json!({"inline_media_omitted":true,"encoding":header,"encoded_bytes":value.len()})
		}
		Value::String(value) if value.len() > 16 * 1024 => {
			json!({"large_string_omitted":true,"bytes":value.len()})
		}
		Value::Array(values) => Value::Array(values.iter().map(sanitize_media_value).collect()),
		Value::Object(values) => Value::Object(
			values
				.iter()
				.map(|(key, value)| (key.clone(), sanitize_media_value(value)))
				.collect(),
		),
		_ => value.clone(),
	}
}

fn failure_message(body: &[u8]) -> String {
	const MAX: usize = 16 * 1024;
	let body = &body[..body.len().min(MAX)];
	if let Ok(value) = serde_json::from_slice::<Value>(body) {
		if let Some(message) = value.get("detail").and_then(Value::as_str) {
			return message.to_string();
		}
		return value.to_string();
	}
	String::from_utf8_lossy(body).into_owned()
}

fn fal_options_schema() -> Value {
	json!({
		"type":"object",
		"additionalProperties":false,
		"properties":{
			"input":{"type":"object"},
			"field_map":{"type":"object","additionalProperties":{"type":"string"}},
			"webhook":{"type":"string","format":"uri"},
			"cost_estimate":{"type":"object"}
		}
	})
}

fn request_warnings(options: &RequestOptions) -> Vec<ProviderWarning> {
	if options.idempotency_key.is_some()
		&& options.unsupported_parameter_policy == UnsupportedParameterPolicy::WarnAndDrop
	{
		vec![ProviderWarning {
			code: WarningCode::UnsupportedParameterDropped,
			message: "fal does not document queue idempotency keys".to_string(),
			parameter: Some("request_options.idempotency_key".to_string()),
			provider_metadata: Value::Null,
		}]
	} else {
		Vec::new()
	}
}

fn validate_model(model: &str) -> MediaResult<()> {
	let mut segments = 0;
	for segment in model.split('/') {
		if segment.is_empty() || segment == "." || segment == ".." || !valid_path_segment(segment) {
			return Err(MediaError::InvalidRequest(
				"fal model contains unsupported URL path characters".to_string(),
			));
		}
		segments += 1;
	}
	if segments < 2 {
		return Err(MediaError::InvalidRequest(
			"fal model must be an owner/app endpoint path such as fal-ai/flux/dev".to_string(),
		));
	}
	Ok(())
}

/// Queue request URLs address the owner/app pair even when the model id
/// carries additional endpoint path segments.
fn app_alias(model: &str) -> MediaResult<String> {
	validate_model(model)?;
	let mut segments = model.split('/');
	Ok(format!(
		"{}/{}",
		segments.next().unwrap_or_default(),
		segments.next().unwrap_or_default()
	))
}

fn valid_path_segment(value: &str) -> bool {
	value
		.bytes()
		.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

fn validate_nonempty(model: &str, prompt: &str) -> MediaResult<()> {
	validate_model(model)?;
	if prompt.trim().is_empty() {
		return Err(MediaError::InvalidRequest("prompt/text must not be empty".to_string()));
	}
	Ok(())
}

fn validate_video_mode(request: &VideoGenerationRequest) -> MediaResult<()> {
	match request.mode {
		VideoGenerationMode::ImageToVideo if request.first_frame.is_none() => Err(MediaError::InvalidRequest(
			"image-to-video requires first_frame".to_string(),
		)),
		VideoGenerationMode::ReferenceToVideo if request.reference_images.is_empty() => Err(
			MediaError::InvalidRequest("reference-to-video requires reference_images".to_string()),
		),
		VideoGenerationMode::Extend | VideoGenerationMode::Edit if request.source_video.is_none() => Err(
			MediaError::InvalidRequest("video extension/edit requires source_video".to_string()),
		),
		_ => Ok(()),
	}
}

fn task_for_image_mode(mode: ImageGenerationMode) -> MediaTask {
	match mode {
		ImageGenerationMode::Generate => MediaTask::TextToImage,
		ImageGenerationMode::Edit => MediaTask::ImageEdit,
		ImageGenerationMode::Inpaint => MediaTask::Inpainting,
		ImageGenerationMode::Variation => MediaTask::ImageVariation,
	}
}

fn task_for_video_mode(mode: VideoGenerationMode) -> MediaTask {
	match mode {
		VideoGenerationMode::TextToVideo => MediaTask::TextToVideo,
		VideoGenerationMode::ImageToVideo => MediaTask::ImageToVideo,
		VideoGenerationMode::ReferenceToVideo => MediaTask::ReferenceToVideo,
		VideoGenerationMode::Extend => MediaTask::VideoExtend,
		VideoGenerationMode::Edit => MediaTask::VideoEdit,
	}
}

fn default_media_type(kind: MediaKind) -> &'static str {
	match kind {
		MediaKind::Image => "image/*",
		MediaKind::Video => "video/*",
		MediaKind::Audio => "audio/*",
	}
}

fn no_artifacts(kind: &str) -> MediaError {
	MediaError::InvalidResponse {
		provider: PROVIDER.to_string(),
		message: format!(
			"completed fal request contained no recognizable {kind} artifact URL; raw output is endpoint-specific"
		),
	}
}

#[cfg(test)]
#[path = "fal_http_tests.rs"]
mod http_tests;

#[cfg(test)]
#[path = "fal_lifecycle_tests.rs"]
mod lifecycle_tests;

#[cfg(test)]
#[path = "fal_billing_tests.rs"]
mod billing_tests;

#[cfg(test)]
mod tests {
	use super::*;

	/// Only categories that name media a route returns map to one; anything
	/// else (`image-to-3d`, `training`) is refused on every route.
	#[test]
	fn categories_map_to_the_media_they_make() {
		assert_eq!(category_output("text-to-image"), Some(Modality::Image));
		assert_eq!(category_output("image-to-image"), Some(Modality::Image));
		assert_eq!(category_output("image-to-video"), Some(Modality::Video));
		assert_eq!(category_output("video-to-video"), Some(Modality::Video));
		assert_eq!(category_output("text-to-audio"), Some(Modality::Audio));
		assert_eq!(category_output("text-to-speech"), Some(Modality::Audio));
		assert_eq!(category_output("speech-to-text"), Some(Modality::Text));
		assert_eq!(category_output("image-to-3d"), None);
		assert_eq!(category_output("training"), None);
	}

	#[test]
	fn fal_audio_output_format_maps_common_codecs_and_omits_the_rest() {
		// fal audio models reject a bare codec like "mp3"; they want a
		// codec+rate+bitrate enum. Map the ones fal supports, omit the rest so fal
		// uses the model's own (always valid) default.
		assert_eq!(fal_audio_output_format(AudioFormat::Mp3), Some("mp3_44100_128"));
		assert_eq!(fal_audio_output_format(AudioFormat::Pcm), Some("pcm_44100"));
		assert_eq!(fal_audio_output_format(AudioFormat::Wav), None);
		assert_eq!(fal_audio_output_format(AudioFormat::Flac), None);
		assert_eq!(fal_audio_output_format(AudioFormat::Aac), None);
	}

	#[test]
	fn model_paths_validate_and_reduce_to_app_alias() {
		assert!(validate_model("fal-ai/flux/dev").is_ok());
		assert_eq!(app_alias("fal-ai/flux/dev").unwrap(), "fal-ai/flux");
		assert_eq!(app_alias("fal-ai/whisper").unwrap(), "fal-ai/whisper");
		assert!(validate_model("flux").is_err());
		assert!(validate_model("fal-ai//dev").is_err());
		assert!(validate_model("fal-ai/../requests").is_err());
	}

	#[test]
	fn parses_all_queue_states() {
		for (native, expected) in [
			("IN_QUEUE", OperationStatus::Queued),
			("IN_PROGRESS", OperationStatus::Running),
			("COMPLETED", OperationStatus::Succeeded),
			("CANCELLATION_REQUESTED", OperationStatus::CancellationRequested),
			("CANCELLED", OperationStatus::Cancelled),
		] {
			assert_eq!(queue_state(&json!({"status": native})).unwrap(), expected);
		}
		assert!(queue_state(&json!({"status":"MYSTERY"})).is_err());
		assert!(queue_state(&json!({})).is_err());
	}

	#[test]
	fn typed_options_round_trip_and_reject_unknown_keys() {
		let options = FalMediaOptions {
			input: serde_json::from_value(json!({"guidance_scale":3.5})).unwrap(),
			field_map: HashMap::from([("prompt".to_string(), "caption".to_string())]),
			..FalMediaOptions::default()
		}
		.into_provider_options()
		.unwrap();
		let parsed = parse_options(&options).unwrap();
		assert_eq!(parsed.field_map.get("prompt").map(String::as_str), Some("caption"));
		assert_eq!(parsed.input.get("guidance_scale"), Some(&json!(3.5)));

		let mut unknown = ProviderOptions::new();
		unknown.insert(PROVIDER.to_string(), json!({"mystery":true}));
		assert!(parse_options(&unknown).is_err());

		let insecure = FalMediaOptions {
			webhook: Some("http://example.test/hook".to_string()),
			..FalMediaOptions::default()
		};
		assert!(insecure.into_provider_options().is_err());
	}

	#[test]
	fn field_map_is_explicit_and_conflicts_fail_closed() {
		let mut options = FalMediaOptions {
			field_map: HashMap::from([("prompt".to_string(), "caption".to_string())]),
			..FalMediaOptions::default()
		};
		insert_semantic(&mut options, "prompt", "prompt", json!("hello")).unwrap();
		assert_eq!(options.input.get("caption"), Some(&json!("hello")));
		assert!(insert_semantic(&mut options, "prompt", "prompt", json!("again")).is_err());
	}

	#[test]
	fn normalizes_typical_fal_payloads_without_download() {
		let payload = json!({
			"images":[{"url":"https://v3.fal.media/files/a.png","content_type":"image/png","width":1024}],
			"seed": 42
		});
		let artifacts = collect_artifacts(&payload, MediaKind::Image).unwrap();
		assert_eq!(artifacts.len(), 1);
		assert!(matches!(artifacts[0].source, ArtifactSource::Url(_)));
		assert_eq!(artifacts[0].media_type, "image/png");

		let video = json!({"video":{"url":"https://v3.fal.media/files/clip.mp4"}});
		let artifacts = collect_artifacts(&video, MediaKind::Video).unwrap();
		assert_eq!(artifacts.len(), 1);
		assert_eq!(artifacts[0].kind, MediaKind::Video);
	}

	#[test]
	fn queued_and_failed_operations_keep_the_resumable_handle() {
		let submit = json!({"request_id":"a1b2-c3","queue_position":4});
		let operation: Operation<ImageGenerationResult> = queued_operation(
			"fal-ai/flux/dev",
			MediaTask::TextToImage,
			&submit,
			None,
			Vec::new(),
			Some(2),
		)
		.unwrap();
		assert_eq!(operation.status, OperationStatus::Queued);
		let handle = operation.handle.unwrap();
		assert_eq!(handle.remote_id, "a1b2-c3");
		assert_eq!(handle.expected_outputs, Some(2));

		let failed: Operation<ImageGenerationResult> = failed_operation(
			&handle,
			GenerationFailure {
				category: FailureCategory::InvalidInput,
				message: "bad input".to_string(),
				provider_code: None,
				http_status: Some(422),
				request_id: Some(handle.remote_id.clone()),
				provider_metadata: Value::Null,
			},
		);
		assert_eq!(failed.status, OperationStatus::Failed);
		assert_eq!(failed.error.unwrap().http_status, Some(422));
	}

	#[test]
	fn computes_only_labeled_estimated_cost_from_inference_time() {
		let status_value = json!({"status":"COMPLETED","metrics":{"inference_time":2.5}});
		let estimate = CostEstimate::new(UsageUnit::ComputeSeconds, 0.001, None);
		let usage = queue_usage(&status_value, None, Some(&estimate), None, &mut Vec::new());
		assert_eq!(usage.provider_reported_cost, None);
		assert_eq!(usage.estimated_cost, Some(0.0025));

		let mut warnings = Vec::new();
		let usage = queue_usage(&status_value, None, None, None, &mut warnings);
		assert_eq!(usage.estimated_cost, None);
		assert!(warnings
			.iter()
			.any(|warning| warning.code == WarningCode::CostUnavailable));
	}

	#[test]
	fn missing_cost_surfaces_as_a_warning_on_the_result() {
		let finished = FinishedRequest {
			payload: json!({"images":[{"url":"https://v3.fal.media/files/a.png"}]}),
			billable_units: None,
		};
		let status_value = json!({"status":"COMPLETED"});
		let mut warnings = Vec::new();
		let result = parse_image_result(&finished, &status_value, None, None, &mut warnings).unwrap();
		assert!(result
			.warnings
			.iter()
			.any(|warning| warning.code == WarningCode::CostUnavailable));
		assert!(warnings.is_empty(), "warnings must move onto the result");
	}

	#[test]
	fn transcription_payload_normalizes_text_and_segments() {
		let finished = FinishedRequest {
			payload: json!({
				"text":"hello world",
				"segments":[{"start":0.0,"end":1.0,"text":"hello world"}]
			}),
			billable_units: None,
		};
		let status_value = json!({"status":"COMPLETED"});
		let mut warnings = Vec::new();
		let result = parse_transcription_result(&finished, &status_value, None, &mut warnings).unwrap();
		assert_eq!(result.text, "hello world");
		assert_eq!(result.segments.len(), 1);
	}
}
