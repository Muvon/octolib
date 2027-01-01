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

//! Google Vertex AI provider implementation
//!
//! Authentication: Uses service account JSON key file for authentication.
//! Set GOOGLE_VERTEX_CREDENTIAL_FILE or GOOGLE_APPLICATION_CREDENTIALS to the path of your service account JSON file,
//! or GOOGLE_VERTEX_CREDENTIALS_JSON to its content.
//!
//! To create a service account:
//! 1. Go to Google Cloud Console → IAM & Admin → Service Accounts
//! 2. Create a service account with "Vertex AI User" role
//! 3. Create and download a JSON key file
//! 4. Set environment variable: export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
//!
//! Model discovery: Available models are lazy-loaded from the Vertex AI API on first
//! chat_completion() call. The list is cached for the lifetime of the process.

use crate::llm::providers::openai_compat::{chat_completion, OpenAiCompatConfig};
use crate::llm::settings::Settings;
use crate::llm::traits::AiProvider;
use crate::llm::types::{ChatCompletionParams, ModelPricing, ProviderResponse};
use crate::llm::utils::{get_model_pricing, normalize_model_name, PricingTuple};
use anyhow::{Context, Result};
use jsonwebtoken::{Algorithm, EncodingKey, Header};
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::OnceCell;

/// Google Vertex AI provider
#[derive(Debug, Clone)]
pub struct GoogleVertexProvider {
	settings: Settings,
}

impl Default for GoogleVertexProvider {
	fn default() -> Self {
		Self::new()
	}
}

impl GoogleVertexProvider {
	pub fn new() -> Self {
		Self::with_settings(Settings::default())
	}

	pub(crate) fn with_settings(settings: Settings) -> Self {
		Self { settings }
	}
}

/// Gemini model pricing (per 1M tokens in USD), shared with the google-studio
/// provider — both APIs bill Gemini models at the same rates.
/// Sources: https://ai.google.dev/gemini-api/docs/pricing and
/// https://cloud.google.com/vertex-ai/generative-ai/pricing (verified Sep 22, 2026)
/// Using ≤200K context tier prices. Format: (model, input, output, cache_write, cache_read)
/// Matching is substring-based and first-match-wins: keep "-lite"/"-pro" variants
/// before their shorter prefixes.
pub(super) const PRICING: &[PricingTuple] = &[
	// Gemini 4 Argon — standard rates from Dec 1, 2026, after the introductory
	// $2.00 / $10.00 (cache read $0.10) that ran through Nov 30 (pricing page,
	// verified Nov 30, 2026). Implicit caching only; flat rates at every context length.
	// Deprecated: effective Dec 15, 2026 AI Studio requests to Argon route to
	// gemini-4-carbon at Carbon rates
	// (https://ai.google.dev/gemini-api/docs/deprecations, verified Dec 9, 2026).
	("gemini-4-argon", 4.00, 20.00, 4.00, 0.20),
	// Gemini 4 Carbon — the same rates and dates as Argon (pricing page, verified
	// Nov 30, 2026). Implicit caching only; flat rates.
	("gemini-4-carbon", 4.00, 20.00, 4.00, 0.20),
	// Gemini 4 Hydrogen — no time-limited rate (verified Nov 17, 2026).
	// Implicit caching only; flat rates at every context length. Cache write
	// becomes $1.875 effective Jan 12, 2027 (Vertex pricing page footnote
	// "Pricing for cache write effective January 12, 2027", verified Dec 9, 2026).
	("gemini-4-hydrogen", 1.50, 7.50, 1.50, 0.075),
	// Gemini Helium (`gemini-helium`, Dec 2026) — Hydrogen's rates, flat at every
	// context length, implicit caching only (AI Studio model page and Vertex
	// pricing page, verified Dec 19, 2026). Cache write becomes $1.875 effective
	// Jan 12, 2027 (same Vertex footnote, verified Dec 19, 2026).
	("gemini-helium", 1.50, 7.50, 1.50, 0.075),
	// A second id for Helium: AI Studio answers it with `modelVersion: gemini-helium`
	// (live, 2026-12-23).
	("gemini-4-helium", 1.50, 7.50, 1.50, 0.075),
	// Gemini 4 Neon — GA Nov 18, 2026; flat rates at every context length, implicit
	// caching only (pricing page, verified Nov 26, 2026). Cache write becomes
	// $3.75 effective Jan 12, 2027 (same footnote, verified Dec 9, 2026).
	("gemini-4-neon", 3.00, 15.00, 3.00, 0.15),
	// Gemini 3.8 / 3.7 / 3.6 series — standard rates. `pricing_at` halves them
	// through Dec 31, 2026 (introductory pricing).

	// Gemini 3.8 Flash Cyber — Vertex-only allowlisted id at the standard rates;
	// the introductory discount does not apply (Vertex pricing page: input $1.50,
	// cached input $0.15, text output $7.50; verified Dec 9, 2026).
	// It is absent from OpenRouter's catalog and from the AI Studio model list
	// (both checked Dec 9, 2026), so it needs no reference_models.rs row:
	// OpenRouter's `google/` branch delegates to this table.
	("gemini-3.8-flash-cyber", 1.50, 7.50, 1.50, 0.15),
	("gemini-3.8-flash", 1.50, 7.50, 1.50, 0.15),
	("gemini-3.7-flash", 1.50, 7.50, 1.50, 0.15),
	("gemini-3.6-flash", 1.50, 7.50, 1.50, 0.15),
	// Gemini 3.5 Flash and 2.5 Pro have no row: AI Studio already answers them with
	// 3.6 Flash and 3.8 Flash, and Vertex discontinued 2.5 Pro on Oct 20, 2026
	// (deprecation pages, checked Dec 31, 2026).
	("gemini-3.5-flash-lite", 0.30, 2.50, 0.30, 0.03),
	// Gemini Omni Flash (gemini-omni-1.2-flash, gemini-omni-1.1-flash,
	// gemini-omni-flash-preview): text output rate; video output bills $12.00 on
	// 1.2 and $17.50 on 1.1. No context caching rate published.
	(GEMINI_OMNI_PATTERN, 1.50, 9.00, 1.50, 1.50),
	// Gemini Robotics-ER 2 (preview + streaming preview) — standard rates, halved
	// through Dec 31, 2026 like the Flash rows above.
	(GEMINI_ROBOTICS_PATTERN, 2.00, 10.00, 2.00, 0.20),
	// Gemini 3.x series
	(GEMINI_3_1_PRO_PATTERN, 2.00, 12.00, 2.00, 0.20),
	("gemini-3.1-flash-lite", 0.25, 1.50, 0.25, 0.025),
	(GEMINI_3_FLASH_PATTERN, 0.50, 3.00, 0.50, 0.05),
	// Gemini image-generation models: text-token rates only (image output bills
	// separately), no context caching. Each must precede the text model whose
	// name it extends (pricing and model pages, verified Nov 26, 2026).
	// Gemini 3 Pro Image and Gemini 3.1 Flash Image: text-token rates only
	// (image output bills $120.00 and $60.00 per 1M tokens), no context caching.
	// Neither id matches an earlier row, so both resolve here
	// (AI Studio pricing page, verified Dec 9, 2026).
	("gemini-3-pro-image", 2.00, 12.00, 2.00, 2.00),
	("gemini-3.1-flash-image", 0.50, 3.00, 0.50, 0.50),
	// Nano Banana 3: listed with the "New" badge on the AI Studio models page
	// (checked Dec 9, 2026). Input $1.50, text and thinking output $7.50, images
	// bill $30.00 per 1M tokens; no context caching (AI Studio pricing page,
	// verified Dec 9, 2026).
	("gemini-nano-banana-3", 1.50, 7.50, 1.50, 1.50),
	// Nano Banana 2.1 (GA Oct 6, 2026); images bill $30.00 per 1M tokens.
	("gemini-nano-banana-2.1", 1.50, 7.50, 1.50, 1.50),
	// Nano Banana, deprecated with shutdown on Mar 15, 2027; images bill $0.039 each.
	("gemini-2.5-flash-image", 0.30, 2.50, 0.30, 0.30),
	// Gemini 2.5 series
	("gemini-2.5-flash-lite", 0.10, 0.40, 0.10, 0.01),
	("gemini-2.5-flash", 0.30, 2.50, 0.30, 0.03),
];

// Preview/family prefixes price multiple IDs but cannot be offered as model IDs.
const GEMINI_OMNI_PATTERN: &str = "gemini-omni";
const GEMINI_ROBOTICS_PATTERN: &str = "gemini-robotics-er-2";
const GEMINI_3_1_PRO_PATTERN: &str = "gemini-3.1-pro";
const GEMINI_3_FLASH_PATTERN: &str = "gemini-3-flash";

pub(crate) fn setup_models() -> impl Iterator<Item = &'static str> {
	PRICING.iter().map(|row| row.0).filter(|model| {
		!matches!(
			*model,
			GEMINI_OMNI_PATTERN | GEMINI_ROBOTICS_PATTERN | GEMINI_3_1_PRO_PATTERN | GEMINI_3_FLASH_PATTERN
		)
	})
}

/// Rates Google bills for `model` at `time`, with the introductory discount.
pub(super) fn pricing_at(model: &str, time: SystemTime) -> Option<ModelPricing> {
	let (input, output, cache_write, cache_read) = get_model_pricing(model, PRICING)?;
	Some(
		ModelPricing::new(input, output, cache_write, cache_read)
			.scaled(crate::llm::utils::gemini_rate_share_at(model, time)),
	)
}

/// Gemini Pro models bill a long-context tier above this many input tokens:
/// 2x input and cache rates, 1.5x output, applied to the whole request. Flash
/// and Flash-Lite rates are flat at every context length.
/// Source: <https://ai.google.dev/gemini-api/docs/pricing> (verified Aug 22, 2026)
const LONG_CONTEXT_THRESHOLD: u64 = 200_000;

/// Cost for a Gemini request, applying the >200K long-context tier for Pro models.
pub(super) fn calculate_usage_cost(
	model: &str,
	regular_input_tokens: u64,
	cache_write_tokens: u64,
	cache_read_tokens: u64,
	output_tokens: u64,
) -> Option<f64> {
	let mut pricing = pricing_at(model, SystemTime::now())?;

	let total_input_tokens = regular_input_tokens
		.saturating_add(cache_write_tokens)
		.saturating_add(cache_read_tokens);
	if normalize_model_name(model).contains("-pro") && total_input_tokens > LONG_CONTEXT_THRESHOLD {
		pricing.input_price_per_1m *= 2.0;
		pricing.cache_write_price_per_1m *= 2.0;
		pricing.cache_read_price_per_1m *= 2.0;
		pricing.output_price_per_1m *= 1.5;
	}

	Some(pricing.calculate_cost(
		regular_input_tokens,
		cache_write_tokens,
		cache_read_tokens,
		output_tokens,
	))
}

/// The service account JSON itself, for a host that keeps it somewhere other than a file.
pub(crate) const GOOGLE_VERTEX_CREDENTIALS_ENV: &str = "GOOGLE_VERTEX_CREDENTIALS_JSON";
const GOOGLE_VERTEX_CREDENTIAL_FILE_ENV: &str = "GOOGLE_VERTEX_CREDENTIAL_FILE";
const GOOGLE_APPLICATION_CREDENTIALS_ENV: &str = "GOOGLE_APPLICATION_CREDENTIALS";
const GOOGLE_VERTEX_PROJECT_ID_ENV: &str = "GOOGLE_VERTEX_PROJECT_ID";
pub(crate) const GOOGLE_VERTEX_LOCATION_ENV: &str = "GOOGLE_VERTEX_LOCATION";
const GOOGLE_VERTEX_API_URL_ENV: &str = "GOOGLE_VERTEX_API_URL";

fn default_vertex_api_url(project: &str, location: &str) -> String {
	// Google's location ids are lowercase; the host and the path take the same form.
	let location = location.trim().to_ascii_lowercase();
	let host = match location.as_str() {
		"global" => "aiplatform.googleapis.com".to_string(),
		"us" | "eu" => format!("aiplatform.{location}.rep.googleapis.com"),
		_ => format!("{location}-aiplatform.googleapis.com"),
	};
	format!("https://{host}/v1/projects/{project}/locations/{location}/endpoints/openapi/chat/completions")
}

/// Whether a normalized id belongs to the Gemini 4 generation. Helium's id
/// carries no version number, but Google lists it with the Gemini 4 models and
/// serves it the same way: 1,048,576-token window, implicit caching, global
/// endpoint (AI Studio models page and Vertex model page, read Dec 19, 2026).
pub(super) fn is_gemini_4_generation(normalized: &str) -> bool {
	normalized.contains("gemini-4") || normalized.contains("gemini-helium")
}

fn default_vertex_location(model: &str) -> &'static str {
	// Gemini 4 models are served in global/us/eu, not the legacy us-central1
	// region (Argon, Carbon and Hydrogen model pages, Nov 2026). Helium's page
	// lists `global` only (Dec 19, 2026).
	// https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-argon
	if is_gemini_4_generation(&normalize_model_name(model)) {
		"global"
	} else {
		"us-central1"
	}
}

// --- Lazy model discovery ---

/// Cached model from the API (shared with the google-studio provider)
#[derive(Debug, Clone)]
pub(super) struct CachedModel {
	pub(super) id: String,
	pub(super) input_token_limit: Option<usize>,
}

/// Process-wide cache of available models, populated on first chat_completion()
static MODELS_CACHE: OnceCell<Vec<CachedModel>> = OnceCell::const_new();

/// OpenAI-compat /models response
#[derive(Deserialize)]
struct ModelsListResponse {
	#[serde(default)]
	data: Vec<ApiModelEntry>,
}

#[derive(Deserialize)]
struct ApiModelEntry {
	id: String,
	#[serde(default)]
	input_token_limit: Option<usize>,
}

/// Fetch available models from the OpenAI-compat /models endpoint.
/// Derives the URL from the chat completions URL by replacing the path suffix.
pub(super) async fn fetch_available_models(
	access_token: &str,
	chat_url: &str,
	per_call_api_key: Option<&crate::llm::types::PerCallApiKey>,
) -> Result<Vec<CachedModel>> {
	let models_url = chat_url.replace("/chat/completions", "/models");

	let response = super::shared::http_client()
		.get(&models_url)
		.bearer_auth(access_token)
		.send()
		.await
		.map_err(|error| super::shared::redact_error(error.into(), per_call_api_key))
		.context("Failed to fetch models list from Google API")?;

	if !response.status().is_success() {
		let status = response.status();
		let text = response
			.text()
			.await
			.map_err(|error| super::shared::redact_error(error.into(), per_call_api_key))?;
		let text = super::shared::redact_text(&text, per_call_api_key);
		return Err(anyhow::anyhow!("Google models API error {}: {}", status, text));
	}

	let list: ModelsListResponse = response
		.json()
		.await
		.map_err(|error| super::shared::redact_error(error.into(), per_call_api_key))
		.context("Failed to parse models list response")?;

	Ok(list
		.data
		.into_iter()
		.map(|m| CachedModel {
			// Gemini API returns ids as "models/gemini-..." — strip the prefix
			id: m.id.trim_start_matches("models/").to_string(),
			input_token_limit: m.input_token_limit,
		})
		.collect())
}

/// Check if a model exists in the cached model list (case-insensitive)
pub(super) fn is_model_cached(cache: &OnceCell<Vec<CachedModel>>, model: &str) -> Option<bool> {
	let models = cache.get()?;
	let normalized = normalize_model_name(model);
	Some(models.iter().any(|m| normalize_model_name(&m.id) == normalized))
}

/// Get cached input token limit for a model
pub(super) fn get_cached_input_limit(cache: &OnceCell<Vec<CachedModel>>, model: &str) -> Option<usize> {
	let models = cache.get()?;
	let normalized = normalize_model_name(model);
	models
		.iter()
		.find(|m| normalize_model_name(&m.id) == normalized)
		.and_then(|m| m.input_token_limit)
}

/// Fallback input-token limits for Gemini models (shared with the google-studio provider)
pub(super) fn gemini_max_input_tokens(model: &str) -> usize {
	let normalized = normalize_model_name(model);
	// Image-generation models have smaller windows than the text models whose
	// names they extend (model pages, verified Nov 26, 2026).
	// The image ids priced in this change take their input token limits from
	// Google's model pages (https://aistudio.google.com/docs/models/<id>, which
	// ai.google.dev/gemini-api/docs/models/<id> redirects to), read Dec 9, 2026:
	// gemini-3-pro-image 65,536 (also its -preview id), gemini-3.1-flash-image
	// 131,072, gemini-3.1-flash-lite-image 65,536, gemini-nano-banana-3 131,072.
	if normalized.contains("gemini-2.5-flash-image") {
		32_768
	} else if normalized.contains("gemini-nano-banana-2.1") {
		131_072
	} else if normalized.contains("gemini-3-pro-image") {
		65_536
	} else if normalized.contains("gemini-3.1-flash-image") {
		131_072
	} else if normalized.contains("gemini-3.1-flash-lite-image") {
		65_536
	} else if normalized.contains("gemini-nano-banana-3") {
		131_072
	} else if is_gemini_4_generation(&normalized) || normalized.contains("gemini-3") || normalized.contains("gemini-2")
	{
		1_048_576 // Gemini 2.x/3.x/4.x has ~1M context
	} else if normalized.contains("gemini-1.5") {
		1_000_000 // Gemini 1.5 has 1M context
	} else if normalized.contains("gemini-1.0") || normalized.contains("bison-32k") {
		32_768
	} else if normalized.contains("bison") {
		8_192
	} else {
		32_768 // Conservative default
	}
}

// --- Auth ---

#[derive(Debug, Deserialize)]
struct GoogleServiceAccount {
	project_id: Option<String>,
	client_email: String,
	private_key: String,
	private_key_id: String,
}

#[derive(Serialize)]
struct JwtClaims {
	iss: String,
	sub: String,
	aud: String,
	scope: String,
	iat: u64,
	exp: u64,
}

#[derive(Deserialize)]
struct TokenResponse {
	access_token: String,
}

/// Resolve the path to the Google service account credentials file
fn resolve_credentials_file(settings: &Settings) -> Result<String> {
	// Try GOOGLE_VERTEX_CREDENTIAL_FILE first (our preferred env var)
	if let Ok(path) = settings.var(GOOGLE_VERTEX_CREDENTIAL_FILE_ENV) {
		let path = path.trim().to_string();
		if !path.is_empty() {
			return Ok(path);
		}
	}

	// Fall back to standard GOOGLE_APPLICATION_CREDENTIALS
	if let Ok(path) = settings.var(GOOGLE_APPLICATION_CREDENTIALS_ENV) {
		let path = path.trim().to_string();
		if !path.is_empty() {
			return Ok(path);
		}
	}

	Err(anyhow::anyhow!(
		"Google service account credentials file not found. Set {} (preferred) or {}. \
        Download a service account JSON key from Google Cloud Console → IAM & Admin → Service Accounts.",
		GOOGLE_VERTEX_CREDENTIAL_FILE_ENV,
		GOOGLE_APPLICATION_CREDENTIALS_ENV
	))
}

/// The service account this provider signs requests with.
fn load_service_account(settings: &Settings) -> Result<GoogleServiceAccount> {
	let json = match settings.non_blank(GOOGLE_VERTEX_CREDENTIALS_ENV) {
		Ok(json) => json,
		Err(_) => {
			let path = resolve_credentials_file(settings)?;
			std::fs::read_to_string(&path).with_context(|| format!("Failed to read service account file '{path}'"))?
		}
	};
	serde_json::from_str(&json).context("Failed to parse service account JSON")
}

/// Whether the text is a service account key that can sign a token request. The
/// project it names becomes part of the endpoint's path.
pub(crate) fn is_service_account(json: &str) -> bool {
	serde_json::from_str::<GoogleServiceAccount>(json).is_ok_and(|account| {
		EncodingKey::from_rsa_pem(account.private_key.as_bytes()).is_ok()
			&& account.project_id.is_some_and(|project| {
				!project.is_empty()
					&& project
						.bytes()
						.all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"-.:".contains(&byte))
			})
	})
}

pub(crate) fn service_account_email(json: &str) -> Option<String> {
	serde_json::from_str::<GoogleServiceAccount>(json)
		.ok()
		.map(|account| account.client_email)
}

/// The private key line by line: a quoted copy may break them differently.
pub(crate) fn service_account_secrets(json: &str) -> Vec<String> {
	serde_json::from_str::<GoogleServiceAccount>(json).map_or_else(
		|_| Vec::new(),
		|account| {
			account
				.private_key
				.lines()
				.filter(|line| !line.is_empty() && !line.starts_with("-----"))
				.map(str::to_owned)
				.collect()
		},
	)
}

/// Generate an access token for the service account using JWT authentication
async fn generate_access_token(creds: GoogleServiceAccount) -> Result<String> {
	let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
	let claims = JwtClaims {
		iss: creds.client_email.clone(),
		sub: creds.client_email,
		aud: "https://oauth2.googleapis.com/token".to_string(),
		scope: "https://www.googleapis.com/auth/cloud-platform".to_string(),
		iat: now,
		exp: now + 3600,
	};

	let mut header = Header::new(Algorithm::RS256);
	header.kid = Some(creds.private_key_id);
	let key = EncodingKey::from_rsa_pem(creds.private_key.as_bytes())
		.context("Failed to parse RSA private key from service account")?;
	let jwt = jsonwebtoken::encode(&header, &claims, &key).context("Failed to sign JWT")?;

	// Exchange JWT for OAuth2 access token using octolib's shared HTTP client
	let body = format!(
		"grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer&assertion={}",
		jwt
	);
	let response = super::shared::http_client()
		.post("https://oauth2.googleapis.com/token")
		.header("Content-Type", "application/x-www-form-urlencoded")
		.body(body)
		.send()
		.await
		.context("Failed to send token request to Google OAuth2 endpoint")?;
	let status = response.status();
	let body = response
		.text()
		.await
		.context("Failed to read token response from Google OAuth2 endpoint")?;
	read_token_response(status, &body)
}

fn read_token_response(status: reqwest::StatusCode, body: &str) -> Result<String> {
	if !status.is_success() {
		// Google answers 400 to a key that was deleted or whose account is disabled.
		let status = if body.contains("invalid_grant") {
			reqwest::StatusCode::UNAUTHORIZED
		} else {
			status
		};
		anyhow::bail!("Google OAuth2 API error {}: {}", status.as_u16(), body);
	}
	let token: TokenResponse =
		serde_json::from_str(body).context("Failed to parse token response from Google OAuth2 endpoint")?;
	Ok(token.access_token)
}

/// The project a setting names, or the service account's own
fn resolve_vertex_project_id(settings: &Settings, account: &GoogleServiceAccount) -> Result<String> {
	if let Ok(project) = settings.var(GOOGLE_VERTEX_PROJECT_ID_ENV) {
		let project = project.trim().to_string();
		if !project.is_empty() {
			return Ok(project);
		}
	}

	if let Some(project) = &account.project_id {
		let project = project.trim().to_string();
		if !project.is_empty() {
			return Ok(project);
		}
	}

	Err(anyhow::anyhow!(
		"Google Cloud project ID not found. Set {} or use a service account key with a 'project_id' field.",
		GOOGLE_VERTEX_PROJECT_ID_ENV
	))
}

#[async_trait::async_trait]
impl AiProvider for GoogleVertexProvider {
	fn name(&self) -> &str {
		"google-vertex"
	}

	fn supports_model(&self, model: &str) -> bool {
		if model.is_empty() {
			return false;
		}
		// Use cached model list if available (populated on first chat_completion)
		is_model_cached(&MODELS_CACHE, model).unwrap_or(true)
	}

	fn get_api_key(&self) -> Result<String> {
		// For Google Vertex AI, we just validate that a service account is configured
		// The actual token generation happens in chat_completion (async)
		if self.settings.non_blank(GOOGLE_VERTEX_CREDENTIALS_ENV).is_err() {
			resolve_credentials_file(&self.settings)?;
		}
		Ok(String::new()) // Return empty string as placeholder
	}

	fn supports_caching(&self, model: &str) -> bool {
		let normalized = normalize_model_name(model);
		is_gemini_4_generation(&normalized) || normalized.contains("gemini-3") || normalized.contains("gemini-2.5")
	}

	fn supports_vision(&self, model: &str) -> bool {
		// Google Vertex AI vision (case-insensitive)
		normalize_model_name(model).contains("gemini")
	}

	fn supports_structured_output(&self, _model: &str) -> bool {
		true
	}

	fn enforces_response_schema(&self, _model: &str) -> bool {
		true
	}

	fn get_model_pricing(&self, model: &str) -> Option<ModelPricing> {
		pricing_at(model, SystemTime::now())
	}

	fn get_max_input_tokens(&self, model: &str) -> usize {
		// Prefer cached value from API if available
		if let Some(limit) = get_cached_input_limit(&MODELS_CACHE, model) {
			return limit;
		}
		gemini_max_input_tokens(model)
	}

	async fn chat_completion(&self, params: ChatCompletionParams) -> Result<ProviderResponse> {
		crate::llm::providers::shared::reject_api_key(self.name(), &params)?;
		// Generate access token from service account
		let account = load_service_account(&self.settings)?;
		let project = resolve_vertex_project_id(&self.settings, &account);
		let api_key = generate_access_token(account).await?;

		let api_url = if let Ok(url) = self.settings.non_blank(GOOGLE_VERTEX_API_URL_ENV) {
			url
		} else {
			let project = project?;
			let location = self
				.settings
				.var(GOOGLE_VERTEX_LOCATION_ENV)
				.ok()
				.map(|s| s.trim().to_string())
				.filter(|s| !s.is_empty())
				.unwrap_or_else(|| default_vertex_location(&params.model).to_string());
			default_vertex_api_url(&project, &location)
		};

		// Lazy-load available models on first call (errors silently ignored; retries next call)
		let token = api_key.clone();
		let url = api_url.clone();
		let _ = MODELS_CACHE
			.get_or_try_init(|| async move { fetch_available_models(&token, &url, None).await })
			.await;

		let model = params.model.clone();
		let mut response = chat_completion(
			OpenAiCompatConfig {
				provider_name: "google-vertex",
				usage_fallback_cost: None,
				use_response_cost: true,
				enforces_response_schema: true,
				supports_required_tool_choice: false,
				supports_parallel_tool_calls: true,
				cache_marker: None,
			},
			api_key,
			api_url,
			params,
		)
		.await?;

		if let Some(usage) = &mut response.exchange.usage {
			if usage.cost.is_none() {
				usage.cost = calculate_usage_cost(
					&model,
					usage.input_tokens,
					usage.cache_write_tokens,
					usage.cache_read_tokens,
					usage.billable_output_tokens(),
				);
			}
		}
		Ok(response)
	}
}

#[cfg(test)]
#[path = "google_vertex_tests.rs"]
mod tests;
