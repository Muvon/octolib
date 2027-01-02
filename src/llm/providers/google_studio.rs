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

//! Google AI Studio (Gemini API) provider implementation.
//!
//! The API-key sibling of the google-vertex provider: same models, same list
//! prices, but authenticated with a plain AI Studio key instead of a service
//! account — via Google's OpenAI-compatible endpoint:
//! `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`
//!
//! Configuration:
//! - `GOOGLE_STUDIO_API_KEY`: Required API key (aistudio.google.com/apikey)
//! - `GOOGLE_STUDIO_API_URL`: Optional endpoint override
//!
//! Model discovery: Available models are lazy-loaded from the Gemini API on first
//! chat_completion() call. The list is cached for the lifetime of the process.

use crate::errors::{api_error, config_error};
use crate::llm::providers::google_vertex::{
	calculate_usage_cost, fetch_available_models, gemini_max_input_tokens, get_cached_input_limit, is_model_cached,
	pricing_at, CachedModel,
};
use crate::llm::providers::openai_compat::{chat_completion, OpenAiCompatConfig};
use crate::llm::settings::Settings;
use crate::llm::traits::AiProvider;
use crate::llm::types::{ChatCompletionParams, ProviderResponse};
use crate::llm::utils::{gemini_paid_cache_writes_started, is_gemini_4_generation, normalize_model_name, GeminiApi};
use anyhow::Result;
use serde::Deserialize;
use tokio::sync::OnceCell;

/// Google AI Studio provider
#[derive(Debug, Clone, Default)]
pub struct GoogleStudioProvider {
	settings: Settings,
}

impl GoogleStudioProvider {
	pub fn new() -> Self {
		Self::with_settings(Settings::default())
	}

	pub(crate) fn with_settings(settings: Settings) -> Self {
		Self { settings }
	}
}

pub(crate) const GOOGLE_STUDIO_API_KEY_ENV: &str = "GOOGLE_STUDIO_API_KEY";
const GOOGLE_STUDIO_API_URL_ENV: &str = "GOOGLE_STUDIO_API_URL";
const GOOGLE_STUDIO_API_URL: &str = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions";

/// Process-wide cache of available models, populated on first chat_completion()
static MODELS_CACHE: OnceCell<Vec<CachedModel>> = OnceCell::const_new();

// Implicit cache lifetimes. The docs give none, only "send requests with similar
// prefix in a short amount of time" (<https://ai.google.dev/gemini-api/docs/caching>).
// Measured 2026-11-07 on the OpenAI-compatible endpoint: unique ~8.9k-token prompts
// re-sent once after an idle delay, two samples per delay. gemini-4-argon,
// gemini-3.8-flash and gemini-3.6-flash hit on every sample up to 5m (one read timeout
// at 3m excluded); at 7m only one gemini-3.8-flash sample hit, and from 15m every sample
// missed. gemini-3.1-pro-preview missed one sample at 1m and every sample from 5m, so it
// has no lifetime it is known to survive.
// Measured 2026-11-17 the same way with ~8k-token prompts: gemini-4-carbon hit on both
// samples at 1m and missed both at 3m and 5m; gemini-4-hydrogen hit on both at 1m and 5m,
// on one of two at 3m and 7m, and missed from 10m. Carbon's cache is too short to keep
// alive and Hydrogen's hits depend on routing, so neither has a known lifetime.
// Do not advertise standalone Argon's 5m floor: the Gemini API redirects that ID
// to Carbon from 2026-12-15, and discovery need not identify the serving model.
const MEASURED_CACHE_MODELS: &[&str] = &["gemini-3.8-flash", "gemini-3.6-flash"];
const MEASURED_CACHE_LIFETIME: std::time::Duration = std::time::Duration::from_secs(5 * 60);

// From January 12, 2027 Google keeps a written Gemini 4 prefix readable for "a
// default minimum window (TTL) of 5 minutes", and a read restarts it ("as the
// cache lifetime refreshes"):
// <https://ai.google.dev/gemini-api/docs/caching#gemini-4-caching-pricing-changes>,
// read Jan 2, 2027. This is Google's stated floor, not a measurement: it cannot
// be probed before that date, and the measurements above hold until then.
const GEMINI_4_MINIMUM_CACHE_LIFETIME: std::time::Duration = std::time::Duration::from_secs(5 * 60);

/// How long a prompt cache written for `model` at `time` is known to survive unused.
fn cache_lifetime_at(model: &str, time: std::time::SystemTime) -> Option<std::time::Duration> {
	let normalized = normalize_model_name(model);
	if is_gemini_4_generation(&normalized) && gemini_paid_cache_writes_started(time) {
		return Some(GEMINI_4_MINIMUM_CACHE_LIFETIME);
	}
	MEASURED_CACHE_MODELS
		.iter()
		.any(|measured| normalized.contains(measured))
		.then_some(MEASURED_CACHE_LIFETIME)
}

fn supports_discovered_model(cache: &OnceCell<Vec<CachedModel>>, model: &str) -> bool {
	if model.is_empty() {
		return false;
	}
	// Before discovery, accept any non-empty ID. Afterwards, Google may list
	// only the destination while still serving the old ID.
	is_model_cached(cache, model).unwrap_or(true)
		|| (model.eq_ignore_ascii_case("gemini-4-argon") && is_model_cached(cache, "gemini-4-carbon") == Some(true))
}

#[async_trait::async_trait]
impl AiProvider for GoogleStudioProvider {
	fn name(&self) -> &str {
		"google-studio"
	}

	fn supports_model(&self, model: &str) -> bool {
		supports_discovered_model(&MODELS_CACHE, model)
	}

	fn get_api_key(&self) -> Result<String> {
		match self.settings.var(GOOGLE_STUDIO_API_KEY_ENV) {
			Ok(key) if !key.trim().is_empty() => Ok(key),
			_ => Err(anyhow::anyhow!(
				"Google AI Studio API key not found in environment variable: {}. \
                Get an API key at https://aistudio.google.com/apikey",
				GOOGLE_STUDIO_API_KEY_ENV
			)),
		}
	}

	// Gemini 2.5+ caches implicitly; cached tokens come back in usage and bill
	// at the cache-read rate — same behavior as the Vertex lane.
	fn supports_caching(&self, model: &str) -> bool {
		let normalized = normalize_model_name(model);
		is_gemini_4_generation(&normalized) || normalized.contains("gemini-3") || normalized.contains("gemini-2.5")
	}

	/// See `MEASURED_CACHE_MODELS` and `GEMINI_4_MINIMUM_CACHE_LIFETIME` for the evidence.
	fn cache_lifetime(&self, model: &str, _use_long_cache: bool) -> Option<std::time::Duration> {
		cache_lifetime_at(model, std::time::SystemTime::now())
	}

	fn supports_vision(&self, model: &str) -> bool {
		normalize_model_name(model).contains("gemini")
	}

	fn supports_structured_output(&self, _model: &str) -> bool {
		true
	}

	fn enforces_response_schema(&self, _model: &str) -> bool {
		true
	}

	fn get_model_pricing(&self, model: &str) -> Option<crate::llm::types::ModelPricing> {
		pricing_at(GeminiApi::Studio, model, std::time::SystemTime::now())
	}

	fn get_max_input_tokens(&self, model: &str) -> usize {
		// Prefer cached value from API if available
		if let Some(limit) = get_cached_input_limit(&MODELS_CACHE, model) {
			return limit;
		}
		gemini_max_input_tokens(model)
	}

	async fn chat_completion(&self, params: ChatCompletionParams) -> Result<ProviderResponse> {
		let api_key = super::shared::resolve_api_key(self, &params)?;
		let api_url = self.settings.url(GOOGLE_STUDIO_API_URL_ENV, GOOGLE_STUDIO_API_URL);
		let model = params.model.clone();

		// Lazy-load available models on first call (errors silently ignored; retries next call)
		let key = api_key.clone();
		let per_call_api_key = params.api_key.clone();
		let url = api_url.clone();
		let _ = MODELS_CACHE
			.get_or_try_init(|| async move { fetch_available_models(&key, &url, per_call_api_key.as_ref()).await })
			.await;

		let mut response = chat_completion(
			OpenAiCompatConfig {
				provider_name: "google-studio",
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

		// Gemini's OpenAI-compat endpoint doesn't report cost — fill from the pricing table
		if let Some(ref mut usage) = response.exchange.usage {
			if usage.cost.is_none() {
				usage.cost = calculate_usage_cost(
					GeminiApi::Studio,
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

	async fn count_input_tokens(&self, model: &str, text: &str) -> Result<u64> {
		let chat_api_url = self.settings.url(GOOGLE_STUDIO_API_URL_ENV, GOOGLE_STUDIO_API_URL);
		let request = super::shared::http_client()
			.post(native_count_tokens_url(&chat_api_url, model)?)
			.header("Content-Type", "application/json")
			.header("x-goog-api-key", super::shared::sensitive_header(&self.get_api_key()?)?)
			.json(&serde_json::json!({"contents": [{"parts": [{"text": text}]}]}));
		let response = super::shared::send_and_read(request, Some(super::shared::COUNT_TOKENS_TIMEOUT), None).await?;
		if !response.status.is_success() {
			return Err(api_error(self.name(), response.status.as_u16(), &response.body).into());
		}
		Ok(serde_json::from_str::<TokenCount>(&response.body)?.total_tokens)
	}
}

/// The reply of Gemini's `countTokens`.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TokenCount {
	total_tokens: u64,
}

/// Counting lives on Gemini's native API, beside the OpenAI-compatible endpoint
/// chat uses: both hang off the same host and `/v1beta` root.
fn native_count_tokens_url(chat_api_url: &str, model: &str) -> Result<String> {
	let Some((host, _)) = chat_api_url.split_once("/v1beta") else {
		return Err(config_error(&format!(
			"cannot derive the Gemini countTokens URL from {GOOGLE_STUDIO_API_URL_ENV}={chat_api_url}: it has no /v1beta segment"
		))
		.into());
	};
	Ok(format!("{host}/v1beta/models/{model}:countTokens"))
}

#[cfg(test)]
#[path = "google_studio_tests.rs"]
mod tests;
