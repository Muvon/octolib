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

use super::*;

/// Dec 23, 2026: a fixed day before the introductory rates end, so the pinned
/// numbers do not depend on when the tests run.
fn during_intro_pricing() -> SystemTime {
	UNIX_EPOCH + std::time::Duration::from_secs(1_798_000_000)
}

#[test]
fn test_supports_model_before_cache() {
	let provider = GoogleVertexProvider::new();

	// Before cache is populated, accept any non-empty model
	assert!(provider.supports_model("gemini-1.5-pro"));
	assert!(provider.supports_model("gemini-3.6-flash"));
	assert!(provider.supports_model("anything-goes"));
	assert!(!provider.supports_model(""));
}

#[test]
fn introductory_rates_double_on_january_1_2027() {
	// 2026-12-31 23:59:59 UTC and the second after it.
	let last_second = UNIX_EPOCH + std::time::Duration::from_secs(1_798_761_599);
	let cutoff = UNIX_EPOCH + std::time::Duration::from_secs(1_798_761_600);
	for (model, input, output, cache_read) in [
		("gemini-3.8-flash", 0.75, 3.75, 0.075),
		("gemini-3.7-flash", 0.75, 3.75, 0.075),
		("gemini-3.6-flash", 0.75, 3.75, 0.075),
		("gemini-robotics-er-2-preview", 1.00, 5.00, 0.10),
	] {
		for (time, factor) in [(last_second, 1.0), (cutoff, 2.0)] {
			let p = pricing_at(GeminiApi::Vertex, model, time).unwrap();
			assert_eq!(p.input_price_per_1m, input * factor, "{model}");
			assert_eq!(p.output_price_per_1m, output * factor, "{model}");
			assert_eq!(p.cache_write_price_per_1m, input * factor, "{model}");
			assert_eq!(p.cache_read_price_per_1m, cache_read * factor, "{model}");
		}
	}
	// No introductory rate on these.
	for (model, input) in [("gemini-3.8-flash-cyber", 1.50), ("gemini-4-helium", 1.50)] {
		assert_eq!(
			pricing_at(GeminiApi::Vertex, model, last_second)
				.unwrap()
				.input_price_per_1m,
			input
		);
		assert_eq!(
			pricing_at(GeminiApi::Vertex, model, cutoff).unwrap().input_price_per_1m,
			input
		);
	}
}

/// Vertex bills cache writes at 1.25x input from Jan 12, 2027 on Neon, Hydrogen
/// and Helium, and lists no write rate for Carbon and Argon (pricing page, read
/// Jan 2, 2027).
#[test]
fn gemini_4_cache_writes_cost_more_from_january_12_2027() {
	// 2027-01-11 23:59:59 UTC and the second after it.
	let last_free_second = UNIX_EPOCH + std::time::Duration::from_secs(1_799_711_999);
	let start = UNIX_EPOCH + std::time::Duration::from_secs(1_799_712_000);
	for (model, input, write_from_start) in [
		("gemini-4-neon", 3.00, 3.75),
		("gemini-4-hydrogen", 1.50, 1.875),
		("gemini-helium", 1.50, 1.875),
		("gemini-4-helium", 1.50, 1.875),
		("gemini-4-carbon", 4.00, 4.00),
		("gemini-4-argon", 4.00, 4.00),
		("gemini-3.8-flash", 1.50, 1.50),
	] {
		let before = pricing_at(GeminiApi::Vertex, model, last_free_second).unwrap();
		let after = pricing_at(GeminiApi::Vertex, model, start).unwrap();
		assert_eq!(before.cache_write_price_per_1m, input, "{model}");
		assert_eq!(after.cache_write_price_per_1m, write_from_start, "{model}");
		// Nothing else moves.
		assert_eq!(after.input_price_per_1m, before.input_price_per_1m, "{model}");
		assert_eq!(after.output_price_per_1m, before.output_price_per_1m, "{model}");
		assert_eq!(after.cache_read_price_per_1m, before.cache_read_price_per_1m, "{model}");
	}

	// 1M tokens written on Neon cost $3.75 from the start.
	let neon = pricing_at(GeminiApi::Vertex, "gemini-4-neon", start).unwrap();
	assert!((neon.calculate_cost(0, 1_000_000, 0, 0) - 3.75).abs() < 1e-9);
}

#[test]
fn test_supports_caching() {
	let provider = GoogleVertexProvider::new();
	assert!(provider.supports_caching("gemini-3-flash"));
	assert!(provider.supports_caching("gemini-2.5-flash"));
	assert!(!provider.supports_caching("gemini-1.5-pro"));
}

#[test]
fn test_model_pricing() {
	let provider = GoogleVertexProvider::new();

	// Standard rate from Dec 1, 2026
	let p = provider.get_model_pricing("gemini-4-argon").unwrap();
	assert_eq!(p.input_price_per_1m, 4.00);
	assert_eq!(p.output_price_per_1m, 20.00);
	assert_eq!(p.cache_read_price_per_1m, 0.20);

	// Carbon shares Argon's rate; Hydrogen has its own flat rate.
	let p = provider.get_model_pricing("gemini-4-carbon").unwrap();
	assert_eq!(p.input_price_per_1m, 4.00);
	assert_eq!(p.output_price_per_1m, 20.00);
	assert_eq!(p.cache_read_price_per_1m, 0.20);

	let p = provider.get_model_pricing("gemini-4-hydrogen").unwrap();
	assert_eq!(p.input_price_per_1m, 1.50);
	assert_eq!(p.output_price_per_1m, 7.50);
	assert_eq!(p.cache_read_price_per_1m, 0.075);

	// Helium's id has no "gemini-4" in it; it bills at Hydrogen's rates.
	let p = provider.get_model_pricing("gemini-helium").unwrap();
	assert_eq!(p.input_price_per_1m, 1.50);
	assert_eq!(p.output_price_per_1m, 7.50);
	assert_eq!(p.cache_read_price_per_1m, 0.075);
	// The write rate rises on Jan 12, 2027, so it is pinned on a fixed day.
	let dated = pricing_at(GeminiApi::Vertex, "gemini-helium", during_intro_pricing()).unwrap();
	assert_eq!(dated.cache_write_price_per_1m, 1.50);
	assert!(provider.supports_caching("gemini-helium"));

	// Helium's second id.
	let p = provider.get_model_pricing("gemini-4-helium").unwrap();
	assert_eq!(p.input_price_per_1m, 1.50);
	assert_eq!(p.output_price_per_1m, 7.50);
	assert_eq!(p.cache_read_price_per_1m, 0.075);

	// Flat rate, no time limit
	let p = provider.get_model_pricing("gemini-4-neon").unwrap();
	assert_eq!(p.input_price_per_1m, 3.00);
	assert_eq!(p.output_price_per_1m, 15.00);
	assert_eq!(p.cache_read_price_per_1m, 0.15);

	let p = provider.get_model_pricing("gemini-3.1-pro").unwrap();
	assert_eq!(p.input_price_per_1m, 2.00);
	assert_eq!(p.output_price_per_1m, 12.00);

	// Google answers these with newer models, so they have no rate here.
	assert!(provider.get_model_pricing("gemini-3.5-flash").is_none());
	assert!(provider.get_model_pricing("gemini-2.5-pro").is_none());

	let p = pricing_at(GeminiApi::Vertex, "gemini-3.8-flash", during_intro_pricing()).unwrap();
	assert_eq!(p.input_price_per_1m, 0.75);
	assert_eq!(p.output_price_per_1m, 3.75);

	let p = pricing_at(GeminiApi::Vertex, "gemini-3.7-flash", during_intro_pricing()).unwrap();
	assert_eq!(p.input_price_per_1m, 0.75);
	assert_eq!(p.output_price_per_1m, 3.75);

	// Intro rate applies to 3.6 Flash too, through Dec 31, 2026
	let p = pricing_at(GeminiApi::Vertex, "gemini-3.6-flash", during_intro_pricing()).unwrap();
	assert_eq!(p.input_price_per_1m, 0.75);
	assert_eq!(p.output_price_per_1m, 3.75);

	let p = provider.get_model_pricing("gemini-2.5-flash").unwrap();
	assert_eq!(p.input_price_per_1m, 0.30);
	assert_eq!(p.output_price_per_1m, 2.50);

	// "-lite" variants must not be shadowed by their shorter prefixes
	let p = provider.get_model_pricing("gemini-3.1-flash-lite").unwrap();
	assert_eq!(p.input_price_per_1m, 0.25);
	assert_eq!(p.output_price_per_1m, 1.50);

	let p = provider.get_model_pricing("gemini-3.5-flash-lite").unwrap();
	assert_eq!(p.input_price_per_1m, 0.30);
	assert_eq!(p.output_price_per_1m, 2.50);

	let p = provider.get_model_pricing("gemini-3-flash").unwrap();
	assert_eq!(p.input_price_per_1m, 0.50);
	assert_eq!(p.output_price_per_1m, 3.00);

	let p = provider.get_model_pricing("gemini-omni-1.1-flash").unwrap();
	assert_eq!(p.input_price_per_1m, 1.50);
	assert_eq!(p.output_price_per_1m, 9.00);
	assert!(provider.get_model_pricing("gemini-omni-flash-preview").is_some());

	let p = pricing_at(
		GeminiApi::Vertex,
		"gemini-robotics-er-2-preview",
		during_intro_pricing(),
	)
	.unwrap();
	assert_eq!(p.input_price_per_1m, 1.00);
	assert_eq!(p.output_price_per_1m, 5.00);
	assert_eq!(p.cache_read_price_per_1m, 0.10);
	assert!(provider
		.get_model_pricing("gemini-robotics-er-2-streaming-preview")
		.is_some());

	// Removed from the live pricing page; must not fall through to a neighbouring row
	assert!(provider.get_model_pricing("gemini-3.1-flash").is_none());
	assert!(provider.get_model_pricing("gemini-3-pro").is_none());
	assert!(provider.get_model_pricing("gemini-3-pro-preview").is_none());
	assert!(provider.get_model_pricing("gemini-2.0-flash").is_none());

	// Unknown models return None (no fallback to zero)
	assert!(provider.get_model_pricing("gemma-3-27b").is_none());
}

#[test]
fn image_and_video_models_price_text_tokens_without_a_cache_rate() {
	let provider = GoogleVertexProvider::new();

	// Nano Banana 2.1: no context caching, so cache rates equal the input rate
	let p = provider.get_model_pricing("gemini-nano-banana-2.1").unwrap();
	assert_eq!(p.input_price_per_1m, 1.50);
	assert_eq!(p.output_price_per_1m, 7.50);
	assert_eq!(p.cache_read_price_per_1m, 1.50);
	assert!(!provider.supports_caching("gemini-nano-banana-2.1"));

	// Must resolve to its own row, not gemini-2.5-flash ($0.03 cache read)
	let p = provider.get_model_pricing("gemini-2.5-flash-image").unwrap();
	assert_eq!(p.input_price_per_1m, 0.30);
	assert_eq!(p.output_price_per_1m, 2.50);
	assert_eq!(p.cache_read_price_per_1m, 0.30);

	let p = provider.get_model_pricing("gemini-omni-1.2-flash").unwrap();
	assert_eq!(p.input_price_per_1m, 1.50);
	assert_eq!(p.output_price_per_1m, 9.00);
}

#[test]
fn test_max_input_tokens_fallback() {
	let provider = GoogleVertexProvider::new();
	assert_eq!(provider.get_max_input_tokens("gemini-4-argon"), 1_048_576);
	assert_eq!(provider.get_max_input_tokens("gemini-4-neon"), 1_048_576);
	assert_eq!(provider.get_max_input_tokens("gemini-helium"), 1_048_576);
	assert_eq!(provider.get_max_input_tokens("gemini-nano-banana-2.1"), 131_072);
	assert_eq!(provider.get_max_input_tokens("gemini-2.5-flash-image"), 32_768);
	assert_eq!(provider.get_max_input_tokens("gemini-3-flash"), 1_048_576);
	assert_eq!(provider.get_max_input_tokens("gemini-2.5-pro"), 1_048_576);
	assert_eq!(provider.get_max_input_tokens("gemini-1.5-pro"), 1_000_000);
	assert_eq!(provider.get_max_input_tokens("text-bison"), 8_192);
	assert_eq!(provider.get_max_input_tokens("gemini-3-pro-image"), 65_536);
	assert_eq!(provider.get_max_input_tokens("gemini-3-pro-image-preview"), 65_536);
	assert_eq!(provider.get_max_input_tokens("gemini-3.1-flash-image"), 131_072);
	assert_eq!(provider.get_max_input_tokens("gemini-3.1-flash-lite-image"), 65_536);
	assert_eq!(provider.get_max_input_tokens("gemini-nano-banana-3"), 131_072);
}

#[test]
fn gemini_4_defaults_to_a_supported_vertex_location() {
	assert_eq!(default_vertex_location("gemini-4-argon"), "global");
	assert_eq!(default_vertex_location("google/gemini-4-argon"), "global");
	assert_eq!(default_vertex_location("gemini-4-carbon"), "global");
	assert_eq!(default_vertex_location("gemini-4-hydrogen"), "global");
	assert_eq!(default_vertex_location("gemini-4-neon"), "global");
	assert_eq!(default_vertex_location("gemini-helium"), "global");
	assert_eq!(default_vertex_location("gemini-2.5-pro"), "us-central1");
	assert_eq!(
		default_vertex_api_url("project", "global"),
		"https://aiplatform.googleapis.com/v1/projects/project/locations/global/endpoints/openapi/chat/completions"
	);
	assert!(default_vertex_api_url("project", "eu").contains("/locations/eu/"));
}

#[test]
fn default_vertex_api_url_selects_host_by_location() {
	assert_eq!(
		default_vertex_api_url("project", "global"),
		"https://aiplatform.googleapis.com/v1/projects/project/locations/global/endpoints/openapi/chat/completions"
	);
	assert_eq!(
		default_vertex_api_url("project", "us-central1"),
		"https://us-central1-aiplatform.googleapis.com/v1/projects/project/locations/us-central1/endpoints/openapi/chat/completions"
	);
	assert_eq!(
		default_vertex_api_url("project", "europe-west4"),
		"https://europe-west4-aiplatform.googleapis.com/v1/projects/project/locations/europe-west4/endpoints/openapi/chat/completions"
	);
	assert_eq!(
		default_vertex_api_url("project", "us"),
		"https://aiplatform.us.rep.googleapis.com/v1/projects/project/locations/us/endpoints/openapi/chat/completions"
	);
	assert_eq!(
		default_vertex_api_url("project", "eu"),
		"https://aiplatform.eu.rep.googleapis.com/v1/projects/project/locations/eu/endpoints/openapi/chat/completions"
	);
	assert_eq!(
		default_vertex_api_url("project", "  us-central1  "),
		"https://us-central1-aiplatform.googleapis.com/v1/projects/project/locations/us-central1/endpoints/openapi/chat/completions"
	);
	assert_eq!(
		default_vertex_api_url("project", "US"),
		"https://aiplatform.us.rep.googleapis.com/v1/projects/project/locations/us/endpoints/openapi/chat/completions"
	);
	assert_eq!(
		default_vertex_api_url("project", "Europe-West4"),
		"https://europe-west4-aiplatform.googleapis.com/v1/projects/project/locations/europe-west4/endpoints/openapi/chat/completions"
	);
}

/// Rates from the AI Studio and Vertex pricing pages on Dec 9, 2026.
#[test]
fn december_2026_rows_are_priced_without_shadowing_existing_rows() {
	let provider = GoogleVertexProvider::new();

	// Vertex-only allowlisted id at the standard rates: the introductory
	// discount on gemini-3.8-flash does not apply to it.
	let p = provider.get_model_pricing("gemini-3.8-flash-cyber").unwrap();
	assert_eq!(p.input_price_per_1m, 1.50);
	assert_eq!(p.output_price_per_1m, 7.50);
	assert_eq!(p.cache_write_price_per_1m, 1.50);
	assert_eq!(p.cache_read_price_per_1m, 0.15);

	// Image-generation models: text-token rates only, no context caching, so
	// both cache rates equal the input rate.
	for (model, input, output) in [
		("gemini-3-pro-image", 2.00, 12.00),
		("gemini-3.1-flash-image", 0.50, 3.00),
		("gemini-nano-banana-3", 1.50, 7.50),
	] {
		let p = provider.get_model_pricing(model).unwrap();
		assert_eq!(p.input_price_per_1m, input, "{model}");
		assert_eq!(p.output_price_per_1m, output, "{model}");
		assert_eq!(p.cache_write_price_per_1m, input, "{model}");
		assert_eq!(p.cache_read_price_per_1m, input, "{model}");
	}

	// The rows the new entries sit next to keep their rates.
	for (model, input, output, cache_read) in [
		("gemini-3.8-flash", 0.75, 3.75, 0.075),
		("gemini-3.1-pro", 2.00, 12.00, 0.20),
		("gemini-3.1-flash-lite", 0.25, 1.50, 0.025),
		("gemini-3-flash", 0.50, 3.00, 0.05),
		("gemini-nano-banana-2.1", 1.50, 7.50, 1.50),
		("gemini-2.5-flash-image", 0.30, 2.50, 0.30),
		// Still priced as the flash-lite text row, as before.
		("gemini-3.1-flash-lite-image", 0.25, 1.50, 0.025),
	] {
		let p = pricing_at(GeminiApi::Vertex, model, during_intro_pricing()).unwrap();
		assert_eq!(p.input_price_per_1m, input, "{model}");
		assert_eq!(p.output_price_per_1m, output, "{model}");
		assert_eq!(p.cache_read_price_per_1m, cache_read, "{model}");
	}

	// Models removed from the live pricing page still resolve to nothing.
	assert!(provider.get_model_pricing("gemini-3-pro").is_none());
	assert!(provider.get_model_pricing("gemini-3.1-flash").is_none());
}
/// A file in the temp directory, removed when the guard drops.
struct TempFile(std::path::PathBuf);

impl TempFile {
	fn new(tag: &str, contents: &str) -> Self {
		let unique = std::time::SystemTime::now()
			.duration_since(std::time::UNIX_EPOCH)
			.unwrap()
			.as_nanos();
		let path = std::env::temp_dir().join(format!("octolib-{tag}-{}-{unique}.json", std::process::id()));
		std::fs::write(&path, contents).unwrap();
		Self(path)
	}

	fn path(&self) -> &str {
		self.0.to_str().unwrap()
	}
}

impl Drop for TempFile {
	fn drop(&mut self) {
		let _ = std::fs::remove_file(&self.0);
	}
}

const SERVICE_ACCOUNT: &str = r#"{"project_id":" from-file ","client_email":"svc@example.iam.gserviceaccount.com","private_key":"-----BEGIN PRIVATE KEY-----\nnot-a-key\n-----END PRIVATE KEY-----\n","private_key_id":"kid"}"#;

/// The model list is read from the models endpoint next to the chat URL, with
/// the caller's token, and the API's models/ prefix is stripped.
#[tokio::test]
async fn the_model_list_is_read_from_the_models_endpoint_next_to_the_chat_url() {
	use crate::test_support::mock_http::MockHttp;
	let list = serde_json::json!({
		"data": [
			{"id": "models/gemini-4-argon", "input_token_limit": 1_048_576},
			{"id": "gemini-2.5-pro"},
			{"id": "models/gemini-3-flash", "input_token_limit": null}
		]
	});
	let mock = MockHttp::start(vec![(200, list.to_string())]);
	let models = fetch_available_models("access-token", &mock.url, None).await.unwrap();
	assert_eq!(models.len(), 3);
	assert_eq!(models[0].id, "gemini-4-argon");
	assert_eq!(models[0].input_token_limit, Some(1_048_576));
	assert_eq!(models[1].id, "gemini-2.5-pro");
	assert_eq!(models[1].input_token_limit, None);

	let request = &mock.requests()[0];
	assert_eq!(request.path, "/v1/models");
	assert_eq!(request.header("authorization"), Some("Bearer access-token"));
}

/// A refused or unreadable model list is an error the caller can see, never
/// an empty list that would look like a catalog with no models.
#[tokio::test]
async fn a_refused_or_unreadable_model_list_is_an_error() {
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(403, "{\"error\":\"forbidden\"}".to_string())]);
	let error = fetch_available_models("access-token", &mock.url, None)
		.await
		.unwrap_err();
	assert!(error.to_string().contains("Google models API error 403"), "{error}");

	let mock = MockHttp::start(vec![(200, "not json".to_string())]);
	let error = fetch_available_models("access-token", &mock.url, None)
		.await
		.unwrap_err();
	assert!(
		error.to_string().contains("Failed to parse models list response"),
		"{error}"
	);
}

/// An empty cache answers nothing; a filled one answers membership and limits
/// by normalized id.
#[test]
fn a_cached_model_list_answers_membership_and_limits() {
	let cache: OnceCell<Vec<CachedModel>> = OnceCell::const_new();
	assert_eq!(is_model_cached(&cache, "gemini-4-argon"), None);
	assert_eq!(get_cached_input_limit(&cache, "gemini-4-argon"), None);

	cache
		.set(vec![
			CachedModel {
				id: "gemini-4-argon".to_owned(),
				input_token_limit: Some(1_048_576),
			},
			CachedModel {
				id: "gemini-2.5-pro".to_owned(),
				input_token_limit: None,
			},
		])
		.unwrap();
	assert_eq!(is_model_cached(&cache, "Gemini-4-Argon"), Some(true));
	assert_eq!(is_model_cached(&cache, "gemini-4-neon"), Some(false));
	assert_eq!(get_cached_input_limit(&cache, "Gemini-4-Argon"), Some(1_048_576));
	// A listed model without a limit and an unlisted one both answer nothing.
	assert_eq!(get_cached_input_limit(&cache, "gemini-2.5-pro"), None);
	assert_eq!(get_cached_input_limit(&cache, "gemini-4-neon"), None);
}

/// The fallback windows cover the older families and end in a conservative
/// default for anything that is not a Gemini model.
#[test]
fn fallback_context_windows_cover_the_older_families() {
	assert_eq!(gemini_max_input_tokens("gemini-1.5-flash"), 1_000_000);
	assert_eq!(gemini_max_input_tokens("gemini-1.0-pro"), 32_768);
	assert_eq!(gemini_max_input_tokens("text-bison-32k"), 32_768);
	assert_eq!(gemini_max_input_tokens("text-bison"), 8_192);
	assert_eq!(gemini_max_input_tokens("gemma-3-27b"), 32_768);
}

/// The credentials file comes from the preferred variable, then the standard
/// one; a blank value falls through, and neither set is a named error.
#[test]
#[serial_test::serial]
fn the_credentials_file_comes_from_the_preferred_variable_then_the_standard_one() {
	use crate::test_support::env::EnvGuard;

	let _none = EnvGuard::new()
		.remove(GOOGLE_VERTEX_CREDENTIAL_FILE_ENV)
		.remove(GOOGLE_APPLICATION_CREDENTIALS_ENV);
	let error = resolve_credentials_file(&Settings::default()).unwrap_err();
	assert!(error.to_string().contains(GOOGLE_VERTEX_CREDENTIAL_FILE_ENV), "{error}");
	assert!(
		error.to_string().contains(GOOGLE_APPLICATION_CREDENTIALS_ENV),
		"{error}"
	);

	let _standard = EnvGuard::new().set(GOOGLE_APPLICATION_CREDENTIALS_ENV, " /standard.json ");
	assert_eq!(
		resolve_credentials_file(&Settings::default()).unwrap(),
		"/standard.json"
	);

	let _preferred = EnvGuard::new().set(GOOGLE_VERTEX_CREDENTIAL_FILE_ENV, "  /preferred.json  ");
	assert_eq!(
		resolve_credentials_file(&Settings::default()).unwrap(),
		"/preferred.json"
	);

	let _blank = EnvGuard::new().set(GOOGLE_VERTEX_CREDENTIAL_FILE_ENV, "   ");
	assert_eq!(
		resolve_credentials_file(&Settings::default()).unwrap(),
		"/standard.json"
	);
}

/// The project comes from the variable when set, otherwise from the service
/// account file; a file without one, and a file that is not one, are named errors.
#[test]
#[serial_test::serial]
fn the_project_id_comes_from_the_variable_then_the_service_account_file() {
	use crate::test_support::env::EnvGuard;

	let settings = Settings::default();
	let account = |json: &str| serde_json::from_str::<GoogleServiceAccount>(json).unwrap();
	let _from_file = EnvGuard::new().remove(GOOGLE_VERTEX_PROJECT_ID_ENV);
	assert_eq!(
		resolve_vertex_project_id(&settings, &account(SERVICE_ACCOUNT)).unwrap(),
		"from-file"
	);

	let _from_env = EnvGuard::new().set(GOOGLE_VERTEX_PROJECT_ID_ENV, " from-env ");
	assert_eq!(
		resolve_vertex_project_id(&settings, &account(SERVICE_ACCOUNT)).unwrap(),
		"from-env"
	);

	let _none = EnvGuard::new().remove(GOOGLE_VERTEX_PROJECT_ID_ENV);
	let without_project =
		account(r#"{"client_email":"svc@example.iam.gserviceaccount.com","private_key":"x","private_key_id":"kid"}"#);
	let error = resolve_vertex_project_id(&settings, &without_project).unwrap_err();
	assert!(error.to_string().contains("project ID not found"), "{error}");
}

/// A service account that cannot be read, parsed or signed with is reported
/// before any token request leaves the process.
#[tokio::test]
#[serial_test::serial]
async fn a_service_account_that_cannot_sign_is_reported_before_any_token_request() {
	use crate::test_support::env::EnvGuard;

	let load = |path: &str| {
		let _file = EnvGuard::new()
			.remove(GOOGLE_VERTEX_CREDENTIALS_ENV)
			.set(GOOGLE_VERTEX_CREDENTIAL_FILE_ENV, path);
		load_service_account(&Settings::default())
	};
	let missing = std::env::temp_dir().join(format!("octolib-vertex-missing-{}.json", std::process::id()));
	let error = load(missing.to_str().unwrap()).unwrap_err();
	assert!(
		error.to_string().contains("Failed to read service account file"),
		"{error}"
	);

	let broken = TempFile::new("vertex-token-broken", "not json");
	let error = load(broken.path()).unwrap_err();
	assert!(
		error.to_string().contains("Failed to parse service account JSON"),
		"{error}"
	);

	let unsigned = TempFile::new("vertex-token-unsigned", SERVICE_ACCOUNT);
	let error = generate_access_token(load(unsigned.path()).unwrap()).await.unwrap_err();
	assert!(
		error
			.to_string()
			.contains("Failed to parse RSA private key from service account"),
		"{error}"
	);
	assert!(!is_service_account(SERVICE_ACCOUNT), "its key cannot sign");
}

/// What the provider says about itself, and that a configured credentials
/// file is all it needs to report a usable key.
#[test]
#[serial_test::serial]
fn the_provider_states_its_contract() {
	use crate::test_support::env::EnvGuard;
	let provider = GoogleVertexProvider::new();

	assert_eq!(provider.name(), "google-vertex");
	assert!(provider.supports_vision("gemini-4-argon"));
	assert!(!provider.supports_vision("text-bison"));
	assert!(provider.supports_structured_output("anything"));
	assert!(provider.enforces_response_schema("anything"));

	let _none = EnvGuard::new()
		.remove(GOOGLE_VERTEX_CREDENTIAL_FILE_ENV)
		.remove(GOOGLE_APPLICATION_CREDENTIALS_ENV);
	let error = provider.get_api_key().unwrap_err();
	assert!(error.to_string().contains("credentials file not found"), "{error}");

	// The file itself is read later, when a token is minted.
	let _present = EnvGuard::new().set(GOOGLE_VERTEX_CREDENTIAL_FILE_ENV, "/tmp/does-not-need-to-exist.json");
	assert_eq!(provider.get_api_key().unwrap(), "");
}

/// A per-call key is refused, and a call without credentials fails on the
/// missing file: neither reaches Google's token endpoint.
#[tokio::test]
#[serial_test::serial]
async fn a_per_call_key_is_refused_and_a_missing_credentials_file_fails_before_any_request() {
	use crate::llm::types::Message;
	use crate::test_support::env::EnvGuard;
	let provider = GoogleVertexProvider::new();

	let with_key =
		ChatCompletionParams::new(&[Message::user("hi")], "gemini-4-argon", 10).with_api_key("sk-test".to_owned());
	let error = provider.chat_completion(with_key).await.unwrap_err();
	assert!(error.to_string().contains("per-call API key"), "{error}");

	let _none = EnvGuard::new()
		.remove(GOOGLE_VERTEX_CREDENTIAL_FILE_ENV)
		.remove(GOOGLE_APPLICATION_CREDENTIALS_ENV);
	let params = ChatCompletionParams::new(&[Message::user("hi")], "gemini-4-argon", 10);
	let error = provider.chat_completion(params).await.unwrap_err();
	assert!(error.to_string().contains("credentials file not found"), "{error}");
}

#[test]
fn a_refused_service_account_key_is_an_authorization_failure() {
	use reqwest::StatusCode;
	let read = |status, body| read_token_response(status, body).map_err(|error| error.to_string());
	assert_eq!(
		read(StatusCode::OK, r#"{"access_token":"token"}"#),
		Ok("token".to_string())
	);
	let refused = r#"{"error":"invalid_grant","error_description":"Invalid JWT Signature."}"#;
	assert!(read(StatusCode::BAD_REQUEST, refused)
		.unwrap_err()
		.starts_with("Google OAuth2 API error 401: "));
	assert!(read(StatusCode::SERVICE_UNAVAILABLE, "")
		.unwrap_err()
		.starts_with("Google OAuth2 API error 503: "));
	assert!(read(StatusCode::OK, "{}").is_err());
}
