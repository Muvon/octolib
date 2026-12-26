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
use std::env;

#[test]
fn cache_lifetime_is_known_only_on_measured_models() {
	let provider = GoogleStudioProvider::new();
	let five_minutes = Some(std::time::Duration::from_secs(300));
	assert_eq!(provider.cache_lifetime("gemini-4-argon", false), None);
	assert_eq!(provider.cache_lifetime("gemini-3.8-flash", true), five_minutes);
	assert_eq!(provider.cache_lifetime("gemini-3.6-flash", false), five_minutes);
	assert_eq!(provider.cache_lifetime("gemini-3.1-pro-preview", false), None);
	// Measured without a lifetime they are known to survive.
	assert_eq!(provider.cache_lifetime("gemini-4-carbon", false), None);
	assert_eq!(provider.cache_lifetime("gemini-4-hydrogen", false), None);
	assert_eq!(provider.cache_lifetime("gemini-2.5-flash", false), None);
}
#[test]
#[serial_test::serial]
fn test_per_call_key_authenticates_without_environment_key() {
	let provider = GoogleStudioProvider::new();
	let params = ChatCompletionParams::new(&[], "gemini-2.5-flash", 10).with_api_key("private-request-key".to_owned());
	let original = env::var_os(GOOGLE_STUDIO_API_KEY_ENV);
	env::remove_var(GOOGLE_STUDIO_API_KEY_ENV);
	assert!(provider.get_api_key().is_err());
	let api_key = super::super::shared::resolve_api_key(&provider, &params).unwrap();
	let request = super::super::openai_compat::build_http_request(
		&api_key,
		GOOGLE_STUDIO_API_URL,
		&serde_json::json!({"model": params.model}),
	)
	.build()
	.unwrap();
	assert_eq!(request.headers()["Authorization"], "Bearer private-request-key");
	assert_eq!(request.url().as_str(), GOOGLE_STUDIO_API_URL);
	assert!(request.url().query().is_none());
	assert!(!format!("{request:?}").contains("private-request-key"));
	assert!(!std::str::from_utf8(request.body().unwrap().as_bytes().unwrap())
		.unwrap()
		.contains("private-request-key"));
	match original {
		Some(value) => env::set_var(GOOGLE_STUDIO_API_KEY_ENV, value),
		None => env::remove_var(GOOGLE_STUDIO_API_KEY_ENV),
	}
}

#[test]
fn test_supports_model_before_cache() {
	let provider = GoogleStudioProvider::new();

	// Before cache is populated, accept any non-empty model
	assert!(provider.supports_model("gemini-2.5-flash"));
	assert!(provider.supports_model("gemini-3.6-flash"));
	assert!(provider.supports_model("gemini-3.7-flash"));
	assert!(provider.supports_model("gemini-3.8-flash"));
	assert!(provider.supports_model("gemini-4-argon"));
	assert!(provider.supports_model("gemini-4-neon"));
	assert!(provider.supports_model("gemini-nano-banana-2.1"));
	assert!(!provider.supports_model(""));
}

#[test]
fn argon_remains_callable_when_only_carbon_is_listed() {
	let cache = OnceCell::from(vec![CachedModel {
		id: "gemini-4-carbon".into(),
		input_token_limit: None,
	}]);
	assert!(supports_discovered_model(&cache, "GEMINI-4-ARGON"));
	assert!(supports_discovered_model(&cache, "gemini-4-carbon"));
	assert!(!supports_discovered_model(&cache, "gemini-4-argon-unknown"));
	assert!(!supports_discovered_model(&OnceCell::from(vec![]), "gemini-4-argon"));
}

#[test]
fn test_default_capabilities() {
	let provider = GoogleStudioProvider::new();
	assert_eq!(provider.name(), "google-studio");
	assert!(provider.supports_caching("gemini-3.5-flash"));
	assert!(provider.supports_caching("gemini-4-argon"));
	assert!(provider.supports_caching("gemini-helium"));
	assert!(provider.supports_caching("gemini-2.5-pro"));
	assert!(!provider.supports_caching("gemini-1.5-pro"));
	assert!(provider.supports_vision("gemini-3.1-pro"));
	assert!(provider.supports_structured_output("any-model"));
	assert_eq!(provider.get_max_input_tokens("gemini-3.6-flash"), 1_048_576);
	assert_eq!(provider.get_max_input_tokens("gemini-4-argon"), 1_048_576);
	assert_eq!(provider.get_max_input_tokens("gemini-4-neon"), 1_048_576);
	assert_eq!(provider.get_max_input_tokens("gemini-helium"), 1_048_576);
	assert_eq!(provider.get_max_input_tokens("gemini-nano-banana-2.1"), 131_072);
}

#[test]
fn test_model_pricing() {
	let provider = GoogleStudioProvider::new();
	// Dec 23, 2026: before the introductory rates end, whenever the test runs.
	let during_intro_pricing = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_798_000_000);

	let p = provider.get_model_pricing("gemini-4-argon").unwrap();
	assert_eq!(p.input_price_per_1m, 4.00);
	assert_eq!(p.output_price_per_1m, 20.00);

	let p = provider.get_model_pricing("gemini-4-neon").unwrap();
	assert_eq!(p.input_price_per_1m, 3.00);
	assert_eq!(p.output_price_per_1m, 15.00);

	// Image model: text-token rates, no cache discount
	let p = provider.get_model_pricing("gemini-nano-banana-2.1").unwrap();
	assert_eq!(p.input_price_per_1m, 1.50);
	assert_eq!(p.output_price_per_1m, 7.50);
	assert_eq!(p.cache_read_price_per_1m, 1.50);

	let p = pricing_at("gemini-3.8-flash", during_intro_pricing).unwrap();
	assert_eq!(p.input_price_per_1m, 0.75);
	assert_eq!(p.output_price_per_1m, 3.75);

	let p = pricing_at("gemini-3.7-flash", during_intro_pricing).unwrap();
	assert_eq!(p.input_price_per_1m, 0.75);
	assert_eq!(p.output_price_per_1m, 3.75);

	// Intro rate applies to 3.6 Flash too, through Dec 31, 2026
	let p = pricing_at("gemini-3.6-flash", during_intro_pricing).unwrap();
	assert_eq!(p.input_price_per_1m, 0.75);
	assert_eq!(p.output_price_per_1m, 3.75);

	// Preview suffixes resolve to the base model's pricing
	let p = provider.get_model_pricing("gemini-3.1-pro-preview").unwrap();
	assert_eq!(p.input_price_per_1m, 2.00);
	assert_eq!(p.output_price_per_1m, 12.00);

	let p = provider.get_model_pricing("gemini-2.5-flash-lite").unwrap();
	assert_eq!(p.input_price_per_1m, 0.10);
	assert_eq!(p.output_price_per_1m, 0.40);

	// Shut down upstream and removed from the shared table
	assert!(provider.get_model_pricing("gemini-3-pro-preview").is_none());
	assert!(provider.get_model_pricing("gemini-2.0-flash").is_none());

	assert!(provider.get_model_pricing("gemma-3-27b").is_none());
}

#[test]
fn test_cost_calculation() {
	// 1M input + 0.5M output on gemini-2.5-flash: $0.30 + 0.5 * $2.50 = $1.55
	let cost = calculate_usage_cost("gemini-2.5-flash", 1_000_000, 0, 0, 500_000).unwrap();
	assert!((cost - 1.55).abs() < 1e-9);
}

#[test]
fn test_pro_long_context_tier() {
	// At or below 200K input, Pro bills the standard tier:
	// 0.2M * $1.25 + 0.1M * $10.00 = $1.25
	let short = calculate_usage_cost("gemini-2.5-pro", 200_000, 0, 0, 100_000).unwrap();
	assert!((short - 1.25).abs() < 1e-9);

	// Above 200K total input: 2x input/cache, 1.5x output.
	// 0.200001M * $2.50 + 0.1M * $15.00 = $2.0000025
	let long = calculate_usage_cost("gemini-2.5-pro", 200_001, 0, 0, 100_000).unwrap();
	assert!((long - 2.0000025).abs() < 1e-9);

	// Cache writes and reads count toward the threshold and get the 2x rate.
	// 0.15M * $4.00 + 0.05M * $4.00 + 0.05M * $0.40 + 0.01M * $18.00 = $1.00
	let cached = calculate_usage_cost("gemini-3.1-pro", 150_000, 50_000, 50_000, 10_000).unwrap();
	assert!((cached - 1.0).abs() < 1e-9);

	// Flash has no long-context tier: 0.5M * $1.50 + 0.01M * $7.50 = $0.825 at the
	// standard rate, half of it while the introductory rate lasts.
	let flash = calculate_usage_cost("gemini-3.7-flash", 500_000, 0, 0, 10_000).unwrap();
	let share = crate::llm::utils::gemini_rate_share_at("gemini-3.7-flash", std::time::SystemTime::now());
	assert!((flash - 0.825 * share).abs() < 1e-9);
}

#[test]
fn native_count_tokens_url_without_v1beta_names_the_env_override() {
	let error = native_count_tokens_url("https://proxy.example/chat", "gemini-2.5-flash").expect_err("no /v1beta");
	assert!(error.to_string().contains(GOOGLE_STUDIO_API_URL_ENV));
}

#[tokio::test]
#[serial_test::serial]
async fn count_input_tokens_posts_the_text_to_the_native_count_tokens() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(200, r#"{"totalTokens":9}"#.to_string())]);
	let _env = crate::test_support::env::EnvGuard::new()
		.set(
			GOOGLE_STUDIO_API_URL_ENV,
			format!("{}/v1beta/openai/chat/completions", mock.base_url()),
		)
		.set(GOOGLE_STUDIO_API_KEY_ENV, "mock-key");

	let count = GoogleStudioProvider::new()
		.count_input_tokens("gemini-2.5-flash", "hello there")
		.await
		.expect("mock count");

	assert_eq!(count, 9);
	let requests = mock.requests();
	assert_eq!(requests[0].path, "/v1beta/models/gemini-2.5-flash:countTokens");
	assert_eq!(requests[0].header("x-goog-api-key"), Some("mock-key"));
	let body: serde_json::Value = serde_json::from_str(&requests[0].body).expect("request json");
	assert_eq!(
		body,
		serde_json::json!({"contents": [{"parts": [{"text": "hello there"}]}]})
	);
}
