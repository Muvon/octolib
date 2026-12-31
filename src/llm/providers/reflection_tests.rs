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
use crate::test_support::env::EnvGuard;

const BEAM: &str = "Beam-1.0-501B-A23B";

#[test]
fn accepts_only_listed_models_in_any_case() {
	let provider = ReflectionProvider::new();
	assert!(provider.supports_model(BEAM));
	assert!(provider.supports_model("beam-1.0-501b-a23b"));
	assert!(!provider.supports_model("Beam-2.0"));
	assert!(!provider.supports_model(""));
}

/// The API answers 404 to any other casing of the id.
#[test]
fn lookup_returns_the_exact_upstream_id() {
	assert_eq!(find_model("beam-1.0-501b-a23b").map(|(id, _)| *id), Some(BEAM));
}

#[test]
fn declares_probed_capabilities() {
	let provider = ReflectionProvider::new();
	assert!(!provider.supports_vision(BEAM));
	assert!(!provider.supports_video(BEAM));
	assert!(provider.supports_caching(BEAM));
	assert!(provider.supports_structured_output(BEAM));
	assert!(provider.enforces_response_schema(BEAM));
	assert!(provider.supports_required_tool_choice(BEAM));
	assert_eq!(provider.get_max_input_tokens(BEAM), 1_048_576);
	assert_eq!(
		provider.cache_lifetime(BEAM, false),
		Some(std::time::Duration::from_secs(600))
	);
}

#[test]
fn prices_beam_and_no_unknown_model() {
	let provider = ReflectionProvider::new();
	let pricing = provider.get_model_pricing(BEAM).unwrap();
	assert_eq!(pricing.input_price_per_1m, 0.125);
	assert_eq!(pricing.output_price_per_1m, 0.40);
	assert_eq!(pricing.cache_write_price_per_1m, 0.125);
	assert_eq!(pricing.cache_read_price_per_1m, 0.015);
	assert!(provider.get_model_pricing("Beam-2.0").is_none());
}

#[tokio::test]
#[serial_test::serial]
async fn request_omits_sampling_fields() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![(
		200,
		crate::test_support::mock_http::chat_completion_body("ok"),
	)]);
	let _env = EnvGuard::new().set("REFLECTION_API_URL", mock.url.clone());
	let params = ChatCompletionParams::new(&[], BEAM, 10).with_api_key("mock-key".to_owned());
	ReflectionProvider::new()
		.chat_completion(params)
		.await
		.expect("mock completion");
	let body: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).expect("request json");
	for field in ["temperature", "top_p", "top_k"] {
		assert!(body.get(field).is_none(), "{field} must not be sent");
	}
}

#[test]
fn a_minimum_reflection_refuses_moves_into_the_description() {
	let sent = |mut field: serde_json::Value| {
		crate::llm::utils::move_keywords_to_description(&mut field, unsupported_bounds);
		field
	};
	for accepted in [
		serde_json::json!({"type": "integer", "minimum": 0}),
		serde_json::json!({"type": "integer", "minimum": 1}),
		serde_json::json!({"type": "number", "minimum": 0}),
		serde_json::json!({"type": ["integer", "null"], "minimum": 0}),
		serde_json::json!({"type": "integer", "minimum": 2, "maximum": 5}),
		serde_json::json!({"type": "integer", "maximum": 5}),
	] {
		assert_eq!(sent(accepted.clone()), accepted);
	}
	for (kind, minimum) in [
		(serde_json::json!(["integer", "null"]), serde_json::json!(1)),
		(serde_json::json!("integer"), serde_json::json!(2)),
		(serde_json::json!("integer"), serde_json::json!(-1)),
		(serde_json::json!("number"), serde_json::json!(1)),
	] {
		let nested = serde_json::json!({"type": "object", "properties": {"n": {"type": kind, "minimum": minimum}}});
		assert_eq!(
			sent(nested)["properties"]["n"],
			serde_json::json!({"type": kind, "description": format!("{{minimum: {minimum}}}")})
		);
	}
}
