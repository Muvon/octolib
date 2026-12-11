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
use crate::test_support::mock_http::MockHttp;

/// Every text is embedded by its own `embedContent` call that carries the key
/// in the query string and no bearer token; the vectors keep the input order
/// and the tokens, which Google does not report, are the tiktoken estimate.
#[tokio::test]
#[serial_test::serial]
async fn each_text_is_embedded_by_its_own_keyed_request_in_input_order() {
	let mock = MockHttp::start(vec![
		(
			200,
			serde_json::json!({"embedding": {"values": [1.0, 2.0]}}).to_string(),
		),
		(
			200,
			serde_json::json!({"embedding": {"values": [3.0, 4.0]}}).to_string(),
		),
	]);
	let _env = EnvGuard::new().set("GOOGLE_API_KEY", "google-key");

	let (vectors, usage) = GoogleProvider::generate_embeddings_batch_at(
		&mock.base_url(),
		vec!["first".to_owned(), "second".to_owned()],
		"gemini-embedding-001",
	)
	.await
	.unwrap();

	assert_eq!(vectors, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
	// One cl100k token per text; gemini-embedding-001 is $0.15 per 1M.
	assert_eq!(usage.input_tokens, 2);
	assert!((usage.cost.expect("priced model") - 0.0000003).abs() < 1e-13);

	let requests = mock.requests();
	assert_eq!(requests.len(), 2);
	for (request, text) in requests.iter().zip(["first", "second"]) {
		assert_eq!(request.method, "POST");
		assert_eq!(
			request.path,
			"/v1beta/models/gemini-embedding-001:embedContent?key=google-key"
		);
		assert!(request.header("authorization").is_none());
		assert_eq!(
			serde_json::from_str::<serde_json::Value>(&request.body).unwrap(),
			serde_json::json!({"content": {"parts": [{"text": text}]}})
		);
	}
}

/// A reply with no embedding values is an error, and a missing key fails
/// before the first request is sent.
#[tokio::test]
#[serial_test::serial]
async fn a_reply_without_values_is_an_error_and_a_missing_key_sends_nothing() {
	let mock = MockHttp::start(vec![(200, serde_json::json!({"error": {"code": 404}}).to_string())]);
	let _env = EnvGuard::new().set("GOOGLE_API_KEY", "google-key");

	let error = GoogleProvider::generate_embeddings_batch_at(
		&mock.base_url(),
		vec!["hello".to_owned()],
		"gemini-embedding-001",
	)
	.await
	.unwrap_err();
	assert!(error.to_string().contains("Failed to get embedding values"), "{error}");

	let _env = EnvGuard::new().remove("GOOGLE_API_KEY");
	let error = GoogleProvider::generate_embeddings_batch_at(
		&mock.base_url(),
		vec!["hello".to_owned()],
		"gemini-embedding-001",
	)
	.await
	.unwrap_err();
	assert!(error.to_string().contains("GOOGLE_API_KEY"), "{error}");
	assert_eq!(mock.requests().len(), 1);
}

#[test]
fn test_google_provider_creation_valid_models() {
	for model in GoogleProvider::get_supported_models() {
		let provider = GoogleProviderImpl::new(model).unwrap();
		assert_eq!(provider.get_dimension(), 3072);
		assert!(provider.is_model_supported());
	}
}

#[test]
fn test_google_provider_rejects_unknown_model() {
	let err = GoogleProviderImpl::new("gemini-embedding-999")
		.err()
		.expect("unknown model must be rejected");
	assert!(err.to_string().contains("Unsupported Google model"));
	assert!(GoogleProviderImpl::new("").is_err());
}

#[test]
fn test_google_supported_models_list() {
	let models = GoogleProvider::get_supported_models();
	assert_eq!(models, vec!["gemini-embedding-2", "gemini-embedding-001"]);
}
