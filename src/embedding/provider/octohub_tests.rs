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

#[tokio::test]
async fn test_empty_model_rejected() {
	// Rejected before any network probe, so this is safe offline.
	assert!(OctoHubEmbeddingProvider::new("").await.is_err());
}

#[tokio::test]
#[serial_test::serial]
async fn test_probed_dimension_is_reported_and_reused() {
	// Callers size their vector store from get_dimension before the first write;
	// a 0 here made octocode build its tables with a zero-length embedding field.
	let model = "dimension-cache-test-model";
	DIMENSION_CACHE
		.write()
		.unwrap()
		.insert((OctoHubEmbeddingProvider::api_url(), model.to_string()), 1536);
	let provider = OctoHubEmbeddingProvider::new(model).await.unwrap();
	assert_eq!(provider.get_dimension(), 1536);
}

#[test]
#[serial_test::serial]
fn test_api_url_default() {
	// Clear env to test default
	std::env::remove_var(OCTOHUB_API_URL_ENV);
	assert_eq!(
		OctoHubEmbeddingProvider::api_url(),
		"https://hub.octomind.run/v1/embeddings"
	);
}

#[test]
fn test_parse_single() {
	let response = json!([0.1, 0.2, 0.3]);
	let result = OctoHubEmbeddingProvider::parse_single(&response).unwrap();
	assert_eq!(result, vec![0.1_f32, 0.2, 0.3]);
}

#[test]
fn test_parse_batch() {
	let response = json!([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]);
	let result = OctoHubEmbeddingProvider::parse_batch(&response).unwrap();
	assert_eq!(result.len(), 2);
	assert_eq!(result[0], vec![0.1_f32, 0.2, 0.3]);
	assert_eq!(result[1], vec![0.4_f32, 0.5, 0.6]);
}
/// A single text is sent as a bare string and read back as one vector.
#[tokio::test]
#[serial_test::serial]
async fn a_single_text_is_sent_as_a_bare_string_and_read_back_as_a_vector() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(200, "[0.1,0.2]".to_string())]);
	let url = mock.base_url();
	let _env = EnvGuard::new()
		.set(OCTOHUB_API_URL_ENV, url)
		.remove(OCTOHUB_API_KEY_ENV);

	let provider = OctoHubEmbeddingProvider {
		model_name: "hub-embed".to_owned(),
		dimension: 2,
	};
	let (vector, usage) = provider.generate_embedding("hello").await.unwrap();
	assert_eq!(vector, vec![0.1_f32, 0.2]);
	assert!(usage.input_tokens > 0);

	let request = &mock.requests()[0];
	assert_eq!(request.path, "/v1/embeddings");
	let sent: serde_json::Value = serde_json::from_str(&request.body).unwrap();
	assert_eq!(sent, serde_json::json!({"model": "hub-embed", "input": "hello"}));
	assert!(request.header("authorization").is_none());
}

/// A batch is sent as an array and read back as rows; a configured key rides
/// along as a bearer token.
#[tokio::test]
#[serial_test::serial]
async fn a_batch_is_sent_as_an_array_and_read_back_as_rows() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(200, "[[0.1,0.2],[0.3,0.4]]".to_string())]);
	let url = mock.base_url();
	let _env = EnvGuard::new()
		.set(OCTOHUB_API_URL_ENV, url)
		.set(OCTOHUB_API_KEY_ENV, "hub-key");

	let provider = OctoHubEmbeddingProvider {
		model_name: "hub-embed".to_owned(),
		dimension: 2,
	};
	let (vectors, _) = provider
		.generate_embeddings_batch(vec!["first".to_owned(), "second".to_owned()], InputType::None)
		.await
		.unwrap();
	assert_eq!(vectors, vec![vec![0.1_f32, 0.2], vec![0.3, 0.4]]);

	let request = &mock.requests()[0];
	let sent: serde_json::Value = serde_json::from_str(&request.body).unwrap();
	assert_eq!(sent["input"], serde_json::json!(["first", "second"]));
	assert_eq!(request.header("authorization"), Some("Bearer hub-key"));
}

/// An empty batch is answered without touching the hub.
#[tokio::test]
#[serial_test::serial]
async fn an_empty_batch_never_reaches_the_hub() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(200, "[]".to_string())]);
	let url = mock.base_url();
	let _env = EnvGuard::new().set(OCTOHUB_API_URL_ENV, url);

	let provider = OctoHubEmbeddingProvider {
		model_name: "hub-embed".to_owned(),
		dimension: 2,
	};
	let (vectors, usage) = provider
		.generate_embeddings_batch(Vec::new(), InputType::None)
		.await
		.unwrap();
	assert!(vectors.is_empty());
	assert_eq!(usage.input_tokens, 0);
	assert!(mock.requests().is_empty());
}

/// A reply that is not a vector, or holds a value that is not a number, is an
/// error: never a vector with a silent zero in it.
#[tokio::test]
#[serial_test::serial]
async fn a_reply_that_is_not_a_vector_is_an_error() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(200, "{\"embedding\":[0.1]}".to_string())]);
	let url = mock.base_url();
	let _env = EnvGuard::new().set(OCTOHUB_API_URL_ENV, url);

	let provider = OctoHubEmbeddingProvider {
		model_name: "hub-embed".to_owned(),
		dimension: 1,
	};
	let error = provider.generate_embedding("hello").await.unwrap_err();
	assert!(
		error
			.to_string()
			.contains("Expected a JSON array for single embedding response"),
		"{error}"
	);

	let mock = MockHttp::start(vec![(200, "[0.1,\"x\"]".to_string())]);
	let url = mock.base_url();
	let _env = EnvGuard::new().set(OCTOHUB_API_URL_ENV, url);
	let error = provider.generate_embedding("hello").await.unwrap_err();
	assert!(error.to_string().contains("Embedding value is not a number"), "{error}");

	let mock = MockHttp::start(vec![(200, "[[0.1],0.2]".to_string())]);
	let url = mock.base_url();
	let _env = EnvGuard::new().set(OCTOHUB_API_URL_ENV, url);
	let error = provider
		.generate_embeddings_batch(vec!["a".to_owned(), "b".to_owned()], InputType::None)
		.await
		.unwrap_err();
	assert!(
		error
			.to_string()
			.contains("Expected inner array in batch embedding response"),
		"{error}"
	);
}

/// A rejected key is reported with the way to fix it.
#[tokio::test]
#[serial_test::serial]
async fn a_rejected_key_is_reported_with_the_sign_in_hint() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(401, "{\"error\":\"unauthorized\"}".to_string())]);
	let url = mock.base_url();
	let _env = EnvGuard::new().set(OCTOHUB_API_URL_ENV, url);

	let provider = OctoHubEmbeddingProvider {
		model_name: "hub-embed".to_owned(),
		dimension: 2,
	};
	let error = provider.generate_embedding("hello").await.unwrap_err();
	assert!(error.to_string().contains("to sign in again"), "{error}");
}

/// The dimension is learned from one probe and reused for every later
/// construction of the same endpoint and model.
#[tokio::test]
#[serial_test::serial]
async fn the_probed_dimension_is_learned_once_per_endpoint_and_model() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(200, "[0.1,0.2,0.3]".to_string())]);
	let url = mock.base_url();
	let _env = EnvGuard::new().set(OCTOHUB_API_URL_ENV, url);

	let first = OctoHubEmbeddingProvider::new("probe-model").await.unwrap();
	assert_eq!(first.get_dimension(), 3);
	let second = OctoHubEmbeddingProvider::new("probe-model").await.unwrap();
	assert_eq!(second.get_dimension(), 3);
	assert_eq!(mock.requests().len(), 1);

	// A zero-length probe cannot size a vector store.
	let mock = MockHttp::start(vec![(200, "[]".to_string())]);
	let url = mock.base_url();
	let _env = EnvGuard::new().set(OCTOHUB_API_URL_ENV, url);
	let error = match OctoHubEmbeddingProvider::new("empty-model").await {
		Ok(_) => panic!("a zero-length probe must be refused"),
		Err(error) => error,
	};
	assert!(error.to_string().contains("zero-length embedding"), "{error}");
}

#[test]
#[serial_test::serial]
fn a_blank_api_url_falls_back_to_the_default() {
	use crate::test_support::env::EnvGuard;
	for blank in ["", "  "] {
		let _env = EnvGuard::new().set(OCTOHUB_API_URL_ENV, blank);
		assert_eq!(
			OctoHubEmbeddingProvider::api_url(),
			"https://hub.octomind.run/v1/embeddings"
		);
	}
}
