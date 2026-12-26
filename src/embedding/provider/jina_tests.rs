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

/// Jina gets the plain `input`/`model` body as a bearer request, and the
/// reported tokens are priced from the table.
#[tokio::test]
#[serial_test::serial]
async fn a_batch_is_posted_as_a_bearer_request_and_priced_from_reported_usage() {
	let body = serde_json::json!({
		"data": [
			{"index": 0, "embedding": [1.0, 2.0]},
			{"index": 1, "embedding": [3.0, 4.0]}
		],
		"usage": {"total_tokens": 4000}
	});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("JINA_API_KEY", "jina-key");

	let (vectors, usage) = JinaProvider::generate_embeddings_batch_at(
		&format!("{}/v1/embeddings", mock.base_url()),
		vec!["first".to_owned(), "second".to_owned()],
		"jina-embeddings-v3",
	)
	.await
	.unwrap();

	assert_eq!(vectors, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
	assert_eq!(usage.input_tokens, 4000);
	// jina-embeddings-v3 is $0.05 per 1M input tokens.
	assert!((usage.cost.expect("priced model") - 0.0002).abs() < 1e-12);

	let request = &mock.requests()[0];
	assert_eq!(request.method, "POST");
	assert_eq!(request.path, "/v1/embeddings");
	assert_eq!(request.header("authorization"), Some("Bearer jina-key"));
	assert_eq!(request.header("content-type"), Some("application/json"));
	assert_eq!(
		serde_json::from_str::<serde_json::Value>(&request.body).unwrap(),
		serde_json::json!({"input": ["first", "second"], "model": "jina-embeddings-v3"})
	);
}

/// A row that carries no embedding is malformed: it must fail rather than
/// come back as an empty vector.
#[tokio::test]
#[serial_test::serial]
async fn a_row_without_an_embedding_is_an_error() {
	let body = serde_json::json!({"data": [{"index": 0}]});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("JINA_API_KEY", "jina-key");

	let error = JinaProvider::generate_embeddings_batch_at(
		&format!("{}/v1/embeddings", mock.base_url()),
		vec!["hello".to_owned()],
		"jina-embeddings-v3",
	)
	.await
	.unwrap_err();
	assert!(error.to_string().contains("has no embedding array"), "{error}");
}

#[test]
fn test_jina_provider_creation() {
	// Test valid models
	assert!(JinaProviderImpl::new("jina-embeddings-v4").is_ok());
	assert!(JinaProviderImpl::new("jina-embeddings-v3").is_ok());
	assert!(JinaProviderImpl::new("jina-clip-v2").is_ok());
	assert!(JinaProviderImpl::new("jina-colbert-v2").is_ok());
	assert!(JinaProviderImpl::new("jina-code-embeddings-0.5b").is_ok());

	// Test invalid model
	assert!(JinaProviderImpl::new("invalid-model").is_err());
}

#[test]
fn test_jina_model_dimensions() {
	assert_eq!(
		JinaProviderImpl::new("jina-embeddings-v4").unwrap().get_dimension(),
		2048
	);
	assert_eq!(
		JinaProviderImpl::new("jina-embeddings-v3").unwrap().get_dimension(),
		1024
	);
	assert_eq!(JinaProviderImpl::new("jina-clip-v2").unwrap().get_dimension(), 1024);
	assert_eq!(JinaProviderImpl::new("jina-colbert-v2").unwrap().get_dimension(), 128);
	assert_eq!(
		JinaProviderImpl::new("jina-code-embeddings-0.5b")
			.unwrap()
			.get_dimension(),
		896
	);
	assert_eq!(
		JinaProviderImpl::new("jina-code-embeddings-1.5b")
			.unwrap()
			.get_dimension(),
		1536
	);
}

#[test]
fn test_jina_model_validation() {
	let models = [
		"jina-embeddings-v5.1-omni-small",
		"jina-embeddings-v5.1-omni-nano",
		"jina-embeddings-v5-text-small",
		"jina-embeddings-v5-text-nano",
		"jina-embeddings-v5-omni-small",
		"jina-embeddings-v5-omni-nano",
		"jina-embeddings-v4",
		"jina-embeddings-v3",
		"jina-clip-v2",
		"jina-clip-v1",
		"jina-colbert-v2",
		"jina-code-embeddings-0.5b",
		"jina-code-embeddings-1.5b",
	];
	for model in models {
		let provider = JinaProviderImpl::new(model).unwrap();
		assert!(provider.is_model_supported());
	}
}
