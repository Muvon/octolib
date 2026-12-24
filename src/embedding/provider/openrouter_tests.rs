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

/// OpenRouter has no `input_type` field, so a query is sent as prefixed text;
/// its `org/model` ids are not in the reference table, so usage is unpriced.
#[tokio::test]
#[serial_test::serial]
async fn a_batch_is_posted_with_prefixed_text_and_unpriced_usage() {
	let body = serde_json::json!({
		"data": [{"index": 0, "embedding": [1.0, 2.0]}],
		"usage": {"total_tokens": 12}
	});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("OPENROUTER_API_KEY", "openrouter-key");

	let (vectors, usage) = OpenRouterProvider::generate_embeddings_batch_at(
		&format!("{}/api/v1/embeddings", mock.base_url()),
		vec!["hello".to_owned()],
		"openai/text-embedding-3-small",
		InputType::Document,
	)
	.await
	.unwrap();

	assert_eq!(vectors, vec![vec![1.0, 2.0]]);
	assert_eq!(usage.input_tokens, 12);
	assert!(usage.cost.is_none());

	let request = &mock.requests()[0];
	assert_eq!(request.method, "POST");
	assert_eq!(request.path, "/api/v1/embeddings");
	assert_eq!(request.header("authorization"), Some("Bearer openrouter-key"));
	let prefix = crate::embedding::constants::DOCUMENT_PREFIX;
	assert_eq!(
		serde_json::from_str::<serde_json::Value>(&request.body).unwrap(),
		serde_json::json!({
			"model": "openai/text-embedding-3-small",
			"input": [format!("{prefix}hello")],
			"encoding_format": "float"
		})
	);
}

/// An embedding with no components is malformed: it must fail rather than
/// come back as an empty vector.
#[tokio::test]
#[serial_test::serial]
async fn an_empty_embedding_is_an_error() {
	let body = serde_json::json!({"data": [{"index": 0, "embedding": []}]});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("OPENROUTER_API_KEY", "openrouter-key");

	let error = OpenRouterProvider::generate_embeddings_batch_at(
		&format!("{}/api/v1/embeddings", mock.base_url()),
		vec!["hello".to_owned()],
		"openai/text-embedding-3-small",
		InputType::Document,
	)
	.await
	.unwrap_err();
	assert!(error.to_string().contains("is empty"), "{error}");
}

/// The model list is the only place OpenRouter states a model's input limit.
#[test]
fn the_model_list_gives_each_model_its_input_limit() {
	let models = parse_supported_models(&serde_json::json!({
		"data": [
			{"id": "openai/text-embedding-3-small", "context_length": 8192},
			{"id": "some/model-without-a-limit"},
			{"context_length": 512}
		]
	}));

	assert_eq!(models.len(), 2);
	assert_eq!(models["openai/text-embedding-3-small"].input_tokens, 8192);
	assert_eq!(models["some/model-without-a-limit"], RequestLimits::UNLIMITED);
}

// Serial: media tests set a fake OPENROUTER_API_KEY, which would turn these
// live probes on with a key the API rejects.
#[tokio::test]
#[serial_test::serial]
async fn test_openrouter_provider_dimension_probe() {
	if std::env::var("OPENROUTER_API_KEY").is_err() {
		return;
	}
	super::super::tests::refresh_http_client();
	let provider = OpenRouterProviderImpl::new("qwen/qwen3-embedding-8b").await.unwrap();
	assert_eq!(provider.get_dimension(), 4096);
	assert!(provider.is_model_supported());
}

#[tokio::test]
#[serial_test::serial]
async fn test_openrouter_invalid_model_rejected() {
	if std::env::var("OPENROUTER_API_KEY").is_err() {
		return;
	}
	super::super::tests::refresh_http_client();
	let result = OpenRouterProviderImpl::new("not/a-real-model-xyz").await;
	assert!(result.is_err());
}
