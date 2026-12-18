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

fn endpoint(mock: &MockHttp) -> String {
	format!("{}/v1/embeddings", mock.base_url())
}

/// The batch is posted as a bearer request with the OpenAI body shape, and the
/// vectors come back in the order the API listed them, priced from the table.
#[tokio::test]
#[serial_test::serial]
async fn a_batch_is_posted_with_the_key_and_returned_in_response_order() {
	let body = serde_json::json!({
		"data": [
			{"index": 0, "embedding": [1.0, 2.0]},
			{"index": 1, "embedding": [3.0, 4.0]}
		],
		"usage": {"total_tokens": 1000}
	});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("OPENAI_API_KEY", "openai-key");

	let (vectors, usage) = OpenAIProvider::generate_embeddings_batch_at(
		&endpoint(&mock),
		vec!["first".to_owned(), "second".to_owned()],
		"text-embedding-3-small",
		InputType::None,
	)
	.await
	.unwrap();

	assert_eq!(vectors, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
	assert_eq!(usage.input_tokens, 1000);
	// text-embedding-3-small is $0.02 per 1M input tokens.
	assert!((usage.cost.expect("priced model") - 0.00002).abs() < 1e-12);

	let request = &mock.requests()[0];
	assert_eq!(request.method, "POST");
	assert_eq!(request.path, "/v1/embeddings");
	assert_eq!(request.header("authorization"), Some("Bearer openai-key"));
	assert_eq!(request.header("content-type"), Some("application/json"));
	assert_eq!(
		serde_json::from_str::<serde_json::Value>(&request.body).unwrap(),
		serde_json::json!({
			"input": ["first", "second"],
			"model": "text-embedding-3-small",
			"encoding_format": "float"
		})
	);
}

/// OpenAI has no `input_type` field, so a query is sent as prefixed text.
#[tokio::test]
#[serial_test::serial]
async fn a_query_is_sent_as_prefixed_text_without_an_input_type_field() {
	let body = serde_json::json!({"data": [{"index": 0, "embedding": [0.5]}], "usage": {"total_tokens": 7}});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("OPENAI_API_KEY", "openai-key");

	let (vectors, usage) = OpenAIProvider::generate_embeddings_batch_at(
		&endpoint(&mock),
		vec!["hello".to_owned()],
		"text-embedding-3-small",
		InputType::Query,
	)
	.await
	.unwrap();

	assert_eq!(vectors, vec![vec![0.5]]);
	assert_eq!(usage.input_tokens, 7);
	let sent: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).unwrap();
	let prefix = crate::embedding::constants::QUERY_PREFIX;
	assert_eq!(sent["input"], serde_json::json!([format!("{prefix}hello")]));
	assert!(sent.get("input_type").is_none());
}

/// A reply that reports no usage falls back to the tiktoken estimate.
#[tokio::test]
#[serial_test::serial]
async fn a_reply_without_usage_falls_back_to_the_token_estimate() {
	let body = serde_json::json!({"data": [{"index": 0, "embedding": [1.0]}]});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("OPENAI_API_KEY", "openai-key");

	let (_, usage) = OpenAIProvider::generate_embeddings_batch_at(
		&endpoint(&mock),
		vec!["hello".to_owned()],
		"text-embedding-3-small",
		InputType::None,
	)
	.await
	.unwrap();

	// "hello" is one cl100k token: 1 / 1M * $0.02.
	assert_eq!(usage.input_tokens, 1);
	assert!((usage.cost.expect("priced model") - 0.00000002).abs() < 1e-14);
}

/// A reply with no data array, and a rejected key, are errors; a missing key
/// never reaches the network.
#[tokio::test]
#[serial_test::serial]
async fn a_reply_without_embeddings_and_a_rejected_key_are_errors() {
	let mock = MockHttp::start(vec![
		(200, serde_json::json!({"error": "no model"}).to_string()),
		(
			401,
			serde_json::json!({"error": {"message": "invalid api key"}}).to_string(),
		),
	]);
	let _env = EnvGuard::new().set("OPENAI_API_KEY", "openai-key");
	let texts = vec!["hello".to_owned()];

	let error = OpenAIProvider::generate_embeddings_batch_at(
		&endpoint(&mock),
		texts.clone(),
		"text-embedding-3-small",
		InputType::None,
	)
	.await
	.unwrap_err();
	assert!(error.to_string().contains("Failed to get embeddings array"), "{error}");

	let error = OpenAIProvider::generate_embeddings_batch_at(
		&endpoint(&mock),
		texts,
		"text-embedding-3-small",
		InputType::None,
	)
	.await
	.unwrap_err();
	assert!(
		error.to_string().contains("openai - 401") && error.to_string().contains("invalid api key"),
		"{error}"
	);

	let _env = EnvGuard::new().remove("OPENAI_API_KEY");
	let requests_before = mock.requests().len();
	let error = OpenAIProvider::generate_embeddings_batch_at(
		&endpoint(&mock),
		vec!["hello".to_owned()],
		"text-embedding-3-small",
		InputType::None,
	)
	.await
	.unwrap_err();
	assert!(error.to_string().contains("OPENAI_API_KEY"), "{error}");
	assert_eq!(mock.requests().len(), requests_before);
}

/// A reply with fewer rows than texts sent is malformed: it must fail rather
/// than come back as a batch shorter than the caller asked for.
#[tokio::test]
#[serial_test::serial]
async fn a_reply_with_fewer_rows_than_inputs_is_an_error() {
	let body = serde_json::json!({
		"data": [{"index": 0, "embedding": [1.0, 2.0]}],
		"usage": {"total_tokens": 4}
	});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("OPENAI_API_KEY", "openai-key");

	let error = OpenAIProvider::generate_embeddings_batch_at(
		&endpoint(&mock),
		vec!["first".to_owned(), "second".to_owned()],
		"text-embedding-3-small",
		InputType::None,
	)
	.await
	.unwrap_err();
	assert!(
		error.to_string().contains("openai returned 1 embeddings for 2 inputs"),
		"{error}"
	);
}

#[test]
fn test_openai_provider_creation() {
	// Test valid models
	assert!(OpenAIProviderImpl::new("text-embedding-3-small").is_ok());
	assert!(OpenAIProviderImpl::new("text-embedding-3-large").is_ok());
	assert!(OpenAIProviderImpl::new("text-embedding-ada-002").is_ok());

	// Test invalid model
	assert!(OpenAIProviderImpl::new("invalid-model").is_err());
}

#[test]
fn test_model_dimensions() {
	let provider_small = OpenAIProviderImpl::new("text-embedding-3-small").unwrap();
	assert_eq!(provider_small.get_dimension(), 1536);

	let provider_large = OpenAIProviderImpl::new("text-embedding-3-large").unwrap();
	assert_eq!(provider_large.get_dimension(), 3072);

	let provider_ada = OpenAIProviderImpl::new("text-embedding-ada-002").unwrap();
	assert_eq!(provider_ada.get_dimension(), 1536);
}

#[test]
fn test_model_validation() {
	let provider_valid = OpenAIProviderImpl::new("text-embedding-3-small").unwrap();
	assert!(provider_valid.is_model_supported());

	// This would panic if we tried to create an invalid model, so we test indirectly
	let supported_models = [
		"text-embedding-3-small",
		"text-embedding-3-large",
		"text-embedding-ada-002",
	];
	for model in supported_models {
		let provider = OpenAIProviderImpl::new(model).unwrap();
		assert!(provider.is_model_supported());
	}
}

#[tokio::test]
#[serial_test::serial]
async fn blank_api_key_is_treated_as_unset() {
	let mock = MockHttp::start(vec![]);
	for blank in ["", "  \t "] {
		let _env = EnvGuard::new().set("OPENAI_API_KEY", blank);
		let error = OpenAIProvider::generate_embeddings_batch_at(
			&endpoint(&mock),
			vec!["hello".to_owned()],
			"text-embedding-3-small",
			InputType::None,
		)
		.await
		.unwrap_err();
		assert!(
			error
				.to_string()
				.contains("OPENAI_API_KEY environment variable not set"),
			"blank={blank:?}: {error}"
		);
	}
	assert!(mock.requests().is_empty());
}
