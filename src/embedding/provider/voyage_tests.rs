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

/// Voyage takes `input_type` natively: the texts go unprefixed, the field
/// rides beside them, and the reported tokens are priced from the table.
#[tokio::test]
#[serial_test::serial]
async fn a_batch_carries_the_native_input_type_and_the_reported_usage() {
	let body = serde_json::json!({
		"data": [
			{"index": 0, "embedding": [1.0, 2.0]},
			{"index": 1, "embedding": [3.0, 4.0]}
		],
		"usage": {"total_tokens": 2000}
	});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("VOYAGE_API_KEY", "voyage-key");

	let (vectors, usage) = VoyageProvider::generate_embeddings_batch_at(
		&endpoint(&mock),
		vec!["first".to_owned(), "second".to_owned()],
		"voyage-4",
		InputType::Query,
	)
	.await
	.unwrap();

	assert_eq!(vectors, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
	assert_eq!(usage.input_tokens, 2000);
	// voyage-4 is $0.06 per 1M input tokens.
	assert!((usage.cost.expect("priced model") - 0.00012).abs() < 1e-12);

	let request = &mock.requests()[0];
	assert_eq!(request.method, "POST");
	assert_eq!(request.path, "/v1/embeddings");
	assert_eq!(request.header("authorization"), Some("Bearer voyage-key"));
	assert_eq!(
		serde_json::from_str::<serde_json::Value>(&request.body).unwrap(),
		serde_json::json!({
			"input": ["first", "second"],
			"model": "voyage-4",
			"input_type": "query"
		})
	);
}

/// Without an input type the field is left out, and a reply with no data array
/// or a rejected request is an error carrying the provider's own text.
#[tokio::test]
#[serial_test::serial]
async fn an_untyped_batch_omits_the_field_and_bad_replies_are_errors() {
	let mock = MockHttp::start(vec![
		(
			200,
			serde_json::json!({"data": [{"index": 0, "embedding": [1.0]}]}).to_string(),
		),
		(200, serde_json::json!({"detail": "no model"}).to_string()),
		(400, serde_json::json!({"detail": "bad request"}).to_string()),
	]);
	let _env = EnvGuard::new().set("VOYAGE_API_KEY", "voyage-key");
	let texts = vec!["hello".to_owned()];

	let (vectors, _) =
		VoyageProvider::generate_embeddings_batch_at(&endpoint(&mock), texts.clone(), "voyage-4", InputType::None)
			.await
			.unwrap();
	assert_eq!(vectors, vec![vec![1.0]]);
	let sent: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).unwrap();
	assert!(sent.get("input_type").is_none());

	let error =
		VoyageProvider::generate_embeddings_batch_at(&endpoint(&mock), texts.clone(), "voyage-4", InputType::None)
			.await
			.unwrap_err();
	assert!(error.to_string().contains("Failed to get embeddings array"), "{error}");

	let error = VoyageProvider::generate_embeddings_batch_at(&endpoint(&mock), texts, "voyage-4", InputType::None)
		.await
		.unwrap_err();
	assert!(
		error.to_string().contains("voyage - 400") && error.to_string().contains("bad request"),
		"{error}"
	);
}

/// A component that is not a number is malformed: it must fail rather than
/// come back as a zero.
#[tokio::test]
#[serial_test::serial]
async fn a_non_numeric_component_is_an_error() {
	let body = serde_json::json!({"data": [{"index": 0, "embedding": [1.0, "oops"]}]});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("VOYAGE_API_KEY", "voyage-key");

	let error = VoyageProvider::generate_embeddings_batch_at(
		&endpoint(&mock),
		vec!["hello".to_owned()],
		"voyage-4",
		InputType::None,
	)
	.await
	.unwrap_err();
	assert!(error.to_string().contains("non-numeric component"), "{error}");
}

#[test]
fn test_voyage_provider_creation() {
	// Test valid models
	assert!(VoyageProviderImpl::new("voyage-4-large").is_ok());
	assert!(VoyageProviderImpl::new("voyage-4").is_ok());
	assert!(VoyageProviderImpl::new("voyage-3.5").is_ok());
	assert!(VoyageProviderImpl::new("voyage-context-3").is_ok());

	// Test invalid model
	assert!(VoyageProviderImpl::new("invalid-model").is_err());
}

#[test]
fn test_voyage_model_dimensions() {
	assert_eq!(VoyageProviderImpl::new("voyage-4-large").unwrap().get_dimension(), 1024);
	assert_eq!(VoyageProviderImpl::new("voyage-4").unwrap().get_dimension(), 1024);
	assert_eq!(VoyageProviderImpl::new("voyage-4-lite").unwrap().get_dimension(), 1024);
	assert_eq!(VoyageProviderImpl::new("voyage-3.5").unwrap().get_dimension(), 1024);
	assert_eq!(VoyageProviderImpl::new("voyage-code-2").unwrap().get_dimension(), 1536);
	assert_eq!(
		VoyageProviderImpl::new("voyage-context-3").unwrap().get_dimension(),
		1024
	);
	assert_eq!(
		VoyageProviderImpl::new("voyage-multimodal-3.5")
			.unwrap()
			.get_dimension(),
		1024
	);
}

#[test]
fn test_voyage_model_validation() {
	let models = [
		"voyage-4-large",
		"voyage-4",
		"voyage-4-lite",
		"voyage-3.5",
		"voyage-3.5-lite",
		"voyage-3-large",
		"voyage-code-3",
		"voyage-code-4",
		"voyage-context-3",
		"voyage-multimodal-3.5",
	];
	for model in models {
		let provider = VoyageProviderImpl::new(model).unwrap();
		assert!(provider.is_model_supported());
	}
}
