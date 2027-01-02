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

fn base_url(mock: &MockHttp) -> String {
	format!("{}/v1", mock.base_url())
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
		&base_url(&mock),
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
		VoyageProvider::generate_embeddings_batch_at(&base_url(&mock), texts.clone(), "voyage-4", InputType::None)
			.await
			.unwrap();
	assert_eq!(vectors, vec![vec![1.0]]);
	let sent: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).unwrap();
	assert!(sent.get("input_type").is_none());

	let error =
		VoyageProvider::generate_embeddings_batch_at(&base_url(&mock), texts.clone(), "voyage-4", InputType::None)
			.await
			.unwrap_err();
	assert!(error.to_string().contains("Failed to get embeddings array"), "{error}");

	let error = VoyageProvider::generate_embeddings_batch_at(&base_url(&mock), texts, "voyage-4", InputType::None)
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
		&base_url(&mock),
		vec!["hello".to_owned()],
		"voyage-4",
		InputType::None,
	)
	.await
	.unwrap_err();
	assert!(error.to_string().contains("non-numeric component"), "{error}");
}

/// The `voyage-context-*` models have their own endpoint: every text goes in a
/// list of its own, and the vectors come back one level deeper.
#[tokio::test]
#[serial_test::serial]
async fn a_contextualized_model_uses_its_own_endpoint_with_one_text_per_document() {
	let body = serde_json::json!({
		"data": [
			{"index": 0, "data": [{"index": 0, "embedding": [1.0, 2.0]}]},
			{"index": 1, "data": [{"index": 0, "embedding": [3.0, 4.0]}]}
		],
		"usage": {"total_tokens": 2000}
	});
	for model in ["voyage-context-4", "voyage-context-3"] {
		let mock = MockHttp::start(vec![(200, body.to_string()), (200, body.to_string())]);
		let _env = EnvGuard::new().set("VOYAGE_API_KEY", "voyage-key");
		let texts = vec!["first".to_owned(), "second".to_owned()];

		for (input_type, mut expected) in [
			(InputType::Document, serde_json::json!({"input_type": "document"})),
			(InputType::None, serde_json::json!({})),
		] {
			let (vectors, usage) =
				VoyageProvider::generate_embeddings_batch_at(&base_url(&mock), texts.clone(), model, input_type)
					.await
					.unwrap();
			assert_eq!(vectors, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
			assert_eq!(usage.input_tokens, 2000);

			let requests = mock.requests();
			let request = requests.last().unwrap();
			assert_eq!(request.path, "/v1/contextualizedembeddings");
			expected["inputs"] = serde_json::json!([["first"], ["second"]]);
			expected["model"] = serde_json::json!(model);
			assert_eq!(
				serde_json::from_str::<serde_json::Value>(&request.body).unwrap(),
				expected
			);
		}
	}
}

/// A contextualized reply must hold exactly one vector per text: a missing
/// group, or a group that is empty or has extra rows, cannot be matched up.
#[tokio::test]
#[serial_test::serial]
async fn a_contextualized_reply_without_one_row_per_text_is_an_error() {
	let row = serde_json::json!({"index": 0, "embedding": [1.0]});
	for (reply, message) in [
		(
			serde_json::json!({"detail": "no model"}),
			"Failed to get embeddings array",
		),
		(
			serde_json::json!({"data": [{"data": [row]}]}),
			"returned 1 embeddings for 2 inputs",
		),
		(
			serde_json::json!({"data": [{"data": [row, row]}, {"data": []}]}),
			"returned 2 embeddings for 1 inputs",
		),
	] {
		let mock = MockHttp::start(vec![(200, reply.to_string())]);
		let _env = EnvGuard::new().set("VOYAGE_API_KEY", "voyage-key");
		let error = VoyageProvider::generate_embeddings_batch_at(
			&base_url(&mock),
			vec!["first".to_owned(), "second".to_owned()],
			"voyage-context-4",
			InputType::None,
		)
		.await
		.unwrap_err();
		assert!(error.to_string().contains(message), "{error}");
	}
}

/// `voyage-multimodal-3.5` has its own endpoint too: every text is the only
/// content item of its input, and the reply is as flat as the `/embeddings` one.
#[tokio::test]
#[serial_test::serial]
async fn a_multimodal_model_uses_its_own_endpoint_with_one_text_item_per_input() {
	let body = serde_json::json!({
		"data": [
			{"index": 0, "embedding": [1.0, 2.0]},
			{"index": 1, "embedding": [3.0, 4.0]}
		],
		"usage": {"text_tokens": 2000, "image_pixels": 0, "total_tokens": 2000}
	});
	let mock = MockHttp::start(vec![(200, body.to_string()), (200, body.to_string())]);
	let _env = EnvGuard::new().set("VOYAGE_API_KEY", "voyage-key");
	let texts = vec!["first".to_owned(), "second".to_owned()];

	for (input_type, mut expected) in [
		(InputType::Query, serde_json::json!({"input_type": "query"})),
		(InputType::None, serde_json::json!({})),
	] {
		let (vectors, usage) = VoyageProvider::generate_embeddings_batch_at(
			&base_url(&mock),
			texts.clone(),
			"voyage-multimodal-3.5",
			input_type,
		)
		.await
		.unwrap();
		assert_eq!(vectors, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
		assert_eq!(usage.input_tokens, 2000);

		let requests = mock.requests();
		let request = requests.last().unwrap();
		assert_eq!(request.path, "/v1/multimodalembeddings");
		expected["inputs"] = serde_json::json!([
			{"content": [{"type": "text", "text": "first"}]},
			{"content": [{"type": "text", "text": "second"}]}
		]);
		expected["model"] = serde_json::json!("voyage-multimodal-3.5");
		assert_eq!(
			serde_json::from_str::<serde_json::Value>(&request.body).unwrap(),
			expected
		);
	}
}

/// `/contextualizedembeddings` rejects a document or a request over 32,000
/// Voyage tokens instead of truncating it. Voyage counts up to 3 times the
/// tokens counted here (long numbers), so both have to stay under the limit
/// with that added.
#[tokio::test]
async fn a_contextualized_request_stays_under_the_limit_in_voyage_tokens() {
	// One text over the limit by itself, and two that only fit one by one.
	let texts = [30_000, 6_000, 6_000].map(|tokens| " a".repeat(tokens));
	for model in ["voyage-context-4", "voyage-context-3"] {
		let sent = std::sync::Mutex::new(Vec::new());
		let (vectors, _) = VoyageProviderImpl::limits(model)
			.embed(model, None, texts.to_vec(), |batch| {
				let vectors = vec![vec![1.0]; batch.len()];
				sent.lock().unwrap().push(batch);
				std::future::ready(Ok((vectors, EmbeddingUsage::from_tokens(model, 1))))
			})
			.await
			.unwrap();

		assert_eq!(vectors.len(), texts.len());
		let sent = sent.into_inner().unwrap();
		assert_eq!(sent.concat().concat(), texts.concat());
		for request in &sent {
			let tokens: usize = request.iter().map(|text| crate::embedding::count_tokens(text)).sum();
			assert!(tokens * 3 <= 32_000, "{model}: {tokens} tokens in one request");
		}
	}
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
