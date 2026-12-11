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

fn documents() -> Vec<String> {
	vec!["a".to_owned(), "b".to_owned(), "c".to_owned()]
}

/// The rerank is posted as a bearer request with the Voyage body shape, the
/// results keep the order the API returned, and each one carries the document
/// it scored, looked up by index.
#[tokio::test]
#[serial_test::serial]
async fn a_rerank_is_posted_with_the_key_and_documents_are_mapped_back_by_index() {
	let body = serde_json::json!({
		"data": [
			{"index": 2, "relevance_score": 0.9},
			{"index": 0, "relevance_score": 0.4}
		],
		"usage": {"total_tokens": 42}
	});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("VOYAGE_API_KEY", "voyage-key");

	let response = VoyageProvider::rerank_at(
		&format!("{}/v1/rerank", mock.base_url()),
		"query",
		documents(),
		"rerank-3",
		Some(2),
		true,
	)
	.await
	.unwrap();

	let ranked: Vec<(usize, &str, f64)> = response
		.results
		.iter()
		.map(|r| (r.index, r.document.as_str(), r.relevance_score))
		.collect();
	assert_eq!(ranked, vec![(2, "c", 0.9), (0, "a", 0.4)]);
	assert_eq!(response.total_tokens, 42);

	let request = &mock.requests()[0];
	assert_eq!(request.method, "POST");
	assert_eq!(request.path, "/v1/rerank");
	assert_eq!(request.header("authorization"), Some("Bearer voyage-key"));
	assert_eq!(request.header("content-type"), Some("application/json"));
	assert_eq!(
		serde_json::from_str::<serde_json::Value>(&request.body).unwrap(),
		serde_json::json!({
			"query": "query",
			"documents": ["a", "b", "c"],
			"model": "rerank-3",
			"truncation": true,
			"top_k": 2
		})
	);
}

/// Without a limit `top_k` is left out; a rejected request and a reply that is
/// not a rerank response are errors carrying the provider's own text.
#[tokio::test]
#[serial_test::serial]
async fn an_unlimited_rerank_omits_top_k_and_bad_replies_are_errors() {
	let mock = MockHttp::start(vec![
		(
			200,
			serde_json::json!({"data": [], "usage": {"total_tokens": 0}}).to_string(),
		),
		(400, serde_json::json!({"detail": "bad request"}).to_string()),
		(200, "not json".to_owned()),
		(
			200,
			serde_json::json!({"data": [{"index": 3, "relevance_score": 0.5}], "usage": {"total_tokens": 1}})
				.to_string(),
		),
	]);
	let _env = EnvGuard::new().set("VOYAGE_API_KEY", "voyage-key");
	let endpoint = format!("{}/v1/rerank", mock.base_url());

	let response = VoyageProvider::rerank_at(&endpoint, "query", documents(), "rerank-3", None, false)
		.await
		.unwrap();
	assert!(response.results.is_empty());
	let sent: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).unwrap();
	assert!(sent.get("top_k").is_none());
	assert_eq!(sent["truncation"], false);

	let error = VoyageProvider::rerank_at(&endpoint, "query", documents(), "rerank-3", None, false)
		.await
		.unwrap_err();
	assert!(
		error.to_string().contains("Voyage API error") && error.to_string().contains("bad request"),
		"{error}"
	);

	let error = VoyageProvider::rerank_at(&endpoint, "query", documents(), "rerank-3", None, false)
		.await
		.unwrap_err();
	// The failure names the body that could not be decoded, not just "an error".
	assert!(
		format!("{error:#}").contains("error decoding response body"),
		"{error:#}"
	);

	// A result that names an index outside the documents sent cannot carry a
	// document the caller passed.
	let error = VoyageProvider::rerank_at(&endpoint, "query", documents(), "rerank-3", None, false)
		.await
		.unwrap_err();
	assert!(
		error
			.to_string()
			.contains("Voyage result index 3 is outside the 3 documents sent"),
		"{error}"
	);
}

#[test]
fn test_voyage_provider_creation() {
	// Test valid models
	assert!(VoyageProviderImpl::new("rerank-3").is_ok());
	assert!(VoyageProviderImpl::new("rerank-3-lite").is_ok());
	assert!(VoyageProviderImpl::new("rerank-2.5").is_ok());
	assert!(VoyageProviderImpl::new("rerank-2.5-lite").is_ok());
	assert!(VoyageProviderImpl::new("rerank-2").is_ok());
	assert!(VoyageProviderImpl::new("rerank-2-lite").is_ok());
	assert!(VoyageProviderImpl::new("rerank-1").is_ok());
	assert!(VoyageProviderImpl::new("rerank-lite-1").is_ok());

	// Test invalid model
	assert!(VoyageProviderImpl::new("invalid-model").is_err());
}

#[test]
fn test_voyage_model_validation() {
	let models = [
		"rerank-3",
		"rerank-3-lite",
		"rerank-2.5",
		"rerank-2.5-lite",
		"rerank-2",
		"rerank-2-lite",
		"rerank-1",
		"rerank-lite-1",
	];
	for model in models {
		let provider = VoyageProviderImpl::new(model).unwrap();
		assert!(provider.is_model_supported());
	}
}
