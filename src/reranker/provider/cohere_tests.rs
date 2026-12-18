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

/// The rerank is posted as a bearer request with the Cohere body shape, the
/// results keep the order the API returned, and each one carries the document
/// it scored, looked up by index. Cohere reports no tokens.
#[tokio::test]
#[serial_test::serial]
async fn a_rerank_is_posted_with_the_key_and_documents_are_mapped_back_by_index() {
	let body = serde_json::json!({
		"results": [
			{"index": 2, "relevance_score": 0.7},
			{"index": 0, "relevance_score": 0.2}
		]
	});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("COHERE_API_KEY", "cohere-key");
	let provider = CohereProvider::new("rerank-v4.0-pro").unwrap();

	let response = provider
		.rerank_at(&format!("{}/v2/rerank", mock.base_url()), "query", documents(), Some(1))
		.await
		.unwrap();

	let ranked: Vec<(usize, &str, f64)> = response
		.results
		.iter()
		.map(|r| (r.index, r.document.as_str(), r.relevance_score))
		.collect();
	assert_eq!(ranked, vec![(2, "c", 0.7), (0, "a", 0.2)]);
	assert_eq!(response.total_tokens, 0);

	let request = &mock.requests()[0];
	assert_eq!(request.method, "POST");
	assert_eq!(request.path, "/v2/rerank");
	assert_eq!(request.header("authorization"), Some("Bearer cohere-key"));
	assert_eq!(request.header("content-type"), Some("application/json"));
	assert_eq!(
		serde_json::from_str::<serde_json::Value>(&request.body).unwrap(),
		serde_json::json!({
			"query": "query",
			"documents": ["a", "b", "c"],
			"model": "rerank-v4.0-pro",
			"top_n": 1
		})
	);
}

/// Without a limit `top_n` is left out; a rejected request is an error, and an
/// index that was never sent is an error too, not a panic.
#[tokio::test]
#[serial_test::serial]
async fn an_unlimited_rerank_omits_top_n_and_bad_replies_are_errors() {
	let mock = MockHttp::start(vec![
		(200, serde_json::json!({"results": []}).to_string()),
		(400, serde_json::json!({"message": "invalid request"}).to_string()),
		(
			200,
			serde_json::json!({"results": [{"index": 3, "relevance_score": 0.5}]}).to_string(),
		),
	]);
	let _env = EnvGuard::new().set("COHERE_API_KEY", "cohere-key");
	let provider = CohereProvider::new("rerank-english-v3.0").unwrap();
	let endpoint = format!("{}/v1/rerank", mock.base_url());

	let response = provider.rerank_at(&endpoint, "query", documents(), None).await.unwrap();
	assert!(response.results.is_empty());
	let sent: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).unwrap();
	assert!(sent.get("top_n").is_none());
	assert_eq!(sent["model"], "rerank-english-v3.0");

	let error = provider
		.rerank_at(&endpoint, "query", documents(), None)
		.await
		.unwrap_err();
	assert!(
		error.to_string().contains("Cohere API error") && error.to_string().contains("invalid request"),
		"{error}"
	);

	let error = provider
		.rerank_at(&endpoint, "query", documents(), None)
		.await
		.unwrap_err();
	// The first index that was never sent is the boundary: it is an error,
	// while the last one sent maps to its document.
	assert!(
		error.to_string().contains("index 3 is outside the 3 documents sent"),
		"{error}"
	);

	// With no documents sent at all, any index is outside.
	let error = provider
		.rerank_at(&endpoint, "query", Vec::new(), None)
		.await
		.unwrap_err();
	assert!(
		error.to_string().contains("index 3 is outside the 0 documents sent"),
		"{error}"
	);
}

#[test]
fn test_cohere_provider_creation() {
	assert!(CohereProvider::new("rerank-v4.0-pro").is_ok());
	assert!(CohereProvider::new("rerank-v4.0-fast").is_ok());
	assert!(CohereProvider::new("rerank-english-v3.0").is_ok());
	assert!(CohereProvider::new("rerank-multilingual-v3.0").is_ok());
	assert!(CohereProvider::new("rerank-v3.5").is_ok());
	assert!(CohereProvider::new("invalid-model").is_err());
	// Removed deprecated v2 models
	assert!(CohereProvider::new("rerank-english-v2.0").is_err());
	assert!(CohereProvider::new("rerank-multilingual-v2.0").is_err());
}

#[test]
fn test_cohere_v4_endpoint_routing() {
	let v4_pro = CohereProvider::new("rerank-v4.0-pro").unwrap();
	assert!(v4_pro.is_v4_model());

	let v4_fast = CohereProvider::new("rerank-v4.0-fast").unwrap();
	assert!(v4_fast.is_v4_model());

	let v3 = CohereProvider::new("rerank-english-v3.0").unwrap();
	assert!(!v3.is_v4_model());
}

#[test]
fn test_cohere_model_validation() {
	let models = [
		"rerank-v4.0-pro",
		"rerank-v4.0-fast",
		"rerank-english-v3.0",
		"rerank-multilingual-v3.0",
		"rerank-v3.5",
	];
	for model in models {
		let provider = CohereProvider::new(model).unwrap();
		assert!(provider.is_model_supported());
	}
}

#[tokio::test]
#[serial_test::serial]
async fn blank_api_key_is_treated_as_unset() {
	let mock = crate::test_support::mock_http::MockHttp::start(vec![]);
	let provider = CohereProvider::new("rerank-english-v3.0").unwrap();
	for blank in ["", "  \t "] {
		let _env = crate::test_support::env::EnvGuard::new().set("COHERE_API_KEY", blank);
		let error = provider
			.rerank_at(
				&format!("{}/v2/rerank", mock.base_url()),
				"query",
				vec!["doc".to_owned()],
				None,
			)
			.await
			.unwrap_err();
		assert!(
			error
				.to_string()
				.contains("COHERE_API_KEY environment variable not set"),
			"blank={blank:?}: {error}"
		);
	}
	assert!(mock.requests().is_empty());
}
