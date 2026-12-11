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

/// The rerank is posted as a bearer request with the Jina body shape. A result
/// that echoes its document keeps that text; one without it is mapped back from
/// the input by index. Results stay in the order the API returned.
#[tokio::test]
#[serial_test::serial]
async fn a_rerank_is_posted_with_the_key_and_documents_come_from_the_reply_or_the_input() {
	let body = serde_json::json!({
		"results": [
			{"index": 2, "document": "echoed c", "relevance_score": 0.9},
			{"index": 0, "relevance_score": 0.4}
		],
		"usage": {"total_tokens": 42}
	});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("JINA_API_KEY", "jina-key");
	let provider = JinaProvider::new("jina-reranker-v3.5").unwrap();

	let response = provider
		.rerank_at(&format!("{}/v1/rerank", mock.base_url()), "query", documents(), Some(2))
		.await
		.unwrap();

	let ranked: Vec<(usize, &str, f64)> = response
		.results
		.iter()
		.map(|r| (r.index, r.document.as_str(), r.relevance_score))
		.collect();
	assert_eq!(ranked, vec![(2, "echoed c", 0.9), (0, "a", 0.4)]);
	assert_eq!(response.total_tokens, 42);

	let request = &mock.requests()[0];
	assert_eq!(request.method, "POST");
	assert_eq!(request.path, "/v1/rerank");
	assert_eq!(request.header("authorization"), Some("Bearer jina-key"));
	assert_eq!(request.header("content-type"), Some("application/json"));
	assert_eq!(
		serde_json::from_str::<serde_json::Value>(&request.body).unwrap(),
		serde_json::json!({
			"query": "query",
			"documents": ["a", "b", "c"],
			"model": "jina-reranker-v3.5",
			"top_n": 2
		})
	);
}

/// Without a limit `top_n` is left out and a reply without `usage` reports no
/// tokens; a rejected request is an error, and a result with no document and an
/// index that was never sent is an error too, not a panic.
#[tokio::test]
#[serial_test::serial]
async fn an_unlimited_rerank_omits_top_n_and_bad_replies_are_errors() {
	let mock = MockHttp::start(vec![
		(200, serde_json::json!({"results": []}).to_string()),
		(400, serde_json::json!({"detail": "bad request"}).to_string()),
		(
			200,
			serde_json::json!({"results": [{"index": 3, "relevance_score": 0.5}]}).to_string(),
		),
		(
			200,
			serde_json::json!({"results": [{"index": 3, "document": "echoed", "relevance_score": 0.5}]}).to_string(),
		),
	]);
	let _env = EnvGuard::new().set("JINA_API_KEY", "jina-key");
	let provider = JinaProvider::new("jina-reranker-v3.5").unwrap();
	let endpoint = format!("{}/v1/rerank", mock.base_url());

	let response = provider.rerank_at(&endpoint, "query", documents(), None).await.unwrap();
	assert!(response.results.is_empty());
	assert_eq!(response.total_tokens, 0);
	let sent: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).unwrap();
	assert!(sent.get("top_n").is_none());

	let error = provider
		.rerank_at(&endpoint, "query", documents(), None)
		.await
		.unwrap_err();
	assert!(
		error.to_string().contains("Jina API error") && error.to_string().contains("bad request"),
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

	// An echoed document does not make an index that was never sent valid.
	let error = provider
		.rerank_at(&endpoint, "query", documents(), None)
		.await
		.unwrap_err();
	assert!(
		error.to_string().contains("index 3 is outside the 3 documents sent"),
		"{error}"
	);
}

#[test]
fn test_jina_provider_creation() {
	assert!(JinaProvider::new("jina-reranker-v3.5").is_ok());
	assert!(JinaProvider::new("jina-reranker-v3").is_ok());
	assert!(JinaProvider::new("jina-reranker-m0").is_ok());
	assert!(JinaProvider::new("jina-reranker-v2-base-multilingual").is_ok());
	assert!(JinaProvider::new("jina-colbert-v2").is_ok());
	assert!(JinaProvider::new("jina-reranker-v1-base-en").is_err());
	assert!(JinaProvider::new("invalid-model").is_err());
}

#[test]
fn test_jina_model_validation() {
	let models = [
		"jina-reranker-v3.5",
		"jina-reranker-v3",
		"jina-reranker-m0",
		"jina-reranker-v2-base-multilingual",
		"jina-colbert-v2",
	];
	for model in models {
		let provider = JinaProvider::new(model).unwrap();
		assert!(provider.is_model_supported());
	}
}
