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

/// The rerank is posted as a bearer request with the Mixedbread body shape
/// (`input`, not `documents`), the results keep the order the API returned, and
/// each one carries the document it scored, looked up by index.
#[tokio::test]
#[serial_test::serial]
async fn a_rerank_is_posted_with_the_key_and_documents_are_mapped_back_by_index() {
	let body = serde_json::json!({
		"data": [
			{"index": 2, "score": 0.9},
			{"index": 0, "score": 0.4}
		],
		"usage": {"total_tokens": 42}
	});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let _env = EnvGuard::new().set("MXBAI_API_KEY", "mxbai-key");
	let provider = MixedbreadProvider::new("mxbai-rerank-large-v2").unwrap();

	let response = provider
		.rerank_at(
			&format!("{}/v1/reranking", mock.base_url()),
			"query",
			documents(),
			Some(2),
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
	assert_eq!(request.path, "/v1/reranking");
	assert_eq!(request.header("authorization"), Some("Bearer mxbai-key"));
	assert_eq!(request.header("content-type"), Some("application/json"));
	assert_eq!(
		serde_json::from_str::<serde_json::Value>(&request.body).unwrap(),
		serde_json::json!({
			"model": "mxbai-rerank-large-v2",
			"query": "query",
			"input": ["a", "b", "c"],
			"top_k": 2
		})
	);
}

/// Without a limit `top_k` is left out and a reply without `usage` reports no
/// tokens; a rejected request is an error, and an index that was never sent is
/// an error too, not a panic.
#[tokio::test]
#[serial_test::serial]
async fn an_unlimited_rerank_omits_top_k_and_bad_replies_are_errors() {
	let mock = MockHttp::start(vec![
		(200, serde_json::json!({"data": []}).to_string()),
		(401, serde_json::json!({"detail": "unauthorized"}).to_string()),
		(
			200,
			serde_json::json!({"data": [{"index": 3, "score": 0.5}]}).to_string(),
		),
	]);
	let _env = EnvGuard::new().set("MXBAI_API_KEY", "mxbai-key");
	let provider = MixedbreadProvider::new("mxbai-rerank-large-v2").unwrap();
	let endpoint = format!("{}/v1/reranking", mock.base_url());

	let response = provider.rerank_at(&endpoint, "query", documents(), None).await.unwrap();
	assert!(response.results.is_empty());
	assert_eq!(response.total_tokens, 0);
	let sent: serde_json::Value = serde_json::from_str(&mock.requests()[0].body).unwrap();
	assert!(sent.get("top_k").is_none());

	let error = provider
		.rerank_at(&endpoint, "query", documents(), None)
		.await
		.unwrap_err();
	assert!(
		error.to_string().contains("Mixedbread API error") && error.to_string().contains("unauthorized"),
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
}

#[test]
fn test_mixedbread_provider_creation() {
	assert!(MixedbreadProvider::new("mixedbread-ai/mxbai-rerank-v3.1-listwise").is_ok());
	assert!(MixedbreadProvider::new("mxbai-rerank-large-v2").is_ok());
	assert!(MixedbreadProvider::new("mxbai-rerank-base-v2").is_err());
	assert!(MixedbreadProvider::new("invalid-model").is_err());
}

#[test]
fn test_mixedbread_model_validation() {
	let models = ["mixedbread-ai/mxbai-rerank-v3.1-listwise", "mxbai-rerank-large-v2"];
	for model in models {
		let provider = MixedbreadProvider::new(model).unwrap();
		assert!(provider.is_model_supported());
	}
}
