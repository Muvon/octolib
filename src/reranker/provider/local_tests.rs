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

#[test]
fn test_provider_creation() {
	assert!(LocalRerankerProvider::new("bge-reranker-v2-m3").is_ok());
	assert!(LocalRerankerProvider::new("any-model-name").is_ok());
	assert!(LocalRerankerProvider::new("").is_err());
}

#[test]
#[serial_test::serial]
fn test_api_url_default() {
	std::env::remove_var(LOCAL_RERANK_API_URL_ENV);
	assert_eq!(LocalRerankerProvider::api_url(), "http://localhost:8012/v1/rerank");
}

#[test]
fn test_is_model_supported() {
	let provider = LocalRerankerProvider::new("bge-reranker-v2-m3").unwrap();
	assert!(provider.is_model_supported());
}
/// A rerank goes to the configured endpoint and comes back best first, with
/// each result carrying the document it scored.
#[tokio::test]
#[serial_test::serial]
async fn a_rerank_is_sent_to_the_configured_endpoint_and_returned_best_first() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let body = serde_json::json!({"results": [
		{"index": 1, "relevance_score": 0.25},
		{"index": 2, "relevance_score": 0.9},
		{"index": 0, "relevance_score": 0.5}
	], "usage": {"total_tokens": 42}});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let url = format!("{}/v1/rerank", mock.base_url());
	let _env = EnvGuard::new()
		.set(LOCAL_RERANK_API_URL_ENV, url)
		.remove(LOCAL_RERANK_API_KEY_ENV);

	let provider = LocalRerankerProvider::new("bge-reranker-v2-m3").unwrap();
	let response = provider
		.rerank(
			"query",
			vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
			None,
			true,
		)
		.await
		.unwrap();
	let ranked: Vec<(usize, &str, f64)> = response
		.results
		.iter()
		.map(|r| (r.index, r.document.as_str(), r.relevance_score))
		.collect();
	assert_eq!(ranked, vec![(2, "c", 0.9), (0, "a", 0.5), (1, "b", 0.25)]);
	assert_eq!(response.total_tokens, 42);

	let request = &mock.requests()[0];
	assert_eq!(request.path, "/v1/rerank");
	let sent: serde_json::Value = serde_json::from_str(&request.body).unwrap();
	assert_eq!(
		sent,
		json!({"model": "bge-reranker-v2-m3", "query": "query", "documents": ["a", "b", "c"]})
	);
	// A server that needs no key is not sent one.
	assert!(request.header("authorization").is_none());
}

/// A requested limit rides as top_n beside the bearer token, and a reply that
/// reports no usage and no score for a result still ranks it.
#[tokio::test]
#[serial_test::serial]
async fn a_requested_limit_rides_as_top_n_and_missing_score_and_usage_default() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let body = serde_json::json!({"results": [{"index": 1}, {"index": 0, "relevance_score": 0.75}]});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let url = format!("{}/v1/rerank", mock.base_url());
	let _env = EnvGuard::new()
		.set(LOCAL_RERANK_API_URL_ENV, url)
		.set(LOCAL_RERANK_API_KEY_ENV, "local-key");

	let provider = LocalRerankerProvider::new("bge-reranker-v2-m3").unwrap();
	let response = provider
		.rerank("query", vec!["a".to_owned(), "b".to_owned()], Some(1), false)
		.await
		.unwrap();
	let ranked: Vec<(usize, &str, f64)> = response
		.results
		.iter()
		.map(|r| (r.index, r.document.as_str(), r.relevance_score))
		.collect();
	assert_eq!(ranked, vec![(0, "a", 0.75), (1, "b", 0.0)]);
	assert_eq!(response.total_tokens, 0);

	let request = &mock.requests()[0];
	let sent: serde_json::Value = serde_json::from_str(&request.body).unwrap();
	assert_eq!(sent["top_n"], 1);
	assert_eq!(request.header("authorization"), Some("Bearer local-key"));
}

/// A server error is reported with its status and what the server said.
#[tokio::test]
#[serial_test::serial]
async fn a_server_error_is_reported_with_its_status_and_body() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(500, "upstream exploded".to_string())]);
	let url = format!("{}/v1/rerank", mock.base_url());
	let _env = EnvGuard::new().set(LOCAL_RERANK_API_URL_ENV, url);

	let provider = LocalRerankerProvider::new("bge-reranker-v2-m3").unwrap();
	let error = provider
		.rerank("query", vec!["a".to_owned()], None, true)
		.await
		.unwrap_err();
	let message = error.to_string();
	assert!(message.contains("500 Internal Server Error"), "{message}");
	assert!(message.contains("upstream exploded"), "{message}");
}

/// A reply that is not a rerank response is an error, not an empty ranking.
#[tokio::test]
#[serial_test::serial]
async fn a_reply_that_is_not_a_rerank_response_is_an_error() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(200, "{\"results\":\"nope\"}".to_string())]);
	let url = format!("{}/v1/rerank", mock.base_url());
	let _env = EnvGuard::new().set(LOCAL_RERANK_API_URL_ENV, url);

	let provider = LocalRerankerProvider::new("bge-reranker-v2-m3").unwrap();
	let error = provider
		.rerank("query", vec!["a".to_owned()], None, true)
		.await
		.unwrap_err();
	assert!(
		error.to_string().contains("Failed to parse local rerank response"),
		"{error}"
	);
}

/// A server that is not listening is reported with the URL that was tried.
#[tokio::test]
#[serial_test::serial]
async fn an_unreachable_server_is_reported_with_the_url_that_was_tried() {
	use crate::test_support::env::EnvGuard;
	let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
	let port = listener.local_addr().unwrap().port();
	drop(listener);
	let url = format!("http://127.0.0.1:{port}/v1/rerank");
	let _env = EnvGuard::new().set(LOCAL_RERANK_API_URL_ENV, &url);

	let provider = LocalRerankerProvider::new("bge-reranker-v2-m3").unwrap();
	let error = provider
		.rerank("query", vec!["a".to_owned()], None, true)
		.await
		.unwrap_err();
	assert!(
		error
			.to_string()
			.contains(&format!("Failed to connect to local rerank server at {url}")),
		"{error}"
	);
}

/// A result that names an index outside the documents sent cannot carry a
/// document the caller passed, so it is an error and not an empty document.
#[tokio::test]
#[serial_test::serial]
async fn a_result_index_outside_the_documents_sent_is_an_error() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let body = serde_json::json!({"results": [{"index": 2, "relevance_score": 0.9}]});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let url = format!("{}/v1/rerank", mock.base_url());
	let _env = EnvGuard::new().set(LOCAL_RERANK_API_URL_ENV, url);

	let provider = LocalRerankerProvider::new("bge-reranker-v2-m3").unwrap();
	let error = provider
		.rerank("query", vec!["a".to_owned(), "b".to_owned()], None, true)
		.await
		.unwrap_err();
	assert!(
		error
			.to_string()
			.contains("Local result index 2 is outside the 2 documents sent"),
		"{error}"
	);
}

#[test]
#[serial_test::serial]
fn a_blank_api_url_falls_back_to_the_default() {
	use crate::test_support::env::EnvGuard;
	for blank in ["", "  "] {
		let _env = EnvGuard::new().set(LOCAL_RERANK_API_URL_ENV, blank);
		assert_eq!(LocalRerankerProvider::api_url(), LOCAL_RERANK_API_URL);
	}
}
