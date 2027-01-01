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

#[tokio::test]
async fn test_empty_model_rejected() {
	// Rejected before any network probe, so this is safe offline.
	assert!(LocalEmbeddingProvider::new("").await.is_err());
}

static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
#[serial_test::serial]
async fn test_api_url_default() {
	let _guard = ENV_LOCK.lock().await;
	std::env::remove_var(LOCAL_EMBED_API_URL_ENV);
	assert_eq!(
		LocalEmbeddingProvider::api_url(),
		"http://localhost:11434/v1/embeddings"
	);
}

#[tokio::test]
#[serial_test::serial]
async fn retries_a_rate_limited_embedding_request_without_replaying_success() {
	use serde_json::Value;
	use tokio::io::{AsyncReadExt, AsyncWriteExt};
	let _guard = ENV_LOCK.lock().await;
	let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
	let url = format!("http://{}/v1/embeddings", listener.local_addr().unwrap());
	let previous = std::env::var_os(LOCAL_EMBED_API_URL_ENV);
	std::env::set_var(LOCAL_EMBED_API_URL_ENV, &url);
	let server = tokio::spawn(async move {
		let mut inputs = Vec::new();
		for status in [200, 429, 200] {
			let (mut stream, _) = listener.accept().await.unwrap();
			let mut request = Vec::new();
			let mut buf = [0; 4096];
			loop {
				let n = stream.read(&mut buf).await.unwrap();
				assert!(n > 0);
				request.extend_from_slice(&buf[..n]);
				if let Some(offset) = request.windows(4).position(|s| s == b"\r\n\r\n") {
					let header = String::from_utf8_lossy(&request[..offset]).to_lowercase();
					let len: usize = header
						.lines()
						.find_map(|l| l.strip_prefix("content-length: "))
						.unwrap()
						.parse()
						.unwrap();
					if request.len() >= offset + 4 + len {
						inputs.push(
							serde_json::from_slice::<Value>(&request[offset + 4..offset + 4 + len]).unwrap()["input"]
								.clone(),
						);
						break;
					}
				}
			}
			let body = if status == 429 {
				r#"{"error":{"code":"rate_limit_exceeded","message":"Please try again in 1ms."}}"#
			} else {
				r#"{"data":[{"index":0,"embedding":[1.0,0.0]}],"usage":{"total_tokens":1}}"#
			};
			let response = format!("HTTP/1.1 {status} Test\r\nContent-Type: application/json\r\nRetry-After-Ms: 1\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",body.len());
			stream.write_all(response.as_bytes()).await.unwrap();
		}
		inputs
	});
	let provider = LocalEmbeddingProvider {
		model_name: "fixture".into(),
		dimension: 2,
	};
	let first = provider
		.generate_embeddings_batch(vec!["first".into()], InputType::None)
		.await;
	let second = provider
		.generate_embeddings_batch(vec!["second".into()], InputType::None)
		.await;
	match previous {
		Some(value) => std::env::set_var(LOCAL_EMBED_API_URL_ENV, value),
		None => std::env::remove_var(LOCAL_EMBED_API_URL_ENV),
	}
	assert!(first.is_ok(), "{first:?}");
	assert!(second.is_ok(), "{second:?}");
	assert_eq!(
		server.await.unwrap(),
		vec![json!(["first"]), json!(["second"]), json!(["second"])]
	);
}
/// A batch goes to the configured endpoint with the input-type prefix, and the
/// vectors come back in index order however the server ordered them.
#[tokio::test]
#[serial_test::serial]
async fn a_batch_is_sent_to_the_configured_endpoint_and_returned_in_index_order() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let body = serde_json::json!({"data": [
		{"index": 1, "embedding": [3.0, 4.0]},
		{"index": 0, "embedding": [1.0, 2.0]}
	]});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let url = format!("{}/v1/embeddings", mock.base_url());
	let _env = EnvGuard::new()
		.set(LOCAL_EMBED_API_URL_ENV, url)
		.remove(LOCAL_EMBED_API_KEY_ENV);

	let provider = LocalEmbeddingProvider {
		model_name: "nomic-embed".to_owned(),
		dimension: 2,
	};
	let (vectors, usage) = provider
		.generate_embeddings_batch(vec!["first".to_owned(), "second".to_owned()], InputType::Query)
		.await
		.unwrap();
	assert_eq!(vectors, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
	// Local servers are unpriced; the token count is a tiktoken estimate.
	assert!(usage.cost.is_none());
	assert!(usage.input_tokens > 0);

	let request = &mock.requests()[0];
	assert_eq!(request.path, "/v1/embeddings");
	let sent: serde_json::Value = serde_json::from_str(&request.body).unwrap();
	assert_eq!(sent["model"], "nomic-embed");
	let prefix = crate::embedding::constants::QUERY_PREFIX;
	assert_eq!(
		sent["input"],
		serde_json::json!([format!("{prefix}first"), format!("{prefix}second")])
	);
	// A server that needs no key is not sent one.
	assert!(request.header("authorization").is_none());
}

/// A configured key is sent as a bearer token.
#[tokio::test]
#[serial_test::serial]
async fn a_configured_key_is_sent_as_a_bearer_token() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let body = serde_json::json!({"data": [{"index": 0, "embedding": [1.0]}]});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let url = format!("{}/v1/embeddings", mock.base_url());
	let _env = EnvGuard::new()
		.set(LOCAL_EMBED_API_URL_ENV, url)
		.set(LOCAL_EMBED_API_KEY_ENV, "local-key");

	let provider = LocalEmbeddingProvider {
		model_name: "nomic-embed".to_owned(),
		dimension: 1,
	};
	let (vector, _) = provider.generate_embedding("hello").await.unwrap();
	assert_eq!(vector, vec![1.0]);
	assert_eq!(mock.requests()[0].header("authorization"), Some("Bearer local-key"));
}

/// An empty batch is answered without touching the server.
#[tokio::test]
#[serial_test::serial]
async fn an_empty_batch_never_reaches_the_server() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(200, "{}".to_string())]);
	let url = format!("{}/v1/embeddings", mock.base_url());
	let _env = EnvGuard::new().set(LOCAL_EMBED_API_URL_ENV, url);

	let provider = LocalEmbeddingProvider {
		model_name: "nomic-embed".to_owned(),
		dimension: 2,
	};
	let (vectors, usage) = provider
		.generate_embeddings_batch(Vec::new(), InputType::None)
		.await
		.unwrap();
	assert!(vectors.is_empty());
	assert_eq!(usage.input_tokens, 0);
	assert!(mock.requests().is_empty());
}

/// A reply that is not an embedding response, and one with no vector in it,
/// are errors: never a silently empty result.
#[tokio::test]
#[serial_test::serial]
async fn a_reply_without_embeddings_is_an_error() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let mock = MockHttp::start(vec![(200, "{\"error\":\"model not loaded\"}".to_string())]);
	let url = format!("{}/v1/embeddings", mock.base_url());
	let _env = EnvGuard::new().set(LOCAL_EMBED_API_URL_ENV, url);

	let provider = LocalEmbeddingProvider {
		model_name: "nomic-embed".to_owned(),
		dimension: 2,
	};
	let error = provider.generate_embedding("hello").await.unwrap_err();
	assert!(
		error.to_string().contains("Failed to parse local embedding response"),
		"{error}"
	);

	let mock = MockHttp::start(vec![(200, "{\"data\":[]}".to_string())]);
	let url = format!("{}/v1/embeddings", mock.base_url());
	let _env = EnvGuard::new().set(LOCAL_EMBED_API_URL_ENV, url);
	let error = provider.generate_embedding("hello").await.unwrap_err();
	assert!(error.to_string().contains("No embedding returned"), "{error}");
}

/// The dimension is learned from one probe and reused for every later
/// construction of the same endpoint and model.
#[tokio::test]
#[serial_test::serial]
async fn the_probed_dimension_is_learned_once_per_endpoint_and_model() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let body = serde_json::json!({"data": [{"index": 0, "embedding": [1.0, 2.0, 3.0]}]});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let url = format!("{}/v1/embeddings", mock.base_url());
	let _env = EnvGuard::new().set(LOCAL_EMBED_API_URL_ENV, url);

	let first = LocalEmbeddingProvider::new("probe-model").await.unwrap();
	assert_eq!(first.get_dimension(), 3);
	assert!(first.is_model_supported());
	let second = LocalEmbeddingProvider::new("probe-model").await.unwrap();
	assert_eq!(second.get_dimension(), 3);
	// The second construction answered from the cache.
	assert_eq!(mock.requests().len(), 1);
}

/// A server that answers the probe with an empty vector cannot size a vector
/// store, so construction fails with that reason.
#[tokio::test]
#[serial_test::serial]
async fn a_zero_length_probe_is_refused() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let body = serde_json::json!({"data": [{"index": 0, "embedding": []}]});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let url = format!("{}/v1/embeddings", mock.base_url());
	let _env = EnvGuard::new().set(LOCAL_EMBED_API_URL_ENV, url);

	let error = match LocalEmbeddingProvider::new("empty-model").await {
		Ok(_) => panic!("a zero-length probe must be refused"),
		Err(error) => error,
	};
	assert!(error.to_string().contains("zero-length embedding"), "{error}");
}

#[test]
#[serial_test::serial]
fn a_blank_api_url_falls_back_to_the_default() {
	use crate::test_support::env::EnvGuard;
	for blank in ["", "  "] {
		let _env = EnvGuard::new().set(LOCAL_EMBED_API_URL_ENV, blank);
		assert_eq!(LocalEmbeddingProvider::api_url(), LOCAL_EMBED_API_URL);
	}
}
