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

use crate::embedding::*;

#[test]
fn test_count_tokens() {
	let text = "Hello, world!";
	let count = count_tokens(text);
	assert!(count > 0);
	assert!(count < 10); // Should be a small number for this short text
}

#[test]
fn test_split_texts_into_batches() {
	let texts = vec![
		"Short text".to_string(),
		"Another short text".to_string(),
		"Yet another text".to_string(),
	];

	let batches = split_texts_into_token_limited_batches(texts, 2, 1000);

	// Should split into 2 batches: [2 texts, 1 text]
	assert_eq!(batches.len(), 2);
	assert_eq!(batches[0].len(), 2);
	assert_eq!(batches[1].len(), 1);
}

#[test]
fn test_truncate_output() {
	let long_text = "This is a test. ".repeat(100);
	let truncated = truncate_output(&long_text, 50);

	// Should be truncated and contain truncation message
	assert!(truncated.contains("[Output truncated"));
	assert!(truncated.len() < long_text.len());
}

#[test]
fn test_truncate_output_multibyte_boundary() {
	// Byte 150 (max_tokens * 3) falls inside a 3-byte character
	let long_text = format!("a{}", "€".repeat(200));
	let truncated = truncate_output(&long_text, 50);

	assert!(truncated.starts_with(&format!("a{}\n", "€".repeat(49))));
	assert!(truncated.contains("[Output truncated"));
}

#[test]
fn test_truncate_output_no_limit() {
	let text = "This is a test.";
	let result = truncate_output(text, 0); // 0 means no limit

	assert_eq!(result, text);
}

#[tokio::test]
async fn test_basic_embedding_generation() {
	// This test will only run if API keys are available
	let result = generate_embeddings("Hello, world!", "jina", "jina-embeddings-v4").await;

	match result {
		Ok(embeddings) => {
			assert!(!embeddings.is_empty());
			println!("Generated embedding with {} dimensions", embeddings.len());
		}
		Err(e) => {
			// Expected if no API key is set
			println!("Embedding generation failed (expected without API key): {}", e);
		}
	}
}

#[tokio::test]
async fn test_batch_embedding_generation() {
	let texts = vec!["First document".to_string(), "Second document".to_string()];

	let result = generate_embeddings_batch(texts, "jina", "jina-embeddings-v4", InputType::Document, 16, 100_000).await;

	match result {
		Ok(embeddings) => {
			assert_eq!(embeddings.len(), 2);
			println!("Generated {} embeddings", embeddings.len());
		}
		Err(e) => {
			// Expected if no API key is set
			println!("Batch embedding generation failed (expected without API key): {}", e);
		}
	}
}
/// The high-level helper builds the provider from its provider:model string
/// and hands back the single vector the configured server returned.
#[tokio::test]
#[serial_test::serial]
async fn the_high_level_helper_returns_the_vector_from_the_configured_local_server() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let body = serde_json::json!({"data": [{"index": 0, "embedding": [0.5, 0.25]}]});
	let mock = MockHttp::start(vec![(200, body.to_string())]);
	let url = format!("{}/v1/embeddings", mock.base_url());
	let _env = EnvGuard::new().set("LOCAL_EMBED_API_URL", url);

	let vector = generate_embeddings("hello", "local", "mod-helper-model").await.unwrap();
	assert_eq!(vector, vec![0.5_f32, 0.25]);
}

/// A batch larger than the count limit is sent as several requests and the
/// vectors come back concatenated in input order.
#[tokio::test]
#[serial_test::serial]
async fn a_batch_is_split_by_count_and_concatenated_in_input_order() {
	use crate::test_support::env::EnvGuard;
	use crate::test_support::mock_http::MockHttp;
	let probe = serde_json::json!({"data": [{"index": 0, "embedding": [1.0, 0.0]}]});
	let first = serde_json::json!({"data": [
		{"index": 0, "embedding": [1.0, 0.0]},
		{"index": 1, "embedding": [2.0, 0.0]}
	]});
	let second = serde_json::json!({"data": [{"index": 0, "embedding": [3.0, 0.0]}]});
	let mock = MockHttp::start(vec![
		(200, probe.to_string()),
		(200, first.to_string()),
		(200, second.to_string()),
	]);
	let url = format!("{}/v1/embeddings", mock.base_url());
	let _env = EnvGuard::new().set("LOCAL_EMBED_API_URL", url);

	let vectors = generate_embeddings_batch(
		vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
		"local",
		"mod-batch-model",
		InputType::None,
		2,
		100_000,
	)
	.await
	.unwrap();
	assert_eq!(vectors, vec![vec![1.0_f32, 0.0], vec![2.0, 0.0], vec![3.0, 0.0]]);

	let requests = mock.requests();
	// The dimension probe, then the two batches.
	assert_eq!(requests.len(), 3);
	let inputs: Vec<serde_json::Value> = requests
		.iter()
		.map(|request| serde_json::from_str::<serde_json::Value>(&request.body).unwrap()["input"].clone())
		.collect();
	assert_eq!(inputs[1], serde_json::json!(["a", "b"]));
	assert_eq!(inputs[2], serde_json::json!(["c"]));
}
