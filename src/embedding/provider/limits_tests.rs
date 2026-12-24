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

use crate::embedding::constants::DOCUMENT_PREFIX;
use std::sync::Mutex;

const SMALL: RequestLimits = RequestLimits {
	input_tokens: 32,
	request_inputs: 3,
	request_tokens: 64,
};

fn tokens(text: &str) -> usize {
	CL100K_BPE.encode_ordinary(text).len()
}

/// Embed `texts` with `vector` standing in for the model, and return the
/// result together with every request that was sent.
async fn embed(
	limits: RequestLimits,
	prefix: Option<&str>,
	texts: &[&str],
	vector: impl Fn(&str) -> Vec<f32>,
) -> (Result<(Vec<Vec<f32>>, EmbeddingUsage)>, Vec<Vec<String>>) {
	let sent = Mutex::new(Vec::new());
	let texts = texts.iter().map(|text| text.to_string()).collect();
	let result = limits
		.embed("text-embedding-3-small", prefix, texts, |batch| {
			let vectors = batch.iter().map(|text| vector(text)).collect();
			let usage = EmbeddingUsage::from_tokens("text-embedding-3-small", batch.len() as u64);
			sent.lock().unwrap().push(batch);
			std::future::ready(Ok((vectors, usage)))
		})
		.await;
	(result, sent.into_inner().unwrap())
}

/// Texts within the limits go out in one request and their vectors come back
/// exactly as the model returned them, not normalized.
#[tokio::test]
async fn texts_within_the_limits_are_sent_and_returned_unchanged() {
	let (result, sent) = embed(SMALL, None, &["one", "two"], |text| vec![text.len() as f32, 7.0]).await;

	let (vectors, usage) = result.unwrap();
	assert_eq!(vectors, vec![vec![3.0, 7.0], vec![3.0, 7.0]]);
	assert_eq!(usage, EmbeddingUsage::from_tokens("text-embedding-3-small", 2));
	assert_eq!(sent, vec![vec!["one".to_owned(), "two".to_owned()]]);
}

/// A long text between two short ones loses no content, keeps its place, and
/// comes back as one unit vector.
#[tokio::test]
async fn a_long_text_is_split_without_loss_and_merged_in_place() {
	let long = "🦀 let café = <|endoftext|>;\n".repeat(40);
	let (result, sent) = embed(SMALL, None, &["first", &long, "last"], |text| match text {
		"first" => vec![1.0, 0.0],
		"last" => vec![0.0, 1.0],
		_ => vec![3.0, 4.0],
	})
	.await;

	let (vectors, usage) = result.unwrap();
	assert_eq!(vectors.len(), 3);
	assert_eq!(vectors[0], vec![1.0, 0.0]);
	assert!((vectors[1][0] - 0.6).abs() < 1e-6 && (vectors[1][1] - 0.8).abs() < 1e-6);
	assert_eq!(vectors[2], vec![0.0, 1.0]);

	let pieces: Vec<String> = sent.concat();
	assert_eq!(pieces[1..pieces.len() - 1].concat(), long);
	assert_eq!(usage.input_tokens, pieces.len() as u64);
	for request in &sent {
		assert!(request.len() <= SMALL.request_inputs);
		assert!(request.iter().map(|text| tokens(text)).sum::<usize>() <= SMALL.request_tokens);
		assert!(request.iter().all(|text| tokens(text) <= SMALL.input_tokens));
	}
}

/// The prefix is added by the request itself, so it is not part of the pieces
/// but still has to fit.
#[tokio::test]
async fn the_prefix_counts_towards_the_input_limit() {
	let text = " a".repeat(SMALL.input_tokens);
	let (_, sent) = embed(SMALL, None, &[&text], |_| vec![1.0]).await;
	assert_eq!(sent.concat().len(), 1);

	let (_, sent) = embed(SMALL, Some(DOCUMENT_PREFIX), &[&text], |_| vec![1.0]).await;
	let pieces = sent.concat();
	assert!(pieces.len() > 1);
	assert_eq!(pieces.concat(), text);
	assert!(pieces
		.iter()
		.all(|piece| tokens(&format!("{DOCUMENT_PREFIX}{piece}")) <= SMALL.input_tokens));
}

#[tokio::test]
async fn no_texts_send_no_request() {
	let (result, sent) = embed(SMALL, None, &[], |_| vec![1.0]).await;
	assert!(result.unwrap().0.is_empty());
	assert!(sent.is_empty());
}

#[tokio::test]
async fn a_reply_with_missing_vectors_is_an_error() {
	let error = SMALL
		.embed("some-model", None, vec!["one".to_owned()], |_| {
			std::future::ready(Ok((Vec::new(), EmbeddingUsage::from_tokens("some-model", 1))))
		})
		.await
		.unwrap_err();
	assert_eq!(error.to_string(), "some-model returned 0 embeddings for 1 inputs");
}

#[test]
fn a_text_is_cut_after_a_line_break_near_the_middle() {
	assert_eq!(cut_point("aaaa\nbbbbbbb"), 5);
	// The only line break is too close to the start to give two useful halves.
	assert_eq!(cut_point("a\nbbbbbbbbbb"), 6);
	assert_eq!(cut_point("aaaaaaaaaa"), 5);
}

#[test]
fn a_limit_below_one_character_is_an_error_instead_of_a_loop() {
	let limits = RequestLimits {
		input_tokens: 0,
		..RequestLimits::UNLIMITED
	};
	assert!(limits.split("a", "").is_err());
}

#[test]
fn merging_weighs_each_piece_by_its_tokens() {
	let merged = merge(vec![(vec![1.0, 0.0], 3), (vec![0.0, 1.0], 4)]).unwrap();
	assert!((merged[0] - 0.6).abs() < 1e-6 && (merged[1] - 0.8).abs() < 1e-6);
}

#[test]
fn merging_rejects_vectors_without_a_direction_or_a_common_dimension() {
	assert!(merge(vec![(vec![1.0], 1), (vec![-1.0], 1)]).is_err());
	assert!(merge(vec![(vec![1.0], 1), (vec![1.0, 0.0], 1)]).is_err());
}
