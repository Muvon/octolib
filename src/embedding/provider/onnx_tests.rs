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
fn length_order_puts_shortest_first_and_keeps_ties_stable() {
	assert_eq!(length_order(&[3, 1, 2, 1]), vec![1, 3, 2, 0]);
}

#[test]
fn restore_order_returns_vectors_to_their_texts() {
	let lengths = [3, 1, 2];
	let order = length_order(&lengths);
	// Each "vector" holds its text's length, computed in sorted order.
	let sorted: Vec<Vec<f32>> = order.iter().map(|&i| vec![lengths[i] as f32]).collect();
	assert_eq!(restore_order(sorted, &order), vec![vec![3.0], vec![1.0], vec![2.0]]);
}

/// The process keeps the memory of its largest run, so no mix of texts may
/// build a run above the limits.
#[test]
fn no_run_exceeds_the_row_or_the_attention_limit() {
	let mixed: Vec<usize> = (1..=MAX_SEQ_LEN).collect();
	for lengths in [
		vec![],
		vec![1],
		vec![MAX_SEQ_LEN],
		vec![MAX_SEQ_LEN; 256],
		vec![256; 256],
		vec![1; 256],
		mixed,
	] {
		let runs = runs(&lengths);
		let covered: Vec<usize> = runs.iter().cloned().flatten().collect();
		assert_eq!(
			covered,
			(0..lengths.len()).collect::<Vec<_>>(),
			"every text runs once, in order"
		);
		for run in runs {
			let longest = lengths[run.end - 1];
			assert!(run.len() <= BATCH_SIZE, "{} rows", run.len());
			assert!(
				run.len() * longest * longest <= MAX_RUN_CELLS,
				"{} rows of {longest}",
				run.len()
			);
		}
	}
}

#[test]
fn a_run_is_filled_up_to_each_limit_before_the_next_one_starts() {
	// 90 is the longest text of which a full batch fits the attention limit.
	assert_eq!(runs(&[90; 33]), vec![0..32, 32..33]);
	assert_eq!(runs(&[91; 33]), vec![0..31, 31..33]);
	assert_eq!(runs(&[256; 5]), vec![0..4, 4..5]);
	assert_eq!(runs(&[MAX_SEQ_LEN; 2]), vec![0..1, 1..2]);
}

/// A tokenizer that makes one token of each word.
fn word_tokenizer() -> Tokenizer {
	use tokenizers::models::wordlevel::WordLevel;
	use tokenizers::pre_tokenizers::whitespace::Whitespace;

	let vocab = [("[UNK]".to_string(), 0u32)].into_iter().collect();
	let model = WordLevel::builder()
		.vocab(vocab)
		.unk_token("[UNK]".to_string())
		.build()
		.unwrap();
	let mut tokenizer = Tokenizer::new(model);
	tokenizer.with_pre_tokenizer(Some(Whitespace {}));
	tokenizer
}

#[test]
fn tokens_are_counted_whatever_padding_and_truncation_the_repo_declares() {
	use tokenizers::{PaddingParams, PaddingStrategy, TruncationParams};

	let mut declared = word_tokenizer();
	declared.with_padding(Some(PaddingParams {
		strategy: PaddingStrategy::Fixed(16),
		..Default::default()
	}));
	declared
		.with_truncation(Some(TruncationParams {
			max_length: 16,
			..Default::default()
		}))
		.unwrap();
	count_whole_texts(&mut declared);
	for tokenizer in [word_tokenizer(), declared] {
		for words in [0, 1, 16, 17, 100, MAX_SEQ_LEN] {
			assert_eq!(token_count(&tokenizer, &"word ".repeat(words)).unwrap(), words);
		}
		// The session reads no more than its window.
		assert_eq!(
			token_count(&tokenizer, &"word ".repeat(MAX_SEQ_LEN + 1)).unwrap(),
			MAX_SEQ_LEN
		);
	}
}

#[test]
fn splits_bare_repo() {
	let (repo, revision, file) = split_model_string("muvon/octomind-embed");
	assert_eq!(repo, "muvon/octomind-embed");
	assert_eq!(revision, None);
	assert_eq!(file, None);
}

#[test]
fn splits_pinned_graph() {
	let (repo, revision, file) = split_model_string("muvon/octomind-embed#onnx/model_quantized.onnx");
	assert_eq!(repo, "muvon/octomind-embed");
	assert_eq!(revision, None);
	assert_eq!(file.as_deref(), Some("onnx/model_quantized.onnx"));
}

#[test]
fn splits_pinned_revision() {
	let (repo, revision, file) = split_model_string("muvon/octomind-embed@0751f83a");
	assert_eq!(repo, "muvon/octomind-embed");
	assert_eq!(revision.as_deref(), Some("0751f83a"));
	assert_eq!(file, None);
}

#[test]
fn splits_pinned_revision_and_graph() {
	let (repo, revision, file) = split_model_string("muvon/octomind-embed@0751f83a#onnx/model.onnx");
	assert_eq!(repo, "muvon/octomind-embed");
	assert_eq!(revision.as_deref(), Some("0751f83a"));
	assert_eq!(file.as_deref(), Some("onnx/model.onnx"));
}

#[test]
fn trims_whitespace_around_parts() {
	let (repo, revision, file) = split_model_string("  muvon/octomind-embed @ 0751f83a # onnx/model.onnx ");
	assert_eq!(repo, "muvon/octomind-embed");
	assert_eq!(revision.as_deref(), Some("0751f83a"));
	assert_eq!(file.as_deref(), Some("onnx/model.onnx"));
}

#[test]
fn quantized_graph_is_preferred_over_fp32() {
	// Probe order decides which graph a repo publishing both ends up using.
	let quantized = GRAPH_CANDIDATES
		.iter()
		.position(|c| *c == "onnx/model_quantized.onnx")
		.expect("quantized candidate present");
	let fp32 = GRAPH_CANDIDATES
		.iter()
		.position(|c| *c == "onnx/model.onnx")
		.expect("fp32 candidate present");
	assert!(quantized < fp32, "quantized graph must be probed before fp32");
}
