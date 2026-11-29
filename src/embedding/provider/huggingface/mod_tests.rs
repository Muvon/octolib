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

use super::model_load_lock;
use std::sync::Arc;

// One decoder layer with unprefixed checkpoint keys exercises the production loader
// and KV cache without downloading or retaining multi-gigabyte model weights.
fn tiny_qwen(architecture: &str) -> super::HuggingFaceModel {
	use super::{DType, Device, Tensor};
	use std::collections::HashMap;
	use tokenizers::{models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace, Tokenizer};

	let config = serde_json::json!({
		"architectures": [architecture], "vocab_size": 8, "hidden_size": 8, "intermediate_size": 8,
		"num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 8,
		"attention_bias": false, "max_position_embeddings": 16, "sliding_window": 16, "max_window_layers": 0,
		"tie_word_embeddings": false, "rope_theta": 10000.0, "rms_norm_eps": 1e-6,
		"use_sliding_window": false, "hidden_act": "silu"
	});
	let device = Device::Cpu;
	let matrix = Tensor::eye(8, DType::F32, &device).unwrap();
	let norm = Tensor::ones(8, DType::F32, &device).unwrap();
	let mut weights = HashMap::from([
		("embed_tokens.weight".into(), matrix.clone()),
		("norm.weight".into(), norm.clone()),
	]);
	for name in [
		"self_attn.q_proj",
		"self_attn.k_proj",
		"self_attn.v_proj",
		"self_attn.o_proj",
		"mlp.gate_proj",
		"mlp.up_proj",
		"mlp.down_proj",
	] {
		weights.insert(format!("layers.0.{name}.weight"), matrix.clone());
	}
	for name in ["input_layernorm", "post_attention_layernorm"] {
		weights.insert(format!("layers.0.{name}.weight"), norm.clone());
	}
	if architecture == "Qwen2Model" {
		for name in ["q_proj", "k_proj", "v_proj"] {
			weights.insert(
				format!("layers.0.self_attn.{name}.bias"),
				Tensor::zeros_like(&norm).unwrap(),
			);
		}
	} else {
		for name in ["q_norm", "k_norm"] {
			weights.insert(format!("layers.0.self_attn.{name}.weight"), norm.clone());
		}
	}

	let vocab = ["<unk>", "alpha", "beta"]
		.into_iter()
		.enumerate()
		.map(|(i, token)| (token.to_owned(), i as u32))
		.collect();
	let mut tokenizer = Tokenizer::new(
		WordLevel::builder()
			.vocab(vocab)
			.unk_token("<unk>".into())
			.build()
			.unwrap(),
	);
	tokenizer.with_pre_tokenizer(Some(Whitespace));
	let architecture = super::ModelArchitecture::from_config(&serde_json::from_value(config.clone()).unwrap()).unwrap();
	super::HuggingFaceModel {
		backend: super::HuggingFaceModel::load_backend(architecture, &config.to_string(), weights, &device).unwrap(),
		tokenizer: Arc::new(tokenizer),
		device,
		revision: "fixture".into(),
	}
}

#[test]
fn qwen2_loads_and_encodes() {
	let embedding = tiny_qwen("Qwen2Model").encode("alpha beta").unwrap();
	assert_eq!(embedding.len(), 8);
	assert!(embedding.iter().all(|value| value.is_finite()));
}

#[test]
fn qwen3_batch_embeddings_match_single_inputs() {
	let model = tiny_qwen("Qwen3Model");
	let texts = ["alpha beta".to_owned(), "beta alpha alpha".to_owned()];
	let singles: Vec<_> = texts.iter().map(|text| model.encode(text).unwrap()).collect();
	assert_ne!(singles[0], singles[1]);
	let batch = model.encode_batch(&texts).unwrap();
	assert_eq!(batch.len(), singles.len());
	for (single, batched) in singles.iter().zip(&batch) {
		assert_eq!(batched.len(), 8);
		assert!(batched.iter().all(|value| value.is_finite()));
		let cosine: f32 = single.iter().zip(batched).map(|(a, b)| a * b).sum();
		assert!(cosine > 0.999, "batch embedding diverged: {cosine}");
	}
}

#[tokio::test]
async fn test_model_load_locks_are_scoped_per_model() {
	let first = model_load_lock("same-model").await;
	let second = model_load_lock("same-model").await;
	let other = model_load_lock("other-model").await;

	assert!(Arc::ptr_eq(&first, &second));
	assert!(!Arc::ptr_eq(&first, &other));

	let first_guard = first.lock().await;
	assert!(second.try_lock().is_err());
	assert!(other.try_lock().is_ok());
	drop(first_guard);
	assert!(second.try_lock().is_ok());
}

#[test]
fn test_roberta_tokenizer_building() {
	// Test that we can build a RoBERTa-style tokenizer using BPE::from_file approach
	use tokenizers::{
		models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel, processors::roberta::RobertaProcessing, Tokenizer,
	};

	// Create temporary files for testing
	let vocab_file = std::env::temp_dir().join("test_vocab.json");
	let merges_file = std::env::temp_dir().join("test_merges.txt");

	// Write test vocab - must include all tokens used in merges
	let vocab_content = r#"{"<s>":0,"<pad>":1,"</s>":2,"<unk>":3,"h":4,"e":5,"l":6,"o":7,"r":8,"he":9,"ll":10,"or":11,"hello":12,"world":13}"#;
	std::fs::write(&vocab_file, vocab_content).expect("Failed to write vocab");

	// Write test merges
	let merges_content = "#version: 0.2\nh e\nl l\no r";
	std::fs::write(&merges_file, merges_content).expect("Failed to write merges");

	// Build BPE model using from_file
	let bpe = BPE::from_file(vocab_file.to_str().unwrap(), merges_file.to_str().unwrap())
		.unk_token("<unk>".to_string())
		.build()
		.expect("Failed to build BPE tokenizer");

	let mut tokenizer = Tokenizer::new(bpe);

	// Add ByteLevel pre-tokenizer (for RoBERTa)
	tokenizer.with_pre_tokenizer(Some(ByteLevel::default()));

	// Add RoBERTa post-processing
	let post_processor = RobertaProcessing::new(
		("</s>".to_string(), 2), // SEP token
		("<s>".to_string(), 0),  // CLS token
	)
	.trim_offsets(false)
	.add_prefix_space(true);
	tokenizer.with_post_processor(Some(post_processor));

	// Test that tokenizer works
	let test_text = "hello world";
	let encoding = tokenizer.encode(test_text, false).expect("Failed to encode");

	assert!(!encoding.get_ids().is_empty(), "Encoding should produce tokens");
	println!("✓ RoBERTa-style tokenizer built successfully using BPE::from_file");

	// Clean up
	let _ = std::fs::remove_file(vocab_file);
	let _ = std::fs::remove_file(merges_file);
}

#[test]
fn test_merges_parsing() {
	// Test that we correctly parse merges.txt format
	let merges_content = r#"#version: 0.2
Ġ t
Ġ a
h e
Ġt he
i n"#;

	let merges: Vec<(String, String)> = merges_content
		.lines()
		.skip(1) // Skip header line
		.filter_map(|line| {
			let parts: Vec<&str> = line.split_whitespace().collect();
			if parts.len() == 2 {
				Some((parts[0].to_string(), parts[1].to_string()))
			} else {
				None
			}
		})
		.collect();

	assert_eq!(merges.len(), 5);
	assert_eq!(merges[0], ("Ġ".to_string(), "t".to_string()));
	println!("✓ Merges parsing works correctly");
}
