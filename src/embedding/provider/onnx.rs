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

/*!
 * ONNX Runtime Provider Implementation
 *
 * Runs a HuggingFace-hosted sentence-transformer through ONNX Runtime
 * (via fastembed's "user defined model" path) instead of candle.
 *
 * Why this exists: the `huggingface` provider loads `model.safetensors`
 * through candle and always mean-pools. That is fine, but it cannot use a
 * quantized graph, and it ignores the repo's declared pooling mode. This
 * provider loads the ONNX graph from the same repo, honours
 * `1_Pooling/config.json`, and gets ORT's fused int8 kernels — typically
 * 2-4x faster on CPU at ~1/4 the on-disk size.
 *
 * Model string format:
 *
 *   `onnx:<org>/<repo>`                     → auto-pick the ONNX graph
 *   `onnx:<org>/<repo>#onnx/model.onnx`     → pin an exact file in the repo
 *   `onnx:<org>/<repo>@<revision>`          → load that commit, branch or tag
 *
 * Without a revision the repo's `main` is loaded, and a copy already in the
 * cache is never compared with the server. Pin a revision when the caller
 * depends on exact weights. The two suffixes combine as
 * `<repo>@<revision>#<file>`.
 *
 * Auto-pick order (first hit wins):
 *   onnx/model_quantized.onnx, onnx/model_int8.onnx, onnx/model.onnx,
 *   model_quantized.onnx, model.onnx
 *
 * Quantization note: export STATIC (QDQ) int8, not dynamic. Dynamic
 * quantization recomputes activation scales per batch, which makes vectors
 * depend on batch composition; fastembed rejects batching for such graphs.
 * This provider always declares `QuantizationMode::None` so batching stays
 * available, which is correct for fp32, fp16 and static-int8 graphs.
 */

#[cfg(feature = "onnx")]
use anyhow::{Context, Result};
#[cfg(feature = "onnx")]
use fastembed::{
	AutoDevicePolicy, InitOptionsUserDefined, Pooling, QuantizationMode, TextEmbedding, TokenizerFiles,
	UserDefinedEmbeddingModel,
};
#[cfg(feature = "onnx")]
use hf_hub::{api::tokio::ApiBuilder, Repo, RepoType};
#[cfg(feature = "onnx")]
use std::ops::Range;
#[cfg(feature = "onnx")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "onnx")]
use tokenizers::Tokenizer;

#[cfg(feature = "onnx")]
use super::super::{types::InputType, EmbeddingProvider, EmbeddingUsage};

/// Candidate graph paths inside the HF repo, most-preferred first.
#[cfg(feature = "onnx")]
const GRAPH_CANDIDATES: &[&str] = &[
	"onnx/model_quantized.onnx",
	"onnx/model_int8.onnx",
	"onnx/model.onnx",
	"model_quantized.onnx",
	"model.onnx",
];

/// Token window used when building the ORT session. The caller is expected to
/// respect the model's own trained window; this is only the hard ceiling.
#[cfg(feature = "onnx")]
const MAX_SEQ_LEN: usize = 512;

/// Rows per ORT run. ORT pads a batch to its longest text, so one long paste
/// in arrival order makes every short text beside it cost as much as the
/// paste. Texts are sorted by length and run in small batches instead: on a
/// mixed set of short rules, chat messages and 256-token pastes (Apple M5,
/// int8-stored graph) arrival order in batches of 256 ran at 99 texts/s,
/// length order in batches of 32 at 932/s, with the same vectors.
#[cfg(feature = "onnx")]
const BATCH_SIZE: usize = 32;

/// Most attention cells, rows × tokens², in one ORT run: as many as one text
/// that fills the window needs alone. The attention scores take one float per
/// cell and head, and ORT's memory arena never gives back what its largest run
/// took. Long texts gain nothing measurable from sharing a run: with
/// `muvon/octomind-embed` (Apple M5, ORT 1.24) 768 texts of 32 to 512 tokens
/// took 7.3 to 7.6 s in runs of 32 and left the process at 2.6 GB; under this
/// limit they took 7.4 to 7.9 s and left it at 0.5 GB. Turning the arena off or
/// shrinking it after each run left no less.
#[cfg(feature = "onnx")]
const MAX_RUN_CELLS: usize = MAX_SEQ_LEN * MAX_SEQ_LEN;

/// Clears the padding and truncation a repo declares in `tokenizer.json`: they
/// would hide how long a text is, and the session sets its own.
#[cfg(feature = "onnx")]
fn count_whole_texts(tokenizer: &mut Tokenizer) {
	tokenizer
		.with_padding(None)
		.with_truncation(None)
		.expect("clearing truncation parameters cannot fail");
}

/// Tokens of `text` the session reads.
#[cfg(feature = "onnx")]
fn token_count(tokenizer: &Tokenizer, text: &str) -> Result<usize> {
	let encoding = tokenizer
		.encode_fast(text, true)
		.map_err(|e| anyhow::anyhow!("Failed to tokenize text for the ONNX model: {}", e))?;
	Ok(encoding.len().min(MAX_SEQ_LEN))
}

/// Indices of the texts with these token counts, shortest first.
#[cfg(feature = "onnx")]
fn length_order(lengths: &[usize]) -> Vec<usize> {
	let mut order: Vec<usize> = (0..lengths.len()).collect();
	order.sort_by_key(|&i| lengths[i]);
	order
}

/// Splits texts into ORT runs, given their token counts in ascending order. A
/// run holds at most `BATCH_SIZE` rows and `MAX_RUN_CELLS` cells.
#[cfg(feature = "onnx")]
fn runs(lengths: &[usize]) -> Vec<Range<usize>> {
	let mut runs = Vec::new();
	let mut start = 0;
	for (index, &longest) in lengths.iter().enumerate() {
		let rows = index - start + 1;
		if index > start && (rows > BATCH_SIZE || rows * longest * longest > MAX_RUN_CELLS) {
			runs.push(start..index);
			start = index;
		}
	}
	if start < lengths.len() {
		runs.push(start..lengths.len());
	}
	runs
}

/// Puts vectors computed in `order` back at the positions of their texts.
#[cfg(feature = "onnx")]
fn restore_order(sorted: Vec<Vec<f32>>, order: &[usize]) -> Vec<Vec<f32>> {
	let mut vectors = vec![Vec::new(); sorted.len()];
	for (vector, &index) in sorted.into_iter().zip(order) {
		vectors[index] = vector;
	}
	vectors
}

/// Parse `<repo>[@<revision>][#<file>]` out of the model string.
#[cfg(feature = "onnx")]
fn split_model_string(model: &str) -> (String, Option<String>, Option<String>) {
	let (repo, file) = match model.split_once('#') {
		Some((repo, file)) => (repo, Some(file.trim().to_string())),
		None => (model, None),
	};
	match repo.split_once('@') {
		Some((repo, revision)) => (repo.trim().to_string(), Some(revision.trim().to_string()), file),
		None => (repo.trim().to_string(), None, file),
	}
}

/// ONNX Runtime provider backed by fastembed's user-defined model path.
#[cfg(feature = "onnx")]
pub struct OnnxProviderImpl {
	/// `TextEmbedding::embed` takes `&mut self`, so shared access is serialized.
	model: Arc<Mutex<TextEmbedding>>,
	tokenizer: Arc<Tokenizer>,
	dimension: usize,
	revision: String,
}

#[cfg(feature = "onnx")]
impl OnnxProviderImpl {
	pub async fn new(model: &str) -> Result<Self> {
		let (repo_id, pinned_revision, pinned_file) = split_model_string(model);
		if repo_id.is_empty() {
			anyhow::bail!("onnx provider needs a HuggingFace repo id, e.g. onnx:muvon/octomind-embed");
		}
		if pinned_revision.as_deref() == Some("") {
			anyhow::bail!("onnx model '{}' names no revision after '@'", model);
		}

		// Share the model cache with the fastembed / huggingface providers so a
		// machine downloads each repo once regardless of backend.
		let cache_dir = crate::storage::get_model_cache_dir().context("Failed to get model cache directory")?;
		std::env::set_var("HF_HOME", &cache_dir);

		let api = ApiBuilder::new()
			.with_progress(false)
			.build()
			.context("Failed to initialize HuggingFace API")?;
		let repo = api.repo(match pinned_revision {
			Some(revision) => Repo::with_revision(repo_id.clone(), RepoType::Model, revision),
			None => Repo::new(repo_id.clone(), RepoType::Model),
		});

		// config.json is fetched first: it is the cheapest file that is always
		// present, and its snapshot dir names the exact revision in use.
		let config_path = repo
			.get("config.json")
			.await
			.with_context(|| format!("Failed to download config.json for ONNX model: {}", repo_id))?;
		let revision = config_path
			.parent()
			.and_then(|dir| dir.file_name())
			.and_then(|sha| sha.to_str())
			.map(str::to_owned)
			.with_context(|| {
				format!(
					"Unexpected hf_hub cache layout for model {}: {}",
					repo_id,
					config_path.display()
				)
			})?;

		// Locate the graph. A pinned file must exist; otherwise probe candidates.
		let mut graph_path = None;
		let candidates: Vec<String> = match &pinned_file {
			Some(f) => vec![f.clone()],
			None => GRAPH_CANDIDATES.iter().map(|s| s.to_string()).collect(),
		};
		for candidate in &candidates {
			if let Ok(path) = repo.get(candidate).await {
				graph_path = Some((candidate.clone(), path));
				break;
			}
		}
		let (graph_name, graph_path) = graph_path.ok_or_else(|| {
			anyhow::anyhow!(
				"No ONNX graph found in '{}'. Looked for: {}. \
				 Publish an `onnx/` export in the repo, or pin one with \
				 `onnx:{}#<path-to.onnx>`.",
				repo_id,
				candidates.join(", "),
				repo_id
			)
		})?;
		let onnx_file = std::fs::read(&graph_path)
			.with_context(|| format!("Failed to read ONNX graph {}", graph_path.display()))?;

		// Graphs above ~2 GB keep their weights in a sibling `*_data` file. Small
		// encoders never do, so a miss here is normal and not an error.
		let external_data_name = format!("{}_data", graph_name);
		let external_data = match repo.get(&external_data_name).await {
			Ok(path) => Some((
				std::path::Path::new(&external_data_name)
					.file_name()
					.and_then(|n| n.to_str())
					.unwrap_or(&external_data_name)
					.to_string(),
				std::fs::read(&path)
					.with_context(|| format!("Failed to read external initializer {}", path.display()))?,
			)),
			Err(_) => None,
		};

		let tokenizer_files = Self::fetch_tokenizer_files(&repo, &repo_id).await?;
		let tokenizer_path = repo
			.get("tokenizer.json")
			.await
			.with_context(|| format!("Failed to download tokenizer.json for: {}", repo_id))?;
		let mut tokenizer = Tokenizer::from_file(&tokenizer_path)
			.map_err(|e| anyhow::anyhow!("Failed to load tokenizer for {}: {}", repo_id, e))?;
		count_whole_texts(&mut tokenizer);

		// Pooling is the single most dangerous default here: getting it wrong
		// produces plausible-looking but semantically wrong vectors, with no
		// error. Read the repo's own declaration; fall back to mean, which is
		// what the candle provider has always applied.
		let (pooling, pooling_dim) = Self::fetch_pooling(&repo).await;
		let dimension = match pooling_dim {
			Some(dim) => dim,
			None => Self::dimension_from_config(&config_path)?,
		};

		let mut user_model = UserDefinedEmbeddingModel::new(onnx_file, tokenizer_files)
			.with_pooling(pooling)
			// Always None: fp32/fp16/static-int8 graphs are batch-invariant, and
			// declaring Dynamic would disable batching entirely.
			.with_quantization(QuantizationMode::None);
		if let Some((name, buffer)) = external_data {
			user_model = user_model.with_external_initializer(name, buffer);
		}

		// CPU only. ort registers CoreML on macOS unless told otherwise, and for
		// a small text encoder CoreML measured two to three times slower than
		// the CPU kernels at every batch size, GPU included.
		let options = InitOptionsUserDefined::new()
			.with_auto_device(AutoDevicePolicy::PreferCPU)
			.with_environment(crate::ort_env::environment()?)
			.with_max_length(MAX_SEQ_LEN);
		let embedding = TextEmbedding::try_new_from_user_defined(user_model, options)
			.with_context(|| format!("Failed to initialize ONNX session for {}", repo_id))?;

		tracing::debug!(
			"onnx provider ready: {} graph={} dim={} revision={}",
			repo_id,
			graph_name,
			dimension,
			revision
		);

		Ok(Self {
			model: Arc::new(Mutex::new(embedding)),
			tokenizer: Arc::new(tokenizer),
			dimension,
			revision,
		})
	}

	/// The four tokenizer files fastembed requires, as raw bytes.
	async fn fetch_tokenizer_files(repo: &hf_hub::api::tokio::ApiRepo, repo_id: &str) -> Result<TokenizerFiles> {
		async fn read(repo: &hf_hub::api::tokio::ApiRepo, name: &str, repo_id: &str) -> Result<Vec<u8>> {
			let path = repo
				.get(name)
				.await
				.with_context(|| format!("Failed to download {} for: {}", name, repo_id))?;
			std::fs::read(&path).with_context(|| format!("Failed to read {}", path.display()))
		}

		Ok(TokenizerFiles {
			tokenizer_file: read(repo, "tokenizer.json", repo_id).await?,
			config_file: read(repo, "config.json", repo_id).await?,
			special_tokens_map_file: read(repo, "special_tokens_map.json", repo_id).await?,
			tokenizer_config_file: read(repo, "tokenizer_config.json", repo_id).await?,
		})
	}

	/// Read `1_Pooling/config.json`. Returns the declared pooling mode and, when
	/// present, the embedding dimension it records.
	async fn fetch_pooling(repo: &hf_hub::api::tokio::ApiRepo) -> (Pooling, Option<usize>) {
		let Ok(path) = repo.get("1_Pooling/config.json").await else {
			tracing::debug!("onnx provider: no 1_Pooling/config.json — assuming mean pooling");
			return (Pooling::Mean, None);
		};
		let Ok(raw) = std::fs::read_to_string(&path) else {
			return (Pooling::Mean, None);
		};
		let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
			return (Pooling::Mean, None);
		};

		let dim = value
			.get("embedding_dimension")
			.and_then(|v| v.as_u64())
			.map(|d| d as usize);

		// sentence-transformers writes either the `pooling_mode` string or a set
		// of `pooling_mode_*` booleans, depending on the version that saved it.
		let mode = value.get("pooling_mode").and_then(|v| v.as_str());
		let pooling = match mode {
			Some(m) if m.eq_ignore_ascii_case("cls") => Pooling::Cls,
			Some(m) if m.eq_ignore_ascii_case("mean") => Pooling::Mean,
			_ => {
				if value
					.get("pooling_mode_cls_token")
					.and_then(|v| v.as_bool())
					.unwrap_or(false)
				{
					Pooling::Cls
				} else {
					Pooling::Mean
				}
			}
		};
		(pooling, dim)
	}

	/// `hidden_size` from config.json — the fallback when 1_Pooling is absent.
	fn dimension_from_config(config_path: &std::path::Path) -> Result<usize> {
		let raw = std::fs::read_to_string(config_path)
			.with_context(|| format!("Failed to read {}", config_path.display()))?;
		let value: serde_json::Value = serde_json::from_str(&raw).context("Failed to parse config.json")?;
		for field in ["hidden_size", "d_model", "embedding_size", "dim"] {
			if let Some(dim) = value.get(field).and_then(|v| v.as_u64()) {
				return Ok(dim as usize);
			}
		}
		anyhow::bail!(
			"No embedding dimension found in config.json ({})",
			config_path.display()
		)
	}
}

#[cfg(feature = "onnx")]
#[async_trait::async_trait]
impl EmbeddingProvider for OnnxProviderImpl {
	async fn generate_embedding(&self, text: &str) -> Result<(Vec<f32>, EmbeddingUsage)> {
		let (mut vectors, usage) = self
			.generate_embeddings_batch(vec![text.to_string()], InputType::None)
			.await?;
		if vectors.is_empty() {
			anyhow::bail!("ONNX session returned no embeddings")
		}
		Ok((vectors.remove(0), usage))
	}

	async fn generate_embeddings_batch(
		&self,
		texts: Vec<String>,
		input_type: InputType,
	) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)> {
		// Prefixes are applied manually — ONNX graphs carry no input_type API.
		let processed: Vec<String> = texts.into_iter().map(|text| input_type.apply_prefix(&text)).collect();

		let model = self.model.clone();
		let tokenizer = self.tokenizer.clone();
		let (vectors, input_tokens) = tokio::task::spawn_blocking(move || -> Result<(Vec<Vec<f32>>, u64)> {
			let lengths = processed
				.iter()
				.map(|text| token_count(&tokenizer, text))
				.collect::<Result<Vec<_>>>()?;
			let order = length_order(&lengths);
			let sorted: Vec<&str> = order.iter().map(|&i| processed[i].as_str()).collect();
			let sorted_lengths: Vec<usize> = order.iter().map(|&i| lengths[i]).collect();
			let mut model = model
				.lock()
				.map_err(|e| anyhow::anyhow!("ONNX model mutex poisoned: {}", e))?;
			let mut vectors = Vec::with_capacity(sorted.len());
			for run in runs(&sorted_lengths) {
				let rows = run.len();
				vectors.extend(model.embed(&sorted[run], Some(rows))?);
			}
			Ok((restore_order(vectors, &order), lengths.iter().sum::<usize>() as u64))
		})
		.await??;

		// In-process, local, always unpriced → cost None.
		Ok((
			vectors,
			EmbeddingUsage {
				input_tokens,
				cost: None,
			},
		))
	}

	fn get_dimension(&self) -> usize {
		self.dimension
	}

	async fn model_revision(&self) -> Result<Option<String>> {
		Ok(Some(self.revision.clone()))
	}

	async fn tokenizer(&self) -> Result<Option<Arc<Tokenizer>>> {
		Ok(Some(self.tokenizer.clone()))
	}

	fn is_model_supported(&self) -> bool {
		// Construction downloads and opens the graph, so an existing instance is
		// by definition supported.
		true
	}
}

// Stub for builds without the `onnx` feature.
#[cfg(not(feature = "onnx"))]
use anyhow::Result;

#[cfg(not(feature = "onnx"))]
pub struct OnnxProviderImpl;

#[cfg(not(feature = "onnx"))]
impl OnnxProviderImpl {
	pub async fn new(_model: &str) -> Result<Self> {
		Err(anyhow::anyhow!(
			"ONNX support is not compiled in. Please rebuild with --features fastembed (or huggingface)"
		))
	}
}

// The stub still implements the trait so `create_embedding_provider_from_parts`
// compiles feature-free; every method reports the missing feature. Unreachable
// in practice — `new` above fails before an instance can exist.
#[cfg(not(feature = "onnx"))]
#[async_trait::async_trait]
impl super::EmbeddingProvider for OnnxProviderImpl {
	async fn generate_embedding(&self, _text: &str) -> Result<(Vec<f32>, super::super::EmbeddingUsage)> {
		Err(anyhow::anyhow!(
			"ONNX support is not compiled in. Please rebuild with --features fastembed (or huggingface)"
		))
	}

	async fn generate_embeddings_batch(
		&self,
		_texts: Vec<String>,
		_input_type: super::super::types::InputType,
	) -> Result<(Vec<Vec<f32>>, super::super::EmbeddingUsage)> {
		Err(anyhow::anyhow!(
			"ONNX support is not compiled in. Please rebuild with --features fastembed (or huggingface)"
		))
	}

	fn get_dimension(&self) -> usize {
		0
	}

	fn is_model_supported(&self) -> bool {
		false
	}
}

#[cfg(all(test, feature = "onnx"))]
#[path = "onnx_tests.rs"]
mod tests;
