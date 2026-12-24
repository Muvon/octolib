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

//! Keeps embedding requests within the limits a hosted model documents.
//!
//! A text longer than the model accepts is cut into pieces, the pieces are
//! embedded, and their vectors are averaged back into one. Callers always get
//! one vector per text and never need to know the limits.

use anyhow::{ensure, Result};
use std::future::Future;

use super::super::{EmbeddingUsage, CL100K_BPE};

/// What one request to an embedding model may carry.
///
/// Tokens are counted with `cl100k_base`: exact for OpenAI models, an estimate
/// for every other provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RequestLimits {
	pub input_tokens: usize,
	pub request_inputs: usize,
	pub request_tokens: usize,
}

/// A text, or the part of one that fits the model.
struct Piece<'a> {
	text: &'a str,
	tokens: usize,
}

impl RequestLimits {
	/// Base for models that document only some of the limits.
	pub const UNLIMITED: Self = Self {
		input_tokens: usize::MAX,
		request_inputs: usize::MAX,
		request_tokens: usize::MAX,
	};

	/// Embed `texts` through `send`, which performs one request, and return one
	/// vector per text in order.
	///
	/// `prefix` is what `send` puts in front of every text it is given; it takes
	/// up part of the limit.
	pub async fn embed<F, Fut>(
		self,
		model: &str,
		prefix: Option<&str>,
		texts: Vec<String>,
		send: F,
	) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)>
	where
		F: Fn(Vec<String>) -> Fut,
		Fut: Future<Output = Result<(Vec<Vec<f32>>, EmbeddingUsage)>>,
	{
		let mut pieces = Vec::with_capacity(texts.len());
		let mut pieces_per_text = Vec::with_capacity(texts.len());
		for text in &texts {
			let split = self.split(text, prefix.unwrap_or_default())?;
			pieces_per_text.push(split.len());
			pieces.extend(split);
		}

		let mut embedded = Vec::with_capacity(pieces.len());
		let mut input_tokens = 0;
		for request in self.requests(&pieces) {
			let batch = request.iter().map(|piece| piece.text.to_owned()).collect();
			let (vectors, usage) = send(batch).await?;
			ensure!(
				vectors.len() == request.len(),
				"{model} returned {} embeddings for {} inputs",
				vectors.len(),
				request.len()
			);
			input_tokens += usage.input_tokens;
			embedded.extend(vectors.into_iter().zip(request.iter().map(|piece| piece.tokens)));
		}

		let mut embedded = embedded.into_iter();
		let vectors = pieces_per_text
			.into_iter()
			.map(|count| merge(embedded.by_ref().take(count).collect()))
			.collect::<Result<_>>()?;
		Ok((vectors, EmbeddingUsage::from_tokens(model, input_tokens)))
	}

	/// Halve `text` until every piece fits the model together with `prefix`.
	fn split<'a>(&self, text: &'a str, prefix: &str) -> Result<Vec<Piece<'a>>> {
		let mut pieces = Vec::new();
		let mut pending = vec![text];
		while let Some(text) = pending.pop() {
			// The APIs read special-token markers inside a text as plain text.
			let tokens = CL100K_BPE.encode_ordinary(&format!("{prefix}{text}")).len();
			if tokens <= self.input_tokens {
				pieces.push(Piece { text, tokens });
				continue;
			}
			let cut = cut_point(text);
			ensure!(
				cut > 0,
				"an input limit of {} tokens cannot fit one character of text",
				self.input_tokens
			);
			let (head, tail) = text.split_at(cut);
			pending.extend([tail, head]);
		}
		Ok(pieces)
	}

	/// Group consecutive pieces into as few requests as the limits allow.
	fn requests<'p, 'a>(&self, pieces: &'p [Piece<'a>]) -> Vec<&'p [Piece<'a>]> {
		let mut requests = Vec::new();
		let mut start = 0;
		let mut tokens = 0;
		for (index, piece) in pieces.iter().enumerate() {
			let full = index - start == self.request_inputs || tokens + piece.tokens > self.request_tokens;
			if full && index > start {
				requests.push(&pieces[start..index]);
				start = index;
				tokens = 0;
			}
			tokens += piece.tokens;
		}
		if start < pieces.len() {
			requests.push(&pieces[start..]);
		}
		requests
	}
}

/// Where to halve `text`: after the last line break of the second quarter, so
/// lines stay whole, or in the middle when there is none.
fn cut_point(text: &str) -> usize {
	let middle = text.floor_char_boundary(text.len() / 2);
	match text[..middle].rfind('\n') {
		Some(line_break) if line_break >= middle / 2 => line_break + 1,
		_ => middle,
	}
}

/// One unit vector for a text: the average of its pieces weighted by their
/// tokens. The vector of a text that was not split is returned untouched.
fn merge(mut pieces: Vec<(Vec<f32>, usize)>) -> Result<Vec<f32>> {
	if pieces.len() == 1 {
		return Ok(pieces.remove(0).0);
	}
	let dimension = pieces.first().map_or(0, |(vector, _)| vector.len());
	let mut sum = vec![0.0_f64; dimension];
	for (vector, tokens) in &pieces {
		ensure!(
			vector.len() == dimension,
			"pieces of one text have embeddings of different dimensions"
		);
		for (total, value) in sum.iter_mut().zip(vector) {
			*total += f64::from(*value) * *tokens as f64;
		}
	}
	let norm = sum.iter().map(|value| value * value).sum::<f64>().sqrt();
	ensure!(norm.is_normal(), "the embeddings of a split text cancel each other out");
	Ok(sum.into_iter().map(|value| (value / norm) as f32).collect())
}

#[cfg(test)]
#[path = "limits_tests.rs"]
mod tests;
