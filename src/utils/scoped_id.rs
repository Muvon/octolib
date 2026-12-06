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

//! Short, non-secret handles. The caller chooses the sequence file's lifetime and namespace.
//!
//! A generated handle reads `{prefix}-{adjective}-{noun}`, like `job-quiet-lark`. The words come
//! from the sequence number, not chance: every word pair is used once before any repeats, so the
//! words alone keep handles unique. Only after a full round does a handle gain a round number
//! (`job-quiet-lark-2`). Neighbouring handles share no word, so a model citing one cannot slip to
//! the next by one character.
use super::config_file::{atomic_write, with_lock};
use anyhow::{Context, Result};
use std::{fs, io::ErrorKind, path::Path, sync::LazyLock};

// Short common words cost one token each and are hard to misspell; two letters read as noise.
const WORD_LENGTHS: std::ops::RangeInclusive<usize> = 3..=6;
// Words that read as insults or slang in an identifier.
const UNWANTED_WORDS: [&str; 7] = ["crack", "leech", "louse", "maggot", "pig", "rat", "worm"];
// Walking the word pairs with a prime step puts neighbouring handles far apart in both lists.
// A test checks that every pair of a round is used once, which holds while the step shares no
// factor with the pair count.
const PAIR_STEP: u64 = 7919;
// The scope of a sequence file is its directory: the file name and the directory name identify it.
const SCOPE_NAME_PARTS: usize = 2;
// The first round has no number, so the first numbered round is the second.
const FIRST_NUMBERED_ROUND: u64 = 2;

// Handles already written to transcripts and archives are recomputed from these lists, so they must
// never change: Cargo.toml pins petname to one exact version, and a test fixes known handles.
static WORDS: LazyLock<petname::Petnames<'static>> = LazyLock::new(|| {
	let mut words = petname::Petnames::medium();
	words.retain(|word: &str| WORD_LENGTHS.contains(&word.len()) && !UNWANTED_WORDS.contains(&word));
	words
});

fn word_pairs() -> u64 {
	(WORDS.adjectives.len() * WORDS.nouns.len()) as u64
}

/// Where a sequence starts in the word pairs. Scopes start apart, so a child agent's first monitor
/// and its parent's first monitor get different words. Only the file's own name and its directory's
/// name count: moving the data directory must not shift a scope onto words it already handed out.
fn scope_start(path: &Path) -> u64 {
	use sha2::{Digest, Sha256};
	let mut hasher = Sha256::new();
	for part in path.iter().rev().take(SCOPE_NAME_PARTS) {
		hasher.update(part.as_encoded_bytes());
		hasher.update([0]);
	}
	let digest = hasher.finalize();
	u64::from_le_bytes(digest[..8].try_into().expect("a SHA-256 digest has 8 bytes")) % word_pairs()
}

/// Handle `n` (from 1) of a sequence starting at `start`. Within a round every word pair differs;
/// later rounds carry their number.
fn handle(prefix: &str, n: u64, start: u64) -> String {
	let pairs = word_pairs();
	let (round, position) = ((n - 1) / pairs, ((n - 1) % pairs + start) % pairs);
	let pair = position * PAIR_STEP % pairs;
	let nouns = WORDS.nouns.len() as u64;
	let (adjective, noun) = (WORDS.adjectives[(pair / nouns) as usize], WORDS.nouns[(pair % nouns) as usize]);
	match round {
		0 => format!("{prefix}-{adjective}-{noun}"),
		round => format!("{prefix}-{adjective}-{noun}-{}", round + 1),
	}
}

/// The prefix of a generated handle: `name` without its trailing `-{adjective}-{noun}` and round
/// number. Callers parse names they built from their own stem with this.
pub fn strip_handle(name: &str) -> Option<&str> {
	let round = |part: &str| {
		!part.starts_with('0')
			&& part.bytes().all(|b| b.is_ascii_digit())
			&& part.parse::<u64>().is_ok_and(|round| round >= FIRST_NUMBERED_ROUND)
	};
	let words = match name.rsplit_once('-') {
		Some((words, last)) if round(last) => words,
		_ => name,
	};
	let (rest, noun) = words.rsplit_once('-')?;
	let (prefix, adjective) = rest.rsplit_once('-')?;
	(!prefix.is_empty() && WORDS.adjectives.contains(&adjective) && WORDS.nouns.contains(&noun)).then_some(prefix)
}
fn stored<T: serde::de::DeserializeOwned + Default>(path: &Path) -> Result<T> {
	match fs::read(path) {
		Ok(bytes) => {
			Ok(serde_json::from_slice(&bytes)
				.with_context(|| format!("invalid identifier store {}", path.display()))?)
		}
		Err(e) if e.kind() == ErrorKind::NotFound => Ok(T::default()),
		Err(e) => Err(e.into()),
	}
}

/// Advance a sequence held by an exclusive owner, without accessing the filesystem.
pub fn advance(last: &mut u64, prefix: &str) -> Result<String> {
	*last = last.checked_add(1).context("identifier sequence exhausted")?;
	Ok(format!("{prefix}{last}"))
}

/// Reserve a new handle across processes and restarts. Never recycle completed handles.
/// The prefix can be a kind (`job`) or a whole stem (`tap-writer`); the counter file is the scope.
pub fn next(path: &Path, prefix: &str) -> Result<String> {
	with_lock(path, || {
		let n = stored::<u64>(path)?
			.checked_add(1)
			.context("identifier sequence exhausted")?;
		atomic_write(path, &serde_json::to_vec(&n)?, None)?;
		Ok(handle(prefix, n, scope_start(path)))
	})
}

/// Name stable keys in one transaction. The position in the append-only list is the handle;
/// callers keep using the original keys for content verification. Use one prefix per file.
pub fn intern(path: &Path, prefix: &str, keys: &[&str]) -> Result<Vec<String>> {
	let start = scope_start(path);
	with_lock(path, || {
		let mut values: Vec<String> = stored(path)?;
		let original = values.len();
		let mut numbers: std::collections::HashMap<String, usize> = values.iter().cloned().zip(1..).collect();
		anyhow::ensure!(numbers.len() == original, "duplicate key in identifier store");
		let handles = keys
			.iter()
			.map(|&key| {
				let n = numbers.entry(key.to_owned()).or_insert_with(|| {
					values.push(key.to_owned());
					values.len()
				});
				handle(prefix, *n as u64, start)
			})
			.collect();
		if original != values.len() {
			atomic_write(path, &serde_json::to_vec(&values)?, None)?;
		}
		Ok(handles)
	})
}

#[cfg(test)]
#[path = "scoped_id_tests.rs"]
mod tests;
