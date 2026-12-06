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
//! Handles that tools cite often stay `{prefix}{n}`: a short number is the cheapest to copy.
//! Names of sessions and agent runs end in two words instead (`tap-writer-red-tree`), so names that
//! sit next to each other in a list share no word and are hard to mix up.
use super::config_file::{atomic_write, with_lock};
use anyhow::{Context, Result};
use std::{fs, io::ErrorKind, path::Path};

// Every word is one token after a dash in the GPT-4 and GPT-4o tokenizers (cl100k_base,
// o200k_base), so `tap-writer-red-tree` costs what `tap-writer-run599` did. Words that read as
// code or status (`error`, `ready`, `table`) are left out: in a name they would seem to mean
// something.
const ADJECTIVES: [&str; 23] = [
	"black", "blue", "bold", "dark", "fast", "flat", "grand", "gray", "green", "heavy", "hot", "large", "old",
	"orange", "purple", "red", "rich", "round", "small", "white", "wide", "wise", "yellow",
];
const NOUNS: [&str; 56] = [
	"acre", "anchor", "arrow", "art", "ball", "band", "bed", "book", "chair", "circle", "city", "clock", "cloud",
	"country", "door", "earth", "eye", "face", "fire", "floor", "foot", "hand", "heart", "home", "house", "leg",
	"metal", "mile", "mouth", "neck", "night", "paper", "pencil", "photo", "plane", "pocket", "ring", "road", "rock",
	"room", "school", "seat", "shadow", "shirt", "shop", "song", "star", "town", "tree", "wall", "water", "wave",
	"wheel", "wing", "world", "yard",
];
// Walking the word pairs with a prime step puts neighbouring names far apart in both lists.
// A test checks that every pair of a round is used once, which holds while the step shares no
// factor with the pair count.
const PAIR_STEP: u64 = 7919;
// The scope of a sequence file is its directory: the file name and the directory name identify it.
const SCOPE_NAME_PARTS: usize = 2;

/// Pairs in one round: each adjective with each noun, then each noun with each other noun.
fn word_pairs() -> u64 {
	(ADJECTIVES.len() * NOUNS.len() + NOUNS.len() * (NOUNS.len() - 1)) as u64
}

fn pair(index: u64) -> (&'static str, &'static str) {
	let index = index as usize;
	let adjective_pairs = ADJECTIVES.len() * NOUNS.len();
	if index < adjective_pairs {
		return (ADJECTIVES[index / NOUNS.len()], NOUNS[index % NOUNS.len()]);
	}
	let (first, other) = (
		(index - adjective_pairs) / (NOUNS.len() - 1),
		(index - adjective_pairs) % (NOUNS.len() - 1),
	);
	// Skip the first noun itself, so no name repeats a word.
	(NOUNS[first], NOUNS[if other < first { other } else { other + 1 }])
}

/// Where a sequence starts in the word pairs. Scopes start apart, so the first tap run and the
/// first session get different words. Only the file's own name and its directory's name count:
/// moving the data directory must not shift a scope onto words it already handed out.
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

/// Name `n` (from 1) of a sequence starting at `start`. Within a round every word pair differs;
/// later rounds carry their number.
fn name(stem: &str, n: u64, start: u64) -> String {
	let pairs = word_pairs();
	let (round, position) = ((n - 1) / pairs, ((n - 1) % pairs + start) % pairs);
	let (first, second) = pair(position * PAIR_STEP % pairs);
	match round {
		0 => format!("{stem}-{first}-{second}"),
		round => format!("{stem}-{first}-{second}-{}", round + 1),
	}
}

/// The stem of a name from `next_name`: `name` without its two words and round number.
pub fn strip_name(name: &str) -> Option<&str> {
	let round = |part: &str| !part.starts_with('0') && part.parse::<u64>().is_ok_and(|round| round >= 2);
	let words = match name.rsplit_once('-') {
		Some((words, last)) if last.bytes().all(|b| b.is_ascii_digit()) && round(last) => words,
		_ => name,
	};
	let (rest, second) = words.rsplit_once('-')?;
	let (stem, first) = rest.rsplit_once('-')?;
	let known = (ADJECTIVES.contains(&first) || NOUNS.contains(&first)) && NOUNS.contains(&second);
	(!stem.is_empty() && first != second && known).then_some(stem)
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

/// Reserve a new name across processes and restarts. Never recycle completed names.
pub fn next(path: &Path, prefix: &str) -> Result<String> {
	with_lock(path, || {
		let mut n = stored::<u64>(path)?;
		let name = advance(&mut n, prefix)?;
		atomic_write(path, &serde_json::to_vec(&n)?, None)?;
		Ok(name)
	})
}

/// Reserve the next `{stem}-{word}-{word}` name across processes and restarts. The stem says what
/// the name is for (`tap-writer`); the counter file is the scope the words are unique in.
pub fn next_name(path: &Path, stem: &str) -> Result<String> {
	let start = scope_start(path);
	with_lock(path, || {
		let n = stored::<u64>(path)?
			.checked_add(1)
			.context("identifier sequence exhausted")?;
		atomic_write(path, &serde_json::to_vec(&n)?, None)?;
		Ok(name(stem, n, start))
	})
}

/// Name stable keys in one transaction. The position in the append-only list is the handle;
/// callers keep using the original keys for content verification. Use one prefix per file.
pub fn intern(path: &Path, prefix: &str, keys: &[&str]) -> Result<Vec<String>> {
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
				format!("{prefix}{n}")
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
