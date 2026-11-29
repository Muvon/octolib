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
use super::config_file::{atomic_write, with_lock};
use anyhow::{Context, Result};
use std::{fs, io::ErrorKind, path::Path};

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
