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
fn overlapping_reservations_do_not_reuse_handles() {
	let tmp = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
	let file = tmp.join("runs");
	let mut names = std::thread::scope(|scope| {
		let workers: Vec<_> = (0..16).map(|_| scope.spawn(|| next(&file, "run").unwrap())).collect();
		workers.into_iter().map(|t| t.join().unwrap()).collect::<Vec<_>>()
	});
	names.sort();
	names.dedup();
	assert_eq!(names.len(), 16);
	assert_eq!(next(&file, "run").unwrap(), "run17");
	assert_eq!(next(&tmp.join("other"), "run").unwrap(), "run1");
	fs::write(&file, "broken").unwrap();
	assert!(next(&file, "run").is_err());
	fs::remove_dir_all(tmp).unwrap();
}

#[test]
fn stable_keys_keep_their_names_across_batches_and_reopens() {
	let tmp = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
	let file = tmp.join("blocks");
	assert_eq!(
		intern(&file, "block", &["a", "b", "a"]).unwrap(),
		["block1", "block2", "block1"]
	);
	assert_eq!(intern(&file, "block", &["c", "a"]).unwrap(), ["block3", "block1"]);
	fs::remove_dir_all(tmp).unwrap();
}

#[test]
fn a_name_is_its_stem_and_two_words_from_the_lists() {
	for n in [1, 601, word_pairs()] {
		let generated = name("tap-writer", n, 0);
		let words = generated.strip_prefix("tap-writer-").unwrap();
		let (first, second) = words.split_once('-').unwrap();
		assert!(ADJECTIVES.contains(&first) || NOUNS.contains(&first), "{generated}");
		assert!(NOUNS.contains(&second) && first != second, "{generated}");
	}
}

#[test]
fn no_name_repeats_and_a_number_appears_only_after_a_full_round() {
	let pairs = word_pairs();
	for start in [0, 1, pairs - 1, scope_start(Path::new("/sessions/handles/global/run"))] {
		let mut seen = std::collections::HashSet::new();
		assert!((1..=pairs).all(|n| seen.insert(name("run", n, start))), "start {start}");
		assert_eq!(name("run", pairs + 1, start), format!("{}-2", name("run", 1, start)));
		assert_eq!(
			name("run", 2 * pairs + 5, start),
			format!("{}-3", name("run", 5, start))
		);
	}
}

#[test]
fn neighbouring_names_share_no_word() {
	let words = |n| {
		let generated = name("run", n, 0);
		let (first, second) = generated.strip_prefix("run-").unwrap().split_once('-').unwrap();
		(first.to_owned(), second.to_owned())
	};
	for n in 1..=word_pairs() {
		let ((a1, n1), (a2, n2)) = (words(n), words(n + 1));
		assert!(a1 != a2 && n1 != n2, "{n}: {a1}-{n1} then {a2}-{n2}");
	}
}

#[test]
fn the_word_lists_hold_distinct_lowercase_words() {
	let all: Vec<_> = ADJECTIVES.iter().chain(NOUNS.iter()).collect();
	let unique: std::collections::HashSet<_> = all.iter().collect();
	assert_eq!(unique.len(), all.len());
	assert!(all.iter().all(|word| word.bytes().all(|b| b.is_ascii_lowercase())));
}

#[test]
fn a_moved_data_directory_keeps_each_scope_on_its_words() {
	let start = scope_start(Path::new("/any/data/dir/handles/global/run"));
	assert_eq!(start, scope_start(Path::new("/moved/elsewhere/global/run")));
	assert_ne!(start, scope_start(Path::new("/any/data/dir/handles/global/session")));
}

#[test]
fn next_name_reserves_across_reopens_and_strip_name_returns_the_stem() {
	let tmp = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
	let file = tmp.join("run");
	let first = next_name(&file, "tap-writer").unwrap();
	let second = next_name(&file, "tap-writer").unwrap();
	assert_eq!(first, name("tap-writer", 1, scope_start(&file)));
	assert_ne!(first, second);
	assert_eq!(strip_name(&first), Some("tap-writer"));
	assert_eq!(
		strip_name(&name("261206-octomind-1835", word_pairs() + 3, 0)),
		Some("261206-octomind-1835")
	);
	// Old names, words off the lists, a repeated word, round numbers never generated and a bare pair.
	for old in [
		"261206-octomind-1835-session311",
		"261129-cointrapper-1257-0188",
		"tap-writer-run599",
		"tap-writer-quiet-lark",
		"tap-writer-tree-tree",
		"tap-writer-red-tree-1",
		"tap-writer-red-tree-02",
		"red-tree",
	] {
		assert_eq!(strip_name(old), None, "{old}");
	}
	fs::remove_dir_all(tmp).unwrap();
}
