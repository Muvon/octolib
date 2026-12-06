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
	assert_eq!(next(&file, "run").unwrap(), handle("run", 17, scope_start(&file)));
	let other = tmp.join("other");
	assert_eq!(next(&other, "run").unwrap(), handle("run", 1, scope_start(&other)));
	assert_ne!(handle("run", 1, scope_start(&file)), handle("run", 1, scope_start(&other)));
	fs::write(&file, "broken").unwrap();
	assert!(next(&file, "run").is_err());
	fs::remove_dir_all(tmp).unwrap();
}

#[test]
fn stable_keys_keep_their_names_across_batches_and_reopens() {
	let tmp = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
	let file = tmp.join("blocks");
	let [one, two, three] = [1, 2, 3].map(|n| handle("block", n, scope_start(&file)));
	assert_eq!(intern(&file, "block", &["a", "b", "a"]).unwrap(), [one.as_str(), two.as_str(), one.as_str()]);
	assert_eq!(intern(&file, "block", &["c", "a"]).unwrap(), [three.as_str(), one.as_str()]);
	fs::remove_dir_all(tmp).unwrap();
}

#[test]
fn a_handle_is_its_prefix_and_two_short_words() {
	for n in [1, 599, word_pairs()] {
		let name = handle("run", n, 0);
		let parts: Vec<_> = name.split('-').collect();
		assert_eq!(parts.len(), 3, "{name}");
		assert_eq!(parts[0], "run");
		for word in &parts[1..] {
			assert!(WORD_LENGTHS.contains(&word.len()) && word.bytes().all(|b| b.is_ascii_lowercase()), "{name}");
		}
	}
}

#[test]
fn no_handle_repeats_and_a_number_appears_only_after_a_full_round() {
	let pairs = word_pairs();
	assert!(pairs > 100_000, "only {pairs} word pairs");
	for start in [0, 1, pairs - 1, scope_start(Path::new("/sessions/handles/global/run"))] {
		let mut seen = std::collections::HashSet::new();
		assert!((1..=pairs).all(|n| seen.insert(handle("run", n, start))), "start {start}");
		assert_eq!(handle("run", pairs + 1, start), format!("{}-2", handle("run", 1, start)));
		assert_eq!(handle("run", 2 * pairs + 5, start), format!("{}-3", handle("run", 5, start)));
	}
}

#[test]
fn handles_already_handed_out_never_change() {
	// These names live in saved transcripts and archive indexes. If this fails, the word list or
	// the walk changed: keep the old ones (pin petname) instead of updating the expectations.
	assert_eq!(word_pairs(), 153_624);
	let start = scope_start(Path::new("/any/data/dir/global/run"));
	assert_eq!(start, 128_605);
	assert_eq!(start, scope_start(Path::new("/moved/elsewhere/global/run")));
	assert_eq!(
		[1, 2, 3, 153_624].map(|n| handle("run", n, 0)),
		["run-able-adder", "run-ardent-spider", "run-brawny-pipit", "run-valued-conger"]
	);
	assert_eq!(handle("tap-writer", 1, start), "tap-writer-free-lab");
}

#[test]
fn neighbouring_handles_share_no_word() {
	for n in 1..1000 {
		let (first, next) = (handle("run", n, 0), handle("run", n + 1, 0));
		let words = |name: &str| name.split('-').skip(1).map(str::to_owned).collect::<Vec<_>>();
		let (a, b) = (words(&first), words(&next));
		assert!(a[0] != b[0] && a[1] != b[1], "{first} then {next}");
	}
}

#[test]
fn unwanted_and_tiny_words_are_left_out() {
	for word in WORDS.adjectives.iter().chain(WORDS.nouns.iter()) {
		assert!(!UNWANTED_WORDS.contains(word) && WORD_LENGTHS.contains(&word.len()), "{word}");
	}
}

#[test]
fn strip_handle_returns_the_prefix_before_the_words() {
	let pairs = word_pairs();
	for (n, prefix) in [(1, "261206-octomind-1835"), (311, "tap-writer"), (pairs + 3, "job"), (7, "block")] {
		let name = handle(prefix, n, 0);
		assert_eq!(strip_handle(&name), Some(prefix), "{name}");
	}
	let (adjective, noun) = (WORDS.adjectives[0], WORDS.nouns[0]);
	// Old names, words off the lists, round numbers never generated and a bare handle are rejected.
	for name in [
		"261206-octomind-1835-session311".to_owned(),
		"261129-cointrapper-1257-0188".to_owned(),
		"tap-writer-run599".to_owned(),
		"tap-content-social".to_owned(),
		format!("tap-writer-{adjective}-{noun}-1"),
		format!("tap-writer-{adjective}-{noun}-02"),
		format!("{adjective}-{noun}"),
	] {
		assert_eq!(strip_handle(&name), None, "{name}");
	}
}
