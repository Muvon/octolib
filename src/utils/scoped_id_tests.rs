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
