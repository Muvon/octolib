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

const NAME: &str = "OCTOLIB_SETTINGS_TEST_VALUE";

#[test]
fn an_account_never_reads_the_environment() {
	// PATH is set in every process that runs these tests.
	assert!(Settings::default().var("PATH").is_ok());
	let account = Settings::of_account(HashMap::new());
	assert_eq!(account.var("PATH"), Err(VarError::NotPresent));
	assert_eq!(
		account.url("PATH", "https://provider.example"),
		"https://provider.example"
	);
}

#[test]
fn a_blank_value_counts_as_unset_only_where_asked() {
	let blank = Settings::of_account(HashMap::from([(NAME, "  ".to_string())]));
	assert_eq!(blank.var(NAME).as_deref(), Ok("  "));
	assert_eq!(blank.non_blank(NAME), Err(VarError::NotPresent));
	let set = Settings::of_account(HashMap::from([(NAME, "value".to_string())]));
	assert_eq!(set.non_blank(NAME).as_deref(), Ok("value"));
}

#[test]
fn debug_never_prints_a_value() {
	let settings = Settings::of_account(HashMap::from([(NAME, "private".to_string())]));
	assert!(!format!("{settings:?}").contains("private"));
}

#[test]
fn a_blank_url_falls_back_to_the_default() {
	const DEFAULT_URL: &str = "https://provider.example/v1";
	for blank in ["", "  "] {
		let account = Settings::of_account(HashMap::from([(NAME, blank.to_string())]));
		assert_eq!(account.url(NAME, DEFAULT_URL), DEFAULT_URL);
	}
	let set = Settings::of_account(HashMap::from([(NAME, "https://proxy.example".to_string())]));
	assert_eq!(set.url(NAME, DEFAULT_URL), "https://proxy.example");
}
