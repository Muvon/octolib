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
#[serial_test::serial]
fn blank_api_key_is_missing() {
	const VAR: &str = "OCTOLIB_TEST_MEDIA_BLANK_KEY";
	for blank in ["", "  "] {
		std::env::set_var(VAR, blank);
		assert!(matches!(api_key(VAR), Err(MediaError::MissingApiKey(ref name)) if name == VAR));
	}
	std::env::set_var(VAR, "k");
	assert_eq!(api_key(VAR).unwrap(), "k");
	std::env::remove_var(VAR);
	assert!(matches!(api_key(VAR), Err(MediaError::MissingApiKey(_))));
}
