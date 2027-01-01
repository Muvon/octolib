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

//! Where a provider reads its key, address and options from.

use std::collections::HashMap;
use std::env::VarError;
use std::sync::Arc;

/// The named settings of one provider instance: the process environment, or the
/// values one account brought. An account's settings never fall back to the
/// environment, so its requests cannot use the host's key, address or protocol.
#[derive(Clone, Default)]
pub struct Settings {
	account: Option<Arc<HashMap<&'static str, String>>>,
}

impl std::fmt::Debug for Settings {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		// The values hold credentials.
		f.write_str(if self.account.is_some() {
			"Settings::Account"
		} else {
			"Settings::Environment"
		})
	}
}

impl Settings {
	pub(crate) fn of_account(values: HashMap<&'static str, String>) -> Self {
		Self {
			account: Some(Arc::new(values)),
		}
	}

	/// One setting, with the contract of `std::env::var`.
	pub(crate) fn var(&self, name: &str) -> Result<String, VarError> {
		match &self.account {
			Some(values) => values.get(name).cloned().ok_or(VarError::NotPresent),
			None => std::env::var(name),
		}
	}

	/// One setting, treating a blank value as unset.
	pub(crate) fn non_blank(&self, name: &str) -> Result<String, VarError> {
		match self.var(name) {
			Ok(value) if value.trim().is_empty() => Err(VarError::NotPresent),
			result => result,
		}
	}

	/// The endpoint a setting names, or the provider's own when it is unset or blank.
	pub(crate) fn url(&self, name: &str, default_url: &str) -> String {
		self.non_blank(name).unwrap_or_else(|_| default_url.to_string())
	}
}

#[cfg(test)]
#[path = "settings_tests.rs"]
mod tests;
