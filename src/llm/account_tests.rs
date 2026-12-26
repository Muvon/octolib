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
use crate::llm::ProviderFactory;
use std::collections::HashSet;

/// Generated for these tests; it signs for no account.
const TEST_KEY: &str = include_str!("account_test_key.pem");

fn credential(provider: &str, method: &str, secret: &str, fields: &[(&str, &str)]) -> AccountCredential {
	AccountCredential {
		provider: provider.to_owned(),
		method: method.to_owned(),
		secret: secret.to_owned(),
		fields: fields
			.iter()
			.map(|(id, value)| ((*id).to_owned(), (*value).to_owned()))
			.collect(),
	}
}

fn service_account(project: &str, key: &str) -> String {
	serde_json::json!({
		"project_id": project,
		"client_email": "svc@example.iam.gserviceaccount.com",
		"private_key": key,
		"private_key_id": "kid",
	})
	.to_string()
}

/// A secret and the required fields each kind of method accepts.
fn usable(provider: &AccountProvider, method: &AccessMethod) -> AccountCredential {
	let secret = match method.secret {
		SecretKind::ApiKey => "user-key".to_owned(),
		SecretKind::ServiceAccount => service_account("user-project", TEST_KEY),
		SecretKind::ChatgptLogin => chatgpt::test_session("user-key", 0).to_secret().unwrap(),
	};
	let fields: Vec<_> = method
		.fields
		.iter()
		.filter(|field| field.required)
		.map(|field| (field.id, field.example))
		.collect();
	credential(provider.id, method.id, &secret, &fields)
}

#[test]
fn every_method_builds_its_provider_from_the_account_alone() {
	let mut ids = HashSet::new();
	for provider in account_providers() {
		assert!(ids.insert(provider.id), "{} is listed twice", provider.id);
		let mut methods = HashSet::new();
		for method in provider.methods {
			assert!(methods.insert(method.id), "{} {} twice", provider.id, method.id);
			assert!(method.fields.iter().all(|field| (field.valid)(field.example)));
			assert!(method.preset.iter().all(|(_, url)| url.starts_with("https://")));
			let built = ProviderFactory::create_account_provider(&usable(provider, method))
				.unwrap_or_else(|error| panic!("{} {}: {error}", provider.id, method.id));
			assert_eq!(built.name(), provider.id);
			let key = built
				.get_api_key()
				.unwrap_or_else(|error| panic!("{} {}: {error}", provider.id, method.id));
			if method.secret != SecretKind::ServiceAccount {
				assert_eq!(key, "user-key", "{} {}", provider.id, method.id);
			}
		}
	}
}

/// The host's endpoint must not reach a user's key, nor the user's plan
/// endpoint a plain key.
#[test]
#[serial_test::serial]
fn the_endpoint_follows_the_method_and_never_the_host() {
	use crate::test_support::env::EnvGuard;

	let _host = EnvGuard::new().set(zai::ZAI_API_URL_ENV, "https://host.example/v1/messages");
	let url = |method| {
		credential("zai", method, "user-key", &[])
			.settings()
			.unwrap()
			.var(zai::ZAI_API_URL_ENV)
	};
	assert!(url(API_KEY_METHOD).is_err());
	assert_eq!(
		url("coding-plan").unwrap(),
		"https://api.z.ai/api/coding/paas/v4/chat/completions"
	);
}

#[test]
fn unknown_providers_methods_and_fields_are_refused() {
	assert_eq!(
		credential("local", API_KEY_METHOD, "key", &[]).validate(),
		Err(AccountCredentialError::UnknownProvider("local".into()))
	);
	assert_eq!(
		credential("openai", "coding-plan", "key", &[]).validate(),
		Err(AccountCredentialError::UnknownMethod {
			provider: "openai",
			method: "coding-plan".into()
		})
	);
	// An endpoint is ours to choose, so no method takes one.
	assert_eq!(
		credential("openai", API_KEY_METHOD, "key", &[("url", "https://10.0.0.1")]).validate(),
		Err(AccountCredentialError::InvalidField("url".into()))
	);
}

#[test]
fn a_secret_has_to_fit_its_kind() {
	for secret in ["", "  \n", "two\nlines", "ключ"] {
		assert_eq!(
			credential("openai", API_KEY_METHOD, secret, &[]).validate(),
			Err(AccountCredentialError::InvalidSecret),
			"{secret:?}"
		);
	}
	assert_eq!(credential("openai", API_KEY_METHOD, " key\n", &[]).validate(), Ok(()));

	let vertex = |secret: &str| credential("google-vertex", "service-account", secret, &[]).validate();
	assert_eq!(vertex(&service_account("user-project", TEST_KEY)), Ok(()));
	for secret in [
		"not json".to_owned(),
		service_account("user-project", "not a key"),
		service_account("", TEST_KEY),
		service_account("other/../project", TEST_KEY),
	] {
		assert_eq!(vertex(&secret), Err(AccountCredentialError::InvalidSecret));
	}
	assert_eq!(
		credential("chatgpt", "login", "sk-key", &[]).validate(),
		Err(AccountCredentialError::InvalidSecret)
	);
}

#[test]
fn fields_that_build_an_address_take_their_own_form_only() {
	let region = |value: &str| credential("amazon", API_KEY_METHOD, "key", &[("region", value)]).validate();
	assert_eq!(credential("amazon", API_KEY_METHOD, "key", &[]).validate(), Ok(()));
	for value in ["", "  ", "eu-west-1", " eu-west-1 "] {
		assert_eq!(region(value), Ok(()), "{value:?}");
	}
	for value in [
		"x.evil.example/",
		"EU-WEST-1",
		"-1",
		"1",
		&"a".repeat(MAX_REGION_LENGTH + 1),
	] {
		assert_eq!(
			region(value),
			Err(AccountCredentialError::InvalidField("region".into()))
		);
	}
	assert_eq!(region(&"a".repeat(MAX_REGION_LENGTH)), Ok(()));

	let account = |value: &str| credential("cloudflare", API_KEY_METHOD, "key", &[("account_id", value)]).validate();
	assert_eq!(account("023e105f4ecef8ad9ca31a8372d0c353"), Ok(()));
	for value in [
		"",
		"023e105f4ecef8ad9ca31a8372d0c35",
		"../../../../../../../../../../../",
	] {
		assert_eq!(
			account(value),
			Err(AccountCredentialError::InvalidField("account_id".into()))
		);
	}
	assert_eq!(
		credential("cloudflare", API_KEY_METHOD, "key", &[]).validate(),
		Err(AccountCredentialError::InvalidField("account_id".into()))
	);
}

#[test]
fn debug_never_prints_the_secret() {
	let credential = credential("openai", API_KEY_METHOD, "private", &[]);
	assert!(!format!("{credential:?}").contains("private"));
}
