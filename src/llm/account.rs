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

//! Providers a user can bring with an account of their own: which ways in each
//! one has, and what a request on that account needs.
//!
//! A host stores an [`AccountCredential`] per user and builds the provider with
//! [`crate::llm::ProviderFactory::create_account_provider`]. Such a provider
//! never reads the process environment, so the host's own key, plan address or
//! protocol cannot reach a user's request.

use crate::llm::providers::{
	alibaba, amazon, anthropic, byteplus, cerebras, chatgpt, cloudflare, deepseek, featherless, fireworks,
	google_studio, google_vertex, groq, hetzner, isoquant, meta, minimax, moonshot, nvidia, ollama, openai, opencode,
	openrouter, reflection, tinker, together, webwright, xai, xiaomi, zai,
};
use crate::llm::settings::Settings;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

/// The method id of a plain pay-as-you-go API key.
pub const API_KEY_METHOD: &str = "api";

/// A provider and the ways a user can bring an account with it.
#[derive(Debug, Serialize)]
pub struct AccountProvider {
	pub id: &'static str,
	pub label: &'static str,
	pub methods: &'static [AccessMethod],
}

/// One way into a provider: its API, a subscription plan, or a sign-in.
#[derive(Debug, Serialize)]
pub struct AccessMethod {
	pub id: &'static str,
	pub label: &'static str,
	pub secret: SecretKind,
	pub fields: &'static [AccessField],
	/// The maker sells this plan for coding tools and may act on other use.
	pub coding_tools_only: bool,
	#[serde(skip)]
	secret_setting: &'static str,
	/// Settings that come with the method, such as the plan's own endpoint.
	#[serde(skip)]
	preset: &'static [(&'static str, &'static str)],
}

/// What the user hands over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SecretKind {
	/// One key to paste.
	ApiKey,
	/// The JSON key file of a Google Cloud service account.
	ServiceAccount,
	/// Sign in with ChatGPT; the secret is a [`chatgpt::AccountSession`].
	ChatgptLogin,
}

/// A value a method needs beside its secret. It is not a secret itself.
#[derive(Debug, Serialize)]
pub struct AccessField {
	pub id: &'static str,
	pub label: &'static str,
	pub example: &'static str,
	pub required: bool,
	#[serde(skip)]
	setting: &'static str,
	/// Fields become part of a host or a path, so each accepts its own form only.
	#[serde(skip)]
	valid: fn(&str) -> bool,
}

/// What one user brought for one provider.
#[derive(Clone)]
pub struct AccountCredential {
	pub provider: String,
	pub method: String,
	pub secret: String,
	pub fields: BTreeMap<String, String>,
}

impl std::fmt::Debug for AccountCredential {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("AccountCredential")
			.field("provider", &self.provider)
			.field("method", &self.method)
			.finish_non_exhaustive()
	}
}

/// Why a credential cannot be used. The text never contains the secret.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AccountCredentialError {
	#[error("Unsupported account provider '{0}'")]
	UnknownProvider(String),
	#[error("Provider '{provider}' has no access method '{method}'")]
	UnknownMethod { provider: &'static str, method: String },
	#[error("The secret is empty or malformed")]
	InvalidSecret,
	#[error("Field '{0}' is missing or malformed")]
	InvalidField(String),
}

impl AccountCredential {
	/// Check the credential against its method without any request.
	pub fn validate(&self) -> Result<(), AccountCredentialError> {
		self.settings().map(|_| ())
	}

	/// The parts of the secret as they travel in requests, for a host that keeps
	/// them out of what it stores or shows.
	pub fn secrets(&self) -> Vec<String> {
		match access_method(&self.provider, &self.method).map(|method| method.secret) {
			Ok(SecretKind::ServiceAccount) => google_vertex::service_account_secrets(&self.secret),
			Ok(SecretKind::ChatgptLogin) => self
				.chatgpt_session()
				.map_or_else(Vec::new, |session| session.secrets()),
			Ok(SecretKind::ApiKey) | Err(_) => vec![self.secret.trim().to_owned()],
		}
	}

	/// The account the secret names, when it names one: an address, not a key.
	pub fn account_name(&self) -> Option<String> {
		match access_method(&self.provider, &self.method).ok()?.secret {
			SecretKind::ApiKey => None,
			SecretKind::ServiceAccount => google_vertex::service_account_email(&self.secret),
			SecretKind::ChatgptLogin => self.chatgpt_session()?.email().map(str::to_owned),
		}
	}

	/// The session of a ChatGPT sign-in; `None` for every other method.
	pub fn chatgpt_session(&self) -> Option<chatgpt::AccountSession> {
		match access_method(&self.provider, &self.method) {
			Ok(method) if method.secret == SecretKind::ChatgptLogin => {
				chatgpt::AccountSession::from_secret(&self.secret).ok()
			}
			_ => None,
		}
	}

	/// The settings of a provider that runs on this credential alone.
	pub(crate) fn settings(&self) -> Result<Settings, AccountCredentialError> {
		let method = access_method(&self.provider, &self.method)?;
		let mut values: HashMap<&'static str, String> = method
			.preset
			.iter()
			.map(|(setting, value)| (*setting, (*value).to_owned()))
			.collect();
		values.insert(method.secret_setting, method.secret.setting_value(&self.secret)?);
		if let Some(unknown) = self
			.fields
			.keys()
			.find(|id| !method.fields.iter().any(|field| field.id == id.as_str()))
		{
			return Err(AccountCredentialError::InvalidField(unknown.clone()));
		}
		for field in method.fields {
			match self.fields.get(field.id).map(|value| value.trim()) {
				Some(value) if !value.is_empty() => {
					if !(field.valid)(value) {
						return Err(AccountCredentialError::InvalidField(field.id.to_owned()));
					}
					values.insert(field.setting, value.to_owned());
				}
				_ if field.required => return Err(AccountCredentialError::InvalidField(field.id.to_owned())),
				_ => {}
			}
		}
		Ok(Settings::of_account(values))
	}
}

impl SecretKind {
	/// The secret in the form the provider reads it from its settings.
	fn setting_value(self, secret: &str) -> Result<String, AccountCredentialError> {
		let secret = secret.trim();
		if secret.is_empty() {
			return Err(AccountCredentialError::InvalidSecret);
		}
		match self {
			// A key travels in a header.
			Self::ApiKey if secret.chars().any(|c| c.is_control() || !c.is_ascii()) => {
				Err(AccountCredentialError::InvalidSecret)
			}
			Self::ApiKey => Ok(secret.to_owned()),
			Self::ServiceAccount if google_vertex::is_service_account(secret) => Ok(secret.to_owned()),
			Self::ServiceAccount => Err(AccountCredentialError::InvalidSecret),
			Self::ChatgptLogin => chatgpt::AccountSession::from_secret(secret)
				.map(|session| session.access_token().to_owned())
				.map_err(|_| AccountCredentialError::InvalidSecret),
		}
	}
}

/// Every provider a user can bring, in the order to list them.
pub fn account_providers() -> &'static [AccountProvider] {
	ACCOUNT_PROVIDERS
}

/// One account provider by id.
pub fn account_provider(id: &str) -> Option<&'static AccountProvider> {
	ACCOUNT_PROVIDERS.iter().find(|provider| provider.id == id)
}

/// One access method of a provider.
pub fn access_method(provider: &str, method: &str) -> Result<&'static AccessMethod, AccountCredentialError> {
	let provider =
		account_provider(provider).ok_or_else(|| AccountCredentialError::UnknownProvider(provider.to_owned()))?;
	provider
		.methods
		.iter()
		.find(|candidate| candidate.id == method)
		.ok_or_else(|| AccountCredentialError::UnknownMethod {
			provider: provider.id,
			method: method.to_owned(),
		})
}

const fn api_key(secret_setting: &'static str) -> AccessMethod {
	AccessMethod {
		id: API_KEY_METHOD,
		label: "API key",
		secret: SecretKind::ApiKey,
		fields: &[],
		coding_tools_only: false,
		secret_setting,
		preset: &[],
	}
}

/// A subscription with keys of its own. `preset` names its endpoint when that is not the API's.
const fn plan(
	id: &'static str,
	label: &'static str,
	secret_setting: &'static str,
	preset: &'static [(&'static str, &'static str)],
) -> AccessMethod {
	AccessMethod {
		id,
		label,
		preset,
		..api_key(secret_setting)
	}
}

const CLOUDFLARE_ACCOUNT_ID_LENGTH: usize = 32;

fn is_cloudflare_account_id(value: &str) -> bool {
	value.len() == CLOUDFLARE_ACCOUNT_ID_LENGTH && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Longest region or location id accepted; the ones in use are under 30.
const MAX_REGION_LENGTH: usize = 40;

fn is_region(value: &str) -> bool {
	value.len() <= MAX_REGION_LENGTH
		&& value.starts_with(|c: char| c.is_ascii_lowercase())
		&& value
			.bytes()
			.all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

// Plan endpoints, from the makers' own pages:
// https://docs.z.ai/devpack/quick-start
// https://www.kimi.com/code/docs/en/
// https://www.alibabacloud.com/help/en/model-studio/base-url
// https://mimo.mi.com/docs/en-US/tokenplan/Token%20Plan/quick-access
// https://docs.byteplus.com/en/docs/ModelArk/2188959
// MiniMax serves its Token Plan keys on the API's own endpoint
// (https://platform.minimax.io/docs/token-plan/quickstart).
static ACCOUNT_PROVIDERS: &[AccountProvider] = &[
	AccountProvider {
		id: "chatgpt",
		label: "ChatGPT",
		methods: &[AccessMethod {
			id: "login",
			label: "ChatGPT plan",
			secret: SecretKind::ChatgptLogin,
			..api_key(chatgpt::CHATGPT_ACCESS_TOKEN_ENV)
		}],
	},
	AccountProvider {
		id: "openai",
		label: "OpenAI",
		methods: &[api_key(openai::OPENAI_API_KEY_ENV)],
	},
	AccountProvider {
		id: "anthropic",
		label: "Anthropic",
		methods: &[api_key(anthropic::ANTHROPIC_API_KEY_ENV)],
	},
	AccountProvider {
		id: "google-studio",
		label: "Google AI Studio",
		methods: &[api_key(google_studio::GOOGLE_STUDIO_API_KEY_ENV)],
	},
	AccountProvider {
		id: "google-vertex",
		label: "Google Vertex AI",
		methods: &[AccessMethod {
			id: "service-account",
			label: "Service account",
			secret: SecretKind::ServiceAccount,
			fields: &[AccessField {
				id: "location",
				label: "Location",
				example: "global",
				required: false,
				setting: google_vertex::GOOGLE_VERTEX_LOCATION_ENV,
				valid: is_region,
			}],
			..api_key(google_vertex::GOOGLE_VERTEX_CREDENTIALS_ENV)
		}],
	},
	AccountProvider {
		id: "amazon",
		label: "Amazon Bedrock",
		methods: &[AccessMethod {
			fields: &[AccessField {
				id: "region",
				label: "Region",
				example: "us-east-1",
				required: false,
				setting: amazon::AWS_BEDROCK_REGION_ENV,
				valid: is_region,
			}],
			..api_key(amazon::AWS_BEARER_TOKEN_BEDROCK_ENV)
		}],
	},
	AccountProvider {
		id: "cloudflare",
		label: "Cloudflare Workers AI",
		methods: &[AccessMethod {
			id: "api-token",
			label: "API token",
			fields: &[AccessField {
				id: "account_id",
				label: "Account ID",
				example: "023e105f4ecef8ad9ca31a8372d0c353",
				required: true,
				setting: cloudflare::CLOUDFLARE_ACCOUNT_ID_ENV,
				valid: is_cloudflare_account_id,
			}],
			..api_key(cloudflare::CLOUDFLARE_API_KEY_ENV)
		}],
	},
	AccountProvider {
		id: "openrouter",
		label: "OpenRouter",
		methods: &[api_key(openrouter::OPENROUTER_API_KEY_ENV)],
	},
	AccountProvider {
		id: "zai",
		label: "Z.ai",
		methods: &[
			api_key(zai::ZAI_API_KEY_ENV),
			plan(
				"coding-plan",
				"Coding Plan",
				zai::ZAI_API_KEY_ENV,
				&[(
					zai::ZAI_API_URL_ENV,
					"https://api.z.ai/api/coding/paas/v4/chat/completions",
				)],
			),
		],
	},
	AccountProvider {
		id: "moonshot",
		label: "Moonshot AI",
		methods: &[
			api_key(moonshot::MOONSHOT_API_KEY_ENV),
			plan(
				"kimi-code",
				"Kimi Code",
				moonshot::MOONSHOT_API_KEY_ENV,
				&[(
					moonshot::MOONSHOT_API_URL_ENV,
					"https://api.kimi.com/coding/v1/chat/completions",
				)],
			),
		],
	},
	AccountProvider {
		id: "alibaba",
		label: "Alibaba Cloud",
		methods: &[
			api_key(alibaba::ALIBABA_API_KEY_ENV),
			AccessMethod {
				coding_tools_only: true,
				..plan(
					"token-plan",
					"Token Plan (Singapore)",
					alibaba::ALIBABA_API_KEY_ENV,
					&[(
						alibaba::ALIBABA_API_URL_ENV,
						"https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1/chat/completions",
					)],
				)
			},
			AccessMethod {
				coding_tools_only: true,
				..plan(
					"coding-plan",
					"Coding Plan (Singapore)",
					alibaba::ALIBABA_API_KEY_ENV,
					&[(
						alibaba::ALIBABA_API_URL_ENV,
						"https://coding-intl.dashscope.aliyuncs.com/v1/chat/completions",
					)],
				)
			},
		],
	},
	AccountProvider {
		id: "minimax",
		label: "MiniMax",
		methods: &[
			api_key(minimax::MINIMAX_API_KEY_ENV),
			plan("token-plan", "Token Plan", minimax::MINIMAX_API_KEY_ENV, &[]),
		],
	},
	AccountProvider {
		id: "xiaomi",
		label: "Xiaomi MiMo",
		methods: &[
			api_key(xiaomi::XIAOMI_API_KEY_ENV),
			plan(
				"token-plan-sgp",
				"Token Plan (Singapore)",
				xiaomi::XIAOMI_API_KEY_ENV,
				&[(
					xiaomi::XIAOMI_API_URL_ENV,
					"https://token-plan-sgp.xiaomimimo.com/v1/chat/completions",
				)],
			),
			plan(
				"token-plan-ams",
				"Token Plan (Europe)",
				xiaomi::XIAOMI_API_KEY_ENV,
				&[(
					xiaomi::XIAOMI_API_URL_ENV,
					"https://token-plan-ams.xiaomimimo.com/v1/chat/completions",
				)],
			),
			plan(
				"token-plan-cn",
				"Token Plan (China)",
				xiaomi::XIAOMI_API_KEY_ENV,
				&[(
					xiaomi::XIAOMI_API_URL_ENV,
					"https://token-plan-cn.xiaomimimo.com/v1/chat/completions",
				)],
			),
		],
	},
	AccountProvider {
		id: "byteplus",
		label: "BytePlus",
		methods: &[
			api_key(byteplus::BYTEPLUS_API_KEY_ENV),
			AccessMethod {
				coding_tools_only: true,
				..plan(
					"coding-plan",
					"Coding Plan",
					byteplus::BYTEPLUS_API_KEY_ENV,
					&[(
						byteplus::BYTEPLUS_API_URL_ENV,
						"https://ark.ap-southeast.bytepluses.com/api/coding/v3/chat/completions",
					)],
				)
			},
		],
	},
	AccountProvider {
		id: "deepseek",
		label: "DeepSeek",
		methods: &[api_key(deepseek::DEEPSEEK_API_KEY_ENV)],
	},
	AccountProvider {
		id: "xai",
		label: "xAI",
		methods: &[api_key(xai::XAI_API_KEY_ENV)],
	},
	AccountProvider {
		id: "meta",
		label: "Meta",
		methods: &[api_key(meta::META_API_KEY_ENV)],
	},
	AccountProvider {
		id: "ollama",
		label: "Ollama Cloud",
		methods: &[api_key(ollama::OLLAMA_API_KEY_ENV)],
	},
	AccountProvider {
		id: "together",
		label: "Together AI",
		methods: &[api_key(together::TOGETHER_API_KEY_ENV)],
	},
	AccountProvider {
		id: "fireworks",
		label: "Fireworks AI",
		methods: &[api_key(fireworks::FIREWORKS_API_KEY_ENV)],
	},
	AccountProvider {
		id: "groq",
		label: "Groq",
		methods: &[api_key(groq::GROQ_API_KEY_ENV)],
	},
	AccountProvider {
		id: "cerebras",
		label: "Cerebras",
		methods: &[api_key(cerebras::CEREBRAS_API_KEY_ENV)],
	},
	AccountProvider {
		id: "nvidia",
		label: "NVIDIA",
		methods: &[api_key(nvidia::NVIDIA_API_KEY_ENV)],
	},
	AccountProvider {
		id: "featherless",
		label: "Featherless AI",
		methods: &[api_key(featherless::FEATHERLESS_API_KEY_ENV)],
	},
	AccountProvider {
		id: "hetzner",
		label: "Hetzner",
		methods: &[api_key(hetzner::HETZNER_API_KEY_ENV)],
	},
	AccountProvider {
		id: "isoquant",
		label: "IsoQuant",
		methods: &[api_key(isoquant::ISOQUANT_API_KEY_ENV)],
	},
	AccountProvider {
		id: "tinker",
		label: "Tinker",
		methods: &[api_key(tinker::TINKER_API_KEY_ENV)],
	},
	AccountProvider {
		id: "reflection",
		label: "Reflection AI",
		methods: &[api_key(reflection::REFLECTION_API_KEY_ENV)],
	},
	AccountProvider {
		id: "webwright",
		label: "Webwright",
		methods: &[api_key(webwright::WEBWRIGHT_API_KEY_ENV)],
	},
	AccountProvider {
		id: "opencode-zen",
		label: "OpenCode Zen",
		methods: &[api_key(opencode::OPENCODE_API_KEY_ENV)],
	},
	AccountProvider {
		id: "opencode-go",
		label: "OpenCode Go",
		methods: &[api_key(opencode::OPENCODE_API_KEY_ENV)],
	},
];

#[cfg(test)]
#[path = "account_tests.rs"]
mod tests;
