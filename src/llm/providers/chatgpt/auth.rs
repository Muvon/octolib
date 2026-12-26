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

//! Sign in with ChatGPT.
//!
//! [`start_login`] signs in the host itself: it listens for the browser and
//! keeps the session in a file. [`AccountSignIn`] signs in one user of a server:
//! the server stores both halves itself, and the user brings back the address
//! the browser was sent to.
//!
//! OAuth 2.0 authorization code + PKCE against a loopback redirect. There is no
//! client secret: the first sign-in registers the app dynamically and the
//! callback returns its issued `client_id`, which later sign-ins and token
//! refreshes reuse. Each host also carries a stable `ext_agent_host_id`, chosen
//! before its first sign-in.
//! See <https://developers.openai.com/siwc/token-sharing-open-source/sign-in>

use crate::llm::providers::shared;
use anyhow::{Context, Result};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const AUTHORIZE_URL: &str = "https://auth.openai.com/api/accounts/authorize";
const TOKEN_URL: &str = "https://auth.openai.com/api/accounts/oauth/token";
const MODELS_URL: &str = "https://api.openai.com/v1/models";
const RESOURCE: &str = "https://api.openai.com/v1";
const SCOPE: &str = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";
/// The granted scope that bills requests to the user's ChatGPT plan.
const PLAN_USAGE_SCOPE: &str = "chatgpt.tokens.use.direct";
/// First-sign-in registration entrypoint, never a client id to keep.
const REGISTRATION_CLIENT_ID: &str = "dynamic_agent_client";
const CALLBACK_PATH: &str = "/callback";
/// Where the browser of a server's user ends up. Nothing listens there: OpenAI
/// accepts a loopback address only, and the user copies it from the browser.
const ACCOUNT_REDIRECT_URI: &str = "http://127.0.0.1:47811/callback";
/// An access token from a host that runs the sign-in itself. With it the provider
/// neither reads nor refreshes the session file.
pub(crate) const CHATGPT_ACCESS_TOKEN_ENV: &str = "CHATGPT_ACCESS_TOKEN";
/// OAuth error codes after which a refresh token never works again.
const ENDED_SESSION_CODES: [&str; 6] = [
	"invalid_grant",
	"invalid_refresh_token",
	"token_expired",
	"refresh_token_expired",
	"refresh_token_invalidated",
	"refresh_token_reused",
];
/// Upper bound on the callback request line; the real one is a few hundred bytes.
const MAX_REQUEST_LINE_BYTES: usize = 8192;
/// Refresh this early so a request and its retries never start on a dying token.
/// Bound on one token request; others may be waiting for its result.
const TOKEN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
const REFRESH_MARGIN_SECS: u64 = 300;
const AUTH_FILE: &str = "auth.json";
const HOST_ID_FILE: &str = "host-id";

const CALLBACK_OK_PAGE: &str = "<!doctype html><title>ChatGPT sign-in</title>\
    <p>Access approved. Return to the terminal.</p>";
const CALLBACK_FAILED_PAGE: &str = "<!doctype html><title>ChatGPT sign-in</title>\
    <p>Sign-in failed. See the terminal for details.</p>";

/// The ChatGPT account a host is signed in as.
#[derive(Debug, Clone)]
pub struct Account {
	/// Absent when the ID token carries no email claim.
	pub email: Option<String>,
}

/// A model the signed-in account can use on its plan.
#[derive(Debug, Clone)]
pub struct ChatGptModel {
	/// Model id for requests: `chatgpt:<slug>`.
	pub slug: String,
	pub display_name: String,
}

/// A signed-in registration: the issued client and its tokens.
#[derive(Clone, Serialize, Deserialize)]
struct Registration {
	client_id: String,
	subject: String,
	email: Option<String>,
	id_token: String,
	access_token: String,
	refresh_token: String,
	/// Access-token expiry, unix seconds.
	expires_at: u64,
	scope: String,
}

impl Registration {
	fn expires_soon(&self, now: u64) -> bool {
		self.expires_at <= now + REFRESH_MARGIN_SECS
	}

	/// Replace the tokens. The old refresh token stops working.
	async fn refresh(&mut self, token_url: &str) -> Result<()> {
		let tokens: RefreshResponse = token_request(
			token_url,
			&[
				("grant_type", "refresh_token"),
				("client_id", self.client_id.as_str()),
				("refresh_token", self.refresh_token.as_str()),
				("resource", RESOURCE),
			],
		)
		.await?;
		self.access_token = tokens.access_token;
		self.refresh_token = tokens.refresh_token;
		self.expires_at = unix_now()? + tokens.expires_in;
		Ok(())
	}
}

#[derive(Deserialize)]
struct CodeExchangeResponse {
	access_token: String,
	refresh_token: String,
	id_token: String,
	expires_in: u64,
	scope: String,
}

#[derive(Deserialize)]
struct RefreshResponse {
	access_token: String,
	refresh_token: String,
	expires_in: u64,
}

#[derive(Deserialize)]
struct IdTokenClaims {
	sub: String,
	nonce: String,
	email: Option<String>,
}

/// The ChatGPT session is over: the user has to sign in again.
#[derive(Debug, thiserror::Error)]
#[error("The ChatGPT sign-in has ended; sign in again")]
pub struct SessionEnded;

/// One authorization request and what is needed to check and redeem its answer.
#[derive(Serialize, Deserialize)]
struct Attempt {
	redirect_uri: String,
	state: String,
	nonce: String,
	code_verifier: String,
	/// Issued client id of an earlier registration; `None` on first sign-in.
	saved_client_id: Option<String>,
}

impl Attempt {
	fn new(redirect_uri: String, saved_client_id: Option<String>) -> Self {
		Self {
			redirect_uri,
			state: random_token(),
			nonce: random_token(),
			code_verifier: format!("{}{}", random_token(), random_token()),
			saved_client_id,
		}
	}

	fn authorize_url(&self, app_name: &str, host_id: &str) -> Result<String> {
		let code_challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(self.code_verifier.as_bytes()));
		Ok(reqwest::Url::parse_with_params(
			AUTHORIZE_URL,
			[
				(
					"client_id",
					self.saved_client_id.as_deref().unwrap_or(REGISTRATION_CLIENT_ID),
				),
				("agent_name_hint", app_name),
				("ext_agent_host_id", host_id),
				("response_type", "code"),
				("redirect_uri", self.redirect_uri.as_str()),
				("scope", SCOPE),
				("resource", RESOURCE),
				("state", self.state.as_str()),
				("nonce", self.nonce.as_str()),
				("code_challenge_method", "S256"),
				("code_challenge", code_challenge.as_str()),
			],
		)?
		.to_string())
	}

	/// Check the browser's answer. Returns the client id and code to redeem.
	fn accept(&self, callback: &HashMap<String, String>) -> Result<(String, String)> {
		if let Some(error) = callback.get("error") {
			anyhow::bail!(
				"ChatGPT sign-in was not approved: {} {}",
				error,
				callback
					.get("error_description")
					.map(String::as_str)
					.unwrap_or_default()
			);
		}
		anyhow::ensure!(
			callback.get("state") == Some(&self.state),
			"ChatGPT sign-in callback state does not match; start the sign-in again"
		);
		let code = callback
			.get("code")
			.context("ChatGPT sign-in callback has no authorization code")?;
		// A first sign-in registers the app; the callback carries the issued id.
		let client_id = callback
			.get("client_id")
			.or(self.saved_client_id.as_ref())
			.context("ChatGPT sign-in callback has no client id")?;
		Ok((client_id.clone(), code.clone()))
	}

	async fn redeem(&self, token_url: &str, client_id: String, code: &str) -> Result<Registration> {
		let tokens: CodeExchangeResponse = token_request(
			token_url,
			&[
				("grant_type", "authorization_code"),
				("client_id", client_id.as_str()),
				("code", code),
				("code_verifier", self.code_verifier.as_str()),
				("redirect_uri", self.redirect_uri.as_str()),
				("resource", RESOURCE),
			],
		)
		.await?;
		anyhow::ensure!(
			tokens.scope.split_whitespace().any(|scope| scope == PLAN_USAGE_SCOPE),
			"ChatGPT plan usage was not granted (granted scopes: {})",
			tokens.scope
		);
		let claims = id_token_claims(&tokens.id_token)?;
		anyhow::ensure!(
			claims.nonce == self.nonce,
			"ChatGPT ID token nonce does not match; start the sign-in again"
		);
		Ok(Registration {
			client_id,
			subject: claims.sub,
			email: claims.email,
			id_token: tokens.id_token,
			access_token: tokens.access_token,
			refresh_token: tokens.refresh_token,
			expires_at: unix_now()? + tokens.expires_in,
			scope: tokens.scope,
		})
	}
}

/// A sign-in of one user of a server, between the two halves. The server keeps
/// it secret and gives the user only [`AccountSignIn::authorize_url`].
#[derive(Serialize, Deserialize)]
pub struct AccountSignIn {
	host_id: String,
	attempt: Attempt,
}

impl AccountSignIn {
	/// Begin a sign-in, reusing the registration of the session it replaces.
	pub fn begin(previous: Option<&AccountSession>) -> Self {
		Self {
			host_id: previous.map_or_else(new_host_id, |session| session.host_id.clone()),
			attempt: Attempt::new(
				ACCOUNT_REDIRECT_URI.to_owned(),
				previous.map(|session| session.registration.client_id.clone()),
			),
		}
	}

	/// The page where the user approves access. `app_name` is suggested as the
	/// agent name there.
	pub fn authorize_url(&self, app_name: &str) -> Result<String> {
		self.attempt.authorize_url(app_name, &self.host_id)
	}

	/// Redeem the address the browser was sent to after the approval.
	pub async fn finish(&self, callback_url: &str) -> Result<AccountSession> {
		self.finish_at(TOKEN_URL, callback_url).await
	}

	async fn finish_at(&self, token_url: &str, callback_url: &str) -> Result<AccountSession> {
		let url = reqwest::Url::parse(callback_url.trim())
			.ok()
			.filter(|url| url.path() == CALLBACK_PATH)
			.context("This is not the address ChatGPT sent the browser to")?;
		let (client_id, code) = self.attempt.accept(&url.query_pairs().into_owned().collect())?;
		Ok(AccountSession {
			host_id: self.host_id.clone(),
			registration: self.attempt.redeem(token_url, client_id, &code).await?,
		})
	}
}

/// The ChatGPT session of one user of a server, which stores it as a secret.
#[derive(Serialize, Deserialize)]
pub struct AccountSession {
	host_id: String,
	registration: Registration,
}

impl AccountSession {
	pub fn from_secret(secret: &str) -> Result<Self> {
		// The parse error may quote a token.
		serde_json::from_str(secret).map_err(|_| anyhow::anyhow!("Invalid ChatGPT session"))
	}

	pub fn to_secret(&self) -> Result<String> {
		Ok(serde_json::to_string(self)?)
	}

	/// The account's address, when ChatGPT shares one.
	pub fn email(&self) -> Option<&str> {
		self.registration.email.as_deref()
	}

	pub fn access_token(&self) -> &str {
		&self.registration.access_token
	}

	pub(crate) fn secrets(&self) -> Vec<String> {
		vec![
			self.registration.access_token.clone(),
			self.registration.refresh_token.clone(),
			self.registration.id_token.clone(),
		]
	}

	/// Whether the access token is too close to its end to start a request on.
	pub fn needs_refresh(&self) -> Result<bool> {
		Ok(self.registration.expires_soon(unix_now()?))
	}

	/// The session with new tokens. The refresh token rotates, so the caller
	/// stores the result and lets no other refresh of this session run beside it.
	/// Fails with [`SessionEnded`] once the user has to sign in again.
	pub async fn refreshed(&self) -> Result<Self> {
		self.refreshed_at(TOKEN_URL).await
	}

	async fn refreshed_at(&self, token_url: &str) -> Result<Self> {
		let mut registration = self.registration.clone();
		registration.refresh(token_url).await?;
		Ok(Self {
			host_id: self.host_id.clone(),
			registration,
		})
	}
}

/// Whose session a request runs on.
#[derive(Clone)]
pub(super) enum Session {
	/// The host's own, kept and refreshed in a file.
	Saved,
	/// A token whose owner refreshes it.
	Token(String),
}

impl Session {
	/// Send a replayable request, recovering once on 401 where the session can.
	pub(super) async fn send<F: std::future::Future<Output = Result<shared::CapturedResponse>>>(
		&self,
		request: reqwest::RequestBuilder,
		send: impl Fn(reqwest::RequestBuilder) -> F,
	) -> Result<shared::CapturedResponse> {
		match self {
			Self::Saved => send_authenticated(request, send).await,
			Self::Token(token) => send(request.bearer_auth(token)).await,
		}
	}

	#[cfg(feature = "websockets")]
	pub(super) async fn access_token(&self, rejected_token: Option<&str>) -> Result<String> {
		match self {
			Self::Saved => access_token_at(&auth_dir()?.join(AUTH_FILE), TOKEN_URL, rejected_token).await,
			Self::Token(token) => {
				anyhow::ensure!(rejected_token.is_none(), "ChatGPT rejected the access token");
				Ok(token.clone())
			}
		}
	}
}

/// A sign-in waiting for the user to approve access in the browser.
pub struct PendingLogin {
	listener: TcpListener,
	authorize_url: String,
	attempt: Attempt,
	auth_path: PathBuf,
}

/// The account this host is signed in as, or `None` before the first sign-in.
pub fn current_account() -> Result<Option<Account>> {
	Ok(
		load_registration(&auth_dir()?.join(AUTH_FILE))?.map(|registration| Account {
			email: registration.email,
		}),
	)
}

/// Begin Sign in with ChatGPT. `app_name` is suggested as the agent name on the
/// consent page. Open [`PendingLogin::authorize_url`] in a browser, then await
/// [`PendingLogin::finish`].
pub async fn start_login(app_name: &str) -> Result<PendingLogin> {
	let dir = auth_dir()?;
	let host_id = host_id(&dir)?;
	let auth_path = dir.join(AUTH_FILE);
	let saved_client_id = load_registration(&auth_path)?.map(|registration| registration.client_id);

	let listener = TcpListener::bind("127.0.0.1:0")
		.await
		.context("Could not open the sign-in callback listener")?;
	let redirect_uri = format!("http://127.0.0.1:{}{}", listener.local_addr()?.port(), CALLBACK_PATH);
	let attempt = Attempt::new(redirect_uri, saved_client_id);

	Ok(PendingLogin {
		listener,
		authorize_url: attempt.authorize_url(app_name, &host_id)?,
		attempt,
		auth_path,
	})
}

impl PendingLogin {
	pub fn authorize_url(&self) -> &str {
		&self.authorize_url
	}

	/// Wait for the browser callback, exchange the code, and persist the session.
	pub async fn finish(self) -> Result<Account> {
		self.finish_with_token_url(TOKEN_URL).await
	}

	async fn finish_with_token_url(self, token_url: &str) -> Result<Account> {
		let callback = wait_for_callback(&self.listener).await?;
		let (client_id, code) = self.attempt.accept(&callback)?;

		// Serialize the exchange as well as the write: both login and refresh
		// can rotate the server-side credentials for this registration.
		let _lock = lock_refresh(&self.auth_path).await?;
		let registration = self.attempt.redeem(token_url, client_id, &code).await?;
		save_registration(&self.auth_path, &registration)?;

		Ok(Account {
			email: registration.email,
		})
	}
}

/// Models the signed-in account can use on its plan.
pub async fn list_models() -> Result<Vec<ChatGptModel>> {
	#[derive(Deserialize)]
	struct Catalog {
		models: Vec<CatalogModel>,
	}

	#[derive(Deserialize)]
	struct CatalogModel {
		slug: String,
		display_name: String,
		visibility: String,
	}

	let response = send_authenticated(shared::http_client().get(MODELS_URL), |request| {
		shared::send_and_read(request, None, None)
	})
	.await
	.context("ChatGPT model catalog request failed")?;
	if !response.status.is_success() {
		anyhow::bail!("ChatGPT model catalog error {}: {}", response.status, response.body);
	}
	let catalog: Catalog =
		serde_json::from_str(&response.body).context("ChatGPT model catalog returned an unexpected response")?;

	Ok(catalog
		.models
		.into_iter()
		.filter(|model| model.visibility == "list")
		.map(|model| ChatGptModel {
			slug: model.slug,
			display_name: model.display_name,
		})
		.collect())
}

/// Send a replayable request with current credentials, recovering once on 401.
async fn send_authenticated<F: std::future::Future<Output = Result<shared::CapturedResponse>>>(
	request: reqwest::RequestBuilder,
	send: impl Fn(reqwest::RequestBuilder) -> F,
) -> Result<shared::CapturedResponse> {
	send_authenticated_at(&auth_dir()?.join(AUTH_FILE), TOKEN_URL, request, send).await
}

async fn send_authenticated_at<F: std::future::Future<Output = Result<shared::CapturedResponse>>>(
	path: &Path,
	token_url: &str,
	request: reqwest::RequestBuilder,
	send: impl Fn(reqwest::RequestBuilder) -> F,
) -> Result<shared::CapturedResponse> {
	let access_token = access_token_at(path, token_url, None).await?;
	let first = request.try_clone().context("ChatGPT request body is not replayable")?;
	let response = send(first.bearer_auth(&access_token)).await?;
	if response.status != reqwest::StatusCode::UNAUTHORIZED {
		return Ok(response);
	}
	let access_token = access_token_at(path, token_url, Some(&access_token)).await?;
	send(request.bearer_auth(access_token)).await
}

/// Refresh near expiry or after rejection, without rotating the same token twice.
async fn access_token_at(path: &Path, token_url: &str, rejected_token: Option<&str>) -> Result<String> {
	let registration = require_registration(path)?;
	let needs_refresh = |registration: &Registration| -> Result<bool> {
		Ok(registration.expires_soon(unix_now()?) || rejected_token == Some(registration.access_token.as_str()))
	};
	if !needs_refresh(&registration)? {
		return Ok(registration.access_token);
	}

	let _lock = lock_refresh(path).await?;
	// Another request or login may have replaced the rejected token while we waited.
	let mut registration = require_registration(path)?;
	if needs_refresh(&registration)? {
		registration
			.refresh(token_url)
			.await
			.context("Refreshing the ChatGPT session failed; sign in again with `octomind login chatgpt --force`")?;
		save_registration(path, &registration)?;
	}

	Ok(registration.access_token)
}

/// The stored access token without refreshing it; proves a sign-in exists.
pub(super) fn stored_access_token() -> Result<String> {
	Ok(require_registration(&auth_dir()?.join(AUTH_FILE))?.access_token)
}

fn auth_dir() -> Result<PathBuf> {
	Ok(dirs::config_dir()
		.context("Could not determine config directory")?
		.join("octolib")
		.join("chatgpt"))
}

fn unix_now() -> Result<u64> {
	Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
}

fn random_token() -> String {
	uuid::Uuid::new_v4().simple().to_string()
}

fn new_host_id() -> String {
	format!("urn:uuid:{}", uuid::Uuid::new_v4())
}

/// This host's `ext_agent_host_id`, created and persisted before its first sign-in.
fn host_id(dir: &Path) -> Result<String> {
	let path = dir.join(HOST_ID_FILE);
	match fs::read_to_string(&path) {
		Ok(id) => Ok(id.trim().to_string()),
		Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
			let id = new_host_id();
			write_private(&path, id.as_bytes())?;
			Ok(id)
		}
		Err(error) => Err(error).with_context(|| format!("failed to read {}", path.display())),
	}
}

fn load_registration(path: &Path) -> Result<Option<Registration>> {
	match fs::read(path) {
		Ok(bytes) => serde_json::from_slice(&bytes)
			.map(Some)
			.with_context(|| format!("invalid ChatGPT credentials at {}", path.display())),
		Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
		Err(error) => Err(error).with_context(|| format!("failed to read {}", path.display())),
	}
}

fn require_registration(path: &Path) -> Result<Registration> {
	load_registration(path)?
		.with_context(|| format!("Not signed in with ChatGPT (no credentials at {})", path.display()))
}

fn save_registration(path: &Path, registration: &Registration) -> Result<()> {
	write_private(path, &serde_json::to_vec_pretty(registration)?)
}

/// Atomically write `content` readable by the owner only. The directory is
/// owner-only too, so the temp file staged before the rename never leaks.
fn write_private(path: &Path, content: &[u8]) -> Result<()> {
	let dir = crate::utils::config_file::parent_directory(path)?;
	fs::create_dir_all(dir)?;

	#[cfg(unix)]
	let permissions = {
		use std::os::unix::fs::PermissionsExt;
		fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
		Some(fs::Permissions::from_mode(0o600))
	};
	#[cfg(not(unix))]
	let permissions = None;

	crate::utils::config_file::atomic_write(path, content, permissions)
}

/// Exclusive cross-process lock serializing token refreshes. Refresh tokens
/// rotate, so two processes refreshing the same one would race and one would
/// keep a revoked token. Released when the returned file is dropped.
async fn lock_refresh(path: &Path) -> Result<fs::File> {
	let lock_path = path.with_file_name(format!(".{AUTH_FILE}.lock"));
	tokio::task::spawn_blocking(move || -> Result<fs::File> {
		let file = OpenOptions::new()
			.read(true)
			.write(true)
			.create(true)
			.truncate(false)
			.open(&lock_path)
			.with_context(|| format!("failed to open {}", lock_path.display()))?;
		fs4::FileExt::lock_exclusive(&file).with_context(|| format!("failed to lock {}", lock_path.display()))?;
		Ok(file)
	})
	.await?
}

async fn token_request<T: DeserializeOwned>(token_url: &str, form: &[(&str, &str)]) -> Result<T> {
	let response = shared::http_client()
		.post(token_url)
		.timeout(TOKEN_TIMEOUT)
		.form(form)
		.send()
		.await
		.context("ChatGPT token request failed")?;
	read_json(response, "ChatGPT token endpoint").await
}

async fn read_json<T: DeserializeOwned>(response: reqwest::Response, source: &str) -> Result<T> {
	let status = response.status();
	let body = response
		.text()
		.await
		.with_context(|| format!("Reading {source} response body (HTTP {status})"))?;
	if !status.is_success() {
		let error = anyhow::anyhow!("{} error {}: {}", source, status, body);
		return Err(if ends_session(&body) {
			error.context(SessionEnded)
		} else {
			error
		});
	}
	// The body may hold tokens, so it stays out of the parse error.
	serde_json::from_str(&body).with_context(|| format!("{} returned an unexpected response", source))
}

/// Whether an OAuth error body says that the session cannot be refreshed any more.
/// OpenAI names the code in `error` itself or in `error.code`.
fn ends_session(body: &str) -> bool {
	serde_json::from_str::<serde_json::Value>(body).is_ok_and(|body| {
		let error = &body["error"];
		error
			.as_str()
			.or_else(|| error["code"].as_str())
			.is_some_and(|code| ENDED_SESSION_CODES.contains(&code))
	})
}

/// Claims of the ID token. Its signature is not checked: the token comes
/// straight from the token endpoint over TLS, which OIDC Core §3.1.3.7 accepts
/// in place of signature validation.
fn id_token_claims(id_token: &str) -> Result<IdTokenClaims> {
	let payload = id_token.split('.').nth(1).context("ChatGPT ID token is not a JWT")?;
	let bytes = URL_SAFE_NO_PAD
		.decode(payload)
		.context("ChatGPT ID token payload is not base64url")?;
	serde_json::from_slice(&bytes).context("ChatGPT ID token payload is malformed")
}

/// Serve the loopback redirect until the browser lands on the callback path,
/// and return the callback's query parameters.
async fn wait_for_callback(listener: &TcpListener) -> Result<HashMap<String, String>> {
	// Browsers open speculative connections that may never send a request;
	// reading each connection on its own task keeps an idle one from blocking
	// the real callback. Dropping the set aborts the stragglers.
	let mut connections = tokio::task::JoinSet::new();

	loop {
		tokio::select! {
			accepted = listener.accept() => {
				let (mut stream, _) = accepted.context("Sign-in callback listener failed")?;
				connections.spawn(async move {
					let url = read_request(&mut stream).await?;
					Ok::<_, anyhow::Error>((url, stream))
				});
			}
			Some(joined) = connections.join_next() => {
				let (url, mut stream) = match joined? {
					Ok(request) => request,
					Err(error) => {
						tracing::debug!("ignoring sign-in callback connection: {}", error);
						continue;
					}
				};

				if url.path() != CALLBACK_PATH {
					let not_found = b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
					if let Err(error) = stream.write_all(not_found).await {
						tracing::debug!("sign-in callback 404 not delivered: {}", error);
					}
					continue;
				}

				let params: HashMap<String, String> = url.query_pairs().into_owned().collect();
				let page = if params.contains_key("error") {
					CALLBACK_FAILED_PAGE
				} else {
					CALLBACK_OK_PAGE
				};
				let response = format!(
					"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
					page.len(),
					page
				);
				// The parameters are in hand either way; a browser that hung up
				// early only misses the confirmation page.
				if let Err(error) = stream.write_all(response.as_bytes()).await {
					tracing::debug!("sign-in callback page not delivered: {}", error);
				}
				return Ok(params);
			}
		}
	}
}

/// Read the request line (`GET /callback?code=… HTTP/1.1`) and return its target as a URL.
async fn read_request(stream: &mut TcpStream) -> Result<reqwest::Url> {
	let mut buffer = Vec::new();
	let mut chunk = [0u8; 1024];
	let line_end = loop {
		if let Some(end) = buffer.windows(2).position(|pair| pair == b"\r\n") {
			break end;
		}
		anyhow::ensure!(buffer.len() <= MAX_REQUEST_LINE_BYTES, "request line too long");
		let read = stream.read(&mut chunk).await?;
		anyhow::ensure!(read > 0, "connection closed before the request line");
		buffer.extend_from_slice(&chunk[..read]);
	};

	let line = std::str::from_utf8(&buffer[..line_end])?;
	let target = line.split(' ').nth(1).context("malformed request line")?;
	Ok(reqwest::Url::parse(&format!("http://127.0.0.1{target}"))?)
}

#[cfg(test)]
pub(crate) fn test_session(access_token: &str, expires_at: u64) -> AccountSession {
	AccountSession {
		host_id: new_host_id(),
		registration: Registration {
			client_id: "client".to_owned(),
			subject: "user".to_owned(),
			email: None,
			id_token: String::new(),
			access_token: access_token.to_owned(),
			refresh_token: "refresh".to_owned(),
			expires_at,
			scope: SCOPE.to_owned(),
		},
	}
}

#[cfg(test)]
#[path = "auth_tests.rs"]
mod tests;
