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

//! Minimal local HTTP mock used by provider unit tests.
//!
//! Serves canned responses on a loopback listener so provider HTTP paths can
//! be exercised without touching the network. Providers point at the mock
//! through their `<PROVIDER>_API_URL` (or base-URL) environment overrides;
//! set those with [`EnvGuard`](super::env::EnvGuard) so they never leak.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

/// Requests one fixture answers before it stops on its own, so a runaway
/// client cannot spin the server thread forever.
const MAX_REQUESTS: usize = 64;
/// How long the accept loop sleeps between polls while it waits for a client
/// or for the fixture to be dropped.
const ACCEPT_POLL: Duration = Duration::from_millis(1);
/// Bound on the reads of one request. A client that connects and never
/// finishes sending must not pin the server thread, and with it the fixture's
/// drop, forever.
const REQUEST_READ_TIMEOUT: Duration = Duration::from_secs(10);

/// A loopback HTTP server that answers canned replies until it is dropped.
///
/// Dropping the fixture stops the server and waits for its thread, so the
/// listener and its descriptor are released with the fixture instead of living
/// on until 64 requests happen to arrive.
pub struct MockHttp {
	/// Full URL (including path) the server responds on.
	pub url: String,
	requests: Arc<Mutex<Vec<RecordedRequest>>>,
	shutdown: Arc<AtomicBool>,
	server: Option<JoinHandle<()>>,
}

/// What the mock saw: request line plus the decoded JSON body (when parseable).
#[derive(Clone, Debug)]
pub struct RecordedRequest {
	pub method: String,
	pub path: String,
	pub body: String,
	/// Header names lowercased, in arrival order.
	pub headers: Vec<(String, String)>,
}

impl RecordedRequest {
	/// The first value of a header, by case-insensitive name.
	pub fn header(&self, name: &str) -> Option<&str> {
		let name = name.to_ascii_lowercase();
		self.headers
			.iter()
			.find(|(key, _)| *key == name)
			.map(|(_, value)| value.as_str())
	}
}

impl MockHttp {
	/// Start a server replying to every request with `status` and `body`.
	///
	/// Tests that need different replies per call pass a Vec<(status, body)> —
	/// replies are consumed in order and the last one repeats.
	pub fn start(replies: Vec<(u16, String)>) -> Self {
		Self::start_with_headers(replies, Vec::new())
	}

	/// [`Self::start`] with `headers` on every reply, as a redirect's `Location`.
	pub fn start_with_headers(replies: Vec<(u16, String)>, response_headers: Vec<(String, String)>) -> Self {
		let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
		// The loop polls instead of blocking in "incoming", so the fixture can
		// stop it on drop: a blocking accept would keep the thread, the
		// listener and its descriptor alive after the test ended.
		listener.set_nonblocking(true).expect("non-blocking listener");
		let port = listener.local_addr().expect("local addr").port();
		let requests: Arc<Mutex<Vec<RecordedRequest>>> = Arc::new(Mutex::new(Vec::new()));
		let req_slot = Arc::clone(&requests);
		let shutdown = Arc::new(AtomicBool::new(false));
		let stop = Arc::clone(&shutdown);

		let server = std::thread::spawn(move || {
			let mut served = 0usize;
			while served < MAX_REQUESTS && !stop.load(Ordering::Acquire) {
				match listener.accept() {
					Ok((stream, _)) => {
						// The accepted stream may inherit the listener's
						// non-blocking mode; the handler reads it to completion.
						if stream.set_nonblocking(false).is_err() {
							break;
						}
						// Replies are consumed in order and the last one repeats.
						let reply = replies.get(served).or_else(|| replies.last()).cloned();
						served += 1;
						if handle_connection(stream, &req_slot, reply, &response_headers).is_err() {
							break;
						}
					}
					Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
						std::thread::sleep(ACCEPT_POLL);
					}
					Err(_) => break,
				}
			}
		});

		Self {
			url: format!("http://127.0.0.1:{port}/v1/chat/completions"),
			requests,
			shutdown,
			server: Some(server),
		}
	}

	/// Origin (scheme + host + port) without the canned chat-completions path,
	/// for providers that build their own paths from a base URL.
	pub fn base_url(&self) -> String {
		self.url
			.split_once("/v1/chat/completions")
			.map_or_else(|| self.url.clone(), |(base, _)| base.to_string())
	}

	/// Requests received so far.
	pub fn requests(&self) -> Vec<RecordedRequest> {
		self.requests.lock().map(|r| r.clone()).unwrap_or_default()
	}
}

impl Drop for MockHttp {
	fn drop(&mut self) {
		// Stop accepting, then wait for the thread: once this returns the
		// listener is closed and nothing answers on its port any more.
		self.shutdown.store(true, Ordering::Release);
		if let Some(server) = self.server.take() {
			// The thread reports I/O failures by returning; it has nothing to
			// panic on, so a join error can only be a bug in a test's own
			// thread-local state, which the join would already have printed.
			let _ = server.join();
		}
	}
}

fn handle_connection(
	stream: TcpStream,
	requests: &Arc<Mutex<Vec<RecordedRequest>>>,
	reply: Option<(u16, String)>,
	response_headers: &[(String, String)],
) -> std::io::Result<()> {
	stream.set_read_timeout(Some(REQUEST_READ_TIMEOUT))?;
	let mut reader = BufReader::new(stream.try_clone()?);
	let mut request_line = String::new();
	reader.read_line(&mut request_line)?;

	let mut content_length = 0usize;
	let mut headers = Vec::new();
	loop {
		let mut line = String::new();
		if reader.read_line(&mut line)? == 0 {
			return Ok(());
		}
		let trimmed = line.trim_end();
		if trimmed.is_empty() {
			break;
		}
		if let Some((name, value)) = trimmed.split_once(':') {
			let name = name.trim().to_ascii_lowercase();
			if name == "content-length" {
				content_length = value.trim().parse().unwrap_or(0);
			}
			headers.push((name, value.trim().to_string()));
		}
	}

	let mut body = vec![0u8; content_length];
	if content_length > 0 {
		reader.read_exact(&mut body)?;
	}

	let mut parts = request_line.split_whitespace();
	let method = parts.next().unwrap_or_default().to_string();
	let path = parts.next().unwrap_or_default().to_string();
	if let Ok(mut guard) = requests.lock() {
		guard.push(RecordedRequest {
			method,
			path,
			body: String::from_utf8_lossy(&body).to_string(),
			headers,
		});
	}

	let (status, response_body) = reply.unwrap_or((200, String::from("{}")));
	let content_type = if response_body.starts_with("data:")
		|| response_body.starts_with("event:")
		|| response_body.starts_with(':')
	{
		"text/event-stream"
	} else {
		"application/json"
	};
	let mut stream = stream;
	let extra_headers = response_headers
		.iter()
		.map(|(name, value)| format!("{name}: {value}\r\n"))
		.collect::<String>();
	write!(
		stream,
		"HTTP/1.1 {status} MOCK\r\nContent-Type: {content_type}\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
		response_body.len(),
		response_body
	)?;
	stream.flush()?;
	Ok(())
}

/// Standard OpenAI-compatible chat completion body for a plain text answer.
pub fn chat_completion_body(content: &str) -> String {
	format!(
		r#"{{"id":"mock-1","object":"chat.completion","choices":[{{"index":0,"message":{{"role":"assistant","content":{content}}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":12,"completion_tokens":7,"total_tokens":19}}}}"#,
		content = serde_json::json!(content)
	)
}

/// Chat completion body with one tool call and reasoning: 5 prompt tokens and
/// 20 completion tokens, of which `reasoning` are thinking.
#[cfg(feature = "llm")]
pub fn tool_call_body(call_id: &str, name: &str, arguments: &serde_json::Value, reasoning: u64) -> String {
	serde_json::json!({
		"id": "mock-2",
		"object": "chat.completion",
		"choices": [{
			"index": 0,
			"message": {
				"role": "assistant",
				"content": null,
				"reasoning_content": "pondering",
				"tool_calls": [{
					"id": call_id,
					"type": "function",
					"function": {"name": name, "arguments": arguments.to_string()}
				}]
			},
			"finish_reason": "tool_calls"
		}],
		"usage": {
			"prompt_tokens": 5,
			"completion_tokens": 20,
			"total_tokens": 25,
			"completion_tokens_details": {"reasoning_tokens": reasoning}
		}
	})
	.to_string()
}

#[cfg(test)]
#[path = "mock_http_tests.rs"]
mod tests;
