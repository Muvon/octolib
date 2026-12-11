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

//! Transport, trust-boundary and source-handling tests for the shared media
//! layer. Every adapter in `providers/` inherits these contracts, so they are
//! pinned here once: what may be sent, what is refused before a request is
//! built, how a body is bounded, and which failure a caller gets back.

use super::*;
use crate::test_support::mock_http::MockHttp;
use std::io::{Read as _, Write as _};

/// Answer the first connection with `reply`, then close. `MockHttp` always
/// frames a complete response with a Content-Length; a test that needs chunked
/// encoding or a server that never answers needs the raw socket.
fn serve_raw(reply: &'static [u8]) -> String {
	let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
	let address = listener.local_addr().expect("local addr");
	std::thread::spawn(move || {
		if let Ok((mut stream, _)) = listener.accept() {
			// Drain the request head so the client does not see a reset.
			let mut head = [0_u8; 1024];
			let _ = stream.read(&mut head);
			let _ = stream.write_all(reply);
			let _ = stream.flush();
		}
	});
	format!("http://{address}/")
}

/// Accept a connection and never send a response head.
fn serve_silent() -> String {
	let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
	let address = listener.local_addr().expect("local addr");
	std::thread::spawn(move || {
		if let Ok((_stream, _)) = listener.accept() {
			std::thread::sleep(Duration::from_secs(2));
		}
	});
	format!("http://{address}/")
}

/// `Result::unwrap_err` needs `T: Debug`; `CapturedResponse` deliberately has none.
fn error_of<T>(result: MediaResult<T>) -> MediaError {
	match result {
		Err(error) => error,
		Ok(_) => panic!("expected a failure"),
	}
}

fn temp_path(name: &str) -> std::path::PathBuf {
	std::env::temp_dir().join(format!("octolib-media-{}-{name}", std::process::id()))
}

fn handle(remote_id: &str) -> JobHandle {
	JobHandle {
		provider: "replicate".to_string(),
		model: "owner/model".to_string(),
		task: MediaTask::TextToImage,
		remote_id: remote_id.to_string(),
		cost_estimate: None,
		warnings: Vec::new(),
		expected_outputs: None,
	}
}

// ---------------------------------------------------------------- trust zone

/// A provider artifact URL must not be able to redirect the download into
/// another trust zone (a metadata service, an internal host).
#[tokio::test]
async fn the_artifact_client_does_not_follow_a_redirect() {
	let url = serve_raw(
		b"HTTP/1.1 302 Found\r\nLocation: https://metadata.example.test/latest\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
	);
	let response = artifact_http_client()
		.get(&url)
		.send()
		.await
		.expect("redirect is returned");
	assert_eq!(response.status(), reqwest::StatusCode::FOUND);
	assert_eq!(
		response
			.headers()
			.get(reqwest::header::LOCATION)
			.map(|value| value.to_str().unwrap_or_default()),
		Some("https://metadata.example.test/latest"),
		"the redirect must be handed back, not followed"
	);
}

#[test]
fn provider_options_are_scoped_to_the_provider_that_reads_them() {
	let mut options = ProviderOptions::new();
	options.insert("fal".to_string(), serde_json::json!({"num_images": 2}));
	assert!(matches!(
		provider_options(&options, "replicate"),
		Err(MediaError::InvalidRequest(message)) if message.contains("'fal'") && message.contains("replicate")
	));

	let mut wrong_shape = ProviderOptions::new();
	wrong_shape.insert("replicate".to_string(), serde_json::json!(["not", "an", "object"]));
	assert!(matches!(
		provider_options(&wrong_shape, "replicate"),
		Err(MediaError::InvalidRequest(message)) if message.contains("must be a JSON object")
	));

	let mut null_namespace = ProviderOptions::new();
	null_namespace.insert("replicate".to_string(), Value::Null);
	assert!(provider_options(&null_namespace, "replicate")
		.expect("null is the empty set")
		.is_empty());

	let mut options = ProviderOptions::new();
	options.insert("replicate".to_string(), serde_json::json!({"seed": 7}));
	let scoped = provider_options(&options, "replicate").expect("own namespace");
	assert_eq!(scoped.get("seed").and_then(Value::as_u64), Some(7));
}

#[test]
fn a_handle_from_another_provider_or_task_is_refused() {
	let error = validate_handle(&handle("abc"), "fal", &[MediaTask::TextToImage]).unwrap_err();
	assert!(matches!(
		error,
		MediaError::WrongJobHandle {
			expected_provider,
			expected_task: MediaTask::TextToImage
		} if expected_provider == "fal"
	));

	let error = validate_handle(&handle("abc"), "replicate", &[MediaTask::TextToVideo]).unwrap_err();
	assert!(matches!(
		error,
		MediaError::WrongJobHandle {
			expected_provider,
			expected_task: MediaTask::TextToVideo
		} if expected_provider == "replicate"
	));
}

/// The remote id becomes a URL path segment, so anything outside the safe
/// alphabet would let a provider response steer the next poll elsewhere.
#[test]
fn a_handle_remote_id_must_be_a_safe_path_segment() {
	for remote_id in ["", "abc/../../jobs", "abc def", "abc?x=1", "abc%2f"] {
		let error = validate_handle(&handle(remote_id), "replicate", &[MediaTask::TextToImage]).unwrap_err();
		assert!(
			matches!(error, MediaError::InvalidRequest(_)),
			"{remote_id:?} must be refused, got {error}"
		);
	}
	for remote_id in ["abc", "job-1", "job_1.2"] {
		validate_handle(&handle(remote_id), "replicate", &[MediaTask::TextToImage])
			.unwrap_or_else(|error| panic!("{remote_id:?} must be accepted: {error}"));
	}
}

// ------------------------------------------------------------------- sources

#[test]
fn inline_bytes_become_a_base64_data_url() {
	let source = MediaSource::Bytes {
		data: b"image".to_vec(),
		media_type: "image/png".to_string(),
	};
	assert_eq!(
		source_to_data_or_uri(&source, 64).expect("data url"),
		"data:image/png;base64,aW1hZ2U="
	);

	let (data, media_type) = source_to_bytes(&source, 64).expect("bytes");
	assert_eq!(data, b"image");
	assert_eq!(media_type, "image/png");
}

#[test]
fn inline_bytes_are_validated_and_bounded_before_they_are_encoded() {
	let oversized = MediaSource::Bytes {
		data: vec![0_u8; 9],
		media_type: "image/png".to_string(),
	};
	assert!(matches!(
		source_to_data_or_uri(&oversized, 8),
		Err(MediaError::SourceTooLarge { actual: 9, maximum: 8 })
	));

	let untyped = MediaSource::Bytes {
		data: b"image".to_vec(),
		media_type: "not a media type".to_string(),
	};
	assert!(matches!(
		source_to_data_or_uri(&untyped, 64),
		Err(MediaError::InvalidRequest(message)) if message.contains("invalid media type")
	));
}

#[test]
fn a_local_file_is_read_as_a_data_url_and_as_bytes() {
	let path = temp_path("source-ok.png");
	std::fs::write(&path, b"file-bytes").expect("write fixture");
	let source = MediaSource::File {
		path: path.clone(),
		media_type: Some("image/png".to_string()),
	};

	let uri = source_to_data_or_uri(&source, 64).expect("data url");
	assert_eq!(uri, "data:image/png;base64,ZmlsZS1ieXRlcw==");

	let (data, media_type) = source_to_bytes(&source, 64).expect("bytes");
	assert_eq!(data, b"file-bytes");
	assert_eq!(media_type, "image/png");

	let (encoded, media_type) = source_to_base64(&source, 64).expect("base64");
	assert_eq!(encoded, "ZmlsZS1ieXRlcw==");
	assert_eq!(media_type, "image/png");

	std::fs::remove_file(&path).expect("clean fixture");
}

#[test]
fn a_local_file_needs_a_media_type_and_must_exist() {
	let path = temp_path("source-untyped.bin");
	std::fs::write(&path, b"file-bytes").expect("write fixture");
	let untyped = MediaSource::File {
		path: path.clone(),
		media_type: None,
	};
	assert!(matches!(
		source_to_data_or_uri(&untyped, 64),
		Err(MediaError::InvalidRequest(message)) if message.contains("media_type is required")
	));
	assert!(matches!(
		source_to_bytes(&untyped, 64),
		Err(MediaError::InvalidRequest(message)) if message.contains("media_type is required")
	));
	std::fs::remove_file(&path).expect("clean fixture");

	let missing = MediaSource::File {
		path: temp_path("source-absent.bin"),
		media_type: Some("image/png".to_string()),
	};
	assert!(matches!(source_to_data_or_uri(&missing, 64), Err(MediaError::Io(_))));
	assert!(matches!(source_to_bytes(&missing, 64), Err(MediaError::Io(_))));
}

/// A provider file id has no meaning to an adapter that does not own the
/// upload contract, and a URL must never be fetched implicitly.
#[test]
fn provider_file_ids_and_urls_are_not_inlined() {
	let provider_file = MediaSource::ProviderFile {
		id: "file-1".to_string(),
		media_type: None,
	};
	assert!(matches!(
		source_to_data_or_uri(&provider_file, 64),
		Err(MediaError::InvalidRequest(message)) if message.contains("provider-specific upload")
	));

	let url = MediaSource::Url {
		url: "https://cdn.example.test/a.png".to_string(),
		media_type: None,
	};
	assert!(matches!(
		source_to_bytes(&url, 64),
		Err(MediaError::InvalidRequest(message)) if message.contains("URL download is intentionally opt-in")
	));
}

#[test]
fn only_base64_data_urls_are_decoded() {
	let (bytes, media_type) = decode_data_url("data:image/png;base64,aW1hZ2U=").expect("decoded");
	assert_eq!(bytes, b"image");
	assert_eq!(media_type, "image/png");

	for (value, expected) in [
		("https://cdn.example.test/a.png", "expected a data URL"),
		("data:image/png;base64", "malformed data URL"),
		("data:image/png,aW1hZ2U=", "only base64 data URLs are supported"),
	] {
		let error = decode_data_url(value).unwrap_err();
		assert!(
			matches!(&error, MediaError::InvalidResponse { message, .. } if message == expected),
			"{value:?} gave {error}"
		);
	}

	assert!(matches!(
		decode_data_url("data:image/png;base64,not base64!"),
		Err(MediaError::Base64(_))
	));
}

#[test]
fn a_media_type_is_inferred_from_the_url_extension_case_insensitively() {
	for (url, expected) in [
		("https://cdn.example.test/a.PNG?token=1", "image/png"),
		("https://cdn.example.test/a.jpg", "image/jpeg"),
		("https://cdn.example.test/a.jpeg", "image/jpeg"),
		("https://cdn.example.test/a.webp", "image/webp"),
		("https://cdn.example.test/a.svg", "image/svg+xml"),
		("https://cdn.example.test/a.mp4", "video/mp4"),
		("https://cdn.example.test/a.webm", "video/webm"),
		("https://cdn.example.test/a.mov", "video/quicktime"),
		("https://cdn.example.test/a.mp3", "audio/mpeg"),
		("https://cdn.example.test/a.wav", "audio/wav"),
		("https://cdn.example.test/a.flac", "audio/flac"),
		("https://cdn.example.test/a.ogg", "audio/ogg"),
		("https://cdn.example.test/a.bin", "video/mp4"),
	] {
		assert_eq!(media_type_from_url(url, "video/mp4"), expected, "{url}");
	}
}

#[test]
fn media_types_must_look_like_a_type_and_subtype() {
	for valid in ["image/png", "audio/mpeg", "application/vnd.api+json"] {
		validate_media_type(valid).unwrap_or_else(|error| panic!("{valid} must be accepted: {error}"));
	}
	for invalid in ["", "image", "image/png; charset=utf-8", "image png", &"a/".repeat(64)] {
		assert!(validate_media_type(invalid).is_err(), "{invalid:?} must be refused");
	}
}

#[test]
fn media_uris_reject_unsafe_and_unsupported_values() {
	let long = format!("https://cdn.example.test/{}", "a".repeat(8200));
	assert!(validate_uri(&long).is_err(), "an oversized URI must be refused");
	assert!(
		validate_uri("https://cdn.example.test/a.png\r\nX-Evil: 1").is_err(),
		"a header-injecting URI must be refused"
	);
	assert!(matches!(
		validate_uri("ftp://cdn.example.test/a.png"),
		Err(MediaError::InvalidRequest(message)) if message.contains("unsupported scheme")
	));
	assert!(matches!(
		validate_uri("https://user:secret@cdn.example.test/a.png"),
		Err(MediaError::InvalidRequest(message)) if message.contains("no embedded credentials")
	));

	assert_eq!(
		validate_uri("https://cdn.example.test/a.png").expect("https is accepted"),
		"https://cdn.example.test/a.png"
	);
	assert!(validate_uri("gs://bucket/path/a.png").is_ok());
	assert!(
		validate_uri("gs://bucket").is_err(),
		"an object-storage URI needs an object path"
	);
	assert!(
		validate_uri("s3://bucket/").is_err(),
		"an object-storage URI needs an object path"
	);
	assert!(validate_uri("s3://bucket/with space/a.png").is_err());
}

// ----------------------------------------------------------------- transport

/// No media provider documents an idempotency key, so under the default
/// policy the caller must hear that instead of silently losing the key.
#[tokio::test]
async fn an_idempotency_key_is_refused_when_the_provider_does_not_document_it() {
	let options = RequestOptions {
		idempotency_key: Some("key-1".to_string()),
		..RequestOptions::default()
	};
	let error = error_of(
		send("provider", &options, || {
			crate::http::http_client().get("http://127.0.0.1:1/")
		})
		.await,
	);
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. } if parameter == "request_options.idempotency_key"
	));

	let error = error_of(
		send_stream("provider", &options, || {
			crate::http::http_client().get("http://127.0.0.1:1/")
		})
		.await,
	);
	assert!(matches!(
		error,
		MediaError::UnsupportedParameter { parameter, .. } if parameter == "request_options.idempotency_key"
	));
}

/// A cancelled request must not create a paid job: nothing may reach the
/// provider, on either transport.
#[tokio::test]
async fn a_cancelled_request_never_reaches_the_provider() {
	let mock = MockHttp::start(vec![(200, "{}".to_string())]);
	let (sender, receiver) = tokio::sync::watch::channel(true);
	let options = RequestOptions {
		cancellation_token: Some(receiver),
		..RequestOptions::default()
	};

	let error = error_of(send("provider", &options, || crate::http::http_client().get(mock.base_url())).await);
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("cancelled before remote submission")
	));
	assert!(mock.requests().is_empty(), "a cancelled request must not be sent");

	let error = error_of(send_stream("provider", &options, || crate::http::http_client().get(mock.base_url())).await);
	assert!(matches!(error, MediaError::InvalidRequest(_)));
	assert!(mock.requests().is_empty(), "a cancelled stream must not be sent");
	drop(sender);
}

#[tokio::test]
async fn extra_headers_reach_the_provider_but_never_override_auth_or_content_type() {
	let mock = MockHttp::start(vec![(200, "{}".to_string())]);
	let mut extra = HashMap::new();
	extra.insert("X-Trace".to_string(), "abc".to_string());
	let options = RequestOptions {
		extra_headers: Some(extra),
		..RequestOptions::default()
	};
	let response = send("provider", &options, || crate::http::http_client().get(mock.base_url()))
		.await
		.expect("sent");
	assert_eq!(response.status.as_u16(), 200);
	assert_eq!(mock.requests()[0].header("x-trace"), Some("abc"));

	for reserved in ["Authorization", "content-type"] {
		let mut extra = HashMap::new();
		extra.insert(reserved.to_string(), "overridden".to_string());
		let options = RequestOptions {
			extra_headers: Some(extra),
			..RequestOptions::default()
		};
		let error = error_of(send("provider", &options, || crate::http::http_client().get(mock.base_url())).await);
		assert!(
			matches!(&error, MediaError::InvalidRequest(message) if message.contains("cannot override")),
			"{reserved} gave {error}"
		);
	}

	let mut extra = HashMap::new();
	extra.insert("not a header".to_string(), "x".to_string());
	let options = RequestOptions {
		extra_headers: Some(extra),
		..RequestOptions::default()
	};
	assert!(matches!(
		send("provider", &options, || crate::http::http_client().get(mock.base_url())).await,
		Err(MediaError::InvalidRequest(message)) if message.contains("invalid extra header name")
	));

	let mut extra = HashMap::new();
	extra.insert("x-trace".to_string(), "bad\nvalue".to_string());
	let options = RequestOptions {
		extra_headers: Some(extra),
		..RequestOptions::default()
	};
	assert!(matches!(
		send("provider", &options, || crate::http::http_client().get(mock.base_url())).await,
		Err(MediaError::InvalidRequest(message)) if message.contains("invalid extra header value")
	));
	assert_eq!(mock.requests().len(), 1, "a refused request must not be sent");
}

/// Only a request whose upstream semantics are idempotent may be replayed;
/// a creation POST that hit a server error is returned to the caller as it is.
#[tokio::test]
async fn only_an_idempotent_request_is_replayed_after_a_server_error() {
	let options = RequestOptions {
		max_retries: 2,
		retry_backoff: Duration::ZERO,
		..RequestOptions::default()
	};

	let mock = MockHttp::start(vec![
		(503, r#"{"error":{"message":"upstream down"}}"#.to_string()),
		(200, r#"{"ok":true}"#.to_string()),
	]);
	let response = send_idempotent("provider", &options, || crate::http::http_client().get(mock.base_url()))
		.await
		.expect("the retry recovers");
	assert_eq!(response.status.as_u16(), 200);
	assert_eq!(response.body, br#"{"ok":true}"#);
	assert_eq!(mock.requests().len(), 2);

	let mock = MockHttp::start(vec![
		(503, r#"{"error":{"message":"upstream down"}}"#.to_string()),
		(200, r#"{"ok":true}"#.to_string()),
	]);
	let response = send("provider", &options, || {
		crate::http::http_client().post(mock.base_url()).body("{}")
	})
	.await
	.expect("the failure is captured");
	assert_eq!(response.status.as_u16(), 503);
	assert_eq!(mock.requests().len(), 1, "a creation POST must never be replayed");
}

#[tokio::test]
async fn an_idempotent_request_is_replayed_after_a_transport_failure() {
	let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
	let address = listener.local_addr().expect("local addr");
	drop(listener);

	let options = RequestOptions {
		max_retries: 1,
		retry_backoff: Duration::ZERO,
		..RequestOptions::default()
	};
	let error = error_of(
		send_idempotent("provider", &options, || {
			crate::http::http_client().get(format!("http://{address}/"))
		})
		.await,
	);
	assert!(matches!(error, MediaError::Transport(_)));

	// A creation POST fails on the same refused connection, and is not retried.
	let error = error_of(
		send("provider", &options, || {
			crate::http::http_client().post(format!("http://{address}/"))
		})
		.await,
	);
	assert!(matches!(error, MediaError::Transport(_)));
}

#[test]
fn backoff_doubles_and_stops_at_thirty_seconds() {
	assert_eq!(backoff(Duration::from_millis(100), 0), Duration::from_millis(100));
	assert_eq!(backoff(Duration::from_millis(100), 3), Duration::from_millis(800));
	assert_eq!(backoff(Duration::from_secs(20), 5), Duration::from_secs(30));
}

#[tokio::test]
async fn a_declared_body_over_the_limit_is_refused_before_it_is_read() {
	let mock = MockHttp::start(vec![(200, "0123456789".to_string())]);
	let options = RequestOptions {
		max_response_bytes: 4,
		..RequestOptions::default()
	};
	let error = error_of(send("provider", &options, || crate::http::http_client().get(mock.base_url())).await);
	assert!(matches!(error, MediaError::ResponseTooLarge { maximum: 4 }));
}

/// A provider that streams without declaring a length must not be able to
/// grow a response past the caller's limit.
#[tokio::test]
async fn a_chunked_body_that_grows_past_the_limit_is_refused_mid_stream() {
	let url = serve_raw(
		b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n4\r\nabcd\r\n4\r\nefgh\r\n0\r\n\r\n",
	);
	let options = RequestOptions {
		max_response_bytes: 6,
		..RequestOptions::default()
	};
	let error = error_of(send("provider", &options, || crate::http::http_client().get(&url)).await);
	assert!(matches!(error, MediaError::ResponseTooLarge { maximum: 6 }));
}

#[tokio::test]
async fn a_body_at_the_limit_is_returned_whole() {
	let url = serve_raw(
		b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n4\r\nabcd\r\n4\r\nefgh\r\n0\r\n\r\n",
	);
	let options = RequestOptions {
		max_response_bytes: 8,
		..RequestOptions::default()
	};
	let response = send("provider", &options, || crate::http::http_client().get(&url))
		.await
		.expect("exactly at the limit");
	assert_eq!(response.body, b"abcdefgh");
}

#[tokio::test]
async fn a_streamed_success_leaves_the_body_unbuffered() {
	let mock = MockHttp::start(vec![(200, "streamed-bytes".to_string())]);
	let response = send_stream("provider", &RequestOptions::default(), || {
		crate::http::http_client().get(mock.base_url())
	})
	.await
	.expect("stream opened");
	assert_eq!(response.status().as_u16(), 200);
	assert_eq!(response.text().await.expect("body"), "streamed-bytes");
}

#[tokio::test]
async fn a_streamed_failure_is_classified_and_its_extra_headers_are_applied() {
	let mock = MockHttp::start(vec![(401, r#"{"error":{"message":"bad key"}}"#.to_string())]);
	let mut extra = HashMap::new();
	extra.insert("X-Trace".to_string(), "stream".to_string());
	let options = RequestOptions {
		extra_headers: Some(extra),
		..RequestOptions::default()
	};
	let error = error_of(send_stream("provider", &options, || crate::http::http_client().get(mock.base_url())).await);
	assert!(matches!(
		error,
		MediaError::Authentication { provider, message } if provider == "provider" && message == "bad key"
	));
	assert_eq!(mock.requests()[0].header("x-trace"), Some("stream"));

	let error = error_of(
		send_stream("provider", &RequestOptions::default(), || {
			crate::http::http_client().get("http://127.0.0.1:1/")
		})
		.await,
	);
	assert!(matches!(error, MediaError::Transport(_)));
}

#[tokio::test]
async fn a_stream_that_never_sends_headers_times_out_before_the_body() {
	let url = serve_silent();
	let options = RequestOptions {
		submit_timeout: Some(Duration::from_millis(50)),
		..RequestOptions::default()
	};
	let error = error_of(send_stream("provider", &options, || crate::http::http_client().get(&url)).await);
	assert!(matches!(
		error,
		MediaError::InvalidRequest(message) if message.contains("timed out before response headers")
	));
}

// --------------------------------------------------------------- diagnostics

#[test]
fn a_success_body_that_is_not_json_is_an_invalid_response() {
	let response = CapturedResponse {
		status: reqwest::StatusCode::OK,
		headers: HeaderMap::new(),
		body: b"not json".to_vec(),
	};
	let error = parse_json("provider", &response).unwrap_err();
	assert!(matches!(
		error,
		MediaError::InvalidResponse { provider, message }
			if provider == "provider" && message.contains("not valid JSON")
	));
}

/// A failure status is classified before the body is ever parsed, so a caller
/// acts on the status and never on a half-readable body.
#[test]
fn a_failure_status_is_classified_before_the_body_is_parsed() {
	let response = CapturedResponse {
		status: reqwest::StatusCode::FORBIDDEN,
		headers: HeaderMap::new(),
		body: b"denied".to_vec(),
	};
	assert!(matches!(
		parse_json("provider", &response),
		Err(MediaError::Permission { provider, message }) if provider == "provider" && message == "denied"
	));
}

#[test]
fn http_failures_map_to_the_error_the_caller_can_act_on() {
	let mut headers = HeaderMap::new();
	headers.insert(reqwest::header::RETRY_AFTER, HeaderValue::from_static("12"));
	assert!(matches!(
		classified_api_error("p", reqwest::StatusCode::TOO_MANY_REQUESTS, &headers, b"{}"),
		Err(MediaError::RateLimit {
			retry_after_secs: Some(12),
			..
		})
	));
	assert!(matches!(
		classified_api_error("p", reqwest::StatusCode::UNAUTHORIZED, &HeaderMap::new(), b"{}"),
		Err(MediaError::Authentication { .. })
	));
	assert!(matches!(
		classified_api_error("p", reqwest::StatusCode::PAYMENT_REQUIRED, &HeaderMap::new(), b"{}"),
		Err(MediaError::InsufficientCredits { .. })
	));
	assert!(matches!(
		classified_api_error("p", reqwest::StatusCode::FORBIDDEN, &HeaderMap::new(), b"{}"),
		Err(MediaError::Permission { .. })
	));
	assert!(matches!(
		classified_api_error(
			"p",
			reqwest::StatusCode::INTERNAL_SERVER_ERROR,
			&HeaderMap::new(),
			b"{}"
		),
		Err(MediaError::Api { status: 500, .. })
	));
}

#[test]
fn the_provider_error_message_wins_and_stays_bounded() {
	assert_eq!(error_message(br#"{"error":{"message":"bad key"}}"#), "bad key");
	assert_eq!(error_message(br#"{"detail":"nope"}"#), "nope");
	assert_eq!(error_message(br#"{"error":"flat"}"#), "flat");
	assert_eq!(error_message(br#"{"other":1}"#), r#"{"other":1}"#);
	assert_eq!(error_message(b"plain text"), "plain text");
	assert_eq!(error_message(&vec![b'x'; 20 * 1024]).len(), 16 * 1024);
}
