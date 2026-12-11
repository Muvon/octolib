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

//! Contract tests for the CLI provider's subprocess transport.
//!
//! Every completion goes through `AiProvider::chat_completion` against a
//! generated `/bin/sh` fixture in its own temp directory, so no agent binary,
//! credential or PATH entry is involved. The fixture records the argv and
//! stdin it received and replays a canned stdout, stderr and exit code.

use super::*;
use crate::llm::retry::{RetryEvent, RetryObserver};
use crate::llm::types::ReasoningEffort;
use crate::test_support::env::EnvGuard;
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn provider(backend: &str, command: PathBuf, extra_args: &[&str], skip_git_check: bool) -> CliProvider {
	CliProvider {
		backend: CliBackend::from_name(backend),
		command,
		extra_args: extra_args.iter().map(|arg| (*arg).to_owned()).collect(),
		model_flag: "--model-flag".to_owned(),
		prompt_flag: "--prompt-flag".to_owned(),
		reasoning_effort: "medium".to_owned(),
		skip_git_check,
	}
}

/// One attempt only: a failing fixture must not sit through the default backoff.
fn params(model: &str, messages: &[Message]) -> ChatCompletionParams {
	let mut params = ChatCompletionParams::new(messages, model, 64);
	params.max_retries = 0;
	params
}

#[test]
fn test_cli_trait_surface_declares_no_credentials_caching_or_vision() {
	let provider = provider("codex", PathBuf::from("codex"), &[], false);

	assert_eq!(provider.name(), "cli");
	assert_eq!(provider.get_api_key().unwrap(), "");
	assert!(!provider.supports_caching("codex/gpt-5.2-codex"));
	assert_eq!(provider.get_max_input_tokens("codex/gpt-5.2-codex"), 128_000);
	assert!(!provider.supports_vision("codex/gpt-5.2-codex"));
	assert!(!provider.supports_structured_output("codex/gpt-5.2-codex"));
}

#[test]
fn test_resolve_cli_command_reports_bare_name_missing_from_path() {
	let err = resolve_cli_command("octolib-cli-transport-absent").unwrap_err();

	assert!(err.to_string().contains("not found in PATH"), "{err}");
}

#[test]
#[serial_test::serial]
fn test_legacy_codex_command_env_is_used_only_without_cli_codex_command() {
	let path = env::temp_dir().join(format!("octolib-cli-legacy-codex-{}", std::process::id()));
	std::fs::write(&path, b"#!/bin/sh\nexit 0\n").unwrap();

	let env = EnvGuard::new()
		.remove("CLI_CODEX_COMMAND")
		.set(CODEX_COMMAND_ENV, &path);
	assert_eq!(resolve_cli_command("codex").unwrap(), path);
	drop(env);

	let env = EnvGuard::new()
		.set(
			CLI_COMMAND_PREFIX.to_owned() + "CODEX" + CLI_COMMAND_SUFFIX,
			"/nonexistent/octolib-cli-legacy",
		)
		.set(CODEX_COMMAND_ENV, &path);
	let err = resolve_cli_command("codex").unwrap_err();
	drop(env);

	assert!(
		err.to_string()
			.contains("not found at '/nonexistent/octolib-cli-legacy'"),
		"{err}"
	);
	let _ = std::fs::remove_file(&path);
}

#[cfg(unix)]
mod unix {
	use super::*;
	use std::os::unix::fs::PermissionsExt;

	/// Records argv (one file per argument) and stdin, replays stdout/stderr and
	/// takes its exit code from `exit.<run>`, so a retry can fail once and
	/// succeed next. Every utility is called by absolute path, so a PATH
	/// override in the test process cannot change what the fixture runs.
	const FIXTURE_SCRIPT: &str = r#"#!/bin/sh
dir=$(/usr/bin/dirname "$0")
i=0
for arg in "$@"; do
	i=$((i + 1))
	/usr/bin/printf '%s' "$arg" > "$dir/argv.$i"
done
if [ -f "$dir/close-stdin" ]; then
	exec 0<&-
else
	/bin/cat > "$dir/stdin"
fi
run=1
if [ -f "$dir/runs" ]; then
	run=$(($(/bin/cat "$dir/runs") + 1))
fi
/usr/bin/printf '%s' "$run" > "$dir/runs"
if [ -f "$dir/stdout" ]; then /bin/cat "$dir/stdout"; fi
if [ -f "$dir/stderr" ]; then /bin/cat "$dir/stderr" >&2; fi
if [ -f "$dir/exit.$run" ]; then exit "$(/bin/cat "$dir/exit.$run")"; fi
exit 0
"#;

	const FIXTURE_STDERR: &str = "fixture note\n";
	const PROMPT: &str = "be brief\n\nHuman: hi\n\nAssistant: ";
	const STDIN_PROMPT: &str = "be brief\n\nHuman: hi\n\nAssistant: \n";
	const CLAUDE_MESSAGES_JSON: &str = r#"[{"role":"user","content":[{"type":"text","text":"hi"}]}]"#;

	struct Fixture {
		dir: PathBuf,
	}

	impl Fixture {
		fn new(label: &str) -> Self {
			let dir = env::temp_dir().join(format!("octolib-cli-transport-{label}-{}", uuid::Uuid::new_v4()));
			std::fs::create_dir_all(&dir).unwrap();
			let script = dir.join("agent");
			std::fs::write(&script, FIXTURE_SCRIPT).unwrap();
			std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
			Self { dir }
		}

		fn command(&self) -> PathBuf {
			self.dir.join("agent")
		}

		fn put(&self, name: &str, content: &str) {
			std::fs::write(self.dir.join(name), content).unwrap();
		}

		fn get(&self, name: &str) -> String {
			std::fs::read_to_string(self.dir.join(name)).unwrap_or_default()
		}

		fn argv(&self) -> Vec<String> {
			(1..)
				.map(|index| self.dir.join(format!("argv.{index}")))
				.take_while(|path| path.exists())
				.map(|path| std::fs::read_to_string(path).unwrap())
				.collect()
		}

		fn runs(&self) -> u32 {
			self.get("runs").trim().parse().unwrap_or(0)
		}
	}

	impl Drop for Fixture {
		fn drop(&mut self) {
			let _ = std::fs::remove_dir_all(&self.dir);
		}
	}

	#[derive(Debug, PartialEq, Eq)]
	struct UsageExpect {
		input: u64,
		cache_read: u64,
		output: u64,
		reasoning: u64,
		total: u64,
	}

	struct Case {
		label: &'static str,
		backend: &'static str,
		model: &'static str,
		extra_args: &'static [&'static str],
		skip_git_check: bool,
		effort: Option<ReasoningEffort>,
		stdout: &'static str,
		expected_argv: Vec<&'static str>,
		expected_stdin: &'static str,
		expected_lines: Vec<&'static str>,
		expected_content: &'static str,
		expected_thinking: Option<&'static str>,
		expected_usage: Option<UsageExpect>,
		expected_structured: Option<&'static str>,
	}

	const CODEX_EVENTS: &str = concat!(
		"{\"type\":\"item.completed\",\"item\":{\"type\":\"agent_message\",\"text\":\"hello\"}}\n",
		"{\"type\":\"item.completed\",\"item\":{\"type\":\"reasoning\",\"text\":\"pondering\"}}\n",
		"{\"type\":\"turn.completed\",\"usage\":{\"input_tokens\":100,\"cached_input_tokens\":20,",
		"\"output_tokens\":50,\"reasoning_tokens\":5,\"total_tokens\":175}}\n"
	);

	fn cases() -> Vec<Case> {
		vec![
			Case {
				label: "codex",
				backend: "codex",
				model: "codex/gpt-5.2-codex",
				extra_args: &[],
				skip_git_check: false,
				effort: None,
				stdout: CODEX_EVENTS,
				expected_argv: vec![
					"exec",
					"-m",
					"gpt-5.2-codex",
					"-c",
					"model_reasoning_effort=\"medium\"",
					"--json",
					"-",
				],
				expected_stdin: STDIN_PROMPT,
				expected_lines: vec![
					"{\"type\":\"item.completed\",\"item\":{\"type\":\"agent_message\",\"text\":\"hello\"}}",
					"{\"type\":\"item.completed\",\"item\":{\"type\":\"reasoning\",\"text\":\"pondering\"}}",
					"{\"type\":\"turn.completed\",\"usage\":{\"input_tokens\":100,\"cached_input_tokens\":20,\"output_tokens\":50,\"reasoning_tokens\":5,\"total_tokens\":175}}",
				],
				expected_content: "hello",
				expected_thinking: Some("pondering"),
				expected_usage: Some(UsageExpect {
					input: 80,
					cache_read: 20,
					output: 50,
					reasoning: 5,
					total: 175,
				}),
				expected_structured: None,
			},
			Case {
				label: "codex-legacy-result",
				backend: "codex",
				model: "codex/gpt-5.2-codex",
				extra_args: &[],
				skip_git_check: true,
				effort: Some(ReasoningEffort::Low),
				stdout: "{\"type\":\"result\",\"result\":\"  legacy answer  \",\"usage\":{\"input_tokens\":7,\"output_tokens\":3}}\n",
				expected_argv: vec![
					"exec",
					"-m",
					"gpt-5.2-codex",
					"-c",
					"model_reasoning_effort=\"low\"",
					"--skip-git-repo-check",
					"--json",
					"-",
				],
				expected_stdin: STDIN_PROMPT,
				expected_lines: vec![
					"{\"type\":\"result\",\"result\":\"  legacy answer  \",\"usage\":{\"input_tokens\":7,\"output_tokens\":3}}",
				],
				expected_content: "legacy answer",
				expected_thinking: None,
				expected_usage: Some(UsageExpect {
					input: 7,
					cache_read: 0,
					output: 3,
					reasoning: 0,
					total: 10,
				}),
				expected_structured: None,
			},
			Case {
				label: "claude",
				backend: "claude",
				model: "claude/opus-5-5",
				extra_args: &[],
				skip_git_check: false,
				effort: None,
				stdout: "[{\"type\":\"assistant\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"answer\"}],\"usage\":{\"input_tokens\":11,\"output_tokens\":6,\"total_tokens\":17}}},{\"type\":\"result\",\"usage\":{\"input_tokens\":999,\"output_tokens\":999,\"total_tokens\":1998}}]\n",
				expected_argv: vec![
					"--prompt-flag",
					CLAUDE_MESSAGES_JSON,
					"--system-prompt",
					"be brief",
					"--model",
					"opus-5-5",
					"--output-format",
					"json",
					"--verbose",
				],
				expected_stdin: "",
				expected_lines: vec![
					"[{\"type\":\"assistant\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"answer\"}],\"usage\":{\"input_tokens\":11,\"output_tokens\":6,\"total_tokens\":17}}},{\"type\":\"result\",\"usage\":{\"input_tokens\":999,\"output_tokens\":999,\"total_tokens\":1998}}]",
				],
				expected_content: "answer",
				expected_thinking: None,
				expected_usage: Some(UsageExpect {
					input: 11,
					cache_read: 0,
					output: 6,
					reasoning: 0,
					total: 17,
				}),
				expected_structured: None,
			},
			Case {
				label: "claude-result-usage",
				backend: "claude",
				model: "claude/opus-5-5",
				extra_args: &[],
				skip_git_check: false,
				effort: None,
				stdout: "[{\"type\":\"assistant\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"answer\"}]}},{\"type\":\"result\",\"usage\":{\"input_tokens\":5,\"output_tokens\":2}}]\n",
				expected_argv: vec![
					"--prompt-flag",
					CLAUDE_MESSAGES_JSON,
					"--system-prompt",
					"be brief",
					"--model",
					"opus-5-5",
					"--output-format",
					"json",
					"--verbose",
				],
				expected_stdin: "",
				expected_lines: vec![
					"[{\"type\":\"assistant\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"answer\"}]}},{\"type\":\"result\",\"usage\":{\"input_tokens\":5,\"output_tokens\":2}}]",
				],
				expected_content: "answer",
				expected_thinking: None,
				expected_usage: Some(UsageExpect {
					input: 5,
					cache_read: 0,
					output: 2,
					reasoning: 0,
					total: 7,
				}),
				expected_structured: None,
			},
			Case {
				label: "gemini",
				backend: "gemini",
				model: "gemini/pro-3",
				extra_args: &["--extra-one", "--extra-two"],
				skip_git_check: false,
				effort: None,
				stdout: "  Loaded cached credentials  \n\n   real answer\n",
				expected_argv: vec![
					"--model-flag",
					"pro-3",
					"--extra-one",
					"--extra-two",
					"--prompt-flag",
					PROMPT,
					"--yolo",
				],
				expected_stdin: "",
				expected_lines: vec!["Loaded cached credentials", "real answer"],
				expected_content: "real answer",
				expected_thinking: None,
				expected_usage: None,
				expected_structured: None,
			},
			Case {
				label: "cursor",
				backend: "cursor",
				model: "cursor/auto",
				extra_args: &["--extra-one", "--extra-two"],
				skip_git_check: false,
				effort: None,
				stdout: "{\"type\":\"result\",\"result\":\"cursor says hi\"}\n",
				expected_argv: vec![
					"--model",
					"auto",
					"--extra-one",
					"--extra-two",
					"-p",
					PROMPT,
					"--output-format",
					"json",
					"--force",
				],
				expected_stdin: "",
				expected_lines: vec!["{\"type\":\"result\",\"result\":\"cursor says hi\"}"],
				expected_content: "cursor says hi",
				expected_thinking: None,
				expected_usage: None,
				expected_structured: None,
			},
			Case {
				label: "generic",
				backend: "mytool",
				model: "mytool/m1",
				extra_args: &["--extra-one", "--extra-two"],
				skip_git_check: false,
				effort: None,
				stdout: "{\n  \"answer\": 42\n}\n",
				expected_argv: vec!["--model-flag", "m1", "--extra-one", "--extra-two", "--prompt-flag", PROMPT],
				expected_stdin: "",
				expected_lines: vec!["{", "\"answer\": 42", "}"],
				expected_content: "{\n\"answer\": 42\n}",
				expected_thinking: None,
				expected_usage: None,
				expected_structured: Some("{\"answer\":42}"),
			},
			Case {
				label: "codex-ignores-unknown-events",
				backend: "codex",
				model: "codex/gpt-5.2-codex",
				extra_args: &[],
				skip_git_check: false,
				effort: None,
				stdout: concat!(
					"{\"type\":\"item.started\",\"item\":{\"type\":\"agent_message\",\"text\":\"ignored\"}}\n",
					"{\"type\":\"item.completed\",\"item\":{\"type\":\"tool_call\",\"text\":\"ignored\"}}\n",
					"{\"type\":\"item.completed\",\"item\":{\"text\":\"ignored\"}}\n",
					"{\"type\":\"item.completed\"}\n",
					"{\"note\":\"no type\"}\n",
					"{\"type\":\"item.completed\",\"item\":{\"type\":\"agent_message\",\"text\":\"kept\"}}\n",
					"{\"type\":\"result\"}\n",
					"{\"type\":\"turn.completed\",\"usage\":{\"input_tokens\":30,\"cached_input_tokens\":10,\"output_tokens\":4,\"reasoning_tokens\":2,\"total_tokens\":36}}\n",
					"{\"type\":\"done\",\"usage\":{\"input_tokens\":999,\"output_tokens\":999}}\n",
					"{\"type\":\"message\",\"content\":[{\"text\":\"legacy\"},{\"note\":\"no text\"}]}\n",
				),
				expected_argv: vec![
					"exec",
					"-m",
					"gpt-5.2-codex",
					"-c",
					"model_reasoning_effort=\"medium\"",
					"--json",
					"-",
				],
				expected_stdin: STDIN_PROMPT,
				expected_lines: vec![
					"{\"type\":\"item.started\",\"item\":{\"type\":\"agent_message\",\"text\":\"ignored\"}}",
					"{\"type\":\"item.completed\",\"item\":{\"type\":\"tool_call\",\"text\":\"ignored\"}}",
					"{\"type\":\"item.completed\",\"item\":{\"text\":\"ignored\"}}",
					"{\"type\":\"item.completed\"}",
					"{\"note\":\"no type\"}",
					"{\"type\":\"item.completed\",\"item\":{\"type\":\"agent_message\",\"text\":\"kept\"}}",
					"{\"type\":\"result\"}",
					"{\"type\":\"turn.completed\",\"usage\":{\"input_tokens\":30,\"cached_input_tokens\":10,\"output_tokens\":4,\"reasoning_tokens\":2,\"total_tokens\":36}}",
					"{\"type\":\"done\",\"usage\":{\"input_tokens\":999,\"output_tokens\":999}}",
					"{\"type\":\"message\",\"content\":[{\"text\":\"legacy\"},{\"note\":\"no text\"}]}",
				],
				expected_content: "kept\n\nlegacy",
				expected_thinking: None,
				expected_usage: Some(UsageExpect {
					input: 20,
					cache_read: 10,
					output: 4,
					reasoning: 2,
					total: 36,
				}),
				expected_structured: None,
			},
			Case {
				label: "claude-ignores-unknown-events",
				backend: "claude",
				model: "claude/opus-5-5",
				extra_args: &[],
				skip_git_check: false,
				effort: None,
				stdout: concat!(
					"[\n",
					"{\"type\":\"system\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"ignored\"}]}},\n",
					"{\"note\":\"no type\"},\n",
					"{\"type\":\"assistant\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"first\"},{\"type\":\"thinking\",\"thinking\":\"hmm\"},{\"text\":\"bare\"}],\"usage\":{\"input_tokens\":3,\"output_tokens\":2,\"total_tokens\":5}}},\n",
					"{\"type\":\"assistant\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"second\"}],\"usage\":{\"input_tokens\":300,\"output_tokens\":200,\"total_tokens\":500}}},\n",
					"{\"type\":\"assistant\",\"message\":{\"role\":\"assistant\"}},\n",
					"{\"type\":\"assistant\"},\n",
					"{\"type\":\"result\"},\n",
					"{\"type\":\"result\",\"usage\":{\"input_tokens\":9999,\"output_tokens\":9999,\"total_tokens\":19998}}\n",
					"]\n",
				),
				expected_argv: vec![
					"--prompt-flag",
					CLAUDE_MESSAGES_JSON,
					"--system-prompt",
					"be brief",
					"--model",
					"opus-5-5",
					"--output-format",
					"json",
					"--verbose",
				],
				expected_stdin: "",
				expected_lines: vec![
					"[",
					"{\"type\":\"system\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"ignored\"}]}},",
					"{\"note\":\"no type\"},",
					"{\"type\":\"assistant\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"first\"},{\"type\":\"thinking\",\"thinking\":\"hmm\"},{\"text\":\"bare\"}],\"usage\":{\"input_tokens\":3,\"output_tokens\":2,\"total_tokens\":5}}},",
					"{\"type\":\"assistant\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"second\"}],\"usage\":{\"input_tokens\":300,\"output_tokens\":200,\"total_tokens\":500}}},",
					"{\"type\":\"assistant\",\"message\":{\"role\":\"assistant\"}},",
					"{\"type\":\"assistant\"},",
					"{\"type\":\"result\"},",
					"{\"type\":\"result\",\"usage\":{\"input_tokens\":9999,\"output_tokens\":9999,\"total_tokens\":19998}}",
					"]",
				],
				expected_content: "first\n\nsecond",
				expected_thinking: None,
				expected_usage: Some(UsageExpect {
					input: 3,
					cache_read: 0,
					output: 2,
					reasoning: 0,
					total: 5,
				}),
				expected_structured: None,
			},
			Case {
				label: "cursor-ignores-unknown-events",
				backend: "cursor",
				model: "cursor/auto",
				extra_args: &[],
				skip_git_check: false,
				effort: None,
				stdout: concat!(
					"{\"type\":\"progress\",\"note\":\"ignored\"}\n",
					"{\"note\":\"no type\"}\n",
					"{\"type\":\"result\"}\n",
					"{\"type\":\"result\",\"result\":\"final answer\"}\n",
				),
				expected_argv: vec![
					"--model",
					"auto",
					"-p",
					PROMPT,
					"--output-format",
					"json",
					"--force",
				],
				expected_stdin: "",
				expected_lines: vec![
					"{\"type\":\"progress\",\"note\":\"ignored\"}",
					"{\"note\":\"no type\"}",
					"{\"type\":\"result\"}",
					"{\"type\":\"result\",\"result\":\"final answer\"}",
				],
				expected_content: "final answer",
				expected_thinking: None,
				expected_usage: None,
				expected_structured: None,
			},
		]
	}

	/// Arguments carrying JSON compare by value, so a map key order change in
	/// the serializer is not reported as a transport failure.
	fn arg_matches(actual: &str, expected: &str) -> bool {
		if actual == expected {
			return true;
		}
		match (
			serde_json::from_str::<serde_json::Value>(actual),
			serde_json::from_str::<serde_json::Value>(expected),
		) {
			(Ok(actual), Ok(expected)) => actual == expected,
			_ => false,
		}
	}

	fn assert_args(actual: &[String], expected: &[&str], context: &str) {
		assert_eq!(actual.len(), expected.len(), "{context}: argv {actual:?}");
		for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
			assert!(
				arg_matches(actual, expected),
				"{context}: argv[{index}] is {actual:?}, expected {expected:?}"
			);
		}
	}

	async fn run(case: &Case) -> (Fixture, ProviderResponse) {
		let fixture = Fixture::new(case.label);
		fixture.put("stdout", case.stdout);
		fixture.put("stderr", FIXTURE_STDERR);
		let provider = provider(case.backend, fixture.command(), case.extra_args, case.skip_git_check);
		let mut request = params(case.model, &[Message::system("be brief"), Message::user("hi")]);
		request.reasoning_effort = case.effort;

		let response = provider.chat_completion(request).await.unwrap();
		(fixture, response)
	}

	#[tokio::test]
	async fn test_cli_transport_sends_expected_argv_and_stdin_per_backend() {
		for case in cases() {
			let (fixture, _) = run(&case).await;

			assert_args(&fixture.argv(), &case.expected_argv, case.label);
			assert_eq!(fixture.get("stdin"), case.expected_stdin, "{}: stdin", case.label);
			assert_eq!(fixture.runs(), 1, "{}: process runs", case.label);
		}
	}

	#[tokio::test]
	async fn test_cli_transport_prompt_keeps_turn_order_and_drops_empty_messages() {
		let fixture = Fixture::new("prompt-turns");
		fixture.put(
			"stdout",
			"{\"type\":\"item.completed\",\"item\":{\"type\":\"agent_message\",\"text\":\"ok\"}}\n",
		);
		fixture.put("stderr", FIXTURE_STDERR);

		let provider = provider("codex", fixture.command(), &[], false);
		let request = params(
			"codex/gpt-5.2-codex",
			&[
				Message::system("be brief"),
				Message::user("   "),
				Message::assistant("prior answer"),
				Message::tool("tool output", "call-1", "read_file"),
				Message::user("hi"),
			],
		);

		let response = provider.chat_completion(request).await.unwrap();

		assert_eq!(response.content, "ok");
		assert_eq!(
			fixture.get("stdin"),
			"be brief\n\nAssistant: prior answer\n\nHuman: hi\n\nAssistant: \n"
		);
	}

	#[tokio::test]
	async fn test_cli_transport_reports_content_usage_and_exchange_per_backend() {
		for case in cases() {
			let (fixture, response) = run(&case).await;
			let context = case.label;

			assert_eq!(response.content, case.expected_content, "{context}: content");
			assert_eq!(
				response.thinking.as_ref().map(|block| block.content.as_str()),
				case.expected_thinking,
				"{context}: thinking"
			);
			match (&response.exchange.usage, &case.expected_usage) {
				(None, None) => {}
				(Some(usage), Some(expected)) => {
					assert_eq!(
						UsageExpect {
							input: usage.input_tokens,
							cache_read: usage.cache_read_tokens,
							output: usage.output_tokens,
							reasoning: usage.reasoning_tokens,
							total: usage.total_tokens,
						},
						*expected,
						"{context}: usage"
					);
					assert_eq!(usage.cache_write_tokens, 0, "{context}: cache write");
					assert!(usage.cost.is_none(), "{context}: cost");
					assert!(usage.request_time_ms.is_some(), "{context}: request time");
				}
				(actual, expected) => panic!("{context}: usage is {actual:?}, expected {expected:?}"),
			}

			let expected_structured = case
				.expected_structured
				.map(|json| serde_json::from_str::<serde_json::Value>(json).unwrap());
			assert_eq!(
				response.structured_output, expected_structured,
				"{context}: structured output"
			);
			assert!(response.tool_calls.is_none(), "{context}: tool calls");
			assert!(response.finish_reason.is_none(), "{context}: finish reason");
			assert!(response.id.is_none(), "{context}: id");

			assert_eq!(response.exchange.provider, "cli", "{context}: exchange provider");
			assert_eq!(
				response.exchange.request["backend"], case.backend,
				"{context}: request backend"
			);
			assert_eq!(
				response.exchange.request["model"],
				case.model.split_once('/').unwrap().1,
				"{context}: request model"
			);
			assert_eq!(
				response.exchange.request["command"],
				serde_json::json!(fixture.command()),
				"{context}: request command"
			);
			let request_args = response.exchange.request["args"]
				.as_array()
				.unwrap()
				.iter()
				.map(|arg| arg.as_str().unwrap().to_owned())
				.collect::<Vec<_>>();
			assert_args(&request_args, &case.expected_argv, context);
			assert_eq!(
				response.exchange.response["lines"],
				serde_json::json!(case.expected_lines),
				"{context}: response lines"
			);
			assert_eq!(
				response.exchange.response["stderr"], FIXTURE_STDERR,
				"{context}: response stderr"
			);
		}
	}

	struct ErrorCase {
		label: &'static str,
		backend: &'static str,
		model: &'static str,
		stdout: &'static str,
		stderr: &'static str,
		exit: u8,
		expected: &'static str,
		exact: bool,
	}

	#[tokio::test]
	async fn test_cli_transport_reports_exit_status_and_backend_parse_errors() {
		let cases = [
			ErrorCase {
				label: "exit-with-stderr",
				backend: "mytool",
				model: "mytool/m1",
				stdout: "",
				stderr: "  boom  \n",
				exit: 7,
				expected: "CLI command failed with exit code 7: boom",
				exact: true,
			},
			ErrorCase {
				label: "exit-without-stderr",
				backend: "mytool",
				model: "mytool/m1",
				stdout: "",
				stderr: "",
				exit: 3,
				expected: "CLI command failed with exit code 3",
				exact: true,
			},
			ErrorCase {
				label: "codex-exit",
				backend: "codex",
				model: "codex/m1",
				stdout: "",
				stderr: "codex crashed\n",
				exit: 9,
				expected: "CLI command failed with exit code 9: codex crashed",
				exact: true,
			},
			ErrorCase {
				label: "codex-error-event",
				backend: "codex",
				model: "codex/m1",
				stdout: "{\"type\":\"turn.failed\",\"error\":{\"message\":\"deep failure\"}}\n",
				stderr: "",
				exit: 0,
				expected: "Codex CLI error: deep failure",
				exact: true,
			},
			ErrorCase {
				label: "claude-invalid-json",
				backend: "claude",
				model: "claude/m1",
				stdout: "not json\n",
				stderr: "",
				exit: 0,
				expected: "Failed to parse Claude CLI JSON response",
				exact: false,
			},
			ErrorCase {
				label: "claude-no-text",
				backend: "claude",
				model: "claude/m1",
				stdout: "[{\"type\":\"assistant\",\"message\":{\"content\":[]}}]\n",
				stderr: "",
				exit: 0,
				expected: "No text content found in Claude CLI response",
				exact: true,
			},
			ErrorCase {
				label: "cursor-empty-result",
				backend: "cursor",
				model: "cursor/m1",
				stdout: "{\"type\":\"result\",\"result\":\"   \",\"is_error\":false}\n",
				stderr: "",
				exit: 0,
				expected: "Cursor CLI completed without content",
				exact: true,
			},
			ErrorCase {
				label: "cursor-error-result",
				backend: "cursor",
				model: "cursor/m1",
				stdout: "{\"type\":\"result\",\"result\":\"   \",\"is_error\":true}\n",
				stderr: "",
				exit: 0,
				expected: "Cursor CLI returned an error response",
				exact: true,
			},
			ErrorCase {
				label: "gemini-empty",
				backend: "gemini",
				model: "gemini/m1",
				stdout: "\n   \n",
				stderr: "",
				exit: 0,
				expected: "Empty response from Gemini CLI",
				exact: true,
			},
			ErrorCase {
				label: "generic-empty",
				backend: "mytool",
				model: "mytool/m1",
				stdout: "",
				stderr: "",
				exit: 0,
				expected: "Empty response from CLI provider",
				exact: true,
			},
		];

		for case in cases {
			let fixture = Fixture::new(case.label);
			fixture.put("stdout", case.stdout);
			fixture.put("stderr", case.stderr);
			fixture.put("exit.1", &case.exit.to_string());
			let provider = provider(case.backend, fixture.command(), &[], false);

			let error = provider
				.chat_completion(params(case.model, &[Message::user("hi")]))
				.await
				.expect_err(case.label)
				.to_string();

			if case.exact {
				assert_eq!(error, case.expected, "{}: error", case.label);
			} else {
				assert!(error.contains(case.expected), "{}: error is {error:?}", case.label);
			}
			assert_eq!(fixture.runs(), 1, "{}: process runs", case.label);
		}
	}

	#[tokio::test]
	async fn test_cli_transport_reports_missing_command_without_retrying() {
		let provider = provider(
			"mytool",
			PathBuf::from("/nonexistent/octolib-cli-transport"),
			&[],
			false,
		);

		let error = provider
			.chat_completion(params("mytool/m1", &[Message::user("hi")]))
			.await
			.unwrap_err()
			.to_string();

		assert!(error.contains("Failed to spawn CLI command"), "{error}");
	}

	#[tokio::test]
	async fn test_cli_transport_retries_a_failed_run_and_reports_it_to_the_observer() {
		let fixture = Fixture::new("retry");
		fixture.put("exit.1", "4");
		fixture.put("stdout", "recovered\n");
		let provider = provider("mytool", fixture.command(), &[], false);
		let events = Arc::new(Mutex::new(Vec::new()));
		let sink = Arc::clone(&events);
		let mut request = params("mytool/m1", &[Message::user("hi")]);
		request.max_retries = 1;
		request.retry_timeout = Duration::from_millis(1);
		request.retry_observer = Some(RetryObserver::new(move |event: &RetryEvent| {
			sink.lock().unwrap().push(event.clone());
		}));

		let response = provider.chat_completion(request).await.unwrap();

		assert_eq!(response.content, "recovered");
		assert_eq!(fixture.runs(), 2);
		let events = events.lock().unwrap();
		assert_eq!(events.len(), 1, "{events:?}");
		assert_eq!(events[0].attempt, 1);
		assert_eq!(events[0].max_retries, 1);
	}

	#[tokio::test]
	async fn test_cli_transport_keeps_the_response_when_the_fixture_closes_stdin_early() {
		let fixture = Fixture::new("broken-pipe");
		fixture.put("close-stdin", "");
		fixture.put(
			"stdout",
			"{\"type\":\"item.completed\",\"item\":{\"type\":\"agent_message\",\"text\":\"done\"}}\n",
		);
		let provider = provider("codex", fixture.command(), &[], false);
		// Far above a pipe buffer, so the write cannot finish before the fixture
		// closes its stdin and the transport sees a broken pipe.
		let prompt = "x".repeat(512 * 1024);

		let response = provider
			.chat_completion(params("codex/m1", &[Message::user(&prompt)]))
			.await
			.unwrap();

		assert_eq!(response.content, "done");
		assert_eq!(fixture.argv().last().map(String::as_str), Some("-"));
		assert_eq!(fixture.get("stdin"), "");
	}

	#[tokio::test]
	#[serial_test::serial]
	async fn test_cli_public_constructor_runs_the_fixture_with_env_command_flags_and_extra_args() {
		let fixture = Fixture::new("env");
		fixture.put("stdout", "from env\n");
		let env = EnvGuard::new()
			.set("CLI_OCTOLIBFIXTURE_COMMAND", fixture.command())
			.set("CLI_OCTOLIBFIXTURE_EXTRA_ARGS", "  --alpha   --beta  ")
			.set("CLI_OCTOLIBFIXTURE_MODEL_FLAG", "--model")
			.set("CLI_OCTOLIBFIXTURE_PROMPT_FLAG", "--prompt");

		let provider = CliProvider::new_for_model("octolibfixture/m1").unwrap();
		let response = provider
			.chat_completion(params("octolibfixture/m1", &[Message::user("hi")]))
			.await
			.unwrap();
		drop(env);

		assert_eq!(response.content, "from env");
		assert_eq!(
			fixture.argv(),
			vec![
				"--model",
				"m1",
				"--alpha",
				"--beta",
				"--prompt",
				"Human: hi\n\nAssistant: "
			]
		);
		assert_eq!(fixture.get("stdin"), "");
	}
}
