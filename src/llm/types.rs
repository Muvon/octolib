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

//! Core types for the AI provider library

use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// Status of a tool result for a call that is answered in more than one step.
///
/// With Anthropic's async tools the first result of a slow call goes out at
/// once as [`Running`](Self::Running), and the outcome follows in a later
/// message. A result with no status is final, which is what every other
/// provider sends. Only Anthropic's own API takes a status, and only for a
/// model whose
/// [`supports_async_tools`](crate::llm::traits::AiProvider::supports_async_tools)
/// is true.
///
/// ```
/// use octolib::llm::{Message, ToolResultStatus};
///
/// // Sent at once. The call stays open and accepts more results.
/// let running = Message::tool("Started job 12. The tests are still running.", "toolu_01", "run_tests")
///     .with_tool_result_status(ToolResultStatus::Running);
///
/// // Sent in a later message, after the model's next response.
/// let outcome = Message::tool("227 passed, 1 failed: test_login", "toolu_01", "run_tests")
///     .with_tool_result_status(ToolResultStatus::Completed);
///
/// assert_eq!(running.tool_result_status, Some(ToolResultStatus::Running));
/// assert_eq!(outcome.tool_result_status, Some(ToolResultStatus::Completed));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolResultStatus {
	/// The call is still running and accepts more results. A request that
	/// sends one must also offer the wait tool ([`WaitTool`]).
	Running,
	/// The call has ended without an error. Means the same as no status.
	Completed,
	/// The call has ended with an error. The result's content must be text and
	/// must not be empty.
	Failed,
}

/// Whether a request may write to the provider's prompt cache.
///
/// Only Gemini 4 models on Google AI Studio take this setting; every other
/// provider and model ignores it. `None` on [`ChatCompletionParams::cache_mode`]
/// and [`CacheMode::Auto`] both keep the provider's default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheMode {
	/// Keep the provider's default cache writes.
	Auto,
	/// Write nothing to the cache on this request; prefixes already cached are
	/// still read. Google bills the input at its base rate instead of the
	/// cache-write rate.
	Off,
}

/// Message in a conversation
///
/// Messages can contain:
/// - **content**: What was said (text response)
/// - **thinking**: Internal reasoning (separate from content, like tool_calls)
/// - **tool_calls**: Function invocations (separate from content)
/// - **id**: Provider's response ID (for assistant messages, used for conversation continuation)
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Message {
	pub role: String,
	pub content: String,
	pub timestamp: u64,
	#[serde(default = "default_cache_marker")]
	pub cached: bool, // Marks if this message is a cache breakpoint
	#[serde(default, skip_serializing_if = "Option::is_none")]
	/// How long this breakpoint's cache should live, e.g. "1h". `None` = the
	/// provider's default. Anthropic, OpenRouter's Claude models and Alibaba's Qwen4
	/// and Kimi K3 take "5m" or "1h". OpenAI from GPT-5.6 on has 30 minutes or 12
	/// hours, so an hour or more becomes 12 hours. OctoHub passes it on. Long writes
	/// cost more; other providers ignore the field.
	pub cache_ttl: Option<String>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub tool_call_id: Option<String>, // For tool messages: the ID of the tool call
	#[serde(skip_serializing_if = "Option::is_none")]
	pub name: Option<String>, // For tool messages: the name of the tool
	/// For tool messages: whether the call is still running or how it ended.
	/// `None` = a final result. Only Anthropic's own API takes it. Every other
	/// provider sends the result as final; an endpoint that speaks Anthropic's
	/// Messages format without being Anthropic refuses the request.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub tool_result_status: Option<ToolResultStatus>, // For tool messages: the status of a multi-step result
	#[serde(skip_serializing_if = "Option::is_none")]
	pub tool_calls: Option<serde_json::Value>, // For assistant messages: original tool calls from API response
	#[serde(skip_serializing_if = "Option::is_none")]
	pub provider_items: Option<serde_json::Value>, // Provider-native ordered output items for exact replay
	#[serde(skip_serializing_if = "Option::is_none")]
	pub images: Option<Vec<ImageAttachment>>, // For messages with image attachments
	#[serde(skip_serializing_if = "Option::is_none")]
	pub videos: Option<Vec<VideoAttachment>>, // For messages with video attachments
	#[serde(skip_serializing_if = "Option::is_none")]
	pub thinking: Option<ThinkingBlock>, // Internal reasoning (separate from content)
	#[serde(skip_serializing_if = "Option::is_none")]
	pub id: Option<String>, // Provider's response ID (for assistant messages with tool calls)
}

fn default_cache_marker() -> bool {
	false
}

impl Message {
	/// Create a new user message
	pub fn user(content: &str) -> Self {
		Self {
			role: "user".to_string(),
			content: content.to_string(),
			timestamp: current_timestamp(),
			cached: false,
			cache_ttl: None,
			tool_call_id: None,
			name: None,
			tool_result_status: None,
			tool_calls: None,
			provider_items: None,
			images: None,
			videos: None,
			thinking: None,
			id: None,
		}
	}

	/// Create a new assistant message
	pub fn assistant(content: &str) -> Self {
		Self {
			role: "assistant".to_string(),
			content: content.to_string(),
			timestamp: current_timestamp(),
			cached: false,
			cache_ttl: None,
			tool_call_id: None,
			name: None,
			tool_result_status: None,
			tool_calls: None,
			provider_items: None,
			images: None,
			videos: None,
			thinking: None,
			id: None,
		}
	}

	/// Create a new system message
	pub fn system(content: &str) -> Self {
		Self {
			role: "system".to_string(),
			content: content.to_string(),
			timestamp: current_timestamp(),
			cached: false,
			cache_ttl: None,
			tool_call_id: None,
			name: None,
			tool_result_status: None,
			tool_calls: None,
			provider_items: None,
			images: None,
			videos: None,
			thinking: None,
			id: None,
		}
	}

	/// Create a new tool message
	pub fn tool(content: &str, tool_call_id: &str, name: &str) -> Self {
		Self {
			role: "tool".to_string(),
			content: content.to_string(),
			timestamp: current_timestamp(),
			cached: false,
			cache_ttl: None,
			tool_call_id: Some(tool_call_id.to_string()),
			name: Some(name.to_string()),
			tool_result_status: None,
			tool_calls: None,
			provider_items: None,
			images: None,
			videos: None,
			thinking: None,
			id: None,
		}
	}

	/// Set the status of a tool result for a call answered in more than one step
	pub fn with_tool_result_status(mut self, status: ToolResultStatus) -> Self {
		self.tool_result_status = Some(status);
		self
	}

	/// Add thinking block to message (for assistant responses with reasoning)
	pub fn with_thinking(mut self, thinking: ThinkingBlock) -> Self {
		self.thinking = Some(thinking);
		self
	}

	/// Add image attachment to message
	pub fn with_images(mut self, images: Vec<ImageAttachment>) -> Self {
		self.images = Some(images);
		self
	}

	/// Add video attachment to message
	pub fn with_videos(mut self, videos: Vec<VideoAttachment>) -> Self {
		self.videos = Some(videos);
		self
	}

	/// Mark message as cached
	pub fn with_cache_marker(mut self) -> Self {
		self.cached = true;
		self
	}

	/// Create a new message builder
	pub fn builder() -> MessageBuilder {
		MessageBuilder::new()
	}
}

/// Builder pattern for creating messages with validation
#[derive(Debug, Default)]
pub struct MessageBuilder {
	role: Option<String>,
	content: Option<String>,
	timestamp: Option<u64>,
	cached: bool,
	cache_ttl: Option<String>,
	tool_call_id: Option<String>,
	name: Option<String>,
	tool_calls: Option<serde_json::Value>,
	tool_result_status: Option<ToolResultStatus>,
	images: Option<Vec<ImageAttachment>>,
	videos: Option<Vec<VideoAttachment>>,
	thinking: Option<ThinkingBlock>,
	id: Option<String>, // Provider's response ID (for assistant messages)
}

impl MessageBuilder {
	/// Create a new message builder
	pub fn new() -> Self {
		Self {
			timestamp: Some(current_timestamp()),
			..Default::default()
		}
	}

	/// Set the role
	pub fn role<S: Into<String>>(mut self, role: S) -> Self {
		self.role = Some(role.into());
		self
	}

	/// Set the content
	pub fn content<S: Into<String>>(mut self, content: S) -> Self {
		self.content = Some(content.into());
		self
	}

	/// Set the timestamp
	pub fn timestamp(mut self, timestamp: u64) -> Self {
		self.timestamp = Some(timestamp);
		self
	}

	/// Mark as cached
	pub fn cached(mut self) -> Self {
		self.cached = true;
		self
	}

	/// Set cache TTL (e.g. "1h" for long-lived, only Anthropic supports this)
	pub fn cache_ttl<S: Into<String>>(mut self, ttl: S) -> Self {
		self.cache_ttl = Some(ttl.into());
		self
	}

	/// Set tool call ID (for tool messages)
	pub fn tool_call_id<S: Into<String>>(mut self, id: S) -> Self {
		self.tool_call_id = Some(id.into());
		self
	}

	/// Set name (for tool messages)
	pub fn name<S: Into<String>>(mut self, name: S) -> Self {
		self.name = Some(name.into());
		self
	}

	/// Set the status of a tool result for a call answered in more than one step
	pub fn tool_result_status(mut self, status: ToolResultStatus) -> Self {
		self.tool_result_status = Some(status);
		self
	}

	/// Set tool calls (for assistant messages) using unified GenericToolCall format
	pub fn with_tool_calls(mut self, tool_calls: Vec<crate::llm::tool_calls::GenericToolCall>) -> Self {
		// Convert to JSON for storage - providers will convert back to their specific formats
		let tool_calls_json = serde_json::to_value(&tool_calls).unwrap_or_default();
		self.tool_calls = Some(tool_calls_json);
		self
	}

	/// Add images
	pub fn with_images(mut self, images: Vec<ImageAttachment>) -> Self {
		self.images = Some(images);
		self
	}

	/// Add a single image
	pub fn with_image(mut self, image: ImageAttachment) -> Self {
		match self.images {
			Some(ref mut images) => images.push(image),
			None => self.images = Some(vec![image]),
		}
		self
	}

	/// Add videos
	pub fn with_videos(mut self, videos: Vec<VideoAttachment>) -> Self {
		self.videos = Some(videos);
		self
	}

	/// Add a single video
	pub fn with_video(mut self, video: VideoAttachment) -> Self {
		match self.videos {
			Some(ref mut videos) => videos.push(video),
			None => self.videos = Some(vec![video]),
		}
		self
	}

	/// Set thinking block (for assistant messages with reasoning)
	pub fn thinking(mut self, thinking: ThinkingBlock) -> Self {
		self.thinking = Some(thinking);
		self
	}

	/// Set message ID (for assistant messages with tool calls)
	pub fn id<S: Into<String>>(mut self, id: S) -> Self {
		self.id = Some(id.into());
		self
	}

	/// Build the message with validation
	pub fn build(self) -> Result<Message, crate::errors::MessageError> {
		let role = self.role.ok_or(crate::errors::MessageError::MissingToolField {
			field: "role".to_string(),
		})?;

		let content = self.content.ok_or(crate::errors::MessageError::MissingContent)?;

		// Validate role
		match role.as_str() {
			"user" | "assistant" | "system" | "tool" => {}
			_ => return Err(crate::errors::MessageError::InvalidRole { role }),
		}

		// Validate tool messages have required fields
		if role == "tool" {
			if self.tool_call_id.is_none() {
				return Err(crate::errors::MessageError::MissingToolField {
					field: "tool_call_id".to_string(),
				});
			}
			if self.name.is_none() {
				return Err(crate::errors::MessageError::MissingToolField {
					field: "name".to_string(),
				});
			}
		}

		Ok(Message {
			role,
			content,
			timestamp: self.timestamp.unwrap_or_else(current_timestamp),
			cached: self.cached,
			cache_ttl: self.cache_ttl,
			tool_call_id: self.tool_call_id,
			name: self.name,
			tool_result_status: self.tool_result_status,
			tool_calls: self.tool_calls,
			provider_items: None,
			images: self.images,
			videos: self.videos,
			thinking: self.thinking,
			id: self.id,
		})
	}

	/// Convenience method to build a user message
	pub fn user<S: Into<String>>(content: S) -> Self {
		Self::new().role("user").content(content)
	}

	/// Convenience method to build an assistant message
	pub fn assistant<S: Into<String>>(content: S) -> Self {
		Self::new().role("assistant").content(content)
	}

	/// Convenience method to build a system message
	pub fn system<S: Into<String>>(content: S) -> Self {
		Self::new().role("system").content(content)
	}

	/// Convenience method to build a tool message
	pub fn tool<S: Into<String>>(content: S, tool_call_id: S, name: S) -> Self {
		Self::new()
			.role("tool")
			.content(content)
			.tool_call_id(tool_call_id)
			.name(name)
	}
}

fn current_timestamp() -> u64 {
	SystemTime::now()
		.duration_since(UNIX_EPOCH)
		.unwrap_or_default()
		.as_secs()
}

/// Image attachment for messages
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ImageAttachment {
	pub data: ImageData,
	pub media_type: String,
	pub source_type: SourceType,
	pub dimensions: Option<(u32, u32)>,
	pub size_bytes: Option<u64>,
}

/// Image data storage format
#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum ImageData {
	Base64(String),
	Url(String),
}

/// Video attachment for messages
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct VideoAttachment {
	pub data: VideoData,
	pub media_type: String,
	pub source_type: SourceType,
	pub dimensions: Option<(u32, u32)>,
	pub size_bytes: Option<u64>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub duration_secs: Option<f64>,
}

/// Video data storage format
#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum VideoData {
	Base64(String),
	Url(String),
}

/// Source of the image or video
#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum SourceType {
	File(PathBuf),
	Clipboard,
	Url,
}

/// Thinking/reasoning block from models that support extended reasoning
///
/// Thinking is stored separately from content, similar to how tool_calls are separate.
/// This allows for clean semantic separation between what the model said (content)
/// and how it reasoned (thinking).
///
/// **Example usage:**
/// ```rust
/// use octolib::ThinkingBlock;
///
/// let thinking = ThinkingBlock::new("First, I need to solve for x...");
/// ```
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ThinkingBlock {
	/// The thinking/reasoning text content
	pub content: String,
	/// Token count for cost tracking (may not be available from all providers)
	#[serde(default)]
	pub tokens: u64,
}

impl ThinkingBlock {
	/// Create a new thinking block with the given content
	pub fn new(content: &str) -> Self {
		Self {
			content: content.to_string(),
			tokens: 0,
		}
	}

	/// Create a thinking block with token count
	pub fn with_tokens(content: &str, tokens: u64) -> Self {
		Self {
			content: content.to_string(),
			tokens,
		}
	}
}

/// Common token usage structure across all providers
///
/// # Token Categories
/// - `input_tokens`: CLEAN input tokens (never includes cache tokens) - user messages, system prompts, tool definitions, tool responses
/// - `cache_read_tokens`: Tokens read from cache (cheaper rate, already cached from previous request)
/// - `cache_write_tokens`: Tokens written to cache (premium rate, happens once per cache entry)
/// - `output_tokens`: AI-generated response tokens (completion)
/// - `reasoning_tokens`: Tokens used for thinking/reasoning (separate from output, DeepSeek R1, Claude thinking, etc.)
///
/// # Total Calculation
/// `total_tokens` equals: input_tokens + cache_read_tokens + cache_write_tokens
/// + output_tokens + reasoning_tokens
///
/// Reasoning is its own term because `output_tokens` excludes it — see
/// [`TokenUsage::split_output`]. Providers must split before constructing, or
/// every consumer that sums the parts bills thinking twice.
///
/// # Provider-Specific Notes
/// - **Anthropic**: Reports cache_read and cache_creation (write) separately; input_tokens includes everything
/// - **OpenAI**: GPT-5.6 reports cache reads and writes in input token details;
///   input_tokens includes regular + cache_read + cache_write
/// - **DeepSeek**: Reports cache_hit (read) and cache_miss; input_tokens includes everything
/// - **OpenRouter**: NO cache info provided
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct TokenUsage {
	/// CLEAN input tokens - NEVER includes any cache tokens (read or write)
	/// These are "fresh" tokens being sent to the API for the first time
	pub input_tokens: u64,

	/// Tokens read from cache (cache hit) - cheaper pricing tier
	/// These were previously cached and are being retrieved
	pub cache_read_tokens: u64,

	/// Tokens written to cache (cache creation/write) - premium pricing tier
	/// These are being stored in cache for future use
	pub cache_write_tokens: u64,

	/// AI-generated response tokens (completion/output)
	pub output_tokens: u64,

	/// Tokens used for thinking/reasoning (DeepSeek R1, Claude thinking, etc.)
	/// These are separate from output_tokens — construct via
	/// [`TokenUsage::split_output`], never straight from the API counter.
	pub reasoning_tokens: u64,

	/// Total tokens as reported by provider (should equal input + cache_read + cache_write + output + reasoning)
	pub total_tokens: u64,

	/// Pre-calculated total cost in USD (provider handles cache pricing)
	#[serde(default)]
	pub cost: Option<f64>,

	/// Time spent on this API request in milliseconds
	#[serde(default)]
	pub request_time_ms: Option<u64>,
}

impl TokenUsage {
	/// Split a provider's completion counter into visible output and reasoning.
	///
	/// Every OpenAI-shaped API counts thinking INSIDE its completion counter and
	/// reports the reasoning slice as a detail of that same number
	/// (`completion_tokens_details.reasoning_tokens`, `output_tokens_details`);
	/// Anthropic-shaped APIs do the same with `output_tokens`. Providers that
	/// expose no reasoning field at all (z.ai, Together, MiniMax) estimate it
	/// from the emitted thinking text, which the provider also billed inside the
	/// completion counter. Either way the two overlap, while `reasoning_tokens`
	/// is documented as separate, so a consumer summing the parts pays for
	/// thinking twice. Subtract once here instead of in every provider.
	///
	/// Reasoning is clamped to the completion counter: an estimate can exceed
	/// the tokens it was cut from, and reporting more reasoning than the
	/// provider generated would recreate the overcount this exists to remove.
	///
	/// Returns `(visible_output, reasoning)`.
	pub fn split_output(completion_tokens: u64, reasoning_tokens: u64) -> (u64, u64) {
		let reasoning = reasoning_tokens.min(completion_tokens);
		(completion_tokens - reasoning, reasoning)
	}

	/// The output counter a provider bills — the inverse of [`Self::split_output`].
	///
	/// Thinking is charged at the output rate, so pricing must run on the
	/// completion counter the API reported, not on the visible remainder left
	/// after the split. Pass this to any cost calculation instead of
	/// `output_tokens`; a reasoning-heavy call is otherwise billed at a
	/// fraction of its real cost.
	pub fn billable_output_tokens(&self) -> u64 {
		self.output_tokens + self.reasoning_tokens
	}
}

#[cfg(test)]
#[path = "types_token_usage_split_tests.rs"]
mod token_usage_split_tests;

/// Common exchange record for logging across all providers
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ProviderExchange {
	pub request: serde_json::Value,
	pub response: serde_json::Value,
	pub timestamp: u64,
	pub usage: Option<TokenUsage>,
	pub provider: String, // Which provider was used
	pub rate_limit_headers: Option<std::collections::HashMap<String, String>>, // Rate limit headers from API response
}

impl ProviderExchange {
	pub fn new(
		request: serde_json::Value,
		response: serde_json::Value,
		usage: Option<TokenUsage>,
		provider: &str,
	) -> Self {
		Self {
			request,
			response,
			timestamp: current_timestamp(),
			usage,
			provider: provider.to_string(),
			rate_limit_headers: None,
		}
	}

	/// Create a new ProviderExchange with rate limit headers
	pub fn with_rate_limit_headers(
		request: serde_json::Value,
		response: serde_json::Value,
		usage: Option<TokenUsage>,
		provider: &str,
		rate_limit_headers: std::collections::HashMap<String, String>,
	) -> Self {
		Self {
			request,
			response,
			timestamp: current_timestamp(),
			usage,
			provider: provider.to_string(),
			rate_limit_headers: Some(rate_limit_headers),
		}
	}
}

/// Generic tool call structure (independent of MCP)
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ToolCall {
	pub id: String,
	pub name: String,
	pub arguments: serde_json::Value,
}

/// Function definition for tool calling
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct FunctionDefinition {
	pub name: String,
	pub description: String,
	pub parameters: serde_json::Value,
	/// Cache control marker for Anthropic (optional)
	#[serde(skip_serializing_if = "Option::is_none")]
	pub cache_control: Option<serde_json::Value>,
	/// Name of the string parameter that carries the tool's whole input as raw text.
	/// Providers that support freeform tools send the tool as freeform text and pass
	/// the text in this parameter. Other providers send the JSON function unchanged.
	#[serde(default, skip_serializing_if = "Option::is_none")]
	pub freeform: Option<String>,
}

/// Anthropic's `wait` tool: lets the model wait for the outcome of a running
/// tool call instead of ending its turn. Offer it with
/// [`ChatCompletionParams::with_wait_tool`] on the first request of a
/// conversation and on every later one that sends tools.
///
/// Anthropic's own API takes it only for a model whose
/// [`supports_async_tools`](crate::llm::traits::AiProvider::supports_async_tools)
/// is true. Every other provider ignores it; an endpoint that speaks Anthropic's
/// Messages format without being Anthropic refuses the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaitTool {
	/// The longest one wait can last, in seconds, from 1 to 86 400. The API
	/// tells the model the value and does not enforce it: the application
	/// applies the limit. `None` sets no limit.
	pub max_wait_seconds: Option<u32>,
}

/// Provider-agnostic tool selection policy.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolChoice {
	/// Let the model decide whether to call a tool.
	Auto,
	/// Require at least one tool call.
	Required,
	/// Prevent tool calls.
	None,
	/// Require a specific named function.
	Function(String),
}

/// Output format for structured responses
#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum OutputFormat {
	/// Standard JSON output
	Json,
	/// JSON with schema validation
	JsonSchema,
}

/// Response mode for structured output
#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
pub enum ResponseMode {
	/// Automatic mode (provider decides)
	Auto,
	/// Strict schema adherence
	Strict,
}

/// Pricing information for a model
/// All prices are per 1M tokens in USD
#[derive(Debug, Clone, Copy)]
pub struct ModelPricing {
	/// Regular input price per 1M tokens (USD) - for uncached input
	pub input_price_per_1m: f64,
	/// Output price per 1M tokens (USD)
	pub output_price_per_1m: f64,
	/// Cache write price per 1M tokens (USD) - cost to write to cache
	/// For providers without cache write differentiation, same as input_price_per_1m
	pub cache_write_price_per_1m: f64,
	/// Cache read price per 1M tokens (USD) - cost to read from cache
	/// For providers without caching, same as input_price_per_1m
	pub cache_read_price_per_1m: f64,
}

impl ModelPricing {
	/// Create new pricing with explicit cache prices
	pub fn new(
		input_price_per_1m: f64,
		output_price_per_1m: f64,
		cache_write_price_per_1m: f64,
		cache_read_price_per_1m: f64,
	) -> Self {
		Self {
			input_price_per_1m,
			output_price_per_1m,
			cache_write_price_per_1m,
			cache_read_price_per_1m,
		}
	}

	/// The same pricing with every rate multiplied by `factor`.
	pub(crate) fn scaled(self, factor: f64) -> Self {
		Self {
			input_price_per_1m: self.input_price_per_1m * factor,
			output_price_per_1m: self.output_price_per_1m * factor,
			cache_write_price_per_1m: self.cache_write_price_per_1m * factor,
			cache_read_price_per_1m: self.cache_read_price_per_1m * factor,
		}
	}

	/// Create pricing without cache support (all cache prices = input price)
	pub fn without_cache(input_price_per_1m: f64, output_price_per_1m: f64) -> Self {
		Self {
			input_price_per_1m,
			output_price_per_1m,
			cache_write_price_per_1m: input_price_per_1m,
			cache_read_price_per_1m: input_price_per_1m,
		}
	}

	/// Calculate cost for given token counts
	/// Returns cost in USD
	pub fn calculate_cost(
		&self,
		regular_input_tokens: u64,
		cache_write_tokens: u64,
		cache_read_tokens: u64,
		output_tokens: u64,
	) -> f64 {
		let regular_input_cost = (regular_input_tokens as f64 / 1_000_000.0) * self.input_price_per_1m;
		let cache_write_cost = (cache_write_tokens as f64 / 1_000_000.0) * self.cache_write_price_per_1m;
		let cache_read_cost = (cache_read_tokens as f64 / 1_000_000.0) * self.cache_read_price_per_1m;
		let output_cost = (output_tokens as f64 / 1_000_000.0) * self.output_price_per_1m;

		regular_input_cost + cache_write_cost + cache_read_cost + output_cost
	}
}

/// Structured output request configuration
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct StructuredOutputRequest {
	/// Output format type
	pub format: OutputFormat,
	/// Response mode
	pub mode: ResponseMode,
	/// JSON schema for validation (when using JsonSchema format)
	pub schema: Option<serde_json::Value>,
}

impl StructuredOutputRequest {
	/// Create a new structured output request with JSON format
	pub fn json() -> Self {
		Self {
			format: OutputFormat::Json,
			mode: ResponseMode::Auto,
			schema: None,
		}
	}

	/// Create a new structured output request with JSON schema
	pub fn json_schema(schema: serde_json::Value) -> Self {
		Self {
			format: OutputFormat::JsonSchema,
			mode: ResponseMode::Auto,
			schema: Some(schema),
		}
	}

	/// Set response mode to strict
	pub fn with_strict_mode(mut self) -> Self {
		self.mode = ResponseMode::Strict;
		self
	}
}

/// Provider response containing the AI completion
///
/// Response contains:
/// - **content**: The final text response
/// - **thinking**: Internal reasoning (if available from provider, separate from content)
/// - **tool_calls**: Any function calls made
#[derive(Debug, Clone)]
pub struct ProviderResponse {
	pub content: String,
	/// Thinking/reasoning content extracted from provider response
	/// This is separate from content, similar to how tool_calls are separate
	pub thinking: Option<ThinkingBlock>,
	pub exchange: ProviderExchange,
	pub tool_calls: Option<Vec<ToolCall>>,
	pub finish_reason: Option<String>,
	/// Parsed structured output (if requested)
	pub structured_output: Option<serde_json::Value>,
	/// Response ID from provider (required for multi-turn conversations with OpenAI Responses API)
	pub id: Option<String>,
}

/// Generic reasoning effort level for thinking-capable models.
///
/// This enum is intentionally provider-agnostic. Each provider owns its own
/// mapping from these levels to its native knob (effort string, budget tokens,
/// thinking flag, etc.) inside its `chat_completion()` implementation.
///
/// To leave thinking at provider default, keep `ChatCompletionParams::reasoning_effort` as `None`.
/// `ReasoningEffort::None` is the explicit opposite: no reasoning requested, and
/// thinking switched off wherever the provider has a switch (Alibaba
/// `enable_thinking=false`, DeepSeek/Z.AI `thinking.type=disabled`, OpenRouter
/// `reasoning.enabled=false`, OpenAI `reasoning.effort=none`); a model that
/// cannot stop thinking (GLM-5.3 on Alibaba and Z.AI) runs at its lowest level,
/// and providers with no switch send nothing, as for an unset effort.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
	None,
	Low,
	Medium,
	High,
	XHigh,
	Max,
}

#[derive(Clone)]
pub(crate) struct PerCallApiKey(String);

impl PerCallApiKey {
	pub(crate) fn as_str(&self) -> &str {
		&self.0
	}
}

impl std::fmt::Debug for PerCallApiKey {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.write_str("[REDACTED]")
	}
}

/// Transport for the `chatgpt:` provider. Both modes use the Responses API.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ChatGptTransport {
	/// HTTP POST with an SSE response stream.
	#[default]
	Http,
	/// Persistent WebSocket with connection-local continuation state.
	#[cfg(feature = "websockets")]
	WebSocket,
}

/// Transport for the `octohub:` provider. Both modes use OctoHub's `/v1/completions` protocol.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OctoHubTransport {
	/// HTTP POST with a JSON completion response.
	#[default]
	Http,
	/// Persistent WebSocket using OctoHub's completion envelope.
	#[cfg(feature = "websockets")]
	WebSocket,
}

/// Parameters for chat completion requests.
///
/// This struct groups all parameters needed for AI provider chat completion calls.
#[derive(Debug, Clone)]
pub struct ChatCompletionParams {
	/// ChatGPT transport. Defaults to HTTP/SSE, even when WebSocket support is compiled.
	/// Other providers do not use this setting.
	pub chatgpt_transport: ChatGptTransport,
	/// OctoHub transport. Defaults to HTTP, even when WebSocket support is compiled.
	/// Other providers do not use this setting.
	pub octohub_transport: OctoHubTransport,
	/// Array of conversation messages
	pub messages: Vec<Message>,
	/// Model identifier (e.g., "claude-3-5-sonnet", "gpt-4")
	pub model: String,
	/// Maximum tokens to generate (0 = no limit)
	pub max_tokens: u32,
	/// Maximum retry attempts on failure
	pub max_retries: u32,
	/// Base timeout for exponential backoff retry logic
	pub retry_timeout: std::time::Duration,
	/// HTTP and ChatGPT WebSocket: total deadline per attempt, including connection
	/// setup, sending and receiving the complete response. Excludes retry backoff
	/// and shared WebSocket session waits; `None` disables this deadline.
	/// OctoHub WebSocket: total operation budget including session waits, setup,
	/// replies and retry backoff; `None` uses 600 seconds.
	/// WebSocket connection setup is also bounded separately.
	pub request_timeout: Option<std::time::Duration>,
	/// Maximum wait for response data on SSE paths or ChatGPT WebSocket. Resets on
	/// SSE chunks or ChatGPT response messages, not WebSocket ping/pong frames.
	/// Does not apply to OctoHub's buffered HTTP or WebSocket envelope.
	/// `None` disables this limit (default). Does not extend `request_timeout`.
	pub stream_timeout: Option<std::time::Duration>,
	/// Cancellation token for request abortion
	pub cancellation_token: Option<tokio::sync::watch::Receiver<bool>>,
	/// Told before every backoff sleep so the caller can show that the call is
	/// waiting on a failing provider. `None` = retries stay silent.
	pub retry_observer: Option<crate::llm::retry::RetryObserver>,
	/// Available tools for function calling
	pub tools: Option<Vec<FunctionDefinition>>,
	/// Anthropic's wait tool for async tool calls. `None` = not offered. Only
	/// Anthropic's own API takes it; other providers ignore it.
	pub wait_tool: Option<WaitTool>,
	/// Structured output configuration
	pub response_format: Option<StructuredOutputRequest>,
	/// Previous response ID for multi-turn conversations (OpenAI Responses API)
	pub previous_id: Option<String>,
	/// Ask for the longer cache where it is one setting for the whole request and
	/// costs nothing extra: 24h retention on OpenAI before GPT-5.6, a 1h
	/// `keep_alive` on Ollama. Where a cached block sets its own lifetime,
	/// `Message.cache_ttl` decides instead.
	pub use_long_cache: bool,
	/// Per-request prompt-cache write behavior. `None` preserves provider defaults.
	pub cache_mode: Option<CacheMode>,
	/// Cache pre-warm request: refresh the provider's prompt-cache TTL without
	/// generating output. Anthropic gets `max_tokens: 0` (non-streaming); OpenRouter
	/// and Ollama get `max_tokens: 1`; OctoHub forwards it as `cache_prewarm: true`.
	/// Other providers ignore it.
	pub cache_prewarm: bool,
	/// Explicit prompt-cache routing key (OpenAI `prompt_cache_key`). Optional hint
	/// that pins requests sharing a long common prefix to the same cache, improving
	/// hit rates. ChatGPT and OctoHub WebSocket modes also use this key to reuse a session's socket across
	/// provider instances. `None` = automatic cache routing and, in WebSocket mode, a fresh socket.
	pub prompt_cache_key: Option<String>,
	/// Reasoning effort hint for thinking-capable models. `None` = provider default
	/// (most providers omit the field; hybrid models stay non-thinking).
	pub reasoning_effort: Option<ReasoningEffort>,
	/// Extra HTTP headers for the upstream request, applied LAST with upsert
	/// semantics: a passed header replaces the provider's value for that name,
	/// everything else the provider set stays. The library attaches no meaning
	/// to them — callers use this to talk to proxies (e.g. octohub's
	/// `X-Model-Purpose`). `None`/empty = no change to the request.
	pub extra_headers: Option<std::collections::HashMap<String, String>>,
	/// Request-scoped credential; deliberately has no serialization implementation.
	pub(crate) api_key: Option<PerCallApiKey>,
}

impl ChatCompletionParams {
	/// Create new chat completion parameters
	pub fn new(messages: &[Message], model: &str, max_tokens: u32) -> Self {
		Self {
			chatgpt_transport: ChatGptTransport::Http,
			octohub_transport: OctoHubTransport::Http,
			messages: messages.to_vec(),
			model: model.to_string(),
			max_tokens,
			max_retries: 3,                                   // Default retry attempts
			retry_timeout: std::time::Duration::from_secs(1), // Default 1 second base timeout
			request_timeout: None,                            // No per-request timeout by default
			stream_timeout: None,
			cancellation_token: None,
			retry_observer: None,
			tools: None,
			wait_tool: None,
			response_format: None,
			previous_id: None,
			use_long_cache: false,
			cache_mode: None,
			cache_prewarm: false,
			prompt_cache_key: None,
			reasoning_effort: None,
			extra_headers: None,
			api_key: None,
		}
	}

	/// Select the transport for the `chatgpt:` provider.
	pub fn with_chatgpt_transport(mut self, transport: ChatGptTransport) -> Self {
		self.chatgpt_transport = transport;
		self
	}

	/// Select the transport for the `octohub:` provider. HTTP is the default.
	///
	/// ```
	/// use octolib::{ChatCompletionParams, OctoHubTransport};
	///
	/// let params = ChatCompletionParams::new(&[], "auto", 100);
	/// assert_eq!(params.octohub_transport, OctoHubTransport::Http);
	///
	/// #[cfg(feature = "websockets")]
	/// let params = params
	///     .with_octohub_transport(OctoHubTransport::WebSocket)
	///     .with_prompt_cache_key("conversation-id");
	///
	/// let params = params.with_octohub_transport(OctoHubTransport::Http);
	/// assert_eq!(params.octohub_transport, OctoHubTransport::Http);
	/// ```
	pub fn with_octohub_transport(mut self, transport: OctoHubTransport) -> Self {
		self.octohub_transport = transport;
		self
	}

	/// Use this API key instead of environment or OAuth credentials for this call.
	/// Providers requiring multiple credentials or managed sign-in reject it.
	/// The key is not serializable and is redacted in `Debug` output.
	///
	/// ```
	/// use octolib::ChatCompletionParams;
	///
	/// let params = ChatCompletionParams::new(&[], "gpt-4o", 100)
	///     .with_max_retries(0)
	///     .with_api_key("request-key".to_owned());
	/// ```
	pub fn with_api_key(mut self, api_key: String) -> Self {
		self.api_key = Some(PerCallApiKey(api_key));
		self
	}

	/// Enable long-lived cache for this request
	pub fn with_long_cache(mut self, enabled: bool) -> Self {
		self.use_long_cache = enabled;
		self
	}

	/// Set prompt-cache write behavior for this request.
	///
	/// The default and [`CacheMode::Auto`] add nothing to provider requests.
	/// [`CacheMode::Off`] turns off cache writes for Gemini 4 models on Google AI
	/// Studio; other providers ignore it.
	pub fn with_cache_mode(mut self, mode: CacheMode) -> Self {
		self.cache_mode = Some(mode);
		self
	}

	/// Mark this request as a cache pre-warm (keepalive) that generates no output
	pub fn with_cache_prewarm(mut self, enabled: bool) -> Self {
		self.cache_prewarm = enabled;
		self
	}

	/// Set an explicit prompt-cache routing key (OpenAI `prompt_cache_key`).
	pub fn with_prompt_cache_key(mut self, key: impl Into<String>) -> Self {
		self.prompt_cache_key = Some(key.into());
		self
	}

	/// Set extra HTTP headers for the upstream request (upsert semantics —
	/// see [`ChatCompletionParams::extra_headers`]).
	pub fn with_extra_headers(mut self, headers: std::collections::HashMap<String, String>) -> Self {
		self.extra_headers = Some(headers);
		self
	}

	/// Set maximum retry attempts
	pub fn with_max_retries(mut self, max_retries: u32) -> Self {
		self.max_retries = max_retries;
		self
	}

	/// Set retry timeout
	pub fn with_retry_timeout(mut self, timeout: std::time::Duration) -> Self {
		self.retry_timeout = timeout;
		self
	}

	/// Set the total deadline per HTTP or ChatGPT WebSocket attempt.
	/// OctoHub WebSocket instead bounds the whole operation, including session waits
	/// and retry backoff. `None` disables the deadline except for OctoHub WebSocket,
	/// which uses 600 seconds.
	pub fn with_request_timeout(mut self, timeout: Option<std::time::Duration>) -> Self {
		self.request_timeout = timeout;
		self
	}

	/// Set the SSE/ChatGPT WebSocket response inactivity limit. `None` disables it.
	/// Does not apply to OctoHub's buffered HTTP or WebSocket envelope.
	pub fn with_stream_timeout(mut self, timeout: Option<std::time::Duration>) -> Self {
		self.stream_timeout = timeout;
		self
	}

	/// Set cancellation token
	pub fn with_cancellation_token(mut self, token: tokio::sync::watch::Receiver<bool>) -> Self {
		self.cancellation_token = Some(token);
		self
	}

	/// Observe retries of this call (see [`crate::llm::retry::RetryObserver`]).
	pub fn with_retry_observer(mut self, observer: crate::llm::retry::RetryObserver) -> Self {
		self.retry_observer = Some(observer);
		self
	}

	/// Set available tools
	/// Set the tool definitions for this request.
	///
	/// Parameter schemas are normalized to scalar `"type"` keywords first — see
	/// [`crate::llm::utils::normalize_tool_schema`] for why every provider
	/// needs this.
	pub fn with_tools(mut self, mut tools: Vec<FunctionDefinition>) -> Self {
		for tool in tools.iter_mut() {
			crate::llm::utils::normalize_tool_schema(&mut tool.parameters);
		}
		self.tools = Some(tools);
		self
	}

	/// Offer Anthropic's wait tool, for a model that takes async tool calls
	/// ([`WaitTool`]).
	///
	/// ```
	/// use octolib::{ChatCompletionParams, WaitTool};
	///
	/// let params = ChatCompletionParams::new(&[], "claude-opus-5-5", 1024)
	///     .with_wait_tool(WaitTool { max_wait_seconds: Some(600) });
	/// assert_eq!(params.wait_tool.map(|wait| wait.max_wait_seconds), Some(Some(600)));
	/// ```
	pub fn with_wait_tool(mut self, wait: WaitTool) -> Self {
		self.wait_tool = Some(wait);
		self
	}

	/// Set structured output format
	pub fn with_structured_output(mut self, response_format: StructuredOutputRequest) -> Self {
		self.response_format = Some(response_format);
		self
	}

	/// Set previous response ID for multi-turn conversations (OpenAI Responses API)
	pub fn with_previous_id(mut self, id: &str) -> Self {
		self.previous_id = Some(id.to_string());
		self
	}

	/// Set reasoning effort. Has no effect on models without thinking support.
	pub fn with_reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
		self.reasoning_effort = Some(effort);
		self
	}
}

#[cfg(test)]
#[path = "types_tests.rs"]
mod tests;
