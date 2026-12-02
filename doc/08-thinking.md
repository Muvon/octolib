# Thinking/Reasoning Content Guide

## Overview

Octolib provides first-class support for models that produce thinking/reasoning content. This guide explains the architecture, usage patterns, and provider-specific details.

## Architecture

### Reasoning effort, including `None`

`ChatCompletionParams::reasoning_effort` is a provider-agnostic hint. Leaving it
unset (`None` at the `Option` level) keeps the provider's default. Setting
`ReasoningEffort::None` is the explicit opposite — no reasoning requested, and
thinking switched off wherever the provider has a switch:

| Provider | `ReasoningEffort::None` on the wire |
|----------|-------------------------------------|
| Alibaba Model Studio (DeepSeek V4, GLM, Qwen3, Qwen4) | `enable_thinking: false`, no `reasoning_effort` |
| DeepSeek (native) | `thinking: {"type": "disabled"}` |
| Z.AI | `thinking: {"type": "disabled"}`; GLM-5.3 and GLM-5.3-Flash cannot switch thinking off and run at `thinking: {"type": "enabled"}` with `reasoning_effort: "low"` |
| OpenRouter | `reasoning: {"enabled": false}` for optional reasoning; the catalog's lowest effort for mandatory reasoning |
| Google Studio (Carbon and Argon), Vertex (Argon) | `extra_body.google.thinking_config.thinking_level: "low"` (thinking cannot be disabled) |
| Google Studio, Gemini 4 Hydrogen | `reasoning_effort: "none"` (thinking is reduced, not disabled) |
| OpenAI Responses (gpt-5.x) | `reasoning: {"effort": "none"}`; the o-series floors to `"low"` |
| OctoHub | `reasoning_effort: "none"`, mapped server-side by this same library |
| Cloudflare Workers AI | `reasoning_effort: "none"` only when the catalog lists it as a level |
| Anthropic, xAI, Together, Moonshot, codex CLI, other OpenAI-compatible hosts | nothing is sent (their default is no thinking, or there is no switch) |

Use it for calls whose output is the whole point — summaries, judges, structured
extraction. A hybrid-thinking model left on its default can spend the entire
output budget reasoning and return an empty completion (`finish_reason=length`).

### Historical thinking replay

`AiProvider::replays_thinking(model)` says whether the provider sends stored
assistant `thinking` back on later requests, so it occupies context the model
reads and bills. Z.AI (Preserved Thinking), DeepSeek (tool-carrying requests)
and Kimi K2.6+/K3 on Moonshot and Ollama replay it; every other provider drops
historical reasoning on the wire. Callers that estimate prompt size should
count stored thinking only where this returns `true`.

### ThinkingBlock Structure

Thinking content is stored in a separate `ThinkingBlock` structure, parallel to how `tool_calls` are separate from content:

```rust
use octolib::ThinkingBlock;

/// Thinking/reasoning block from models that support extended reasoning
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ThinkingBlock {
    /// The thinking/reasoning text content
    pub content: String,
    /// Token count for cost tracking (may not be available from all providers)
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
```

### Message with Thinking

Messages can now contain thinking alongside content and tool_calls:

```rust
use octolib::{Message, ThinkingBlock};

let msg = Message::assistant("The answer is 42.")
    .with_thinking(ThinkingBlock::with_tokens(
        "First, I solved for x by subtracting 7...",
        150  // thinking tokens
    ));
```

### ProviderResponse with Thinking

Provider responses include thinking as a separate field:

```rust
let response = provider.chat_completion(params).await?;

// Thinking is separate from content
if let Some(ref thinking) = response.thinking {
    println!("Thinking ({} tokens): {}", thinking.tokens, thinking.content);
}

println!("Response: {}", response.content);
```

## Provider Support

### Gemini 4 Carbon and the Argon redirect

According to Google's AI Studio deprecation notice, on **December 15, 2026** the
Gemini API will redirect `gemini-4-argon` to `gemini-4-carbon`. Existing
`google-studio:gemini-4-argon` configurations keep sending the requested ID;
use `google-studio:gemini-4-carbon` to opt in before the cutover. Carbon can
spend more thinking tokens per turn at the same per-token price. Choose
`google-studio:gemini-4-neon` explicitly if latency or token spend matters more.
Octolib no longer advertises Argon's measured five-minute cache lifetime on
Studio: Carbon missed both probes at three minutes. The notice does not announce
a redirect on Vertex or third-party routers.

On Studio, Carbon and Argon accept low, medium and high thinking levels; Octolib maps XHigh and Max
to high, explicit None to low, and an unset effort to the model default (medium).
Octolib requests summaries with `include_thoughts` and separates tagged summaries
from the answer. Studio uses `<thought>`; on Vertex, the Argon adapter requests
`<think>` via `thought_tag_marker`. Encrypted signatures are
replay state and are never presented as readable thinking.

When storing assistant history, preserve both the generic tool calls returned by
`ProviderToolCalls::extract_from_exchange(...).to_generic_tool_calls()` and
`response.exchange.response["output_items"]` as `Message.provider_items` when
present. The latter retains signatures on text-only turns as well as tool turns,
including OpenRouter's `reasoning_details`. Saving only `response.content` or
the plain `response.tool_calls` loses this state.

Carbon and Argon share a 1,048,576-token limit for input and output, including thinking.
A low output cap can be exhausted before an answer or tool call is produced;
`finish_reason: "length"` remains visible to the caller. Google's long-decode
continuation protocol requires GenerateContent and is **not supported by these
OpenAI-compatible adapters**. Vertex defaults Argon, Carbon and Hydrogen to the global location;
explicit URL and location overrides still take precedence.

Sources: [Google’s Carbon migration guide](https://ai.google.dev/gemini-api/docs/whats-new-gemini-4-carbon#migrate-from-gemini-4-argon),
[Argon guide](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/guides/gemini-4-argon),
[Google compatibility parameters](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/migrate/openai/overview),
[thought markers](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/migrate/openai/examples).

### xAI

xAI uses the native Responses API. Octolib requests
`reasoning.encrypted_content` on every call, extracts any available reasoning
summary into `ThinkingBlock`, and stores the raw reasoning item with tool-call
metadata so locally rebuilt tool rounds can replay it. Normal multi-turn calls
use xAI's `previous_response_id` state directly.

```rust
let (provider, model) = ProviderFactory::get_provider_for_model("xai:grok-4.5")?;
let params = ChatCompletionParams::new(&messages, &model, 2048)
    .with_reasoning_effort(ReasoningEffort::High);
let response = provider.chat_completion(params).await?;
```

`grok-4.5` accepts low, medium, and high effort. Grok 4.20 multi-agent also
accepts xhigh; the provider maps the generic Max level to xhigh. Fixed
reasoning/non-reasoning variants do not receive an undocumented effort field.

### Z.AI

Z.AI has two routes, chosen per model (see `ZaiProvider::select_endpoint`):
vision models go to Chat Completions, text-only models to the Anthropic-compatible
Messages endpoint; `ZAI_API_MODE` or `ZAI_API_URL` moves either.

**Chat Completions.** Thinking is on by default for the GLM-4.7 and GLM-5 text
series, and Octolib asks for Preserved Thinking there: with the effort unset or
set to a level, the request carries
`thinking: {"type": "enabled", "clear_thinking": false}`, and a
`reasoning_effort` only when one was requested (GLM-5.3 and GLM-5.3-Flash
accept `low`, `high` and `max` only; intermediate levels floor to the next
one). Z.AI clears earlier turns' `reasoning_content` by default before GLM-5.4
on the standard endpoint, which would discard the reasoning Octolib replays.
GLM-4.6 (hybrid by default), the vision models and the GLM-4/4.5 generation are
not documented for it: an unset effort sends nothing there, and a requested one
sends `thinking: {"type": "enabled"}` without `clear_thinking`.

Explicit `ReasoningEffort::None` sends `thinking: {"type": "disabled"}`; GLM-5.3
and GLM-5.3-Flash cannot switch thinking off, so they run at
`reasoning_effort: "low"` instead.

**Messages.** The binary `thinking` switch only. `clear_thinking` is documented
for Chat Completions alone, so it is not sent here; preserved thinking on this
route is the endpoint's own default and is not guaranteed for models before
GLM-5.4.

**Replay.** `replays_thinking` is true for every model. On Chat Completions each
assistant turn's `reasoning_content` goes back complete and in order, next to its
own tool calls, across consecutive tool cycles; user and tool turns never carry
one. On Messages a signed thinking block goes back only as the caller stored it:
keep `response.exchange.response["output_items"]` as `Message.provider_items`
and the captured blocks are returned verbatim, thinking first. A turn stored
without them is rebuilt from its text and tool calls, with no thinking block — a
signature is never invented.

Sources, reviewed November 27, 2026:
[Thinking Mode](https://docs.z.ai/guides/capabilities/thinking-mode),
[Chat Completions `thinking`](https://docs.z.ai/api-reference/llm/chat-completion).

### MiniMax

MiniMax uses Anthropic-compatible API with content blocks:

**Request/Response Format:**
```json
{
  "content": [
    {"type": "thinking", "thinking": "Let me analyze this problem..."},
    {"type": "text", "text": "The answer is 42."}
  ]
}
```

**Usage:**
```rust
let (provider, model) = ProviderFactory::get_provider_for_model("minimax:MiniMax-M2")?;
let response = provider.chat_completion(params).await?;
```

### Moonshot AI

Moonshot AI (Kimi) supports thinking with content blocks similar to Anthropic:

**Request/Response Format:**
```json
{
  "content": [
    {"type": "reasoning", "reasoning_content": "Let me analyze this step by step..."},
    {"type": "text", "text": "The answer is 42."}
  ]
}
```

**Usage:**
```rust
let (provider, model) = ProviderFactory::get_provider_for_model("moonshot:kimi-k2.5")?;
let response = provider.chat_completion(params).await?;
```

**Kimi K2.6 (Code Preview):**
```rust
let (provider, model) = ProviderFactory::get_provider_for_model("moonshot:kimi-k2.6")?;
let response = provider.chat_completion(params).await?;
```

### OpenAI o-series

OpenAI o1, o3, and o4 models use `reasoning_content` field:

**Response Format:**
```json
{
  "choices": [{
    "message": {
      "content": "The answer is 42.",
      "reasoning_content": "First, I need to..."
    }
  }],
  "usage": {
    "completion_tokens_details": {
      "reasoning_tokens": 150
    }
  }
}
```

**Usage:**
```rust
let (provider, model) = ProviderFactory::get_provider_for_model("openai:o1")?;
let response = provider.chat_completion(params).await?;
```

### OpenRouter

OpenRouter passes through reasoning from underlying providers:

**Response Format (Gemini):**
```json
{
  "choices": [{
    "message": {
      "content": "The answer is 42.",
      "reasoning_details": [
        {"type": "reasoning.text", "text": "Let me think..."}
      ]
    }
  }]
}
```

**Usage:**
```rust
let (provider, model) = ProviderFactory::get_provider_for_model("openrouter:google/gemini-2.5-pro")?;
let response = provider.chat_completion(params).await?;
```

## Token Usage Tracking

Thinking tokens are tracked separately in `TokenUsage`:

```rust
if let Some(usage) = &response.exchange.usage {
    println!("Total tokens: {}", usage.total_tokens);
    println!("  - Prompt: {}", usage.prompt_tokens);
    println!("  - Output: {}", usage.output_tokens);
    println!("  - Reasoning: {}", usage.reasoning_tokens);

    // Cost calculation includes reasoning tokens
    if let Some(cost) = usage.cost {
        println!("Cost: ${:.4}", cost);
    }
}
```

## Complete Example

```rust
use octolib::{
    llm::{ProviderFactory, ChatCompletionParams, Message},
    ThinkingBlock,
};

async fn thinking_example() -> anyhow::Result<()> {
    // Use MiniMax for thinking capability
    let (provider, model) = ProviderFactory::get_provider_for_model("minimax:MiniMax-M2")?;

    // Create conversation
    let messages = vec![
        Message::user("Solve the equation 2x + 7 = -23 and show your thinking"),
    ];

    // Create parameters
    let params = ChatCompletionParams::new(&messages, &model, 1000);

    // Get completion
    let response = provider.chat_completion(params).await?;

    // Display thinking (for debugging/educational purposes)
    if let Some(ref thinking) = response.thinking {
        println!("=" .repeat(60));
        println!("MODEL THINKING ({} tokens)", thinking.tokens);
        println!("=" .repeat(60));
        println!("{}", thinking.content);
        println!("=" .repeat(60));
        println!();
    }

    // Display final response (clean, no thinking prefix)
    println!("FINAL ANSWER:");
    println!("{}", response.content);
    println!();

    // Show token breakdown
    if let Some(usage) = &response.exchange.usage {
        println!("TOKEN USAGE:");
        println!("  Input: {} tokens", usage.prompt_tokens);
        println!("  Output: {} tokens", usage.output_tokens);
        println!("  Reasoning: {} tokens", usage.reasoning_tokens);
        println!("  Total: {} tokens", usage.total_tokens);

        if let Some(cost) = usage.cost {
            println!("  Cost: ${:.4}", cost);
        }
    }

    // Store thinking in conversation history for round-trip
    let mut history = messages;
    history.push(Message::assistant(&response.content)
        .with_thinking(response.thinking.clone()));

    Ok(())
}
```

## Message Builder with Thinking

```rust
use octolib::{Message, MessageBuilder, ThinkingBlock};

let msg = Message::builder()
    .role("assistant")
    .content("The answer is 42.")
    .thinking(ThinkingBlock::new("Step by step reasoning..."))
    .build()?;

assert!(msg.thinking.is_some());
```

## Provider Capabilities

Use `AiProvider` trait methods to check thinking support:

```rust
let (provider, model) = ProviderFactory::get_provider_for_model("minimax:MiniMax-M2")?;

// Check if model supports thinking (this is provider-specific)
let supports_thinking = model.starts_with("MiniMax") ||
                        model.starts_with("kimi") ||
                        model.starts_with("o1") ||
                        model.starts_with("o3") ||
                        model.starts_with("o4");

// Thinking is automatically extracted when available
let response = provider.chat_completion(params).await?;
let has_thinking = response.thinking.is_some();
```

## Best Practices

### 1. Display Thinking Separately

```rust
// User-facing: show only content
fn display_response(response: &ProviderResponse) {
    println!("{}", response.content);
}

// Debug/educational: show thinking too
fn display_with_thinking(response: &ProviderResponse) {
    if let Some(ref thinking) = response.thinking {
        println!("[Thinking: {} tokens]", thinking.tokens);
        println!("{}\n", thinking.content);
    }
    println!("Answer: {}", response.content);
}
```

### 2. Preserve Thinking in Conversation History

```rust
// Store thinking for round-trip compatibility
let mut conversation = Vec::new();

for message in &messages {
    conversation.push(message.clone());
}

// Add assistant response with thinking
conversation.push(Message::assistant(&response.content)
    .with_thinking(response.thinking.clone()));

// Use conversation in next request
let params = ChatCompletionParams::new(&conversation, &model, 1000);
```

### 3. Token Budgeting

```rust
let max_thinking_tokens = 500;
let max_output_tokens = 500;
let total_budget = max_thinking_tokens + max_output_tokens;

if let Some(ref thinking) = response.thinking {
    if thinking.tokens > max_thinking_tokens {
        println!("Warning: Thinking exceeded budget by {} tokens",
            thinking.tokens - max_thinking_tokens);
    }
}
```

## Cost Considerations

Thinking tokens are often charged differently than output tokens:

| Provider | Input Price | Output Price | Thinking Price |
|----------|-------------|--------------|----------------|
| MiniMax | $0.3/1M | $1.2/1M | Same as output |
| OpenAI o-series | Varies | Varies | Often discounted |

Check provider pricing documentation for current rates.

## Troubleshooting

### Thinking Not Appearing

**Problem:** `response.thinking` is always `None`

**Solutions:**
1. Verify you're using a thinking-capable model (MiniMax-M2, Moonshot kimi-k2.5, OpenAI o1/o3/o4)
2. Check that thinking wasn't stripped by provider
3. Verify API response contains thinking content

```rust
// Debug: check raw response
let exchange = &response.exchange;
println!("Raw response: {:?}", exchange.response);
```

### Token Count Missing

**Problem:** `thinking.tokens` is always 0

**Solutions:**
1. Not all providers return thinking token counts
2. MiniMax: token count may not be available
3. OpenAI: check `completion_tokens_details.reasoning_tokens`

```rust
// Fallback: estimate from content length
let estimated_tokens = thinking.content.split_whitespace().count() / 4;
```

---

**Need help?** [Open an issue](https://github.com/Muvon/octolib/issues) or contact [opensource@muvon.io](mailto:opensource@muvon.io)
