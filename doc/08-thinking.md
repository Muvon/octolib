# Thinking/Reasoning Content Guide

## Overview

Some models write down their reasoning before they answer. Octolib gives you that text and its token count separately from the answer. This guide shows how to switch reasoning on and off, how to read it, and what each provider does differently.

## Architecture

### Reasoning effort, including `None`

Set `ChatCompletionParams::reasoning_effort` to say how much the model should think; octolib translates it for each provider. If you leave it unset (`None` at the `Option` level), the provider's default applies. `ReasoningEffort::None` is a real setting: it asks for no reasoning and switches thinking off wherever the provider allows it. This is what octolib sends for it:

| Provider | `ReasoningEffort::None` on the wire |
|----------|-------------------------------------|
| Alibaba Model Studio (DeepSeek V4, GLM, Qwen3, Qwen4) | `enable_thinking: false`, no `reasoning_effort` |
| DeepSeek (native) | `thinking: {"type": "disabled"}` |
| Z.AI | `thinking: {"type": "disabled"}`; GLM-5.3 and GLM-5.3-Flash cannot switch thinking off and run at `thinking: {"type": "enabled"}` with `reasoning_effort: "low"` |
| OpenRouter | `reasoning: {"enabled": false}` for optional reasoning; the catalog's lowest effort for mandatory reasoning |
| Google Studio (Carbon and Argon), Vertex (Argon) | `extra_body.google.thinking_config.thinking_level: "low"` (thinking cannot be disabled) |
| Google Studio, Gemini 4 Hydrogen | `reasoning_effort: "none"` (thinking is reduced, not disabled) |
| OpenAI Responses | `reasoning: {"effort": "none"}` for gpt-5.x and GPT-6.1 Terra, `"minimal"` for the base gpt-5; the o-series and the other GPT-6 models cannot stop and run at `"low"`; the pro models run at their lowest level, `"medium"` or `"high"` |
| OctoHub | `reasoning_effort: "none"`; the server, which uses this library too, translates it |
| Cloudflare Workers AI | `reasoning_effort: "none"` when the catalog lists that level for the model, otherwise the model's lowest level |
| Anthropic | `thinking: {"type": "disabled"}` for Opus 5, Sonnet 5 and Haiku 5.5, `"between_tools"` for Sonnet 5.5; Opus 5.6 and 5.5, Sonnet 5.6, Fable 5 and Mythos 5 always think and run at `effort: "low"`; nothing for Opus 4.8 and earlier, which do not think by default |
| xAI | effort `"none"` for Grok 4.3, `"low"` for Grok 4.5, 4.6 and 4.7, nothing for the fixed variants |
| Together | `reasoning: {"enabled": false}` for models with a switch (Kimi K3, DeepSeek V4 Pro and V4.1, hybrid models); GLM-5.3 runs at `reasoning_effort: "low"`; nothing for other models |
| Moonshot | Kimi K3 cannot stop thinking and runs at effort `"low"`; Kimi K2.6 gets `thinking: {"type": "disabled"}` on Chat Completions only |
| MiniMax | M4 and M3.1-Flash cannot stop thinking and run at effort `"low"`; M3 does not think |
| Xiaomi MiMo | `thinking: {"type": "disabled"}` |
| NVIDIA Nemotron 3 | `chat_template_kwargs: {"enable_thinking": false}` |
| Tinker | `thinking: {"type": "disabled"}` for Inkling on Messages; `reasoning_effort: false` for Nemotron on Chat Completions; nothing for other models on Messages |
| Isoquant | `"none"` when the catalog lists that level for the model, otherwise the model's lowest level |
| Other OpenAI-compatible hosts | `reasoning_effort: "none"` when the host has that level for the model, otherwise nothing |
| codex CLI | `model_reasoning_effort="low"`, the lowest level it accepts |

Use `ReasoningEffort::None` when you only need the result, for example for summaries, judgements or structured extraction. A model that thinks by default can otherwise use up the whole output budget on reasoning and return an empty answer (`finish_reason=length`).

### Historical thinking replay

Some providers read the reasoning of earlier turns again on every request, and you pay for it as input. `AiProvider::replays_thinking(model)` tells you whether that happens. It is `true` for Z.AI (Preserved Thinking), DeepSeek (which needs it on requests with tools), MiniMax, Xiaomi, and Kimi K2.6+/K3 on Moonshot and Ollama. For Alibaba, Isoquant and Tinker it depends on the model and the protocol. Other providers do not send earlier reasoning back. If you estimate the size of a prompt, count stored thinking only where this method returns `true`.

### ThinkingBlock Structure

The reasoning text and its token count are in a `ThinkingBlock`, next to the content and the tool calls:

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

A message can hold thinking next to its content and tool calls:

```rust
use octolib::{Message, ThinkingBlock};

let msg = Message::assistant("The answer is 42.")
    .with_thinking(ThinkingBlock::with_tokens(
        "First, I solved for x by subtracting 7...",
        150  // thinking tokens
    ));
```

### ProviderResponse with Thinking

In a response, read it from `response.thinking`:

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

Google's AI Studio deprecation notice sets **December 15, 2026** as the day from which the Gemini API answers requests for `gemini-4-argon` with `gemini-4-carbon`. Octolib still sends the model ID you configured, so `google-studio:gemini-4-argon` keeps working and gets Carbon from that day. To name the model you get, configure `google-studio:gemini-4-carbon`. Carbon can spend more thinking tokens per turn at the same per-token price. If latency or token spend matters more to you, choose `google-studio:gemini-4-neon`. Octolib no longer reports Argon's measured five-minute cache lifetime on Studio, because Carbon's cache was already gone after three minutes in both tests. The notice does not announce a redirect on Vertex or third-party routers.

On Studio, Carbon and Argon have three thinking levels: low, medium and high. Octolib sends high for XHigh and Max, and low for an explicit None. If you set no effort, the model uses its default (medium). Octolib asks for summaries of the reasoning with `include_thoughts` and separates them from the answer: Studio marks them with `<thought>` tags, and on Vertex octolib asks for `<think>` tags via `thought_tag_marker`. The encrypted signatures that come with them are only there to be sent back; octolib never shows them as thinking.

When you store an assistant turn, keep two things: the tool calls from `ProviderToolCalls::extract_from_exchange(...)` converted with `to_generic_tool_calls()`, and `response.exchange.response["output_items"]`, if present, as `Message.provider_items`. The second one holds the signatures, also for turns without tool calls, and OpenRouter's `reasoning_details`. If you save only `response.content` or the plain `response.tool_calls`, the signatures are lost.

For Carbon and Argon, input, output and thinking together can take up to 1,048,576 tokens. With a low output limit, the model can run out before it writes an answer or a tool call; you then see `finish_reason: "length"`. Google has a way to continue such long outputs, but it needs the GenerateContent API and is **not supported by these OpenAI-compatible adapters**. On Vertex, Argon, Carbon and Hydrogen use the global location by default; a URL or location you set yourself still wins.

Sources: [Google’s Carbon migration guide](https://ai.google.dev/gemini-api/docs/whats-new-gemini-4-carbon#migrate-from-gemini-4-argon),
[Argon guide](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/guides/gemini-4-argon),
[Google compatibility parameters](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/migrate/openai/overview),
[thought markers](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/migrate/openai/examples).

### xAI

Octolib uses xAI's own Responses API and asks for `reasoning.encrypted_content` on every call. If xAI returns a summary of the reasoning, you find it in the `ThinkingBlock`. The raw reasoning item is stored with the tool calls, so octolib can send it back when you rebuild the history yourself. In a normal conversation with several turns, xAI keeps this state on its side and octolib refers to it with `previous_response_id`.

```rust
let (provider, model) = ProviderFactory::get_provider_for_model("xai:grok-4.5")?;
let params = ChatCompletionParams::new(&messages, &model, 2048)
    .with_reasoning_effort(ReasoningEffort::High);
let response = provider.chat_completion(params).await?;
```

`grok-4.5` accepts low, medium, and high effort. Grok 4.20 multi-agent also accepts xhigh, and octolib sends xhigh for Max. Variants with fixed reasoning (`-reasoning`, `-non-reasoning`) get no effort field, because xAI does not document one for them.

### Z.AI

Octolib talks to Z.AI in two ways and picks one by model (see `ZaiProvider::select_endpoint`): vision models use Chat Completions, text-only models use the Anthropic-compatible Messages endpoint. `ZAI_API_MODE` or `ZAI_API_URL` overrides the choice.

**Chat Completions.** The GLM-4.7 and GLM-5 text series think by default. Before GLM-5.4, Z.AI's standard endpoint drops the `reasoning_content` of earlier turns unless told otherwise, and that is the reasoning octolib sends back. So octolib asks Z.AI to keep it (Preserved Thinking): with the effort unset or set to a level, the request carries `thinking: {"type": "enabled", "clear_thinking": false}`. It adds `reasoning_effort` only when you asked for one. GLM-5.3 and GLM-5.3-Flash accept only `low`, `high` and `max`; a level in between becomes the next lower one. Z.AI does not document Preserved Thinking for GLM-4.6 (which decides itself whether to think), the vision models and the GLM-4/4.5 generation. For these, octolib sends nothing when the effort is unset and `thinking: {"type": "enabled"}` without `clear_thinking` when you set one.

`ReasoningEffort::None` sends `thinking: {"type": "disabled"}`. GLM-5.3 and GLM-5.3-Flash cannot switch thinking off, so they run at `reasoning_effort: "low"` instead.

**Messages.** Thinking can only be switched on or off here. Octolib does not send `clear_thinking`, because Z.AI documents it for Chat Completions only. Whether earlier reasoning is kept is up to the endpoint, and it is not guaranteed for models before GLM-5.4.

**Sending reasoning back.** `replays_thinking` is true for every model. On Chat Completions, octolib sends the `reasoning_content` of each assistant turn back complete and in order, next to its own tool calls, also across several tool rounds. User and tool turns never carry one. On Messages, a signed thinking block goes back only if you stored it: keep `response.exchange.response["output_items"]` as `Message.provider_items`, and octolib returns the blocks unchanged, thinking first. If you did not store them, octolib rebuilds the turn from its text and tool calls without a thinking block. It never makes up a signature.

Sources, reviewed November 27, 2026:
[Thinking Mode](https://docs.z.ai/guides/capabilities/thinking-mode),
[Chat Completions `thinking`](https://docs.z.ai/api-reference/llm/chat-completion).

### MiniMax

MiniMax returns thinking as a content block of its Anthropic-compatible API. M4 thinks by default. M3 thinks only when you set a reasoning effort.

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
let (provider, model) = ProviderFactory::get_provider_for_model("minimax:MiniMax-M4")?;
let response = provider.chat_completion(params).await?;
```

### Moonshot AI

By default octolib uses Moonshot's Messages endpoint, where thinking arrives as a content block, as with MiniMax. With `MOONSHOT_API_MODE=openai` it arrives in the `reasoning_content` field of the message:

**Response Format (Chat Completions):**
```json
{
  "choices": [{
    "message": {
      "content": "The answer is 42.",
      "reasoning_content": "Let me analyze this step by step..."
    }
  }]
}
```

**Usage:**
```rust
let (provider, model) = ProviderFactory::get_provider_for_model("moonshot:kimi-k3")?;
let response = provider.chat_completion(params).await?;
```

**Kimi K2.6 (Code Preview):**
```rust
let (provider, model) = ProviderFactory::get_provider_for_model("moonshot:kimi-k2.6")?;
let response = provider.chat_completion(params).await?;
```

### OpenAI o-series

Octolib uses OpenAI's Responses API for the o3 models, GPT-5 and GPT-6. The number of reasoning tokens is always in the usage. The text of the reasoning is there only when OpenAI returns it in a `reasoning` item; octolib does not ask for a summary, so `response.thinking` can be `None`.

**Response Format:**
```json
{
  "output": [
    {"type": "reasoning", "content": [{"type": "output_text", "text": "First, I need to..."}]},
    {"type": "message", "content": [{"type": "output_text", "text": "The answer is 42."}]}
  ],
  "usage": {
    "output_tokens_details": {
      "reasoning_tokens": 150
    }
  }
}
```

**Usage:**
```rust
let (provider, model) = ProviderFactory::get_provider_for_model("openai:o3")?;
let response = provider.chat_completion(params).await?;
```

### OpenRouter

OpenRouter passes on the reasoning of the model behind it:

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
let (provider, model) = ProviderFactory::get_provider_for_model("openrouter:google/gemini-3.1-pro-preview")?;
let response = provider.chat_completion(params).await?;
```

## Token Usage Tracking

Thinking tokens have their own counter in `TokenUsage` and are not part of `output_tokens`:

```rust
if let Some(usage) = &response.exchange.usage {
    println!("Total tokens: {}", usage.total_tokens);
    println!("  - Input: {}", usage.input_tokens);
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
    let (provider, model) = ProviderFactory::get_provider_for_model("minimax:MiniMax-M4")?;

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
    let mut reply = Message::assistant(&response.content);
    reply.thinking = response.thinking.clone();
    history.push(reply);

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

There is no method that tells you whether a model thinks. Check the name of the models you use, or look at the response:

```rust
let (provider, model) = ProviderFactory::get_provider_for_model("minimax:MiniMax-M4")?;

// Extend this list with the models you use
let supports_thinking = model.starts_with("MiniMax") ||
                        model.starts_with("kimi") ||
                        model.starts_with("glm-5") ||
                        model.starts_with("o3");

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
let mut reply = Message::assistant(&response.content);
reply.thinking = response.thinking.clone();
conversation.push(reply);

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

Providers bill thinking tokens at the output price, so a model that thinks a lot can cost much more than its visible answer suggests. `usage.cost` includes them:

| Provider | Input Price | Output Price | Thinking Price |
|----------|-------------|--------------|----------------|
| MiniMax-M3 | $0.3/1M | $1.2/1M | Same as output |
| OpenAI o3 | $2/1M | $8/1M | Same as output |

Check provider pricing documentation for current rates.

## Troubleshooting

### Thinking Not Appearing

**Problem:** `response.thinking` is always `None`

**Solutions:**
1. Use a model that thinks, for example MiniMax-M4, kimi-k3 or glm-5.3
2. Set a reasoning effort. MiniMax-M3 does not think without one
3. Look for the reasoning in the raw response. OpenAI often reports only the token count

```rust
// Debug: check raw response
let exchange = &response.exchange;
println!("Raw response: {:?}", exchange.response);
```

### Token Count Missing

**Problem:** `thinking.tokens` is always 0

**Solutions:**
1. Not every provider reports a count. For MiniMax, Z.ai and Together, octolib estimates it from the length of the text
2. Look at `usage.reasoning_tokens`, which can be set even when `thinking.tokens` is 0
3. OpenAI: check `output_tokens_details.reasoning_tokens` in the raw response

```rust
// Fallback: estimate from content length (about 4 characters per token)
let estimated_tokens = thinking.content.chars().count() / 4;
```

---

**Need help?** [Open an issue](https://github.com/Muvon/octolib/issues) or contact [opensource@muvon.io](mailto:opensource@muvon.io)
