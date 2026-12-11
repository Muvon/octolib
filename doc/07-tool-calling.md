# Tool Calling Guide

## Overview

Octolib provides comprehensive tool calling support across multiple AI providers with automatic format conversion and metadata preservation.

## Architecture

### Two-Type System

Octolib uses two distinct types for tool calls, each serving a specific purpose:

```rust
// Runtime execution type - used during tool execution
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

// Storage/serialization type - used in conversation history
pub struct GenericToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
    pub meta: Option<serde_json::Map<String, serde_json::Value>>,
}
```

**Why two types?**

1. **`ToolCall` (Runtime)**:
   - Clean, minimal structure
   - No provider-specific baggage
   - Fast and efficient for execution
   - Used when actually calling tools

2. **`GenericToolCall` (Storage)**:
   - Preserves provider-specific metadata
   - Used in conversation history
   - Serialized to JSON in messages
   - Supports round-trip through API calls

This separation follows the **Interface Segregation Principle** - keeping runtime code clean while storage code remains flexible.

## Conversion API

### Converting to Runtime Format

Use `to_tool_calls()` when you need to execute tools:

```rust
use octolib::ProviderToolCalls;

// Extract from provider response
let provider_calls = ProviderToolCalls::extract_from_exchange(&exchange)?;

// Convert to runtime format
let tool_calls = provider_calls.to_tool_calls()?;

// Execute tools
for tool_call in tool_calls {
    match tool_call.name.as_str() {
        "get_weather" => {
            let location = tool_call.arguments["location"].as_str().unwrap();
            let result = fetch_weather(location);
            // ...
        }
        _ => {}
    }
}
```

### Converting to Storage Format

Use `to_generic_tool_calls()` when storing in conversation history:

```rust
use octolib::{ProviderToolCalls, Message};

// Extract from provider response
let provider_calls = ProviderToolCalls::extract_from_exchange(&exchange)?;

// Convert to storage format
let generic_calls = provider_calls.to_generic_tool_calls();

// Store in message
let mut assistant_msg = Message::assistant(&response.content);
assistant_msg.tool_calls = Some(serde_json::to_value(&generic_calls)?);
messages.push(assistant_msg);
```

## Provider-Specific Metadata

### Gemini Thought Signatures

Gemini 3 models require thought signatures to be preserved during multi-turn function calling. Octolib handles this automatically:

**OpenRouter + Gemini:**
```rust
// Response from OpenRouter with Gemini
// reasoning_details are automatically extracted and stored in meta

let provider_calls = ProviderToolCalls::extract_from_exchange(&exchange)?;
let generic_calls = provider_calls.to_generic_tool_calls();

// generic_calls[0].meta contains:
// {
//   "reasoning_details": [
//     {"type": "reasoning.text", "text": "Let me think..."}
//   ]
// }

// When converting back to provider format, reasoning_details
// are automatically restored at the message level
```

**Google Studio (Gemini API):**
```rust
// Thought signatures arrive as `extra_content` on each tool call.
// They are stored per-call in meta.extra_content and restored on the
// tool call when sending history back
```
### Metadata Structure

The `meta` field is a flexible JSON object that can store any provider-specific data:

```rust
pub struct GenericToolCall {
    pub meta: Option<serde_json::Map<String, serde_json::Value>>,
}

// Example metadata:
// {
//   "reasoning_details": [...],  // OpenRouter Gemini
//   "extra_content": {...},      // Google Studio (thought signatures)
//   "custom_field": "..."        // Extensible architecture
// }
```

## Complete Example

### Multi-Turn Conversation with Tool Calls

```rust
use octolib::{
    ProviderFactory, ChatCompletionParams, Message,
    FunctionDefinition, ProviderToolCalls
};
use serde_json::json;

async fn tool_calling_example() -> anyhow::Result<()> {
    let (provider, model) = ProviderFactory::get_provider_for_model(
        "openrouter:google/gemini-3-pro-preview"
    )?;

    // Define tools
    let tools = vec![
        FunctionDefinition {
            name: "get_weather".to_string(),
            description: "Get current weather".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "location": {"type": "string"}
                },
                "required": ["location"]
            }),
            cache_control: None,
        },
    ];

    let mut messages = vec![
        Message::user("What's the weather in Tokyo?"),
    ];

    // First request
    let params = ChatCompletionParams::new(&messages, &model, 1000)
        .with_tools(tools.clone());

    let response = provider.chat_completion(params).await?;

    // Extract tool calls using new API
    if let Some(provider_calls) = ProviderToolCalls::extract_from_exchange(&response.exchange)? {
        // Convert to storage format (preserves metadata)
        let generic_calls = provider_calls.to_generic_tool_calls();

        // Add assistant message with tool calls
        let mut assistant_msg = Message::assistant(&response.content);
        assistant_msg.tool_calls = Some(serde_json::to_value(&generic_calls)?);
        messages.push(assistant_msg);

        // Convert to runtime format for execution
        let tool_calls = provider_calls.to_tool_calls()?;

        // Execute tools
        for tool_call in tool_calls {
            let result = match tool_call.name.as_str() {
                "get_weather" => {
                    json!({"temperature": 22, "condition": "sunny"})
                }
                _ => json!({"error": "Unknown tool"}),
            };

            // Add tool result
            messages.push(Message::tool(
                &serde_json::to_string(&result)?,
                &tool_call.id,
                &tool_call.name,
            ));
        }

        // Second request with tool results
        // Metadata (thought signatures) automatically preserved
        let params = ChatCompletionParams::new(&messages, &model, 1000)
            .with_tools(tools);

        let final_response = provider.chat_completion(params).await?;
        println!("Final response: {}", final_response.content);
    }

    Ok(())
}
```

## Async Tool Calls

A slow tool can answer in more than one step: the first result says the call is still running, and its outcome follows in a later message. Meanwhile the model can call other tools, reply to the user, or wait. Anthropic's Messages API provides this through its `wait` tool. No other provider in Octolib takes it.

### Requirements

- The request goes to Anthropic's own API. With `ANTHROPIC_API_URL` pointing anywhere else, a request that uses async tools fails before it is sent.
- The model reports the capability. Ask the provider; it reads the answer once per process and model from Anthropic's Models API (`capabilities.async_tools.supported`):

```rust
if provider.supports_async_tools(&model).await {
    // The model takes async tools on this endpoint.
}
```

Nothing is inferred from a model's name: a model the Models API does not clear answers `false`.

### Offering the Wait Tool

Offer the wait tool on every request of the conversation that sends `tools`, on later requests too, even after every call has ended:

```rust
use octolib::llm::{ChatCompletionParams, WaitTool};

let params = ChatCompletionParams::new(&messages, &model, 1024)
    .with_tools(tools)
    .with_wait_tool(WaitTool { max_wait_seconds: Some(600) });
```

Octolib appends the wait tool after the custom tools in `tools`. `max_wait_seconds` is an integer from 1 to 86400, or `None` for no limit. The API tells the model the value and does not enforce it: the application applies the limit and decides how long to hold a `wait` call.

### Answering a Slow Call

Set a status on a tool result to say whether its call is still running:

```rust
use octolib::llm::{Message, ToolResultStatus};

// Sent at once. The call stays open and accepts more results.
let running = Message::tool("Started job 12. The tests are still running.", "toolu_01", "run_tests")
    .with_tool_result_status(ToolResultStatus::Running);

// Sent in a later message, after the model's next response.
let outcome = Message::tool("227 passed, 1 failed: test_login", "toolu_01", "run_tests")
    .with_tool_result_status(ToolResultStatus::Completed);
```

`MessageBuilder::tool(content, tool_call_id, name).tool_result_status(status)` builds the same message.

| Status | Meaning |
|--------|---------|
| `ToolResultStatus::Running` | The call is still running and accepts more results. |
| `ToolResultStatus::Completed` | The call ended without an error. |
| `ToolResultStatus::Failed` | The call ended with an error. The result's content must be text and cannot be empty. |

A result with no status is a final result, as it is everywhere else: the call ends and accepts no more results. The first result of a call may carry `Completed` or `Failed` while the request offers no wait tool. A request whose messages hold a running result, or a second result for one call (a late result), must offer the wait tool.

A late result goes in a message after Claude's next response: two results of one call need a response between them. Nothing follows a call's final result.

### An Empty Response

Claude can end its turn with an empty response while a call is still running. That is a turn of its own: the call stays open, and the application continues once a result is ready. Octolib returns such a turn as it came, with no text and no tool call, and sends no continuation prompt for it.

Leave the empty response out of the messages of the next request, and put the call's new result in the last `user` message instead of adding a second one for that call. In any other conversation an empty turn is still continued once: Octolib sends the request again with a continuation prompt, and both calls are billed.

### Refused Requests

Octolib refuses, before anything is sent, a request that uses async tools (the wait tool or a status) in one of these shapes, each of which Anthropic answers with a 400. The transcript is checked as it goes out: a response that the request leaves out, an empty assistant turn for example, separates nothing.

| Request | Error |
|---------|-------|
| `ANTHROPIC_API_URL` names another endpoint | `ProviderError::ConfigurationError` |
| The model does not report the `async_tools` capability | `ProviderError::UnsupportedOperation` |
| `max_wait_seconds` is outside 1 to 86400, or a custom tool is named `wait` | `ProviderError::ConfigurationError` |
| Its messages hold a running result or a late result, and it does not offer the wait tool | `ProviderError::UnsupportedOperation` |
| Two results of one call have no response from Claude between them, in the messages that go out | `ProviderError::UnsupportedOperation` |
| Text or an image comes ahead of a `tool_result` in `user` messages, which the API merges into one | `ProviderError::UnsupportedOperation` |
| A result follows the final result of its call | `ProviderError::UnsupportedOperation` |
| A running result or a late result belongs to a call the request does not hold, or to a tool it does not define as a custom tool, the `wait` tool included. The tool is the one its call went to; the result's own name plays no part | `ProviderError::UnsupportedOperation` |
| A `Failed` result has empty content or an image | `ProviderError::UnsupportedOperation` |

When the Models API itself fails, the request fails with that error and the next request reads the capability again. The lookup follows no redirect, so the credential never reaches another host. A request that uses neither the wait tool nor a status is unchanged and reads nothing.

### Message Threads

The wait tool belongs to the create request of a thread, and the later requests of that thread keep it. Offering the wait tool on a later request changes `tools`, so the conversation then starts a new thread and is sent in full.

### Other Providers

`supports_async_tools` is `false` for every other provider. They ignore `wait_tool` and `tool_result_status`: no wait tool is sent, a status is dropped, and a result goes out as the final result it would always have been, so a `Running` result reaches the model as a final one. An endpoint that speaks Anthropic's Messages format without being Anthropic refuses such a request with `ProviderError::UnsupportedOperation` instead.

A status is never sent together with `is_error`.

## Provider Support

### Metadata Support Matrix

| Provider | Metadata Type | Automatic Handling |
|----------|--------------|-------------------|
| **OpenRouter + Gemini** | `reasoning_details` | ✅ Yes |
| **Google Studio (Gemini)** | `extra_content` (thought signatures) | ✅ Yes |
| **OpenAI** | None | N/A |
| **Anthropic** | None | N/A |
| **DeepSeek** | None | N/A |
### Provider-Specific Notes

**OpenRouter with Gemini 3:**
- Automatically extracts `reasoning_details` from response
- Stores in `GenericToolCall.meta`
- Restores at message level when sending back
- Fixes 400 errors: "Function call is missing a thought_signature"

**Google Studio (Gemini API):**
- Automatically stores each tool call's `extra_content` (thought signature) in `GenericToolCall.meta`
- Restores it on the tool call when sending history back
- Fixes 400 errors: "Function call is missing a thought_signature"
## Best Practices

### 1. Use Appropriate Type for Context

```rust
// ✅ GOOD: Use ToolCall for execution
let tool_calls = provider_calls.to_tool_calls()?;
for tool_call in tool_calls {
    execute_tool(&tool_call);
}

// ✅ GOOD: Use GenericToolCall for storage
let generic_calls = provider_calls.to_generic_tool_calls();
assistant_msg.tool_calls = Some(serde_json::to_value(&generic_calls)?);

// ❌ BAD: Don't mix types
let tool_calls = provider_calls.to_tool_calls()?;
assistant_msg.tool_calls = Some(serde_json::to_value(&tool_calls)?); // Loses metadata!
```

### 2. Always Preserve Metadata

```rust
// ✅ GOOD: Preserve metadata in conversation history
let generic_calls = provider_calls.to_generic_tool_calls();
// Metadata automatically preserved

// ❌ BAD: Manual conversion loses metadata
let manual_calls: Vec<GenericToolCall> = tool_calls
    .iter()
    .map(|tc| GenericToolCall {
        id: tc.id.clone(),
        name: tc.name.clone(),
        arguments: tc.arguments.clone(),
        meta: None, // Lost!
    })
    .collect();
```

### 3. Let Octolib Handle Provider Differences

```rust
// ✅ GOOD: Use octolib's conversion methods
let generic_calls = provider_calls.to_generic_tool_calls();
// Works for all providers, handles metadata automatically

// ❌ BAD: Manual provider-specific handling
match provider_name {
    "openrouter" => { /* extract reasoning_details */ }
    "google-vertex" => { /* extract thought_signature */ }
    _ => {}
}
// Duplicates logic, error-prone
```

## Troubleshooting

### Gemini 3 "Missing thought_signature" Error

**Error:**
```
400 Bad Request: Function call is missing a thought_signature in functionCall parts
```

**Solution:**
Use `to_generic_tool_calls()` to preserve metadata:

```rust
// ✅ Correct
let generic_calls = provider_calls.to_generic_tool_calls();
assistant_msg.tool_calls = Some(serde_json::to_value(&generic_calls)?);

// ❌ Wrong
let tool_calls = provider_calls.to_tool_calls()?;
assistant_msg.tool_calls = Some(serde_json::to_value(&tool_calls)?);
```

### Metadata Not Preserved

**Problem:** Metadata lost between turns

**Solution:** Always use `GenericToolCall` for storage:

```rust
// Extract from exchange
let provider_calls = ProviderToolCalls::extract_from_exchange(&exchange)?;

// Convert to storage format (preserves metadata)
let generic_calls = provider_calls.to_generic_tool_calls();

// Store in message
assistant_msg.tool_calls = Some(serde_json::to_value(&generic_calls)?);
```

## References

- [OpenRouter Reasoning Tokens](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)
- [Google Gemini Thought Signatures](https://ai.google.dev/gemini-api/docs/thought-signatures)
- [Async tool calls (Anthropic)](https://platform.claude.com/docs/en/agents-and-tools/tool-use/make-tool-calls-async.md)
- [Async tools (Anthropic)](https://platform.claude.com/docs/en/agents-and-tools/tool-use/async-tools.md)
- [Octolib Advanced Usage](03-advanced-usage.md)

---

**Need help?** [Open an issue](https://github.com/Muvon/octolib/issues) or contact [opensource@muvon.io](mailto:opensource@muvon.io)
