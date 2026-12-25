# Tool Calling Guide

## Overview

With tool calling, the model asks your code to run a function and uses the result in its answer. You describe your tools once; octolib converts them for each provider and turns every provider's tool calls into the same type.

## Architecture

### Two-Type System

Octolib has one type for running a tool call and one for storing it:

```rust
// For running a tool
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

// For storing the call in the conversation history
pub struct GenericToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
    pub meta: Option<serde_json::Map<String, serde_json::Value>>,
}
```

**Why two types?**

1. **`ToolCall`** has only what your code needs to run the tool: the ID, the name and the arguments.
2. **`GenericToolCall`** also has `meta`, the extra data some providers want back on the next request, such as Gemini's thought signatures. It is what you save as JSON in a message.

## Conversion API

### Converting to Runtime Format

Use `to_tool_calls()` to run the tools:

```rust
use octolib::ProviderToolCalls;

// Read the tool calls from the response; None means the model called no tool
let Some(provider_calls) = ProviderToolCalls::extract_from_exchange(&response.exchange)? else {
    return Ok(());
};

// Convert to the type for running tools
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

Use `to_generic_tool_calls()` to store the calls in the conversation history:

```rust
use octolib::{ProviderToolCalls, Message};

// Read the tool calls from the response; None means the model called no tool
let Some(provider_calls) = ProviderToolCalls::extract_from_exchange(&response.exchange)? else {
    return Ok(());
};

// Convert to the type for storing
let generic_calls = provider_calls.to_generic_tool_calls();

// Store in message
let mut assistant_msg = Message::assistant(&response.content);
assistant_msg.tool_calls = Some(serde_json::to_value(&generic_calls)?);
messages.push(assistant_msg);
```

## Provider-Specific Metadata

### Gemini Thought Signatures

Gemini 3 models sign their tool calls and reject the next request if the signature is missing. Octolib keeps the signatures for you, as long as you store the calls with `to_generic_tool_calls()`:

**OpenRouter + Gemini:**
```rust
// Response from OpenRouter with Gemini
// reasoning_details are read from the response and stored in meta

let Some(provider_calls) = ProviderToolCalls::extract_from_exchange(&response.exchange)? else {
    return Ok(());
};
let generic_calls = provider_calls.to_generic_tool_calls();

// generic_calls[0].meta contains:
// {
//   "reasoning_details": [
//     {"type": "reasoning.text", "text": "Let me think..."}
//   ]
// }

// When you send the history back, octolib puts reasoning_details
// on the message again
```

**Google Studio (Gemini API):**
```rust
// Thought signatures arrive as `extra_content` on each tool call.
// They are stored per-call in meta.extra_content and restored on the
// tool call when sending history back
```
### Metadata Structure

`meta` is a JSON object that can hold any data a provider needs back:

```rust
pub struct GenericToolCall {
    pub meta: Option<serde_json::Map<String, serde_json::Value>>,
}

// Example metadata:
// {
//   "reasoning_details": [...],  // OpenRouter Gemini
//   "extra_content": {...},      // Google Studio (thought signatures)
//   "custom_field": "..."        // Any other provider data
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
            freeform: None,
        },
    ];

    let mut messages = vec![
        Message::user("What's the weather in Tokyo?"),
    ];

    // First request
    let params = ChatCompletionParams::new(&messages, &model, 1000)
        .with_tools(tools.clone());

    let response = provider.chat_completion(params).await?;

    // Did the model call a tool?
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

A slow tool can answer in more than one step: the first result says the call is still running, and the outcome follows in a later message. In the meantime the model can call other tools, reply to the user, or wait. This works through the `wait` tool of Anthropic's Messages API. Octolib supports it for Anthropic only.

### Requirements

- The request goes to Anthropic's own API. If `ANTHROPIC_API_URL` points anywhere else, a request that uses async tools fails before it is sent.
- The model supports it. Ask the provider, which looks it up in Anthropic's Models API (`capabilities.async_tools.supported`) once per process and model:

```rust
if provider.supports_async_tools(&model).await {
    // The model takes async tools on this endpoint.
}
```

Octolib does not guess from the model's name: if the Models API does not confirm the support, the answer is `false`.

### Offering the Wait Tool

Offer the wait tool on every request of the conversation that sends `tools`. Keep offering it on later requests, even after every call has ended:

```rust
use octolib::llm::{ChatCompletionParams, WaitTool};

let params = ChatCompletionParams::new(&messages, &model, 1024)
    .with_tools(tools)
    .with_wait_tool(WaitTool { max_wait_seconds: Some(600) });
```

Octolib adds the wait tool after your own tools in `tools`. `max_wait_seconds` is an integer from 1 to 86400, or `None` for no limit. The API tells the model this value but does not enforce it: your application applies the limit and decides how long to hold a `wait` call.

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

A result without a status is final, as everywhere else: the call ends and accepts no more results. The first result of a call may carry `Completed` or `Failed` even if the request offers no wait tool. A request must offer the wait tool if its messages contain a running result, or a second result for one call (a late result).

Send a late result after Claude's next response: there must be a response between two results of one call. Nothing may follow the final result of a call.

### An Empty Response

Claude can end its turn with an empty response while a call is still running. The call stays open, and your application continues once a result is ready. Octolib returns such a turn as it came, without text or a tool call, and does not send a continuation prompt.

Leave the empty response out of the next request, and put the new result of the call in the last `user` message instead of adding a second message for that call. In any other conversation, octolib still continues an empty turn once: it sends the request again with a continuation prompt, and you pay for both calls.

### Refused Requests

If a request uses async tools (the wait tool or a status) in one of the ways below, octolib refuses it before anything is sent. Anthropic would answer each of them with a 400. The check looks at the messages that really go out. A response that is left out of the request, such as an empty assistant turn, does not count as a response between two results.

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

If the Models API itself fails, your request fails with that error, and the next request asks again. The lookup follows no redirect, so your credential never reaches another host. A request that uses neither the wait tool nor a status is unchanged and triggers no lookup.

### Message Threads

If you use message threads, offer the wait tool from the first request of a thread on; the later requests keep it. If you add it later, `tools` changes, so a new thread starts and the whole conversation is sent again.

### Other Providers

`supports_async_tools` is `false` for every other provider. What happens to `wait_tool` and `tool_result_status` there depends on the protocol. A provider that octolib reaches over Anthropic's Messages format, such as DeepSeek, MiniMax or Moonshot by default, refuses the request with `ProviderError::UnsupportedOperation`. On any other protocol, no wait tool is sent and the status is dropped, so even a `Running` result reaches the model as a final one.

Octolib never sends a status together with `is_error`.

## Provider Support

### Metadata Support Matrix

| Provider | Extra data in `meta` | Kept by octolib |
|----------|--------------|-------------------|
| **OpenRouter + Gemini** | `reasoning_details` | ✅ Yes |
| **Google Studio (Gemini)** | `extra_content` (thought signatures) | ✅ Yes |
| **OpenAI** | None | N/A |
| **Anthropic** | None | N/A |
| **DeepSeek** | None | N/A |
### Provider-Specific Notes

**OpenRouter with Gemini 3:**
- Octolib reads `reasoning_details` from the response, stores it in `GenericToolCall.meta` and puts it back on the message when you send the history
- This prevents the 400 error "Function call is missing a thought_signature"

**Google Studio (Gemini API):**
- Octolib stores the `extra_content` (thought signature) of each tool call in `GenericToolCall.meta` and puts it back on the tool call when you send the history
- This prevents the 400 error "Function call is missing a thought_signature"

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
// meta is included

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
// Works for all providers and keeps meta

// ❌ BAD: Manual provider-specific handling
match provider_name {
    "openrouter" => { /* extract reasoning_details */ }
    "google-vertex" => { /* extract thought_signature */ }
    _ => {}
}
// Repeats what octolib already does, and is easy to get wrong
```

## Troubleshooting

### Gemini 3 "Missing thought_signature" Error

**Error:**
```
400 Bad Request: Function call is missing a thought_signature in functionCall parts
```

**Solution:**
Store the calls with `to_generic_tool_calls()`, which keeps the signature:

```rust
// ✅ Correct
let generic_calls = provider_calls.to_generic_tool_calls();
assistant_msg.tool_calls = Some(serde_json::to_value(&generic_calls)?);

// ❌ Wrong
let tool_calls = provider_calls.to_tool_calls()?;
assistant_msg.tool_calls = Some(serde_json::to_value(&tool_calls)?);
```

### Metadata Not Preserved

**Problem:** `meta` is empty on the next turn

**Solution:** Store `GenericToolCall`, not `ToolCall`:

```rust
// Read the tool calls from the response; None means the model called no tool
let Some(provider_calls) = ProviderToolCalls::extract_from_exchange(&response.exchange)? else {
    return Ok(());
};

// Convert to the type for storing (keeps meta)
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
