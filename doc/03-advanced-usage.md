# Octolib: Advanced Usage

## Tool Calling

### Basic Tool Definition

```rust
let tools = vec![FunctionDefinition {
    name: "get_weather".to_string(),
    description: "Get current weather for a location".to_string(),
    parameters: serde_json::json!({
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "City name"
            }
        },
        "required": ["location"]
    }),
    cache_control: None,
    freeform: None,
}];

let params = params.with_tools(tools);
```

### Handling Tool Calls

```rust
let response = provider.chat_completion(params).await?;

if let Some(tool_calls) = response.tool_calls {
    for tool_call in tool_calls {
        match tool_call.name.as_str() {
            "get_weather" => {
                let location = tool_call.arguments["location"].as_str().unwrap();
                let weather_result = fetch_weather(location);

                // Prepare tool result
                let tool_result = Message::tool(
                    &weather_result,
                    &tool_call.id,
                    "get_weather"
                );
            }
            _ => {}
        }
    }
}
```

### Tool Call Format Conversion

Octolib has two types for tool calls:

- **`ToolCall`**: what your code reads to run the tool (ID, name, arguments)
- **`GenericToolCall`**: what you store in the conversation history; it also carries data the provider wants back

```rust
use octolib::{ProviderToolCalls, GenericToolCall};

// Read the tool calls from the response; None means the model called no tool
let Some(provider_calls) = ProviderToolCalls::extract_from_exchange(&response.exchange)? else {
    return Ok(());
};

// Convert to runtime format for execution
let tool_calls = provider_calls.to_tool_calls()?;
for tool_call in tool_calls {
    // Execute tool...
}

// Convert to storage format for conversation history
let generic_calls = provider_calls.to_generic_tool_calls();
// Store in messages for multi-turn conversations
```

**Which one do I use?** Run tools from `ToolCall`. Store `GenericToolCall`: if you store `ToolCall` instead, data such as Gemini thought signatures is lost and the next request can fail.

### Provider-Specific Metadata

Some providers send extra data with a tool call and expect it back on the next request, for example the thought signatures of Gemini 3. Octolib keeps it in the `meta` field:

```rust
// GenericToolCall structure
pub struct GenericToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
    pub meta: Option<serde_json::Map<String, serde_json::Value>>, // Provider metadata
}

// You do not have to read or change meta yourself.
// OpenRouter with Gemini 3: holds reasoning_details
// google-studio (Gemini API): holds the extra_content thought signatures
```

**Supported metadata:**
- **OpenRouter + Gemini**: `reasoning_details` array (thought signatures)
- **Google Studio (Gemini)**: `extra_content` per tool call (thought signatures)
- **Other providers**: `meta` is a JSON object, so it can hold any data a provider needs back

## Vision Support

### Image Attachment

```rust
let image = ImageAttachment {
    data: ImageData::Base64(base64_image),
    media_type: "image/png".to_string(),
    source_type: SourceType::File(PathBuf::from("/path/to/image.png")),
    dimensions: Some((800, 600)),
    size_bytes: Some(1024),
};

let message = Message::user("Describe this image")
    .with_images(vec![image]);
```

## Error Handling

### Comprehensive Error Management

`chat_completion` returns an `anyhow::Error`. To react to a specific failure, downcast it to octolib's own error types. OpenAI, ChatGPT, Anthropic, Amazon, Cloudflare, Google and Meta have more than one way to sign in or need extra setup, so they report a missing key as a plain message and not as `ProviderError::ApiKeyNotFound`:

```rust
use octolib::llm::retry::RetryableStatusError;
use octolib::ProviderError;

match provider.chat_completion(params).await {
    Ok(response) => {
        println!("Response: {}", response.content);

        // Token usage tracking
        if let Some(usage) = response.exchange.usage {
            println!("Input Tokens: {}", usage.input_tokens);
            println!("Cache Read Tokens: {}", usage.cache_read_tokens);
            println!("Cache Write Tokens: {}", usage.cache_write_tokens);
            println!("Output Tokens: {}", usage.output_tokens);
            println!("Reasoning Tokens: {}", usage.reasoning_tokens);
            println!("Total Cost: ${}", usage.cost.unwrap_or(0.0));
        }
    },
    Err(e) => {
        if let Some(status) = e.downcast_ref::<RetryableStatusError>() {
            // 429 or 5xx, still failing after all retries
            eprintln!("Provider answered HTTP {}, try again later", status.status);
        } else if let Some(ProviderError::ApiKeyNotFound { provider, env_var }) = e.downcast_ref() {
            eprintln!("API key missing for {}: set {}", provider, env_var);
        } else {
            eprintln!("Request failed: {}", e);
        }
    }
}
```

## Retry and Timeout Management

### Configurable Retry Strategy

Octolib retries HTTP 429 and 5xx responses and connection failures. Each wait is twice as long as the one before. If a 429 or 503 response carries `Retry-After` in seconds, octolib waits at least that long. A single wait never exceeds 5 minutes.

```rust
let params = ChatCompletionParams::new(&messages, &model, 1000)
    .with_max_retries(5)  // Retries after the first attempt
    .with_retry_timeout(Duration::from_secs(2)); // First wait; doubles with every retry

// Optional cancellation
let (tx, rx) = tokio::sync::watch::channel(false);
let params = params.with_cancellation_token(rx);

// Cancel operation if needed
tx.send(true)?;
```

## Caching

### Cache Configuration

Mark a tool definition as cacheable, so Anthropic can reuse it instead of billing it in full on every request. Anthropic accepts a lifetime of 5 minutes or 1 hour:

```rust
let cache_config = CacheConfig::new(
    CacheTTL::short(),      // 5 minutes; CacheTTL::long() is 1 hour
    CacheType::Ephemeral    // Temporary cache
);

// Provider-specific cache control
let function_def = FunctionDefinition {
    name: "cached_function".to_string(),
    description: "A function with caching".to_string(),
    parameters: serde_json::json!({}),
    cache_control: Some(cache_config.to_json()),
    freeform: None,
};
```

A cached message can ask for a longer lifetime too. Use it for text that stays the same for a long time, such as the system prompt, because a long write costs more than a normal one:

```rust
let mut system = Message::system("Stable instructions").with_cache_marker();
system.cache_ttl = Some("1h".to_string());
```

Anthropic, Claude models on OpenRouter, and Qwen4 and Kimi K3 on Alibaba keep it for 1 hour. OpenAI keeps it for 12 hours from GPT-5.6 on, because it offers only 30 minutes or 12 hours. OctoHub passes the setting on to the provider it calls. Other providers ignore it.

## Provider Selection

### Dynamic Provider Handling

```rust
// Get provider based on model
let (provider, model) = ProviderFactory::get_provider_for_model("anthropic:claude-sonnet-5-5")?;

// Check provider capabilities
if provider.supports_vision(&model) {
    // Use vision-enabled features
}

if provider.supports_caching(&model) {
    // Enable caching strategies
}
```

## Performance Considerations

- Run independent requests at the same time with `tokio::join!` or `futures::future::join_all`
- Set `with_request_timeout` so that one slow request cannot hold up your application
- Watch `usage` in the responses to see where tokens and money go

## Security Best Practices

- Keep API keys in environment variables
- Handle the `Err` case of every call
- Check tool arguments before you act on them: they come from the model
- Keep octolib up to date

## Debugging and Logging

Each response carries the request that was sent and the raw answer:

```rust
let response = provider.chat_completion(params).await?;
println!("Request: {}", response.exchange.request);
println!("Response: {}", response.exchange.response);
```

## Contribution

Missing something here? [Open an issue](https://github.com/Muvon/octolib/issues).
