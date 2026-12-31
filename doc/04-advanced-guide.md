# Octolib: Advanced AI Provider Library

## 🌐 Supported Providers

This table sums up the main providers. The [support matrix in the README](../README.md#-provider-support-matrix) covers all of them, column by column.

| Provider | Status | Capabilities |
|----------|--------|--------------|
| OpenAI | ✅ Full Support | Chat, Vision, Tools, Structured Output, Caching |
| Anthropic | ✅ Full Support | Claude Models, Vision, Tools, Structured Output (JSON Schema), Caching |
| OpenRouter | ✅ Full Support | Multi-Provider Proxy, Vision, Caching, Structured Output |
| Groq | ✅ Full Support | Fast Inference, Tools, Structured Output, Caching |
| BytePlus | ✅ Full Support | Seed Models, Tools, Structured Output, Caching |
| Alibaba Model Studio | ✅ Full Support | Qwen Models + Resold DeepSeek/GLM, Vision, Video, Tools, Structured Output, Thinking, Caching |
| DeepSeek | ✅ Full Support | Open-Source AI Models, Vision (except V4 Pro), Tools, Structured Output, Caching |
| Moonshot AI (Kimi) | ✅ Full Support | Kimi K2.6, K2.7 and K3 Series, Vision, Tools, Structured Output, Caching, Thinking |
| MiniMax | ✅ Full Support | Anthropic-Compatible API, Vision, Tools, Caching, Thinking |
| Z.ai | ✅ Full Support | GLM Models, Tools, Caching, Structured Output |
| NVIDIA NIM | ✅ Full Support | 100+ Hosted Models, Tools, Structured Output, Reference Pricing |
| Together AI | ✅ Full Support | Multi-Provider Proxy, Vision, Tools, Structured Output |
| Cerebras | ✅ Full Support | Fast Inference, Tools, Structured Output |
| Isoquant | ✅ Supported | Models Read From Its Catalog, Anthropic Messages or OpenAI Chat Completions, Vision, Tools, Structured Output, Caching, Zero Data Retention on Inference |
| Reflection AI | ✅ Supported | Beam Reasoning Model, Tools, Structured Output, Caching |
| OctoHub | ✅ Supported | Proxy Server for Other Providers |
| Google Vertex AI | ✅ Supported | Enterprise AI Integration |
| Google AI Studio | ✅ Supported | Gemini API, API-Key Auth |
| Amazon Bedrock | ✅ Supported | Cloud AI Services |
| Cloudflare Workers AI | ✅ Supported | Edge AI Compute |
| Local LLM | ✅ Supported | Ollama, LM Studio, LocalAI, Jan, vLLM |
| WebWright | ✅ Supported | OpenAI-Compatible Chat, Vision, Tools, Caching |
| CLI Proxy | ✅ Supported | Codex, Claude, Gemini, Cursor |

## 🚀 Key Features

- **🔌 Multi-Provider Support**: the same calls work with every provider
- **🛡️ Robust Error Handling**: errors tell you which provider failed and why
- **🔍 Intelligent Model Selection**: the `provider:model` string picks the provider, and an unknown model is rejected before a request when the provider has a fixed model list
- **🧰 Tool Calling**: one format for tools and tool calls
- **🖼️ Vision Support**: attach images to messages
- **⏱️ Retry & Timeout Management**: set retries, backoff and timeouts for each request
- **📊 Token & Cost Tracking**: token counts and USD cost in the response
- **🔒 Secure Configuration**: API keys stay in environment variables

## 📦 Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
octolib = "<version>"
```

## 🚀 Quick Start

```rust
use octolib::{ProviderFactory, ChatCompletionParams, Message};

async fn example() -> anyhow::Result<()> {
    // Parse model and get provider
    let (provider, model) = ProviderFactory::get_provider_for_model("openai:gpt-4o")?;

    // Create messages
    let messages = vec![
        Message::user("Hello, how are you?"),
    ];

    // Create completion parameters
    let params = ChatCompletionParams::new(&messages, &model, 1000);

    // Get completion (requires OPENAI_API_KEY environment variable)
    let response = provider.chat_completion(params).await?;
    println!("Response: {}", response.content);

    Ok(())
}
```

## 🔑 Environment Variables

### API Keys

Set the key of each provider you use. Providers missing from this list are in the endpoint table below, with their key variable:

- `OPENAI_API_KEY`: OpenAI API key
- `ANTHROPIC_API_KEY`: Anthropic API key
- `OPENROUTER_API_KEY`: OpenRouter API key
- `GROQ_API_KEY`: Groq API key
- `BYTEPLUS_API_KEY`: BytePlus API key
- `ALIBABA_API_KEY`: Alibaba Cloud Model Studio (DashScope) API key
- `ALIBABA_WORKSPACE_ID` (optional): your Model Studio workspace. When it is set and `ALIBABA_API_URL` is not, requests go to the Singapore pay-as-you-go Messages endpoint
- `NVIDIA_API_KEY`: NVIDIA NIM API key
- `CLOUDFLARE_API_KEY` and `CLOUDFLARE_ACCOUNT_ID`: Cloudflare API key and account ID
- `TOGETHER_API_KEY`: Together AI API key
- `OCTOHUB_API_KEY`: OctoHub API key (optional if the server runs without authentication)
- `GOOGLE_VERTEX_CREDENTIAL_FILE` (or `GOOGLE_APPLICATION_CREDENTIALS`): Google Vertex AI credentials
- `GOOGLE_VERTEX_PROJECT_ID`, `GOOGLE_VERTEX_LOCATION` (optional): use another Vertex project or location (default location: `us-central1`)
- `GOOGLE_STUDIO_API_KEY`: Google AI Studio (Gemini API) key
- `WEBWRIGHT_API_KEY`: WebWright API key
- `AWS_BEARER_TOKEN_BEDROCK`: Amazon Bedrock API key. A regular AWS access key does not work here
- `AWS_BEDROCK_REGION` (optional): Bedrock region (default: `us-east-1`)

### Custom API Endpoints (Optional)

To send requests through a proxy or to another endpoint, set the provider's URL variable. Without it, octolib uses the default URL below. `chatgpt` and `cli` have no URL variable.

| Provider | API Key Env | API URL Env | Default URL |
|----------|-------------|-------------|-------------|
| OpenAI | `OPENAI_API_KEY` | `OPENAI_API_URL` | `https://api.openai.com/v1/responses` |
| Anthropic | `ANTHROPIC_API_KEY` | `ANTHROPIC_API_URL` | `https://api.anthropic.com/v1/messages` |
| OpenRouter | `OPENROUTER_API_KEY` | `OPENROUTER_API_URL` | `https://openrouter.ai/api/v1/chat/completions` |
| Groq | `GROQ_API_KEY` | `GROQ_API_URL` | `https://api.groq.com/openai/v1/chat/completions` |
| BytePlus | `BYTEPLUS_API_KEY` | `BYTEPLUS_API_URL` | `https://ark.ap-southeast.bytepluses.com/api/v3/chat/completions` |
| Alibaba Model Studio | `ALIBABA_API_KEY` | `ALIBABA_API_URL`, `ALIBABA_WORKSPACE_ID` | Chat Completions (`https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions`) by default. With `ALIBABA_WORKSPACE_ID` set and no URL, Messages on the Singapore pay-as-you-go base (`https://{WorkspaceId}.ap-southeast-1.maas.aliyuncs.com/apps/anthropic/v1/messages`); Token/Coding Plan accounts set their own full Messages base in `ALIBABA_API_URL` |
| DeepSeek | `DEEPSEEK_API_KEY` | `DEEPSEEK_API_URL` | `https://api.deepseek.com/anthropic/v1/messages` |
| MiniMax | `MINIMAX_API_KEY` | `MINIMAX_API_URL` | `https://api.minimax.io/anthropic/v1/messages` |
| Moonshot | `MOONSHOT_API_KEY` | `MOONSHOT_API_URL` | Messages (`https://api.moonshot.ai/anthropic/v1/messages`); Chat Completions (`https://api.moonshot.ai/v1/chat/completions`) with `MOONSHOT_API_MODE=openai` |
| Z.ai | `ZAI_API_KEY` | `ZAI_API_URL` | Messages (`https://api.z.ai/api/anthropic/v1/messages`) for a model that takes no images; Chat Completions (`https://api.z.ai/api/paas/v4/chat/completions`) for a vision model, for the whole conversation |
| Isoquant | `ISOQUANT_API_KEY` | `ISOQUANT_API_URL` | Messages (`https://api.isoquant.ai/v1/messages`); Chat Completions (`https://api.isoquant.ai/v1/chat/completions`) with `ISOQUANT_API_MODE=openai` |
| Xiaomi MiMo | `XIAOMI_API_KEY` | `XIAOMI_API_URL`, `XIAOMI_API_MODE` | Chat Completions (`https://api.xiaomimimo.com/v1/chat/completions`); Messages (`https://api.xiaomimimo.com/anthropic/v1/messages`) with `XIAOMI_API_MODE=anthropic` |
| NVIDIA NIM | `NVIDIA_API_KEY` | `NVIDIA_API_URL` | `https://integrate.api.nvidia.com/v1/chat/completions` |
| Together AI | `TOGETHER_API_KEY` | `TOGETHER_API_URL` | `https://api.together.xyz/v1/chat/completions` |
| Cerebras | `CEREBRAS_API_KEY` | `CEREBRAS_API_URL` | `https://api.cerebras.ai/v1/chat/completions` |
| OctoHub | `OCTOHUB_API_KEY` (optional) | `OCTOHUB_API_URL` | `https://hub.octomind.run` |
| Google Studio | `GOOGLE_STUDIO_API_KEY` | `GOOGLE_STUDIO_API_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions` |
| Google Vertex | `GOOGLE_VERTEX_CREDENTIAL_FILE` (service account) | `GOOGLE_VERTEX_API_URL` | Derived from `GOOGLE_VERTEX_PROJECT_ID`/`GOOGLE_VERTEX_LOCATION` |
| WebWright | `WEBWRIGHT_API_KEY` | `WEBWRIGHT_API_URL` | `https://webwright.ai/v1/chat/completions` |
| Tinker | `TINKER_API_KEY` | `TINKER_API_URL`, `TINKER_API_MODE` | Messages (`https://tinker.thinkingmachines.dev/services/tinker-prod/anthropic/api/v1/messages`); Chat Completions (`https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions`) with `TINKER_API_MODE=openai` |
| Ollama | `OLLAMA_API_KEY` (needed for the cloud) | `OLLAMA_API_URL` | `https://ollama.com/v1/chat/completions` |
| xAI | `XAI_API_KEY` | `XAI_API_URL` | `https://api.x.ai/v1/responses` |
| Fireworks | `FIREWORKS_API_KEY` | `FIREWORKS_API_URL` | `https://api.fireworks.ai/inference/v1/chat/completions` |
| Featherless | `FEATHERLESS_API_KEY` | `FEATHERLESS_API_URL` | `https://api.featherless.ai/v1/chat/completions` |
| Hetzner | `HETZNER_API_KEY` | `HETZNER_API_URL` | `https://inference.hetzner.com/api/v1/chat/completions` |
| Meta | `META_API_KEY` or `MODEL_API_KEY` | `META_API_URL` | `https://api.meta.ai/v1/chat/completions` |
| Reflection AI | `REFLECTION_API_KEY` | `REFLECTION_API_URL` | `https://api.reflection.ai/openai/v1/chat/completions` |
| OpenCode Zen | `OPENCODE_API_KEY` | `OPENCODE_ZEN_API_URL` | `https://opencode.ai/zen/v1/chat/completions` |
| OpenCode Go | `OPENCODE_API_KEY` | `OPENCODE_GO_API_URL` | `https://opencode.ai/zen/go/v1/chat/completions` |
| Inception (deprecated, removed on December 28, 2026) | `INCEPTION_API_KEY` | `INCEPTION_API_URL` | `https://api.inceptionlabs.ai/v1/chat/completions` |
| Amazon Bedrock | `AWS_BEARER_TOKEN_BEDROCK` | `AWS_BEDROCK_API_URL` | `https://bedrock-runtime.{region}.amazonaws.com/openai/v1/chat/completions` |
| Cloudflare Workers AI | `CLOUDFLARE_API_KEY` | `CLOUDFLARE_API_URL` | `https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions` |
| Local | `LOCAL_API_KEY` (optional) | `LOCAL_API_URL` | `http://localhost:11434/v1/chat/completions` (Ollama) |

#### Messages or Chat Completions

DeepSeek, MiniMax, Moonshot, Alibaba, Z.ai, Isoquant, Xiaomi and Tinker offer two protocols: OpenAI Chat Completions and Anthropic Messages. So do some local servers. To choose one, set `DEEPSEEK_API_MODE`, `MINIMAX_API_MODE`, `MOONSHOT_API_MODE`, `ALIBABA_API_MODE`, `ZAI_API_MODE`, `ISOQUANT_API_MODE`, `XIAOMI_API_MODE`, `TINKER_API_MODE` or `LOCAL_API_MODE` to `anthropic` or `openai`. Octolib refuses any other value before it sends a request.

How the protocol and the endpoint are chosen:

- The mode names the protocol only. Octolib sends your URL exactly as you set it, except for a Xiaomi base URL (see Xiaomi below).
- Without a mode, the end of the URL's path decides: `/messages` means Messages, `/chat/completions` means Chat Completions. For a URL that ends in neither, MiniMax uses Messages, and DeepSeek, Z.ai, Moonshot, Alibaba, Isoquant, Xiaomi, Tinker and local servers use Chat Completions.
- Without a URL, DeepSeek, MiniMax, Moonshot, Isoquant and Tinker use their Messages endpoint. Isoquant switches to Chat Completions for a model that its catalog serves only there. Z.ai uses Messages for a model that takes no images and Chat Completions for a vision model. Local servers use Ollama's Chat Completions endpoint. If you set only `LOCAL_API_MODE=anthropic`, requests go to Ollama's Messages endpoint, `http://localhost:11434/v1/messages`.
- `LOCAL_ANTHROPIC_MODELS` (comma-separated model IDs) makes those local models speak Messages, whatever the mode or the URL says.

What to know about each provider:

- **Tinker** — On Messages, the key goes in the `x-api-key` header. Images work there only, for Inkling models, as inline base64 (also inside a tool result). Octolib refuses images for other models and images given as a URL before it sends the request; Tinker's Chat Completions documentation mentions no image input. Reasoning effort goes under `output_config.effort` for the model families that were tested. Inkling takes every level, and asking for no reasoning switches its thinking off. gpt-oss takes only `low`, `medium` and `high`, and its thinking cannot be switched off. For other models octolib sends no effort on Messages, because the endpoint answers 400 when a model does not support it; use `TINKER_API_MODE=openai` to set an effort for them. Tinker reports an uncached prompt as `cache_creation_input_tokens` with `input_tokens` at 0, and bills both at the input rate. In tests on both endpoints an unused prompt cache lasted at least an hour, so `cache_lifetime` reports one hour.
- **Z.ai** — The model decides the endpoint, not the single request. A vision model uses Chat Completions for the whole conversation, including the text-only turns before the first image and a shortened history that no longer contains the image. This way the endpoint, the prompt cache and the signed thinking block do not change halfway. The Messages endpoint takes no images on any model, and the Chat Completions endpoint takes no video. `supports_video()` returns `false` for every Z.ai model, and a request with a video fails instead of losing the video.
- **Moonshot and Alibaba** — On Messages, send images as inline base64. Octolib refuses an image given as a URL there: Moonshot's endpoint answered `400 unsupported image url` on 2026-11-26, and Alibaba's Token Plan route has not been proven to accept one. Alibaba rejects images whose height or width is 10px or less (`InvalidParameter`, measured with `qwen3.8-max`). Its Token Plan catalogue has no `-vl` model, so to send an image there you need a model that the plan includes. Messages has no video block, so a request with a video is refused. To send video, use Chat Completions, which carries `video_url`: set `MOONSHOT_API_MODE=openai` or `ALIBABA_API_MODE=openai`. The capability methods follow the protocol in use: `enforces_response_schema` and `supports_video` return true only on Chat Completions. On Messages, octolib sends a schema as a forced tool call. API references: `https://platform.kimi.ai/docs/api/messages` (Moonshot), `https://www.alibabacloud.com/help/en/model-studio/anthropic-api-messages` (Alibaba).
- **Alibaba caching** — Octolib puts a `cache_control` marker on every cached block, on both protocols. Qwen, Kimi K3 and Macaron models then use Model Studio's explicit cache instead of the implicit one, and the cache lives 5 minutes from its last hit. On most Qwen models a write costs 125% of the input price and a hit 10%; octolib carries the published rates of the models that differ. Qwen4, `kimi-k3.1-pro` and `kimi-k3` keep a message for one hour if you set its `cache_ttl` to `"1h"`, and that write costs 200%. The last cached message decides for everything the request saves: a one-hour system prompt followed by a 5-minute message is saved for 5 minutes ([context cache](https://www.alibabacloud.com/help/en/model-studio/context-cache), [one-hour cache](https://www.alibabacloud.com/help/en/model-studio/explicit-cache-qwen4)). GLM and DeepSeek ignore the marker and keep the implicit cache.
- **Isoquant** — The key goes in `x-api-key` on Messages and in `Authorization: Bearer` on Chat Completions. Octolib sends `Isoquant-ZDR: required` (zero data retention) with every inference request on both protocols, and drops your own copies of these headers. It reads the public catalog (`GET /v1/models`, model metadata only) without the key and without that header. The catalog address is derived from the path of your completion URL only, so a query string on that URL, even one with a credential, never reaches the catalog. The completion URL itself is sent exactly as you set it. On Messages, send images as inline base64; octolib refuses an image given as a URL, because Isoquant does not document that form. Reasoning effort goes under `output_config.effort` with the levels the catalog lists for the model. `enforces_response_schema`, `supports_caching` and `cache_lifetime` were tested on both protocols and report the same on both. `supports_required_tool_choice` can be true on Chat Completions only, because Messages has no required tool choice here. On Messages, a model that is not in the catalog reports no capabilities, only its context window and price.
- **Xiaomi** — Chat Completions is the default because only that protocol holds the model to a `json_schema` while it generates. `enforces_response_schema` is true only there; on Messages, octolib sends a schema as a forced tool call. `XIAOMI_API_MODE=anthropic` uses Messages on `https://api.xiaomimimo.com/anthropic/v1/messages`. Xiaomi's guides give a base URL instead of a full endpoint. If `XIAOMI_API_URL` ends in `/v1` or `/anthropic`, octolib treats it as such a base and adds the endpoint of the protocol in use: `https://token-plan-sgp.xiaomimimo.com/anthropic` sends to `/anthropic/v1/messages`, and the same host's `/v1` to `/v1/chat/completions`. A full endpoint or any other URL is sent as written. On Messages, the key goes in `Authorization: Bearer`, and images (URL or base64) and video are accepted. Xiaomi documents no response format, no cache lifetime and no `cache_control` for Messages. So octolib does not send your cache breakpoints there and `cache_lifetime` is `None`, but `cache_read_input_tokens` is still reported.
- **Cache counters** — Both protocols report cache tokens (`cache_creation_input_tokens`, `cache_read_input_tokens`, and the 5m/1h split on Moonshot's SSE). A short prompt is not cached, so its counters stay at 0: a 92-token `kimi-k3` prompt repeated immediately still read `cache_read_input_tokens: 0`, because it is shorter than what Moonshot caches. `TokenUsage` contains only what the endpoint reports.
- **Alibaba endpoint** — Octolib checks these in order: `ALIBABA_API_URL` (used exactly as written), `ALIBABA_API_MODE`, `ALIBABA_WORKSPACE_ID`. If none is set, it uses the Chat Completions default. A workspace ID selects the pay-as-you-go Messages address from the table above. It must be a single DNS label (lowercase letters, digits, hyphens, 1-63 characters), so it cannot add a domain, path or port to the address. Token Plan and Coding Plan addresses differ per plan and cannot be worked out from a workspace, so with such a plan you set the full Messages URL. `ALIBABA_API_MODE=anthropic` without a URL or a workspace is refused before a request is sent. The old generic `dashscope-intl` path `/api/v2/apps/claude-code-proxy` is not used by default.

Example usage with custom endpoints:

```bash
# Use OpenAI with custom proxy
export OPENAI_API_URL="https://custom-proxy.example.com/v1/responses"

# Use Anthropic with enterprise endpoint
export ANTHROPIC_API_URL="https://enterprise.anthropic.com/v1/messages"
```

### OAuth Authentication (Optional)

For ChatGPT subscriptions and Anthropic OAuth:

**OpenAI OAuth** (ChatGPT Plus/Pro/Team/Enterprise):
- `OPENAI_OAUTH_ACCESS_TOKEN`: OAuth access token
- `OPENAI_OAUTH_ACCOUNT_ID`: ChatGPT account ID
- Set both, and octolib uses OAuth instead of the API key. With only the access token set, requests fail, even if `OPENAI_API_KEY` is set

**Anthropic OAuth**:
- `ANTHROPIC_OAUTH_ACCESS_TOKEN`: OAuth bearer token
- If it is set, octolib uses OAuth; otherwise it uses the API key

**Note**: Octolib only reads the tokens and sends them with the request. Your application must take care of:
- OAuth flow (authorization, token exchange)
- Token refresh (OpenAI tokens expire ~8 days)
- Token storage and security

See `examples/openai_oauth.rs` and `examples/anthropic_oauth.rs` for usage examples.

## 🛠️ Advanced Features

### Provider Selection

```rust
// Get provider dynamically
let (provider, model) = ProviderFactory::get_provider_for_model("anthropic:claude-sonnet-5-5")?;
```

### Tool Calling

```rust
let tools = vec![FunctionDefinition {
    name: "get_weather".to_string(),
    description: "Get current weather for a location".to_string(),
    parameters: serde_json::json!({
        "type": "object",
        "properties": {
            "location": {"type": "string", "description": "City name"}
        }
    }),
    cache_control: None,
    freeform: None,
}];

let params = params.with_tools(tools);
```

### Error Handling

Most providers with a single API key report a missing key as `ProviderError::ApiKeyNotFound`. The [error handling section of the advanced usage page](03-advanced-usage.md#error-handling) also covers HTTP errors:

```rust
match provider.chat_completion(params).await {
    Ok(response) => println!("Response: {}", response.content),
    Err(e) => match e.downcast_ref::<ProviderError>() {
        Some(ProviderError::ApiKeyNotFound { provider, env_var }) => {
            println!("Set {} to use {}", env_var, provider);
        }
        _ => println!("Request failed: {}", e),
    },
}
```

## 📋 Structured Output

Get the answer as JSON, with or without a schema, and deserialize it into your own type:

```rust
use octolib::{ProviderFactory, ChatCompletionParams, Message, StructuredOutputRequest};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug)]
struct PersonInfo {
    name: String,
    age: u32,
    occupation: String,
    skills: Vec<String>,
}

async fn structured_output_example() -> anyhow::Result<()> {
    let (provider, model) = ProviderFactory::get_provider_for_model("openai:gpt-4o")?;

    // Check if provider supports structured output
    if !provider.supports_structured_output(&model) {
        println!("Provider {} does not support structured output", provider.name());
        return Ok(());
    }

    let messages = vec![
        Message::system("You are a helpful assistant that responds with valid JSON."),
        Message::user("Tell me about a fictional software engineer. Respond with JSON containing name, age, occupation, and skills array."),
    ];

    // Basic JSON output
    let structured_request = StructuredOutputRequest::json();
    let params = ChatCompletionParams::new(&messages, &model, 1000)
        .with_structured_output(structured_request);

    let response = provider.chat_completion(params).await?;

    if let Some(structured) = response.structured_output {
        let person: PersonInfo = serde_json::from_value(structured)?;
        println!("Parsed person: {:?}", person);
    }

    // JSON Schema with strict validation
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer", "minimum": 18, "maximum": 100},
            "occupation": {"type": "string"},
            "skills": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1
            }
        },
        "required": ["name", "age", "occupation", "skills"],
        "additionalProperties": false
    });

    let structured_request = StructuredOutputRequest::json_schema(schema)
        .with_strict_mode();

    let params = ChatCompletionParams::new(&messages, &model, 1000)
        .with_structured_output(structured_request);

    let response = provider.chat_completion(params).await?;

    if let Some(structured) = response.structured_output {
        match serde_json::from_value::<PersonInfo>(structured) {
            Ok(person) => println!("✅ Schema-validated person: {:?}", person),
            Err(e) => println!("❌ Schema validation failed: {}", e),
        }
    }

    Ok(())
}
```

### Provider Support for Structured Output

| Provider | JSON Mode | JSON Schema | Strict Mode |
|----------|-----------|-------------|-------------|
| OpenAI | ✅ Yes | ✅ Yes | ✅ Yes |
| xAI | ✅ Yes | ✅ Yes | ✅ Yes |
| OpenRouter | Per-model | Per-model | Per-model |
| Anthropic | ❌ No | ✅ Claude 4.5 and newer | ✅ Claude 4.5 and newer |
| Google Vertex AI / AI Studio | ✅ Yes | ✅ Yes | ✅ Yes |
| Fireworks, Hetzner, Meta, Reflection AI | ✅ Yes | ✅ Yes | ✅ Yes |
| Groq | ✅ Yes | Select models | Select models |
| BytePlus | ✅ Yes | Select models | Select models |
| Cerebras | ✅ Yes | ✅ Except inkling-2-small | ✅ Except inkling-2-small |
| Alibaba Model Studio | ✅ Yes | Select Qwen models* | Select Qwen models* |
| Xiaomi MiMo | ✅ Yes | ✅ Yes* | ✅ Yes* |
| Together AI | Per-model | Per-model | Per-model |
| NVIDIA NIM, Featherless, Inception | ✅ Yes | Tool call** | ❌ No |
| DeepSeek | ✅ Yes | Tool call** | ❌ No |
| Moonshot AI (Kimi) | ✅ Yes | Kimi K3.1 Pro and K3.2 Flash*, others tool call** | Kimi K3.1 Pro and K3.2 Flash* |
| Z.ai | ✅ Yes | Tool call** | ❌ No |
| MiniMax | Tool call*** | Tool call*** | ❌ No |
| Amazon Bedrock, Cloudflare, Isoquant, Local, Ollama, OctoHub, OpenCode | Per-model | Per-model | Per-model |
| Others | ❌ No | ❌ No | ❌ No |

"JSON Schema: Yes" means the provider holds the model to your schema while it generates. `provider.enforces_response_schema(&model)` gives the answer for one model.

*On Chat Completions only. On Messages, octolib uses a tool call instead.

**The provider does not enforce schemas. Octolib sends the schema as a tool the model has to call, checks the arguments against the schema, and returns an error if they do not match. On Chat Completions, three providers work differently, and `chat_completion` does not check the answer: DeepSeek and Z.ai (which uses this protocol for its vision models) get JSON mode, and Kimi models other than K3.1 Pro and K3.2 Flash get the schema as `response_format`. To have the answer checked there too, call `chat_completion_enforced` instead.

Alibaba rejects JSON mode unless the prompt contains the word "json", so octolib adds a short instruction with that word to your request.

***MiniMax ignores `response_format`, so `supports_structured_output` returns `false`. A request for structured output still works as a tool call.

## 📊 Token Usage & Tracking

```rust
let response = provider.chat_completion(params).await?;
if let Some(usage) = response.exchange.usage {
    println!("Input Tokens: {}", usage.input_tokens);
    println!("Cache Read Tokens: {}", usage.cache_read_tokens);
    println!("Cache Write Tokens: {}", usage.cache_write_tokens);
    println!("Output Tokens: {}", usage.output_tokens);
    println!("Reasoning Tokens: {}", usage.reasoning_tokens);
    println!("Total Cost: ${}", usage.cost.unwrap_or(0.0));
}
```

## 🔒 Security & Privacy

- API keys come from environment variables, or from `with_api_key` for a single request
- Octolib never prints; it writes diagnostics to `tracing` only
- Prompts go to the provider you choose. To keep them on your machine, use `local:` or point `OLLAMA_API_URL` at your own server

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch
3. Commit your changes
4. Push to the branch
5. Create a new Pull Request

## 📄 License

Apache License 2.0 - See [LICENSE](../LICENSE) for details.

---

**Built with ❤️ by the Muvon team in Hong Kong**
