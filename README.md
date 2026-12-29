# Octolib

> One `provider:model` string for every AI provider you call from Rust, with token counts and USD cost on the response.

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Crates.io](https://img.shields.io/crates/v/octolib.svg)](https://crates.io/crates/octolib)
[![Documentation](https://docs.rs/octolib/badge.svg)](https://docs.rs/octolib)
[![Coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmuvon%2Foctolib%2Fbadges%2Fcoverage.json&style=flat-square)](https://github.com/muvon/octolib/actions/workflows/ci.yml)
## Overview

Octolib is a Rust library for calling AI providers. You name the provider and the model in one string, such as `openai:gpt-4o`, `anthropic:claude-opus-5-5` or `ollama:llama3.2`, and `ProviderFactory` returns a provider that implements the `AiProvider` trait. To switch models you change the string: the same `chat_completion` call reaches OpenAI's Responses API, Anthropic's Messages API, an OpenAI-compatible proxy or a model server on your own machine.

Prices and model capabilities ship inside the crate, so each response reports its tokens (input, output, cache reads and writes, reasoning) and its USD cost with nothing to configure. The cost is `None` when neither the provider nor the crate has a price for the model. Errors come back as `Result`, and library code does not panic or print. API keys come from environment variables; [`with_api_key`](#-privacy--security) sets a different key for a single request.

**Contents:** [Features](#-key-features) · [Installation](#-quick-installation) · [Quick Start](#-quick-start) · [Media](#media-generation) · [Evaluation](#evaluation) · [Structured Output](#-structured-output) · [CLI Provider](#-cli-provider-proxy-mode) · [Tool Calling](#-tool-calling) · [Embeddings](#-embedding-generation) · [Reranking](#-document-reranking) · [OAuth](#-oauth-authentication) · [Provider Matrix](#-provider-support-matrix) · [Thinking](#-thinkingreasoning-support) · [Docs](#-complete-documentation) · [Security](#-privacy--security) · [Support](#-support--community) · [License](#-license)

## ✨ Key Features

- **🔌 One interface for every provider** — OpenAI, ChatGPT subscriptions, Anthropic, xAI, OpenRouter, Google Vertex & Studio, Amazon Bedrock, DeepSeek, Moonshot (Kimi), MiniMax, Z.ai, BytePlus, Alibaba Model Studio, Groq, Cerebras, NVIDIA NIM, Together, Featherless, Fireworks, Hetzner, Inception Labs (deprecated, removed on December 28, 2026), Isoquant, Meta, Reflection AI, Tinker, Xiaomi MiMo, OpenCode Zen/Go, OctoHub, Cloudflare Workers AI, Ollama, WebWright, Local, and CLI proxies (Codex, Claude, Gemini, Cursor)
- **💰 Cost tracking with zero config** — per-model prices ship in the crate, so a response carries its input, output, cache and reasoning tokens and what they cost in USD
- **🧰 Tool calling** — one `ToolCall` format for all providers; you describe parameters with JSON Schema and send tool results back in the same conversation
- **📋 Structured output** — JSON and JSON Schema modes; `chat_completion_enforced` checks the answer against your schema locally, even when the provider does not enforce it
- **🧠 Thinking/reasoning** — the model's reasoning and its token count arrive separately from the answer; set `ReasoningEffort` once and octolib translates it to each provider's own setting
- **🖼️ Vision & video** — image and video attachments on vision-capable models
- **🎯 Embeddings & reranking** — embeddings from Jina, Voyage, Google, OpenAI, OpenRouter and OctoHub, reranking from Voyage, Cohere, Jina and Mixedbread; both also run locally with FastEmbed, HuggingFace or your own server
- **🎬 Media generation** — images, video, speech and transcription; you can resume a long-running job after a restart, and costs are split by billed unit (images, seconds, characters and so on)
- **🧩 CLI proxies** — use `codex`, `claude`, `gemini` or `cursor-agent` as a provider via `cli:<backend>/<model>` (prompt-only)
- **🛡️ Failure handling** — `Result` everywhere, retries with exponential backoff, and cancellation tokens

## 📦 Quick Installation

```toml
# From crates.io (recommended) — use the latest version from the badge above
octolib = "<version>"

# Or latest from git
octolib = { git = "https://github.com/muvon/octolib" }
```

`websockets` and `terminal` are off by default; everything else in this table is on. To cut compile time and dependencies, turn the defaults off and pick what you need:

| Feature | Module | Pulls in |
|---|---|---|
| `llm` | `octolib::llm` — chat completion, tool calling, structured output | `jsonschema`, `jsonwebtoken`, `base64` |
| `websockets` (off by default) | WebSocket transport for ChatGPT and OctoHub (implies `llm`) | `reqwest-websocket`, `futures-util`, `tungstenite` |
| `embeddings` | `octolib::embedding` | `tiktoken-rs`, `httpdate` |
| `reranker` | `octolib::reranker` | — |
| `media` | `octolib::media` — image, video, speech, transcription | `base64` |
| `evaluation` | `octolib::evaluation` — typed questions answered with probabilities (TypeSafe Jev, Cloudflare AI Gateway and Clef, Inception Mercury Decide, OpenRouter Decisions, OpenAI Decisions, Ollama decision models, OctoHub) | `base64` |
| `terminal` (off by default) | `octolib::terminal` — fuzzy list picker and hidden input | `crossterm`, `fuzzy-matcher` |
| `fastembed` | local embedding and reranking backend (implies `embeddings`) | `fastembed`, `ort`, `tokenizers`, `hf-hub` |
| `huggingface` | local embedding and reranking backend (implies `embeddings`) | `candle`, plus everything `fastembed` pulls in |
| `hindsight` | `octolib::hindsight` — predicts from a coding-agent session whether the user's next message will be a correction (local ONNX model) | same as `fastembed` |

```toml
# Chat only — no embedding, reranking, or media stack compiled.
octolib = { version = "<version>", default-features = false, features = ["llm"] }
```

`octolib::errors`, `octolib::storage`, `octolib::utils` and `set_user_agent` are always available.

HuggingFace models run on the CPU. With the `metal` feature, HuggingFace embedding models use the GPU on macOS; the feature does nothing on other systems, and HuggingFace rerankers stay on the CPU. The features `cuda`, `cudnn` and `accelerate` pass the matching build option to candle, the inference library, but octolib does not select a CUDA device. On macOS the local backends already compile Metal support, and Apple dependencies are not built on other platforms. `--no-default-features` leaves the local backends out unless you enable them. You do not need a separate helper package.

## 🚀 Quick Start

```rust
use octolib::{ProviderFactory, ChatCompletionParams, Message};

async fn example() -> anyhow::Result<()> {
    // One string picks both the provider and the model.
    let (provider, model) = ProviderFactory::get_provider_for_model("openai:gpt-4o")?;

    let messages = vec![Message::user("Hello, how are you?")];

    // Arguments: messages, model, max_tokens
    let params = ChatCompletionParams::new(&messages, &model, 1000);

    // Requires OPENAI_API_KEY in the environment
    let response = provider.chat_completion(params).await?;
    println!("Response: {}", response.content);

    // Token usage and USD cost are attached to every response:
    if let Some(usage) = &response.exchange.usage {
        println!(
            "Input: {}, Output: {}, Cost: ${:.6}",
            usage.input_tokens, usage.output_tokens,
            usage.cost.unwrap_or(0.0),
        );
    }

    Ok(())
}
```

To switch providers, export the matching `*_API_KEY` (see the [key table in the docs](doc/04-advanced-guide.md)) and change the string, for example to `anthropic:claude-opus-5-5` or `ollama:llama3.2`. `ollama:` calls Ollama's cloud by default. For a server on your machine, use `local:<model>` or set `OLLAMA_API_URL`.

### Media generation

Create images, video and speech, or transcribe audio, with the same `provider:model` strings. The helper functions wait for you until a long-running job is done. To show an image to a chat model, attach it to a message instead.

```rust
use octolib::{generate_image, ImageGenerationRequest};

async fn image_example() -> octolib::MediaResult<()> {
    // Requires OPENROUTER_API_KEY.
    let request = ImageGenerationRequest::new("A red panda astronaut, studio lighting");
    let result = generate_image(
        "openrouter:openai/gpt-image-1",
        request,
    ).await?;

    // OpenRouter returns what the request cost.
    let cost_usd = result
        .usage
        .as_ref()
        .and_then(|usage| usage.provider_reported_cost);
    println!("{} image(s), cost: {:?}", result.artifacts.len(), cost_usd);
    Ok(())
}
```

- **Coverage** — OpenRouter, Replicate, fal and MiniMax do image, video, speech and transcription; Runway and Higgsfield do image and video; ElevenLabs does speech and transcription; Cloudflare Workers AI does image, speech and transcription via `/ai/run`
- **Immediate or resumable** — ElevenLabs, Cloudflare, and OpenRouter and MiniMax for everything except video, return the finished result from the first call. All other tasks return a `JobHandle`, which holds no credentials, so you can save it and resume the job after a restart. When your local `wait_timeout` runs out you get `MediaError::WaitTimeout { handle }`, and the remote job keeps running
- **Costs** — `provider_reported_cost` is set only when the provider's response says what the request cost. Otherwise octolib works the cost out from your `CostEstimate` or the crate's reference rates and puts it in `estimated_cost`. fal reports how many billing units a job used, so for fal models with a known unit price the estimate is that count times the list price. The rate is stored in the `JobHandle` when you submit, so later price changes do not alter it
- **Safe downloads** — octolib never fetches a generated URL on its own. `download_artifact` needs an explicit byte limit, accepts HTTPS only, rejects embedded credentials and local/private addresses, and does not follow redirects
- **No duplicate paid work** — octolib retries only schema lookups and status polls. If the network fails and it is unclear whether a generation request arrived, octolib does not send it again, because you could pay twice. The exception is a provider that honours `request_options.idempotency_key` (Higgsfield)
- **Finished means final** — when a provider reports a job as finished but its output holds no readable media of the kind you asked for, you get `Failed` with `FailureCategory::InvalidResponse` and the raw output, not an error that would keep you polling
- **fal endpoints checked against fal's catalog** — before it queues a job, octolib looks up the endpoint in fal's model catalog and refuses a task the endpoint does not do (`MediaError::UnsupportedTask`). It sends `duration_secs` in the type the endpoint's OpenAPI schema declares, and it reads there whether an audio endpoint takes `text` or `prompt`, `voice` or `voice_setting`. Both lookups use `FAL_API_KEY` and are cached for 10 minutes; when fal cannot answer them, the submit fails

Put fields that only one provider understands under its name (`provider_options["replicate"].input`). If a model names a common field differently, map it with the optional `field_map`. The `media_openrouter`, `media_replicate`, and `media_fal` examples show complete requests.

### Evaluation

Evaluation models, also called decision models, answer fixed questions about a text or an image (the *state*) with probabilities instead of generated text. You can ask several independent questions in one call and branch on the numbers in your code:

```rust
use octolib::{evaluate, Answer, EvaluationRequest, Question};

async fn triage() -> octolib::EvaluationResult<()> {
    // Requires TYPESAFE_API_KEY; use "cloudflare:typesafe/jev" to bill AI Gateway credits instead.
    let request = EvaluationRequest::new("Help! My payouts have been failing for 3 days.")
        .with_question("is_urgent", Question::noul("Does this convey urgency?"))
        .with_question(
            "department",
            Question::choice(
                "Which team should handle this?",
                [("billing", "Payments, refunds"), ("technical", "Bugs, outages")],
            ),
        )
        .with_question(
            "frustration",
            Question::score("How frustrated is the customer?", ["Calm", "Frustrated", "Very angry"]),
        );
    let response = evaluate("typesafe:jev-latest", request).await?;
    if let Answer::Noul { noul } = response.answers["is_urgent"] {
        println!("urgent with p={noul:.2}, cost {:?}", response.usage.cost);
    }
    Ok(())
}
```

TypeSafe's Jev bills input tokens only ($0.042 per 1M, output free) and has a 32k context, so cut the state down to what the questions need. The response's `model` field tells you which model version answered.

The same request also runs on other decision models:

- **Cloudflare** — Clef on Workers AI: `cloudflare:@cf/cloudflare/clef`, `clef-flash` and `clef-omni`, at $0.24 / $0.038 / $0.15 per 1M input tokens.
- **Inception** — `inception:mercury-decide` (`INCEPTION_API_KEY`), $0.02 per 1M input tokens. Deprecated: octolib removes Inception on December 28, 2026.
- **OpenRouter** — `openrouter:<maker>/<model>`, e.g. `openrouter:perplexity/pplx-decider-v1.2` (`OPENROUTER_API_KEY`). The cost comes from OpenRouter's response. `get_model_pricing` knows the listed rates of the Perplexity Decider, Liquid d1, Upstage Solar Decide, Nace.AI Drex, Microsoft Decision and GPT-6 Luna Decisions models.
- **OpenAI** — its own Decisions API, `openai:gpt-6-luna` (`OPENAI_API_KEY`). It has no `box` questions and no yes/no criteria. Instructions, choice descriptions and levels must be plain strings, and images must be top-level items of the `state` array. Octolib rejects anything else before sending. A question OpenAI declines comes back as `Answer::Refusal`.
- **Ollama** — Ollama's decision endpoint (`https://ollama.com/v1/systemone`), for example `ollama:clef`. `OLLAMA_API_KEY` is sent as a bearer token when set.

To use your own Ollama server (0.35.0 or later, no key needed), set `OLLAMA_EVALUATION_API_URL` to its full URL, for example `http://localhost:11434/v1/systemone` with `ollama:tev1:0.8b`. Ollama's pricing page lists a rate for `clef` only ($0.24 per 1M input tokens). Other models, and every call to a URL you set yourself, report no cost.

To find something in an image, mention the image by name in the state, attach it under the same name, and ask for a bounding box:

```rust
use octolib::{evaluate, EvaluationRequest, EvaluationResult, ImageAsset, Question};

async fn locate(image: Vec<u8>) -> EvaluationResult<()> {
    let request = EvaluationRequest::new("Find the cat in 6de04501-7e48-45ac-bff3-43a6e93a391e")
        .with_image("6de04501-7e48-45ac-bff3-43a6e93a391e", ImageAsset::png(image))
        .with_question("cat", Question::bounding_box("Locate the cat's bounding box."));
    let response = evaluate("typesafe:jev-preview", request).await?;
    if let octolib::Answer::Box { bounds, confidence } = &response.answers["cat"] {
        tracing::info!(?bounds, confidence, "Located cat");
    }
    Ok(())
}
```

Octolib checks images before sending: still PNG or JPEG, at most 16 MiB each, sides of 256–1568 px, and 78,400–2,458,624 pixels in total, limits included. It never resizes, pads or rotates an image, so prepare one that does not fit yourself.

TypeSafe flags images and box questions as not production-ready. The `typesafe` and `openrouter` providers send them; `openai` sends top-level state images only, and `cloudflare`, `inception`, `octohub` and `ollama` reject both.

If users pick a provider in your app, call `EvaluationProviderFactory::provider_setup_info()`. It returns the providers, their key variables and the model IDs octolib knows. For Ollama the model list is empty, so let the user type an ID; for OctoHub it holds `auto`, which leaves the choice of model to the server. Inception is left out because it is deprecated.

### 📋 Structured Output

Get the answer as JSON and deserialize it into your own type. To hold the answer to a schema, pass `StructuredOutputRequest::json_schema(schema)` instead of `json()`:

```rust
use octolib::{ProviderFactory, ChatCompletionParams, Message, StructuredOutputRequest};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug)]
struct PersonInfo {
    name: String,
    age: u32,
    skills: Vec<String>,
}

async fn structured_example() -> anyhow::Result<()> {
    let (provider, model) = ProviderFactory::get_provider_for_model("openai:gpt-4o")?;

    // Check if provider supports structured output
    if !provider.supports_structured_output(&model) {
        return Err(anyhow::anyhow!("Provider does not support structured output"));
    }

    let messages = vec![
        Message::user("Tell me about a software engineer in JSON format"),
    ];

    // Request structured JSON output
    let structured_request = StructuredOutputRequest::json();
    let params = ChatCompletionParams::new(&messages, &model, 1000)
        .with_structured_output(structured_request);

    let response = provider.chat_completion(params).await?;

    if let Some(structured) = response.structured_output {
        let person: PersonInfo = serde_json::from_value(structured)?;
        println!("Person: {:?}", person);
    }

    Ok(())
}
```

### 🧩 CLI Provider (Proxy Mode)

Use a coding CLI installed on your machine as a provider. Octolib only passes it the prompt: it cannot give the CLI your tools, and it does not control the tools or MCP servers the CLI uses itself.

```rust
let (provider, model) = ProviderFactory::get_provider_for_model("cli:codex/gpt-5.2-codex")?;
// or: "cli:claude/claude-sonnet-5-5"
// or: "cli:gemini/gemini-2.5-pro"
// or: "cli:cursor/auto"
```

If a CLI is not on your `PATH`, tell octolib where it is:

```
CLI_CODEX_COMMAND=/path/to/codex
CLI_CLAUDE_COMMAND=/path/to/claude
CLI_GEMINI_COMMAND=/path/to/gemini
CLI_CURSOR_COMMAND=/path/to/cursor-agent
```

### 🧰 Tool Calling

Let the model call your functions. It picks a function and fills in the arguments; your code runs it and sends the result back:

```rust
use octolib::{ProviderFactory, ChatCompletionParams, Message, FunctionDefinition, ToolCall};
use serde_json::json;

async fn tool_calling_example() -> anyhow::Result<()> {
    let (provider, model) = ProviderFactory::get_provider_for_model("openai:gpt-4o")?;

    // Define available tools/functions
    let tools = vec![
        FunctionDefinition {
            name: "get_weather".to_string(),
            description: "Get the current weather for a location".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit"
                    }
                },
                "required": ["location"]
            }),
            cache_control: None,
            freeform: None,
        },
        FunctionDefinition {
            name: "calculate".to_string(),
            description: "Perform a mathematical calculation".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression to evaluate"
                    }
                },
                "required": ["expression"]
            }),
            cache_control: None,
            freeform: None,
        },
    ];

    let mut messages = vec![
        Message::user("What's the weather in Tokyo and calculate 15 * 23?"),
    ];

    // Initial request with tools
    let params = ChatCompletionParams::new(&messages, &model, 1000)
        .with_tools(tools.clone());

    let response = provider.chat_completion(params).await?;

    // Check if model wants to call tools
    if let Some(tool_calls) = response.tool_calls {
        println!("Model requested {} tool calls", tool_calls.len());

        // Add assistant's response with tool calls to conversation
        let mut assistant_msg = Message::assistant(&response.content);
        assistant_msg.tool_calls = Some(serde_json::to_value(&tool_calls)?);
        messages.push(assistant_msg);

        // Execute each tool call and add results
        for tool_call in tool_calls {
            println!("Calling tool: {} with args: {}", tool_call.name, tool_call.arguments);

            // Execute the tool (your implementation)
            let result = match tool_call.name.as_str() {
                "get_weather" => {
                    let location = tool_call.arguments["location"].as_str().unwrap_or("Unknown");
                    json!({
                        "location": location,
                        "temperature": 22,
                        "unit": "celsius",
                        "condition": "sunny"
                    })
                }
                "calculate" => {
                    let expr = tool_call.arguments["expression"].as_str().unwrap_or("0");
                    // Simple calculation (in real app, use proper eval)
                    json!({
                        "expression": expr,
                        "result": 345  // 15 * 23
                    })
                }
                _ => json!({"error": "Unknown tool"}),
            };

            // Add tool result to conversation
            messages.push(Message::tool(
                &serde_json::to_string(&result)?,
                &tool_call.id,
                &tool_call.name,
            ));
        }

        // Get final response with tool results
        let params = ChatCompletionParams::new(&messages, &model, 1000)
            .with_tools(tools);

        let final_response = provider.chat_completion(params).await?;
        println!("Final response: {}", final_response.content);
    } else {
        println!("Direct response: {}", response.content);
    }

    Ok(())
}
```

**Tool Calling Features:**
- ✅ Works with OpenAI, Anthropic, xAI, Google Vertex, Google Studio, Amazon, OpenRouter, MiniMax, Moonshot, Z.ai, Alibaba, Hetzner, OpenCode, OctoHub, and other OpenAI-compatible providers
- ✅ Parameters described with JSON Schema. Octolib does not check the model's arguments against it, so validate them before you run the tool
- ✅ Tool results go back to the model in the same conversation
- ✅ The model can ask for several tools at once, and your code can run them in parallel
- ✅ The same `ToolCall` and `GenericToolCall` types for every provider
- ✅ `to_generic_tool_calls()` keeps the extra data a provider wants back on the next turn, such as Gemini thought signatures
- ✅ Async tool calls on Anthropic's own API: a slow call is answered as running and its outcome follows later ([Async Tool Calls](doc/07-tool-calling.md#async-tool-calls))

### 🎯 Embedding Generation

Turn text into vectors, one text at a time or in batches:

```rust
use octolib::embedding::{generate_embeddings, generate_embeddings_batch, InputType};

async fn embedding_example() -> anyhow::Result<()> {
    // Single embedding generation
    let embedding = generate_embeddings(
        "Hello, world!",
        "voyage",  // provider
        "voyage-3.5-lite"  // model
    ).await?;

    println!("Embedding dimension: {}", embedding.len());

    // Batch embedding generation
    let texts = vec![
        "First document".to_string(),
        "Second document".to_string(),
    ];

    let embeddings = generate_embeddings_batch(
        texts,
        "jina",  // provider
        "jina-embeddings-v4",  // model
        InputType::Document,  // input type for better embeddings
        16,  // batch size
        100_000,  // max tokens per batch
    ).await?;

    println!("Generated {} embeddings", embeddings.len());

    Ok(())
}

// Supported embedding providers:
// - Jina: jina-embeddings-v4, jina-clip-v2, etc.
// - Voyage: voyage-3.5, voyage-code-2, etc.
// - Google: gemini-embedding-2, gemini-embedding-001
// - OpenAI: text-embedding-3-small, text-embedding-3-large
// - FastEmbed: Local models (feature-gated)
// - HuggingFace: sentence-transformers models
```

### 🔎 Document Reranking

Reorder search results by how well each document answers the query. The scores come from cross-encoder models, which read the query and the document together:

```rust
use octolib::reranker::rerank;

async fn reranking_example() -> anyhow::Result<()> {
    let query = "What is machine learning?";
    let documents = vec![
        "Machine learning is a subset of AI.".to_string(),
        "Cooking recipes for beginners.".to_string(),
        "Deep learning uses neural networks.".to_string(),
    ];

    // Rerank documents by relevance to query
    let response = rerank(
        query,
        documents,
        "voyage",           // provider: voyage, cohere, jina, fastembed
        "rerank-3",         // model
        Some(2)             // top_k: return top 2 results
    ).await?;

    for (rank, result) in response.results.iter().enumerate() {
        println!("Rank {}: Score {:.4}", rank + 1, result.relevance_score);
        println!("  Document: {}", result.document);
    }

    println!("Total tokens used: {}", response.total_tokens);

    Ok(())
}

// Supported Providers:
//
// API-Based (require API keys):
// - Voyage AI (VOYAGE_API_KEY): rerank-3, rerank-3-lite, rerank-2.5, rerank-2.5-lite
// - Cohere (COHERE_API_KEY): rerank-v4.0-pro, rerank-v4.0-fast, rerank-v3.5
// - Jina AI (JINA_API_KEY): jina-reranker-v3.5, jina-reranker-v3, jina-reranker-m0
//
// Local (no API keys, requires features):
// - FastEmbed (fastembed feature): bge-reranker-base, bge-reranker-v2-m3, jina-reranker-v1-turbo-en
```

### OctoHub transport

OctoHub is a proxy server that passes requests on to other providers. `octohub:<model>` talks to it over HTTP, even when the optional `websockets` feature is enabled. To use a WebSocket, enable that feature and select `OctoHubTransport::WebSocket` for the request; select `Http` to switch back. This setting is separate from `ChatGptTransport`, and other providers ignore it.

```toml
octolib = { version = "<version>", features = ["websockets"] }
```

```rust
use octolib::{ChatCompletionParams, Message, OctoHubTransport};

let messages = vec![Message::user("Hello")];
let params = ChatCompletionParams::new(&messages, "auto", 100);
assert_eq!(params.octohub_transport, OctoHubTransport::Http);

#[cfg(feature = "websockets")]
let params = params
    .with_octohub_transport(OctoHubTransport::WebSocket)
    .with_prompt_cache_key("conversation-id");

let params = params.with_octohub_transport(OctoHubTransport::Http);
assert_eq!(params.octohub_transport, OctoHubTransport::Http);
```

Both transports use OctoHub's `/v1/completions` protocol. Its `input` and `output` look like OpenAI's Responses API, not Chat Completions. `previous_completion_id` continues a conversation from state the server keeps; with ChatGPT's WebSocket, that state lives in the connection instead.

- **HTTP** — a POST returns the completion as JSON.
- **WebSocket** — the connection starts as a GET over HTTP/1.1. The same request JSON goes out as one text message (maximum 16 MiB), and the answer comes back as one text message:
  `{"status":200,"headers":{"content-type":"application/json"},"body":{...}}`.
  A connection handles one request at a time and does not stream tokens. Native ping/pong is supported.

Set `OCTOHUB_API_URL` to the server's HTTP(S) base URL. Completion requests also accept a WS(S) URL and convert it when they go over HTTP; other routes need the HTTP(S) form. Hosts, local IPs, ports and base paths stay as you wrote them. The bearer token, the attribution headers and your extra headers (including purpose) are sent when the WebSocket opens, and an extra header replaces a built-in one with the same name.

To reuse a socket across provider instances, set a `prompt_cache_key` that stays the same for one conversation and differs between conversations. Without it, each call opens a new socket. Requests with a different endpoint, credentials, headers or key never share a socket. Keep sending the conversation history: the server stores the continuation state, the socket does not.

Opening a WebSocket can take up to 20 seconds. `request_timeout` limits the whole WebSocket call, including the wait for a free socket, setup, sending, replies and retry backoff; `None` means 600 seconds. `stream_timeout` has no effect on OctoHub, because its answers arrive in one piece over both transports. If a call is cancelled, times out, is dropped or breaks the protocol, its socket is closed.

Octolib retries a WebSocket request only when the server answers with a retryable status. It then follows your retry settings and `Retry-After`, and tells your retry observer. If a reply gets lost, you may already have paid for the work, so octolib never sends that request again and never falls back to HTTP on its own.

### WebSocket connection lifecycle

ChatGPT and OctoHub share one connection manager, `src/llm/providers/websocket_transport.rs`. It answers the server's ping and close frames during a response and between turns. It also sends a ping every 30 seconds and expects the matching pong within 10 seconds. These pings only show that the connection is alive; they do not extend your request or inactivity timeout. A socket write can take up to 20 seconds, or less if your own deadline is shorter.

Before it reuses a socket, the manager checks it with a ping and a pong. A dead one is replaced before your next request goes out. This does not use up a retry and does not repeat earlier work. After a reconnect, ChatGPT no longer has the state kept in the old connection, so octolib sends the full history you supplied. An OctoHub request that fails halfway with an unclear outcome is still never sent again.

Each provider keeps at most 64 sockets open. A socket closes after five minutes without a request, and one that is older than 55 minutes is replaced between requests. When a socket is evicted or cancelled, its background reader stops too, so no detached task or response queue is left behind. New WebSocket providers can reuse this manager and define their own handshake, response format, and retry policy.

### 🔐 OAuth Authentication

The `chatgpt:<model>` provider uses the allowance of the user's ChatGPT plan instead of an API key. The user approves this once through Sign in with ChatGPT (`llm::providers::chatgpt::start_login`). Requests go over HTTP and the response is streamed (SSE). To use a WebSocket, add the optional Cargo feature:

```toml
octolib = { version = "<version>", features = ["websockets"] }
```

Then opt in for each request:

```rust
use octolib::ChatGptTransport;

let params = params
    .with_chatgpt_transport(ChatGptTransport::WebSocket)
    .with_prompt_cache_key("conversation-id");
```

`ChatCompletionParams::new(...)` uses `ChatGptTransport::Http` even with the feature enabled. Select `Http` explicitly to switch back; octolib never changes the transport on its own. The `WebSocket` variant exists only with the feature.

In WebSocket mode, give each conversation its own `prompt_cache_key` and keep it the same. Calls with that key reuse one connection, also across provider instances; calls without a key open a new one. Keep sending the full message history, including the `provider_items` you stored. Octolib sends only the new input while the history matches the connection's last response, and the full history after a reconnect or a change. Calls with different credentials, models or handshake headers never share a connection.

Two timeouts apply to ChatGPT, over HTTP and WebSocket:

- `request_timeout` limits each complete request attempt. Waiting for a shared session and retry backoff do not count. `None` turns it off.
- `stream_timeout` limits the wait for the next SSE chunk or WebSocket response message. It is `None` (off) by default. Ping/pong frames do not reset it.

A response that keeps streaming does not extend `request_timeout`. Cancellation or a timeout closes the WebSocket connection in use.

Pings, reconnects and idle sockets work as described in [WebSocket connection lifecycle](#websocket-connection-lifecycle).

The `openai` and `anthropic` providers also accept OAuth tokens that your application obtained itself:

**OpenAI OAuth** (ChatGPT Plus/Pro/Team/Enterprise):
```bash
export OPENAI_OAUTH_ACCESS_TOKEN="your_oauth_token"
export OPENAI_OAUTH_ACCOUNT_ID="your_account_id"
```

**Anthropic OAuth**:
```bash
export ANTHROPIC_OAUTH_ACCESS_TOKEN="your_bearer_token"
```

When these variables are set, octolib uses them instead of the API key. See `examples/openai_oauth.rs` and `examples/anthropic_oauth.rs` for full usage examples.

## 📊 Provider Support Matrix

"Per-model" means it depends on the model. Ask the provider at run time, for example with `provider.supports_vision(&model)`.

| Provider | Highlights | Structured Output | Vision | Tool Calls | Caching |
|----------|------------|-------------------|--------|------------|---------|
| **OpenAI** | Responses API, OAuth support | ✅ JSON + Schema | ✅ | ✅ | ✅ |
| **ChatGPT** | Sign in with ChatGPT, uses the user's plan | ✅ JSON + Schema | ✅ | ✅ | ❌ |
| **xAI** | Grok 4.7/4.6/4.5/4.3/4.20/Build, encrypted reasoning | ✅ JSON + Schema | ✅ | ✅ | ✅ |
| **Anthropic** | Claude models, thinking blocks, OAuth support | ✅ Schema only, Claude 4.5+ | ✅ | ✅ | ✅ |
| **OpenRouter** | Multi-provider proxy | ✅ JSON + Schema | ✅ | ✅ | ✅ Claude models |
| **Google Vertex** | Enterprise, service-account auth | ✅ JSON + Schema | ✅ | ✅ | ✅ |
| **Google Studio** | Gemini API, API-key auth | ✅ JSON + Schema | ✅ | ✅ | ✅ |
| **Amazon Bedrock** | Cloud AI services | Per-model | Per-model | ✅ | ✅ Amazon Ergo only |
| **DeepSeek** | Open-source models | ✅ JSON Mode | ✅ except V4 Pro | ✅ | ✅ |
| **Moonshot (Kimi)** | K2/K3 series | ✅ JSON Mode; Schema on K3.1 Pro and K3.2 Flash (Chat Completions) | ✅ | ✅ | ✅ |
| **MiniMax** | Anthropic-compatible API | ❌ (see below) | ✅ | ✅ | ✅ |
| **Z.ai** | GLM models | ✅ JSON Mode | Per-model | ✅ | ✅ |
| **BytePlus** | Seed models | ✅ JSON + Schema | Per-model | ✅ | ✅ |
| **Alibaba Model Studio** | Qwen + resold DeepSeek/GLM | ✅ JSON + Schema | Per-model | ✅ | ✅ |
| **Groq** | Fast inference | ✅ JSON + Schema | Per-model | ✅ | ✅ Select models |
| **Cerebras** | Fast inference | ✅ JSON + Schema | Per-model | ✅ | ❌ |
| **NVIDIA NIM** | 100+ hosted models | ✅ JSON Mode | Per-model | ✅ | ❌ |
| **Together** | Multi-provider proxy | Per-model | Per-model | ✅ | ✅ (auto) |
| **Fireworks** | Auto prefix-cache | ✅ JSON + Schema | Per-model | ✅ | ✅ (auto) |
| **Featherless** | Open-weight models, subscription billing | ✅ JSON Mode | Per-model | ✅ | Per-model |
| **Hetzner** | Open-weight models, free while experimental | ✅ JSON + Schema | Per-model | ✅ | ❌ |
| **Inception Labs** | Mercury diffusion LLMs; deprecated, removed on December 28, 2026 | ✅ JSON Mode | ❌ | ✅ | ✅ |
| **Isoquant** | Models read from its public catalog, zero data retention required on inference; Anthropic Messages (preferred) or OpenAI Chat Completions | Per-model | Per-model | ✅ | ✅ |
| **Meta** | Muse Spark models, 1M-token context | ✅ JSON + Schema | ✅ | ✅ | ✅ |
| **Reflection AI** | Beam reasoning model, 1M-token context | ✅ JSON + Schema | ❌ | ✅ | ✅ (auto) |
| **Tinker** | Inkling family, sampler checkpoints; Anthropic Messages (default) or OpenAI Chat Completions | ❌ | Inkling (Messages) | ✅ | ✅ (auto) |
| **Xiaomi MiMo** | MiMo models; OpenAI Chat Completions (default) or Anthropic Messages | ✅ JSON + Schema | ✅ | ✅ | ✅ (auto) |
| **OpenCode Zen** | Multi-provider proxy, pay-as-you-go | Per-model | Per-model | ✅ | ❌ |
| **OpenCode Go** | Multi-provider proxy, subscription billing | ✅ JSON + Schema | Per-model | ✅ | ✅ |
| **OctoHub** | Proxy server for other providers, also for evaluation | Per-model | Per-model | ✅ | ✅ |
| **Cloudflare Workers AI** | Edge AI, media, evaluation | Per-model | Per-model | Per-model | Per-model |
| **Local** | Ollama, LM Studio, LocalAI, Jan, vLLM | Per-model | Per-model | Per-model | ❌ |
| **Ollama** | Ollama Cloud, or your own server | Per-model | Per-model | Per-model | ✅ (auto) |
| **WebWright** | OpenAI-compatible chat API | ❌ | ✅ | ✅ | ✅ |
| **CLI Proxy** | Codex, Claude, Gemini, Cursor — prompt-only | ❌ | ❌ | ❌ | ❌ |

### Structured Output Details

- **JSON Mode**: the provider returns valid JSON but does not hold it to a schema. If you pass a schema anyway, octolib usually sends it as a tool the model has to call and checks the arguments locally.
- **JSON + Schema**: at least some of the provider's models can be held to your schema while they generate. `provider.enforces_response_schema(&model)` tells you which.
- **Checking the answer yourself**: call `chat_completion_enforced(provider.as_ref(), params)` instead of `provider.chat_completion(params)` and octolib validates the answer against your schema, whatever the provider does. An answer that does not match comes back as an error.
- **Provider Detection**: `provider.supports_structured_output(&model)` tells you whether you can ask for structured output at all. It returns `false` for MiniMax, whose API ignores `response_format`; a schema request there still goes out as a tool call.

### 🧠 Thinking/Reasoning Support

When a model returns its reasoning, octolib puts it in `response.thinking`, **separate** from the answer in `response.content`.

```rust
use octolib::{ProviderFactory, ChatCompletionParams, Message, ThinkingBlock};

async fn thinking_example() -> anyhow::Result<()> {
    // Thinking-capable models: MiniMax, OpenAI o-series, Moonshot (K3), Z.ai (GLM hybrid thinking), xAI
    let (provider, model) = ProviderFactory::get_provider_for_model("minimax:MiniMax-M4")?;

    let messages = vec![
        Message::user("Solve this complex math problem step by step"),
    ];

    let params = ChatCompletionParams::new(&messages, &model, 1000);
    let response = provider.chat_completion(params).await?;

    // Access thinking content (separate from response.content)
    if let Some(ref thinking) = response.thinking {
        println!("=== MODEL THINKING ({}) ===", thinking.tokens);
        println!("{}", thinking.content);
        println!("==========================");
    }

    // Final response (clean, no thinking prefix)
    println!("Response: {}", response.content);
    // Token usage breakdown
    if let Some(usage) = &response.exchange.usage {
        println!("Input tokens: {}", usage.input_tokens);
        println!("Cache read tokens: {}", usage.cache_read_tokens);
        println!("Cache write tokens: {}", usage.cache_write_tokens);
        println!("Output tokens: {}", usage.output_tokens);
        println!("Reasoning tokens: {}", usage.reasoning_tokens);
    }
    Ok(())
}
```

#### Supported Providers

| Provider | Thinking Format | Notes |
|----------|----------------|-------|
| **MiniMax** | Content blocks (`{"type": "thinking"}`) | Full thinking block extraction |
| **xAI** | Responses API reasoning items | Summary extraction plus encrypted reasoning preservation across tool rounds |
| **OpenAI o-series** | Responses API reasoning items | o3 models; also GPT-5 and GPT-6. The token count is always reported, the text only when OpenAI returns it |
| **OpenRouter** | `reasoning_details` | Gemini and other providers |
| **Moonshot (Kimi)** | `thinking` blocks; `reasoning_content` field with `MOONSHOT_API_MODE=openai` | K3 always reasons |
| **Z.ai** | `thinking` blocks for text models; for vision models the `reasoning_content` field, with `<think>` tags as a fallback | GLM hybrid thinking models (4.5/4.6/4.7/5.x) |

#### Token Tracking

Thinking tokens have their own counter, `TokenUsage.reasoning_tokens`, and are not part of `output_tokens`. Providers bill them at the output rate, and `usage.cost` includes them:

```rust
if let Some(usage) = &response.exchange.usage {
    println!("Total tokens: {}", usage.total_tokens);
    println!("  - Input: {}", usage.input_tokens);
    println!("  - Cache Read: {}", usage.cache_read_tokens);
    println!("  - Cache Write: {}", usage.cache_write_tokens);
    println!("  - Output: {}", usage.output_tokens);
    println!("  - Reasoning: {}", usage.reasoning_tokens);
}
```

## 📚 Complete Documentation

- **[Overview](doc/01-overview.md)** — library introduction and core concepts
- **[Installation Guide](doc/02-installation.md)** — setup and API keys
- **[Advanced Usage](doc/03-advanced-usage.md)** — tool calls, images, errors, retries and caching
- **[Advanced Guide](doc/04-advanced-guide.md)** — provider capabilities, environment variables and endpoints
- **[Embedding Guide](doc/05-embedding.md)** — embedding generation with multiple providers
- **[Reranking Guide](doc/06-reranking.md)** — document relevance scoring
- **[Tool Calling](doc/07-tool-calling.md)** — cross-provider tool calling
- **[Thinking/Reasoning](doc/08-thinking.md)** — reasoning model support
- **[Configuration Migration](doc/09-configuration-migration.md)** — versioned TOML upgrades and safe file persistence

Also:

- **[Examples](examples/)** — runnable programs for chat providers, media, embeddings, reranking, structured output and OAuth
- **[CHANGELOG](CHANGELOG.md)** — release history
- **[API reference](https://docs.rs/octolib)** — generated rustdoc
- **[AGENTS.md](AGENTS.md)** — repository guide: project layout, conventions, and how to add a provider

## 🔒 Privacy & Security

- **Keys come from the environment** — octolib reads them when you make a call. `ChatCompletionParams::with_api_key` passes a different key for one request, and octolib removes that key from error messages. The `chatgpt`, `cli`, `cloudflare` and `google-vertex` providers refuse a per-request key. To run a provider on an account that one of your users brought (an API key, a coding or token plan, a ChatGPT sign-in), build it with `ProviderFactory::create_account_provider`: it reads nothing from the environment. `llm::account` lists the providers and their access methods. Sign in with ChatGPT keeps its tokens in `octolib/chatgpt/auth.json` in the user's config directory
- **No panics in library code** — every fallible path returns `Result`; no `unwrap()`, `expect()`, or `panic!()` outside tests
- **No hidden output** — the library never prints; diagnostics go through `tracing` when you enable it
- **Can stay on your machine** — `local:` calls `http://localhost:11434` by default. `ollama:` and `octohub:` call `ollama.com` and `hub.octomind.run` until you set `OLLAMA_API_URL` or `OCTOHUB_API_URL` to your own server

## 🤝 Support & Community

- **🐛 Issues**: [GitHub Issues](https://github.com/Muvon/octolib/issues)
- **📧 Email**: [opensource@muvon.io](mailto:opensource@muvon.io)
- **🏢 Company**: [Muvon Un Limited](https://muvon.io) (Hong Kong)

## ⚖️ License

This project is licensed under the **Apache License 2.0** - see the [LICENSE](LICENSE) file for details.

---

**© 2026 Muvon Un Limited (Hong Kong)** · Built with ❤️ by the [Muvon team](https://muvon.io)
