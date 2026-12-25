# Embedding Generation Guide

An embedding is a list of numbers that stands for the meaning of a text. Texts with a similar meaning get similar numbers, which is what semantic search relies on. Octolib creates embeddings with the same calls for every provider below, hosted or local.

## 🎯 Supported Providers

| Provider | Models | Features | API Key Required |
|----------|--------|----------|------------------|
| **Jina** | jina-embeddings-v5-text-small/omni-small (1024d), jina-embeddings-v5-text-nano/omni-nano (768d), jina-embeddings-v4 (2048d), jina-embeddings-v3 (1024d), jina-clip-v2 (1024d), jina-clip-v1 (768d), jina-colbert-v2 (128d), jina-code-embeddings-0.5b (896d)/1.5b (1536d), jina-embeddings-v2-base-es/de/zh/en/code (768d) | Multimodal, late-interaction and code models | ✅ JINA_API_KEY |
| **Voyage** | voyage-4-large/4/4-lite (1024d, MRL), voyage-3.5/3.5-lite (1024d), voyage-3-large (1024d), voyage-code-4 (1024d, MRL), voyage-code-3 (1024d), voyage-code-2 (1536d), voyage-finance-2/law-2 (1024d), voyage-2 (1024d), voyage-context-4/context-3 (1024d), voyage-multimodal-3.5 (1024d) | Models for code, finance and law, contextualized chunks | ✅ VOYAGE_API_KEY |
| **Google** | gemini-embedding-2 (3072d), gemini-embedding-001 (3072d) | Multilingual | ✅ GOOGLE_API_KEY |
| **OpenAI** | text-embedding-3-small (1536d), text-embedding-3-large (3072d), text-embedding-ada-002 (1536d) | General-purpose text | ✅ OPENAI_API_KEY |
| **OpenRouter** | Any embedding model in OpenRouter's catalog, read from its API | Many vendors with one key | ✅ OPENROUTER_API_KEY |
| **OctoHub** | Any embedding model your OctoHub server offers | Proxy to other providers; calls `https://hub.octomind.run` unless you set `OCTOHUB_API_URL` | ❌ Optional OCTOHUB_API_KEY |
| **Local** | Any model via Ollama, llama.cpp, LM Studio, vLLM, LocalAI | OpenAI-compatible local servers | ❌ Optional LOCAL_EMBED_API_KEY |
| **FastEmbed** | The sentence-transformers models that FastEmbed supports | Runs in your process | ❌ No API key |
| **HuggingFace** | sentence-transformers models (BERT, RoBERTa, MPNet, JinaBert, Qwen2) | Downloaded from the HuggingFace Hub, runs in your process | ❌ No API key |

### 📝 Model Notes

"1024d" means the vector has 1024 numbers. Some models are trained so that you can cut a vector short and still use it (Matryoshka Representation Learning, MRL). Octolib always returns the full size listed here and has no setting for a shorter one.

**Jina AI:**
- `jina-embeddings-v5-*`: 1024d (small) / 768d (nano), `text` and multimodal `omni` variants, MRL
- `jina-embeddings-v4`: 2048d, multimodal (text+images), 32K context
- `jina-embeddings-v3`: 1024d, multilingual, 8K context
- `jina-clip-v2`: 1024d, multimodal (text+images)
- `jina-clip-v1`: 768d, multimodal (text+images)
- `jina-colbert-v2`: Late-interaction retrieval, which compares texts token by token (128d)
- `jina-code-embeddings-0.5b/1.5b`: Code-specialized, 896d/1536d, 32K context
- `jina-embeddings-v2-base-*`: 768d multilingual/code variants (es, de, zh, en, code)

**Voyage AI:**
- `voyage-4-large/4/4-lite`: Latest v4 series, 1024d. Voyage also offers 2048/512/256 (MRL), but octolib uses 1024
- `voyage-3.5/3.5-lite`: v3.5 series (1024d)
- `voyage-3-large`: 1024d, high quality
- `voyage-code-4`: 1024d (Voyage also offers 256/512/2048), 32k context, code-specialized — the default code model when octolib is built without `fastembed`
- `voyage-code-3`: 1024d, code-specialized (previous generation)
- `voyage-code-2`: 1536d, code-specialized (legacy)
- `voyage-context-4`: Embeds a chunk together with the context of its whole document (current generation)
- `voyage-context-3`: The same, previous generation
- `voyage-multimodal-3.5`: Multimodal support (text/images/video)
- `voyage-finance-2/law-2`: Domain-specialized (1024d)
- All v4 models share one embedding space, so you can compare vectors from different v4 models

**Google:**
- `text-embedding-004` is shut down. `text-embedding-005` and `text-multilingual-embedding-002` are available on Vertex AI only, not through the Gemini API that octolib uses

## 🚀 Quick Start

### Basic Embedding Generation

```rust
use octolib::embedding::generate_embeddings;

async fn basic_example() -> anyhow::Result<()> {
    // Generate a single embedding
    let embedding = generate_embeddings(
        "Hello, world!",
        "voyage",           // provider
        "voyage-3.5-lite"   // model
    ).await?;

    println!("Embedding dimension: {}", embedding.len());
    Ok(())
}
```

### Batch Embedding Generation

```rust
use octolib::embedding::{generate_embeddings_batch, InputType};

async fn batch_example() -> anyhow::Result<()> {
    let texts = vec![
        "First document".to_string(),
        "Second document".to_string(),
        "Third document".to_string(),
    ];

    let embeddings = generate_embeddings_batch(
        texts,
        "jina",                    // provider
        "jina-embeddings-v4",      // model
        InputType::Document,       // input type for better embeddings
        16,                        // batch size
        100_000,                   // max tokens per batch
    ).await?;

    println!("Generated {} embeddings", embeddings.len());
    Ok(())
}
```

## HTTP failures and retries

Octolib retries a request to an embedding provider after HTTP 408, 409, 429 and 5xx responses, connection failures and interrupted responses. Each HTTP request gets at most five attempts within five minutes, waiting time included. The client timeout of a single attempt still applies. FastEmbed and HuggingFace run locally, so nothing is retried there.

If the server says how long to wait, octolib follows it: `retry-after-ms`, `Retry-After` (seconds or an HTTP date), Google's `RetryInfo`, or the delay in an OpenAI rate-limit message. Otherwise it waits 1, 2, 4 and 8 seconds. Each wait gets up to 250 ms of random extra time. If the wait would run past the five minutes, you get the error right away.

Invalid input, authentication failures and OpenAI's `insufficient_quota` / billing errors return immediately. An HTTP failure keeps the provider, status and response body in `ProviderError::ApiError`; downcast the returned `anyhow::Error` to read them.

When you get a provider error, show it to the user instead of running the whole batch again. A second run repeats the requests that already succeeded and starts a new round of retries.

Octolib repeats only the HTTP request that failed. If the server had already processed it and only the response got lost, you may be charged for it twice.

## 🔧 Provider Configuration

### Environment Variables

Set the API key of the provider you use:

```bash
# Jina AI
export JINA_API_KEY="your-jina-api-key"

# Voyage AI
export VOYAGE_API_KEY="your-voyage-api-key"

# Google AI
export GOOGLE_API_KEY="your-google-api-key"

# OpenAI
export OPENAI_API_KEY="your-openai-api-key"

# Local (optional API key)
export LOCAL_EMBED_API_URL="http://localhost:11434/v1/embeddings"
export LOCAL_EMBED_API_KEY="your-optional-api-key"
```

## 🎯 Input Types

Many models embed a document and a search query differently. Tell octolib which one you are sending, and search results get better:

```rust
use octolib::embedding::{generate_embeddings_batch, InputType};

// For indexing documents
InputType::Document

// For search queries
InputType::Query

// No hint for the provider (default)
InputType::None
```

## 🔧 Utility Functions

### Token Counting

The count uses OpenAI's `cl100k_base` tokenizer, so it is an estimate for other providers:

```rust
use octolib::embedding::count_tokens;

let text = "This is a sample text for token counting.";
let token_count = count_tokens(text);
println!("Token count: {}", token_count);
```

### Text Batching

Split texts into batches of at most 16 texts and 100,000 tokens:

```rust
use octolib::embedding::split_texts_into_token_limited_batches;

let texts = vec!["Document 1".to_string(), "Document 2".to_string()];
let batches = split_texts_into_token_limited_batches(texts, 16, 100_000);
```

## 🎯 Best Practices

1. **Choose the Right Provider**
   - **Jina**: text and images in one model (v4), late interaction (colbert-v2), code models
   - **Voyage**: models for code, finance and law, contextualized chunks
   - **Google**: many languages, 3072 dimensions
   - **OpenAI**: general-purpose text in two sizes

2. **Model Selection Tips**
   - Use `jina-embeddings-v4` for multimodal tasks (text + images)
   - Use `jina-colbert-v2` for late-interaction retrieval
   - Use `jina-code-embeddings` for code search and retrieval
   - Use `voyage-4-large` for best retrieval quality
   - Use `voyage-4-lite` when speed and price matter more
   - Use `voyage-context-4` when a chunk makes sense only with the rest of its document
   - Use `voyage-code-4` for code-related tasks

3. **Use Batch Processing** for many texts: it needs far fewer requests

4. **Monitor Token Usage** to stay within provider limits

5. **Handle Errors**: octolib has already retried when you get one, so report it instead of trying again in a loop

## 🔗 Related Features

For document relevance scoring after retrieval, see the [Reranker documentation](06-reranking.md).

For more examples, see the main [Advanced Guide](04-advanced-guide.md).
