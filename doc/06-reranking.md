# Document Reranking Guide

A reranker takes a search query and a list of documents and sorts the documents by how well they answer the query. Use it after a first search to put the best results on top. Octolib uses cross-encoder models for this: they read the query and the document together, which gives more accurate scores than comparing embeddings.

## 🎯 What is Reranking?

Reranking is the second step of a search in two stages:

1. **Initial Retrieval**: find candidate documents with embeddings or keyword search (BM25, TF-IDF). This is fast enough for a large collection
2. **Reranking**: score only those candidates with a cross-encoder and sort them

A cross-encoder is too slow to run on the whole collection, because it has to read every document again for each query.

## 🚀 Supported Providers

### API-Based Providers (require API keys)

| Provider | Models | Context Length | Features |
|----------|--------|----------------|----------|
| **Voyage AI** | rerank-3, rerank-3-lite, rerank-2.5, rerank-2.5-lite, rerank-2, rerank-2-lite, rerank-1, rerank-lite-1 | 4K-32K tokens | Multilingual, instruction-following |
| **Cohere** | rerank-v4.0-pro, rerank-v4.0-fast, rerank-v3.5, rerank-english-v3.0, rerank-multilingual-v3.0 | 4K-32K tokens | Multilingual |
| **Jina AI** | jina-reranker-v3.5, jina-reranker-v3, jina-reranker-m0, jina-reranker-v2-base-multilingual, jina-colbert-v2 | 1K-131K tokens | Automatic chunking, multilingual |
| **Mixedbread AI** | mixedbread-ai/mxbai-rerank-v3.1-listwise, mxbai-rerank-large-v2 | 8K tokens | Listwise v3.1 default, RL-trained v2 |

### Local Providers (no API keys)

| Provider | Models | Features | API Key |
|----------|--------|----------|---------|
| **Local** | Any reranker model via llama.cpp server, vLLM, or TEI | Jina-compatible `/v1/rerank` endpoint. **Note: Ollama does NOT support reranking.** | Optional LOCAL_RERANK_API_KEY |
| **FastEmbed** | bge-reranker-base, bge-reranker-v2-m3, jina-reranker-v1-turbo-en, jina-reranker-v2-base-multilingual | Runs in your process on ONNX Runtime, no API costs | ❌ No API key |
| **HuggingFace** | BAAI/bge-reranker-base, BAAI/bge-reranker-large, BAAI/bge-reranker-v2-m3, jinaai/jina-reranker-v2-base-multilingual, cross-encoder/ms-marco-MiniLM-L-6-v2 and -L-12-v2 | BERT and XLM-RoBERTa cross-encoders, downloaded from the HuggingFace Hub on first use | ❌ No API key |

### 📝 Model Details

**Voyage AI Models:**

| Model | Context Length | Description | Use Case |
|-------|----------------|-------------|----------|
| `rerank-3` | 32K tokens | Latest model, Voyage's most accurate | Best quality, multilingual |
| `rerank-3-lite` | 32K tokens | Latest lite model, rerank-2.5 quality | Balanced performance |
| `rerank-2.5` | 32K tokens | Previous generation | General purpose |
| `rerank-2.5-lite` | 32K tokens | Previous generation lite | Balanced performance |
| `rerank-2` | 16K tokens | Second generation | General purpose |
| `rerank-2-lite` | 8K tokens | Optimized for speed | Fast reranking |
| `rerank-1` | 8K tokens | First generation | Existing setups |
| `rerank-lite-1` | 4K tokens | Fastest model | Low-latency needs |

**Cohere Models:**

| Model | Description | Use Case |
|-------|-------------|----------|
| `rerank-v4.0-pro` | Latest model, 32K context | Best quality |
| `rerank-v4.0-fast` | Latest fast model, 32K context | Low latency |
| `rerank-v3.5` | Previous generation, 4K context | General purpose |
| `rerank-english-v3.0` | English model, 4K context | English content |
| `rerank-multilingual-v3.0` | Multilingual model, 4K context | 100+ languages |

**Mixedbread AI Models:**

| Model | Context Length | Description | Use Case |
|-------|----------------|-------------|----------|
| `mixedbread-ai/mxbai-rerank-v3.1-listwise` | - | Listwise, hosted default | Best quality |
| `mxbai-rerank-large-v2` | 8K tokens | RL-trained, pointwise | High accuracy reranking |

**Jina AI Models:** `jina-reranker-v3.5` (131K context), `jina-reranker-v3`, `jina-reranker-m0`, `jina-reranker-v2-base-multilingual` and `jina-colbert-v2`.

**FastEmbed Models (Local):**

| Model | Description | Use Case |
|-------|-------------|----------|
| `bge-reranker-base` | BAAI base model | Balanced quality/speed |
| `bge-reranker-v2-m3` | BAAI v2 model | Best quality, multilingual |
| `jina-reranker-v1-turbo-en` | Jina turbo model | Fast inference |
| `jina-reranker-v2-base-multilingual` | Jina multilingual | Multilingual local |

**Recommendations:**
- **Best Quality**: Voyage `rerank-3` or Jina `jina-reranker-v3.5`
- **Balanced**: Cohere `rerank-v4.0-fast` or Voyage `rerank-3-lite`
- **Fast/Local**: FastEmbed `bge-reranker-base` (no API costs)
- **Multilingual**: Cohere `rerank-multilingual-v3.0` or Jina `jina-reranker-v2-base-multilingual`
- **Long Documents**: Jina `jina-reranker-v3.5` (131K context)

## 🚀 Quick Start

### Environment Setup

**API-Based Providers:**
```bash
# Set API keys for providers you want to use
export VOYAGE_API_KEY="your_voyage_key"
export COHERE_API_KEY="your_cohere_key"
export JINA_API_KEY="your_jina_key"
export MXBAI_API_KEY="your_mixedbread_key"
```

**Local Providers:**
```bash
# FastEmbed: on by default, no API key needed.
# If you turned the default features off, enable it again:
cargo build --features fastembed

# Local reranker (llama.cpp server, vLLM, TEI)
# Optional: customize endpoint URL and API key
export LOCAL_RERANK_API_URL="http://localhost:8012/v1/rerank"
export LOCAL_RERANK_API_KEY="your-optional-api-key"
```

### Basic Reranking

**Voyage AI:**
```rust
use octolib::reranker::rerank;

async fn voyage_example() -> anyhow::Result<()> {
    let query = "What is machine learning?";
    let documents = vec![
        "Machine learning is a subset of artificial intelligence.".to_string(),
        "Cooking recipes for beginners.".to_string(),
        "Deep learning uses neural networks.".to_string(),
    ];

    let response = rerank(
        query,
        documents,
        "voyage",
        "rerank-3",
        Some(2)  // Return top 2 results
    ).await?;

    for result in response.results {
        println!("Score: {:.4} - {}", result.relevance_score, result.document);
    }

    Ok(())
}
```

**Cohere:**
```rust
use octolib::reranker::rerank;

async fn cohere_example() -> anyhow::Result<()> {
    let response = rerank(
        "machine learning tutorial",
        vec!["AI guide".to_string(), "Cooking tips".to_string()],
        "cohere",
        "rerank-english-v3.0",
        Some(1)
    ).await?;

    println!("Top result: {}", response.results[0].document);
    Ok(())
}
```

**Jina AI:**
```rust
use octolib::reranker::rerank;

async fn jina_example() -> anyhow::Result<()> {
    let response = rerank(
        "artificial intelligence",
        vec!["ML basics".to_string(), "Cooking recipes".to_string()],
        "jina",
        "jina-reranker-v3",
        Some(1)
    ).await?;

    println!("Top result: {}", response.results[0].document);
    Ok(())
}
```

**FastEmbed (Local):**
```rust
use octolib::reranker::rerank;

async fn fastembed_example() -> anyhow::Result<()> {
    // No API key needed - runs locally!
    let response = rerank(
        "deep learning",
        vec!["Neural networks".to_string(), "Pasta recipes".to_string()],
        "fastembed",
        "bge-reranker-base",
        Some(1)
    ).await?;

    println!("Top result: {}", response.results[0].document);
    Ok(())
}
```

### Rerank All Documents

```rust
use octolib::reranker::rerank;

async fn rerank_all_example() -> anyhow::Result<()> {
    let query = "Apple conference call schedule";
    let documents = vec![
        "Mediterranean diet benefits".to_string(),
        "Photosynthesis in plants".to_string(),
        "Apple's Q4 conference call on Nov 2, 2023 at 2pm PT".to_string(),
        "Shakespeare's literary works".to_string(),
    ];

    // Rerank all documents (no top_k limit)
    let response = rerank(query, documents, "voyage", "rerank-3", None).await?;

    for result in response.results {
        println!("Score: {:.4} - {}", result.relevance_score, result.document);
    }

    Ok(())
}
```

### Custom Truncation Control

Voyage cuts a query or document that is too long for the model. Turn that off if you prefer an error. This works for Voyage only; the other providers ignore the setting:

```rust
use octolib::reranker::rerank_with_truncation;

async fn truncation_example() -> anyhow::Result<()> {
    let query = "long query text...";
    let documents = vec!["document 1".to_string(), "document 2".to_string()];

    // Disable truncation - will error if content exceeds context length
    let response = rerank_with_truncation(
        query,
        documents,
        "voyage",
        "rerank-3",
        Some(5),
        false  // truncation disabled
    ).await?;

    Ok(())
}
```

## 🔧 Configuration

### Environment Variables

The examples below use Voyage, so set its API key. The keys of the other providers are under [Environment Setup](#environment-setup).

```bash
export VOYAGE_API_KEY="your-voyage-api-key"
```

### API Limits

**Voyage AI Limits:**
- Maximum 1,000 documents per request
- Query length: 1K-8K tokens, depending on the model
- Total length of one request: 300K-600K tokens, depending on the model
- The query counts once per document: total tokens = (query_tokens × num_documents) + sum(document_tokens)

## 🎯 Response Structure

```rust
pub struct RerankResponse {
    pub results: Vec<RerankResult>,  // Sorted by relevance (descending)
    pub total_tokens: usize,         // Token usage for billing
}

pub struct RerankResult {
    pub index: usize,           // Original position in input
    pub document: String,       // Document text
    pub relevance_score: f64,   // Relevance score (higher = more relevant)
}
```

## 💡 Best Practices

### 1. Two-Stage Retrieval Pipeline

Search broadly with embeddings, then rerank only the best candidates:

```rust
use octolib::embedding::generate_embeddings;
use octolib::reranker::rerank;

async fn rag_pipeline(query: &str, corpus: Vec<String>) -> anyhow::Result<Vec<String>> {
    // Stage 1: Fast embedding-based retrieval (top 100)
    let query_embedding = generate_embeddings(query, "voyage", "voyage-3.5").await?;
    let candidates = retrieve_top_k_by_similarity(&query_embedding, &corpus, 100);

    // Stage 2: Precise reranking (top 5)
    let response = rerank(query, candidates, "voyage", "rerank-3", Some(5)).await?;

    Ok(response.results.into_iter().map(|r| r.document).collect())
}
```

### 2. Instruction-Following (rerank-2.5 and newer)

Put an instruction in front of the query to tell the model what matters to you:

```rust
// Add instructions to query for better relevance
let query = "Instruction: Focus on technical accuracy. Query: What is quantum computing?";
let response = rerank(query, documents, "voyage", "rerank-3", Some(3)).await?;
```

### 3. Batch Processing

Voyage takes at most 1,000 documents per request. Split a larger set and sort the results of all requests together:

```rust
async fn rerank_large_corpus(
    query: &str,
    documents: Vec<String>,
) -> anyhow::Result<Vec<RerankResult>> {
    let mut all_results = Vec::new();

    // Process in chunks of 1000 (API limit)
    for chunk in documents.chunks(1000) {
        let response = rerank(
            query,
            chunk.to_vec(),
            "voyage",
            "rerank-3",
            None
        ).await?;
        all_results.extend(response.results);
    }

    // Sort all results by score
    all_results.sort_by(|a, b| b.relevance_score.partial_cmp(&a.relevance_score).unwrap());

    Ok(all_results)
}
```

### 4. Error Handling

```rust
use octolib::reranker::rerank;

async fn robust_reranking(query: &str, docs: Vec<String>) -> anyhow::Result<()> {
    match rerank(query, docs, "voyage", "rerank-3", Some(5)).await {
        Ok(response) => {
            println!("Reranked {} documents", response.results.len());
        }
        Err(e) => {
            eprintln!("Reranking failed: {}", e);
            // Fallback to embedding-based ranking
        }
    }
    Ok(())
}
```

## 🔗 Integration Patterns

### RAG (Retrieval-Augmented Generation)

Give the chat model only the documents that match the question best:

```rust
use octolib::reranker::rerank;
use octolib::llm::{ProviderFactory, ChatCompletionParams, Message};

async fn rag_with_reranking(
    user_query: &str,
    candidate_docs: Vec<String>,
) -> anyhow::Result<String> {
    // Rerank candidates
    let reranked = rerank(
        user_query,
        candidate_docs,
        "voyage",
        "rerank-3",
        Some(3)
    ).await?;

    // Build context from top results
    let context = reranked.results
        .iter()
        .map(|r| r.document.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");

    // Generate answer with LLM
    let (provider, model) = ProviderFactory::get_provider_for_model("openai:gpt-4o")?;
    let messages = vec![
        Message::system(&format!("Context:\n{}", context)),
        Message::user(user_query),
    ];

    let params = ChatCompletionParams::new(&messages, &model, 1000);
    let response = provider.chat_completion(params).await?;

    Ok(response.content)
}
```

### Semantic Search Enhancement

The same two stages without the answer from a chat model:

```rust
// Combine embedding similarity with reranking
async fn hybrid_search(
    query: &str,
    corpus: Vec<String>,
) -> anyhow::Result<Vec<String>> {
    // 1. Embedding-based retrieval (fast, broad)
    let embedding_candidates = embedding_search(query, &corpus, 50).await?;

    // 2. Reranking (precise, focused)
    let response = rerank(
        query,
        embedding_candidates,
        "voyage",
        "rerank-3",
        Some(10)
    ).await?;

    Ok(response.results.into_iter().map(|r| r.document).collect())
}
```

## 📊 Performance Considerations

### Model Selection

| Scenario | Recommended Model | Reason |
|----------|------------------|---------|
| Best quality | `rerank-3` | Voyage's most accurate model |
| Balanced | `rerank-3-lite` | rerank-2.5 quality, lower cost and latency |
| Long documents | `rerank-3` | 32K context |

### Cost Optimization

1. **Pre-filter**: send fewer candidates. A cheap search (embeddings, BM25) can drop most documents first, and you pay for every document you send
2. **Use top_k**: get back only as many results as you need. It shortens the response, not the bill
3. **Batch wisely**: one large request is slower to answer, many small ones cost more round trips
4. **Cache results**: do not rerank the same query and documents twice

## 🔗 Related Features

- [Embedding Generation](05-embedding.md) - For initial retrieval
- [Advanced Guide](04-advanced-guide.md) - Providers, environment variables and endpoints
- [Tool Calling](07-tool-calling.md) - Let a chat model call your functions

## 📚 Additional Resources

- [Voyage AI Reranker Documentation](https://docs.voyageai.com/docs/reranker)
- [Cross-Encoders Explained](https://www.sbert.net/examples/applications/cross-encoder/README.html)
- [Two-Stage Retrieval Best Practices](https://www.pinecone.io/learn/series/rag/rerankers/)
