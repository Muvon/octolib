# Octolib: Overview

## What is Octolib?

Octolib is a Rust library that puts many AI providers behind one interface. You write your chat, embedding or reranking code once and choose the provider with a string such as `openai:gpt-4o`. Octolib handles each provider's own request format, authentication, usage counters and prices.

## Core Design Principles

### 1. Provider Abstraction
Every chat provider implements the same `AiProvider` trait. To move to another provider you change the model string and the API key, not your application code.

### 2. Type Safety
Rust types catch mistakes before a request goes out:
- Messages, tool definitions and responses are typed structs
- Providers with a fixed model list reject a model name they do not know
- Common failures have their own error types, such as an HTTP status that still fails after all retries
- Request settings live in one `ChatCompletionParams` value that you build per call

### 3. Flexibility
- Choose the provider and model for each request
- Set the number of retries and the backoff yourself
- Read token counts and cost from every response
- Use the same tool definitions with every provider that supports tools

## Key Components

### Provider Factory
`ProviderFactory` turns a model string into a provider:
- It reads the provider name before the first `:` and creates that provider
- It checks that the provider accepts the model
- It returns the provider and the model name to use in the request

### Message System
A `Message` holds:
- A role (user, assistant, system, tool)
- Text, with optional image and video attachments
- A marker that tells the provider to cache the prompt up to this message
- Tool calls and tool results

### Embedding Generation
Turn text into vectors:
- Jina, Voyage, Google, OpenAI and OpenRouter
- Many texts at once, split into batches by count and token limit
- Separate input types for documents and search queries
- Local models through FastEmbed and HuggingFace, or your own server

### Document Reranking
Sort documents by how well they answer a query:
- Voyage AI, Cohere, Jina AI and Mixedbread models
- Local models through FastEmbed (BGE rerankers) and HuggingFace
- A relevance score for each document
- Only the best results, if you set `top_k`
- The number of tokens used

### Error Handling
Separate error types for:
- Provider and API failures
- Invalid messages
- Tool calls that cannot be read
- Configuration problems

### Tool Calling
Tool calls look the same whichever provider returned them:
- One `ToolCall` structure with an ID, a name and JSON arguments
- One `FunctionDefinition` for describing your tools
- Conversion to and from each provider's own format

## Supported Providers

### LLM Providers
- OpenAI
- ChatGPT (Sign in with ChatGPT)
- Anthropic
- xAI
- OpenRouter
- Cerebras
- Groq (with prompt caching)
- BytePlus (Seed models, with prompt caching)
- Alibaba Model Studio (Qwen models, with context caching)
- NVIDIA NIM
- Ollama
- WebWright
- Together AI
- Fireworks
- Featherless
- Hetzner
- Inception Labs (deprecated, removed on December 28, 2026)
- Isoquant
- Meta
- Reflection AI
- Tinker
- OpenCode Zen and Go
- DeepSeek
- Moonshot AI (Kimi) - with thinking support
- MiniMax - with thinking support
- Xiaomi MiMo
- Z.ai
- Google Vertex AI
- Google AI Studio (Gemini API)
- Amazon Bedrock
- Cloudflare Workers AI
- Local (Ollama, LM Studio, LocalAI, Jan, vLLM)
- OctoHub
- CLI proxies (codex, claude, gemini, cursor)

### Embedding Providers
- Jina AI
- Voyage AI
- Google (Gemini)
- OpenAI
- OpenRouter
- OctoHub
- Local (your own OpenAI-compatible server)
- FastEmbed (runs in your process, `fastembed` feature)
- HuggingFace (runs in your process, `huggingface` feature)

### Reranker Providers
- Voyage AI
- Cohere
- Jina AI
- Mixedbread (MXBAI)
- Local (your own llama.cpp, vLLM or TEI server)
- FastEmbed (runs in your process, `fastembed` feature)
- HuggingFace (runs in your process, `huggingface` feature)

## Use Cases

- Chatbots and conversational AI
- Code generation tools and assistants
- Applications that switch between AI providers
- Semantic search with embeddings
- Document relevance ranking
- RAG (Retrieval-Augmented Generation) systems

## Performance Considerations

- All provider calls are async
- HTTP connections are pooled and reused between requests
- You can set retries and timeouts for each request

## Security

- API keys come from environment variables, or from `with_api_key` for a single request
- Choosing a provider makes no network call
- Per-request keys are removed from error messages

## Contributing

To add a provider or change the library, read [AGENTS.md](../AGENTS.md) for the project layout and conventions, then open a pull request.

## License

Apache License 2.0. See [LICENSE](../LICENSE).
