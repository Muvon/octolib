# Octolib: Installation and Setup

## Requirements

- Rust 1.92 or newer with the default features (see [Minimum Supported Rust Version](#minimum-supported-rust-version-msrv))
- Cargo
- An internet connection to download dependencies, and the model files if you use local models

## Installation Methods

### 1. crates.io (Recommended)

Add to your `Cargo.toml`:

```toml
[dependencies]
octolib = "<version>"
```

The latest version is on [crates.io](https://crates.io/crates/octolib). To use code that is not released yet, take it from git:

```toml
[dependencies]
octolib = { git = "https://github.com/muvon/octolib" }
```

### 2. With Optional Features

The local embedding models are on by default:
- `fastembed` - Local FastEmbed models
- `huggingface` - Local HuggingFace models

They bring in ONNX Runtime and candle, which are large dependencies. If you do not need them, turn the defaults off and list what you use:

```toml
[dependencies]
octolib = { version = "<version>", default-features = false, features = ["llm", "embeddings"] }
```

The [README](../README.md#-quick-installation) lists every feature.

### 3. Specific Version from Git

Pin to a specific commit or branch:

```toml
[dependencies]
octolib = { git = "https://github.com/muvon/octolib", branch = "master" }
# Or specific commit
octolib = { git = "https://github.com/muvon/octolib", rev = "abc123" }
```

### 4. Local Path (Development)


```toml
[dependencies]
octolib = { path = "/path/to/local/octolib" }
```

## Environment Setup

### API Keys

Set the key of each provider you use. `OLLAMA_API_KEY` and `OCTOHUB_API_KEY` are optional if your server does not ask for one. The [Advanced Guide](04-advanced-guide.md#-environment-variables) has the full list.

```bash
# LLM Providers
export OPENAI_API_KEY="your_openai_api_key"
export ANTHROPIC_API_KEY="your_anthropic_api_key"
export OPENROUTER_API_KEY="your_openrouter_api_key"
export CEREBRAS_API_KEY="your_cerebras_api_key"
export GROQ_API_KEY="your_groq_api_key"
export NVIDIA_API_KEY="your_nvidia_api_key"
export BYTEPLUS_API_KEY="your_byteplus_api_key"
export ALIBABA_API_KEY="your_alibaba_api_key"
export OLLAMA_API_KEY="your_ollama_api_key"
export MINIMAX_API_KEY="your_minimax_api_key"
export DEEPSEEK_API_KEY="your_deepseek_api_key"
export ZAI_API_KEY="your_zai_api_key"
export MOONSHOT_API_KEY="your_moonshot_api_key"
export CLOUDFLARE_API_KEY="your_cloudflare_api_key"
export CLOUDFLARE_ACCOUNT_ID="your_cloudflare_account_id"
export TOGETHER_API_KEY="your_together_api_key"
export OCTOHUB_API_KEY="your_octohub_api_key"
export GOOGLE_STUDIO_API_KEY="your_google_studio_api_key"
export WEBWRIGHT_API_KEY="your_webwright_api_key"

# Embedding Providers
export JINA_API_KEY="your_jina_api_key"
export VOYAGE_API_KEY="your_voyage_api_key"
export GOOGLE_API_KEY="your_google_api_key"

# Reranking Providers
export COHERE_API_KEY="your_cohere_api_key"
export MXBAI_API_KEY="your_mixedbread_api_key"

# Cloud Providers
export GOOGLE_VERTEX_CREDENTIAL_FILE="/path/to/credentials.json"
export AWS_BEARER_TOKEN_BEDROCK="your_bedrock_api_key"
```

Amazon Bedrock needs a Bedrock API key, not a regular AWS access key. Create one in the AWS Console under IAM → Users → Security credentials.


### Rust Project Setup

1. Create a new Rust project:
```bash
cargo new my_ai_project
cd my_ai_project
```

2. Add Octolib to `Cargo.toml`

3. Add an async runtime to `Cargo.toml`:
```toml
[dependencies]
tokio = { version = "<version>", features = ["full"] }
anyhow = "<version>"
```

## Async Runtime

Octolib calls are async and run on Tokio, so your program needs a Tokio runtime:

```rust
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Your async code here
    Ok(())
}
```

## Troubleshooting

### Common Issues

1. **Dependency Conflicts**
   - Run `cargo tree -d` to see which crates appear in two versions
   - Run `cargo update` to resolve minor version conflicts

2. **API Key Errors**
   - Compare the variable name with the list above; the error message names the variable octolib looked for
   - Check in the provider's dashboard that the key is still active

3. **SSL/TLS Issues**
   - Update the CA certificates on your system
   - Octolib always uses rustls, so there is no TLS feature to switch on

## Development Dependencies

For development and testing:

```toml
[dev-dependencies]
anyhow = "<version>"
tokio = { version = "<version>", features = ["test-util", "macros"] }
```

## Minimum Supported Rust Version (MSRV)

- With the default features: Rust 1.92, because the ONNX Runtime crate (`ort`) needs it
- Without the local models (`fastembed`, `huggingface`, `hindsight`): Rust 1.89 with the dependency versions in `Cargo.lock`
- Recommended: the latest stable Rust version

## Security Recommendations

- Do not commit API keys to version control
- Keep them in environment variables or a secret manager
- Replace them from time to time
- Limit what each key can do in the provider's dashboard

## Next Steps

- [Advanced Usage](03-advanced-usage.md)
- [Provider Configuration](04-advanced-guide.md)

## Contribution

Found an installation issue? [Open an Issue](https://github.com/Muvon/octolib/issues)
