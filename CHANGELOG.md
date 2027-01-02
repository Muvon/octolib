# Changelog

## [0.65.0] - 2027-01-02

Adds Gemini 4 cache write controls and 1h per-message cache TTL, fixes Voyage endpoints, OpenRouter refusals, blank API URLs, and Gemini cache pricing.

### ✨ New Features & Enhancements

- add Gemini 4 cache write controls `720997e9`
- **providers**: honor per-message cache_ttl of 1h across providers `1ad70ec4`

### 🔧 Improvements & Optimizations

- **voyage**: correct contextualized token limit comments `3a8f768f`

### 🐛 Bug Fixes & Stability

- **embedding**: use each Voyage model's own endpoint `dd5e46fe`
- **openrouter**: surface refusals when assistant content is empty `8d5e4947`
- **providers**: treat a blank API URL variable as unset `580875d5`
- **llm**: scope gemini cache pricing and lifetime by api `38f9f92b`

## [0.64.3] - 2026-12-30

### 🔧 Improvements & Optimizations

- **embedding**: batch onnx embeddings by tokenized length `a152cd0e`

## [0.64.2] - 2026-12-30

Added Alibaba GLM-5.4 with effort levels and a thinking rule.

### ✨ New Features & Enhancements

- **llm**: add alibaba glm-5.4 effort levels and thinking rule `0e37fdac`

## [0.64.1] - 2026-12-29

Media cost estimates now use billable quantities, and Fal image requests select the correct geometry parameter.

### 🐛 Bug Fixes & Stability

- **media**: use billable quantities in cost estimates `f8642bb3`
- **media**: fix Fal image geometry parameter selection `37ba6483`

## [0.64.0] - 2026-12-26

Speech providers can use provider-specific options, and model pricing catalogs are refreshed.

### ✨ New Features & Enhancements

- **media**: support provider-specific speech options `20587dd2`

### 🐛 Bug Fixes & Stability

- **pricing**: refresh model pricing catalogs `42d7dc48`

## [0.63.2] - 2026-12-26

Unsupported schema bounds are now moved into descriptions for LLM requests.

### 🐛 Bug Fixes & Stability

- **llm**: move unsupported schema bounds into descriptions `806de873`

## [0.63.1] - 2026-12-26

Streaming now handles response streams that omit a content type.

### 🐛 Bug Fixes & Stability

- **streaming**: handle response streams without content type `dab85157`

## [0.63.0] - 2026-12-26

Credentials now expose account names and support account-scoped providers; MiniMax separates API and token-plan methods, and Vertex OAuth failures report accurate statuses.

### ✨ New Features & Enhancements

- **account**: separate MiniMax API and token-plan methods `b78f17c0`
- **llm**: expose account names from credentials `b2f366fd`
- **llm**: support account-scoped provider credentials `589c45bd`

### 🔧 Improvements & Optimizations

- **providers**: remove default-construction lint suppressions `186ca87c`
- **release**: remove dependency caching from release workflow `d785a4c9`

### 🐛 Bug Fixes & Stability

- **google-vertex**: report OAuth token failures with accurate status `c575243f`

### 📚 Documentation & Examples

- **docs**: refresh provider and usage documentation `1726c1a4`

## [0.62.3] - 2026-12-24

Embedding requests enforce provider limits; blank AWS Bedrock regions are ignored in default API URLs, and blank credential variables are treated as unset.

### 🐛 Bug Fixes & Stability

- **embedding**: enforce embedding provider request limits `1aa6636d`
- **amazon**: ignore blank AWS_BEDROCK_REGION in default API URL `b624d4b2`
- **llm**: treat blank credential env vars as unset `a858ac76`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.62.2] - 2026-12-23

Provider pricing catalogs can be refreshed, Kimi K3.2 Flash is supported across LLM providers, and Hugging Face loading errors are preserved.

### ✨ New Features & Enhancements

- **llm**: refresh provider model pricing catalogs `b646a4cc`
- **llm**: support Kimi K3.2 Flash across LLM providers `49783b64`

### 🐛 Bug Fixes & Stability

- **huggingface**: preserve Hugging Face model loading errors `ee12268d`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.62.1] - 2026-12-22

Added Claude Opus 5.6 support across providers and updated model pricing and capability support.

### ✨ New Features & Enhancements

- **llm**: update model pricing and capability support `7f5621c7`
- **llm**: support Claude Opus 5.6 across providers `e4b2b181`

## [0.62.0] - 2026-12-20

LLM providers now count input tokens.

### ✨ New Features & Enhancements

- **llm**: add input token counting to llm providers `1931459b`

## [0.61.5] - 2026-12-19

Alibaba schema enforcement is now recognized for qwen4-35b-a3b.

### 🐛 Bug Fixes & Stability

- **alibaba**: recognize schema enforcement for qwen4-35b-a3b `78eb8f0d`

## [0.61.4] - 2026-12-19

Newly listed model variants are supported across providers; Vertex endpoints follow locations, blank keys are treated as missing, and refusal text is surfaced.

### ✨ New Features & Enhancements

- **llm**: support newly listed model variants across providers `a126f91e`

### 🐛 Bug Fixes & Stability

- **google-vertex**: normalize Vertex locations in API URLs `8c6036ee`
- **embedding,reranker**: treat blank API key env vars as unset `e882c048`
- **vertex**: select Vertex AI endpoint host by location `b2161bae`
- **llm**: surface refusal text in OpenAI, xAI, and OpenAI-compat responses `c72997bd`
- **media**: treat a blank API key as missing `214a9e6c`

## [0.61.3] - 2026-12-18

ChatGPT now shows guidance when requests are blocked without explanation.

### 🐛 Bug Fixes & Stability

- **chatgpt**: show guidance for unexplained request blocks `1add7caa`

## [0.61.2] - 2026-12-17

OpenAI tool outputs now preserve cache breakpoints.

### 🔧 Improvements & Optimizations

- **workflows**: use shared Rust toolchain workflow `daf8791e`

### 🐛 Bug Fixes & Stability

- **openai**: preserve cache breakpoints on tool outputs `719d11e1`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.61.1] - 2026-12-16

DeepSeek V4 pricing is updated across providers.

### 🐛 Bug Fixes & Stability

- **llm**: update DeepSeek V4 pricing across providers `d0d7484b`

## [0.61.0] - 2026-12-16

Provider model and pricing catalogs expand, while failed Responses statuses and strict-schema handling are corrected.

### ✨ New Features & Enhancements

- **llm**: extend provider model and pricing catalogs `d9a2bf89`

### 🔧 Improvements & Optimizations

- **llm**: format isoquant model metadata `297c0f0a`

### 🐛 Bug Fixes & Stability

- **xai**: report incomplete and failed Responses statuses `450f3b27`
- **llm**: inject additionalProperties into $defs and definitions in strict schema `366cb4d3`
- **isoquant**: refresh Isoquant model catalog metadata `5cada3bc`
- **llm**: deprecate free Muse Spark contributor routes `5a0e82f6`

## [0.60.1] - 2026-12-12

GPT-6.3-Astra pricing is now supported; published model input-token limits are corrected, and terminal labels match case-insensitively.

### ✨ New Features & Enhancements

- **llm**: support gpt-6.3-astra pricing `f4fbd4d5`

### 🐛 Bug Fixes & Stability

- **llm**: correct published model input-token limits `45293cf3`
- **terminal**: match labels case-insensitively `588113b0`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.60.0] - 2026-12-11

Anthropic now supports asynchronous tool calls.

### ✨ New Features & Enhancements

- **anthropic**: support Anthropic async tool calls `ddd6fba2`

## [0.59.1] - 2026-12-10

Messages errors without a type are handled, embeddings truncate on character boundaries, provider pricing is corrected, and OpenAI Responses reports incomplete or failed statuses.

### 🔧 Improvements & Optimizations

- **dependencies**: upgrade Rust dependencies `547ce241`

### 🐛 Bug Fixes & Stability

- **streaming**: handle Messages errors without a type `43518028`
- **embedding**: truncate output on a char boundary `8b2eb3a0`
- **llm**: correct model pricing across providers `8bb63ec5`
- **openai**: report incomplete and failed Responses statuses `7a44d1c7`

## [0.59.0] - 2026-12-06

Scoped IDs now use fixed word pairs to generate stable, readable names.

### ✨ New Features & Enhancements

- **scoped-id**: generate stable readable scoped IDs `f8754a99`

### 🔧 Improvements & Optimizations

- **scoped-id**: revise scoped name generation `f3fe3188`

### 🐛 Bug Fixes & Stability

- **scoped-id**: generate scoped IDs from fixed word pairs `8497f343`

## [0.58.9] - 2026-12-05

ONNX embeddings are batched by text length.

### 🔧 Improvements & Optimizations

- **onnx**: batch ONNX embeddings by text length `bd2170b4`
- **ci**: shift weekly schedule off the hour `944aa19f`
- **ci**: handle scheduled and closed pull request runs `55b1ed71`
- **zai**: format pricing URL as an autolink `668fdd25`

## [0.58.8] - 2026-12-05

Provider model catalogs and pricing can now be refreshed.

### ✨ New Features & Enhancements

- **llm**: refresh provider model catalogs and pricing `fe8cc757`

## [0.58.7] - 2026-12-04

Expanded the model catalog and provider support.

### ✨ New Features & Enhancements

- **llm**: extend model catalog and provider support `8084a4f8`

## [0.58.6] - 2026-12-02

Gemini model discovery and thought handling are preserved.

### 🐛 Bug Fixes & Stability

- **llm**: preserve Gemini discovery and thought handling `05f30d38`

## [0.58.5] - 2026-11-30

Google thought tags and Gemini usage totals are now handled correctly.

### 🐛 Bug Fixes & Stability

- **openai-compat**: fix Google thought tags and Gemini usage totals `7db92a55`

## [0.58.4] - 2026-11-30

Gemini 4 Argon and Carbon pricing has been updated.

### 🐛 Bug Fixes & Stability

- **llm-pricing**: update Gemini 4 Argon and Carbon pricing `a3114513`

## [0.58.3] - 2026-11-30

Added November 2026 models for Fireworks, Together, and OpenRouter; fixed Ripple and LFM pricing, embedding HTTP retries, and Anthropic custom-URL thinking bindings.

### ✨ New Features & Enhancements

- **llm**: add November 2026 models for Fireworks, Together and OpenRouter `0ac83641`

### 🐛 Bug Fixes & Stability

- **llm**: use OpenRouter pricing for Ripple and LFM `08d08a81`
- **embedding**: retry transient HTTP failures per request `8c68f64c`
- **anthropic**: omit thinking.block_binding for a custom API URL `2648a7e7`

## [0.58.2] - 2026-11-29

Streaming now merges unindexed tool calls by ID.

### 🐛 Bug Fixes & Stability

- **streaming**: merge unindexed tool calls by id `22fdcc44`

## [0.58.1] - 2026-11-29

Schema enforcement is now scoped by model, and Hugging Face Qwen backend loading has been refactored.

### 🔧 Improvements & Optimizations

- **huggingface**: refactor Qwen backend loading `b2f29069`

### 🐛 Bug Fixes & Stability

- **providers**: scope schema enforcement by model `53138cec`

## [0.58.0] - 2026-11-29

Added persistent scoped identifiers and set Xiaomi Messages cache lifetime to five minutes.

### ✨ New Features & Enhancements

- **utils**: add persistent scoped identifier utilities `5670a575`
- **xiaomi**: set Messages cache lifetime to five minutes `21b0e7d9`

## [0.57.0] - 2026-11-28

Added provider-specific prompt-cache controls and broader Anthropic Messages support, plus MiniMax media support; fixed cache lifetime reporting; line hashes now use two ASCII letters.

### 🚨 Breaking Changes

- **line-hash**: encode line hashes as two ASCII letters `beff835b`

### ✨ New Features & Enhancements

- **llm-providers**: support provider-specific prompt cache controls `893a0c03`
- **tinker**: support Anthropic Messages for Tinker `39ae87fc`
- **xiaomi**: support Xiaomi Anthropic Messages mode `b3cd73fb`
- **isoquant**: prefer Anthropic Messages, keep OpenAI Chat Completions `88c36669`
- **llm/providers**: support Anthropic Messages across providers `9a284180`
- **minimax**: support MiniMax image, video, and transcription `78663f5e`
- **llm**: cover Gemini variant metadata `cbfebc77`
- **llm**: support Inkling 2 Mini model `7357c0db`

### 🔧 Improvements & Optimizations

- **alibaba**: reflow cache lifetime measurement comment `17700a26`

### 🐛 Bug Fixes & Stability

- **providers**: align provider cache lifetimes with measurements `cfb6f0f9`
- **providers**: report protocol-specific cache lifetimes `f2b37a0d`
- **zai**: preserve Z.ai thinking across tool-call turns `25b3cb99`
- **isoquant**: validate mode before catalog I/O, derive /models from URL path, keep required tool choice off Messages `cab5f97f`

## [0.56.0] - 2026-11-24

### 📋 Release Summary

Terminal prompts and setup metadata are now supported. The Responses API now supports freeform tools.

### ✨ New Features & Enhancements

- add terminal prompts and setup metadata `fd9ca6e6`
- **llm**: support freeform tools in Responses API `60d1ae39`

## [0.55.3] - 2026-11-23

### 📋 Release Summary

GLM-5.4 is now supported across model catalogs.

### ✨ New Features & Enhancements

- **llm**: support GLM-5.4 across model catalogs `d0a3c996`

## [0.55.2] - 2026-11-23

### 📋 Release Summary

Formatted line identifiers can now be parsed.

### ✨ New Features & Enhancements

- **line-hash**: parse formatted line identifiers `b271653d`

## [0.55.1] - 2026-11-23

### 📋 Release Summary

Line IDs are now separated from content with a space. Pricing is available for InclusionAI Ling 3.0 Tiny.

### 🚨 Breaking Changes

- **line-hash**: separate line ids from content with a space `1a3d22b5`

### ✨ New Features & Enhancements

- **llm**: price InclusionAI Ling 3.0 Tiny `95c6ce3e`

## [0.55.0] - 2026-11-21

### 📋 Release Summary

Sampling controls have been removed from chat completions.

### 🚨 Breaking Changes

- **llm**: remove sampling controls from chat completions `0d04a2c1`

## [0.54.2] - 2026-11-21

### 📋 Release Summary

HTTP handling now accounts for resolver build failures.

### 🐛 Bug Fixes & Stability

- **http**: handle resolver build failures `086e23e8`

## [0.54.1] - 2026-11-18

### 📋 Release Summary

Pricing information is now available for GPT-6.2 models.

### ✨ New Features & Enhancements

- **llm**: price GPT-6.2 models `f232e38e`

## [0.54.0] - 2026-11-17

### 📋 Release Summary

HTTP diagnostics now include DNS and connection timings, and LLM model capabilities, pricing, and routing have been updated. DNS resolution now uses platform-appropriate behavior, and ONNX session prepacking is disabled for Hindsight.

### ✨ New Features & Enhancements

- **http**: add timed DNS and connection diagnostics `fcc37308`
- **llm**: update model capabilities, pricing, and routing `c0283727`

### 🔧 Improvements & Optimizations

- **hindsight**: disable ONNX session prepacking `2b0a9062`

### 🐛 Bug Fixes & Stability

- **dns**: use platform-appropriate DNS resolution `c9d4ab93`

## [0.53.2] - 2026-11-15

### 📋 Release Summary

Qwen4-Max-Preview is now supported. Model pricing data has been corrected, and ONNX embedding execution now prefers the CPU.

### ✨ New Features & Enhancements

- **llm**: support qwen4-max-preview model `3549244f`

### 🔧 Improvements & Optimizations

- **onnx**: prefer CPU for ONNX embedding execution `93c4887a`
- **ollama**: format pricing URL as an autolink `3c9969ea`

### 🐛 Bug Fixes & Stability

- **llm**: correct model pricing data `88e148d0`

## [0.53.1] - 2026-11-15

### 📋 Release Summary

ONNX models can now use pinned revisions.

### ✨ New Features & Enhancements

- **onnx**: support pinned revisions for ONNX models `7f8fb980`

## [0.53.0] - 2026-11-15

### 📋 Release Summary

Evaluation now supports Ollama models, and CoreML is restricted to static input shapes. Inception providers are deprecated effective 2026-12-28.

### ✨ New Features & Enhancements

- **evaluation**: support Ollama evaluation models `418f675b`

### 🔧 Improvements & Optimizations

- **llm,evaluation**: deprecate Inception providers for 2026-12-28 `a7182ece`

### 🐛 Bug Fixes & Stability

- **coreml**: restrict CoreML to static input shapes `fc06fcd7`

### 🔄 Other Changes

2 maintenance, dependency, and tooling updates not listed individually.

## [0.52.3] - 2026-11-10

### 📋 Release Summary

Claude 5.2 and Muse Ember models are now supported.

### ✨ New Features & Enhancements

- **llm**: support Claude 5.2 and Muse Ember models `b4c0ed2e`

## [0.52.2] - 2026-11-09

### 📋 Release Summary

Provider values now preserve decimal precision.

### 🐛 Bug Fixes & Stability

- preserve decimal precision in provider values `5ad31c83`

## [0.52.1] - 2026-11-08

### 📋 Release Summary

OpenCode model catalog URLs are now set correctly.

### 🔧 Improvements & Optimizations

- **websocket**: reformat websocket code and assertions `ee5ddf08`

### 🐛 Bug Fixes & Stability

- **llm**: set OpenCode model catalog URLs `8aacf8b5`

## [0.52.0] - 2026-11-07

### 📋 Release Summary

LLM providers now expose model-list endpoints and offline setup metadata.

### ✨ New Features & Enhancements

- **llm**: expose provider model-list endpoints `ba9401bc`
- **llm**: expose offline provider setup metadata `14999163`

## [0.51.1] - 2026-11-07

### 📋 Release Summary

Provider cache lifetimes are now measured and reported, with examples probing retention across models and stopping after repeated cache misses. Inkling-2-Small metadata is supported. Nemotron effort mapping, Tinker caching, and Alibaba cache lifetimes—including Qwen3.8-Max’s 30-minute lifetime and DeepSeek’s corrected lifetime—are updated.

### ✨ New Features & Enhancements

- **llm**: report measured provider cache lifetimes `5b15abc5`
- **llm**: support Inkling-2-Small metadata `faf3b060`
- **examples**: probe mercury-3 cache lifetime `0435d5d0`
- **examples**: signal stop after repeated cache misses `57b7892f`
- **examples**: probe prompt-cache retention across models `cddb477c`

### 🐛 Bug Fixes & Stability

- **llm**: map Nemotron effort and expose Tinker caching `2fea1cfd`
- **alibaba**: set qwen3.8-max cache lifetime to 30m `c5344c86`
- **alibaba**: correct DeepSeek cache lifetime `6c8877f8`
- **llm**: use measured cache lifetimes for providers `b13f3c57`

### 📚 Documentation & Examples

- document live cache-lifetime measurement `fca3e6db`

## [0.51.0] - 2026-11-07

### 📋 Release Summary

OctoHub cache lifetime now derives from marker TTL, and provider cache lifetimes are reported. Ollama caching and TTL keepalive are supported, and Reflection AI and Isoquant are supported as providers. HTTP requests now trust system root certificates alongside bundled roots.

### 🚨 Breaking Changes

- **llm**: derive OctoHub cache lifetime from marker TTL `ed464647`

### ✨ New Features & Enhancements

- **llm**: report provider cache lifetimes `64c2750c`
- **ollama**: enable Ollama caching and TTL keepalive `e81d2dcd`
- **llm**: support Reflection AI as a provider `172fc84f`
- **llm**: add Isoquant provider support `c2460ecf`

### 🔧 Improvements & Optimizations

- **llm/providers**: format provider URLs as Markdown links `f017df59`
- **openai**: clarify GPT-5.6 cache lifetime evidence `5d5d05f0`
- **providers**: document observed prompt cache retention `9a84f7f0`

### 🐛 Bug Fixes & Stability

- **http**: trust system root certificates alongside bundled roots `7bdce1fc`

## [0.50.1] - 2026-11-06

### 📋 Release Summary

Reasoning metadata is preserved across provider conversions, and WebSocket sockets wait for a close reply before expiring.

### 🐛 Bug Fixes & Stability

- **llm**: preserve reasoning metadata across provider conversions `fce10e94`
- **websocket**: wait for close reply before expiring socket `dfe724c0`

## [0.50.0] - 2026-11-03

### 📋 Release Summary

Anthropic message threads can continue across messages, with cache beta headers kept fixed for threads. Model pricing entries were corrected for Bolt and Mercury Voice, unverified Fireworks rates were removed, and the model catalog was updated for Inception, NVIDIA, Fireworks, and OpenCode.

### ✨ New Features & Enhancements

- **anthropic**: support message thread continuation `faaaa053`

### 🔧 Improvements & Optimizations

- **typesafe**: refresh model alias version notes `81859264`

### 🐛 Bug Fixes & Stability

- **models**: drop unverified Fireworks rates, correct Bolt and Mercury Voice rows `d7c984e5`
- **anthropic**: keep cache beta headers fixed for threads `19f4e543`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.49.0] - 2026-11-02

### 📋 Release Summary

OpenRouter now reports listed pricing for known models, and evaluations support Inception, Cloudflare, OpenAI, and OpenRouter. CoreML execution no longer uses the GPU.

### ✨ New Features & Enhancements

- **openrouter**: report listed pricing for known models `3870b082`
- **evaluation**: support Inception and Cloudflare evaluation models `727289fa`
- **evaluation**: support OpenAI and OpenRouter evaluation `0db6f12d`

### 🐛 Bug Fixes & Stability

- **coreml**: exclude GPU from CoreML execution `4f92550e`

## [0.48.6] - 2026-10-31

### 📋 Release Summary

Dotted Claude model versions are now priced correctly.

### 🐛 Bug Fixes & Stability

- **llm**: price dotted Claude versions correctly `4fbedd33`

## [0.48.5] - 2026-10-31

### 📋 Release Summary

OctoHub and LLM requests now support cache prewarming. The refused-connection retry test was stabilized.

### ✨ New Features & Enhancements

- **octohub**: support OctoHub cache prewarming `29867fd3`
- **llm**: support cache pre-warm requests `2cf79874`

### 🔧 Improvements & Optimizations

- **octohub**: stabilize refused connection retry test `32cea9b2`

## [0.48.4] - 2026-10-31

### 📋 Release Summary

Anthropic requests can now preserve thinking blocks across requests. Image-to-video requests are routed correctly, and inline media is uploaded through MiniMax storage.

### ✨ New Features & Enhancements

- **anthropic**: preserve thinking blocks across requests `1e32d6f7`

### 🐛 Bug Fixes & Stability

- **media**: route image-to-video requests correctly `36e3afa4`
- **minimax**: upload inline media through MiniMax storage `e522c710`

## [0.48.3] - 2026-10-31

### 📋 Release Summary

Fal media uploads now use a more secure process, and requests are validated before processing.

### 🐛 Bug Fixes & Stability

- **fal**: secure fal media uploads and validate requests first `b8811b83`

## [0.48.2] - 2026-10-31

### 🔧 Improvements & Optimizations

- **github-actions**: pin workflow actions to commit SHAs `9a43d185`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.48.1] - 2026-10-31

### 📋 Release Summary

Provider edge cases and feature gating are fixed. WebSocket transport lifecycle handling is centralized.

### 🔧 Improvements & Optimizations

- **websocket**: centralize WebSocket transport lifecycle `2a486ad2`

### 🐛 Bug Fixes & Stability

- fix provider edge cases and feature gating `692584ae`

## [0.48.0] - 2026-10-30

### 📋 Release Summary

ChatGPT now uses HTTP streaming by default and supports persistent WebSocket sessions. LLM responses can stream with separate request and stream timeouts, and OctoHub WebSocket transport is integrated, selectable, and reconciled with stream timeouts. WebSocket receive limits now match the hub, ChatGPT handles WebSocket inactivity timeouts, FastEmbed reuses execution provider configuration, and ONNX reuses cached CoreML compiled models.

### 🚨 Breaking Changes

- **chatgpt**: use HTTP streaming transport by default `2b7a7084`

### ✨ New Features & Enhancements

- **octohub**: reconcile websocket transport with stream timeouts `755f0cfc`
- **octohub**: integrate websocket transport `093b7f78`
- **llm**: separate request and stream timeouts `18e75511`
- **llm**: support streaming LLM responses `e282f237`
- **llm**: add selectable OctoHub WebSocket transport `e182a25d`
- **chatgpt**: use persistent WebSocket sessions for ChatGPT `75146736`

### 🔧 Improvements & Optimizations

- **chatgpt**: remove auth import and error comment `68ca393c`
- **fastembed**: reuse execution provider configuration `4007045f`
- **onnx**: reuse cached CoreML compiled models `f9a69c22`

### 🐛 Bug Fixes & Stability

- **octohub**: match native websocket receive limits to hub `a8c89b85`
- **chatgpt**: handle ChatGPT WebSocket inactivity timeouts `3432030e`

## [0.47.3] - 2026-10-30

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.47.2] - 2026-10-29

### 📋 Release Summary

Transport failures are now classified without refreshing clients.

### 🐛 Bug Fixes & Stability

- **transport**: classify transport failures without refreshing clients `82464dcf`

## [0.47.1] - 2026-10-29

### 📋 Release Summary

OpenRouter now respects the capabilities specified by the selected model.

### 🐛 Bug Fixes & Stability

- **openrouter**: respect model parameter capabilities `bbcd4c2b`

## [0.47.0] - 2026-10-28

### 📋 Release Summary

Content-based line identifiers are now available.

### ✨ New Features & Enhancements

- **utils**: add content-based line identifiers `36e7857c`

### 🔧 Improvements & Optimizations

- **dependencies**: update fastembed and transitive dependencies `674fa165`

## [0.46.4] - 2026-10-27

### 📋 Release Summary

New LLM models from the 2026-10-27 model watch have been added and corrected.

### ✨ New Features & Enhancements

- **llm**: add new models from model watch 2026-10-27 `54cafc21`

### 🐛 Bug Fixes & Stability

- **llm**: correct model watch 2026-10-27 additions `84fc5bbd`

## [0.46.3] - 2026-10-27

### 📋 Release Summary

Minimax requests no longer send response format parameters. Documentation now explains how to verify structured output.

### 🐛 Bug Fixes & Stability

- **llm**: stop sending Minimax response formats `8a2ff5ca`

### 📚 Documentation & Examples

- **agents**: document structured output verification `943ba56e`

## [0.46.2] - 2026-10-27

### 📋 Release Summary

Media pricing now supports request-dependent rates, with clearer pricing assumptions.

### ✨ New Features & Enhancements

- **media-pricing**: support request-dependent media pricing `f5a39d0a`

### 🔧 Improvements & Optimizations

- **media**: clarify pricing assumptions `3b029ad2`

## [0.46.1] - 2026-10-26

### 📋 Release Summary

Structured-output enforcement is now aligned across providers.

### 🐛 Bug Fixes & Stability

- **providers**: align structured-output enforcement by provider `8d76a8b1`

## [0.46.0] - 2026-10-26

### 📋 Release Summary

MiniMax media generation is now supported. Ordered provider output items are preserved.

### ✨ New Features & Enhancements

- **media**: support MiniMax media generation `2ea09cff`

### 🐛 Bug Fixes & Stability

- **llm**: preserve ordered provider output items `5cfd1a1c`

## [0.45.6] - 2026-10-26

### 📋 Release Summary

Replayed ChatGPT inputs now preserve assistant phases. The Rust toolchain used by GitHub Actions has been updated to 1.99.1.

### 🔧 Improvements & Optimizations

- **github-actions**: update Rust toolchain to 1.99.1 `52bf4be5`

### 🐛 Bug Fixes & Stability

- **chatgpt**: preserve assistant phases in replayed input `fe13d246`

## [0.45.5] - 2026-10-25

### 📋 Release Summary

Unsupported OpenRouter model families are now priced using reference rates. Contributor documentation now documents router pricing requirements.

### 🐛 Bug Fixes & Stability

- **openrouter**: price unsupported model families from reference rates `39316e36`

### 📚 Documentation & Examples

- **contributing**: document router pricing requirements `8b1f52d4`

## [0.45.4] - 2026-10-25

### 📋 Release Summary

Anthropic model support and sampling have been updated, with potential compatibility implications. Xiaomi MiMo chat completions are now supported.

### 🚨 Breaking Changes

- **anthropic**: update Anthropic model support and sampling `e1267089`

### ✨ New Features & Enhancements

- **llm**: support Xiaomi MiMo chat completions `160f5b36`

## [0.45.3] - 2026-10-24

### 📋 Release Summary

Media operations now treat unreadable outputs as failures, and catalog requests are authorized. Fal integration handles nested schemas, caches schema discovery, validates tasks, and encodes video durations.

### 🐛 Bug Fixes & Stability

- **media**: treat unreadable outputs as failed operations `bbbf5807`
- **fal**: handle nested schemas and cache discovery `1847dd93`
- **media**: authorize catalog requests `3ab3845f`
- **fal**: validate fal tasks and encode video durations `46569998`

## [0.45.2] - 2026-10-24

### 📋 Release Summary

Pricing is now available for Kimi K3.1 Pro, GLM-5.3-FlashX-Legal, Qwen3.5-Omni-Flash, and Qwen3.8-Max-0902.

### ✨ New Features & Enhancements

- **llm**: price kimi-k3.1-pro, glm-5.3-flashx-legal, qwen3.5-omni-flash and qwen3.8-max-0902 `34c6a5a5`

### 🔧 Improvements & Optimizations

- **providers**: pin K3.1 Pro test expectations `08b469fd`

## [0.45.1] - 2026-10-23

### 📋 Release Summary

ONNX Runtime now reuses the shared runtime environment. Test support was centralized and coverage expanded across provider HTTP paths, media operations, embeddings, pricing, model behavior, CLI backends, evaluation routing, and caching.

### 🔧 Improvements & Optimizations

- **test-support**: centralize test HTTP mocks and env cleanup `d3ddaa5a`
- **llm,embedding**: cover local/nvidia/ollama proxy HTTP paths and embedding usage pricing `58788861`
- **llm**: cover xAI and OctoHub HTTP paths via MockHttp seam `ab62f9b9`
- **llm**: cover OpenAI Responses API parser branches `4fd68685`
- **media**: cover cloudflare image HTTP path via MockHttp seam `9684f7fa`
- **media**: cover elevenlabs speech/transcription HTTP paths via MockHttp seam `908bf7b7`
- **media**: cover openrouter image/speech HTTP paths via MockHttp seam `aa50f3bb`
- **media**: cover higgsfield submit/poll/cancel HTTP paths via MockHttp seam `43947a13`
- **media**: cover runway task submit/poll/cancel HTTP paths via MockHttp seam `3ec93fa5`
- **media**: cover fal queue submit/poll/cancel HTTP paths via MockHttp seam `ef5fe356`
- **media**: cover replicate submit/poll/cancel HTTP paths via MockHttp seam `f19010e4`
- **cli**: drop .exe suffix from PATH-search fixture `fcb097c3`
- **cli**: make PATH-search test platform-agnostic via temp executable `d9292a18`
- **evaluation**: cover evaluate() routing via MockHttp seam `8e955769`
- **together**: cover pricing, context windows, reasoning families `78ce3c3d`
- **anthropic**: cover cache-aware cost calc, effort mapping, thinking-off `c8bcfd13`
- **embedding**: add google provider unit tests `2072e96a`
- **llm**: expand strategies and tool_calls coverage `57150250`
- **cli**: add unit tests for codex, claude, cursor, gemini backends `63dcf879`
- **dependencies**: update Tokio to 1.54.1 `9fbe5acb`

### 🐛 Bug Fixes & Stability

- **media**: silence unused `mock` variable in higgsfield poll test `4053eb3a`
- bump rustls-webpki to 0.103.16 and webpki-roots to 1.0.10 (RUSTSEC-2026-0382) `04a585f9`
- **onnx**: reuse the shared ONNX Runtime environment `230edab1`

### 🔄 Other Changes

4 maintenance, dependency, and tooling updates not listed individually.

## [0.45.0] - 2026-10-22

### 📋 Release Summary

LLM retry handling and observability have been enhanced.

### ✨ New Features & Enhancements

- **llm**: enhance retry handling and observability `345199c8`

## [0.44.0] - 2026-10-22

### 📋 Release Summary

LLM calls now support per-call API keys. Authentication errors for per-call keys in OctoHub have been fixed.

### ✨ New Features & Enhancements

- **llm**: support per-call API keys `b9ceab34`

### 🐛 Bug Fixes & Stability

- **octohub**: fix per-call key authentication errors `cee3d675`

## [0.43.2] - 2026-10-20

### 📋 Release Summary

LLM model pricing now supports expanded pricing information.

### ✨ New Features & Enhancements

- **llm**: support expanded LLM model pricing `5398340d`

### 🔧 Improvements & Optimizations

- format Rust code at 120 columns `5109b80f`

## [0.43.1] - 2026-10-17

### 📋 Release Summary

Providers now configure parallel tool calls, and Webwright uses reported response costs when available.

### 🐛 Bug Fixes & Stability

- **providers**: configure provider parallel tool calls `919f14ae`
- **webwright**: use reported response costs when available `356bdcf1`

## [0.43.0] - 2026-10-17

### 📋 Release Summary

Added the WebWright provider. Provider handling now supports zero max_tokens values, and missing API key errors are standardized.

### ✨ New Features & Enhancements

- **llm**: add WebWright provider `d25291ec`

### 🔧 Improvements & Optimizations

- **deepseek**: fix Message type resolution in test `83793453`
- **cargo**: register the webwright_chat example `02ebdf9b`

### 🐛 Bug Fixes & Stability

- **llm-providers**: handle zero max_tokens per provider `e1b08c23`
- **errors**: standardize missing API key errors `b532db37`

## [0.42.2] - 2026-10-16

### 📋 Release Summary

Additional Meta and reference models are now supported.

### ✨ New Features & Enhancements

- **llm**: support additional Meta and reference models `e422ef62`

### 🔧 Improvements & Optimizations

- **dependencies**: upgrade dependencies and pin Candle revision `db8afcd3`

### 🐛 Bug Fixes & Stability

- **cargo**: pin Candle dependencies to the ZIP 9 fix `9853aedd`

## [0.42.1] - 2026-10-15

### 📋 Release Summary

Google providers now support Gemini 4 models.

### ✨ New Features & Enhancements

- **llm**: support Gemini 4 models in Google providers `2a58bfb9`

## [0.42.0] - 2026-10-15

### 📋 Release Summary

Evaluation now supports image assets and bounding-box questions. Provider reasoning efforts are normalized, and Ollama GLM-5.3 effort levels are floored.

### ✨ New Features & Enhancements

- **evaluation**: support image assets and bounding-box questions `3cfc65e9`

### 🐛 Bug Fixes & Stability

- **providers**: normalize provider reasoning efforts `a6acf0a3`
- **providers**: floor Ollama GLM-5.3 effort levels `11e8915a`

## [0.41.16] - 2026-10-14

### 📋 Release Summary

ChatGPT turn state is now preserved across requests, with stable request prefixes verified across turns.

### 🔧 Improvements & Optimizations

- **chatgpt**: verify stable request prefixes across turns `70b505fb`
- **dependencies**: refresh locked dependency versions `51eb9f79`

### 🐛 Bug Fixes & Stability

- **chatgpt**: preserve ChatGPT turn state across requests `9b6542f1`

## [0.41.15] - 2026-10-14

### 📋 Release Summary

OpenRouter now uses catalog-aware reasoning settings, and Higgsfield media generation is supported.

### ✨ New Features & Enhancements

- **openrouter**: use catalog-aware reasoning settings `deb506c4`
- **media**: support Higgsfield media generation `cca3e87f`

## [0.41.14] - 2026-10-12

### 📋 Release Summary

ChatGPT requests now use the correct session header name.

### 🐛 Bug Fixes & Stability

- **chatgpt**: use the correct session header name `8cc4c911`

## [0.41.13] - 2026-10-12

### 📋 Release Summary

ChatGPT requests now use cache-aware headers.

### 🐛 Bug Fixes & Stability

- **chatgpt**: route requests through cache-aware headers `ca3fb9eb`

## [0.41.12] - 2026-10-11

### 📋 Release Summary

Project scopes can now be derived in a readable format.

### ✨ New Features & Enhancements

- **utils**: add readable project scope derivation `3f982d0c`

## [0.41.11] - 2026-10-10

### 📋 Release Summary

Mistral Large 4 model references are now supported.

### ✨ New Features & Enhancements

- **llm**: support Mistral Large 4 model references `eb4b6512`

## [0.41.10] - 2026-10-10

### 📋 Release Summary

ChatGPT plan usage errors now provide clearer messages.

### 🐛 Bug Fixes & Stability

- **chatgpt**: clarify ChatGPT plan usage errors `05921cba`

## [0.41.9] - 2026-10-09

### 📋 Release Summary

Authentication refresh for ChatGPT now works correctly.

### 🐛 Bug Fixes & Stability

- **chatgpt**: fix authentication refresh flow `2093ac0b`

## [0.41.8] - 2026-10-08

### 📋 Release Summary

Images in tool results are now preserved consistently across providers.

### 🐛 Bug Fixes & Stability

- **llm/providers**: preserve images in tool results across providers `8b5fc6ab`

## [0.41.7] - 2026-10-08

### 📋 Release Summary

Claude Haiku 5.5 is now supported, including its pricing tiers.

### ✨ New Features & Enhancements

- **llm**: support Haiku 5.5 pricing tiers `edbfc99b`
- **anthropic**: support Claude Haiku 5.5 model `73d242bb`

### 🔧 Improvements & Optimizations

- **llm**: test Haiku 5.5 reference pricing `3f2301e5`

## [0.41.6] - 2026-10-08

### 🔧 Improvements & Optimizations

- **dependencies**: inline target-specific Metal dependencies `e1886bc8`
- **ci**: upgrade Rust toolchain to 1.99.0 `d233f5b5`

## [0.41.5] - 2026-10-08

### 📋 Release Summary

ChatGPT streaming now retries transient failures, and Metal dependencies are gated to supported platforms. OpenAI-compatible tool-call tests now set tool calls after reasoning is added.

### 🔧 Improvements & Optimizations

- **openai-compat**: set tool calls after adding reasoning `353c4180`

### 🐛 Bug Fixes & Stability

- **chatgpt**: retry transient stream failures `a123b64b`
- **metal**: gate Metal dependencies by platform `d792c9d4`

## [0.41.4] - 2026-10-08

### 📋 Release Summary

GLM reasoning is now preserved when messages are converted between provider formats.

### 🐛 Bug Fixes & Stability

- **providers**: preserve GLM reasoning across message conversion `55017388`

## [0.41.3] - 2026-10-08

### 📋 Release Summary

Response failures are now classified within the retry logic, and OpenAI model references have been updated.

### 🐛 Bug Fixes & Stability

- **chatgpt**: classify response failures in retry closure `79a22ecc`
- **llm**: update OpenAI model references `b1a5a1f1`

## [0.41.2] - 2026-10-06

### 📋 Release Summary

Model IDs can now be resolved, and Kimi video models are included in the catalog.

### ✨ New Features & Enhancements

- **llm**: resolve model IDs and catalog Kimi video `1901d69b`

## [0.41.1] - 2026-10-06

### 📋 Release Summary

OpenRouter requests now forward application categories.

### ✨ New Features & Enhancements

- **providers**: forward OpenRouter app categories `fa33b47d`

## [0.41.0] - 2026-10-06

### 📋 Release Summary

The library now supports the ChatGPT Responses API, Hindsight session scoring, and MiniMax-M3.1-Flash-Preview. Provider model pricing and capabilities, along with supported embedding and reranker models, have been updated; ChatGPT token usage costs are calculated, and Hindsight downloads retry and wait for cache locks.

### 🚨 Breaking Changes

- **providers**: refresh supported embedding and reranker models `f400273c`

### ✨ New Features & Enhancements

- **llm**: support ChatGPT Responses API `253cdcc2`
- **hindsight**: add hindsight session scoring `4bef759d`
- **minimax**: support MiniMax-M3.1-Flash-Preview `c72743f4`
- **llm**: update provider model pricing and capabilities `335989d3`

### 🔧 Improvements & Optimizations

- simplify git command whitespace scanning `0a90a2b9`

### 🐛 Bug Fixes & Stability

- **llm**: calculate ChatGPT token usage costs `59f78342`
- **hindsight**: retry downloads and wait for cache locks `c73962e8`
- **llm**: update model pricing and provider capabilities `ccc9e5cf`

## [0.40.3] - 2026-09-30

### 📋 Release Summary

Pricing support is available for OpenAI’s gpt-6.1-sol model. Model pricing and capability metadata have been corrected.

### ✨ New Features & Enhancements

- **openai**: support gpt-6.1-sol pricing `911120f6`

### 🐛 Bug Fixes & Stability

- **llm**: correct model pricing and capability metadata `8aa0b0e7`

## [0.40.2] - 2026-09-29

### 📋 Release Summary

Pricing support now covers newly priced model variants, including Claude Sonnet 5.5. GLM-5.3 reasoning effort is normalized.

### ✨ New Features & Enhancements

- **llm**: support newly priced model variants `ff1a971a`

### 🐛 Bug Fixes & Stability

- **anthropic**: support Claude Sonnet 5.5 pricing `b924f19f`
- **llm**: normalize GLM-5.3 reasoning effort `cfe6daff`

## [0.40.1] - 2026-09-23

### 📋 Release Summary

GPT-6 Sol and Luna models are now supported.

### ✨ New Features & Enhancements

- **llm**: support GPT-6 Sol and Luna models `aa7a01fe`

## [0.40.0] - 2026-09-23

### 📋 Release Summary

LLM requests can explicitly disable reasoning, and Claude Opus 5.5 and Grok-4.7 models are supported. Provider model catalogs and pricing have been refreshed, and the library documentation has been clarified.

### ✨ New Features & Enhancements

- **llm**: support explicit reasoning disablement `fa330b1c`
- **llm**: support claude opus 5.5 model metadata `e954aae0`
- **xai**: support grok-4.7 models `50a7b142`

### 🐛 Bug Fixes & Stability

- **llm**: refresh provider model catalogs and pricing `fa96f747`

### 📚 Documentation & Examples

- **readme**: clarify library documentation `12bbf6cf`

## [0.39.1] - 2026-09-18

### 📋 Release Summary

Improved evaluation reliability by rejecting blank provider API keys, helping prevent invalid configuration from proceeding (62473af6).


### 🐛 Bug Fixes & Stability

- **evaluation**: reject blank provider API keys `62473af6`

## [0.39.0] - 2026-09-18

### 📋 Release Summary

This release adds OctoHub as a provider and introduces provider evaluation support, expanding model evaluation capabilities (63c98076, a6c9cda8). Cloudflare Workers AI now supports media, with improved handling of catalog model capabilities (1752a912, d225c578).


### ✨ New Features & Enhancements

- **evaluation**: add OctoHub provider `63c98076`
- **evaluation**: add provider evaluation support `a6c9cda8`
- **cloudflare**: support Workers AI media `1752a912`

### 🐛 Bug Fixes & Stability

- **cloudflare**: honor catalog model capabilities `d225c578`

## [0.38.3] - 2026-09-18

### 📋 Release Summary

Structured output handling was improved with consistent validation and safer behavior when schema guidance is ignored (6aa59929, 3cbd42d3, 97e48350). Provider compatibility was refined through aligned Cloudflare model metadata and improved mapping of reasoning effort tiers (3590d3fa, e3ab5526).


### 🔧 Improvements & Optimizations

- **llm**: validate structured outputs once `6aa59929`

### 🐛 Bug Fixes & Stability

- **ollama**: mark response schemas unenforced `97e48350`
- **cloudflare**: align model metadata `3590d3fa`
- **llm**: map provider reasoning effort tiers `e3ab5526`
- **openai**: fail closed on ignored schema guidance `3cbd42d3`

## [0.38.2] - 2026-09-15

### 📋 Release Summary

Updated the rustls dependency to version 0.23.45 for improved compatibility and maintenance.


### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.38.1] - 2026-09-15

### 📋 Release Summary

Embedding support was improved by ensuring OctoHub embedding dimensions are detected correctly (17397153).


### 🐛 Bug Fixes & Stability

- **embedding**: probe OctoHub embedding dimensions `17397153`

## [0.38.0] - 2026-09-14

### 📋 Release Summary

This release adds ONNX provider support for embedding models and updates the Cerebras model catalog and capabilities (98e4ed23, 0a4539a1, 172ce9c8). It also improves model configuration accuracy by correcting DeepSeek V4.1 Flash pricing and refining ONNX model examples (54451cf8, 98b0e8c4).


### ✨ New Features & Enhancements

- **cerebras**: update model catalog and capabilities `172ce9c8`
- **embedding**: add ONNX provider support `98e4ed23`

### 🔧 Improvements & Optimizations

- **onnx**: format model examples `98b0e8c4`

### 🐛 Bug Fixes & Stability

- **llm**: correct DeepSeek V4.1 Flash pricing `54451cf8`
- **embeddings**: align ONNX feature gating `0a4539a1`

## [0.37.1] - 2026-09-13

### 📋 Release Summary

Improved model validation by refining alias handling and fallback behavior, providing more reliable model selection and configuration (2d3681dd).


### 🐛 Bug Fixes & Stability

- **models**: validate aliases and fallback handling `2d3681dd`

## [0.37.0] - 2026-09-12

### 📋 Release Summary

This release adds Tinker and Inception provider support, including short model name resolution and expanded model selection examples (0e0155f2, 236c0aff, d26bf901, 0107ce37). Reasoning examples now provide increased token headroom for improved execution (030b65c0).


### ✨ New Features & Enhancements

- **examples**: extend model selection `0107ce37`
- **tinker**: resolve short model names `d26bf901`
- **llm**: add Tinker provider `0e0155f2`
- **llm**: add Inception provider `236c0aff`

### 🐛 Bug Fixes & Stability

- **example**: increase reasoning token headroom `030b65c0`

## [0.36.4] - 2026-09-10

### 📋 Release Summary

Improved model routing and refreshed pricing information across supported providers for more accurate model selection and cost tracking (ef3ce929, c1bb6185).


### 🐛 Bug Fixes & Stability

- **deepseek**: update live model routing `ef3ce929`
- **llm**: refresh model pricing and routes `c1bb6185`

## [0.36.3] - 2026-09-06

### 📋 Release Summary

Provider compatibility was improved with corrected audio format handling for Fal and support for preserved-thinking messages in Zai (69f8e298, a3aaaa22). Message content handling was refined, including clearer treatment of empty content (f7b15884, aa16c27a).


### 🔧 Improvements & Optimizations

- **messages**: allow empty message content `aa16c27a`

### 🐛 Bug Fixes & Stability

- **fal**: map audio formats to valid output values `69f8e298`
- **messages**: reject empty message content `f7b15884`
- **zai**: allow preserved-thinking messages `a3aaaa22`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.36.2] - 2026-09-06

### 📋 Release Summary

Improved ZAI response handling so assistant turns containing only thinking content are preserved rather than lost (09e6e8bf).


### 🐛 Bug Fixes & Stability

- **zai**: preserve thinking-only assistant turns `09e6e8bf`

## [0.36.1] - 2026-09-06

### 📋 Release Summary

This release introduces a multimodal generation framework with Fal, ElevenLabs, and Runway support, reference pricing estimates, and media usage examples (fbb0ee1a, 2038029d, b685a5a3, 4a56def1, c122be73). It improves HTTP and feature availability consistency, media usage warnings and pricing, provider API-key configuration, and ZAI media handling (1c175436, 5abcd53b, a7bc54eb, a84f104b).


### ✨ New Features & Enhancements

- **core**: centralize HTTP and feature gating `1c175436`
- **examples**: add multimodal media examples `c122be73`
- **media**: add reference pricing estimates `4a56def1`
- **media**: add ElevenLabs and Runway support `b685a5a3`
- **media**: add Fal provider integration `2038029d`
- **media**: implement multimodal generation framework `fbb0ee1a`

### 🔧 Improvements & Optimizations

- **zai**: simplify empty media checks `a84f104b`
- **media**: stabilize Windows provider tests `4cd98e55`

### 🐛 Bug Fixes & Stability

- **media**: correct usage warnings and pricing `5abcd53b`
- **auth**: standardize provider API key variables `a7bc54eb`

## [0.36.0] - 2026-09-06

### 📋 Release Summary

This release adds configurable user-agent support for LLM and HTTP interactions (21abd6fd, 56a561f8). OpenCode request handling was improved to include the session header and user agent, while the session ID environment override was removed (ecb12d88, dc885cf3).


### ✨ New Features & Enhancements

- **llm**: allow configuring the user agent `21abd6fd`

### 🔧 Improvements & Optimizations

- **opencode**: remove session ID environment override `dc885cf3`

### 🐛 Bug Fixes & Stability

- **http**: allow configurable user agent `56a561f8`
- **opencode**: send session header and user agent `ecb12d88`

## [0.35.4] - 2026-09-05

### 📋 Release Summary

This release fixes an issue in the ZAI provider to ensure images are preserved in chat messages (47b167e8).


### 🐛 Bug Fixes & Stability

- **zai**: preserve images in chat messages `47b167e8`

## [0.35.3] - 2026-09-04

### 📋 Release Summary

This release adds support for Gemini 3.8 Flash models (79ce03fa). Dependency updates and improved CI run management enhance overall maintenance and reliability (f0f4edf5, 1e18ba63).


### ✨ New Features & Enhancements

- **llm**: support Gemini 3.8 Flash models `79ce03fa`

### 🔧 Improvements & Optimizations

- **workflow**: cancel superseded CI runs `1e18ba63`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.35.2] - 2026-09-04

### 📋 Release Summary

This release adds support for GPT-6 models in the OpenAI provider (40a99f1f).


### ✨ New Features & Enhancements

- **openai**: support GPT-6 models `40a99f1f`

## [0.35.1] - 2026-09-03

### 📋 Release Summary

This release adds support for Meta’s Model API provider, expanding octolib’s multi-provider capabilities (c4bed667). Embedding tests are now more resilient when Hugging Face model downloads are unavailable (80ea7e95).


### ✨ New Features & Enhancements

- **llm**: add Meta Model API provider `c4bed667`

### 🔧 Improvements & Optimizations

- **embedding**: skip unavailable HuggingFace downloads `80ea7e95`

## [0.35.0] - 2026-09-02

### 📋 Release Summary

Hugging Face model state handling has been reorganized, which may require compatibility updates (61eddf07). Support for Claude 5.1 models has been added through Anthropic (f3137847). Model caching and app attribution have been improved across providers, and Octolib product URLs have been updated (26dddd32, 3dff660c, 5c152b14, 85e464ae).


### 🚨 Breaking Changes

⚠️ **Important**: This release contains breaking changes that may require code updates.

- **huggingface**: centralize model state `61eddf07`

### ✨ New Features & Enhancements

- **anthropic**: support Claude 5.1 models `f3137847`

### 🔧 Improvements & Optimizations

- **links**: update Octolib product URLs `85e464ae`

### 🐛 Bug Fixes & Stability

- **storage**: share model cache across providers `26dddd32`
- **storage**: share HuggingFace model cache directory `3dff660c`
- **octohub**: forward app attribution headers `5c152b14`

## [0.34.8] - 2026-08-31

### 📋 Release Summary

This release expands model metadata coverage and adds response schema enforcement for more reliable structured outputs (d49aceb7, 013d4322). Provider and DeepSeek compatibility, schema validation diagnostics and usage reporting, and embedding runtime stability have been improved (cc16ef63, 31896474, 508f4f51, 90a9d450, 2d451fb5, 235fda22, 76da6adb).


### ✨ New Features & Enhancements

- **llm**: expand model metadata coverage `d49aceb7`
- **llm**: enforce response schemas `013d4322`

### 🔧 Improvements & Optimizations

- **coverage**: configure llvm-cov coverage reporting `7d773ac8`
- **tests**: extract tests into modules `2cbd3e96`
- **llm**: unify schema enforcement `3ce46f0a`

### 🐛 Bug Fixes & Stability

- **llm**: align provider model handling `cc16ef63`
- **deepseek**: align thinking request format `31896474`
- **llm**: handle Alibaba DeepSeek schemas `508f4f51`
- **llm**: log failed schema validation output `90a9d450`
- **llm**: aggregate usage across schema attempts `2d451fb5`
- **embedding**: refresh HTTP client runtimes `235fda22`
- **llm**: fail closed on structured output `76da6adb`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.34.7] - 2026-08-29

### 📋 Release Summary

This release adds pricing support for the Qwen3.8 Flash model, enabling more accurate cost tracking when using the model (34211ac2).


### ✨ New Features & Enhancements

- **models**: support Qwen3.8 Flash pricing `34211ac2`

## [0.34.6] - 2026-08-29

### 📋 Release Summary

This release adds structured output support for Alibaba providers, including a fallback for improved compatibility (f24ae763).


### ✨ New Features & Enhancements

- **alibaba**: support structured output fallback `f24ae763`

## [0.34.5] - 2026-08-29

### 📋 Release Summary

Expanded model pricing coverage to support more accurate cost tracking (c92bef61). Updated documentation with Fireworks provider and vision support guidance (b20e8fae).


### ✨ New Features & Enhancements

- **llm**: extend model pricing coverage `c92bef61`

### 📚 Documentation & Examples

- **readme**: document Fireworks and vision support `b20e8fae`

## [0.34.4] - 2026-08-28

### 📋 Release Summary

Improved OpenCode handling for Kimi models by filtering empty assistant messages, normalizing reasoning effort values, and correcting zero-cost usage fallbacks (14830b68, 64da3959, 98c10196). Clarified DeepSeek peak pricing window information for more accurate cost tracking (7cd0d261).


### 🔧 Improvements & Optimizations

- **llm**: clarify deepseek peak pricing window `7cd0d261`

### 🐛 Bug Fixes & Stability

- **opencode**: filter empty Kimi assistant messages `14830b68`
- **opencode**: resolve zero-cost usage fallback `64da3959`
- **opencode**: normalize Kimi reasoning effort values `98c10196`

## [0.34.3] - 2026-08-26

### 📋 Release Summary

This release introduces support for Together AI serverless pricing, GLM-5.3-Flash via Zai, and the qwen-3.7-flash reference model (862c9736, 0da4e0cc, bbdaaa8f). Provider pricing and capabilities have also been updated for improved accuracy (c34e6d6e, f63d7efa).


### ✨ New Features & Enhancements

- **llm**: implement Together AI serverless pricing `862c9736`
- **llm**: add GLM-5.3-Flash support for Zai provider `0da4e0cc`
- **llm**: add qwen-3.7-flash reference model `bbdaaa8f`

### 🔧 Improvements & Optimizations

- **llm**: update provider pricing and capabilities `c34e6d6e`
- **llm**: update provider pricing and capabilities `f63d7efa`

## [0.34.2] - 2026-08-22

### 📋 Release Summary

This release improves cost tracking accuracy through centralized billable token logic (95fa6fe5). Additionally, tool schema handling has been refined to ensure better compatibility and reliability during model interactions (8620e5e0).


### 🔧 Improvements & Optimizations

- **llm**: centralize billable output token logic `95fa6fe5`

### 🐛 Bug Fixes & Stability

- **llm**: normalize tool schemas to scalar types `8620e5e0`

## [0.34.1] - 2026-08-22

### 📋 Release Summary

This release improves cost tracking accuracy by ensuring reasoning tokens are included in LLM expenditure calculations (a91dce47).


### 🐛 Bug Fixes & Stability

- **llm**: include reasoning tokens in cost calculation `a91dce47`

## [0.34.0] - 2026-08-22

### 📋 Release Summary

This release introduces support for DeepSeek vision models and updates model pricing and reference data for improved cost tracking (2dd1d593, e49654ae). Additionally, internal test cases were updated to ensure continued stability of unified property merging (3a7181).


### ✨ New Features & Enhancements

- **llm**: update model pricing and reference data `e49654ae`
- **llm**: add DeepSeek vision support `2dd1d593`

### 🔧 Improvements & Optimizations

- **llm**: update unified properties merge test case `3a8a7181`

## [0.33.1] - 2026-08-21

### 📋 Release Summary

This release improves the Zai provider by ensuring historical reasoning is preserved during interactions (0d449792). Additionally, updates to token accounting ensure more accurate billing and usage tracking for reasoning models (87e5ef32).


### 🐛 Bug Fixes & Stability

- **llm**: preserve historical reasoning for Zai provider `0d449792`
- **llm**: correct reasoning token accounting and billing `87e5ef32`

## [0.33.0] - 2026-08-21

### 📋 Release Summary

This release expands model availability by adding new LLM and embedding options, including support for voyage-code-4 (37c9f571, 76a9b799). General improvements include updated dependencies and refined documentation for better clarity (2b05bedf, b6d4d651).


### ✨ New Features & Enhancements

- **models**: add new embedding and LLM models `37c9f571`
- **embedding**: add voyage-code-4 support `76a9b799`

### 🔧 Improvements & Optimizations

- **embedding**: fix whitespace in pricing table `b6d4d651`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.32.1] - 2026-08-17

### 📋 Release Summary

This release expands the available model library and updates pricing data for better cost tracking (0a250402). Additionally, a fix was implemented to ensure accurate prompt token billing for DeepSeek models (aa92441a).


### ✨ New Features & Enhancements

- **llm**: add new models and update pricing `0a250402`

### 🐛 Bug Fixes & Stability

- **llm**: resolve DeepSeek prompt token billing error `aa92441a`

## [0.32.0] - 2026-08-15

### 📋 Release Summary

This release expands provider capabilities with support for the GLM-5.3 model, Google sampling, and dynamic peak/off-peak pricing for DeepSeek (5753fbf5, 5eb45932, f47f6da2). Additionally, tool call handling has been improved for better compatibility across assistant messages and the Zai provider (86db46fc, c2b659ff).


### ✨ New Features & Enhancements

- **llm**: implement peak and off-peak pricing for DeepSeek `5753fbf5`
- **llm**: add sampling support for Google providers `5eb45932`
- **llm**: add support for GLM-5.3 model `f47f6da2`

### 🔧 Improvements & Optimizations

- **llm**: simplify pricing table test assertions `59b8ef0b`

### 🐛 Bug Fixes & Stability

- **llm**: allow assistant messages to contain tool calls `86db46fc`
- **llm**: ensure tool call IDs are sent to Zai provider `c2b659ff`

## [0.31.1] - 2026-08-13

### 📋 Release Summary

This release introduces support for conditional sampling within OpenAI-compatible LLM providers (c40afcf5), offering greater control over model output generation.


### ✨ New Features & Enhancements

- **llm**: implement conditional sampling for OpenAI compat `c40afcf5`

## [0.31.0] - 2026-08-13

### 📋 Release Summary

This release expands provider support by introducing OpenCode and Hetzner integration, featuring improved model validation and case-insensitive model handling (7f4339a5, 7fa74b0c, a31382db, bacdb354).


### ✨ New Features & Enhancements

- **hetzner**: implement strict model validation `a31382db`
- **llm**: add OpenCode providers and enhance Hetzner `7fa74b0c`
- **llm**: add Hetzner provider support `7f4339a5`

### 🐛 Bug Fixes & Stability

- **llm**: handle case-insensitive models for hetzner `bacdb354`

## [0.30.3] - 2026-08-11

### 📋 Release Summary

This release improves data reliability by implementing content-based naming for backup files (752327f6). This ensures more accurate versioning and prevents potential filename collisions during backups.


### ✨ New Features & Enhancements

- **config**: use content digests for backup filenames `752327f6`

## [0.30.2] - 2026-08-10

### 📋 Release Summary

This release adds support for preserving reasoning outputs when using Kimi models via Ollama (116663f5).


### ✨ New Features & Enhancements

- **llm**: preserve reasoning for Kimi models via Ollama `116663f5`

## [0.30.1] - 2026-08-06

### 📋 Release Summary

This release improves connection stability and reliability when using Network Load Balancers (NLB) (92c5a0bb).


### 🐛 Bug Fixes & Stability

- **llm**: tune keepalive and idle timeouts for NLB stability `92c5a0bb`

## [0.30.0] - 2026-08-06

### 📋 Release Summary

This release introduces comprehensive support for Alibaba Model Studio, including the addition of the AlibabaProvider (a610f8b4, 7a6408cd). Users can now leverage advanced multimodal capabilities with vision and video support for Qwen models (6f40945d).


### ✨ New Features & Enhancements

- **llm**: add AlibabaProvider export `a610f8b4`
- **alibaba**: add vision and video support for Qwen models `6f40945d`
- **llm**: add Alibaba Model Studio provider support `7a6408cd`

## [0.29.2] - 2026-08-04

### 📋 Release Summary

This release expands LLM capabilities by enhancing DeepSeek integration and introducing support for the inkling-small model (d30a6354).


### ✨ New Features & Enhancements

- **llm**: expand DeepSeek capabilities and add inkling-small `d30a6354`

## [0.29.1] - 2026-08-01

### 📋 Release Summary

This release includes a bug fix to ensure correct message handling for OpenAI assistants (ebc1388d). This improvement ensures more reliable text output when interacting with assistant-based models.


### 🐛 Bug Fixes & Stability

- **openai**: use output_text for assistant messages `ebc1388d`

## [0.29.0] - 2026-08-01

### 📋 Release Summary

This release expands provider support to include xAI and Moonshot Kimi K3, while introducing multimodal image and video capabilities for OpenAI (ab40eab3, b9fa5460, fe2cbefa). A new versioned configuration system ensures smoother updates via TOML migration (7d6cec4d). Additionally, several improvements enhance embedding model stability and compatibility, specifically for Qwen3 and cold-load synchronization (d8ad3d53, e5ed5572, f61e7a71, a8f72451).


### ✨ New Features & Enhancements

- **config**: implement versioned TOML migration system `7d6cec4d`
- **openai**: add multimodal image and video support `fe2cbefa`
- **moonshot**: add Kimi K3 reasoning and token support `b9fa5460`
- **llm**: add xAI provider support `ab40eab3`

### 🔧 Improvements & Optimizations

- **embedding**: avoid concurrent Qwen3 model loads `f61e7a71`

### 🐛 Bug Fixes & Stability

- **embedding**: synchronize cold model loads `e5ed5572`
- **embedding**: support Qwen3 models `d8ad3d53`
- **llm**: disable video support for ollama provider `a8f72451`

## [0.28.0] - 2026-07-31

### 📋 Release Summary

This release enhances LLM reasoning and thinking capabilities to provide more sophisticated model responses (b60e2733). Additionally, several fixes improve OpenAI integration, including corrected pricing for Terra and Luna models and more reliable transcript handling (48f8649c, 4c7f671a).


### ✨ New Features & Enhancements

- **llm**: enhance reasoning and thinking support `b60e2733`

### 🐛 Bug Fixes & Stability

- **llm**: align openai pricing for terra and luna models `48f8649c`
- **openai**: improve transcript handling during rebases `4c7f671a`

## [0.27.0] - 2026-07-30

### 📋 Release Summary

This release expands Google AI integration by splitting support between Vertex AI and Google AI Studio, while adding preservation of Gemini thought signatures (725c5df3, 8397d8fd, 5cc53697). Additionally, DeepSeek model pricing has been corrected to ensure accurate cost tracking (e04a8260).


### ✨ New Features & Enhancements

- **llm**: preserve Gemini thought signatures `5cc53697`
- **llm**: add Google AI Studio and split Vertex AI `725c5df3`

### 🐛 Bug Fixes & Stability

- **llm**: correct deepseek model pricing rates `e04a8260`

### 📚 Documentation & Examples

- **google**: split google provider into vertex and studio `8397d8fd`

## [0.26.2] - 2026-07-30

### 📋 Release Summary

This release enables parallel tool calling for OpenAI providers to enhance agentic workflows (dc57748a). Additionally, cost tracking accuracy has been improved by incorporating cached read tokens into calculations (d2f8e51f).


### ✨ New Features & Enhancements

- **llm**: enable parallel tool calls for OpenAI providers `dc57748a`

### 🐛 Bug Fixes & Stability

- **llm**: incorporate cache read tokens in cost calculation `d2f8e51f`

## [0.26.1] - 2026-07-26

### 📋 Release Summary

This release adds support for the claude-opus-5 model to expand available LLM options (e33326d0). Additionally, authentication error handling for OctoHub has been refined to provide a more reliable user experience (bef5e1d5).


### ✨ New Features & Enhancements

- **llm**: add support for claude-opus-5 `e33326d0`

### 🐛 Bug Fixes & Stability

- **llm**: refine OctoHub auth error handling `bef5e1d5`

## [0.26.0] - 2026-07-21

### 📋 Release Summary

This release introduces support for custom HTTP headers in LLM requests, providing greater flexibility for authentication and provider-specific configurations (87ff13c7, 84d760ae).


### ✨ New Features & Enhancements

- **llm**: support custom HTTP headers in requests `87ff13c7`

### 🐛 Bug Fixes & Stability

- **examples**: add missing extra_headers field `84d760ae`

## [0.25.2] - 2026-07-17

### 📋 Release Summary

This release expands provider support with the addition of the Inkling reference model and pricing, as well as integration for the Moonshot Kimi K3 model (fc679cf2, 734fa638).


### ✨ New Features & Enhancements

- **llm**: add Inkling reference model and pricing `fc679cf2`
- **llm**: add Moonshot Kimi K3 model support `734fa638`

## [0.25.1] - 2026-07-12

### 📋 Release Summary

This release expands cost tracking capabilities by adding pricing models for Voyage and Jina embeddings, including Jina v5 omni (204e8d37, 44d3271e). Additionally, new model aliases have been introduced for Kimi to ensure accurate LLM pricing (af57a2dc).


### ✨ New Features & Enhancements

- **embedding**: add Jina v5 omni pricing models `204e8d37`
- **llm**: add Kimi model aliases for pricing `af57a2dc`
- **embedding**: add voyage and jina pricing models `44d3271e`

## [0.25.0] - 2026-07-11

### 📋 Release Summary

This release introduces support for GPT-5.6, including advanced prompt cache tracking (9a8b8607, ba2fe98c). It also implements comprehensive token and cost usage tracking for embedding models to improve budget management (f7e1f4a2, eb46b27c).


### ✨ New Features & Enhancements

- **openai**: implement gpt-5.6 prompt cache breakpoints `9a8b8607`
- **llm**: add GPT-5.6 support and cache tracking `ba2fe98c`
- **embedding**: implement token and cost usage tracking `f7e1f4a2`
- **embedding**: add pricing calculation for models `eb46b27c`

### 🔄 Other Changes

2 maintenance, dependency, and tooling updates not listed individually.

## [0.24.0] - 2026-07-06

### 📋 Release Summary

This release introduces response schema enforcement for LLMs to ensure structured outputs (7de5f0d0, 15f0ff66). Additionally, several updates improve OctoHub connectivity and API stability across production and testing environments (2306e820, d7d0da4b).


### ✨ New Features & Enhancements

- **llm**: implement response schema enforcement `7de5f0d0`

### 🐛 Bug Fixes & Stability

- **embedding**: correct octohub api url in tests `2306e820`
- **llm**: disable response schema enforcement for ollama `15f0ff66`
- **octohub**: set production default API URL `d7d0da4b`

## [0.23.8] - 2026-07-02

### 📋 Release Summary

This release expands model compatibility and improves cost tracking by adding support for Qwen 3.5-3.7 and Claude Sonnet 5 (ab0def97, 1941ed2e, 8386a1ce). These updates ensure more accurate pricing calculations across a wider range of proprietary LLM providers.


### ✨ New Features & Enhancements

- **llm**: add Qwen 3.5-3.7 and proprietary pricing `ab0def97`
- **llm**: update model support and pricing `1941ed2e`
- **llm**: add pricing for claude-sonnet-5 `8386a1ce`

## [0.23.7] - 2026-06-27

### 📋 Release Summary

This release expands model availability with support for Qwen 3.5/3.7, Gemini 3.5 Flash, and Kimi k2.7 (29beafc2, b0f2c84a). It also introduces advanced capabilities including OpenAI prompt caching and reasoning support for the Together provider (d13f28b6, e0de37a9). Additionally, streaming stability and dependencies for the Together provider have been improved (f4b98ded).


### ✨ New Features & Enhancements

- **llm**: add Qwen 3.5 and 3.7 model support `29beafc2`
- **llm**: add reasoning support for together provider `e0de37a9`
- **llm**: add prompt cache key support for openai `d13f28b6`
- **llm**: add gemini-3.5-flash and kimi-k2.7-code-highspeed `b0f2c84a`

### 🐛 Bug Fixes & Stability

- **llm**: improve Together provider streaming and update deps `f4b98ded`

## [0.23.7] - 2026-06-27

### 📋 Release Summary

This release expands model availability with support for Qwen 3.5/3.7, Gemini 3.5 Flash, and Kimi K2.7 (29beafc2, b0f2c84a). It also introduces advanced capabilities, including reasoning support for Together AI and prompt cache keys for OpenAI (e0de37a9, d13f28b6). Additionally, streaming stability for the Together provider has been improved (f4b98ded).


### ✨ New Features & Enhancements

- **llm**: add Qwen 3.5 and 3.7 model support `29beafc2`
- **llm**: add reasoning support for together provider `e0de37a9`
- **llm**: add prompt cache key support for openai `d13f28b6`
- **llm**: add gemini-3.5-flash and kimi-k2.7-code-highspeed `b0f2c84a`

### 🐛 Bug Fixes & Stability

- **llm**: improve Together provider streaming and update deps `f4b98ded`

## [0.23.6] - 2026-06-21

### 📋 Release Summary

This release introduces JSON schema normalization to ensure more reliable outputs when using strict mode (c9034663). Additionally, pricing accuracy has been improved for GLM-5.1 and 5.2 models (07d2df1c).


### ✨ New Features & Enhancements

- **llm**: implement JSON schema normalization for strict mode `c9034663`

### 🔧 Improvements & Optimizations

- **llm**: remove markdown link from doc comment `fa92abe7`

### 🐛 Bug Fixes & Stability

- **llm**: correct GLM-5.1 and 5.2 pricing rates `07d2df1c`

## [0.23.5] - 2026-06-17

### 📋 Release Summary

This release introduces cache control for tool and assistant messages, allowing for more efficient prompt management and reduced latency (0eb46291).


### ✨ New Features & Enhancements

- **llm**: add cache control to tool and assistant messages `0eb46291`

## [0.23.4] - 2026-06-17

### 📋 Release Summary

This release introduces dimension probing for local embedding providers to ensure better model compatibility and accuracy (c4b00487).


### ✨ New Features & Enhancements

- **embedding**: implement dimension probing for local providers `c4b00487`

## [0.23.3] - 2026-06-16

### 📋 Release Summary

This release expands LLM compatibility with the addition of GLM-5.2 and Moonshot Kimi K2.7 support (41bc7f79, 7de4265d). Additionally, a new local provider has been introduced to enable self-hosted embeddings and reranking capabilities (89e50d3b).


### ✨ New Features & Enhancements

- **llm**: add GLM-5.2 model support `41bc7f79`
- **embedding,reranker**: add local provider for embeddings and reranking `89e50d3b`
- **llm**: add Moonshot Kimi K2.7 support `7de4265d`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.23.2] - 2026-06-11

### 📋 Release Summary

This release expands model support with the addition of claude-fable-5 and introduces prompt caching for the Together provider to improve efficiency (88dbb8cc, 5a55caf5). Additionally, internal CI/CD processes have been streamlined through the migration to shared workflows (6f6aa1bc, 547da1de).


### ✨ New Features & Enhancements

- **llm**: enable prompt caching for Together provider `5a55caf5`
- **llm**: add support for claude-fable-5 `88dbb8cc`

### 🔧 Improvements & Optimizations

- **release**: replace custom release logic with shared workflow `547da1de`
- **release**: 0.23.1 `3cb53380`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.23.1] - 2026-06-09

### 📋 Release Summary

This release expands multi-provider support by adding integration for the claude-fable-5 model (88dbb8cc).


### ✨ New Features & Enhancements

- **llm**: add support for claude-fable-5 `88dbb8cc`

## [0.23.0] - 2026-06-07

### 📋 Release Summary

This release introduces response schema enforcement to ensure consistent LLM outputs (5eb5845c). Additionally, new utility tools enhance the library's ability to automatically detect and derive identifiers from Git repositories (8dc2d23b, e751e696, ff1981af).


### ✨ New Features & Enhancements

- **utils**: add git repository detection helpers `8dc2d23b`
- **utils**: add git project ID derivation tools `e751e696`
- **llm**: add response schema enforcement check `5eb5845c`

### 🔧 Improvements & Optimizations

- **utils**: simplify git repo check and url parsing `ff1981af`

## [0.22.0] - 2026-06-07

### 📋 Release Summary

This release enhances LLM capabilities with improved parallel tool handling and the addition of connection timeouts for increased reliability (f96f566c, 10d5c1ab). General performance and stability are further improved through streamlined request handling (5ded13c4).


### ✨ New Features & Enhancements

- **llm**: enhance parallel tool handling `f96f566c`
- **llm**: add connection timeout to http client `10d5c1ab`

### 🔧 Improvements & Optimizations

- **llm**: unify request handling with send_and_read `5ded13c4`

## [0.21.8] - 2026-06-01

### 📋 Release Summary

This release expands provider support by adding Minimax M3 and M3-highspeed models (18eb2390).


### ✨ New Features & Enhancements

- **minimax**: add M3 and M3-highspeed models `18eb2390`

## [0.21.7] - 2026-05-28

### 📋 Release Summary

This release expands LLM capabilities with the addition of Claude Opus 4.8 support (f0c9e2ef). Additionally, OctoHub now supports structured outputs and detailed finish reasons for improved response control (9fd4b810).


### ✨ New Features & Enhancements

- **llm**: add support for claude-opus-4-8 `f0c9e2ef`
- **llm**: support OctoHub structured output and finish reason `9fd4b810`

## [0.21.6] - 2026-05-19

### 📋 Release Summary

This release improves LLM reliability and accuracy by resolving issues with token counting, conversation history management, and API alignment (04a5091f, 6169d61b, 98746a86). Additionally, internal CI workflows have been optimized for better maintainability (cd09de78).


### 🔧 Improvements & Optimizations

- **workflow**: migrate pr brief to reusable workflow `cd09de78`

### 🐛 Bug Fixes & Stability

- **llm**: align octohub tests with api signature `04a5091f`
- **llm**: prevent compression summaries from blocking history `6169d61b`
- **llm**: prevent double counting cached tokens `98746a86`

## [0.21.5] - 2026-05-14

### 📋 Release Summary

This release improves overall system performance through optimized build profiles and updated dependencies for the Candle engine (f8ad2f76). Additionally, the reranker module has been refined for more efficient data processing and streamlined logic (a12d9b2c, 1fe1108e).


### 🔧 Improvements & Optimizations

- **project**: remove trailing newline in Cargo.toml `1fe1108e`
- **candle**: optimize build profile and update dependencies `f8ad2f76`
- **reranker**: simplify tensor conversion and return logic `a12d9b2c`

## [0.21.4] - 2026-05-13

### 📋 Release Summary

This release expands HuggingFace reranker capabilities by adding XLM-RoBERTa support and normalizing output scores for better consistency (e3f88407, 34d973ad). Additionally, the user experience has been improved by streamlining the model download process and disabling unnecessary progress bars (ac109a11).


### ✨ New Features & Enhancements

- **reranker**: apply sigmoid to huggingface scores `e3f88407`
- **reranker**: add XLM-RoBERTa support for HuggingFace `34d973ad`
- **huggingface**: disable hub progress bars `ac109a11`

## [0.21.3] - 2026-05-12

### 📋 Release Summary

This release expands the core functionality of the octohub module by enabling full model capabilities across all supported providers (1f7aa094). These enhancements provide users with broader access to advanced model features, ensuring a more versatile and robust AI integration experience.


### ✨ New Features & Enhancements

- **octohub**: enable all model capabilities `1f7aa094`

## [0.21.2] - 2026-05-11

### 📋 Release Summary

This release introduces support for image and video attachments via URL data across the LLM and OctoHub modules (28ab0012, d98f3f8e). These updates expand the library's multimodal capabilities, allowing users to process rich media content seamlessly within the provider framework.


### ✨ New Features & Enhancements

- **llm**: support URL data for images and videos `28ab0012`
- **octohub**: support image and video attachments `d98f3f8e`

## [0.21.1] - 2026-05-09

### 📋 Release Summary

This release improves core LLM reliability by increasing default input token limits and ensuring consistent message history when processing tool results (51474057, 31f06c94). These updates enhance the library's stability and accuracy during complex multi-turn interactions.


### 🐛 Bug Fixes & Stability

- **llm**: increase default max input token limits `51474057`
- **llm**: ensure user messages are sent with tool results `31f06c94`

## [0.21.0] - 2026-05-09

### 📋 Release Summary

This release introduces comprehensive support for reasoning effort and adaptive thinking levels across supported providers, including specific enhancements for Anthropic models (46db38f0, 6c2a601d). These updates are accompanied by expanded documentation to help users effectively implement and manage model reasoning intensity (8620b077).


### ✨ New Features & Enhancements

- **anthropic**: support adaptive thinking and effort levels `46db38f0`
- **llm**: implement reasoning effort support across providers `6c2a601d`

### 📚 Documentation & Examples

- **llm**: document reasoning effort implementation `8620b077`

## [0.20.0] - 2026-05-08

### 📋 Release Summary

This release expands provider support with the integration of Fireworks AI and introduces a prompt cache keepalive policy to optimize performance and resource management (00dac961, 4c6187d5). These updates, alongside core documentation improvements, enhance the library's flexibility and efficiency for multi-provider AI workflows.


### ✨ New Features & Enhancements

- **llm**: add prompt cache keepalive policy `4c6187d5`
- **llm**: add Fireworks AI provider support `00dac961`

## [0.19.4] - 2026-05-05

### 📋 Release Summary

This release updates Moonshot model specifications and pricing (162e083e) while introducing support for Anthropic’s per-TTL cache creation costs (1abf4740) to ensure more accurate expense tracking. Additionally, the development documentation has been fully refreshed to align with 2026 standards (9d1f4513).


### ✨ New Features & Enhancements

- **moonshot**: update pricing and model specifications `162e083e`

### 🐛 Bug Fixes & Stability

- **anthropic**: support per-TTL cache creation pricing `1abf4740`

### 📚 Documentation & Examples

- **instructions**: rewrite development guide for 2026 `9d1f4513`

## [0.19.3] - 2026-05-03

### 📋 Release Summary

This release introduces performance optimizations for LLM interactions by enabling data compression and persistent connections (0cb37b54). Reliability and user experience are improved through refined handling of Anthropic text blocks and a streamlined interface for embedding model initialization (9898888f, 1f574f98).


### ✨ New Features & Enhancements

- **llm**: enable compression and HTTP/2 keep-alive `0cb37b54`

### 🐛 Bug Fixes & Stability

- **anthropic**: prevent rejection of empty text blocks `9898888f`
- **fastembed**: disable model download progress bar `1f574f98`

## [0.19.2] - 2026-05-02

### 📋 Release Summary

This release improves the reliability of LLM interactions by automatically detecting and recovering from stale connection issues (7a27332c). These enhancements ensure more stable communication with AI providers and reduce potential request failures during extended sessions.


### 🐛 Bug Fixes & Stability

- **llm**: detect stale pooled connections for retry `7a27332c`

## [0.19.1] - 2026-05-01

### 📋 Release Summary

This release introduces tool calling support for DeepSeek, featuring enhanced parsing and improved thinking logic (5efdec47, 86b48e68). Additional updates include optimized JSON schema handling for Moonshot and expanded model support for Jina and Voyage embeddings (4cd45c89, 606b3306).


### ✨ New Features & Enhancements

- **deepseek**: add tool calling support `5efdec47`

### 🐛 Bug Fixes & Stability

- **deepseek**: improve tool call parsing and thinking logic `86b48e68`

### 📚 Documentation & Examples

- **embedding**: expand Jina and Voyage model lists `606b3306`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.19.0] - 2026-04-28

### 📋 Release Summary

This release introduces support for the Featherless provider, expanding the library's multi-provider ecosystem (aba1cb42). Documentation has also been enhanced to provide comprehensive guidance on the growing list of supported model providers (e1290ca7).


### ✨ New Features & Enhancements

- **llm**: add Featherless provider support `aba1cb42`

### 📚 Documentation & Examples

- **providers**: expand model provider support and documentation `e1290ca7`

## [0.18.0] - 2026-04-27

### 📋 Release Summary

This release expands multi-provider support with the integration of Groq and BytePlus, alongside the addition of DeepSeek V4 and GPT-5.5 model families (2064d1a8, 1e96d554, 22d2d49a). Users will benefit from enhanced cost tracking through updated pricing references and corrected legacy aliases for DeepSeek (85de539e, 3e018d3c). These updates improve model validation and provide more efficient processing via Groq’s prompt caching capabilities.


### ✨ New Features & Enhancements

- **llm**: add Groq provider support with prompt caching `2064d1a8`
- **llm**: expand model capabilities and pricing references `85de539e`
- **llm**: add BytePlus provider and Seed models `1e96d554`
- **llm**: add DeepSeek V4 and GPT-5.5 model families `22d2d49a`

### 🔧 Improvements & Optimizations

- **groq**: move pricing utility import to test module `8ae5162b`

### 🐛 Bug Fixes & Stability

- **deepseek**: adjust pricing for legacy aliases `3e018d3c`

## [0.17.0] - 2026-04-24

### 📋 Release Summary

This release adds NVIDIA NIM as a new AI provider with integrated reference pricing for cost tracking (29bd33fd, dda2a4b0).


### ✨ New Features & Enhancements

- **nvidia**: add reference pricing for NVIDIA NIM `29bd33fd`
- **llm**: add NVIDIA NIM provider support `dda2a4b0`

## [0.16.1] - 2026-04-23

### 📋 Release Summary

This release adds prompt caching support for improved performance and reduced API costs, along with an important security fix addressing RUSTSEC-2026-0104. Users will benefit from faster response times and enhanced system stability.


### ✨ New Features & Enhancements

- **octohub**: add prompt caching support `e0d64c34`

### 🔧 Improvements & Optimizations

- **workflow**: upgrade rust toolchain to 1.95.0 `4a153e1e`

### 🐛 Bug Fixes & Stability

- update rustls-webpki to patch RUSTSEC-2026-0104 `bfc6cc98`

## [0.16.0] - 2026-04-21

### 📋 Release Summary

This release introduces per-request timeout support for LLM calls, providing users with granular control over request durations and improved system reliability (e7e7956c). These core functionality enhancements optimize performance and stability across all supported AI providers.


### 🚨 Breaking Changes

⚠️ **Important**: This release contains breaking changes that may require code updates.

- **llm**: add per-request timeout support `e7e7956c`

## [0.15.2] - 2026-04-21

### 📋 Release Summary

This update introduces a redesigned sampling system that enables model-specific parameters and top_k support for providers like Together AI (1aec7419, 2789ffaf, f9baccc7, a587e054). System reliability is further enhanced with automatic client recovery during connection errors and optimized resource management across providers (afcd20a6, 8c7f2d89).


### 🚨 Breaking Changes

⚠️ **Important**: This release contains breaking changes that may require code updates.

- **llm**: support provider sampling parameters `1aec7419`

### ✨ New Features & Enhancements

- **llm**: add top_k and Together sampling support `2789ffaf`
- **llm**: add model-specific sampling support `f9baccc7`

### 🔧 Improvements & Optimizations

- **moonshot**: use shared http client `8c7f2d89`
- **llm**: redesign sampling support `a587e054`

### 🐛 Bug Fixes & Stability

- **llm**: refresh client on connection errors `afcd20a6`

## [0.15.1] - 2026-04-17

### 📋 Release Summary

This release expands model support to include Moonshot kimi-k2.6, Claude 4.7, Gemini 3.1, and GPT-5.3 (8f2d5c56, 23d1517f). Core performance and stability are further enhanced through optimized updates to the candle, hf-hub, and async crate ecosystems (dd5c2537, 0f69d51f).


### ✨ New Features & Enhancements

- **moonshot**: add kimi-k2.6 model support `8f2d5c56`
- **llm**: add Claude 4.7, Gemini 3.1, GPT-5.3 `23d1517f`

### 🔄 Other Changes

2 maintenance, dependency, and tooling updates not listed individually.

## [0.15.0] - 2026-04-11

### 📋 Release Summary

This release enhances cache management with extended TTL support for improved prompt retention and context reuse (719fa94c, 25fb1818, a2d18bb1). New embedding model support includes MPNet and JinaCodeBert, expanding model flexibility for diverse use cases (ae22ff9f, f93efaa0).


### ✨ New Features & Enhancements

- **llm**: add use_long_cache parameter for extended prompt cache retention `719fa94c`
- **anthropic**: add extended cache TTL support `25fb1818`
- **embedding**: add MPNet model support `ae22ff9f`
- **embedding**: add JinaCodeBert QK-post-norm support `f93efaa0`

### 🔧 Improvements & Optimizations

- **embedding**: add JinaCodeBert detection and embedding tests `93395a28`

### 🐛 Bug Fixes & Stability

- **anthropic**: use system message cache TTL when set `a2d18bb1`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.14.0] - 2026-04-09

### 📋 Release Summary

This release adds RoBERTa and XLM-RoBERTa embedding models, expanding supported embedding options. Additionally, JSON schema format handling has been improved for better system compatibility.


### ✨ New Features & Enhancements

- **embedding**: add RoBERTa/XLM-RoBERTa support `08b8c97a`

### 🐛 Bug Fixes & Stability

- **llm**: add missing name field to JSON schema format `9ae86184`

## [0.13.4] - 2026-04-07

### 📋 Release Summary

This release includes internal improvements to model capability handling for more reliable multi-provider AI interactions, along with updated documentation.


### 🔧 Improvements & Optimizations

- **llm**: centralize model capability lookup `92da1004`

## [0.13.3] - 2026-04-06

### 📋 Release Summary

This release significantly expands model support with new Grok, Kimi, Mistral, GLM-5.1, Gemma-4, and Kimi-K2 models across multiple providers (922b1d38, 1c9c5a3c). Google provider now includes lazy model discovery and real-time pricing for improved cost transparency (dc0fdccd).


### ✨ New Features & Enhancements

- **google**: add lazy model discovery and real pricing `dc0fdccd`
- **zai**: add GLM-5.1, Gemma-4, Kimi-K2 models `1c9c5a3c`
- **llm**: add Grok, Kimi, and Mistral models `922b1d38`

### 🔄 Other Changes

1 maintenance, dependency, and tooling update not listed individually.

## [0.13.2] - 2026-03-31

### 📋 Release Summary

This release improves pricing reliability with enhanced fallback handling for provider pricing and updates all provider rates to March 2026 (f54bb20e, cf8ad0c7).


### ✨ New Features & Enhancements

- **llm**: add reference pricing fallback for providers `f54bb20e`

### 🔧 Improvements & Optimizations

- **llm**: update provider pricing to March 2026 rates `cf8ad0c7`

## [0.13.1] - 2026-03-28

### 📋 Release Summary

This release adds hardware acceleration and image processing capabilities for faster, richer AI workflows (ac41f4cf). Under-the-hood updates streamline dependencies and CI, ensuring quicker, more reliable updates with no action required on your part (cf8d4280, 25d54055).


### ✨ New Features & Enhancements

- **build**: add hardware acceleration and image processing support `ac41f4cf`

### 🔄 Other Changes

2 maintenance, dependency, and tooling updates not listed individually.

## [0.13.0] - 2026-03-25

### 📋 Release Summary

This release adds Together AI as a new provider for both chat and embedding models, giving you more choice and competitive pricing. Images and videos can now be sent alongside text when using any OpenAI-compatible endpoint.


### ✨ New Features & Enhancements

- **together**: add Together AI provider for LLM and embedding `cd56d1ab`
- **openai_compat**: add multimodal support for images and videos `c7357eb4`

### 📚 Documentation & Examples

- add Together AI and OctoHub provider support `3bf459a5`

### 📊 Release Summary

**Total commits**: 3 across 2 categories

✨ **2** new features - *Enhanced functionality*
📚 **1** documentation update - *Better developer experience*

## [0.12.2] - 2026-03-25

### 📋 Release Summary

This release improves response reliability by adding performance monitoring to DeepSeek and Moonshot providers, ensuring more consistent AI interactions.


### 🐛 Bug Fixes & Stability

- **llm**: add request timing metrics to deepseek and moonshot providers `6ff4cb91`

### 📊 Release Summary

**Total commits**: 1 across 1 categories

🐛 **1** bug fix - *Improved stability*

## [0.12.1] - 2026-03-23

### 📋 Release Summary

This release adds automatic cost tracking for OpenRouter usage, giving users real-time visibility into their AI spending.


### ✨ New Features & Enhancements

- **openrouter**: capture cost field from usage response `8b20af51`

### 📊 Release Summary

**Total commits**: 1 across 1 categories

✨ **1** new feature - *Enhanced functionality*

## [0.12.0] - 2026-03-23

### 📋 Release Summary

This release introduces OctoHub, a new AI provider that brings both chat and embedding capabilities to the library (83bc4858, d22adc32, 61d06e3c). Users can now access additional AI models through OctoHub while maintaining the same simple interface for conversations and text embeddings.


### ✨ New Features & Enhancements

- **octohub**: add standalone Responses API client implementation `83bc4858`
- **embedding**: add OctoHub provider support `d22adc32`
- **llm**: add OctoHub provider support `61d06e3c`

### 🐛 Bug Fixes & Stability

- **octohub**: handle single and batch embedding response formats separately `48afd110`

### 🔄 Other Changes

- update dependencies `4d7d2b04`

### 📊 Release Summary

**Total commits**: 5 across 3 categories

✨ **3** new features - *Enhanced functionality*
🐛 **1** bug fix - *Improved stability*
🔄 **1** other change - *Maintenance & tooling*

## [0.11.0] - 2026-03-21

### 📋 Release Summary

This release adds support for multiple HuggingFace embedding architectures, letting you use a wider range of models without extra setup (e5eac966). Several fixes improve batch embedding accuracy and ensure Qwen2/Qwen3 models load correctly (bd446fd5, a5da5ea1, f0676607).


### ✨ New Features & Enhancements

- **embedding**: add multi-architecture support for HuggingFace models `e5eac966`

### 🐛 Bug Fixes & Stability

- **huggingface**: add model prefix for Qwen2/Qwen3 tensor loading `bd446fd5`
- **embedding**: use broadcast_div for shape compatibility `a5da5ea1`
- **embedding**: correct mean pooling mask broadcasting for batch processing `f0676607`

### 🔄 Other Changes

- **deps**: bump rustls-webpki from 0.103.9 to 0.103.10 `2013f610`

### 📊 Release Summary

**Total commits**: 5 across 3 categories

✨ **1** new feature - *Enhanced functionality*
🐛 **3** bug fixes - *Improved stability*
🔄 **1** other change - *Maintenance & tooling*

## [0.10.6] - 2026-03-18

### 📋 Release Summary

This release updates pricing data to March 2026 and corrects cached pricing values, ensuring accurate cost tracking across all supported providers.


### 🐛 Bug Fixes & Stability

- **pricing**: correct cache pricing values in tests `8a85b4d1`
- **llm**: update pricing data to March 2026 `55b99cea`

### 🔄 Other Changes

- update dependencies `4dde9ebb`

### 📊 Release Summary

**Total commits**: 3 across 2 categories

🐛 **2** bug fixes - *Improved stability*
🔄 **1** other change - *Maintenance & tooling*

## [0.10.5] - 2026-03-17

### 📋 Release Summary

This release improves connection reliability and resource efficiency for all AI provider interactions.


### 🐛 Bug Fixes & Stability

- **http**: add tcp keepalive and pool idle timeout to shared client `fba0963e`

### 📊 Release Summary

**Total commits**: 1 across 1 categories

🐛 **1** bug fix - *Improved stability*

## [0.10.4] - 2026-03-13

### 📋 Release Summary

This release improves authentication reliability and system compatibility. The Google provider now uses a more robust authentication method, and Windows system dependencies have been updated for better stability.


### 🔧 Improvements & Optimizations

- **google**: replace google-jwt-auth with jsonwebtoken `40823d2a`

### 🔄 Other Changes

- **deps**: downgrade windows-sys from 0.61.2 to 0.59.0 `3251d654`

### 📊 Release Summary

**Total commits**: 2 across 2 categories

🔧 **1** improvement - *Better performance & code quality*
🔄 **1** other change - *Maintenance & tooling*

## [0.10.3] - 2026-03-10

### 📋 Release Summary

This release improves performance and reliability across the library. Core optimizations include more efficient provider connections and streamlined resource management (0878ccae).


### 🔧 Improvements & Optimizations

- **llm**: replace per-request Client with shared instance `0878ccae`

### 🔄 Other Changes

- **build**: resolve Windows build failures and CI configuration" `49be6fb8`

### 📊 Release Summary

**Total commits**: 2 across 2 categories

🔧 **1** improvement - *Better performance & code quality*
🔄 **1** other change - *Maintenance & tooling*

## [0.10.2] - 2026-03-08

### 📋 Release Summary

This release resolves Windows compatibility issues and ensures reliable builds across all platforms (5c1803b1). Dependency updates enhance overall stability and performance (06f0a237).


### 🐛 Bug Fixes & Stability

- **build**: resolve Windows build failures and CI configuration `5c1803b1`

### 🔄 Other Changes

- update dependencies `06f0a237`

### 📊 Release Summary

**Total commits**: 2 across 2 categories

🐛 **1** bug fix - *Improved stability*
🔄 **1** other change - *Maintenance & tooling*

## [0.10.1] - 2026-03-06

### 📋 Release Summary

This release expands embedding capabilities with OpenRouter provider support and delivers more reliable model availability through live API integration (839ad88e, 08db93d4).


### ✨ New Features & Enhancements

- **embedding**: add OpenRouter provider `839ad88e`

### 🔧 Improvements & Optimizations

- **openrouter**: replace hardcoded model list with live API fetch `08db93d4`

### 📊 Release Summary

**Total commits**: 2 across 2 categories

✨ **1** new feature - *Enhanced functionality*
🔧 **1** improvement - *Better performance & code quality*

## [0.10.0] - 2026-03-05

### 📋 Release Summary

This release expands reranking capabilities with new Mixedbread, HuggingFace, and Cohere v4 providers (f75d35d2). Multiple provider integrations are now more reliable with fixes for structured outputs and API compatibility across Minimax, Moonshot, Ollama, and Voyage (5366a204, b8bd46aa, 77512136, 6d551189).


### ✨ New Features & Enhancements

- **reranker**: add Mixedbread, HuggingFace providers and Cohere v4 `f75d35d2`

### 🐛 Bug Fixes & Stability

- **minimax**: correct structured output support test `5366a204`
- **minimax**: correct structured output support flag `b8bd46aa`
- **llm**: correct schema handling for Moonshot and Ollama providers `77512136`
- **voyage**: adapt to new API response structure `6d551189`

### 🔄 Other Changes

- update dependencies `f67e17f2`
- update dependencies `5e162605`

### 📊 Release Summary

**Total commits**: 7 across 3 categories

✨ **1** new feature - *Enhanced functionality*
🐛 **4** bug fixes - *Improved stability*
🔄 **2** other changes - *Maintenance & tooling*

## [0.9.3] - 2026-02-19

### 📋 Release Summary

This release improves reliability with automatic retry logic for network issues and delivers faster embedding performance through optimized processing. Provider management has been streamlined for better efficiency.


### 🔧 Improvements & Optimizations

- **providers**: extract cache and tool utilities `9d5939a9`
- **embedding**: optimize tokenizer and parsing logic `8bd33aaf`

### 🐛 Bug Fixes & Stability

- **llm**: add retry logic for HTTP errors `378054ae`

### 📊 Release Summary

**Total commits**: 3 across 2 categories

🔧 **2** improvements - *Better performance & code quality*
🐛 **1** bug fix - *Improved stability*

## [0.9.2] - 2026-02-18

### 📋 Release Summary

This release corrects pricing for GLM-4.7 flash models, ensuring they are now recognized as free across all supported providers.


### 🐛 Bug Fixes & Stability

- **zai**: set GLM-4.7 flash models to free pricing `9ca66b0a`

### 📊 Release Summary

**Total commits**: 1 across 1 categories

🐛 **1** bug fix - *Improved stability*

## [0.9.1] - 2026-02-15

### 📋 Release Summary

This release adds support for zero-cost proxy providers, allowing seamless integration with services that don’t charge per request.


### ✨ New Features & Enhancements

- **llm**: add zero pricing for proxy providers `f4f6d8a9`

### 📊 Release Summary

**Total commits**: 1 across 1 categories

✨ **1** new feature - *Enhanced functionality*

## [0.9.0] - 2026-02-15

### 📋 Release Summary

This release expands AI provider support with Google Vertex AI, Amazon Bedrock, Cerebras AI, and Ollama integrations, plus video capabilities for OpenRouter and Kimi K2.5 (cdb22f47, 6346769b, 6de74c29, 5e5cd014, d0a742b0). Token counting accuracy and model compatibility are improved across Anthropic, Moonshot, and ZAI providers (e6585b41, c2c14ce2, 7d6f693b, 46a52427).


### ✨ New Features & Enhancements

- **llm**: add video support to openrouter and enable local providers by default `5e5cd014`
- **vision**: enable video attachments for Kimi K2.5 `d0a742b0`
- **providers**: add Google Vertex AI and Amazon Bedrock support `cdb22f47`
- **provider**: add Cerebras AI support `6346769b`
- **llm**: add Ollama provider with OpenAI-compatible endpoint `6de74c29`

### 🐛 Bug Fixes & Stability

- **zai**: estimate reasoning tokens from thinking block `e6585b41`
- **anthropic**: exclude opus 4.6 from temperature and top p support `c2c14ce2`
- **moonshot**: correct field name from input_tokens to prompt_tokens `7d6f693b`
- **doc**: correct URL formatting in rustdoc comments `5ffc4d5f`
- **openai_compat**: resolve clippy warning for or_else usage `6e2166ea`
- **zai**: correct input token counting to exclude cached reads `46a52427`

### 📊 Release Summary

**Total commits**: 11 across 2 categories

✨ **5** new features - *Enhanced functionality*
🐛 **6** bug fixes - *Improved stability*

## [0.8.3] - 2026-02-14

### 📋 Release Summary

This release improves cost tracking accuracy for cached requests and unifies pricing structures across all AI providers (d93c6091, 1359bdf5, c57d862c, f6872ead). Enhanced model validation and updated pre-commit hooks ensure more reliable provider integrations (3bc7ae08, 62a4e00a).


### 🔧 Improvements & Optimizations

- **llm**: unify pricing table to 5-tuple format `c57d862c`
- **llm**: unify pricing structure across providers `f6872ead`
- **llm**: rename prompt_tokens to input_tokens and add cache fields `2f7f6e66`

### 🐛 Bug Fixes & Stability

- **zai**: handle cache read tokens in cost calculation `d93c6091`
- **anthropic**: restore dot notation model aliases `dfb56d78`
- **llm**: correct token calculation logic for cached requests `1359bdf5`

### 🔄 Other Changes

- **release**: 0.8.3" `549abe53`
- **release**: 0.8.3 `371da6c0`
- **pre-commit**: update hooks and model validation `3bc7ae08`
- **pre-commit**: add cargo doc check to precommit hooks `62a4e00a`

### 📊 Release Summary

**Total commits**: 10 across 3 categories

🔧 **3** improvements - *Better performance & code quality*
🐛 **3** bug fixes - *Improved stability*
🔄 **4** other changes - *Maintenance & tooling*

## [0.8.2] - 2026-02-13

### 📋 Release Summary

This release adds MiniMax-M2.5 and the latest February 2026 models with refreshed pricing, expanding your provider choices. All cached-input costs are now tracked accurately, so usage reports and budgets reflect real spend.


### ✨ New Features & Enhancements

- **minimax**: add MiniMax-M2.5 model support with updated pricing `ffe2326c`
- **pricing**: add latest model pricing for Feb 2026 `52b76516`

### 🐛 Bug Fixes & Stability

- **openai**: add cached input pricing and update model support `52a5218f`
- **llm**: correct cached token calculation for providers `b46e3c7d`

### 📊 Release Summary

**Total commits**: 4 across 2 categories

✨ **2** new features - *Enhanced functionality*
🐛 **2** bug fixes - *Improved stability*

## [0.8.1] - 2026-02-11

### 📋 Release Summary

This release improves cost tracking accuracy by fixing token caching calculations for Moonshot and other providers (956423a9, ee7e0094). Enhanced error handling ensures more reliable provider operations (118c6b46).


### 🔧 Improvements & Optimizations

- **openrouter**: replace panics with error handling `118c6b46`

### 🐛 Bug Fixes & Stability

- **moonshot**: fix cached_tokens detection and remove deprecated manual caching `956423a9`
- **llm**: correct cache token calculation for pricing `ee7e0094`

### 📊 Release Summary

**Total commits**: 3 across 2 categories

🔧 **1** improvement - *Better performance & code quality*
🐛 **2** bug fixes - *Improved stability*

## [0.8.0] - 2026-02-10

### 📋 Release Summary

This release adds comprehensive Moonshot AI provider support with pricing, context caching, and reasoning capabilities for advanced thinking models (ee8c7233, 23285017, 622f9bf5, 5b3150a1). All providers now include model pricing support for better cost tracking and transparency (56fec226, 3ff3d62f). Documentation has been expanded with new provider guides and enhanced reranking/thinking support details (534f8f94, f21a41a9).


### ✨ New Features & Enhancements

- **moonshot**: add new model pricing and support `ee8c7233`
- **moonshot**: add context caching support `23285017`
- **llm**: add pricing function to minimax, moonshot, and zai providers `56fec226`
- **moonshot**: add reasoning_content support for kimi-k2.5 thinking mode `622f9bf5`
- **pricing**: add model pricing support to all providers `3ff3d62f`
- **providers**: add Moonshot AI provider support `5b3150a1`

### 📚 Documentation & Examples

- expand reranking and thinking support documentation `534f8a94`
- add Moonshot, Cohere, Jina, FastEmbed providers `f21a41a9`

### 🔄 Other Changes

- **ci**: remove disk space cleanup step `31de438c`
- **ci**: use v10 version of maximize-build-space `68dfba39`
- bump Rust version to 1.92.0 `6a2b74e2`
- remove redundant cargo clean step `5951d57d`
- remove CARGO_TARGET_DIR environment variable `25d339be`
- **coverage**: fix tarpaulin configuration for CI `7799dda2`
- **deps**: update deps versions `2464c2eb`

### 📊 Release Summary

**Total commits**: 15 across 3 categories

✨ **6** new features - *Enhanced functionality*
📚 **2** documentation updates - *Better developer experience*
🔄 **7** other changes - *Maintenance & tooling*

## [0.7.0] - 2026-02-03

### 📋 Release Summary

This release introduces cross-encoder reranking capabilities with new provider support for Cohere, Jina, and FastEmbed. A bug fix replaces a deprecated FastEmbed model with updated API syntax. Documentation and tests accompany the new reranking functionality.


### ✨ New Features & Enhancements

- **reranker**: add Cohere, Jina, and FastEmbed providers `6a940561`
- **reranker**: add cross-encoder reranking module `3d3edd32`

### 🐛 Bug Fixes & Stability

- **fastembed**: replace deprecated model and fix API syntax `b6a2cb72`

### 📚 Documentation & Examples

- add reranker docs and reorganize file order `8382acd4`

### 🔄 Other Changes

- test(reranker): make provider tests resilient in CI `55191b94`

### 📊 Release Summary

**Total commits**: 5 across 4 categories

✨ **2** new features - *Enhanced functionality*
🐛 **1** bug fix - *Improved stability*
📚 **1** documentation update - *Better developer experience*
🔄 **1** other change - *Maintenance & tooling*

## [0.6.0] - 2026-02-01

### 📋 Release Summary

This release expands multi-provider support with new Codex AI integration and local LLM capabilities, along with enhanced DeepSeek reasoning content features. Additional improvements include provider cancellation support and updated embedding model documentation.


### ✨ New Features & Enhancements

- **providers**: add Codex AI and fix DeepSeek reasoning_content `1c315e7f`
- **deepseek**: add reasoning content support `98497c54`
- **factory**: add local LLM provider support `9608f6d1`

### 🔧 Improvements & Optimizations

- **llm**: add cancellation support to providers `6cd2183d`
- **llm**: rename codex to cli provider `23054c48`

### 📚 Documentation & Examples

- **embedding**: document model dimensions and specs `39dd6a15`

### 📊 Release Summary

**Total commits**: 6 across 3 categories

✨ **3** new features - *Enhanced functionality*
🔧 **2** improvements - *Better performance & code quality*
📚 **1** documentation update - *Better developer experience*

## [0.5.1] - 2026-01-22

### 📋 Release Summary

This release enhances multi-provider support with improved thinking block parsing capabilities across providers (60010513, 8e66dc2c), and standardizes response field naming for a more consistent API experience (1c9be4e0).


### ✨ New Features & Enhancements

- **anthropic**: add thinking block parsing support `60010513`

### 🔧 Improvements & Optimizations

- **llm**: rename response_id fields to id `1c9be4e0`

### 🐛 Bug Fixes & Stability

- **zai**: handle thinking parsing for zai provider `8e66dc2c`

### 📊 Release Summary

**Total commits**: 3 across 3 categories

✨ **1** new feature - *Enhanced functionality*
🔧 **1** improvement - *Better performance & code quality*
🐛 **1** bug fix - *Improved stability*

## [0.5.0] - 2026-01-21

### 📋 Release Summary

This release enhances cost tracking with cache token pricing support for OpenAI and improves ZAI provider reliability through better model matching and documentation fixes. General improvements include updated OAuth documentation and cross-provider consistency enhancements.


### ✨ New Features & Enhancements

- **openai**: add cache token pricing for cost calculation `35723c98`

### 🔧 Improvements & Optimizations

- **providers**: add response_id across providers `9a754138`

### 🐛 Bug Fixes & Stability

- **llm/providers/zai**: format URL in documentation comment `95e226bf`
- **zai**: case-insensitive model matching `9c2b0053`

### 📚 Documentation & Examples

- update OAuth and provider support documentation `444b7b17`

### 📊 Release Summary

**Total commits**: 5 across 4 categories

✨ **1** new feature - *Enhanced functionality*
🔧 **1** improvement - *Better performance & code quality*
🐛 **2** bug fixes - *Improved stability*
📚 **1** documentation update - *Better developer experience*

## [0.4.2] - 2026-01-17

### 📋 Release Summary

Several bug fixes improve multi-provider functionality, including case-insensitive model name matching, fixed tool call argument handling for Zai, and structured output support for Minimax (bd85bc7c, 42da256b, 7723a7c9).


### 🐛 Bug Fixes & Stability

- **providers**: add case-insensitive model name matching `bd85bc7c`
- **zai**: fix argument handling for tool calls `42da256b`
- **minimax**: enable structured output support `7723a7c9`

### 📊 Release Summary

**Total commits**: 3 across 1 categories

🐛 **3** bug fixes - *Improved stability*

## [0.4.1] - 2026-01-13

### 📋 Release Summary

This release improves temperature and top_p parameter accuracy for consistent model inference (a7a9bac3) and updates reqwest to 0.13.1 for enhanced security and performance (c015ac94).


### 🐛 Bug Fixes & Stability

- **zai**: fix temperature and top_p precision `a7a9bac3`

### 🔄 Other Changes

- **deps**: update reqwest to 0.13.1 `c015ac94`

### 📊 Release Summary

**Total commits**: 2 across 2 categories

🐛 **1** bug fix - *Improved stability*
🔄 **1** other change - *Maintenance & tooling*

## [0.4.0] - 2026-01-08

### 📋 Release Summary

This release adds support for Z.ai and MiniMax providers, enhances reasoning token tracking, and introduces configurable API URLs for improved flexibility. Several optimizations improve model performance and stability, including fixes for Z.ai endpoint updates and enhanced thinking extraction for o-series models.


### ✨ New Features & Enhancements

- **openrouter**: support configurable API URL `eceec284`
- **zai**: add configurable API URL support `7ec4b35d`
- **llm**: add reasoning token tracking for providers `588ca7b1`
- **llm**: add thinking extraction for o-series models `cb49d0fd`
- **llm**: add Z.ai provider support `5e4d5899`
- **minimax**: add MiniMax provider support `fe749cef`

### 🐛 Bug Fixes & Stability

- **zai**: update api url endpoint `50f7b28e`

### 📊 Release Summary

**Total commits**: 7 across 2 categories

✨ **6** new features - *Enhanced functionality*
🐛 **1** bug fix - *Improved stability*

## [0.3.0] - 2026-01-07

### 📋 Release Summary

This release introduces enhanced model support with improved authentication and updated pricing for better cost tracking (8b3f2d93, 4904e94e, b08c6eb3). Several bug fixes and optimizations improve system stability, model compatibility, and test reliability (bd22c3fd, 013e5421, 0bb87c1f).


### ✨ New Features & Enhancements

- **openrouter**: add model catalog and mappings `8b3f2d93`
- **llm/auth**: prefer OAuth over API keys `4904e94e`

### 🐛 Bug Fixes & Stability

- **anthropic**: disable temp for haiku/opus `bd22c3fd`
- **pricing**: update model pricing & context `b08c6eb3`

### 🔄 Other Changes

- add serial test annotations to provider tests `013e5421`
- **openai**: update model list and pricing `0bb87c1f`

### 📊 Release Summary

**Total commits**: 6 across 3 categories

✨ **2** new features - *Enhanced functionality*
🐛 **2** bug fixes - *Improved stability*
🔄 **2** other changes - *Maintenance & tooling*

## [0.2.0] - 2025-11-29

### 📋 Release Summary

This release enhances LLM interoperability and reasoning traceability by converting model calls to a generic tool format and preserving Gemini thought signatures (7646e363, 620667c4). Core and documentation updates improve multi-provider workflows, making integration and debugging smoother for users.


### ✨ New Features & Enhancements

- **llm**: add conversion to GenericToolCall `7646e363`
- **llm**: preserve Gemini thought signatures `620667c4`

### 📊 Release Summary

**Total commits**: 2 across 1 categories

✨ **2** new features - *Enhanced functionality*

All notable changes to this project will be documented in this file.

## [0.1.0] - 2025-11-22

### 📋 Release Summary

This release adds multi-tool support and introduces new AI models including Gemini 3, GPT-5.1, and Claude Sonnet 4.5 with updated pricing details (baac12cd, 205c2e76, f917b001). It also expands embedding capabilities with a HuggingFace provider for local models and enhances output handling with structured JSON validation (40b4d50f, d15982fa). Additional improvements include unified pricing updates, API rate limit headers, and enriched provider integrations, alongside several bug fixes that enhance pricing accuracy, caching, and usage tracking for a more reliable user experience (bfc1cca8, 3a2ec8a8, e740c244).


### ✨ New Features & Enhancements

- **docs**: add tool calling example with multi-tool support `baac12cd`
- **llm**: add Gemini 3 and GPT-5.1 models with pricing and context tokens `205c2e76`
- **llm**: add pricing entry for gpt-5-codex model `a3bf7892`
- **llm**: add support for claude-sonnet-4-5 model pricing and temp check `f917b001`
- **embedding**: add HuggingFace provider with local model support `40b4d50f`
- **core**: add structured output support with JSON and schema validation `d15982fa`
- **deepseek**: unify pricing and update provider integration `6346a18e`
- **providers**: add rate limit headers to API responses `7efeb3b1`
- **openrouter**: set app title and referer via environment variables `79f54ffa`
- **octolib**: add initial multi-provider AI library `d6611301`

### 🔧 Improvements & Optimizations

- **embedding**: remove legacy provider parsing fallback `1b81d3fc`
- **embedding**: simplify API and remove config struct `99f3f4e7`
- **amazon**: update Bedrock provider and model support `43d68713`
- **llm**: reorganize modules under llm namespace `af7f02d0`
- **tool_calls**: unify tool call format and handling `1fbb94b3`
- **providers**: format openrouter.rs with cargo fmt `8f2de3e1`
- **core**: restructure modules and unify provider strategies `0679c3ff`

### 🐛 Bug Fixes & Stability

- resolve clippy warnings and test issues `ac9e9d53`
- **llm**: update Anthropic, DeepSeek, and Google pricing models `bfc1cca8`
- **cache**: correct Anthropic and OpenAI cache cost logic `525924c8`
- **deepseek**: avoid double consume of response for logging `3a2ec8a8`
- **openrouter**: add missing parameters and usage tracking `e740c244`
- **openai**: correct tool call handling in message conversion `7b37834d`
- **anthropic**: exclude opus-4-1 from temperature and top_p support `4aa7e701`

### 📚 Documentation & Examples

- add comprehensive Octolib development instructions `c7412c62`

### 🔄 Other Changes

- disable ONNX tests on Windows due to failures `6186ec3b`
- **ci**: run tests only without default features `b0ccaab8`
- **ci**: add GitHub release workflow `b480aa12`
- **deps**: update candle libs to 0.9.2-alpha `5c84ab47`
- **deps**: update and consolidate dependency versions `0473a070`
- **license**: add Apache 2.0 license file `99319e53`

### 📊 Release Summary

**Total commits**: 31 across 5 categories

✨ **10** new features - *Enhanced functionality*
🔧 **7** improvements - *Better performance & code quality*
🐛 **7** bug fixes - *Improved stability*
📚 **1** documentation update - *Better developer experience*
🔄 **6** other changes - *Maintenance & tooling*
