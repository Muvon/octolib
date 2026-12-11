// Copyright 2026 Muvon Un Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Large Language Model (LLM) functionality
//!
//! This module contains all LLM-related functionality including providers,
//! chat completion, tool calls, and configuration.

pub mod account;
pub mod config;
pub mod factory;
pub mod providers;
pub mod reference_capabilities;
pub mod reference_models;
pub mod reference_pricing;
pub mod retry;
pub mod schema_enforcement;
pub(crate) mod settings;
pub mod strategies;
pub mod tool_calls;
pub mod traits;
pub mod types;
pub mod utils;

// Re-export main types and traits for easy access
pub use account::{AccountCredential, AccountCredentialError, AccountProvider};
pub use config::{CacheConfig, CacheTTL, CacheType};
pub use factory::{ProviderFactory, ProviderSetupInfo};
pub use reference_models::{ModelCapabilities, ModelProperties};
pub use retry::{RetryEvent, RetryObserver};
pub use schema_enforcement::chat_completion_enforced;
pub use strategies::{ModelLimits, ProviderStrategy, StrategyFactory, ToolResult};
pub use tool_calls::{GenericToolCall, ProviderToolCalls};
pub use traits::{AiProvider, KeepalivePolicy};
pub use types::{
	CacheMode, ChatCompletionParams, ChatGptTransport, FunctionDefinition, ImageAttachment, ImageData, Message,
	MessageBuilder, ModelPricing, OctoHubTransport, OutputFormat, ProviderExchange, ProviderResponse, ReasoningEffort,
	ResponseMode, SourceType, StructuredOutputRequest, ThinkingBlock, TokenUsage, ToolCall, ToolChoice,
	ToolResultStatus, VideoAttachment, VideoData, WaitTool,
};

// Re-export all provider implementations
pub use providers::set_user_agent;
pub use providers::{
	AlibabaProvider, AmazonBedrockProvider, AnthropicProvider, BytePlusProvider, CerebrasProvider, CliProvider,
	CloudflareWorkersAiProvider, DeepSeekProvider, FireworksProvider, GoogleStudioProvider, GoogleVertexProvider,
	GroqProvider, IsoquantProvider, LocalProvider, MetaProvider, MinimaxProvider, MoonshotProvider, OctoHubProvider,
	OllamaProvider, OpenAiProvider, OpenRouterProvider, ReflectionProvider, TogetherProvider, WebWrightProvider,
	XaiProvider, ZaiProvider,
};
