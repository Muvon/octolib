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

//! Reference model properties for well-known models across providers.
//!
//! This module is the single source of truth for model-level facts that are
//! independent of a concrete provider route: capabilities, context windows,
//! and baseline cloud-equivalent pricing. Provider-specific pricing tables
//! still live with their providers when those rates are authoritative.

use crate::llm::types::ModelPricing;
use crate::llm::utils::{gemini_pricing_at, normalize_model_name, sanitize_model_name, GeminiApi};

/// Capabilities for a well-known model, looked up from the reference table.
#[derive(Debug, Clone, Copy)]
pub struct ModelCapabilities {
	pub vision: bool,
	pub video: bool,
	pub structured_output: bool,
	pub max_input_tokens: usize,
}

/// All known reference properties for a matching model pattern.
#[derive(Debug, Clone, Copy)]
pub struct ModelProperties {
	pub capability_pattern: Option<&'static str>,
	pub pricing_pattern: Option<&'static str>,
	pub capabilities: Option<ModelCapabilities>,
	pub pricing: Option<ModelPricing>,
}

#[derive(Debug, Clone, Copy)]
struct ReferenceModelEntry {
	pattern: &'static str,
	capabilities: Option<ModelCapabilities>,
	pricing: Option<ModelPricing>,
}

const fn caps(
	vision: bool,
	video: bool,
	structured_output: bool,
	max_input_tokens: usize,
) -> Option<ModelCapabilities> {
	Some(ModelCapabilities {
		vision,
		video,
		structured_output,
		max_input_tokens,
	})
}

const fn pricing(
	input_price_per_1m: f64,
	output_price_per_1m: f64,
	cache_write_price_per_1m: f64,
	cache_read_price_per_1m: f64,
) -> Option<ModelPricing> {
	Some(ModelPricing {
		input_price_per_1m,
		output_price_per_1m,
		cache_write_price_per_1m,
		cache_read_price_per_1m,
	})
}

/// Unified reference table. Entries are sorted by pattern specificity so
/// substring matching resolves aliases such as `gpt-4o-mini` before `gpt-4o`.
const REFERENCE_MODELS: &[ReferenceModelEntry] = &[
	ReferenceModelEntry {
		// OpenRouter /api/v1/models, 2026-12-22.
		pattern: "subq-savant-1.5",
		capabilities: caps(true, false, true, 4_194_304),
		pricing: pricing(0.05, 0.25, 0.05, 0.005),
	},
	// December 19, 2026: OpenRouter /api/v1/models. A catalog entry with no
	// cache rate bills cache tokens at the input rate.
	ReferenceModelEntry {
		// Gemini Helium, also behind OpenRouter's `~google/gemini-helium-latest`
		// alias. Matches providers/google_vertex.rs
		pattern: "gemini-helium",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(1.50, 7.50, 1.50, 0.075),
	},
	ReferenceModelEntry {
		// Google's second id for Gemini Helium: see `TWINS`.
		pattern: "gemini-4-helium",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(1.50, 7.50, 1.50, 0.075),
	},
	ReferenceModelEntry {
		pattern: "intellect-4",
		capabilities: caps(false, false, true, 1_048_576),
		pricing: pricing(0.10, 0.40, 0.10, 0.01),
	},
	ReferenceModelEntry {
		// Mistral's list (https://mistral.ai/pricing/api/, read Dec 26, 2026).
		pattern: "mistral-5-flash",
		capabilities: caps(true, false, true, 1_048_576),
		pricing: pricing(0.21, 0.60, 0.21, 0.025),
	},
	ReferenceModelEntry {
		pattern: "mistral-5-nano",
		capabilities: caps(true, false, true, 1_048_576),
		pricing: pricing(0.105, 0.30, 0.105, 0.0125),
	},
	ReferenceModelEntry {
		pattern: "nex-ic",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.60, 2.40, 0.60, 0.012),
	},
	ReferenceModelEntry {
		// The catalog lists no `response_format` support, and the route answered
		// 400 to both `json_schema` and `json_object` (live, 2026-12-19).
		pattern: "juice-1",
		capabilities: caps(true, false, false, 32_000),
		pricing: pricing(4.00, 22.00, 4.00, 4.00),
	},
	ReferenceModelEntry {
		pattern: "toolcall-fast:free",
		capabilities: caps(false, false, false, 100_000),
		pricing: pricing(0.0, 0.0, 0.0, 0.0),
	},
	ReferenceModelEntry {
		pattern: "toolcall-fast",
		capabilities: caps(false, false, false, 100_000),
		pricing: pricing(0.04, 0.0, 0.04, 0.04),
	},
	// December 4, 2026: OpenRouter /api/v1/models (including its moving ~ aliases),
	// Bedrock global CRIS for Ergo, and OpenCode Zen for flint-40b-free.
	ReferenceModelEntry {
		pattern: "daisyrose-27b",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.20, 2.50, 0.20, 0.05),
	},
	ReferenceModelEntry {
		pattern: "ling-3.2-air",
		capabilities: caps(true, false, false, 262_144),
		pricing: pricing(0.50, 1.00, 0.50, 0.05),
	},
	ReferenceModelEntry {
		pattern: "lingsante-3.1-air-vl",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.12, 0.36, 0.12, 0.024),
	},
	ReferenceModelEntry {
		pattern: "pixtral-large-2502",
		capabilities: caps(true, false, false, 128_000),
		pricing: pricing(2.00, 6.00, 2.00, 2.00),
	},
	ReferenceModelEntry {
		pattern: "solar-pro-4-contributor",
		capabilities: caps(false, false, true, 524_288),
		pricing: pricing(0.09, 0.36, 0.09, 0.018),
	},
	ReferenceModelEntry {
		pattern: "solar-mini-4-5",
		capabilities: caps(false, false, true, 524_288),
		pricing: pricing(0.03, 0.12, 0.03, 0.003),
	},
	ReferenceModelEntry {
		pattern: "mimo-v2.6-flash-mopd",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.50, 1.00, 0.50, 0.05),
	},
	ReferenceModelEntry {
		pattern: "flint-v1.1:free",
		capabilities: caps(false, false, false, 262_144),
		pricing: pricing(0.0, 0.0, 0.0, 0.0),
	},
	ReferenceModelEntry {
		pattern: "flint-latest:free",
		capabilities: caps(false, false, false, 262_144),
		pricing: pricing(0.0, 0.0, 0.0, 0.0),
	},
	ReferenceModelEntry {
		pattern: "flint-40b-free",
		capabilities: caps(false, false, false, 262_144),
		pricing: pricing(0.0, 0.0, 0.0, 0.0),
	},
	ReferenceModelEntry {
		pattern: "toolcall:free",
		capabilities: caps(false, false, false, 1_000_000),
		pricing: pricing(0.0, 0.0, 0.0, 0.0),
	},
	ReferenceModelEntry {
		pattern: "ergo-1.0",
		capabilities: caps(false, false, true, 1_048_576),
		pricing: pricing(1.00, 3.00, 1.25, 0.03),
	},
	ReferenceModelEntry {
		pattern: "ergo",
		capabilities: caps(false, false, true, 1_048_576),
		pricing: pricing(1.00, 3.00, 1.25, 0.03),
	},
	ReferenceModelEntry {
		pattern: "gemini-hydrogen-latest",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(1.50, 7.50, 1.0 / 12.0, 0.075),
	},
	ReferenceModelEntry {
		pattern: "gemini-carbon-latest",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(4.00, 20.00, 0.375, 0.20),
	},
	ReferenceModelEntry {
		pattern: "gemini-neon-latest",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(3.00, 15.00, 1.0 / 12.0, 0.15),
	},
	ReferenceModelEntry {
		pattern: "kimi-pro-latest",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.30, 8.00, 0.30, 0.15),
	},
	// Dec 5, 2026: OpenRouter ~ aliases and catalog additions, OpenAI vertical models
	// (maker pricing, openai.rs), Alibaba list prices and OpenCode Go.
	ReferenceModelEntry {
		pattern: "gpt-astra-latest",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(8.00, 40.00, 10.00, 0.40),
	},
	ReferenceModelEntry {
		pattern: "gpt-sol-latest",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(2.00, 10.00, 2.50, 0.10),
	},
	ReferenceModelEntry {
		pattern: "gpt-terra-latest",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(1.00, 5.00, 1.25, 0.05),
	},
	ReferenceModelEntry {
		pattern: "gpt-luna-latest",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(0.10, 0.50, 0.125, 0.01),
	},
	ReferenceModelEntry {
		// OpenRouter's moving alias for DeepSeek's Pro tier. It bills V4 Pro's
		// peak/off-peak card there (catalog, 2026-12-16): peak rates as the static
		// baseline, off-peak is half.
		pattern: "deepseek-pro-latest",
		capabilities: caps(false, false, true, 1_048_576),
		pricing: pricing(1.32, 3.96, 1.32, 0.044),
	},
	ReferenceModelEntry {
		// Vertical GPT-6 models at OpenAI's rates (matches providers/openai.rs).
		// The -law and -healthcare variants must precede the base astra/sol rows.
		// Text-only, unlike gpt-6-cyber.
		pattern: "gpt-6.2-cyber",
		capabilities: caps(false, false, true, 922_000),
		pricing: pricing(40.00, 200.00, 50.00, 2.00),
	},
	ReferenceModelEntry {
		pattern: "gpt-6-cyber",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(20.00, 100.00, 25.00, 2.00),
	},
	ReferenceModelEntry {
		pattern: "gpt-6-rosalind",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(10.00, 50.00, 12.50, 1.00),
	},
	ReferenceModelEntry {
		pattern: "gpt-6.2-astra-law",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(8.00, 40.00, 10.00, 0.40),
	},
	ReferenceModelEntry {
		pattern: "gpt-6-astra-law",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(10.00, 50.00, 10.00, 1.00),
	},
	ReferenceModelEntry {
		pattern: "gpt-6.2-astra-healthcare",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(8.00, 40.00, 10.00, 0.40),
	},
	ReferenceModelEntry {
		pattern: "gpt-6.2-sol-healthcare",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(2.00, 10.00, 2.50, 0.10),
	},
	ReferenceModelEntry {
		pattern: "gpt-6-astra-healthcare",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(10.00, 50.00, 10.00, 1.00),
	},
	ReferenceModelEntry {
		pattern: "gpt-6.1-sol-healthcare",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(2.00, 10.00, 2.00, 0.10),
	},
	ReferenceModelEntry {
		// DeepSeek V4.1 Flash October 17 snapshot at OpenRouter's catalog rate
		// (2026-12-16). Must precede deepseek-v4.1-flash.
		pattern: "deepseek-v4.1-flash-1017",
		capabilities: caps(true, false, true, 1_048_576),
		pricing: pricing(0.045, 0.25, 0.045, 0.0025),
	},
	ReferenceModelEntry {
		// DeepSeek V4.1 Flash December 14 snapshot, served as `deepseek-flash`:
		// DeepSeek's peak rates as the static baseline, off-peak is half
		// (https://api-docs.deepseek.com/quick_start/pricing, 2026-12-16).
		// Must precede deepseek-v4.1-flash.
		pattern: "deepseek-v4.1-flash-1214",
		capabilities: caps(true, false, true, 1_048_576),
		pricing: pricing(0.3, 1.2, 0.3, 0.006),
	},
	ReferenceModelEntry {
		// Qwen4-35B-A3B: Alibaba international list price; cache read from OpenRouter.
		pattern: "qwen4-35b-a3b",
		capabilities: caps(true, false, true, 1_048_576),
		pricing: pricing(0.06, 0.36, 0.06, 0.003),
	},
	ReferenceModelEntry {
		// Alibaba list price; 32K context, text only, cache hits billed at the
		// implicit-cache rate (model-studio/role-play, 2026-12-05). Must precede
		// qwen-flash.
		pattern: "qwen-flash-character",
		capabilities: caps(false, false, false, 32_768),
		pricing: pricing(0.05, 0.40, 0.05, 0.01),
	},
	ReferenceModelEntry {
		// Baseline from OpenRouter (the :free route is $0 and not listed here).
		pattern: "particle-1",
		capabilities: caps(true, false, true, 1_048_576),
		pricing: pricing(0.07, 0.50, 0.07, 0.03),
	},
	ReferenceModelEntry {
		// Prism ML Ternary Bonsai 2 9B: 262K context, text+image input.
		// Baseline from OpenRouter.
		pattern: "ternary-bonsai-2-9b",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.08, 0.13, 0.08, 0.04),
	},
	ReferenceModelEntry {
		// ScaleDown prompt-compression routes: input-only billing. Baseline from
		// OpenRouter. The vendor path keeps the generic verbs from matching.
		pattern: "scaledown/summarize",
		capabilities: caps(true, false, false, 1_000_000),
		pricing: pricing(0.04, 0.00, 0.04, 0.04),
	},
	ReferenceModelEntry {
		pattern: "scaledown/extract",
		capabilities: caps(true, false, false, 1_000_000),
		pricing: pricing(0.04, 0.00, 0.04, 0.04),
	},
	ReferenceModelEntry {
		// Meituan LongCat 2.5 (Nov 2026): 1M context, text+image input; OpenCode
		// Go catalogue lists structured output nowhere, so it stays false.
		pattern: "longcat-2.5",
		capabilities: caps(true, false, false, 1_000_000),
		pricing: pricing(0.30, 1.20, 0.30, 0.006),
	},
	// Oct 2026 additions: Meta Model API and OpenRouter's public model catalog.
	ReferenceModelEntry {
		pattern: "muse-wonder-1.0",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(4.00, 20.00, 4.00, 0.20),
	},
	ReferenceModelEntry {
		// OpenRouter uses the unversioned name for Meta's Muse Wonder 1.0.
		pattern: "muse-wonder",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(4.00, 20.00, 4.00, 0.20),
	},
	ReferenceModelEntry {
		// Flat at every context length: Muse Ember 1.1 has no long-context rates.
		// Rates: https://dev.meta.ai/docs/pricing-rate-limits (verified Dec 9, 2026).
		// Context window 1,048,576 tokens: https://dev.meta.ai/docs/muse-ember
		// (verified Dec 9, 2026).
		pattern: "muse-ember-1.1",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.07, 0.35, 0.07, 0.002),
	},
	ReferenceModelEntry {
		// Base rate for prompts up to 200K tokens; MetaProvider applies the
		// long-context tier above that.
		pattern: "muse-ember-1.0",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.10, 0.50, 0.10, 0.004),
	},
	ReferenceModelEntry {
		// OpenRouter uses the unversioned name for Meta's Muse Ember 1.0.
		pattern: "muse-ember",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.10, 0.50, 0.10, 0.004),
	},
	// Paper Instruments' models, sold on Fireworks (model pages, Dec 31, 2026).
	ReferenceModelEntry {
		pattern: "ultramarine-1.5-flash",
		capabilities: caps(true, false, true, 1_040_000),
		pricing: pricing(0.30, 1.00, 0.30, 0.03),
	},
	ReferenceModelEntry {
		pattern: "ultramarine-1-flash",
		capabilities: caps(true, false, true, 1_040_000),
		pricing: pricing(0.15, 0.50, 0.15, 0.03),
	},
	ReferenceModelEntry {
		// Open weights hosted by inference providers, not Meta Model API.
		pattern: "muse-spark-open",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(1.25, 4.25, 1.25, 0.15),
	},
	ReferenceModelEntry {
		pattern: "nemotron-3.5-super-vl",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.15, 0.50, 0.15, 0.02),
	},
	ReferenceModelEntry {
		// Liquid LFM 2.5 2.6B (Oct 2026): free routes only, so no baseline price.
		pattern: "lfm-2.5-2.6b",
		capabilities: caps(false, false, true, 65_536),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "lfm-2.5-24b-a2b",
		capabilities: caps(false, false, true, 128_000),
		pricing: pricing(0.05, 0.70, 0.05, 0.025),
	},
	ReferenceModelEntry {
		// Liquid LFM 3 1.7B (Nov 2026): 262K-context text model. Baseline from
		// OpenRouter.
		pattern: "lfm-3-1.7b",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.08, 0.20, 0.08, 0.02),
	},
	ReferenceModelEntry {
		pattern: "step-5-preview",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(1.00, 2.70, 1.00, 0.10),
	},
	ReferenceModelEntry {
		pattern: "step-5",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(1.00, 2.70, 1.00, 0.10),
	},
	ReferenceModelEntry {
		pattern: "moondream3.1-9b-a2b",
		capabilities: caps(true, false, false, 32_000),
		pricing: pricing(0.30, 2.50, 0.30, 0.30),
	},
	ReferenceModelEntry {
		pattern: "moondream3-preview",
		capabilities: caps(true, false, false, 32_000),
		pricing: pricing(0.30, 2.50, 0.30, 0.30),
	},
	ReferenceModelEntry {
		// Amazon Nova 2 Lite via US geo cross-region routing (`us.` model ID
		// prefix): bills 10% above the global tier per the AWS Price List API.
		pattern: "us.amazon.nova-2-lite",
		capabilities: caps(true, true, false, 1_000_000),
		pricing: pricing(0.33, 2.75, 0.00, 0.0825),
	},
	ReferenceModelEntry {
		// Amazon Nova 2 Lite (GA Dec 2025): 1M-context multimodal model on
		// Bedrock; text/image/video input, no structured outputs, free cache
		// writes with $0.075 cache reads (global cross-region tier; the `us.`
		// geo tier above is 10% higher).
		pattern: "nova-2-lite",
		capabilities: caps(true, true, false, 1_000_000),
		pricing: pricing(0.30, 2.50, 0.00, 0.075),
	},
	ReferenceModelEntry {
		// Amazon Nova 2 Pro (Preview): text/image/video/audio input on
		// Bedrock, global cross-region Standard tier (us-east-1). No context
		// window or cache-read rate is published for the preview.
		pattern: "nova-2-pro",
		capabilities: None,
		pricing: pricing(1.25, 10.00, 1.25, 1.25),
	},
	ReferenceModelEntry {
		// Amazon Nova 2 Omni (Preview): text-token rate; audio input bills
		// $1.00 and image output $40.00 per 1M. No published context window.
		pattern: "nova-2-omni",
		capabilities: None,
		pricing: pricing(0.30, 2.50, 0.30, 0.30),
	},
	ReferenceModelEntry {
		// Amazon Nova 2 Sonic: speech-to-speech model with 1M context; text
		// tokens bill at this rate, speech tokens at $3.00/$12.00 per 1M.
		pattern: "nova-2-sonic",
		capabilities: caps(false, false, false, 1_000_000),
		pricing: pricing(0.33, 2.75, 0.33, 0.33),
	},
	ReferenceModelEntry {
		// Amazon Nova Premier: 1M-context multimodal reasoning model; legacy
		// lifecycle (EOL 2026-09-14) but still served and billable.
		pattern: "nova-premier",
		capabilities: caps(true, true, false, 1_000_000),
		pricing: pricing(2.50, 12.50, 0.00, 0.625),
	},
	ReferenceModelEntry {
		// Amazon Nova Pro: 300K-context multimodal model; no structured
		// outputs, free cache writes with $0.20 cache reads.
		pattern: "nova-pro",
		capabilities: caps(true, true, false, 300_000),
		pricing: pricing(0.80, 3.20, 0.00, 0.20),
	},
	ReferenceModelEntry {
		// Amazon Nova Lite: 300K-context multimodal model; no structured
		// outputs, free cache writes with $0.015 cache reads.
		pattern: "nova-lite",
		capabilities: caps(true, true, false, 300_000),
		pricing: pricing(0.06, 0.24, 0.00, 0.015),
	},
	ReferenceModelEntry {
		// Amazon Nova Micro: text-only 128K-context model; no structured
		// outputs, free cache writes with $0.00875 cache reads.
		pattern: "nova-micro",
		capabilities: caps(false, false, false, 128_000),
		pricing: pricing(0.035, 0.14, 0.00, 0.00875),
	},
	ReferenceModelEntry {
		// NVIDIA Nemotron 3 Nano Omni 30B A3B: text/image/video/audio input,
		// 256K context; only a free OpenRouter route exists, so no rate.
		pattern: "nemotron-3-nano-omni-30b-a3b",
		capabilities: caps(true, true, false, 256_000),
		pricing: None,
	},
	ReferenceModelEntry {
		// Bedrock spells Nemotron 3 Super as `nvidia.nemotron-super-3-120b`;
		// us-east-1 on-demand rate, 256K context.
		pattern: "nemotron-super-3-120b",
		capabilities: caps(false, false, false, 262_144),
		pricing: pricing(0.15, 0.65, 0.15, 0.15),
	},
	ReferenceModelEntry {
		// Bedrock NVIDIA Nemotron Nano models (`nvidia.nemotron-nano-*`):
		// us-east-1 Standard tier, no prompt caching.
		pattern: "nemotron-nano-3-30b",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.06, 0.24, 0.06, 0.06),
	},
	ReferenceModelEntry {
		pattern: "nemotron-nano-12b-v2",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.20, 0.60, 0.20, 0.20),
	},
	ReferenceModelEntry {
		pattern: "nemotron-nano-9b-v2",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.06, 0.23, 0.06, 0.06),
	},
	ReferenceModelEntry {
		// NVIDIA Nemotron 3.5 Content Safety: text+image classifier, 131K context.
		pattern: "nemotron-3.5-content-safety",
		capabilities: caps(true, false, false, 131_072),
		pricing: pricing(0.20, 0.20, 0.20, 0.20),
	},
	ReferenceModelEntry {
		// Qwen3 Next 80B A3B: Model Studio international rate, 256K context.
		// Bedrock bills $0.14 input (see providers/amazon.rs).
		pattern: "qwen3-next-80b-a3b",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.15, 1.20, 0.15, 0.15),
	},
	ReferenceModelEntry {
		// Bedrock Qwen3 VL 235B A22B: text+image input, 256K context.
		pattern: "qwen3-vl-235b-a22b",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.53, 2.66, 0.53, 0.53),
	},
	ReferenceModelEntry {
		// Bedrock Qwen3 Coder 30B A3B: us-east-1 Standard tier, 256K context.
		pattern: "qwen3-coder-30b-a3b",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.15, 0.60, 0.15, 0.15),
	},
	ReferenceModelEntry {
		// Mistral Small 4 (Mar 2026): 256K context, text+image input. The API
		// names it `mistral-small-2603`, so both spellings precede the generic
		// `mistral-small` row.
		pattern: "mistral-small-2603",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.15, 0.60, 0.15, 0.015),
	},
	ReferenceModelEntry {
		pattern: "mistral-small-4",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.15, 0.60, 0.15, 0.015),
	},
	ReferenceModelEntry {
		// Ministral 3 (Dec 2025) on Bedrock (`mistral.ministral-3-<size>-instruct`):
		// 128K context on that route, same flat rate as the Mistral API.
		pattern: "ministral-3-14b",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.20, 0.20, 0.20, 0.20),
	},
	ReferenceModelEntry {
		pattern: "ministral-3-8b",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.15, 0.15, 0.15, 0.15),
	},
	ReferenceModelEntry {
		pattern: "ministral-3-3b",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.10, 0.10, 0.10, 0.10),
	},
	ReferenceModelEntry {
		// Ministral 3 on the Mistral API and OpenRouter (`ministral-14b-2512`):
		// 256K context, cached input at 10% of the flat rate.
		pattern: "ministral-14b",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.20, 0.20, 0.20, 0.02),
	},
	ReferenceModelEntry {
		pattern: "ministral-8b",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.15, 0.15, 0.15, 0.015),
	},
	ReferenceModelEntry {
		pattern: "ministral-3b",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.10, 0.10, 0.10, 0.01),
	},
	ReferenceModelEntry {
		// Bedrock Devstral 2 123B (`mistral.devstral-2-123b`): us-east-1
		// on-demand rate, 256K context.
		pattern: "devstral-2-123b",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.40, 2.00, 0.40, 0.40),
	},
	ReferenceModelEntry {
		// Same Devstral 2 weights under the Mistral API / OpenRouter spelling
		// (`devstral-2512`), which also publishes a cache-read rate.
		pattern: "devstral-2512",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.40, 2.00, 0.40, 0.04),
	},
	ReferenceModelEntry {
		// Magistral Small 1.2 (`mistral.magistral-small-2509` on Bedrock):
		// text+image input, 128K context, no structured outputs.
		pattern: "magistral-small",
		capabilities: caps(true, false, false, 131_072),
		pricing: pricing(0.50, 1.50, 0.50, 0.50),
	},
	ReferenceModelEntry {
		// Bedrock gpt-oss-safeguard (`openai.gpt-oss-safeguard-120b`): safety
		// reasoning models, us-east-1 on-demand rate, 128K context. Structured
		// outputs are confirmed only for the 20B route.
		pattern: "gpt-oss-safeguard-120b",
		capabilities: caps(false, false, false, 131_072),
		pricing: pricing(0.15, 0.60, 0.15, 0.15),
	},
	ReferenceModelEntry {
		pattern: "gpt-oss-safeguard-20b",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.07, 0.20, 0.07, 0.07),
	},
	ReferenceModelEntry {
		// Writer Palmyra Vision 7B on Bedrock: text+image input, 4K context.
		pattern: "palmyra-vision-7b",
		capabilities: caps(true, false, false, 4_096),
		pricing: pricing(0.15, 0.60, 0.15, 0.15),
	},
	ReferenceModelEntry {
		// AI21 Jamba 1.5 Large on Bedrock (`ai21.jamba-1-5-large-v1:0`):
		// text-only, 256K context.
		pattern: "jamba-1-5-large",
		capabilities: caps(false, false, false, 262_144),
		pricing: pricing(2.00, 8.00, 2.00, 2.00),
	},
	ReferenceModelEntry {
		// Xiaomi MiMo v2.6 Pro UltraSpeed bills 10x the Pro rate, so it must
		// precede it here.
		pattern: "mimo-v2.6-pro-ultraspeed",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(4.35, 8.70, 4.35, 0.036),
	},
	ReferenceModelEntry {
		// Xiaomi MiMo v2.6 Pro / Flash (Sep 2026): 1M context,
		// text/image/video/audio input on OpenRouter.
		pattern: "mimo-v2.6-pro",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.435, 0.87, 0.435, 0.0036),
	},
	ReferenceModelEntry {
		pattern: "mimo-v2.6-flash",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.14, 0.28, 0.14, 0.0028),
	},
	ReferenceModelEntry {
		// Sakana Fugu Max / Ultra: 1M context, text+image input; Ultra v2
		// shares the Ultra rate card and resolves through the same row.
		pattern: "fugu-max",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(2.00, 6.00, 2.00, 0.25),
	},
	ReferenceModelEntry {
		pattern: "fugu-ultra",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(5.00, 30.00, 5.00, 0.50),
	},
	ReferenceModelEntry {
		// Tencent Hunyuan 3 preview is priced above the release, so it must
		// precede the bare `hy3` row.
		pattern: "hy3-preview",
		capabilities: caps(false, false, false, 262_144),
		pricing: pricing(0.18, 0.60, 0.18, 0.06),
	},
	ReferenceModelEntry {
		// Tencent Hunyuan 3: 262K-context text model.
		pattern: "hy3",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.132, 0.528, 0.132, 0.033),
	},
	ReferenceModelEntry {
		// Tencent Hunyuan MT2 translation models: 8K context, text-only.
		pattern: "hy-mt2-1.8b",
		capabilities: caps(false, false, false, 8_192),
		pricing: pricing(0.044, 0.177, 0.044, 0.044),
	},
	ReferenceModelEntry {
		pattern: "hy-mt2-7b",
		capabilities: caps(false, false, true, 8_192),
		pricing: pricing(0.074, 0.295, 0.074, 0.074),
	},
	ReferenceModelEntry {
		pattern: "hy-mt2-30b-a3b",
		capabilities: caps(false, false, true, 8_192),
		pricing: pricing(0.074, 0.295, 0.074, 0.074),
	},
	ReferenceModelEntry {
		// Nex AGI Nex N2.5 Pro / Mini: 262K context, text+image input.
		pattern: "nex-n2.5-pro",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.075, 0.25, 0.075, 0.015),
	},
	ReferenceModelEntry {
		pattern: "nex-n2.5-mini",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.025, 0.10, 0.025, 0.0025),
	},
	ReferenceModelEntry {
		// Nex AGI Nex N2.6 (Nov 2026): 262K context, text+image input.
		// Baseline from OpenRouter.
		pattern: "nex-n2.6",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.12, 0.40, 0.12, 0.024),
	},
	ReferenceModelEntry {
		// StepFun Step 3.7 Flash: 262K context, text/image/video input.
		pattern: "step-3.7-flash",
		capabilities: caps(true, true, true, 262_144),
		pricing: pricing(0.20, 1.15, 0.20, 0.04),
	},
	ReferenceModelEntry {
		// StepFun Step 3.5 Flash: 262K-context text model, no structured outputs.
		pattern: "step-3.5-flash",
		capabilities: caps(false, false, false, 262_144),
		pricing: pricing(0.10, 0.30, 0.10, 0.10),
	},
	ReferenceModelEntry {
		// AionLabs Aion 3.5 (Sep 2026): 3.0 rates with a 262K context. Mini is
		// priced below the base model, so it must precede it here.
		pattern: "aion-3.5-mini",
		capabilities: caps(false, false, false, 262_144),
		pricing: pricing(0.70, 1.40, 0.70, 0.18),
	},
	ReferenceModelEntry {
		pattern: "aion-3.5",
		capabilities: caps(false, false, false, 262_144),
		pricing: pricing(3.00, 6.00, 3.00, 0.75),
	},
	ReferenceModelEntry {
		// AionLabs Aion 3.0 Mini is priced below the base model, so it must
		// precede it here.
		pattern: "aion-3.0-mini",
		capabilities: caps(false, false, false, 131_072),
		pricing: pricing(0.70, 1.40, 0.70, 0.18),
	},
	ReferenceModelEntry {
		// AionLabs Aion 3.0: 131K-context text model, no structured outputs.
		pattern: "aion-3.0",
		capabilities: caps(false, false, false, 131_072),
		pricing: pricing(3.00, 6.00, 3.00, 0.75),
	},
	ReferenceModelEntry {
		pattern: "aion-2.0",
		capabilities: caps(false, false, false, 131_072),
		pricing: pricing(0.80, 1.60, 0.80, 0.20),
	},
	ReferenceModelEntry {
		// Unbiased Pareto 26.10 Preview (Oct 2026): 1M context, text/image
		// input. Must precede the base `unbiased/pareto` row.
		pattern: "unbiased/pareto-26.10",
		capabilities: caps(true, false, false, 1_048_576),
		pricing: pricing(0.80, 3.20, 0.80, 0.03),
	},
	ReferenceModelEntry {
		// Unbiased Pareto: vendor-qualified so the variable-priced
		// `openrouter/pareto-code` route does not inherit this rate.
		pattern: "unbiased/pareto",
		capabilities: caps(true, false, false, 262_144),
		pricing: pricing(2.50, 7.50, 2.50, 0.25),
	},
	ReferenceModelEntry {
		// Prism ML Ternary Bonsai 2 27B: 262K context, text+image input.
		pattern: "ternary-bonsai-2-27b",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.075, 0.50, 0.075, 0.075),
	},
	ReferenceModelEntry {
		// Inference.net Schematron v2 extraction models: 128K context.
		pattern: "schematron-v2-small",
		capabilities: caps(false, false, true, 128_000),
		pricing: pricing(0.05, 0.23, 0.05, 0.05),
	},
	ReferenceModelEntry {
		pattern: "schematron-v2-turbo",
		capabilities: caps(false, false, true, 128_000),
		pricing: pricing(0.03, 0.15, 0.03, 0.03),
	},
	ReferenceModelEntry {
		// Perceptron MK1.5 (Sep 2026): 36K context, text/image/video/audio input.
		pattern: "perceptron-mk1.5",
		capabilities: caps(true, true, true, 36_864),
		pricing: pricing(0.15, 1.50, 0.15, 0.15),
	},
	ReferenceModelEntry {
		// Perceptron MK1: 32K context, text/image/video input.
		pattern: "perceptron-mk1",
		capabilities: caps(true, true, true, 32_768),
		pricing: pricing(0.15, 1.50, 0.15, 0.15),
	},
	ReferenceModelEntry {
		pattern: "nemotron-3.5-lightning-30b-a3b",
		capabilities: caps(false, false, false, 1_000_000),
		pricing: pricing(0.05, 0.20, 0.05, 0.01),
	},
	ReferenceModelEntry {
		pattern: "nemotron-3-ultra-550b-a55b",
		capabilities: caps(false, false, false, 1_000_000),
		pricing: pricing(0.60, 2.40, 0.60, 0.12),
	},
	ReferenceModelEntry {
		// NVIDIA Nemotron 3 Super 120B: 262K-context text model on the NVIDIA
		// API and OpenRouter; no structured outputs, no prompt caching.
		pattern: "nemotron-3-super-120b-a12b",
		capabilities: caps(false, false, false, 262_144),
		pricing: pricing(0.085, 0.40, 0.085, 0.085),
	},
	ReferenceModelEntry {
		// Aggregator routes (OpenRouter, OpenCode Zen) expose Nemotron 3.5
		// Lightning under the short ID at 262K context and a higher rate than
		// the NVIDIA-hosted `-30b-a3b` route above.
		pattern: "nemotron-3.5-lightning",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.08, 0.20, 0.08, 0.04),
	},
	ReferenceModelEntry {
		// NVIDIA Nemotron 3.5 Bolt E4B (GA Oct 23, 2026): text model, 64K context
		// on the NVIDIA API (build.nvidia.com). Trial API only, no published
		// rate, so no baseline price.
		pattern: "nemotron-3.5-bolt",
		capabilities: caps(false, false, true, 65_536),
		pricing: None,
	},
	ReferenceModelEntry {
		// NVIDIA Nemotron 3 Nano 30B A3B on OpenRouter: 262K-context text
		// model. Sits after every more specific Nemotron row.
		pattern: "nemotron-3-nano-30b-a3b",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.05, 0.20, 0.05, 0.03),
	},
	ReferenceModelEntry {
		// Free OpenCode Contributor route: deprecated as of 2026-10-17; removed
		// from OpenCode Zen on/around 2026-10-16/17. Source: models.dev
		// status: deprecated; anomalyco/opencode#56301 merged 2026-10-17. These ids
		// are no longer served by the OpenCode free catalogs.
		pattern: "muse-spark-1-3-contributor-free",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.0, 0.0, 0.0, 0.0),
	},
	ReferenceModelEntry {
		// Free OpenCode Contributor route: deprecated as of 2026-10-17; removed
		// from OpenCode Zen on/around 2026-10-16/17. Source: models.dev
		// status: deprecated; anomalyco/opencode#56301 merged 2026-10-17. These ids
		// are no longer served by the OpenCode free catalogs.
		pattern: "muse-spark-1-2-contributor-free",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.0, 0.0, 0.0, 0.0),
	},
	ReferenceModelEntry {
		// Contributor tiers trade training rights for a much lower rate, so
		// they must precede their base versions in this substring-matched table.
		// PAID Contributor tier: NOT deprecated and no announced sunset date.
		// Source: https://dev.meta.ai/docs/muse-spark.md (verified 2026-12-13).
		pattern: "muse-spark-1.3-contributor",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.10, 0.20, 0.10, 0.002),
	},
	ReferenceModelEntry {
		// PAID Contributor tier: NOT deprecated and no announced sunset date.
		// Source: https://dev.meta.ai/docs/muse-spark.md (verified 2026-12-13).
		pattern: "muse-spark-1.2-contributor",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.10, 0.20, 0.10, 0.002),
	},
	ReferenceModelEntry {
		// Meta Muse Spark 1.3 (Sep 2026): current flagship on the Meta Model
		// API, OpenCode Zen and OpenRouter; 1.1/1.2/1.3 share one rate card.
		pattern: "muse-spark-1.3",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(1.25, 4.25, 1.25, 0.15),
	},
	ReferenceModelEntry {
		// Meta Muse Spark 1.2 (Aug 2026): closed flagship on the Meta Model API
		// and OpenRouter; text/image/video/audio input, 1M context.
		pattern: "muse-spark-1.2",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(1.25, 4.25, 1.25, 0.15),
	},
	ReferenceModelEntry {
		pattern: "muse-spark-1.1",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(1.25, 4.25, 1.25, 0.15),
	},
	ReferenceModelEntry {
		// Meta Muse Glimmer 1.5 (Dec 18, 2026): open weights, 1M context,
		// text+image+video input. Meta's API does not serve it; the rate is
		// OpenRouter's (read Dec 26, 2026). Must precede muse-glimmer.
		pattern: "muse-glimmer-1.5",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.30, 1.20, 0.30, 0.04),
	},
	ReferenceModelEntry {
		// Meta Muse Glimmer 30B (Aug 2026): open-weight agentic model, text+image
		// input, 128K context. Together's pricing page lists $0.35 input, $0.04
		// cached input and $1.50 output per 1M (https://www.together.ai/pricing,
		// read Dec 9, 2026). OpenRouter's catalog lists the route at 0.30 / 1.20,
		// which is one endpoint's rate; its other endpoints differ (explicit route
		// in openrouter.rs).
		pattern: "muse-glimmer",
		capabilities: caps(true, false, false, 131_072),
		pricing: pricing(0.35, 1.50, 0.35, 0.04),
	},
	ReferenceModelEntry {
		// Fireworks' Qwen 3.8 serverless path is text-only with 262K context.
		pattern: "qwen3p8-2p4t-a95b",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(2.00, 6.00, 2.00, 0.25),
	},
	ReferenceModelEntry {
		// Fireworks' licensed Qwen 3.7 Plus route accepts text and images.
		pattern: "qwen3p7-plus",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.40, 1.60, 0.40, 0.08),
	},
	ReferenceModelEntry {
		// Same Qwen 3.8 2.4T weights on aggregator routes, which spell the ID
		// with dots (`qwen/qwen3.8-2.4t-a95b`) and serve 1M context.
		pattern: "qwen-3.8-2.4t",
		capabilities: caps(false, false, true, 1_048_576),
		pricing: pricing(2.00, 6.00, 2.00, 0.25),
	},
	ReferenceModelEntry {
		// Qwen 3.6 35B A3B: open-weight multimodal MoE served free by Hetzner
		// and priced on OpenRouter; 262K context, text/image/video input.
		pattern: "qwen-3.6-35b-a3b",
		capabilities: caps(true, true, true, 262_144),
		pricing: pricing(0.10, 0.90, 0.10, 0.05),
	},
	ReferenceModelEntry {
		// Qwen 3.5 open-weight multimodal family (Feb 2026), priced on
		// OpenRouter; 262K context, text/image/video input.
		pattern: "qwen-3.5-122b-a10b",
		capabilities: caps(true, true, true, 262_144),
		pricing: pricing(0.26, 2.08, 0.26, 0.26),
	},
	ReferenceModelEntry {
		pattern: "qwen-3.5-35b-a3b",
		capabilities: caps(true, true, true, 262_144),
		pricing: pricing(0.15, 1.00, 0.15, 0.05),
	},
	ReferenceModelEntry {
		pattern: "qwen-3.5-27b",
		capabilities: caps(true, true, true, 262_144),
		pricing: pricing(0.195, 1.56, 0.195, 0.195),
	},
	ReferenceModelEntry {
		// Inception Mercury 3 (Oct 2026): diffusion LLM, 1M context. Official
		// 50% launch rate; regular is $0.20 / $0.70 / $0.02.
		pattern: "mercury-3",
		capabilities: caps(false, false, true, 1_000_000),
		pricing: pricing(0.10, 0.35, 0.10, 0.01),
	},
	ReferenceModelEntry {
		// Inception Mercury Voice (Nov 2026): enterprise voice-agent diffusion
		// LLM, 128K context. Official 50% launch rate; regular is
		// $0.40 / $1.50 / $0.04.
		pattern: "mercury-voice",
		capabilities: caps(false, false, true, 128_000),
		pricing: pricing(0.20, 0.75, 0.20, 0.02),
	},
	ReferenceModelEntry {
		// Inception Mercury 2.5 (Sep 2026): diffusion LLM, 260K context.
		pattern: "mercury-2.5",
		capabilities: caps(false, false, true, 260_000),
		pricing: pricing(0.20, 0.75, 0.20, 0.02),
	},
	ReferenceModelEntry {
		// Inception Mercury 2 (Mar 2026): diffusion LLM, 128K context.
		pattern: "mercury-2",
		capabilities: caps(false, false, true, 128_000),
		pricing: pricing(0.25, 0.75, 0.25, 0.025),
	},
	ReferenceModelEntry {
		// Tencent Hy4.1 Flash (Dec 24, 2026): 1M context, text+image input, at
		// Hy4 Flash's rates (https://fireworks.ai/models/fireworks/hy4p1-flash and
		// Tencent's undiscounted rate on OpenRouter, read Dec 26, 2026). Must
		// precede hy4.
		pattern: "hy4.1-flash",
		capabilities: caps(true, false, true, 1_048_576),
		pricing: pricing(0.07, 0.281, 0.07, 0.003),
	},
	ReferenceModelEntry {
		// Tencent Hunyuan 4 preview (Aug 2026): 1M-context text model.
		pattern: "hy4-preview",
		capabilities: caps(false, false, true, 1_048_576),
		pricing: pricing(0.834, 2.501, 0.834, 0.042),
	},
	ReferenceModelEntry {
		// Tencent Hunyuan 4 Flash (Nov 2026): 1M context, text+image input.
		// Baseline from OpenRouter. Must precede hy4.
		pattern: "hy4-flash",
		capabilities: caps(true, false, true, 1_048_576),
		pricing: pricing(0.07, 0.281, 0.07, 0.003),
	},
	ReferenceModelEntry {
		// Tencent Hunyuan 4 (Nov 2026): 1M context, text+image input.
		// Baseline from OpenRouter.
		pattern: "hy4",
		capabilities: caps(true, false, true, 1_048_576),
		pricing: pricing(0.834, 2.501, 0.834, 0.042),
	},
	ReferenceModelEntry {
		// IBM Granite 4.2 8B (Aug 2026): 131K-context text model.
		pattern: "granite-4.2",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.06, 0.25, 0.06, 0.015),
	},
	ReferenceModelEntry {
		// InclusionAI Ling 3.1 Flash (Oct 2026): 1M-context text model.
		// Baseline from OpenRouter.
		pattern: "ling-3.1-flash",
		capabilities: caps(false, false, true, 1_048_576),
		pricing: pricing(0.30, 0.90, 0.30, 0.06),
	},
	ReferenceModelEntry {
		// InclusionAI Ling 3.2 Flash (Nov 2026): 1M context, text+image input.
		// Baseline from OpenRouter (2026-12-23).
		pattern: "ling-3.2-flash",
		capabilities: caps(true, false, true, 1_048_576),
		pricing: pricing(0.30, 0.90, 0.30, 0.06),
	},
	ReferenceModelEntry {
		// KT midm-k-3.0-pro (Nov 2026): 262K-context text model. Baseline from
		// OpenRouter.
		pattern: "midm-k-3.0-pro",
		capabilities: caps(false, false, true, 261_795),
		pricing: pricing(0.20, 0.80, 0.20, 0.04),
	},
	ReferenceModelEntry {
		// Ricursive AI Ripple 65B preview (Nov 2026): 1M-context text model.
		// Baseline from OpenRouter.
		pattern: "ripple-65b-preview",
		capabilities: caps(false, false, true, 1_048_576),
		pricing: pricing(0.20, 0.60, 0.20, 0.02),
	},
	ReferenceModelEntry {
		// Motif Technologies Motif 3 (Nov 2026): 262K-context text model.
		// Baseline from OpenRouter.
		pattern: "motif-3",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.30, 1.20, 0.30, 0.06),
	},
	ReferenceModelEntry {
		// Baidu ERNIE Light DT 1.0 international (Nov 2026): 1M-context text
		// model. Baseline from OpenRouter.
		pattern: "ernie-light-dt-1.0",
		capabilities: caps(false, false, true, 1_024_000),
		pricing: pricing(1.13, 3.94, 1.13, 0.113),
	},
	ReferenceModelEntry {
		// Baidu ERNIE 5.5 Flash preview (Nov 2026): 1M-context text model.
		// Baseline from OpenRouter (2026-12-23).
		pattern: "ernie-5.5-flash-preview",
		capabilities: caps(false, false, true, 1_024_000),
		pricing: pricing(0.28, 1.13, 0.28, 0.028),
	},
	ReferenceModelEntry {
		// Reflection Beam 1.0 (Oct 2026): 501B/23B-active open-weight MoE,
		// 1M context. Baseline from OpenRouter.
		pattern: "beam-1.0-501b-a23b",
		capabilities: caps(false, false, true, 1_048_576),
		pricing: pricing(0.30, 1.00, 0.30, 0.04),
	},
	ReferenceModelEntry {
		// Elorian Glimpse (Oct 2026): image + video input. Baseline from OpenRouter.
		pattern: "glimpse",
		capabilities: caps(true, true, true, 262_144),
		pricing: pricing(0.60, 3.00, 0.60, 0.06),
	},
	ReferenceModelEntry {
		// dots.studio Dots 3 Note preview (Oct 2026): free routes only.
		pattern: "dots-3-note-preview",
		capabilities: caps(true, false, true, 512_000),
		pricing: None,
	},
	ReferenceModelEntry {
		// Xingchen Xing 4.0 29B-A4B (Oct 2026): free routes only.
		pattern: "xing4.0-29b-a4b",
		capabilities: caps(false, false, true, 262_144),
		pricing: None,
	},
	ReferenceModelEntry {
		// InclusionAI Ling 3.0 Tiny (Nov 2026): 7.9B MoE (1.3B active), 262K-context
		// text model for responsive agents. Baseline from OpenRouter.
		pattern: "ling-3.0-tiny",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.015, 0.045, 0.015, 0.003),
	},
	ReferenceModelEntry {
		// InclusionAI Ling 3.0 Flash finance variant — priced above the base
		// model, so it must precede it here.
		pattern: "ling-3.0-flash-fin",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.06, 0.18, 0.06, 0.012),
	},
	ReferenceModelEntry {
		// InclusionAI Ling 3.0 Flash VL (Sep 2026): adds image/video input.
		// Baseline from OpenRouter. Must precede ling-3.0-flash.
		pattern: "ling-3.0-flash-vl",
		capabilities: caps(true, true, true, 262_144),
		pricing: pricing(0.06, 0.18, 0.06, 0.012),
	},
	ReferenceModelEntry {
		// InclusionAI Ling 3.0 Flash: 262K-context MoE, no structured outputs.
		pattern: "ling-3.0-flash",
		capabilities: caps(false, false, false, 262_144),
		pricing: pricing(0.021, 0.063, 0.021, 0.0042),
	},
	ReferenceModelEntry {
		// Sakana Namazu (Aug 2026): 262K-context model with image/file input.
		pattern: "sakana-namazu",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(1.90, 6.00, 1.90, 0.30),
	},
	ReferenceModelEntry {
		// Upstage Solar Pro 4 (Aug 2026): 512K-context text model. List price;
		// the stepped launch promotion (through Oct 22, 2026) is not tracked.
		pattern: "solar-pro4",
		capabilities: caps(false, false, true, 524_288),
		pricing: pricing(0.30, 1.20, 0.30, 0.06),
	},
	ReferenceModelEntry {
		// Upstage Solar Mini 4 (Sep 2026): 512K-context text model, list price.
		pattern: "solar-mini4",
		capabilities: caps(false, false, true, 524_288),
		pricing: pricing(0.10, 0.40, 0.10, 0.01),
	},
	ReferenceModelEntry {
		// Fireworks Ember 1 (Sep 2026): Fireworks' own model, text/image input.
		pattern: "ember-1",
		capabilities: caps(true, false, true, 1_040_000),
		pricing: pricing(3.00, 15.00, 3.00, 0.30),
	},
	ReferenceModelEntry {
		// Cohere Command A Plus (Sep 2026): 192K context, text/image input.
		pattern: "command-a-plus",
		capabilities: caps(true, false, true, 192_000),
		pricing: pricing(0.30, 1.50, 0.30, 0.15),
	},
	ReferenceModelEntry {
		// Poolside Laguna S 2.1 (Jul 2026): 1M-context coding model.
		pattern: "laguna-s-2.1",
		capabilities: caps(false, false, false, 1_048_576),
		pricing: pricing(0.09, 0.18, 0.09, 0.009),
	},
	ReferenceModelEntry {
		pattern: "laguna-xs-2.1",
		capabilities: caps(false, false, false, 262_144),
		pricing: pricing(0.06, 0.12, 0.06, 0.03),
	},
	ReferenceModelEntry {
		// Meituan LongCat 2.0 (Jul 2026): 1M-context text model.
		pattern: "longcat-2.0",
		capabilities: caps(false, false, false, 1_048_576),
		pricing: pricing(0.30, 1.20, 0.30, 0.006),
	},
	ReferenceModelEntry {
		// Kwaipilot KAT Coder Pro v2.5 (Jul 2026): 262K-context coding model.
		pattern: "kat-coder-pro-v2.5",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.74, 2.96, 0.74, 0.15),
	},
	ReferenceModelEntry {
		// Xiaomi MiMo v2.5 Pro is text-only and priced above the multimodal
		// base model, so it must precede it here.
		pattern: "mimo-v2.5-pro",
		capabilities: caps(false, false, true, 1_050_000),
		pricing: pricing(0.435, 0.87, 0.435, 0.0036),
	},
	ReferenceModelEntry {
		// Xiaomi MiMo v2.5: 1.05M context, text/image/video/audio input;
		// served free on OpenCode Zen and priced on OpenRouter.
		pattern: "mimo-v2.5",
		capabilities: caps(true, true, true, 1_050_000),
		pricing: pricing(0.14, 0.28, 0.14, 0.0028),
	},
	ReferenceModelEntry {
		// GPT-6.3 Astra: https://developers.openai.com/api/docs/models/gpt-6.3-astra
		// 1.05M context window, text/image/audio input, verified Dec 12, 2026.
		pattern: "gpt-6.3-astra",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(8.00, 40.00, 10.00, 0.40),
	},
	ReferenceModelEntry {
		// GPT-6.2 Astra: https://developers.openai.com/api/docs/models/gpt-6.2-astra
		// 1.05M context window, text/image input, verified Nov 18, 2026.
		pattern: "gpt-6.2-astra",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(8.00, 40.00, 10.00, 0.40),
	},
	ReferenceModelEntry {
		// GPT-6.2 Sol: https://developers.openai.com/api/docs/models/gpt-6.2-sol
		// 1.05M context window, text/image input, verified Nov 18, 2026.
		pattern: "gpt-6.2-sol",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(2.00, 10.00, 2.50, 0.10),
	},
	ReferenceModelEntry {
		// OpenAI GPT-6 Astra: 1.05M-context flagship, text/image input.
		pattern: "gpt-6-astra",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(10.00, 50.00, 12.50, 1.00),
	},
	ReferenceModelEntry {
		// GPT-6.1 Terra: https://developers.openai.com/api/docs/models/gpt-6.1-terra
		// 1.05M context window, text/image input, verified Oct 27, 2026.
		pattern: "gpt-6.1-terra",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(1.00, 5.00, 1.25, 0.05),
	},
	ReferenceModelEntry {
		// GPT-6.1 Sol: https://developers.openai.com/api/docs/pricing
		// Standard short-context rates, verified Sep 30, 2026.
		pattern: "gpt-6.1-sol",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(2.00, 10.00, 2.50, 0.10),
	},
	ReferenceModelEntry {
		// GPT-6 Sol/Luna: https://developers.openai.com/api/docs/pricing
		// Standard short-context rates, verified Sep 24, 2026.
		pattern: "gpt-6-sol",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(2.00, 10.00, 2.50, 0.20),
	},
	ReferenceModelEntry {
		pattern: "gpt-6-luna",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(0.10, 0.50, 0.125, 0.01),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.6-terra",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(2.00, 12.00, 2.50, 0.20),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.6-luna",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(0.20, 1.20, 0.25, 0.02),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.6-sol",
		capabilities: caps(true, false, true, 922_000),
		// OpenAI's launch promo ended; standard rates per developers.openai.com/api/docs/pricing.
		pricing: pricing(5.00, 30.00, 6.25, 0.50),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.6-cyber",
		capabilities: caps(true, false, true, 272_000),
		pricing: pricing(12.50, 75.00, 15.625, 1.25),
	},
	ReferenceModelEntry {
		pattern: "gpt-4o-mini-realtime-preview",
		capabilities: caps(false, false, true, 16_000),
		pricing: pricing(0.60, 2.40, 0.60, 0.30),
	},
	ReferenceModelEntry {
		pattern: "kimi-k2.7-code-highspeed",
		capabilities: caps(true, true, true, 256_000),
		pricing: pricing(1.90, 8.00, 1.90, 0.38),
	},
	ReferenceModelEntry {
		pattern: "gpt-4o-realtime-preview",
		capabilities: caps(false, false, true, 32_000),
		pricing: pricing(5.00, 20.00, 5.00, 2.50),
	},
	ReferenceModelEntry {
		pattern: "minimax-m2.7-highspeed",
		capabilities: caps(false, false, false, 204_800),
		pricing: pricing(0.60, 2.40, 0.375, 0.06),
	},
	ReferenceModelEntry {
		pattern: "minimax-m2.5-highspeed",
		capabilities: caps(false, false, false, 204_800),
		pricing: pricing(0.60, 2.40, 0.375, 0.03),
	},
	ReferenceModelEntry {
		pattern: "minimax-m2.5-lightning",
		capabilities: caps(false, false, false, 1_000_000),
		pricing: pricing(0.60, 2.40, 0.375, 0.03),
	},
	ReferenceModelEntry {
		pattern: "minimax-m2.1-lightning",
		capabilities: caps(false, false, false, 1_000_000),
		pricing: pricing(0.60, 2.40, 0.375, 0.03),
	},
	ReferenceModelEntry {
		pattern: "kimi-k2.6-code-preview",
		capabilities: caps(false, false, true, 256_000),
		pricing: pricing(0.95, 4.00, 0.95, 0.16),
	},
	ReferenceModelEntry {
		pattern: "kimi-k2-thinking-turbo",
		capabilities: caps(false, false, true, 256_000),
		pricing: pricing(1.15, 8.00, 1.15, 0.15),
	},
	ReferenceModelEntry {
		pattern: "gpt-3.5-turbo-16k-0613",
		capabilities: caps(false, false, true, 16_384),
		pricing: pricing(3.00, 4.00, 3.00, 3.00),
	},
	ReferenceModelEntry {
		pattern: "gpt-3.5-turbo-instruct",
		capabilities: caps(false, false, true, 4_096),
		pricing: pricing(1.50, 2.00, 1.50, 1.50),
	},
	ReferenceModelEntry {
		// Gemini image-generation models: text-token rates only (image output
		// bills separately), no caching or structured outputs. Each must
		// precede the text model whose name it extends.
		pattern: "gemini-3.1-flash-lite-image",
		capabilities: caps(true, true, false, 65_536),
		pricing: pricing(0.25, 1.50, 0.25, 0.25),
	},
	ReferenceModelEntry {
		pattern: "gemini-3.1-flash-lite",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.25, 1.50, 0.25, 0.025),
	},
	ReferenceModelEntry {
		pattern: "gemini-3.1-flash-image",
		capabilities: caps(true, true, false, 131_072),
		pricing: pricing(0.50, 3.00, 0.50, 0.50),
	},
	ReferenceModelEntry {
		pattern: "gemini-3.1-flash",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.50, 3.00, 0.50, 0.05),
	},
	ReferenceModelEntry {
		// Nano Banana 3: listed with the "New" badge on the AI Studio models page
		// (checked Dec 9, 2026). Text-token rates only (images bill $30.00 per 1M
		// tokens), no context caching. Rates: input $1.50, text and thinking output
		// $7.50 (https://ai.google.dev/gemini-api/docs/pricing, verified Dec 9, 2026).
		pattern: "gemini-nano-banana-3",
		capabilities: caps(true, true, false, 131_072),
		pricing: pricing(1.50, 7.50, 1.50, 1.50),
	},
	ReferenceModelEntry {
		// Nano Banana 2.1 (GA Oct 6, 2026): text-token rates only (images bill
		// $30.00 per 1M tokens), no context caching.
		pattern: "gemini-nano-banana-2.1",
		capabilities: caps(true, true, false, 131_072),
		pricing: pricing(1.50, 7.50, 1.50, 1.50),
	},
	ReferenceModelEntry {
		// Nano Banana (deprecated, shutdown Mar 15, 2027): text-token rates only.
		pattern: "gemini-2.5-flash-image",
		capabilities: caps(true, false, false, 32_768),
		pricing: pricing(0.30, 2.50, 0.30, 0.30),
	},
	ReferenceModelEntry {
		pattern: "gemini-2.5-flash-lite",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.10, 0.40, 0.10, 0.01),
	},
	ReferenceModelEntry {
		pattern: "o4-mini-deep-research",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(1.00, 4.00, 1.00, 0.25),
	},
	ReferenceModelEntry {
		pattern: "llama-3.2-90b-vision",
		capabilities: caps(true, false, true, 131_072),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "llama-3.2-11b-vision",
		capabilities: caps(true, false, true, 131_072),
		pricing: None,
	},
	ReferenceModelEntry {
		// Token Plan / MiniMax Code only, no pay-as-you-go rate; zero keeps it
		// from falling through to the paid `minimax-m3` row.
		pattern: "minimax-m3.1-flash-preview",
		capabilities: caps(true, true, false, 1_000_000),
		pricing: pricing(0.0, 0.0, 0.0, 0.0),
	},
	ReferenceModelEntry {
		// MiniMax M3.1 Flash (GA Oct 19, 2026): official single-tier rate.
		// Must precede minimax-m3 (and follow the -preview row).
		pattern: "minimax-m3.1-flash",
		capabilities: caps(true, true, false, 1_000_000),
		pricing: pricing(0.15, 0.60, 0.0, 0.015),
	},
	ReferenceModelEntry {
		pattern: "minimax-m3-highspeed",
		capabilities: caps(true, true, false, 1_000_000),
		pricing: pricing(0.30, 1.20, 0.0, 0.06),
	},
	ReferenceModelEntry {
		pattern: "bytedance-seed-code",
		capabilities: caps(false, false, true, 256_000),
		pricing: pricing(0.50, 3.00, 0.50, 0.10),
	},
	ReferenceModelEntry {
		pattern: "glm-4-32b-0414-128k",
		capabilities: caps(false, false, true, 128_000),
		pricing: pricing(0.10, 0.10, 0.00, 0.00),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.3-chat-latest",
		capabilities: caps(true, false, true, 128_000),
		pricing: pricing(1.75, 14.00, 1.75, 0.175),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.2-chat-latest",
		capabilities: caps(true, false, true, 128_000),
		pricing: pricing(1.75, 14.00, 1.75, 0.175),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.1-chat-latest",
		capabilities: caps(true, false, true, 128_000),
		pricing: pricing(1.25, 10.00, 1.25, 0.125),
	},
	ReferenceModelEntry {
		pattern: "dola-seed-2.0-lite",
		capabilities: caps(false, false, true, 256_000),
		pricing: pricing(0.25, 2.00, 0.25, 0.05),
	},
	ReferenceModelEntry {
		pattern: "dola-seed-2.0-code",
		capabilities: caps(false, false, true, 256_000),
		pricing: pricing(0.50, 3.00, 0.50, 0.10),
	},
	ReferenceModelEntry {
		pattern: "qwen-2.5-coder-32b",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.10, 0.10, 0.10, 0.10),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.1-codex-mini",
		capabilities: caps(true, false, true, 400_000),
		pricing: pricing(0.25, 2.00, 0.25, 0.025),
	},
	ReferenceModelEntry {
		pattern: "qwen-3-coder-flash",
		capabilities: None,
		pricing: pricing(0.30, 1.50, 0.30, 0.03),
	},
	ReferenceModelEntry {
		pattern: "dola-seed-2.0-pro",
		capabilities: caps(false, false, true, 256_000),
		pricing: pricing(0.50, 3.00, 0.50, 0.10),
	},
	ReferenceModelEntry {
		pattern: "qwen-3-coder-480b",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(2.00, 2.00, 2.00, 2.00),
	},
	ReferenceModelEntry {
		// DeepSeek-V4.1-Flash, served as `deepseek-flash` (2026-09-10):
		// peak rates as the static baseline — off-peak is half.
		pattern: "deepseek-flash",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(0.3, 1.2, 0.3, 0.006),
	},
	ReferenceModelEntry {
		// OpenCode Zen's free V4.1 Flash 1214 route: 200K context, $0
		// (https://opencode.ai/zen/v1/models, 2026-12-16). Must precede
		// deepseek-v4.1-flash.
		pattern: "deepseek-v4.1-flash-free",
		capabilities: caps(true, false, true, 200_000),
		pricing: pricing(0.0, 0.0, 0.0, 0.0),
	},
	ReferenceModelEntry {
		// OpenCode Zen's faster V4.1 Flash routes, priced from its own catalog
		// (https://opencode.ai/zen/v1/models, 2026-12-15). Both must precede
		// deepseek-v4.1-flash.
		pattern: "deepseek-v4.1-flash-ultra-fast",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(1.2, 4.8, 1.2, 0.024),
	},
	ReferenceModelEntry {
		pattern: "deepseek-v4.1-flash-fast",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(0.6, 2.4, 0.6, 0.012),
	},
	ReferenceModelEntry {
		// The same V4.1-Flash weights under their model-card name, which is how
		// ollama (`deepseek-v4.1-flash:cloud`) and Alibaba spell it. It must sit
		// ahead of the generic `deepseek-v4` row: that spelling contains it too,
		// and would bill V4.1 at V4 Flash's 0.44/1.32 as a text-only model.
		pattern: "deepseek-v4.1-flash",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(0.3, 1.2, 0.3, 0.006),
	},
	ReferenceModelEntry {
		pattern: "deepseek-v4-flash-vision-exp",
		capabilities: caps(true, false, true, 1_000_000),
		// Experimental multimodal route (2026-08-21): text-identical to
		// v4-flash and billed at the same peak baseline.
		pricing: pricing(0.44, 1.32, 0.44, 0.014),
	},
	ReferenceModelEntry {
		pattern: "deepseek-v4-flash",
		capabilities: caps(false, false, true, 1_000_000),
		// 2026-08-16 peak/off-peak revision (matches providers/deepseek.rs):
		// peak rates as the static baseline — off-peak is half, so peak never
		// undercounts spend through the ollama/together lanes.
		pricing: pricing(0.44, 1.32, 0.44, 0.014),
	},
	ReferenceModelEntry {
		pattern: "claude-sonnet-4-6",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(3.00, 15.00, 3.75, 0.30),
	},
	ReferenceModelEntry {
		// 1M context, but unlike 4.6+ the >200K tier is billed at a premium
		// ($6/$22.50) that a single pricing row cannot express.
		pattern: "claude-sonnet-4-5",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(3.00, 15.00, 3.75, 0.30),
	},
	ReferenceModelEntry {
		pattern: "claude-3-7-sonnet",
		capabilities: caps(true, false, false, 200_000),
		pricing: pricing(3.00, 15.00, 3.75, 0.30),
	},
	ReferenceModelEntry {
		pattern: "claude-3-5-sonnet",
		capabilities: caps(true, false, false, 200_000),
		pricing: pricing(3.00, 15.00, 3.75, 0.30),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.1-codex-max",
		capabilities: caps(true, false, true, 400_000),
		pricing: pricing(1.25, 10.00, 1.25, 0.125),
	},
	ReferenceModelEntry {
		pattern: "gpt-5-chat-latest",
		capabilities: caps(true, false, true, 128_000),
		pricing: pricing(1.25, 10.00, 1.25, 0.125),
	},
	ReferenceModelEntry {
		// OpenRouter's id for OpenAI `chat-latest`; the `gpt-5.x-chat-latest`
		// rows above don't match it. Same rates as providers/openai.rs.
		pattern: "gpt-chat-latest",
		capabilities: caps(true, false, true, 272_000),
		pricing: pricing(5.00, 30.00, 5.00, 0.50),
	},
	ReferenceModelEntry {
		// Bare OpenAI alias; versioned chat-latest rows above take precedence.
		pattern: "chat-latest",
		capabilities: caps(true, false, true, 272_000),
		pricing: pricing(5.00, 30.00, 5.00, 0.50),
	},
	ReferenceModelEntry {
		// Official pricing is published; capabilities have no public model card.
		pattern: "gpt-rosalind-research",
		capabilities: None,
		pricing: pricing(5.00, 25.00, 5.00, 0.50),
	},
	ReferenceModelEntry {
		pattern: "codex-mini-latest",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(1.50, 6.00, 1.50, 0.375),
	},
	ReferenceModelEntry {
		pattern: "gpt-realtime-mini",
		capabilities: caps(false, false, true, 32_000),
		pricing: pricing(0.60, 2.40, 0.60, 0.06),
	},
	ReferenceModelEntry {
		pattern: "qwen-3-coder-next",
		capabilities: None,
		pricing: pricing(0.11, 0.80, 0.11, 0.11),
	},
	ReferenceModelEntry {
		pattern: "qwen-3-coder-plus",
		capabilities: None,
		pricing: pricing(1.00, 5.00, 1.00, 0.10),
	},
	ReferenceModelEntry {
		pattern: "llama-4-maverick",
		capabilities: caps(true, false, true, 1_048_576),
		pricing: pricing(0.17, 0.60, 0.17, 0.17),
	},
	ReferenceModelEntry {
		// Mistral Medium 3.5 (Apr 2026): 262K context, text/image input.
		// Must precede `mistral-medium-3`, which would otherwise catch it.
		pattern: "mistral-medium-3.5",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(1.50, 7.50, 1.50, 1.50),
	},
	ReferenceModelEntry {
		pattern: "mistral-medium-3",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.40, 2.00, 0.40, 0.10),
	},
	ReferenceModelEntry {
		pattern: "gemini-4-argon",
		capabilities: caps(true, true, true, 1_048_576),
		// Standard pricing from Dec 1, 2026 (matches providers/google_vertex.rs)
		pricing: pricing(4.00, 20.00, 4.00, 0.20),
	},
	ReferenceModelEntry {
		pattern: "gemini-4-carbon",
		capabilities: caps(true, true, true, 1_048_576),
		// Standard pricing from Dec 1, 2026 (matches providers/google_vertex.rs)
		pricing: pricing(4.00, 20.00, 4.00, 0.20),
	},
	ReferenceModelEntry {
		pattern: "gemini-4-hydrogen",
		capabilities: caps(true, true, true, 1_048_576),
		// Matches providers/google_vertex.rs
		pricing: pricing(1.50, 7.50, 1.50, 0.075),
	},
	ReferenceModelEntry {
		pattern: "gemini-4-neon",
		capabilities: caps(true, true, true, 1_048_576),
		// Matches providers/google_vertex.rs
		pricing: pricing(3.00, 15.00, 3.00, 0.15),
	},
	ReferenceModelEntry {
		// Gemini Omni Flash (1.2 / 1.1 / preview): video generation and editing;
		// text-token rates only (video output bills $12.00 on 1.2), no caching
		// rate published. Matches providers/google_vertex.rs
		pattern: "gemini-omni",
		capabilities: caps(true, true, false, 131_072),
		pricing: pricing(1.50, 9.00, 1.50, 1.50),
	},
	ReferenceModelEntry {
		pattern: "gemini-3.8-flash",
		capabilities: caps(true, true, true, 1_048_576),
		// Standard rate; `get_reference_pricing` halves it through Dec 31, 2026.
		pricing: pricing(1.50, 7.50, 1.50, 0.15),
	},
	ReferenceModelEntry {
		pattern: "gemini-3.7-flash",
		capabilities: caps(true, true, true, 1_048_576),
		// Standard rate; `get_reference_pricing` halves it through Dec 31, 2026.
		pricing: pricing(1.50, 7.50, 1.50, 0.15),
	},
	ReferenceModelEntry {
		pattern: "gemini-3.6-flash",
		capabilities: caps(true, true, true, 1_048_576),
		// Standard rate; `get_reference_pricing` halves it through Dec 31, 2026.
		pricing: pricing(1.50, 7.50, 1.50, 0.15),
	},
	ReferenceModelEntry {
		pattern: "gemini-3.5-flash-lite",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.30, 2.50, 0.30, 0.03),
	},
	ReferenceModelEntry {
		pattern: "gemini-3.5-flash",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(1.50, 9.00, 1.50, 0.15),
	},
	ReferenceModelEntry {
		pattern: "gemini-2.5-flash",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.30, 2.50, 0.30, 0.03),
	},
	ReferenceModelEntry {
		pattern: "gemini-2.0-flash",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.10, 0.40, 0.10, 0.025),
	},
	ReferenceModelEntry {
		pattern: "phi-4-multimodal",
		capabilities: caps(true, false, true, 131_072),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "kimi-k2-thinking",
		capabilities: caps(false, false, true, 256_000),
		pricing: pricing(0.60, 2.50, 0.60, 0.15),
	},
	ReferenceModelEntry {
		pattern: "moonshot-v1-128k",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(2.00, 5.00, 2.00, 2.00),
	},
	ReferenceModelEntry {
		// Haiku 5.5: base rates through 100k prompt tokens; cost helpers apply
		// the 5x long-context tier above that threshold.
		pattern: "claude-haiku-5-5",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(0.10, 0.50, 0.125, 0.01),
	},
	ReferenceModelEntry {
		pattern: "claude-haiku-4-5",
		capabilities: caps(true, false, true, 200_000),
		pricing: pricing(1.00, 5.00, 1.25, 0.10),
	},
	ReferenceModelEntry {
		pattern: "claude-3-5-haiku",
		capabilities: caps(true, false, false, 200_000),
		pricing: pricing(0.80, 4.00, 1.00, 0.08),
	},
	ReferenceModelEntry {
		pattern: "gpt-realtime-1.5",
		capabilities: caps(false, false, true, 32_000),
		pricing: pricing(4.00, 16.00, 4.00, 0.40),
	},
	ReferenceModelEntry {
		pattern: "gpt-realtime-2.1-mini",
		capabilities: caps(true, false, true, 128_000),
		pricing: pricing(0.60, 2.40, 0.60, 0.06),
	},
	ReferenceModelEntry {
		pattern: "gpt-realtime-2.1",
		capabilities: caps(true, false, true, 128_000),
		pricing: pricing(4.00, 24.00, 4.00, 0.40),
	},
	ReferenceModelEntry {
		// GPT-Realtime-2 family: 128K context, text/audio/image input
		// (verified Sep 30, 2026). Must follow the gpt-realtime-2.1 rows.
		pattern: "gpt-realtime-2",
		capabilities: caps(true, false, true, 128_000),
		pricing: pricing(4.00, 24.00, 4.00, 0.40),
	},
	ReferenceModelEntry {
		pattern: "o3-deep-research",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(5.00, 20.00, 5.00, 1.25),
	},
	ReferenceModelEntry {
		pattern: "qwen-2.5-vl-72b",
		capabilities: caps(true, true, true, 131_072),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "deepseek-v4-pro",
		capabilities: caps(false, false, true, 1_000_000),
		// 2026-08-16 peak/off-peak revision (matches providers/deepseek.rs) —
		// peak baseline; off-peak is half.
		pricing: pricing(1.32, 3.96, 1.32, 0.044),
	},
	ReferenceModelEntry {
		// Mistral Large 4 (Oct 2026 public preview): text+image input, 1M context
		// on Ollama Cloud (`mistral-large-4:cloud`). docs.mistral.ai/models/mistral-large-4-0
		// lists 0.70 in / 0.07 cached / 2.10 out (verified Dec 5, 2026) and no cache
		// write rate. Must precede the generic `mistral-large` row, which bills
		// Large 2's 2.00/6.00.
		pattern: "mistral-large-4",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(0.70, 2.10, 0.70, 0.07),
	},
	ReferenceModelEntry {
		pattern: "mistral-large-3",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.50, 1.50, 0.50, 0.125),
	},
	ReferenceModelEntry {
		pattern: "glm-4.6v-flashx",
		capabilities: caps(true, false, true, 128_000),
		pricing: pricing(0.04, 0.40, 0.00, 0.004),
	},
	ReferenceModelEntry {
		pattern: "moonshot-v1-32k",
		capabilities: caps(false, false, true, 32_768),
		pricing: pricing(1.00, 3.00, 1.00, 1.00),
	},
	ReferenceModelEntry {
		// Cache hits on the 5.2 pair are 0.025x input ($0.20), not the 0.1x
		// every other Claude uses.
		pattern: "claude-mythos-5-2",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(8.00, 40.00, 10.00, 0.20),
	},
	ReferenceModelEntry {
		// Cache hits on the 5.1 pair are 0.025x input ($0.25), not the 0.1x
		// every other Claude uses.
		pattern: "claude-mythos-5-1",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(10.00, 50.00, 12.50, 0.25),
	},
	ReferenceModelEntry {
		pattern: "claude-mythos-5",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(10.00, 50.00, 12.50, 1.00),
	},
	ReferenceModelEntry {
		pattern: "claude-opus-5-6",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(4.00, 20.00, 5.00, 0.20),
	},
	ReferenceModelEntry {
		pattern: "claude-opus-5-5",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(4.00, 20.00, 5.00, 0.20),
	},
	ReferenceModelEntry {
		pattern: "claude-opus-5",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(5.00, 25.00, 6.25, 0.50),
	},
	ReferenceModelEntry {
		pattern: "claude-opus-4-7",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(5.00, 25.00, 6.25, 0.50),
	},
	ReferenceModelEntry {
		pattern: "claude-opus-4-6",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(5.00, 25.00, 6.25, 0.50),
	},
	ReferenceModelEntry {
		pattern: "claude-opus-4-5",
		capabilities: caps(true, false, true, 200_000),
		pricing: pricing(5.00, 25.00, 6.25, 0.50),
	},
	ReferenceModelEntry {
		pattern: "claude-opus-4-1",
		capabilities: caps(true, false, false, 200_000),
		pricing: pricing(15.00, 75.00, 18.75, 1.50),
	},
	ReferenceModelEntry {
		pattern: "claude-sonnet-4",
		capabilities: caps(true, false, false, 200_000),
		pricing: pricing(3.00, 15.00, 3.75, 0.30),
	},
	ReferenceModelEntry {
		pattern: "claude-3-sonnet",
		capabilities: caps(true, false, false, 200_000),
		pricing: pricing(3.00, 15.00, 3.75, 0.30),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.3-instant",
		capabilities: caps(false, false, true, 128_000),
		pricing: pricing(1.75, 14.00, 0.175, 0.175),
	},
	ReferenceModelEntry {
		pattern: "gpt-4.5-preview",
		capabilities: caps(false, false, true, 128_000),
		pricing: pricing(75.00, 150.00, 75.00, 75.00),
	},
	ReferenceModelEntry {
		pattern: "claude-opus-4-8",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(5.00, 25.00, 6.25, 0.50),
	},
	ReferenceModelEntry {
		// Cache hits on Sonnet 5.6 and 5.5 are 0.05x input ($0.10), not the 0.1x of
		// Claude Sonnet 5; listed first so the shorter pattern below does not match them.
		pattern: "claude-sonnet-5-6",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(2.00, 10.00, 2.50, 0.10),
	},
	ReferenceModelEntry {
		pattern: "claude-sonnet-5-5",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(2.00, 10.00, 2.50, 0.10),
	},
	ReferenceModelEntry {
		pattern: "claude-sonnet-5",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(2.00, 10.00, 2.50, 0.20),
	},
	ReferenceModelEntry {
		pattern: "seed-1-6-flash",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.075, 0.30, 0.075, 0.015),
	},
	ReferenceModelEntry {
		pattern: "glm-4-7-251222",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(0.60, 2.20, 0.60, 0.11),
	},
	ReferenceModelEntry {
		pattern: "llama-3.1-405b",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(3.00, 3.00, 3.00, 3.00),
	},
	ReferenceModelEntry {
		pattern: "qwen-2.5-vl-7b",
		capabilities: caps(true, true, true, 131_072),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "qwen-2.5-vl-3b",
		capabilities: caps(true, true, true, 131_072),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "mistral-medium",
		capabilities: caps(false, false, true, 32_768),
		pricing: pricing(2.70, 8.10, 2.70, 2.70),
	},
	ReferenceModelEntry {
		pattern: "gemini-3.1-pro",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(2.00, 12.00, 2.00, 0.20),
	},
	ReferenceModelEntry {
		pattern: "gemini-3-flash",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.50, 3.00, 0.50, 0.05),
	},
	ReferenceModelEntry {
		pattern: "gemini-2.5-pro",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(1.25, 10.00, 1.25, 0.125),
	},
	ReferenceModelEntry {
		pattern: "glm-4.7-flashx",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(0.07, 0.40, 0.00, 0.01),
	},
	ReferenceModelEntry {
		pattern: "glm-4.6v-flash",
		capabilities: caps(true, false, true, 128_000),
		pricing: pricing(0.00, 0.00, 0.00, 0.00),
	},
	ReferenceModelEntry {
		// Moonshot's vision guide: kimi-k3, kimi-k2.6, kimi-k2.7-code and
		// kimi-k2.7-code-highspeed "can also understand video content" (checked
		// 2026-10-06), so all four read video.
		pattern: "kimi-k2.7-code",
		capabilities: caps(true, true, true, 256_000),
		pricing: pricing(0.95, 4.00, 0.95, 0.19),
	},
	ReferenceModelEntry {
		// Alias without the "k" (self-hosted / gateway deployments name it this
		// way) — the sanitizer can't bridge a real letter difference, so an
		// explicit twin keeps these calls priced. Listed in TWINS.
		pattern: "kimi-2.7-code",
		capabilities: caps(true, true, true, 256_000),
		pricing: pricing(0.95, 4.00, 0.95, 0.19),
	},
	ReferenceModelEntry {
		pattern: "moonshot-v1-8k",
		capabilities: caps(false, false, true, 8_192),
		pricing: pricing(0.20, 2.00, 0.20, 0.20),
	},
	ReferenceModelEntry {
		pattern: "command-r-plus",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(2.50, 10.00, 2.50, 2.50),
	},
	ReferenceModelEntry {
		// Cache hits on the 5.2 pair are 0.025x input ($0.20), not the 0.1x
		// every other Claude uses.
		pattern: "claude-fable-5-2",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(8.00, 40.00, 10.00, 0.20),
	},
	ReferenceModelEntry {
		// Cache hits on the 5.1 pair are 0.025x input ($0.25), not the 0.1x
		// every other Claude uses.
		pattern: "claude-fable-5-1",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(10.00, 50.00, 12.50, 0.25),
	},
	ReferenceModelEntry {
		pattern: "claude-fable-5",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(10.00, 50.00, 12.50, 1.00),
	},
	ReferenceModelEntry {
		pattern: "claude-haiku-4",
		capabilities: caps(true, false, false, 200_000),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "claude-3-haiku",
		capabilities: caps(true, false, false, 200_000),
		pricing: pricing(0.25, 1.25, 0.30, 0.03),
	},
	ReferenceModelEntry {
		pattern: "gpt-audio-mini",
		capabilities: caps(false, false, true, 128_000),
		pricing: pricing(0.60, 2.40, 0.60, 0.60),
	},
	ReferenceModelEntry {
		// Structured output verified against the live openrouter route
		// (2026-08-23): the catalogue advertises structured_outputs=false for
		// this model, but a strict json_schema request is honoured. The probe,
		// not the catalogue flag, decides — an entry missing here falls back to
		// "enforces", which would be right by luck rather than by measurement.
		pattern: "qwen-3.7-flash",
		capabilities: caps(true, true, true, 1_000_000),
		pricing: pricing(0.03, 0.13, 0.03, 0.006),
	},
	ReferenceModelEntry {
		pattern: "qwen-3.6-flash",
		capabilities: caps(true, true, true, 1_000_000),
		pricing: pricing(0.25, 1.50, 0.25, 0.025),
	},
	ReferenceModelEntry {
		// Groq preview route: image/text input, JSON object mode, 131K context.
		pattern: "qwen-3.6-27b",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.60, 3.00, 0.60, 0.60),
	},
	ReferenceModelEntry {
		// Qwen-Long: text-generation model for ultra-long context. The context
		// window is 10M tokens, but HTTP requests carry at most 1M tokens —
		// longer content must be submitted as a file — so 1M is the ceiling
		// for a request this client can send.
		// https://www.alibabacloud.com/help/en/model-studio/qwen-long
		// Model Studio lists it for China (Beijing) only and publishes no
		// international USD rate, so no baseline price is declared here.
		// JSON object mode only, so the response is not guaranteed to conform
		// to a supplied schema.
		pattern: "qwen-long",
		capabilities: caps(false, false, false, 1_000_000),
		pricing: None,
	},
	ReferenceModelEntry {
		// Qwen3.5-Omni-Plus (Mar 2026 snapshot): text/image/video/audio input,
		// 262K context window and a 196,608-token input cap. Model Studio
		// international list price; context caching is unsupported, so cache
		// hits bill at the input rate.
		pattern: "qwen-3.5-omni-plus",
		capabilities: caps(true, true, false, 196_608),
		pricing: pricing(1.40, 8.30, 1.40, 1.40),
	},
	ReferenceModelEntry {
		// Qwen3.5-Omni-Flash (Mar 2026): text/image/video/audio input, 262K
		// context window and a 196,608-token input cap. Model Studio
		// international list price; context caching and structured output are
		// unsupported, so cache hits bill at the input rate.
		pattern: "qwen-3.5-omni-flash",
		capabilities: caps(true, true, false, 196_608),
		pricing: pricing(0.40, 2.20, 0.40, 0.40),
	},
	ReferenceModelEntry {
		// Qwen3-Omni-Flash: Model Studio international text rates; not on the
		// implicit-cache list, so cache hits bill at the input rate. The model
		// page with its context window could not be read, so no capabilities.
		pattern: "qwen-3-omni-flash",
		capabilities: None,
		pricing: pricing(0.43, 1.66, 0.43, 0.43),
	},
	ReferenceModelEntry {
		pattern: "qwen-3.5-flash",
		capabilities: caps(true, true, true, 1_000_000),
		pricing: pricing(0.10, 0.40, 0.10, 0.01),
	},
	ReferenceModelEntry {
		pattern: "qwen-3-vl-plus",
		capabilities: caps(true, true, true, 262_144),
		pricing: pricing(0.20, 1.60, 0.20, 0.02),
	},
	ReferenceModelEntry {
		pattern: "seed-2-0-code",
		capabilities: caps(true, true, true, 256_000),
		pricing: pricing(0.50, 3.00, 0.50, 0.10),
	},
	ReferenceModelEntry {
		pattern: "seed-2-0-lite",
		capabilities: caps(true, true, true, 256_000),
		pricing: pricing(0.25, 2.00, 0.25, 0.05),
	},
	ReferenceModelEntry {
		pattern: "seed-2-0-mini",
		capabilities: caps(true, true, true, 256_000),
		pricing: pricing(0.10, 0.40, 0.10, 0.02),
	},
	ReferenceModelEntry {
		pattern: "llama-4-scout",
		capabilities: caps(true, false, true, 524_288),
		pricing: pricing(0.08, 0.30, 0.08, 0.08),
	},
	ReferenceModelEntry {
		pattern: "llama-3.3-70b",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.60, 0.60, 0.60, 0.60),
	},
	ReferenceModelEntry {
		pattern: "llama-3.1-70b",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.60, 0.60, 0.60, 0.60),
	},
	ReferenceModelEntry {
		pattern: "qwen-3.5-397b",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.60, 3.60, 0.60, 0.35),
	},
	ReferenceModelEntry {
		// Mistral Large 3 (Dec 2025), on OpenRouter; cheaper than the Large 2
		// generation the generic row prices, which it must precede.
		pattern: "mistral-large-2512",
		capabilities: caps(true, false, true, 262_144),
		pricing: pricing(0.50, 1.50, 0.50, 0.05),
	},
	ReferenceModelEntry {
		pattern: "mistral-large",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(2.00, 6.00, 2.00, 2.00),
	},
	ReferenceModelEntry {
		pattern: "mistral-small",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.10, 0.30, 0.10, 0.10),
	},
	ReferenceModelEntry {
		pattern: "mixtral-8x22b",
		capabilities: caps(false, false, true, 65_536),
		pricing: pricing(0.90, 0.90, 0.90, 0.90),
	},
	ReferenceModelEntry {
		pattern: "grok-4.20-multi-agent",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(1.25, 2.50, 1.25, 0.20),
	},
	ReferenceModelEntry {
		pattern: "grok-4.20",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(1.25, 2.50, 1.25, 0.20),
	},
	ReferenceModelEntry {
		pattern: "grok-build-latest",
		capabilities: caps(true, false, true, 500_000),
		pricing: pricing(2.00, 6.00, 2.00, 0.30),
	},
	ReferenceModelEntry {
		pattern: "grok-build-0.1",
		capabilities: caps(true, false, true, 256_000),
		pricing: pricing(1.00, 2.00, 1.00, 0.20),
	},
	ReferenceModelEntry {
		pattern: "grok-code-fast",
		capabilities: caps(true, false, true, 256_000),
		pricing: pricing(1.00, 2.00, 1.00, 0.20),
	},
	ReferenceModelEntry {
		pattern: "grok-4.5",
		capabilities: caps(true, false, true, 500_000),
		pricing: pricing(2.00, 6.00, 2.00, 0.30),
	},
	ReferenceModelEntry {
		pattern: "grok-4.7",
		capabilities: caps(true, false, true, 500_000),
		pricing: pricing(2.00, 6.00, 2.00, 0.50),
	},
	ReferenceModelEntry {
		pattern: "grok-4.6",
		capabilities: caps(true, false, true, 500_000),
		pricing: pricing(2.00, 6.00, 2.00, 0.50),
	},
	ReferenceModelEntry {
		pattern: "grok-4.3",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(1.25, 2.50, 1.25, 0.20),
	},
	ReferenceModelEntry {
		// OpenRouter's `~x-ai/grok-latest` follows Grok 4.7 (catalog, Dec 31, 2026).
		// It is not xAI's own `grok-latest`, which `xai.rs` prices as Grok 4.3.
		pattern: "grok-latest",
		capabilities: caps(true, false, true, 500_000),
		pricing: pricing(2.00, 6.00, 2.00, 0.50),
	},
	ReferenceModelEntry {
		pattern: "grok-4.1-fast",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(1.25, 2.50, 1.25, 0.20),
	},
	ReferenceModelEntry {
		pattern: "glm-5.1-turbo",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(1.40, 4.40, 0.00, 0.26),
	},
	ReferenceModelEntry {
		pattern: "glm-4.7-flash",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(0.00, 0.00, 0.00, 0.00),
	},
	ReferenceModelEntry {
		pattern: "glm-4.5-flash",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.00, 0.00, 0.00, 0.00),
	},
	ReferenceModelEntry {
		pattern: "kimi-k2-turbo",
		capabilities: caps(false, false, true, 256_000),
		pricing: pricing(1.15, 8.00, 1.15, 0.15),
	},
	ReferenceModelEntry {
		pattern: "claude-opus-4",
		capabilities: caps(true, false, false, 200_000),
		pricing: pricing(15.00, 75.00, 18.75, 1.50),
	},
	ReferenceModelEntry {
		pattern: "claude-3-opus",
		capabilities: caps(true, false, false, 200_000),
		pricing: pricing(15.00, 75.00, 18.75, 1.50),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.3-codex",
		capabilities: caps(true, false, true, 272_000),
		pricing: pricing(1.75, 14.00, 1.75, 0.175),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.2-codex",
		capabilities: caps(true, false, true, 272_000),
		pricing: pricing(1.75, 14.00, 1.75, 0.175),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.1-codex",
		capabilities: caps(true, false, true, 400_000),
		pricing: pricing(1.25, 10.00, 1.25, 0.125),
	},
	ReferenceModelEntry {
		pattern: "gpt-audio-1.5",
		capabilities: caps(false, false, true, 128_000),
		pricing: pricing(2.50, 10.00, 2.50, 2.50),
	},
	ReferenceModelEntry {
		pattern: "gpt-3.5-turbo-1106",
		capabilities: caps(false, false, true, 16_385),
		pricing: pricing(1.00, 2.00, 1.00, 1.00),
	},
	ReferenceModelEntry {
		pattern: "gpt-3.5-turbo",
		capabilities: caps(false, false, true, 16_385),
		pricing: pricing(0.50, 1.50, 0.50, 0.50),
	},
	ReferenceModelEntry {
		pattern: "qwen-3.7-plus",
		capabilities: caps(true, true, true, 1_000_000),
		pricing: pricing(0.32, 1.28, 0.32, 0.064),
	},
	ReferenceModelEntry {
		pattern: "qwen-3.6-plus",
		capabilities: caps(true, true, true, 1_000_000),
		pricing: pricing(0.50, 3.00, 0.50, 0.05),
	},
	ReferenceModelEntry {
		pattern: "qwen-3.5-plus",
		capabilities: caps(true, true, true, 1_000_000),
		pricing: pricing(0.40, 2.40, 0.40, 0.04),
	},
	ReferenceModelEntry {
		// Seed 2.1 Turbo (Aug 2026): multimodal, 262K context; no cache rates
		// published, so cache columns mirror the input price.
		pattern: "seed-2-1-turbo",
		capabilities: caps(true, true, true, 262_144),
		pricing: pricing(0.50, 2.50, 0.50, 0.50),
	},
	ReferenceModelEntry {
		// Seed 2.1 Pro: ByteDance publishes no USD card — ¥6/¥30/¥1.2 cache-hit
		// converted at ~7.1 CNY/USD. Context unpublished; 256K carried from
		// Seed 2.0 Pro by trackers.
		pattern: "seed-2-1-pro",
		capabilities: caps(true, false, true, 256_000),
		pricing: pricing(0.85, 4.15, 0.85, 0.17),
	},
	ReferenceModelEntry {
		pattern: "seed-2-0-pro",
		capabilities: caps(true, true, true, 256_000),
		pricing: pricing(0.50, 3.00, 0.50, 0.10),
	},
	ReferenceModelEntry {
		pattern: "llama-3.2-3b",
		capabilities: caps(false, false, true, 131_072),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "llama-3.2-1b",
		capabilities: caps(false, false, true, 131_072),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "llama-3.1-8b",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.10, 0.10, 0.10, 0.10),
	},
	ReferenceModelEntry {
		// Qwen3.8-Omni-Flash (Sep 2026): text/image/audio/video input, 1M
		// context. Model Studio international list price.
		pattern: "qwen-3.8-omni-flash",
		capabilities: caps(true, true, true, 1_000_000),
		pricing: pricing(0.15, 0.47, 0.15, 0.016),
	},
	ReferenceModelEntry {
		// Qwen3.8-Flash (Aug 2026): multimodal MoE (125B total / 6B active),
		// 1M context, structured output honoured on the OpenRouter route.
		// Baseline = Model Studio list price; the cache-hit rate is outside the
		// public 20% rule (console only) and matches providers/alibaba.rs.
		pattern: "qwen-3.8-flash",
		capabilities: caps(true, true, true, 1_000_000),
		pricing: pricing(0.15, 0.47, 0.15, 0.016),
	},
	ReferenceModelEntry {
		// Qwen3.8-27B (Aug 2026 open weights): dense vision-language, 262K
		// native context (Groq serves 131K). Baseline from OpenRouter.
		pattern: "qwen-3.8-27b",
		capabilities: caps(true, true, true, 262_144),
		pricing: pricing(0.35, 2.75, 0.35, 0.35),
	},
	ReferenceModelEntry {
		// Qwen4-Max (Nov 2026): 1M context, text/image/video input. Model
		// Studio international list price. Cache write is the explicit
		// 5-minute rate; providers/alibaba.rs bills writes at the input rate
		// because it only uses the implicit cache.
		pattern: "qwen-4-max",
		capabilities: caps(true, true, true, 1_000_000),
		pricing: pricing(1.50, 4.50, 1.875, 0.075),
	},
	ReferenceModelEntry {
		// Macaron models from `mindlab` on Model Studio (Nov 2026), Singapore
		// list price (matches providers/alibaba.rs). The coding variant adds
		// image input.
		pattern: "macaron-v1.1-coding-venti",
		capabilities: caps(true, false, true, 1_048_576),
		pricing: pricing(1.19, 3.74, 1.19, 0.22),
	},
	ReferenceModelEntry {
		// The -pro, -max and -ultra variants (Model Studio model pages, Singapore,
		// Dec 31, 2026) must precede macaron-v1.1-venti.
		pattern: "macaron-v1.1-venti-pro",
		capabilities: caps(true, false, true, 1_048_576),
		pricing: pricing(2.00, 10.00, 2.00, 0.10),
	},
	ReferenceModelEntry {
		pattern: "macaron-v1.1-venti-max",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(4.00, 20.00, 4.00, 0.20),
	},
	ReferenceModelEntry {
		pattern: "macaron-v1.1-venti-ultra",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(4.00, 20.00, 4.00, 0.20),
	},
	ReferenceModelEntry {
		pattern: "macaron-v1.1-venti",
		capabilities: caps(false, false, true, 1_048_576),
		pricing: pricing(1.19, 3.74, 1.19, 0.22),
	},
	ReferenceModelEntry {
		pattern: "macaron-v1-tall",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.45, 2.60, 0.45, 0.08),
	},
	ReferenceModelEntry {
		// Qwen3.8-Max-Prime (Sep 2026): Model Studio sells it in the China
		// region only; baseline from OpenRouter. Must precede qwen-3.8-max.
		pattern: "qwen-3.8-max-prime",
		capabilities: caps(true, true, true, 1_000_000),
		pricing: pricing(4.00, 12.00, 4.00, 0.50),
	},
	ReferenceModelEntry {
		// Qwen3.8-Max-0902 (Sep 2026 snapshot): listed at the moving alias's
		// rates. Must precede qwen-3.8-max.
		pattern: "qwen-3.8-max-0902",
		capabilities: caps(true, true, true, 1_000_000),
		pricing: pricing(2.00, 6.00, 2.50, 0.25),
	},
	ReferenceModelEntry {
		pattern: "qwen-3.8-max",
		capabilities: caps(true, true, true, 1_000_000),
		// Baseline from OpenRouter (qwen3.8-max-0902); Alibaba-direct rates
		// live in providers/alibaba.rs.
		pricing: pricing(2.00, 6.00, 2.50, 0.25),
	},
	ReferenceModelEntry {
		pattern: "qwen-3.7-max",
		capabilities: caps(false, false, true, 1_000_000),
		pricing: pricing(2.50, 7.50, 2.50, 0.50),
	},
	ReferenceModelEntry {
		pattern: "qwen-2.5-72b",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.60, 0.60, 0.60, 0.60),
	},
	ReferenceModelEntry {
		pattern: "qwen-2.5-32b",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.10, 0.10, 0.10, 0.10),
	},
	ReferenceModelEntry {
		pattern: "mixtral-8x7b",
		capabilities: caps(false, false, true, 32_768),
		pricing: pricing(0.24, 0.24, 0.24, 0.24),
	},
	ReferenceModelEntry {
		pattern: "gemma-3n-e4b",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.02, 0.04, 0.02, 0.02),
	},
	ReferenceModelEntry {
		// Image-generation model; see the Gemini image rows above.
		pattern: "gemini-3-pro-image",
		capabilities: caps(true, false, false, 65_536),
		pricing: pricing(2.00, 12.00, 2.00, 2.00),
	},
	ReferenceModelEntry {
		pattern: "gemini-3-pro",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(2.00, 12.00, 2.00, 0.20),
	},
	ReferenceModelEntry {
		pattern: "glm-5v-turbo",
		capabilities: caps(true, false, true, 200_000),
		pricing: pricing(1.20, 4.00, 0.00, 0.24),
	},
	ReferenceModelEntry {
		pattern: "glm-4.5-airx",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(1.10, 4.50, 0.00, 0.22),
	},
	ReferenceModelEntry {
		pattern: "minimax-m2.7",
		capabilities: caps(false, false, false, 204_800),
		pricing: pricing(0.30, 1.20, 0.375, 0.06),
	},
	ReferenceModelEntry {
		pattern: "minimax-m2.5",
		capabilities: caps(false, false, false, 204_800),
		pricing: pricing(0.30, 1.20, 0.375, 0.03),
	},
	ReferenceModelEntry {
		pattern: "minimax-m2.1",
		capabilities: caps(false, false, false, 204_800),
		pricing: pricing(0.27, 0.95, 0.27, 0.027),
	},
	ReferenceModelEntry {
		pattern: "phi-3-vision",
		capabilities: caps(true, false, true, 131_072),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "kimi-k2-0915",
		capabilities: caps(false, false, true, 256_000),
		pricing: pricing(0.60, 2.50, 0.60, 0.15),
	},
	ReferenceModelEntry {
		pattern: "kimi-k2-0905",
		capabilities: caps(false, false, true, 256_000),
		pricing: pricing(0.60, 2.50, 0.60, 0.15),
	},
	ReferenceModelEntry {
		pattern: "kimi-k2-0711",
		capabilities: caps(false, false, true, 256_000),
		pricing: pricing(0.60, 2.50, 0.60, 0.15),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.4-mini",
		capabilities: caps(true, false, true, 272_000),
		pricing: pricing(0.75, 4.50, 0.75, 0.075),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.4-nano",
		capabilities: caps(true, false, true, 272_000),
		pricing: pricing(0.20, 1.25, 0.20, 0.02),
	},
	ReferenceModelEntry {
		pattern: "gpt-4.1-mini",
		capabilities: caps(true, false, true, 1_047_576),
		pricing: pricing(0.40, 1.60, 0.40, 0.10),
	},
	ReferenceModelEntry {
		pattern: "gpt-4.1-nano",
		capabilities: caps(true, false, true, 1_047_576),
		pricing: pricing(0.10, 0.40, 0.10, 0.025),
	},
	ReferenceModelEntry {
		pattern: "gpt-realtime",
		capabilities: caps(false, false, true, 32_000),
		pricing: pricing(4.00, 16.00, 4.00, 0.40),
	},
	ReferenceModelEntry {
		pattern: "gpt-oss-120b",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.35, 0.75, 0.35, 0.35),
	},
	ReferenceModelEntry {
		pattern: "qwen-3.6-max",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(1.30, 7.80, 1.30, 0.13),
	},
	ReferenceModelEntry {
		pattern: "llama-3-70b",
		capabilities: caps(false, false, true, 8_192),
		pricing: pricing(0.60, 0.60, 0.60, 0.60),
	},
	ReferenceModelEntry {
		pattern: "qwen-3.5-9b",
		capabilities: caps(true, true, true, 262_144),
		pricing: pricing(0.17, 0.25, 0.17, 0.17),
	},
	ReferenceModelEntry {
		pattern: "qwen-3-235b",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.60, 1.20, 0.60, 0.60),
	},
	ReferenceModelEntry {
		pattern: "qwen-2.5-vl",
		capabilities: caps(true, true, true, 131_072),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "qwen-2.5-7b",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.05, 0.05, 0.05, 0.05),
	},
	ReferenceModelEntry {
		pattern: "deepseek-v4",
		capabilities: caps(false, false, true, 1_000_000),
		// Generic fallback rides flash peak rates (off-peak is half).
		pricing: pricing(0.44, 1.32, 0.44, 0.014),
	},
	ReferenceModelEntry {
		pattern: "deepseek-v3",
		capabilities: caps(false, false, true, 65_536),
		pricing: pricing(0.28, 0.42, 0.28, 0.028),
	},
	ReferenceModelEntry {
		pattern: "deepseek-r1",
		capabilities: caps(false, false, true, 65_536),
		pricing: pricing(0.28, 0.42, 0.28, 0.028),
	},
	ReferenceModelEntry {
		pattern: "deepseek-v2",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.14, 0.28, 0.14, 0.014),
	},
	ReferenceModelEntry {
		pattern: "grok-4-fast",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(1.25, 2.50, 1.25, 0.20),
	},
	ReferenceModelEntry {
		pattern: "gemma-4-31b",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.20, 0.20, 0.20, 0.20),
	},
	ReferenceModelEntry {
		pattern: "gemma-4-26b",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.20, 0.20, 0.20, 0.20),
	},
	ReferenceModelEntry {
		pattern: "gemma-4-e4b",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.05, 0.05, 0.05, 0.05),
	},
	ReferenceModelEntry {
		pattern: "gemma-4-e2b",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.02, 0.02, 0.02, 0.02),
	},
	ReferenceModelEntry {
		pattern: "gemma-3-27b",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.20, 0.20, 0.20, 0.20),
	},
	ReferenceModelEntry {
		pattern: "gemma-3-12b",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.10, 0.10, 0.10, 0.10),
	},
	ReferenceModelEntry {
		pattern: "gemma-2-27b",
		capabilities: caps(false, false, true, 8_192),
		pricing: pricing(0.20, 0.20, 0.20, 0.20),
	},
	ReferenceModelEntry {
		pattern: "glm-5-turbo",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(1.20, 4.00, 0.00, 0.24),
	},
	ReferenceModelEntry {
		pattern: "glm-4.5-air",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.20, 1.10, 0.00, 0.03),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.5-pro",
		capabilities: caps(true, false, true, 1_050_000),
		pricing: pricing(30.00, 180.00, 30.00, 30.00),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.4-pro",
		capabilities: caps(true, false, true, 1_050_000),
		pricing: pricing(30.00, 180.00, 30.00, 30.00),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.2-pro",
		capabilities: caps(true, false, true, 400_000),
		pricing: pricing(21.00, 168.00, 21.00, 21.00),
	},
	ReferenceModelEntry {
		pattern: "gpt-5-codex",
		capabilities: caps(false, false, true, 272_000),
		pricing: pricing(1.25, 10.00, 1.25, 0.125),
	},
	ReferenceModelEntry {
		pattern: "gpt-4o-mini",
		capabilities: caps(true, false, true, 128_000),
		pricing: pricing(0.15, 0.60, 0.15, 0.075),
	},
	ReferenceModelEntry {
		pattern: "gpt-4-turbo",
		capabilities: caps(true, false, true, 128_000),
		pricing: pricing(10.00, 30.00, 10.00, 10.00),
	},
	ReferenceModelEntry {
		pattern: "gpt-oss-20b",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.03, 0.10, 0.03, 0.03),
	},
	ReferenceModelEntry {
		pattern: "llama-3-8b",
		capabilities: caps(false, false, true, 8_192),
		pricing: pricing(0.10, 0.10, 0.10, 0.10),
	},
	ReferenceModelEntry {
		pattern: "qwen-3-32b",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.10, 0.10, 0.10, 0.10),
	},
	ReferenceModelEntry {
		pattern: "qwen-2-72b",
		capabilities: caps(false, false, true, 131_072),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "mistral-7b",
		capabilities: caps(false, false, false, 32_768),
		pricing: pricing(0.05, 0.05, 0.05, 0.05),
	},
	ReferenceModelEntry {
		pattern: "gemma-3-4b",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.05, 0.05, 0.05, 0.05),
	},
	ReferenceModelEntry {
		pattern: "gemma-2-9b",
		capabilities: caps(false, false, true, 8_192),
		pricing: pricing(0.05, 0.05, 0.05, 0.05),
	},
	ReferenceModelEntry {
		pattern: "minimax-m4",
		capabilities: caps(true, true, false, 1_000_000),
		pricing: pricing(0.80, 3.10, 0.0, 0.05),
	},
	ReferenceModelEntry {
		pattern: "minimax-m3",
		capabilities: caps(true, true, false, 1_000_000),
		pricing: pricing(0.30, 1.20, 0.0, 0.06),
	},
	ReferenceModelEntry {
		pattern: "minimax-m2",
		capabilities: caps(false, false, false, 204_800),
		pricing: pricing(0.30, 1.20, 0.375, 0.03),
	},
	ReferenceModelEntry {
		pattern: "gpt-5-mini",
		capabilities: caps(true, false, true, 272_000),
		pricing: pricing(0.25, 2.00, 0.25, 0.025),
	},
	ReferenceModelEntry {
		pattern: "gpt-5-nano",
		capabilities: caps(true, false, true, 272_000),
		pricing: pricing(0.05, 0.40, 0.05, 0.005),
	},
	ReferenceModelEntry {
		pattern: "qwen-3-max",
		capabilities: None,
		pricing: pricing(1.20, 6.00, 1.20, 0.12),
	},
	ReferenceModelEntry {
		pattern: "qwen-flash",
		capabilities: None,
		pricing: pricing(0.05, 0.40, 0.05, 0.005),
	},
	ReferenceModelEntry {
		pattern: "qwen-turbo",
		capabilities: None,
		pricing: pricing(0.05, 0.20, 0.05, 0.005),
	},
	ReferenceModelEntry {
		pattern: "moondream",
		capabilities: caps(true, false, false, 8_192),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "qwen-3-8b",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.05, 0.05, 0.05, 0.05),
	},
	ReferenceModelEntry {
		pattern: "qwen-2-vl",
		capabilities: caps(true, true, true, 32_768),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "codestral",
		capabilities: caps(false, false, true, 262_144),
		pricing: pricing(0.30, 0.90, 0.30, 0.30),
	},
	ReferenceModelEntry {
		pattern: "glm-4.5-x",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(2.20, 8.90, 0.00, 0.45),
	},
	ReferenceModelEntry {
		pattern: "kimi-k2.6",
		capabilities: caps(true, true, true, 256_000),
		pricing: pricing(0.95, 4.00, 0.95, 0.16),
	},
	ReferenceModelEntry {
		// Alias twin of kimi-k2.6 (see kimi-2.7-code above).
		pattern: "kimi-2.6",
		capabilities: caps(true, true, true, 256_000),
		pricing: pricing(0.95, 4.00, 0.95, 0.16),
	},
	ReferenceModelEntry {
		pattern: "kimi-k2.5",
		capabilities: caps(true, false, true, 256_000),
		pricing: pricing(0.60, 3.00, 0.60, 0.10),
	},
	ReferenceModelEntry {
		pattern: "command-r",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.15, 0.60, 0.15, 0.15),
	},
	ReferenceModelEntry {
		pattern: "gpt-5-pro",
		capabilities: caps(false, false, true, 400_000),
		pricing: pricing(15.00, 120.00, 15.00, 15.00),
	},
	ReferenceModelEntry {
		pattern: "gpt-audio",
		capabilities: caps(false, false, true, 128_000),
		pricing: pricing(2.50, 10.00, 2.50, 2.50),
	},
	ReferenceModelEntry {
		pattern: "gpt-4-32k",
		capabilities: caps(false, false, true, 32_768),
		pricing: pricing(60.00, 120.00, 60.00, 60.00),
	},
	ReferenceModelEntry {
		pattern: "starcoder",
		capabilities: caps(false, false, false, 8_192),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "qwen-plus",
		capabilities: None,
		pricing: pricing(0.40, 1.20, 0.40, 0.04),
	},
	ReferenceModelEntry {
		pattern: "bakllava",
		capabilities: caps(true, false, false, 4_096),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "seed-1-8",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.25, 2.00, 0.25, 0.05),
	},
	ReferenceModelEntry {
		pattern: "seed-1-6",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.25, 2.00, 0.25, 0.05),
	},
	ReferenceModelEntry {
		pattern: "glm-4.6v",
		capabilities: caps(true, false, true, 128_000),
		pricing: pricing(0.30, 0.90, 0.00, 0.05),
	},
	ReferenceModelEntry {
		pattern: "glm-4.5v",
		capabilities: caps(true, false, true, 131_072),
		pricing: pricing(0.60, 1.80, 0.00, 0.11),
	},
	ReferenceModelEntry {
		pattern: "qwen-max",
		capabilities: None,
		pricing: pricing(1.60, 6.40, 1.60, 0.16),
	},
	ReferenceModelEntry {
		pattern: "pixtral",
		capabilities: caps(true, false, true, 131_072),
		pricing: None,
	},
	ReferenceModelEntry {
		// GLM-5.4 (Nov 23, 2026): video/image/text/file input, 1M context per
		// Z.ai's model guide. Official price (docs.z.ai pricing, 2026-12-05), cache
		// storage limited-time free; matches the zai PRICING row.
		pattern: "glm-5.4",
		capabilities: caps(true, true, true, 1_000_000),
		pricing: pricing(1.40, 4.40, 0.00, 0.26),
	},
	ReferenceModelEntry {
		// GLM-5.3-Prime (Sep 2026): not on Z.ai's international price list;
		// baseline from OpenRouter. Must precede glm-5.3.
		pattern: "glm-5.3-prime",
		capabilities: caps(false, false, false, 1_000_000),
		pricing: pricing(1.68, 5.28, 0.00, 0.336),
	},
	ReferenceModelEntry {
		// GLM-5.3-FlashX-Legal: the legal-tuned FlashX variant, listed at the
		// same rates. Must precede glm-5.3-flashx.
		pattern: "glm-5.3-flashx-legal",
		capabilities: caps(true, true, false, 1_000_000),
		pricing: pricing(0.37, 1.25, 0.00, 0.075),
	},
	ReferenceModelEntry {
		// GLM-5.3-FlashX: faster Flash variant with image/video input.
		// Must precede glm-5.3.
		pattern: "glm-5.3-flashx",
		capabilities: caps(true, true, false, 1_000_000),
		pricing: pricing(0.37, 1.25, 0.00, 0.075),
	},
	ReferenceModelEntry {
		// Native image/video input and 1M context. Must precede glm-5.3.
		pattern: "glm-5.3-flash",
		capabilities: caps(true, true, true, 1_000_000),
		pricing: pricing(0.15, 0.50, 0.00, 0.03),
	},
	ReferenceModelEntry {
		// OpenCode's temporary fast route at twice the GLM-5.3 rate
		// (https://opencode.ai/docs/zen, 2026-12-22). Must precede glm-5.3.
		pattern: "glm-5.3-fast",
		capabilities: caps(false, false, true, 1_000_000),
		pricing: pricing(2.80, 8.80, 0.00, 0.52),
	},
	ReferenceModelEntry {
		// GLM-5.3 is text-only with a 1M context window.
		pattern: "glm-5.3",
		capabilities: caps(false, false, true, 1_000_000),
		pricing: pricing(1.40, 4.40, 0.00, 0.26),
	},
	ReferenceModelEntry {
		pattern: "glm-5.2",
		capabilities: caps(false, false, true, 1_000_000),
		pricing: pricing(1.40, 4.40, 0.00, 0.26),
	},
	ReferenceModelEntry {
		pattern: "glm-5.1",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(1.40, 4.40, 0.00, 0.26),
	},
	ReferenceModelEntry {
		pattern: "glm-4.7",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(0.60, 2.20, 0.60, 0.11),
	},
	ReferenceModelEntry {
		pattern: "glm-4.6",
		capabilities: caps(false, false, true, 128_000),
		pricing: pricing(0.60, 2.20, 0.00, 0.11),
	},
	ReferenceModelEntry {
		pattern: "glm-4.5",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.60, 2.20, 0.00, 0.11),
	},
	ReferenceModelEntry {
		pattern: "glm-ocr",
		capabilities: caps(true, false, false, 128_000),
		pricing: pricing(0.03, 0.03, 0.00, 0.00),
	},
	ReferenceModelEntry {
		// Inkling 2 Mini (Nov 20, 2026): open-weights 26.4B / 3.4B-active looped MoE
		// with image input, 256K context on Tinker, the only host listing it; pricing
		// from Tinker's models page (2026-11-24). Must precede inkling (substring match).
		pattern: "inkling-2-mini",
		capabilities: caps(true, false, false, 262_144),
		pricing: pricing(0.15, 0.50, 0.00, 0.015),
	},
	ReferenceModelEntry {
		// Inkling 2 Small: 594B / 17B-active MoE with vision, 256K context on
		// Tinker, the only host listing it; pricing from Tinker's models page
		// (2026-11-07). Must precede inkling-small and inkling (substring match).
		pattern: "inkling-2-small",
		capabilities: caps(true, false, false, 262_144),
		pricing: pricing(0.30, 1.00, 0.00, 0.03),
	},
	ReferenceModelEntry {
		// Inkling Small (Jul 29, 2026) — same partner-served setup as Inkling
		// below; pricing from Together, verified Aug 3, 2026. Must stay above
		// the bare "inkling" entry (substring match, first entry wins).
		pattern: "inkling-small",
		capabilities: caps(true, false, true, 1_048_576),
		pricing: pricing(0.50, 1.20, 0.00, 0.10),
	},
	ReferenceModelEntry {
		// Thinking Machines Inkling (open-weights, no first-party inference API;
		// served via partners — pricing from Together, verified July 17, 2026).
		pattern: "inkling",
		capabilities: caps(true, false, true, 524_288),
		pricing: pricing(1.00, 4.05, 0.00, 0.17),
	},
	ReferenceModelEntry {
		// Kimi K3.2 Flash: low-cost 1M-context model with image and video input
		// (https://platform.kimi.ai/docs/guide/kimi-k3-2-flash-quickstart,
		// 2026-12-23). Must precede kimi-k3.
		pattern: "kimi-k3.2-flash",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(0.30, 1.20, 0.30, 0.006),
	},
	ReferenceModelEntry {
		// Kimi K3.1 Pro HighSpeed: 2-3x faster variant of K3.1 Pro, listed at
		// twice the rate. Must precede kimi-k3.1-pro.
		pattern: "kimi-k3.1-pro-highspeed",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(4.00, 20.00, 4.00, 0.20),
	},
	ReferenceModelEntry {
		// OpenCode's temporary fast route at twice the K3.1 Pro rate
		// (https://opencode.ai/docs/zen, 2026-12-22). Must precede kimi-k3.1-pro.
		pattern: "kimi-k3.1-pro-fast",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(4.00, 20.00, 4.00, 0.40),
	},
	ReferenceModelEntry {
		// Alibaba's faster K3.1 Pro route at twice the base rate (model-pricing
		// page, 2026-12-23). Must precede kimi-k3.1-pro.
		pattern: "kimi-k3.1-pro-prime",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(4.00, 20.00, 4.00, 0.20),
	},
	ReferenceModelEntry {
		// Kimi K3.1 Pro: 3T-class multimodal reasoning flagship with a 1M
		// context window. Must precede kimi-k3.
		pattern: "kimi-k3.1-pro",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(2.00, 10.00, 2.00, 0.20),
	},
	ReferenceModelEntry {
		pattern: "kimi-k3",
		capabilities: caps(true, true, true, 1_048_576),
		pricing: pricing(3.00, 15.00, 3.00, 0.30),
	},
	ReferenceModelEntry {
		pattern: "kimi-k2",
		capabilities: caps(false, false, true, 256_000),
		pricing: pricing(0.60, 2.50, 0.60, 0.15),
	},
	ReferenceModelEntry {
		// GPT-5.5 Cyber: listed on the pricing page only, with no model card,
		// so capabilities fall through to gpt-5.5. Must precede gpt-5.5.
		pattern: "gpt-5.5-cyber",
		capabilities: None,
		pricing: pricing(12.50, 75.00, 12.50, 1.25),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.5",
		capabilities: caps(true, false, true, 1_050_000),
		pricing: pricing(5.00, 30.00, 5.00, 0.50),
	},
	ReferenceModelEntry {
		// OpenAI routes the bare alias to gpt-5.6-sol.
		pattern: "gpt-5.6",
		capabilities: caps(true, false, true, 922_000),
		pricing: pricing(5.00, 30.00, 6.25, 0.50),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.4",
		capabilities: caps(true, false, true, 1_050_000),
		pricing: pricing(2.50, 15.00, 2.50, 0.25),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.3",
		capabilities: caps(false, false, true, 400_000),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "gpt-5.2",
		capabilities: caps(true, false, true, 400_000),
		pricing: pricing(1.75, 14.00, 1.75, 0.175),
	},
	ReferenceModelEntry {
		pattern: "gpt-5.1",
		capabilities: caps(true, false, true, 400_000),
		pricing: pricing(1.25, 10.00, 1.25, 0.125),
	},
	ReferenceModelEntry {
		pattern: "gpt-4.1",
		capabilities: caps(true, false, true, 1_047_576),
		pricing: pricing(2.00, 8.00, 2.00, 0.50),
	},
	ReferenceModelEntry {
		pattern: "o4-mini",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(1.10, 4.40, 1.10, 0.275),
	},
	ReferenceModelEntry {
		pattern: "o3-mini",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(1.10, 4.40, 1.10, 0.55),
	},
	ReferenceModelEntry {
		pattern: "o1-mini",
		capabilities: caps(false, false, true, 128_000),
		pricing: pricing(1.10, 4.40, 1.10, 0.55),
	},
	ReferenceModelEntry {
		pattern: "codegen",
		capabilities: caps(false, false, false, 2_048),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "grok-4",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(1.25, 2.50, 1.25, 0.20),
	},
	ReferenceModelEntry {
		pattern: "grok-3",
		capabilities: caps(true, false, true, 1_000_000),
		pricing: pricing(1.25, 2.50, 1.25, 0.20),
	},
	ReferenceModelEntry {
		pattern: "glm-5v",
		capabilities: caps(true, false, true, 128_000),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "m2-her",
		capabilities: caps(false, false, false, 128_000),
		pricing: pricing(0.30, 1.20, 0.0, 0.0),
	},
	ReferenceModelEntry {
		pattern: "gpt-4o",
		capabilities: caps(true, false, true, 128_000),
		pricing: pricing(2.50, 10.00, 2.50, 1.25),
	},
	ReferenceModelEntry {
		pattern: "o3-pro",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(20.00, 80.00, 20.00, 20.00),
	},
	ReferenceModelEntry {
		pattern: "o1-pro",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(150.00, 600.00, 150.00, 150.00),
	},
	ReferenceModelEntry {
		pattern: "llava",
		capabilities: caps(true, false, false, 4_096),
		pricing: None,
	},
	ReferenceModelEntry {
		pattern: "glm-5",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(1.00, 3.20, 0.00, 0.20),
	},
	ReferenceModelEntry {
		pattern: "glm-4",
		capabilities: caps(false, false, true, 128_000),
		pricing: pricing(0.60, 2.20, 0.60, 0.06),
	},
	ReferenceModelEntry {
		pattern: "phi-4",
		capabilities: caps(false, false, true, 16_384),
		pricing: pricing(0.07, 0.14, 0.07, 0.07),
	},
	ReferenceModelEntry {
		pattern: "phi-3",
		capabilities: caps(false, false, true, 131_072),
		pricing: pricing(0.05, 0.10, 0.05, 0.05),
	},
	ReferenceModelEntry {
		pattern: "gpt-5",
		capabilities: caps(true, false, true, 272_000),
		pricing: pricing(1.25, 10.00, 1.25, 0.125),
	},
	ReferenceModelEntry {
		pattern: "gpt-4",
		capabilities: caps(false, false, true, 8_192),
		pricing: pricing(30.00, 60.00, 30.00, 30.00),
	},
	ReferenceModelEntry {
		pattern: "dbrx",
		capabilities: caps(false, false, true, 32_768),
		pricing: pricing(0.75, 0.75, 0.75, 0.75),
	},
	ReferenceModelEntry {
		pattern: "o3",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(2.00, 8.00, 2.00, 0.50),
	},
	ReferenceModelEntry {
		pattern: "o1",
		capabilities: caps(false, false, true, 200_000),
		pricing: pricing(15.00, 60.00, 15.00, 7.50),
	},
];

// A bare pattern such as `o3` must not match inside `nano-3-30b`, so the hit
// has to sit on a separator boundary at both ends.
fn matches_model(normalized: &str, pattern: &str) -> bool {
	let sanitized_pattern = sanitize_model_name(pattern);
	normalized
		.match_indices(sanitized_pattern.as_str())
		.any(|(start, hit)| {
			let before = normalized[..start].chars().next_back();
			let after = normalized[start + hit.len()..].chars().next();
			before.is_none_or(|c| !c.is_ascii_alphanumeric()) && after.is_none_or(|c| !c.is_ascii_alphanumeric())
		})
}

fn normalized_model(model: &str) -> String {
	sanitize_model_name(&normalize_model_name(model))
}

/// Twin entries that spell one model two ways, mapped to the entry they mirror.
const TWINS: &[(&str, &str)] = &[
	("ergo", "ergo-1.0"),
	("muse-wonder", "muse-wonder-1.0"),
	("muse-ember", "muse-ember-1.0"),
	("gpt-chat-latest", "chat-latest"),
	("gemini-4-helium", "gemini-helium"),
	("kimi-2.7-code", "kimi-k2.7-code"),
	("kimi-2.6", "kimi-k2.6"),
];

/// The reference model a name denotes exactly — vendor path (`@cf/moonshotai/`),
/// case and separators aside — or `None` when the name only fuzzily matches an
/// entry (a dated snapshot, a quantization tag) or matches none. Hosts that name
/// one model differently resolve to the same id, which is how a router tells
/// another host of the same model from a different model.
pub fn reference_model_id(model: &str) -> Option<&'static str> {
	let normalized = normalized_model(model);
	let name = normalized.rsplit('/').next().unwrap_or(&normalized);
	let pattern = REFERENCE_MODELS
		.iter()
		.find(|entry| sanitize_model_name(entry.pattern) == name)?
		.pattern;
	Some(
		TWINS
			.iter()
			.find(|(twin, _)| *twin == pattern)
			.map_or(pattern, |(_, canonical)| *canonical),
	)
}

/// Look up all known reference properties for a model by fuzzy name matching.
pub fn get_reference_model_properties(model: &str) -> Option<ModelProperties> {
	let normalized = normalized_model(model);
	let capability_entry = REFERENCE_MODELS
		.iter()
		.find(|entry| entry.capabilities.is_some() && matches_model(&normalized, entry.pattern));
	let pricing_entry = REFERENCE_MODELS
		.iter()
		.find(|entry| entry.pricing.is_some() && matches_model(&normalized, entry.pattern));

	if capability_entry.is_none() && pricing_entry.is_none() {
		return None;
	}

	Some(ModelProperties {
		capability_pattern: capability_entry.map(|entry| entry.pattern),
		pricing_pattern: pricing_entry.map(|entry| entry.pattern),
		capabilities: capability_entry.and_then(|entry| entry.capabilities),
		pricing: get_reference_pricing(model),
	})
}

/// Look up reference capabilities for a model by fuzzy name matching.
pub fn get_reference_capabilities(model: &str) -> Option<ModelCapabilities> {
	let normalized = normalized_model(model);
	REFERENCE_MODELS
		.iter()
		.find(|entry| entry.capabilities.is_some() && matches_model(&normalized, entry.pattern))
		.and_then(|entry| entry.capabilities)
}

/// Look up baseline cloud-equivalent pricing for a model by fuzzy name matching.
pub fn get_reference_pricing(model: &str) -> Option<ModelPricing> {
	get_reference_pricing_at(model, std::time::SystemTime::now())
}

/// Reference pricing with Google's dated rates as they stand at `time`.
pub(crate) fn get_reference_pricing_at(model: &str, time: std::time::SystemTime) -> Option<ModelPricing> {
	let normalized = normalized_model(model);
	REFERENCE_MODELS
		.iter()
		.find(|entry| entry.pricing.is_some() && matches_model(&normalized, entry.pattern))
		.and_then(|entry| entry.pricing)
		// Resold routes follow Vertex's list of models with a cache-write rate.
		.map(|pricing| gemini_pricing_at(GeminiApi::Vertex, model, pricing, time))
}

/// Calculate cost using reference pricing.
pub fn calculate_reference_cost(
	model: &str,
	input_tokens: u64,
	cache_read_tokens: u64,
	output_tokens: u64,
) -> Option<f64> {
	calculate_reference_cost_with_cache(model, input_tokens, 0, cache_read_tokens, output_tokens)
}

/// Cache-aware reference cost, including cache writes in the prompt-length tier.
pub(crate) fn calculate_reference_cost_with_cache(
	model: &str,
	input_tokens: u64,
	cache_write_tokens: u64,
	cache_read_tokens: u64,
	output_tokens: u64,
) -> Option<f64> {
	let pricing = get_reference_pricing(model)?;
	let prompt_tokens = input_tokens + cache_write_tokens + cache_read_tokens;
	const HAIKU_5_5_LONG_CONTEXT_THRESHOLD: u64 = 100_000;
	const HAIKU_5_5_LONG_CONTEXT_MULTIPLIER: f64 = 5.0;
	let multiplier = if matches_model(&normalized_model(model), "claude-haiku-5-5")
		&& prompt_tokens > HAIKU_5_5_LONG_CONTEXT_THRESHOLD
	{
		HAIKU_5_5_LONG_CONTEXT_MULTIPLIER
	} else {
		1.0
	};
	Some(pricing.calculate_cost(input_tokens, cache_write_tokens, cache_read_tokens, output_tokens) * multiplier)
}

/// Schema-enforcement policy for proxy/aggregator routes.
///
/// If the model is known and the reference table says it cannot produce
/// structured output, report false. Unknown proxy models stay optimistic:
/// the proxy is the only layer that can know its current route inventory.
pub fn proxy_route_enforces_response_schema(model: &str) -> bool {
	get_reference_capabilities(model)
		.map(|caps| caps.structured_output)
		.unwrap_or(true)
}

#[cfg(test)]
#[path = "reference_models_tests.rs"]
mod tests;
