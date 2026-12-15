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

use super::*;

#[test]
fn schema_is_not_trusted_without_documented_decoding() {
	assert!(!FeatherlessProvider::new().enforces_response_schema("Qwen/Qwen2.5-7B-Instruct"));
}

#[test]
fn test_supports_model() {
	let provider = FeatherlessProvider::new();
	assert!(provider.supports_model("Qwen/Qwen2.5-7B-Instruct"));
	assert!(provider.supports_model("meta-llama/Meta-Llama-3.1-8B-Instruct"));
	assert!(provider.supports_model("mistralai/Mistral-7B-Instruct-v0.3"));
	assert!(provider.supports_model("any-future-model"));
	assert!(!provider.supports_model(""));
}

#[test]
fn test_default_capabilities() {
	let provider = FeatherlessProvider::new();
	assert_eq!(provider.name(), "featherless");
	assert!(provider.supports_structured_output("any-model"));
	assert!(!provider.supports_caching("Qwen/Qwen2.5-7B-Instruct"));
	assert!(!provider.supports_caching("any-model"));
	assert!(provider.supports_caching("deepseek-ai/DeepSeek-V4-Flash-0731"));
}

#[test]
fn test_current_developer_pricing() {
	let provider = FeatherlessProvider::new();
	let pricing = provider
		.get_model_pricing("deepseek-ai/DeepSeek-V4-Flash-0731")
		.unwrap();
	assert_eq!(pricing.input_price_per_1m, 0.14);
	assert_eq!(pricing.cache_read_price_per_1m, 0.03);
	assert_eq!(pricing.output_price_per_1m, 0.28);

	let kimi = provider.get_model_pricing("moonshotai/Kimi-K3").unwrap();
	assert_eq!(kimi.input_price_per_1m, 3.00);
	assert_eq!(kimi.output_price_per_1m, 15.00);

	let glm = provider.get_model_pricing("zai-org/GLM-5.2").unwrap();
	assert_eq!(glm.input_price_per_1m, 1.40);
	assert_eq!(glm.cache_read_price_per_1m, 0.15);
	assert_eq!(glm.output_price_per_1m, 4.40);

	let gpt_oss = provider.get_model_pricing("openai/gpt-oss-120b").unwrap();
	assert_eq!(gpt_oss.input_price_per_1m, 0.15);
	assert_eq!(gpt_oss.cache_read_price_per_1m, 0.02);
	assert_eq!(gpt_oss.output_price_per_1m, 0.60);

	let deepseek_v3 = provider.get_model_pricing("deepseek-ai/DeepSeek-V3.2").unwrap();
	assert_eq!(deepseek_v3.input_price_per_1m, 0.264);
	assert_eq!(deepseek_v3.cache_read_price_per_1m, 0.06);
	assert_eq!(deepseek_v3.output_price_per_1m, 0.41);

	// Unlisted model classes retain the shared reference estimate.
	assert!(provider.get_model_pricing("meta-llama/Llama-3.1-8B-Instruct").is_some());
}

#[test]
fn test_newly_listed_developer_pricing() {
	let provider = FeatherlessProvider::new();

	for (model, input, output, window) in [
		("RadixArk/DaisyRose-27B", 0.40, 3.00, 32_768),
		("tencent/Hy4-flash", 0.078, 0.287, 262_144),
		("tencent/Hy4", 0.0835, 2.51, 262_144),
		("MiniMaxAI/MiniMax-M3.1-Flash", 0.15, 0.60, 1_048_576),
		("moonshotai/Kimi-K3.1-Pro", 2.00, 10.00, 262_144),
		("stepfun-ai/Step-5-Preview", 1.00, 2.70, 262_144),
	] {
		let price = provider.get_model_pricing(model).unwrap();
		assert_eq!(
			(price.input_price_per_1m, price.output_price_per_1m),
			(input, output),
			"{model}"
		);
		assert_eq!(provider.get_max_input_tokens(model), window, "{model}");
	}
	let ergo = provider.get_model_pricing("Amazon-FMR/Ergo").unwrap();
	assert_eq!(
		(
			ergo.input_price_per_1m,
			ergo.output_price_per_1m,
			ergo.cache_read_price_per_1m
		),
		(1.0, 3.0, 1.0)
	);
	assert_eq!(provider.get_max_input_tokens("Amazon-FMR/Ergo"), 262_144);

	let glm = provider.get_model_pricing("zai-org/GLM-4.7").unwrap();
	assert_eq!(glm.input_price_per_1m, 0.55);
	assert_eq!(glm.cache_read_price_per_1m, 0.11);
	assert_eq!(glm.output_price_per_1m, 2.20);

	let kimi = provider.get_model_pricing("moonshotai/Kimi-K2.5").unwrap();
	assert_eq!(kimi.input_price_per_1m, 0.80);
	assert_eq!(kimi.cache_read_price_per_1m, 0.154);
	assert_eq!(kimi.output_price_per_1m, 3.40);

	let qwen = provider.get_model_pricing("Qwen/Qwen3.5-397B-A17B").unwrap();
	assert_eq!(qwen.input_price_per_1m, 0.55);
	assert_eq!(qwen.output_price_per_1m, 3.50);
	assert!(!provider.supports_caching("Qwen/Qwen3.5-397B-A17B"));

	let coder = provider
		.get_model_pricing("Qwen/Qwen3-Coder-480B-A35B-Instruct")
		.unwrap();
	assert_eq!(coder.input_price_per_1m, 0.38);
	assert_eq!(coder.cache_read_price_per_1m, 0.076);
	assert_eq!(coder.output_price_per_1m, 1.55);

	let nemotron = provider
		.get_model_pricing("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16")
		.unwrap();
	assert_eq!(nemotron.input_price_per_1m, 0.125);
	assert_eq!(nemotron.cache_read_price_per_1m, 0.025);
	assert_eq!(nemotron.output_price_per_1m, 1.15);
	assert!(provider.supports_caching("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"));
}

#[test]
fn october_listed_models_resolve_their_own_rows() {
	let provider = FeatherlessProvider::new();

	for (model, input, cache_read, output) in [
		("deepseek-ai/DeepSeek-V4.1-Flash", 0.30, 0.03, 1.20),
		("zai-org/GLM-5.3-Flash", 0.15, 0.03, 0.50),
		("zai-org/GLM-5.3", 1.40, 0.26, 4.40),
		("zai-org/GLM-5.1", 1.30, 0.26, 4.30),
		("zai-org/GLM-5", 0.95, 0.19, 3.15),
		("zai-org/GLM-4.7-Flash", 0.0653, 0.0131, 0.40),
		("moonshotai/Kimi-K2.7-Code", 0.80, 0.154, 3.40),
		("moonshotai/Kimi-K2.6", 0.80, 0.154, 3.40),
		("MiniMaxAI/MiniMax-M2.7", 0.30, 0.06, 1.20),
		("Qwen/Qwen3.8-2.4T-A95B", 1.00, 1.00, 4.00),
		("Qwen/Qwen3.8-Flash-Next", 0.15, 0.03, 0.50),
		("Qwen/Qwen3.8-27B", 0.40, 0.15, 3.00),
		("Qwen/Qwen3.6-35B-A3B", 0.186, 0.032, 1.11375),
		("Qwen/Qwen3.6-27B", 0.32, 0.064, 2.70),
		("meta-models/Muse-Glimmer-30B", 0.30, 0.04, 1.10),
		("stepfun-ai/Step-3.7-Flash", 0.20, 0.04, 1.15),
		("XiaomiMiMo/MiMo-V2.5", 0.149, 0.028, 0.493),
		("mistralai/Mistral-Medium-3.5-128B", 1.00, 0.20, 4.00),
		("poolside/Laguna-S-2.1", 1.00, 0.20, 4.00),
		("tencent/Hy3", 1.00, 1.00, 4.00),
		("google/gemma-4-31B-it-qat-q4_0-unquantized", 0.48, 0.48, 1.44),
		("google/gemma-4-26B-A4B-it-qat-q4_0-unquantized", 0.40, 0.40, 0.80),
	] {
		let pricing =
			featherless_model_pricing(model).unwrap_or_else(|| panic!("{model} must resolve to a Featherless row"));
		assert_eq!(pricing.input_price_per_1m, input, "{model}");
		assert_eq!(pricing.cache_read_price_per_1m, cache_read, "{model}");
		assert_eq!(pricing.output_price_per_1m, output, "{model}");
	}

	// Non-QAT Gemma builds keep their class rate.
	let gemma = provider.get_model_pricing("google/gemma-4-31B-it").unwrap();
	assert_eq!(gemma.input_price_per_1m, 0.12);
	assert!(!provider.supports_caching("tencent/Hy3"));
	assert!(provider.supports_caching("zai-org/GLM-5.1"));
}

#[test]
fn december_listed_models_resolve_their_own_rows() {
	let provider = FeatherlessProvider::new();

	// https://api.featherless.ai/v1/models (2026-12-05), no cached rate listed.
	let snapshot = provider
		.get_model_pricing("deepseek-ai/DeepSeek-V4.1-Flash-1017")
		.unwrap();
	assert_eq!(snapshot.input_price_per_1m, 0.225);
	assert_eq!(snapshot.output_price_per_1m, 0.90);

	// /v1/models, 2026-12-15
	let flash_1214 = provider
		.get_model_pricing("deepseek-ai/DeepSeek-V4.1-Flash-1214")
		.unwrap();
	assert_eq!(flash_1214.input_price_per_1m, 0.10);
	assert_eq!(flash_1214.output_price_per_1m, 0.60);
	assert_eq!(
		provider.get_max_input_tokens("deepseek-ai/DeepSeek-V4.1-Flash-1214"),
		262_144
	);

	let qwen4 = provider.get_model_pricing("Qwen/Qwen4-35B-A3B").unwrap();
	assert_eq!(qwen4.input_price_per_1m, 0.06);
	assert_eq!(qwen4.output_price_per_1m, 0.36);
	assert_eq!(provider.get_max_input_tokens("Qwen/Qwen4-35B-A3B"), 1_048_576);
}
