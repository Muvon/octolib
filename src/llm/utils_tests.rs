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
fn test_normalize_model_name() {
	assert_eq!(normalize_model_name("GPT-4o"), "gpt-4o");
	assert_eq!(normalize_model_name("claude-3-haiku"), "claude-3-haiku");
	assert_eq!(normalize_model_name("MiniMax-M2.1"), "minimax-m2.1");
}

#[test]
fn test_normalize_model_name_edge_cases() {
	// Empty string
	assert_eq!(normalize_model_name(""), "");
	// Numbers and special chars
	assert_eq!(normalize_model_name("GPT-4.5-TURBO"), "gpt-4.5-turbo");
	assert_eq!(normalize_model_name("o1-preview"), "o1-preview");
	// Colons (common in Bedrock model IDs)
	assert_eq!(
		normalize_model_name("ANTHROPIC.CLAUDE-3-HAIKU-V1:0"),
		"anthropic.claude-3-haiku-v1:0"
	);
}

#[test]
fn test_starts_with_ignore_ascii_case() {
	assert!(starts_with_ignore_ascii_case("GPT-4o-mini", "gpt-4o"));
	assert!(starts_with_ignore_ascii_case("gpt-4o", "GPT-4O"));
	assert!(!starts_with_ignore_ascii_case("gpt-3.5", "gpt-4"));
	assert!(!starts_with_ignore_ascii_case("gpt", "gpt-4"));
}

#[test]
fn test_starts_with_ignore_ascii_case_edge_cases() {
	// Empty prefix
	assert!(starts_with_ignore_ascii_case("gpt-4", ""));
	// Prefix longer than model
	assert!(!starts_with_ignore_ascii_case("gpt", "gpt-4o-mini"));
	// Exact match
	assert!(starts_with_ignore_ascii_case("GPT-4O", "GPT-4O"));
}

#[test]
fn test_contains_ignore_ascii_case() {
	assert!(contains_ignore_ascii_case("anthropic.claude-3-haiku-v1:0", "claude"));
	assert!(contains_ignore_ascii_case("CLAUDE-3", "claude"));
	assert!(!contains_ignore_ascii_case("gpt-4o", "claude"));
}

#[test]
fn test_contains_ignore_ascii_case_edge_cases() {
	// Empty substring
	assert!(contains_ignore_ascii_case("gpt-4o", ""));
	// Empty model
	assert!(!contains_ignore_ascii_case("", "gpt"));
	// Both empty
	assert!(contains_ignore_ascii_case("", ""));
}

#[test]
fn test_sanitize_model_name() {
	assert_eq!(sanitize_model_name("llama3.3:70b"), "llama-3-3-70-b");
	assert_eq!(sanitize_model_name("qwen2.5-72b"), "qwen-2-5-72-b");
	assert_eq!(
		sanitize_model_name("meta-llama/llama-3.3-70b-instruct"),
		"meta-llama/llama-3-3-70-b-instruct"
	);
	assert_eq!(
		sanitize_model_name("claude-opus-4.8"),
		sanitize_model_name("claude-opus-4-8")
	);
	assert_eq!(sanitize_model_name("phi4"), "phi-4");
	assert_eq!(sanitize_model_name("deepseek-r1"), "deepseek-r-1");
}

#[test]
fn test_is_model_in_pricing_table() {
	let pricing: &[PricingTuple] = &[
		("gpt-4o", 2.50, 10.0, 2.50, 1.25),
		("gpt-4o-mini", 0.15, 0.60, 0.15, 0.075),
	];
	assert!(is_model_in_pricing_table("gpt-4o", pricing));
	assert!(is_model_in_pricing_table("GPT-4O", pricing));
	assert!(is_model_in_pricing_table("gpt-4o-mini", pricing));
	assert!(!is_model_in_pricing_table("gpt-5", pricing));
	assert!(!is_model_in_pricing_table("unknown-model", pricing));
}

#[test]
fn test_normalize_strict_schema_adds_additional_properties() {
	let schema = serde_json::json!({
		"type": "object",
		"properties": {
			"descriptions": {
				"type": "array",
				"items": {
					"type": "object",
					"properties": {
						"file_id": {"type": "string"},
						"description": {"type": "string"}
					},
					"required": ["file_id", "description"]
				}
			}
		},
		"required": ["descriptions"]
	});

	let normalized = normalize_strict_schema(&schema, crate::llm::types::ResponseMode::Strict);
	let obj = normalized.as_object().unwrap();
	assert_eq!(obj.get("additionalProperties"), Some(&serde_json::Value::Bool(false)));

	let items = obj["properties"]["descriptions"]["items"].as_object().unwrap();
	assert_eq!(items.get("additionalProperties"), Some(&serde_json::Value::Bool(false)));
}

#[test]
fn test_normalize_strict_schema_preserves_existing_additional_properties() {
	let schema = serde_json::json!({
		"type": "object",
		"additionalProperties": true,
		"properties": {
			"name": {"type": "string"}
		}
	});

	let normalized = normalize_strict_schema(&schema, crate::llm::types::ResponseMode::Strict);
	let obj = normalized.as_object().unwrap();
	assert_eq!(obj.get("additionalProperties"), Some(&serde_json::Value::Bool(true)));
}

#[test]
fn test_normalize_strict_schema_skips_non_object() {
	let schema = serde_json::json!({"type": "string"});
	let normalized = normalize_strict_schema(&schema, crate::llm::types::ResponseMode::Strict);
	assert_eq!(normalized, serde_json::json!({"type": "string"}));
}

#[test]
fn test_normalize_strict_schema_noop_when_not_strict() {
	// Non-strict modes must pass the schema through untouched.
	let schema = serde_json::json!({
		"type": "object",
		"properties": {"name": {"type": "string"}}
	});
	let normalized = normalize_strict_schema(&schema, crate::llm::types::ResponseMode::Auto);
	assert_eq!(normalized, schema);
}

#[test]
fn test_normalize_strict_schema_recurses_into_defs_and_definitions() {
	// schemars emits `$defs` (draft 2020-12) or `definitions` (draft-07) for nested structs.
	let schema = serde_json::json!({
		"type": "object",
		"properties": {
			"author": {"$ref": "#/$defs/Author"},
			"meta": {"$ref": "#/definitions/Metadata"}
		},
		"$defs": {
			"Author": {
				"type": "object",
				"properties": {
					"name": {"type": "string"},
					"address": {
						"type": "object",
						"properties": {"city": {"type": "string"}}
					}
				}
			},
			"FreeForm": {
				"type": "object",
				"additionalProperties": true
			}
		},
		"definitions": {
			"Metadata": {
				"type": "object",
				"properties": {"version": {"type": "integer"}}
			}
		}
	});

	let normalized = normalize_strict_schema(&schema, crate::llm::types::ResponseMode::Strict);
	assert_eq!(normalized["additionalProperties"], serde_json::json!(false));
	assert_eq!(
		normalized["$defs"]["Author"]["additionalProperties"],
		serde_json::json!(false)
	);
	assert_eq!(
		normalized["$defs"]["Author"]["properties"]["address"]["additionalProperties"],
		serde_json::json!(false)
	);
	assert_eq!(
		normalized["$defs"]["FreeForm"]["additionalProperties"],
		serde_json::json!(true)
	);
	assert_eq!(
		normalized["definitions"]["Metadata"]["additionalProperties"],
		serde_json::json!(false)
	);
}

#[test]
fn test_normalize_tool_schema_collapses_nullable_types() {
	// Shape schemars emits for Option<f32> / Option<Vec<String>> /
	// Option<enum> — what octobrain advertises for `memorize`.
	let mut schema = serde_json::json!({
		"type": "object",
		"required": ["title"],
		"properties": {
			"title": {"type": "string"},
			"importance": {"type": ["number", "null"], "format": "float"},
			"tags": {"type": ["array", "null"], "items": {"type": "string"}},
			"memory_type": {
				"anyOf": [
					{"type": "string", "enum": ["code", "decision"]},
					{"type": "null"}
				],
				"description": "Memory category"
			}
		}
	});

	crate::llm::utils::normalize_tool_schema(&mut schema);

	let props = &schema["properties"];
	assert_eq!(props["importance"]["type"], "number");
	assert_eq!(props["importance"]["format"], "float");
	assert_eq!(props["tags"]["type"], "array");
	assert_eq!(props["tags"]["items"]["type"], "string");
	// anyOf collapses into the parent, field description preserved
	assert!(props["memory_type"].get("anyOf").is_none());
	assert_eq!(props["memory_type"]["type"], "string");
	assert_eq!(props["memory_type"]["enum"][1], "decision");
	assert_eq!(props["memory_type"]["description"], "Memory category");
	assert_eq!(schema["type"], "object");
	assert_eq!(props["title"]["type"], "string");
}

#[test]
fn gemini_intro_share_ends_with_december_2026() {
	let last_second = std::time::UNIX_EPOCH + std::time::Duration::from_secs(GEMINI_INTRO_END_UNIX_SECS - 1);
	let cutoff = std::time::UNIX_EPOCH + std::time::Duration::from_secs(GEMINI_INTRO_END_UNIX_SECS);
	for model in [
		"gemini-3.8-flash",
		"google/gemini-3.7-flash",
		"Gemini-3.6-Flash",
		"gemini-robotics-er-2-preview",
	] {
		assert_eq!(gemini_rate_share_at(model, last_second), 0.5, "{model}");
		assert_eq!(gemini_rate_share_at(model, cutoff), 1.0, "{model}");
	}
	for model in ["gemini-3.8-flash-cyber", "gemini-3.5-flash", "gemini-helium", ""] {
		assert_eq!(gemini_rate_share_at(model, last_second), 1.0, "{model}");
		assert_eq!(gemini_rate_share_at(model, cutoff), 1.0, "{model}");
	}
}

#[test]
fn gemini_4_cache_writes_are_paid_from_january_12_2027() {
	// Eleven days after the introductory rates end: 2027-01-12 00:00:00 UTC.
	assert_eq!(
		GEMINI_PAID_CACHE_WRITES_START_UNIX_SECS,
		GEMINI_INTRO_END_UNIX_SECS + 11 * 86_400
	);
	let start = std::time::UNIX_EPOCH + std::time::Duration::from_secs(GEMINI_PAID_CACHE_WRITES_START_UNIX_SECS);
	let last_free_second = start - std::time::Duration::from_secs(1);
	assert!(!gemini_paid_cache_writes_started(last_free_second));
	assert!(gemini_paid_cache_writes_started(start));

	for (api, model, share_from_start) in [
		(GeminiApi::Studio, "gemini-4-neon", 1.25),
		(GeminiApi::Studio, "google/gemini-4-carbon", 1.25),
		(GeminiApi::Studio, "Gemini-4-Argon", 1.25),
		(GeminiApi::Studio, "gemini-helium", 1.25),
		(GeminiApi::Vertex, "gemini-4-neon", 1.25),
		(GeminiApi::Vertex, "gemini-4-hydrogen", 1.25),
		(GeminiApi::Vertex, "gemini-4-helium", 1.25),
		// Vertex lists no cache-write rate for these two.
		(GeminiApi::Vertex, "gemini-4-carbon", 1.0),
		(GeminiApi::Vertex, "gemini-4-argon", 1.0),
		// Older models keep writes at the input rate.
		(GeminiApi::Studio, "gemini-3.8-flash", 1.0),
		(GeminiApi::Vertex, "gemini-2.5-flash", 1.0),
		(GeminiApi::Studio, "", 1.0),
	] {
		let before = gemini_cache_write_share_at(api, model, last_free_second);
		let after = gemini_cache_write_share_at(api, model, start);
		assert_eq!((before, after), (1.0, share_from_start), "{api:?} {model}");
	}

	// Only the write rate moves.
	let standard = crate::llm::types::ModelPricing::new(3.00, 15.00, 3.00, 0.15);
	let dated = gemini_pricing_at(GeminiApi::Vertex, "gemini-4-neon", standard, start);
	assert_eq!(dated.input_price_per_1m, 3.00);
	assert_eq!(dated.output_price_per_1m, 15.00);
	assert_eq!(dated.cache_write_price_per_1m, 3.75);
	assert_eq!(dated.cache_read_price_per_1m, 0.15);
}

#[test]
fn test_normalize_tool_schema_keeps_real_unions() {
	// A genuine multi-branch union has nothing to collapse to and is left
	// as authored (octobrain's `remember.query`: string or array).
	let mut schema = serde_json::json!({
		"type": "object",
		"properties": {
			"query": {"anyOf": [{"type": "string"}, {"type": "array"}]}
		}
	});
	let before = schema.clone();
	crate::llm::utils::normalize_tool_schema(&mut schema);
	assert_eq!(schema, before);
}
