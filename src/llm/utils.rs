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

//! Utility functions for LLM providers
//!
//! This module provides case-insensitive string matching utilities optimized
//! for model name comparisons. All functions use ASCII-lowercase conversion
//! which is faster than full Unicode to_lowercase() since model names are
//! typically ASCII-only.

pub use crate::utils::naming::normalize_model_name;
pub(crate) use crate::utils::naming::sanitize_model_name;

/// Check if a model name starts with a given prefix (case-insensitive).
///
/// More efficient than creating a normalized string when checking a single prefix.
#[inline]
pub fn starts_with_ignore_ascii_case(model: &str, prefix: &str) -> bool {
	if model.len() < prefix.len() {
		return false;
	}
	model[..prefix.len()].eq_ignore_ascii_case(prefix)
}

/// Check if a model name contains a given substring (case-insensitive).
///
/// Optimized to avoid double allocation by only converting the model name once.
#[inline]
pub fn contains_ignore_ascii_case(model: &str, substring: &str) -> bool {
	model.to_ascii_lowercase().contains(&substring.to_ascii_lowercase())
}

pub(crate) fn is_model_in_pricing_names<'a, I>(model: &str, pricing_names: I) -> bool
where
	I: IntoIterator<Item = &'a str>,
{
	let normalized = normalize_model_name(model);
	pricing_names
		.into_iter()
		.any(|name| normalized.contains(&normalize_model_name(name)))
}

/// Pricing tuple: (model, input, output, cache_write, cache_read)
/// All prices are per 1M tokens in USD
pub type PricingTuple = (&'static str, f64, f64, f64, f64);

/// Google bills these Gemini models at half their standard rates "through
/// December 31, 2026" (<https://ai.google.dev/gemini-api/docs/pricing>, checked
/// Dec 23, 2026). The page names no time zone; the cutoff here is midnight UTC.
const GEMINI_INTRO_END_UNIX_SECS: u64 = 1_798_761_600;
const GEMINI_INTRO_SHARE: f64 = 0.5;
const GEMINI_INTRO_MODELS: &[&str] = &[
	"gemini-3-8-flash",
	"gemini-3-7-flash",
	"gemini-3-6-flash",
	"gemini-robotics-er-2",
];
/// Matches `gemini-3-8-flash` but always bills the standard rate.
const GEMINI_INTRO_EXCLUDED: &str = "gemini-3-8-flash-cyber";

/// The share of its standard rate Google bills for `model` at `time`.
pub(crate) fn gemini_rate_share_at(model: &str, time: std::time::SystemTime) -> f64 {
	let name = sanitize_model_name(&normalize_model_name(model));
	let has_intro_rate =
		GEMINI_INTRO_MODELS.iter().any(|intro| name.contains(intro)) && !name.contains(GEMINI_INTRO_EXCLUDED);
	let intro_ended = time
		.duration_since(std::time::UNIX_EPOCH)
		.is_ok_and(|elapsed| elapsed.as_secs() >= GEMINI_INTRO_END_UNIX_SECS);
	if has_intro_rate && !intro_ended {
		GEMINI_INTRO_SHARE
	} else {
		1.0
	}
}

/// Check if a model is supported based on the pricing table.
///
/// For known providers (OpenAI, Anthropic, DeepSeek, Moonshot, MiniMax, Google, Zai),
/// we have a complete pricing table. If a model is not in the pricing table,
/// it's not supported by that provider.
pub fn is_model_in_pricing_table(model: &str, pricing: &[PricingTuple]) -> bool {
	is_model_in_pricing_names(model, pricing.iter().map(|(name, _, _, _, _)| *name))
}

/// Get pricing for a model from the pricing table.
/// Returns None if model not found.
pub fn get_model_pricing(model: &str, pricing: &[PricingTuple]) -> Option<(f64, f64, f64, f64)> {
	let normalized = normalize_model_name(model);
	pricing
		.iter()
		.find(|(name, _, _, _, _)| normalized.contains(&normalize_model_name(name)))
		.map(|(_, input, output, cache_write, cache_read)| (*input, *output, *cache_write, *cache_read))
}

/// Calculate cost using the pricing table.
pub fn calculate_cost_from_pricing_table(
	model: &str,
	pricing: &[PricingTuple],
	regular_input_tokens: u64,
	cache_write_tokens: u64,
	cache_read_tokens: u64,
	output_tokens: u64,
) -> Option<f64> {
	let (input, output, cache_write, cache_read) = get_model_pricing(model, pricing)?;

	let regular_input_cost = (regular_input_tokens as f64 / 1_000_000.0) * input;
	let cache_write_cost = (cache_write_tokens as f64 / 1_000_000.0) * cache_write;
	let cache_read_cost = (cache_read_tokens as f64 / 1_000_000.0) * cache_read;
	let output_cost = (output_tokens as f64 / 1_000_000.0) * output;

	Some(regular_input_cost + cache_write_cost + cache_read_cost + output_cost)
}

const SECONDS_PER_DAY: u64 = 86_400;
const SECONDS_PER_HOUR: u64 = 3_600;

/// Whole days since 1970-01-01 and the hour of the day, both in UTC, for the
/// providers that bill by time of day. A time before the epoch reads as the epoch.
pub(crate) fn utc_day_and_hour(time: std::time::SystemTime) -> (u64, u64) {
	let secs = time
		.duration_since(std::time::SystemTime::UNIX_EPOCH)
		.map(|elapsed| elapsed.as_secs())
		.unwrap_or(0);
	(secs / SECONDS_PER_DAY, (secs % SECONDS_PER_DAY) / SECONDS_PER_HOUR)
}

/// Monday is 0 and Sunday 6; 1970-01-01 was a Thursday.
pub(crate) fn utc_weekday(days_since_epoch: u64) -> u64 {
	(days_since_epoch + 3) % 7
}

/// Normalize a tool-parameter JSON schema to scalar `"type"` keywords.
///
/// Collapses `"type": [T, "null"]` to `T` and `anyOf: [X, {"type": "null"}]`
/// to `X`, merging the surviving branch into the parent so field-level keys
/// (description) win.
///
/// Serving stacks build their tool-call grammar from `"type"` and some read it
/// as a plain string: given the array form they fall through to the string
/// branch and constrain the model to emit that argument as text — `"0.6"`
/// instead of `0.6`, `"[\"a\"]"` instead of `["a"]` — which MCP servers then
/// reject while deserializing. Measured on Alibaba Model Studio's Qwen path and
/// on CoreWeave (via OpenRouter); the same Qwen weights on Parasail, Chutes and
/// DeepInfra, and glm-5.2 / deepseek-v4-pro on Alibaba's own endpoint, are
/// unaffected. Because the defect is per serving stack — not per provider, and
/// not visible from the model id when a gateway routes the request — this runs
/// for every provider.
///
/// Lossless for tool calling: optionality is carried by `required`, and no
/// provider sends tool definitions in strict mode (where the null branch would
/// be the idiom for an optional property).
pub fn normalize_tool_schema(schema: &mut serde_json::Value) {
	match schema {
		serde_json::Value::Object(obj) => {
			for nested in obj.values_mut() {
				normalize_tool_schema(nested);
			}

			let collapsed_type = obj.get_mut("type").and_then(|t| t.as_array_mut()).and_then(|types| {
				types.retain(|t| t.as_str() != Some("null"));
				(types.len() == 1).then(|| types[0].clone())
			});
			if let Some(single) = collapsed_type {
				obj.insert("type".to_string(), single);
			}

			for key in ["anyOf", "oneOf"] {
				let only = obj.get_mut(key).and_then(|v| v.as_array_mut()).and_then(|variants| {
					variants.retain(|v| v.get("type").and_then(|t| t.as_str()) != Some("null"));
					(variants.len() == 1).then(|| variants[0].clone())
				});
				if let Some(serde_json::Value::Object(only)) = only {
					obj.remove(key);
					for (k, v) in only {
						obj.entry(k).or_insert(v);
					}
				}
			}
		}
		serde_json::Value::Array(items) => {
			for item in items.iter_mut() {
				normalize_tool_schema(item);
			}
		}
		_ => {}
	}
}

/// Normalize a JSON schema for OpenAI strict structured output.
///
/// OpenAI's strict mode requires `additionalProperties: false` on every
/// object in the schema. When `mode` is `ResponseMode::Strict` this
/// recursively walks the schema and injects the flag into any
/// `type: "object"` node missing it; otherwise the schema is returned
/// unchanged. Providers call this before sending the schema to
/// OpenAI-compatible endpoints (including OpenRouter, which forwards strict
/// mode to OpenAI/Azure). Existing `additionalProperties` values are
/// preserved.
pub fn normalize_strict_schema(schema: &serde_json::Value, mode: crate::llm::types::ResponseMode) -> serde_json::Value {
	if matches!(mode, crate::llm::types::ResponseMode::Strict) {
		inject_additional_properties(schema.clone())
	} else {
		schema.clone()
	}
}

/// Recursively inject `additionalProperties: false` into every object node.
fn inject_additional_properties(mut schema: serde_json::Value) -> serde_json::Value {
	let Some(obj) = schema.as_object_mut() else {
		return schema;
	};

	let is_object = obj
		.get("type")
		.and_then(|t| t.as_str())
		.map(|t| t == "object")
		.unwrap_or(false);

	if is_object && !obj.contains_key("additionalProperties") {
		obj.insert("additionalProperties".to_string(), serde_json::Value::Bool(false));
	}

	// Recurse into properties, $defs, and definitions
	for keyword in ["properties", "$defs", "definitions"] {
		if let Some(children) = obj.get_mut(keyword).and_then(|c| c.as_object_mut()) {
			for child in children.values_mut() {
				*child = inject_additional_properties(child.take());
			}
		}
	}

	// Recurse into array items
	if let Some(items) = obj.get_mut("items") {
		*items = inject_additional_properties(items.take());
	}

	// Handle allOf/anyOf/oneOf composition
	for keyword in ["allOf", "anyOf", "oneOf"] {
		if let Some(arr) = obj.get_mut(keyword).and_then(|a| a.as_array_mut()) {
			for child in arr.iter_mut() {
				*child = inject_additional_properties(child.take());
			}
		}
	}

	schema
}

/// Move the keywords a provider's decoder refuses out of every subschema into its
/// description, where the model still reads them. `unsupported` names the
/// keywords to move from one subschema.
pub(crate) fn move_keywords_to_description(
	schema: &mut serde_json::Value,
	unsupported: fn(&serde_json::Map<String, serde_json::Value>) -> Vec<String>,
) {
	let Some(obj) = schema.as_object_mut() else {
		return;
	};

	let moved: Vec<String> = unsupported(obj)
		.into_iter()
		.filter_map(|keyword| Some(format!("{keyword}: {}", obj.remove(&keyword)?)))
		.collect();
	if !moved.is_empty() {
		let bounds = format!("{{{}}}", moved.join(", "));
		let description = match obj.get("description").and_then(|d| d.as_str()) {
			Some(text) => format!("{text}\n\n{bounds}"),
			None => bounds,
		};
		obj.insert("description".to_string(), serde_json::Value::String(description));
	}

	// Recurse only into subschemas, never into a `properties` map itself: a
	// property may be named like a keyword.
	for key in ["properties", "$defs", "definitions"] {
		if let Some(children) = obj.get_mut(key).and_then(|c| c.as_object_mut()) {
			for child in children.values_mut() {
				move_keywords_to_description(child, unsupported);
			}
		}
	}
	for key in ["items", "additionalProperties"] {
		if let Some(child) = obj.get_mut(key) {
			move_keywords_to_description(child, unsupported);
		}
	}
	for key in ["anyOf", "allOf", "oneOf"] {
		if let Some(variants) = obj.get_mut(key).and_then(|v| v.as_array_mut()) {
			for variant in variants {
				move_keywords_to_description(variant, unsupported);
			}
		}
	}
}

#[cfg(test)]
#[path = "utils_tests.rs"]
mod tests;
