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

//! Registry tests for the task-scoped provider factories: every documented
//! provider resolves to its own adapter for each task it serves, and a model
//! the adapter does not catalogue is an unsupported task, not a silent call.

use super::*;
use crate::media::types::MediaTask;

#[test]
fn every_image_provider_resolves_to_its_own_adapter() {
	for (name, expected) in [
		("openrouter", "openrouter"),
		("replicate", "replicate"),
		("runway", "runway"),
		("OpenRouter", "openrouter"),
	] {
		let provider = MediaProviderFactory::create_image_provider(name).expect("image provider");
		assert_eq!(provider.name(), expected);
	}
}

#[test]
fn every_speech_provider_resolves_to_its_own_adapter() {
	for (name, expected) in [("openrouter", "openrouter"), ("replicate", "replicate")] {
		let provider = MediaProviderFactory::create_speech_provider(name).expect("speech provider");
		assert_eq!(provider.name(), expected);
	}
}

#[test]
fn every_transcription_provider_resolves_to_its_own_adapter() {
	for (name, expected) in [("openrouter", "openrouter"), ("replicate", "replicate")] {
		let provider = MediaProviderFactory::create_transcription_provider(name).expect("transcription provider");
		assert_eq!(provider.name(), expected);
	}
}

#[test]
fn an_unknown_provider_is_named_in_the_error_for_every_task() {
	for error in [
		MediaProviderFactory::create_image_provider("nope").err(),
		MediaProviderFactory::create_video_provider("nope").err(),
		MediaProviderFactory::create_speech_provider("nope").err(),
		MediaProviderFactory::create_transcription_provider("nope").err(),
	] {
		assert!(
			matches!(error, Some(MediaError::UnsupportedProvider(ref name)) if name == "nope"),
			"unexpected error: {error:?}"
		);
	}
}

/// Cloudflare catalogues its models per task, so a model it does not list for
/// that task must be refused before any request is built.
#[test]
fn a_model_the_adapter_does_not_catalogue_is_an_unsupported_task() {
	let error = MediaProviderFactory::get_image_provider_for_model("cloudflare:@cf/unlisted/image-model")
		.err()
		.expect("image model is refused");
	assert!(
		matches!(
			error,
			MediaError::UnsupportedTask {
				provider: ref expected_provider,
				model: ref expected_model,
				task: MediaTask::TextToImage
			} if expected_provider == "cloudflare" && expected_model == "@cf/unlisted/image-model"
		),
		"unexpected error: {error}"
	);

	let error = MediaProviderFactory::get_speech_provider_for_model("cloudflare:@cf/unlisted/speech-model")
		.err()
		.expect("speech model is refused");
	assert!(
		matches!(
			error,
			MediaError::UnsupportedTask {
				provider: ref expected_provider,
				model: ref expected_model,
				task: MediaTask::TextToSpeech
			} if expected_provider == "cloudflare" && expected_model == "@cf/unlisted/speech-model"
		),
		"unexpected error: {error}"
	);
}
