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

//! Contract tests for the portable media types: the wire strings adapters
//! send for a format or geometry, which statuses end a wait, and which cost a
//! caller may bill.

use super::*;

#[test]
fn only_a_finished_operation_is_terminal() {
	for status in [
		OperationStatus::Succeeded,
		OperationStatus::Failed,
		OperationStatus::Cancelled,
		OperationStatus::Expired,
	] {
		assert!(status.is_terminal(), "{status:?} must end a wait");
	}
	for status in [
		OperationStatus::Queued,
		OperationStatus::Running,
		OperationStatus::CancellationRequested,
	] {
		assert!(!status.is_terminal(), "{status:?} must stay pollable");
	}
}

#[test]
fn geometry_serializes_as_the_api_string_of_its_kind() {
	assert_eq!(
		OutputGeometry::Dimensions {
			width: 1024,
			height: 768
		}
		.as_api_string(),
		"1024x768"
	);
	assert_eq!(
		OutputGeometry::AspectRatio { width: 16, height: 9 }.as_api_string(),
		"16:9"
	);
}

#[test]
fn every_image_format_has_its_wire_name() {
	for (format, name) in [
		(ImageFormat::Png, "png"),
		(ImageFormat::Jpeg, "jpeg"),
		(ImageFormat::Webp, "webp"),
		(ImageFormat::Svg, "svg"),
	] {
		assert_eq!(format.as_str(), name);
	}
}

#[test]
fn every_video_format_has_its_wire_name() {
	for (format, name) in [
		(VideoFormat::Mp4, "mp4"),
		(VideoFormat::Webm, "webm"),
		(VideoFormat::Mov, "mov"),
	] {
		assert_eq!(format.as_str(), name);
	}
}

#[test]
fn every_audio_format_has_a_wire_name_and_a_media_type() {
	for (format, name, media_type) in [
		(AudioFormat::Mp3, "mp3", "audio/mpeg"),
		(AudioFormat::Pcm, "pcm", "audio/pcm"),
		(AudioFormat::Wav, "wav", "audio/wav"),
		(AudioFormat::Flac, "flac", "audio/flac"),
		(AudioFormat::Aac, "aac", "audio/aac"),
		(AudioFormat::Ogg, "ogg", "audio/ogg"),
		(AudioFormat::M4a, "m4a", "audio/mp4"),
	] {
		assert_eq!(format.as_str(), name);
		assert_eq!(format.media_type(), media_type);
	}
}

#[test]
fn the_provider_reported_cost_always_wins_over_the_estimate() {
	let reported = MediaUsage {
		provider_reported_cost: Some(0.42),
		estimated_cost: Some(0.10),
		..MediaUsage::default()
	};
	assert_eq!(reported.best_available_cost(), Some(0.42));

	let estimated = MediaUsage {
		provider_reported_cost: None,
		estimated_cost: Some(0.10),
		..MediaUsage::default()
	};
	assert_eq!(estimated.best_available_cost(), Some(0.10));

	assert_eq!(MediaUsage::default().best_available_cost(), None);
}
