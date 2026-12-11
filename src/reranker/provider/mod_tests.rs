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

#[tokio::test]
async fn every_api_provider_is_created_for_a_supported_model_and_refuses_an_unknown_one() {
	for (provider, model) in [
		(RerankProviderType::Voyage, "rerank-2.5"),
		(RerankProviderType::Cohere, "rerank-english-v3.0"),
		(RerankProviderType::Jina, "jina-reranker-v3"),
		(RerankProviderType::MixedBread, "mxbai-rerank-large-v2"),
	] {
		let created = create_rerank_provider_from_parts(&provider, model).await.unwrap();
		assert!(created.is_model_supported(), "{provider:?}");

		let error = match create_rerank_provider_from_parts(&provider, "not-a-real-model").await {
			Ok(_) => panic!("{provider:?} must refuse an unknown model"),
			Err(error) => error,
		};
		assert!(error.to_string().contains("Unsupported"), "{provider:?}: {error}");
	}
}

#[tokio::test]
async fn the_local_provider_takes_any_named_model_and_refuses_an_empty_one() {
	let created = create_rerank_provider_from_parts(&RerankProviderType::Local, "bge-reranker-v2-m3")
		.await
		.unwrap();
	assert!(created.is_model_supported());

	let error = match create_rerank_provider_from_parts(&RerankProviderType::Local, "").await {
		Ok(_) => panic!("an empty model name must be refused"),
		Err(error) => error,
	};
	assert!(error.to_string().contains("Model name cannot be empty"), "{error}");
}

/// The shared bounds check maps a result inside the input to its document and
/// refuses an index outside it, whether or not the reply echoed a document.
#[test]
fn a_result_index_outside_the_documents_sent_is_refused_with_or_without_an_echoed_document() {
	let documents = vec!["a".to_owned(), "b".to_owned()];

	assert_eq!(scored_document("Test", &documents, 0, None).unwrap(), "a");
	assert_eq!(
		scored_document("Test", &documents, 1, Some("echoed b".to_owned())).unwrap(),
		"echoed b"
	);

	for echoed in [None, Some("echoed".to_owned())] {
		let error = scored_document("Test", &documents, 2, echoed).unwrap_err();
		assert!(
			error
				.to_string()
				.contains("Test result index 2 is outside the 2 documents sent"),
			"{error}"
		);
	}

	let error = scored_document("Test", &[], 0, None).unwrap_err();
	assert!(
		error
			.to_string()
			.contains("Test result index 0 is outside the 0 documents sent"),
		"{error}"
	);
}
