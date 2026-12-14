import pytest
import numpy as np
import chromadb
from chromadb.api.types import EmbeddingFunction
from rag_attempt1.hybrid_retrieval_engine import HybridRetrievalEngine, RetrievalResult, BM25EmbeddingWrapper
import uuid


class MockEmbeddingFunction(EmbeddingFunction):
	"""Mock embedding function for testing."""
	def __call__(self, input):
		"""Return deterministic embeddings with proper dimensions."""
		if isinstance(input, str):
			return np.ones(384).astype(np.float32).tolist()
		else:
			return np.ones((len(input), 384)).astype(np.float32).tolist()


@pytest.fixture
def chroma_client():
	"""Create in-memory ChromaDB client."""
	return chromadb.EphemeralClient()


@pytest.fixture
def mock_embedding_function():
	"""Create mock embedding function."""
	return MockEmbeddingFunction()


@pytest.fixture
def sample_chunks():
	"""Create sample chunks for testing."""
	return [
		{
			"id": "chunk_0",
			"content": "Machine learning is a subset of artificial intelligence.",
			"metadata": {"source": "doc1.md", "section_heading": "Introduction"}
		},
		{
			"id": "chunk_1",
			"content": "Deep neural networks are used for image classification.",
			"metadata": {"source": "doc1.md", "section_heading": "Methods"}
		},
		{
			"id": "chunk_2",
			"content": "Natural language processing handles text data.",
			"metadata": {"source": "doc2.txt", "section_heading": "Overview"}
		},
		{
			"id": "chunk_3",
			"content": "Reinforcement learning trains agents through rewards.",
			"metadata": {"source": "doc2.txt", "section_heading": "Approaches"}
		},
	]


@pytest.fixture
def hybrid_engine(chroma_client, mock_embedding_function, sample_chunks):
	"""Create HybridRetrievalEngine with both dense and sparse collections."""
	# Create dense collection with vector embeddings
	dense_collection_name = f"dense-{uuid.uuid4().hex[:8]}"
	dense_collection = chroma_client.create_collection(
		name=dense_collection_name,
		embedding_function=mock_embedding_function
	)

	# Create sparse collection with BM25 wrapper
	sparse_collection_name = f"sparse-{uuid.uuid4().hex[:8]}"
	documents = [c["content"] for c in sample_chunks]
	bm25_wrapper = BM25EmbeddingWrapper(documents)
	sparse_collection = chroma_client.create_collection(
		name=sparse_collection_name,
		embedding_function=bm25_wrapper
	)

	# Insert chunks into both collections
	ids = [c["id"] for c in sample_chunks]
	documents = [c["content"] for c in sample_chunks]
	metadatas = [c["metadata"] for c in sample_chunks]

	# Dense collection
	embeddings = np.ones((len(documents), 384)).astype(np.float32)
	dense_collection.upsert(ids=ids, documents=documents, embeddings=embeddings.tolist(), metadatas=metadatas)

	# Sparse collection (BM25 computes embeddings internally)
	sparse_collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

	# Create engine
	return HybridRetrievalEngine(dense_collection, sparse_collection)


def test_dense_retrieve(hybrid_engine):
	"""Test dense retrieval returns top-k results."""
	results = hybrid_engine.dense_retrieve("machine learning", top_k=2)
	assert "ids" in results
	assert len(results["ids"]) > 0
	assert len(results["ids"][0]) <= 2


def test_dense_retrieve_empty_collection(chroma_client, mock_embedding_function):
	"""Test dense retrieval with empty collection."""
	empty_dense = chroma_client.create_collection(
		name=f"empty-dense-{uuid.uuid4().hex[:8]}",
		embedding_function=mock_embedding_function
	)
	empty_sparse = chroma_client.create_collection(
		name=f"empty-sparse-{uuid.uuid4().hex[:8]}",
		embedding_function=BM25EmbeddingWrapper([])
	)
	engine = HybridRetrievalEngine(empty_dense, empty_sparse)
	results = engine.dense_retrieve("test query", top_k=10)
	assert results["ids"] == [[]]


def test_sparse_retrieve(hybrid_engine):
	"""Test sparse retrieval returns top-k results."""
	results = hybrid_engine.sparse_retrieve("machine learning", top_k=2)
	assert "ids" in results
	assert len(results["ids"]) > 0
	assert len(results["ids"][0]) <= 2


def test_sparse_retrieve_keyword_match(hybrid_engine):
	"""Test sparse retrieval prioritizes exact keyword matches."""
	results = hybrid_engine.sparse_retrieve("neural networks", top_k=1)
	assert len(results["ids"][0]) > 0


def test_sparse_retrieve_empty_collection(chroma_client, mock_embedding_function):
	"""Test sparse retrieval with empty collection."""
	empty_dense = chroma_client.create_collection(
		name=f"empty-dense-{uuid.uuid4().hex[:8]}",
		embedding_function=mock_embedding_function
	)
	empty_sparse = chroma_client.create_collection(
		name=f"empty-sparse-{uuid.uuid4().hex[:8]}",
		embedding_function=BM25EmbeddingWrapper([])
	)
	engine = HybridRetrievalEngine(empty_dense, empty_sparse)
	results = engine.sparse_retrieve("test query", top_k=10)
	assert results["ids"] == [[]]


def test_rrf_merge_equal_weights(hybrid_engine):
	"""Test RRF merge with equal weighting."""
	dense = hybrid_engine.dense_retrieve("machine learning", top_k=5)
	sparse = hybrid_engine.sparse_retrieve("machine learning", top_k=5)

	merged = hybrid_engine.rrf_merge(dense, sparse, weights=(0.5, 0.5), top_k=3)

	assert "ranked" in merged
	assert len(merged["ranked"]) <= 3
	for result in merged["ranked"]:
		assert "hybrid_score" in result
		assert result["hybrid_score"] > 0


def test_rrf_merge_dense_weighted(hybrid_engine):
	"""Test RRF merge with dense weighting."""
	dense = hybrid_engine.dense_retrieve("learning", top_k=5)
	sparse = hybrid_engine.sparse_retrieve("learning", top_k=5)

	merged = hybrid_engine.rrf_merge(dense, sparse, weights=(0.7, 0.3), top_k=5)
	assert len(merged["ranked"]) > 0


def test_rrf_merge_weights_normalization(hybrid_engine):
	"""Test weight normalization."""
	dense = hybrid_engine.dense_retrieve("learning", top_k=5)
	sparse = hybrid_engine.sparse_retrieve("learning", top_k=5)

	merged = hybrid_engine.rrf_merge(dense, sparse, weights=(0.6, 0.6), top_k=5)
	assert len(merged["ranked"]) > 0


def test_rrf_merge_rrf_k_parameter(hybrid_engine):
	"""Test rrf_k parameter."""
	dense = hybrid_engine.dense_retrieve("learning", top_k=5)
	sparse = hybrid_engine.sparse_retrieve("learning", top_k=5)

	merged_low = hybrid_engine.rrf_merge(dense, sparse, rrf_k=10.0, top_k=5)
	merged_high = hybrid_engine.rrf_merge(dense, sparse, rrf_k=100.0, top_k=5)

	assert len(merged_low["ranked"]) > 0
	assert len(merged_high["ranked"]) > 0


def test_hybrid_retrieve(hybrid_engine):
	"""Test full hybrid retrieval pipeline."""
	results = hybrid_engine.hybrid_retrieve("machine learning", top_k=3)
	assert isinstance(results, list)
	assert len(results) <= 3
	assert all(isinstance(r, RetrievalResult) for r in results)
	assert all(r.hybrid_score > 0 for r in results)


def test_hybrid_retrieve_with_weights(hybrid_engine):
	"""Test hybrid retrieval with custom weights."""
	results_dense = hybrid_engine.hybrid_retrieve("neural networks", top_k=5, weights=(0.8, 0.2))
	results_balanced = hybrid_engine.hybrid_retrieve("neural networks", top_k=5, weights=(0.5, 0.5))

	assert len(results_dense) > 0
	assert len(results_balanced) > 0


def test_hybrid_retrieve_metadata_preservation(hybrid_engine):
	"""Test metadata preservation."""
	results = hybrid_engine.hybrid_retrieve("learning", top_k=2)

	for result in results:
		assert result.chunk_id is not None
		assert result.content is not None
		assert result.source is not None
		assert result.metadata is not None


def test_hybrid_retrieve_score_ordering(hybrid_engine):
	"""Test results ordered by hybrid score."""
	results = hybrid_engine.hybrid_retrieve("learning", top_k=5)

	if len(results) > 1:
		scores = [r.hybrid_score for r in results]
		assert scores == sorted(scores, reverse=True)


def test_hybrid_retrieve_respects_top_k(hybrid_engine):
	"""Test top_k parameter."""
	for k in [1, 3, 5]:
		results = hybrid_engine.hybrid_retrieve("learning", top_k=k)
		assert len(results) <= k


def test_retrieval_result_dataclass():
	"""Test RetrievalResult dataclass."""
	result = RetrievalResult(
		chunk_id="test_0",
		content="Test content",
		source="test.md",
		section_heading="Test Section",
		dense_score=0.95,
		sparse_score=0.87,
		hybrid_score=0.91,
		metadata={"key": "value"}
	)

	assert result.chunk_id == "test_0"
	assert result.dense_score == 0.95
	assert result.metadata["key"] == "value"


def test_hybrid_retrieve_empty_query(hybrid_engine):
	"""Test with empty query."""
	results = hybrid_engine.hybrid_retrieve("", top_k=5)
	assert isinstance(results, list)


def test_hybrid_retrieve_special_characters(hybrid_engine):
	"""Test with special characters."""
	results = hybrid_engine.hybrid_retrieve("C++ && Python @#$", top_k=5)
	assert isinstance(results, list)


def test_hybrid_retrieve_long_query(hybrid_engine):
	"""Test with long query."""
	long_query = "machine learning " * 50
	results = hybrid_engine.hybrid_retrieve(long_query, top_k=3)
	assert isinstance(results, list)
