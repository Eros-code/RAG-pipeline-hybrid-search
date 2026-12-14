import pytest
import numpy as np
import chromadb
from unittest.mock import Mock
from rag_attempt1.chunk_deduplicator import ChunkDeduplicator
from models.models import DocumentChunk
import uuid


@pytest.fixture
def chroma_client():
	"""Create an in-memory ChromaDB client for testing."""
	return chromadb.EphemeralClient()


@pytest.fixture
def deduplicator():
	"""Create a ChunkDeduplicator instance."""
	return ChunkDeduplicator(semantic_similarity_threshold=0.95)


@pytest.fixture
def sample_chunks():
	"""Create sample DocumentChunks."""
	return [
		DocumentChunk(
			content="Machine learning is a subset of AI.",
			source="doc1.md",
			chunk_index=0,
			section_heading="Introduction",
			chunking_strategy="recursive"
		),
		DocumentChunk(
			content="Deep learning uses neural networks.",
			source="doc1.md",
			chunk_index=1,
			section_heading="Deep Learning",
			chunking_strategy="recursive"
		),
		DocumentChunk(
			content="Transformers revolutionized NLP.",
			source="doc2.txt",
			chunk_index=0,
			section_heading="Architecture",
			chunking_strategy="structure"
		),
	]


@pytest.fixture
def duplicate_chunks():
	"""Create chunks with duplicates."""
	return [
		DocumentChunk(content="Python is a programming language.", source="doc1.md", chunk_index=0),
		DocumentChunk(content="Python is a programming language.", source="doc1.md", chunk_index=1),  # Exact duplicate
		DocumentChunk(content="  Python is a programming language.  ", source="doc2.md", chunk_index=0),  # Whitespace duplicate
	]


# ============================================================================
# Exact String Deduplication Tests
# ============================================================================

def test_deduplicate_exact_string_no_duplicates(deduplicator, sample_chunks):
	"""Test exact deduplication with no duplicates."""
	unique, skipped = deduplicator.deduplicate_exact_string_chunks(
		sample_chunks, {"documents": []}
	)

	assert len(unique) == 3
	assert len(skipped) == 0


def test_deduplicate_exact_string_vs_existing(deduplicator, sample_chunks):
	"""Test exact deduplication detects duplicates in existing data."""
	existing_data = {"documents": [sample_chunks[0].content]}
	unique, skipped = deduplicator.deduplicate_exact_string_chunks(
		sample_chunks, existing_data
	)

	assert len(unique) == 2
	assert len(skipped) == 1
	assert skipped[0] == "doc1.md_0"


def test_deduplicate_exact_string_case_insensitive(deduplicator):
	"""Test exact deduplication is case-insensitive."""
	chunks = [
		DocumentChunk(content="Machine Learning", source="doc1.md", chunk_index=0),
		DocumentChunk(content="machine learning", source="doc1.md", chunk_index=1),
	]

	unique, skipped = deduplicator.deduplicate_exact_string_chunks(
		chunks, {"documents": []}
	)

	assert len(unique) == 1
	assert len(skipped) == 1


def test_deduplicate_exact_string_whitespace_normalized(deduplicator):
	"""Test exact deduplication normalizes whitespace."""
	chunks = [
		DocumentChunk(content="  Test content  ", source="doc1.md", chunk_index=0),
		DocumentChunk(content="Test content", source="doc1.md", chunk_index=1),
	]

	unique, skipped = deduplicator.deduplicate_exact_string_chunks(
		chunks, {"documents": []}
	)

	assert len(unique) == 1
	assert len(skipped) == 1


def test_deduplicate_exact_string_empty_input(deduplicator):
	"""Test exact deduplication with empty input."""
	unique, skipped = deduplicator.deduplicate_exact_string_chunks(
		[], {"documents": []}
	)

	assert len(unique) == 0
	assert len(skipped) == 0


# ============================================================================
# Semantic Deduplication Tests
# ============================================================================

def test_deduplicate_similar_chunks_no_duplicates(deduplicator, sample_chunks, chroma_client):
	"""Test semantic deduplication with no duplicates."""
	collection = chroma_client.create_collection("test-semantic")

	embeddings = np.random.randn(len(sample_chunks), 1536).astype(np.float32)

	unique, unique_embeddings, skipped = deduplicator.deduplicate_similar_chunks(
		sample_chunks, embeddings, collection
	)

	assert len(unique) == len(sample_chunks)
	assert unique_embeddings.shape[0] == len(sample_chunks)
	assert len(skipped) == 0


def test_deduplicate_similar_chunks_intra_batch_duplicates(deduplicator, chroma_client):
	"""Test semantic deduplication detects intra-batch near-duplicates."""
	collection = chroma_client.create_collection("test-intra")

	chunks = [
		DocumentChunk(content="Text A", source="doc1.md", chunk_index=0),
		DocumentChunk(content="Text B", source="doc1.md", chunk_index=1),
		DocumentChunk(content="Text C", source="doc1.md", chunk_index=2),
	]

	# Create embeddings where first two are similar (high cosine similarity)
	embeddings = np.array([
		[1.0, 0.0, 0.0],
		[0.99, 0.1, 0.0],  # Very similar to first
		[0.0, 0.0, 1.0],
	], dtype=np.float32)

	unique, unique_embeddings, skipped = deduplicator.deduplicate_similar_chunks(
		chunks, embeddings, collection, threshold=0.95
	)

	# Should keep first and third, skip second
	assert len(unique) == 2
	assert len(skipped) == 1


def test_deduplicate_similar_chunks_vs_db(deduplicator, sample_chunks, chroma_client):
	"""Test semantic deduplication detects duplicates in existing collection."""
	collection = chroma_client.create_collection("test-db-dup")

	# Insert existing chunk
	existing_embedding = np.array([[1.0, 0.0, 0.0]], dtype=np.float32).tolist()
	collection.add(
		ids=["existing_0"],
		documents=["Existing content"],
		embeddings=existing_embedding,
		metadatas=[{"source": "existing.md"}]
	)

	# Try to insert similar chunk
	chunks = [
		DocumentChunk(content="Similar content", source="new.md", chunk_index=0),
	]
	embeddings = np.array([[0.99, 0.1, 0.0]], dtype=np.float32)

	unique, unique_embeddings, skipped = deduplicator.deduplicate_similar_chunks(
		chunks, embeddings, collection, threshold=0.95
	)

	assert len(unique) == 0
	assert len(skipped) == 1


def test_deduplicate_similar_chunks_empty_input(deduplicator, chroma_client):
	"""Test semantic deduplication with empty input."""
	collection = chroma_client.create_collection("test-empty")

	unique, unique_embeddings, skipped = deduplicator.deduplicate_similar_chunks(
		[], np.array([]), collection
	)

	assert len(unique) == 0
	assert unique_embeddings.shape[0] == 0
	assert len(skipped) == 0


def test_deduplicate_similar_chunks_custom_threshold(deduplicator, chroma_client):
	"""Test semantic deduplication respects custom threshold."""
	collection = chroma_client.create_collection("test-threshold")

	chunks = [
		DocumentChunk(content="Text A", source="doc1.md", chunk_index=0),
		DocumentChunk(content="Text B", source="doc1.md", chunk_index=1),
	]

	embeddings = np.array([
		[1.0, 0.0],
		[0.85, 0.5],  # Similarity ~0.85
	], dtype=np.float32)

	# Should NOT skip with high threshold
	unique, _, skipped = deduplicator.deduplicate_similar_chunks(
		chunks, embeddings, collection, threshold=0.95
	)
	assert len(skipped) == 0

	# Should skip with low threshold
	unique, _, skipped = deduplicator.deduplicate_similar_chunks(
		chunks, embeddings, collection, threshold=0.80
	)
	assert len(skipped) == 1


# ============================================================================
# Helper Method Tests
# ============================================================================

def test_make_chunk_id(deduplicator):
	"""Test chunk ID generation."""
	chunk_id = deduplicator._make_chunk_id("doc.md", 5)

	assert chunk_id == "doc.md_5"
	assert isinstance(chunk_id, str)


def test_collection_has_documents_empty(deduplicator, chroma_client):
	"""Test collection document check with empty collection."""
	collection = chroma_client.create_collection(f"test-empty-{uuid.uuid4().hex[:8]}")

	assert deduplicator._collection_has_documents(collection) is False


def test_collection_has_documents_non_empty(deduplicator, chroma_client):
	"""Test collection document check with non-empty collection."""
	collection = chroma_client.create_collection(f"test-non-empty-{uuid.uuid4().hex[:8]}")
	collection.add(
		ids=["test_0"],
		documents=["Test content"],
		metadatas=[{"source": "test.md"}]
	)

	assert deduplicator._collection_has_documents(collection) is True


def test_fetch_existing_embeddings_empty(deduplicator, chroma_client):
	"""Test fetching embeddings from empty collection."""
	collection = chroma_client.create_collection(f"test-empty-emb-{uuid.uuid4().hex[:8]}")

	embeddings = deduplicator._fetch_existing_embeddings(collection)

	assert embeddings.size == 0


def test_fetch_existing_embeddings_non_empty(deduplicator, chroma_client):
	"""Test fetching embeddings from non-empty collection."""
	collection = chroma_client.create_collection(f"test-non-empty-emb-{uuid.uuid4().hex[:8]}")

	# Add chunks with embeddings
	embeddings_to_add = np.random.randn(2, 1536).astype(np.float32).tolist()
	collection.add(
		ids=["chunk_0", "chunk_1"],
		documents=["Content 1", "Content 2"],
		embeddings=embeddings_to_add,
		metadatas=[{"source": "doc1.md"}, {"source": "doc2.md"}]
	)

	fetched = deduplicator._fetch_existing_embeddings(collection)

	assert fetched.shape[0] == 2
	assert fetched.shape[1] == 1536
	assert fetched.dtype == np.float32


def test_compute_similarity_matrices_no_existing(deduplicator):
	"""Test similarity matrix computation with no existing embeddings."""
	embeddings = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
	existing = np.array([], dtype=np.float32).reshape(0, 3)

	intra_sim, inter_max_sims = deduplicator._compute_similarity_matrices(embeddings, existing)

	assert intra_sim.shape == (3, 3)
	assert inter_max_sims is None


def test_compute_similarity_matrices_with_existing(deduplicator):
	"""Test similarity matrix computation with existing embeddings."""
	new_embeddings = np.array([[1, 0], [0, 1]], dtype=np.float32)
	existing_embeddings = np.array([[1, 0], [0.9, 0.1]], dtype=np.float32)

	intra_sim, inter_max_sims = deduplicator._compute_similarity_matrices(
		new_embeddings, existing_embeddings
	)

	assert intra_sim.shape == (2, 2)
	assert inter_max_sims is not None
	assert inter_max_sims.shape == (2,)
	assert inter_max_sims[0] > 0.9


def test_filter_duplicates_by_similarity_no_duplicates(deduplicator, sample_chunks):
	"""Test filtering with no duplicates."""
	intra_sim = np.eye(3)
	inter_max_sims = np.array([0.1, 0.2, 0.15])

	kept, skipped = deduplicator._filter_duplicates_by_similarity(
		sample_chunks, intra_sim, inter_max_sims, threshold=0.95
	)

	assert len(kept) == 3
	assert len(skipped) == 0


def test_filter_duplicates_by_similarity_with_duplicates(deduplicator):
	"""Test filtering with duplicates detected."""
	chunks = [
		DocumentChunk(content="A", source="doc1.md", chunk_index=0),
		DocumentChunk(content="B", source="doc1.md", chunk_index=1),
		DocumentChunk(content="C", source="doc1.md", chunk_index=2),
	]

	# First and second are similar
	intra_sim = np.array([
		[1.0, 0.98, 0.1],
		[0.98, 1.0, 0.1],
		[0.1, 0.1, 1.0]
	], dtype=np.float32)
	inter_max_sims = np.array([0.1, 0.1, 0.1])

	kept, skipped = deduplicator._filter_duplicates_by_similarity(
		chunks, intra_sim, inter_max_sims, threshold=0.95
	)

	assert len(kept) == 2
	assert len(skipped) == 1


# ============================================================================
# Threshold Tests
# ============================================================================

def test_semantic_similarity_threshold_initialization(deduplicator):
	"""Test default threshold initialization."""
	assert deduplicator.SEMANTIC_SIMILARITY_THRESHOLD == 0.95


def test_semantic_similarity_custom_threshold():
	"""Test custom threshold initialization."""
	dedup = ChunkDeduplicator(semantic_similarity_threshold=0.90)

	assert dedup.SEMANTIC_SIMILARITY_THRESHOLD == 0.90
