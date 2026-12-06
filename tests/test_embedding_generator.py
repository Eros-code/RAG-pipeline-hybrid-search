import pytest
import numpy as np
import chromadb
from chromadb.errors import NotFoundError
from chromadb.api.types import EmbeddingFunction
from embedding_generator import EmbeddingGenerator, DocumentChunk


class MockEmbeddingFunction(EmbeddingFunction):
	"""Mock embedding function for testing."""
	def __call__(self, input):
		"""Return random embeddings with consistent shape."""
		if isinstance(input, str):
			return np.random.randn(384).astype(np.float32).tolist()
		else:
			return np.random.randn(len(input), 384).astype(np.float32).tolist()


@pytest.fixture
def chroma_client():
	"""Create an in-memory ChromaDB client for testing."""
	return chromadb.EphemeralClient()


@pytest.fixture
def embedding_generator(chroma_client):
	"""Create an EmbeddingGenerator instance for testing."""
	mock_embedding = MockEmbeddingFunction()

	return EmbeddingGenerator(
		model="cl100k_base",
		name="test-embedder",
		client=chroma_client,
		embedding_function=mock_embedding
	)


@pytest.fixture
def sample_chunks():
	"""Create sample DocumentChunks for testing."""
	return [
		DocumentChunk(
			content="This is the first chunk about machine learning.",
			source="doc1.md",
			chunk_index=0,
			section_heading="Introduction",
			chunking_strategy="recursive"
		),
		DocumentChunk(
			content="This is the second chunk discussing neural networks.",
			source="doc1.md",
			chunk_index=1,
			section_heading="Architecture",
			chunking_strategy="recursive"
		),
		DocumentChunk(
			content="This is the third chunk from a different document.",
			source="doc2.txt",
			chunk_index=0,
			section_heading="Overview",
			chunking_strategy="structure"
		),
	]


@pytest.fixture
def intra_batch_duplicate_chunks():
	"""Create chunks with intra-batch duplicates."""
	return [
		DocumentChunk(
			content="Machine learning is a subset of AI.",
			source="doc1.md",
			chunk_index=0,
			chunking_strategy="recursive"
		),
		DocumentChunk(
			content="Machine learning is a subset of AI.",  # Exact duplicate
			source="doc1.md",
			chunk_index=1,
			chunking_strategy="recursive"
		),
		DocumentChunk(
			content="ML is a subset of artificial intelligence.",  # Similar but not exact
			source="doc2.md",
			chunk_index=0,
			chunking_strategy="recursive"
		),
	]


# ============================================================================
# DocumentChunk Tests
# ============================================================================

def test_document_chunk_creation():
	"""Test DocumentChunk initialization and metadata."""
	chunk = DocumentChunk(
		content="Sample content",
		source="test.md",
		chunk_index=0,
		section_heading="Section 1",
		chunking_strategy="recursive"
	)
	assert chunk.content == "Sample content"
	assert chunk.source == "test.md"
	assert chunk.character_count == len("Sample content")
	assert chunk.metadata["source"] == "test.md"


# ============================================================================
# EmbeddingGenerator Initialization & Collection Management
# ============================================================================

def test_embedding_generator_initialization(embedding_generator):
	"""Test EmbeddingGenerator initialization."""
	assert embedding_generator.model == "cl100k_base"
	assert embedding_generator.name == "test-embedder"
	assert embedding_generator.client is not None


def test_create_collection(embedding_generator):
	"""Test collection creation."""
	collection = embedding_generator.create_collection("test-collection")
	assert collection is not None
	assert collection.name == "test-collection"


def test_get_collection(embedding_generator):
	"""Test retrieving an existing collection."""
	embedding_generator.create_collection("existing-collection")
	collection = embedding_generator.get_collection("existing-collection")
	assert collection.name == "existing-collection"


def test_get_collection_not_found(embedding_generator):
	"""Test that get_collection raises error for non-existent collection."""
	with pytest.raises(NotFoundError):
		embedding_generator.get_collection("nonexistent")


# ============================================================================
# Embedding Tests
# ============================================================================

def test_embed_chunks(embedding_generator, sample_chunks):
	"""Test batch embedding of chunks."""
	embeddings = embedding_generator.embed_chunks(sample_chunks)
	assert embeddings.shape[0] == len(sample_chunks)
	assert embeddings.dtype == np.float32
	assert all(len(emb) > 0 for emb in embeddings)


def test_embed_chunks_empty(embedding_generator):
	"""Test embedding empty list."""
	embeddings = embedding_generator.embed_chunks([])
	assert embeddings.shape[0] == 0


# ============================================================================
# Exact String Deduplication Tests
# ============================================================================

def test_deduplicate_exact_string_no_duplicates(embedding_generator, sample_chunks):
	"""Test exact deduplication with no duplicates."""
	collection = embedding_generator.create_collection("test-exact")
	unique, skipped = embedding_generator.deduplicate_exact_string_chunks(sample_chunks, collection)
	assert len(unique) == len(sample_chunks)
	assert len(skipped) == 0


def test_deduplicate_exact_string_vs_db(embedding_generator, sample_chunks):
	"""Test exact deduplication detects duplicates in DB."""
	collection = embedding_generator.create_collection("test-exact-db")
	# Insert first chunk
	collection.upsert(
		ids=["chunk_0"],
		documents=[sample_chunks[0].content],
		metadatas=[sample_chunks[0].metadata]
	)
	# Try to insert same chunk again
	unique, skipped = embedding_generator.deduplicate_exact_string_chunks([sample_chunks[0]], collection)
	assert len(unique) == 0
	assert len(skipped) == 1


def test_deduplicate_exact_string_intra_batch(embedding_generator, intra_batch_duplicate_chunks):
	"""Test exact deduplication detects intra-batch exact duplicates."""
	collection = embedding_generator.create_collection("test-exact-intra")
	# First two chunks are identical
	unique, skipped = embedding_generator.deduplicate_exact_string_chunks(intra_batch_duplicate_chunks, collection)
	assert len(unique) == 2  # First and third (different)
	assert len(skipped) == 1  # Second (exact duplicate of first)


# ============================================================================
# Semantic Deduplication Tests
# ============================================================================

def test_deduplicate_similar_chunks_no_duplicates(embedding_generator, sample_chunks):
	"""Test semantic deduplication with no duplicates."""
	collection = embedding_generator.create_collection("test-semantic")
	embeddings = embedding_generator.embed_chunks(sample_chunks)
	unique, unique_embeddings, skipped = embedding_generator.deduplicate_similar_chunks(
		chunks=sample_chunks,
		embeddings=embeddings,
		collection=collection,
		threshold=0.95
	)
	assert len(unique) == len(sample_chunks)
	assert len(unique_embeddings) == len(sample_chunks)
	assert len(skipped) == 0


def test_deduplicate_similar_chunks_intra_batch(embedding_generator, intra_batch_duplicate_chunks):
	"""Test semantic deduplication processes intra-batch chunks correctly."""
	collection = embedding_generator.create_collection("test-semantic-intra")
	embeddings = embedding_generator.embed_chunks(intra_batch_duplicate_chunks)
	unique, unique_embeddings, skipped = embedding_generator.deduplicate_similar_chunks(
		chunks=intra_batch_duplicate_chunks,
		embeddings=embeddings,
		collection=collection,
		threshold=0.95
	)
	# Verify function processes all chunks
	assert len(unique) + len(skipped) == len(intra_batch_duplicate_chunks)
	# Verify embeddings match unique chunks
	assert len(unique_embeddings) == len(unique)
	# Verify skipped chunks came from the original input and are not in unique
	input_ids = {f"{c.source}_{c.chunk_index}" for c in intra_batch_duplicate_chunks}
	unique_ids = {f"{c.source}_{c.chunk_index}" for c in unique}
	
	assert set(skipped).issubset(input_ids)
	assert unique_ids.isdisjoint(skipped)



def test_deduplicate_similar_chunks_signature(embedding_generator, sample_chunks):
	"""Test deduplicate_similar_chunks signature: returns 3-tuple in correct order."""
	collection = embedding_generator.create_collection("test-semantic-sig")
	embeddings = embedding_generator.embed_chunks(sample_chunks)

	# Call with all 3 arguments and unpack 3 return values
	unique_chunks, unique_embeddings, skipped_ids = embedding_generator.deduplicate_similar_chunks(
		chunks=sample_chunks,
		embeddings=embeddings,
		collection=collection
	)

	assert isinstance(unique_chunks, list)
	assert isinstance(unique_embeddings, np.ndarray)
	assert isinstance(skipped_ids, list)


# ============================================================================
# Insert Chunks Tests (Full Pipeline)
# ============================================================================

def test_insert_chunks(embedding_generator, sample_chunks):
	"""Test full insert_chunks pipeline."""
	collection = embedding_generator.create_collection("test-insert")
	result = embedding_generator.insert_chunks(sample_chunks, collection)

	assert result["chroma_collection"] is not None
	assert result["bm25_index"] is not None
	assert len(result["chunk_ids"]) == len(sample_chunks)
	assert collection.count() == len(sample_chunks)


def test_insert_chunks_no_double_embedding(embedding_generator, sample_chunks):
	"""Test that embeddings are computed once and reused (not double-embedded)."""
	collection = embedding_generator.create_collection("test-no-double")
	# Monkeypatch to count embed_chunks calls
	original_embed = embedding_generator.embed_chunks
	embed_call_count = 0

	def traced_embed(*args, **kwargs):
		nonlocal embed_call_count
		embed_call_count += 1
		return original_embed(*args, **kwargs)

	embedding_generator.embed_chunks = traced_embed
	result = embedding_generator.insert_chunks(sample_chunks, collection)

	# Should only be called once in insert_chunks
	assert embed_call_count == 1, f"embed_chunks called {embed_call_count} times, expected 1"


def test_insert_chunks_with_intra_batch_duplicates(embedding_generator, intra_batch_duplicate_chunks):
	"""Test insert_chunks correctly handles intra-batch duplicates."""
	collection = embedding_generator.create_collection("test-intra")
	result = embedding_generator.insert_chunks(intra_batch_duplicate_chunks, collection)

	# Should skip at least one (the intra-batch exact duplicate)
	assert len(result["duplicates_skipped"]) >= 1
	# Should insert fewer chunks than provided
	assert len(result["chunk_ids"]) < len(intra_batch_duplicate_chunks)


def test_insert_chunks_maintains_metadata(embedding_generator, sample_chunks):
	"""Test that metadata is preserved through insert_chunks pipeline."""
	collection = embedding_generator.create_collection("test-metadata")
	embedding_generator.insert_chunks(sample_chunks, collection)

	for chunk in sample_chunks:
		chunk_id = f"{chunk.source}_{chunk.chunk_index}"
		results = collection.get(ids=[chunk_id])
		if len(results["metadatas"]) > 0:  # Chunk wasn't deduplicated
			metadata = results["metadatas"][0]
			assert metadata["source"] == chunk.source
			assert metadata["section_heading"] == chunk.section_heading


def test_insert_chunks_empty(embedding_generator):
	"""Test insert_chunks with empty list."""
	collection = embedding_generator.create_collection("test-empty")
	result = embedding_generator.insert_chunks([], collection)
	assert len(result["chunk_ids"]) == 0
	assert collection.count() == 0


# ============================================================================
# Index Synchronization Tests
# ============================================================================

def test_sync_indexes_success(embedding_generator, sample_chunks):
	"""Test index synchronization with matching counts."""
	collection = embedding_generator.create_collection("test-sync")
	bm25_data = embedding_generator.insert_chunks(sample_chunks, collection)
	# Should not raise
	embedding_generator.sync_indexes(collection, bm25_data)


def test_sync_indexes_mismatch(embedding_generator, sample_chunks):
	"""Test that sync_indexes detects mismatches."""
	collection = embedding_generator.create_collection("test-sync-fail")
	embedding_generator.insert_chunks(sample_chunks, collection)
	# Artificially create mismatch
	bad_bm25_data = {"chunk_ids": ["fake1", "fake2"]}
	with pytest.raises(AssertionError, match="Index mismatch"):
		embedding_generator.sync_indexes(collection, bad_bm25_data)


def test_sync_indexes_always_safe_after_multiple_inserts(embedding_generator, sample_chunks):
	"""Test that sync_indexes stays in sync even with multiple sequential inserts."""
	collection = embedding_generator.create_collection("test-sync-multi")

	# First insert
	result1 = embedding_generator.insert_chunks(sample_chunks[:2], collection)
	embedding_generator.sync_indexes(collection, result1)  # Should pass

	# Second insert
	result2 = embedding_generator.insert_chunks(sample_chunks[2:], collection)
	embedding_generator.sync_indexes(collection, result2)  # Should pass

	# result2's chunk_ids should reflect ALL chunks in collection now
	assert len(result2["chunk_ids"]) == collection.count()


# ============================================================================
# BM25 Index Quality Tests
# ============================================================================

def test_bm25_index_quality(embedding_generator, sample_chunks):
	"""Test that BM25 index is properly constructed."""
	collection = embedding_generator.create_collection("test-bm25")
	result = embedding_generator.insert_chunks(sample_chunks, collection)
	bm25_index = result["bm25_index"]

	if bm25_index is not None:
		# BM25 corpus size should match chunk count
		assert bm25_index.corpus_size == len(sample_chunks)
		# Query should return scores
		query = "machine learning"
		scores = bm25_index.get_scores(query.split())
		assert len(scores) == len(sample_chunks)
		assert all(score >= 0 for score in scores)


# ============================================================================
# Cost Calculation Tests
# ============================================================================

def test_calculate_token_count(embedding_generator):
	"""Test token counting."""
	text = "This is a test sentence."
	token_count = embedding_generator.calculate_token_count(text)
	assert token_count > 0
	assert isinstance(token_count, int)


def test_calculate_embedding_cost(embedding_generator):
	"""Test embedding cost calculation."""
	text = "This is a test sentence."
	cost_per_token = 0.0001
	cost = embedding_generator.calculate_embedding_cost(text, cost_per_token)
	assert cost > 0
	assert isinstance(cost, float)
