import pytest
import numpy as np
import chromadb
from unittest.mock import Mock, patch
from rag_attempt1.chunk_inserter import ChunkInserter
from rag_attempt1.chunk_embedder import ChunkEmbedder
from rag_attempt1.chunk_deduplicator import ChunkDeduplicator
from models.models import DocumentChunk
import uuid


class MockEmbeddingResponse:
	"""Mock response from OpenAI embeddings API."""
	def __init__(self, embeddings: list[list[float]], indices: list[int]):
		self.data = [
			Mock(embedding=emb, index=idx)
			for emb, idx in zip(embeddings, indices)
		]


@pytest.fixture
def chroma_client():
	"""Create an in-memory ChromaDB client."""
	return chromadb.EphemeralClient()


@pytest.fixture
def mock_openai_client(mocker):
	"""Mock OpenAI client."""
	mock_client = Mock()
	mocker.patch("chunk_embedder.OpenAI", return_value=mock_client)
	return mock_client


@pytest.fixture
def embedder_with_mock(mock_openai_client):
	"""Create ChunkEmbedder with mocked OpenAI."""
	return ChunkEmbedder(api_key="test-key", batch_size=100)


@pytest.fixture
def deduplicator():
	"""Create ChunkDeduplicator instance."""
	return ChunkDeduplicator()


@pytest.fixture
def chunk_inserter(chroma_client, embedder_with_mock, deduplicator):
	"""Create ChunkInserter instance."""
	collection = chroma_client.create_collection(f"test-collection-{uuid.uuid4().hex[:8]}")
	return ChunkInserter(collection, embedder_with_mock, deduplicator)


@pytest.fixture
def sample_chunks():
	"""Create sample DocumentChunks."""
	return [
		DocumentChunk(
			content="Machine learning is powerful.",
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
			content="Transformers changed NLP.",
			source="doc2.txt",
			chunk_index=0,
			section_heading="Architecture",
			chunking_strategy="structure"
		),
	]


# ============================================================================
# Initialization Tests
# ============================================================================

def test_chunk_inserter_initialization(chunk_inserter, embedder_with_mock, deduplicator):
	"""Test ChunkInserter initialization."""
	assert chunk_inserter.embedder == embedder_with_mock
	assert chunk_inserter.deduplicator == deduplicator
	assert chunk_inserter.build_bm25 is True
	assert chunk_inserter.bm25_index is None


def test_chunk_inserter_no_bm25(chroma_client, embedder_with_mock, deduplicator):
	"""Test ChunkInserter with BM25 disabled."""
	collection = chroma_client.create_collection("test-no-bm25")
	inserter = ChunkInserter(collection, embedder_with_mock, deduplicator, build_bm25=False)

	assert inserter.build_bm25 is False


# ============================================================================
# Single Chunk Insertion Tests
# ============================================================================

def test_insert_single_chunk(chunk_inserter, sample_chunks, mock_openai_client):
	"""Test inserting a single chunk."""
	mock_embedding = np.random.randn(1536).tolist()
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=[mock_embedding],
		indices=[0]
	)

	result = chunk_inserter.insert_chunk(sample_chunks[0])

	assert len(result["chunk_ids"]) == 1
	assert len(result["duplicates_skipped"]) == 0
	assert result["bm25_index"] is not None
	assert chunk_inserter.collection.count() == 1


def test_insert_chunk_uses_insert_chunks(chunk_inserter, sample_chunks, mock_openai_client, mocker):
	"""Test that insert_chunk delegates to insert_chunks."""
	mock_embedding = np.random.randn(1536).tolist()
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=[mock_embedding],
		indices=[0]
	)

	spy = mocker.spy(chunk_inserter, "insert_chunks")

	chunk_inserter.insert_chunk(sample_chunks[0])

	spy.assert_called_once()


# ============================================================================
# Batch Insertion Tests
# ============================================================================

def test_insert_multiple_chunks(chunk_inserter, sample_chunks, mock_openai_client):
	"""Test inserting multiple chunks."""
	mock_embeddings = [np.random.randn(1536).tolist() for _ in range(len(sample_chunks))]
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=mock_embeddings,
		indices=list(range(len(sample_chunks)))
	)

	result = chunk_inserter.insert_chunks(sample_chunks)

	assert len(result["chunk_ids"]) == 3
	assert len(result["duplicates_skipped"]) == 0
	assert chunk_inserter.collection.count() == 3
	assert result["bm25_index"] is not None


def test_insert_chunks_empty_list(chunk_inserter):
	"""Test inserting empty list of chunks."""
	result = chunk_inserter.insert_chunks([])

	assert len(result["chunk_ids"]) == 0
	assert len(result["duplicates_skipped"]) == 0
	assert chunk_inserter.collection.count() == 0


# ============================================================================
# Deduplication Pipeline Tests
# ============================================================================

def test_insert_chunks_exact_duplicates_skipped(chunk_inserter, mock_openai_client):
	"""Test that exact duplicates are skipped."""
	chunks = [
		DocumentChunk(content="Same content", source="doc1.md", chunk_index=0),
		DocumentChunk(content="Same content", source="doc1.md", chunk_index=1),  # Exact duplicate
	]

	mock_embedding = np.random.randn(1536).tolist()
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=[mock_embedding],
		indices=[0]
	)

	result = chunk_inserter.insert_chunks(chunks)

	assert len(result["chunk_ids"]) == 1
	assert len(result["duplicates_skipped"]) == 1
	assert chunk_inserter.collection.count() == 1


def test_insert_chunks_exact_duplicates_vs_existing(chunk_inserter, mock_openai_client):
	"""Test that exact duplicates against existing chunks are skipped."""
	# Insert first chunk
	chunks1 = [DocumentChunk(content="Unique content", source="doc1.md", chunk_index=0)]

	mock_embedding = np.random.randn(1536).tolist()
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=[mock_embedding],
		indices=[0]
	)

	result1 = chunk_inserter.insert_chunks(chunks1)
	assert len(result1["chunk_ids"]) == 1

	# Try to insert same content again
	chunks2 = [DocumentChunk(content="Unique content", source="doc2.md", chunk_index=0)]

	# Need to mock the second call too
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=[mock_embedding],
		indices=[0]
	)

	result2 = chunk_inserter.insert_chunks(chunks2)

	# Second result returns all chunk_ids in collection after insertion attempt
	assert len(result2["duplicates_skipped"]) == 1  # The second chunk was skipped
	assert chunk_inserter.collection.count() == 1  # Only 1 chunk in collection


def test_insert_chunks_all_duplicates_skipped(chunk_inserter, mock_openai_client):
	"""Test when all chunks are skipped as duplicates."""
	chunks = [
		DocumentChunk(content="Same content", source="doc1.md", chunk_index=0),
		DocumentChunk(content="Same content", source="doc1.md", chunk_index=1),
		DocumentChunk(content="Same content", source="doc1.md", chunk_index=2),
	]

	# Mock needs to return the same embedding for all (they will be exact duplicates)
	mock_embedding = np.random.randn(1536).tolist()
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=[mock_embedding],  # Only one embedding for the first chunk
		indices=[0]
	)

	result = chunk_inserter.insert_chunks(chunks)

	assert len(result["duplicates_skipped"]) == 2  # Two are duplicates of the first
	assert chunk_inserter.collection.count() == 1  # Only first chunk kept


# ============================================================================
# Metadata Preservation Tests
# ============================================================================

def test_insert_chunks_preserves_metadata(chunk_inserter, sample_chunks, mock_openai_client):
	"""Test that metadata is preserved during insertion."""
	mock_embeddings = [np.random.randn(1536).tolist() for _ in range(len(sample_chunks))]
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=mock_embeddings,
		indices=list(range(len(sample_chunks)))
	)

	chunk_inserter.insert_chunks(sample_chunks)

	for chunk in sample_chunks:
		chunk_id = f"{chunk.source}_{chunk.chunk_index}"
		results = chunk_inserter.collection.get(ids=[chunk_id])

		assert len(results["metadatas"]) > 0
		metadata = results["metadatas"][0]
		assert metadata["source"] == chunk.source
		assert metadata["section_heading"] == chunk.section_heading
		assert metadata["chunking_strategy"] == chunk.chunking_strategy
		assert metadata["character_count"] == len(chunk.content)


def test_insert_chunks_stores_documents(chunk_inserter, sample_chunks, mock_openai_client):
	"""Test that document content is stored."""
	mock_embeddings = [np.random.randn(1536).tolist() for _ in range(len(sample_chunks))]
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=mock_embeddings,
		indices=list(range(len(sample_chunks)))
	)

	chunk_inserter.insert_chunks(sample_chunks)

	for chunk in sample_chunks:
		chunk_id = f"{chunk.source}_{chunk.chunk_index}"
		results = chunk_inserter.collection.get(ids=[chunk_id], include=["documents"])

		assert len(results["documents"]) > 0
		assert results["documents"][0] == chunk.content


# ============================================================================
# BM25 Index Tests
# ============================================================================

def test_insert_chunks_builds_bm25_index(chunk_inserter, sample_chunks, mock_openai_client):
	"""Test that BM25 index is built after insertion."""
	mock_embeddings = [np.random.randn(1536).tolist() for _ in range(len(sample_chunks))]
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=mock_embeddings,
		indices=list(range(len(sample_chunks)))
	)

	result = chunk_inserter.insert_chunks(sample_chunks)

	assert result["bm25_index"] is not None
	assert result["bm25_index"].corpus_size == 3


def test_insert_chunks_bm25_disabled(chroma_client, embedder_with_mock, deduplicator, mock_openai_client):
	"""Test that BM25 is not built when disabled."""
	collection = chroma_client.create_collection(f"test-no-bm25-{uuid.uuid4().hex[:8]}")
	inserter = ChunkInserter(collection, embedder_with_mock, deduplicator, build_bm25=False)

	chunks = [DocumentChunk(content="Test content", source="doc1.md", chunk_index=0)]
	mock_embedding = np.random.randn(1536).tolist()
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=[mock_embedding],
		indices=[0]
	)

	result = inserter.insert_chunks(chunks)

	assert result["bm25_index"] is None


def test_insert_chunks_bm25_corpus_size_matches(chunk_inserter, sample_chunks, mock_openai_client):
	"""Test that BM25 corpus size matches collection size."""
	mock_embeddings = [np.random.randn(1536).tolist() for _ in range(len(sample_chunks))]
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=mock_embeddings,
		indices=list(range(len(sample_chunks)))
	)

	result = chunk_inserter.insert_chunks(sample_chunks)

	assert result["bm25_index"].corpus_size == chunk_inserter.collection.count()


# ============================================================================
# Index Synchronization Tests
# ============================================================================

def test_sync_indexes_success(chunk_inserter, sample_chunks, mock_openai_client):
	"""Test successful index synchronization."""
	mock_embeddings = [np.random.randn(1536).tolist() for _ in range(len(sample_chunks))]
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=mock_embeddings,
		indices=list(range(len(sample_chunks)))
	)

	chunk_inserter.insert_chunks(sample_chunks)

	# Should not raise
	chunk_inserter.sync_indexes()


def test_sync_indexes_mismatch(chroma_client, embedder_with_mock, deduplicator):
	"""Test that sync_indexes detects mismatches."""
	collection = chroma_client.create_collection(f"test-mismatch-{uuid.uuid4().hex[:8]}")
	inserter = ChunkInserter(collection, embedder_with_mock, deduplicator)

	# Artificially add chunks without updating BM25
	collection.add(
		ids=["fake_0"],
		documents=["Fake content"],
		embeddings=[np.random.randn(1536).tolist()],
		metadatas=[{"source": "fake.md"}]
	)

	# BM25 not built, so sync should fail
	with pytest.raises(ValueError):
		inserter.sync_indexes()


def test_sync_indexes_empty_collection(chunk_inserter):
	"""Test sync_indexes with empty collection."""
	# Should not raise for empty collection with no BM25
	chunk_inserter.sync_indexes()


# ============================================================================
# Helper Method Tests
# ============================================================================

def test_make_chunk_id(chunk_inserter):
	"""Test chunk ID generation."""
	chunk_id = chunk_inserter._make_chunk_id("doc.md", 5)

	assert chunk_id == "doc.md_5"


def test_fetch_collection_data_empty(chunk_inserter):
	"""Test fetching data from empty collection."""
	data = chunk_inserter._fetch_collection_data()

	assert data["ids"] == []
	assert data["documents"] == []


def test_fetch_collection_data_non_empty(chunk_inserter, sample_chunks, mock_openai_client):
	"""Test fetching data from non-empty collection."""
	mock_embeddings = [np.random.randn(1536).tolist() for _ in range(len(sample_chunks))]
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=mock_embeddings,
		indices=list(range(len(sample_chunks)))
	)

	chunk_inserter.insert_chunks(sample_chunks)

	data = chunk_inserter._fetch_collection_data()

	assert len(data["ids"]) == 3
	assert len(data["documents"]) == 3


def test_get_bm25_index(chunk_inserter, sample_chunks, mock_openai_client):
	"""Test retrieving BM25 index."""
	mock_embeddings = [np.random.randn(1536).tolist() for _ in range(len(sample_chunks))]
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=mock_embeddings,
		indices=list(range(len(sample_chunks)))
	)

	chunk_inserter.insert_chunks(sample_chunks)
	bm25 = chunk_inserter.get_bm25_index()

	assert bm25 is not None
	assert bm25.corpus_size == 3


def test_get_bm25_index_before_insertion(chunk_inserter):
	"""Test retrieving BM25 index before any insertion."""
	bm25 = chunk_inserter.get_bm25_index()

	assert bm25 is None


# ============================================================================
# Response Format Tests
# ============================================================================

def test_insert_chunks_response_format(chunk_inserter, sample_chunks, mock_openai_client):
	"""Test that response has correct format."""
	mock_embeddings = [np.random.randn(1536).tolist() for _ in range(len(sample_chunks))]
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=mock_embeddings,
		indices=list(range(len(sample_chunks)))
	)

	result = chunk_inserter.insert_chunks(sample_chunks)

	assert isinstance(result, dict)
	assert "chunk_ids" in result
	assert "duplicates_skipped" in result
	assert "bm25_index" in result
	assert "collection" in result
	assert isinstance(result["chunk_ids"], list)
	assert isinstance(result["duplicates_skipped"], list)


# ============================================================================
# Multiple Insertion Tests
# ============================================================================

def test_insert_chunks_multiple_batches(chunk_inserter, sample_chunks, mock_openai_client):
	"""Test multiple insertion batches stay synchronized."""
	# First insertion with 2 chunks
	mock_embeddings_1 = [np.random.randn(1536).tolist() for _ in range(2)]
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=mock_embeddings_1,
		indices=list(range(2))
	)

	result1 = chunk_inserter.insert_chunks(sample_chunks[:2])
	assert len(result1["chunk_ids"]) == 2
	assert chunk_inserter.collection.count() == 2

	# Second insertion with 1 chunk
	mock_embeddings_2 = [np.random.randn(1536).tolist()]
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=mock_embeddings_2,
		indices=[0]
	)

	result2 = chunk_inserter.insert_chunks([sample_chunks[2]])
	assert len(result2["chunk_ids"]) == 3  # Total after both insertions
	assert chunk_inserter.collection.count() == 3

	# BM25 should be updated
	assert result2["bm25_index"].corpus_size == 3
