import pytest
import chromadb
from chromadb.errors import NotFoundError
from embedding_generator import EmbeddingGenerator, DocumentChunk


@pytest.fixture
def chroma_client():
	"""Create an in-memory ChromaDB client for testing."""
	return chromadb.EphemeralClient()


@pytest.fixture
def embedding_generator(chroma_client):
	"""Create an EmbeddingGenerator instance for testing."""
	return EmbeddingGenerator(
		model="cl100k_base",
		name="test-embedder",
		client=chroma_client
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
	assert chunk.chunk_index == 0
	assert chunk.section_heading == "Section 1"
	assert chunk.character_count == len("Sample content")
	assert chunk.metadata["source"] == "test.md"
	assert chunk.metadata["chunk_id"] == 0


def test_document_chunk_auto_character_count():
	"""Test that character_count is automatically calculated."""
	chunk = DocumentChunk(
		content="Hello world",
		source="test.txt"
	)
	assert chunk.character_count == 11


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


def test_create_collection_no_client():
	"""Test that collection creation fails without client."""
	gen = EmbeddingGenerator(model="cl100k_base", name="test", client=None)
	with pytest.raises(ValueError, match="Chroma client is not initialized"):
		gen.create_collection("test")


def test_get_collection(embedding_generator):
	"""Test retrieving an existing collection."""
	# Create collection first
	embedding_generator.create_collection("existing-collection")
	# Get it
	collection = embedding_generator.get_collection("existing-collection")
	assert collection.name == "existing-collection"


def test_get_collection_not_found(embedding_generator):
	"""Test that get_collection raises error for non-existent collection."""
	with pytest.raises(NotFoundError):
		embedding_generator.get_collection("nonexistent")


def test_calculate_token_count(embedding_generator):
	"""Test token counting."""
	text = "This is a test sentence."
	token_count = embedding_generator.calculate_token_count(text)
	assert token_count > 0
	assert isinstance(token_count, int)


def test_calculate_token_count_varies_with_length(embedding_generator):
	"""Test that longer text produces more tokens."""
	short = "Hello"
	long = "Hello world " * 100
	short_tokens = embedding_generator.calculate_token_count(short)
	long_tokens = embedding_generator.calculate_token_count(long)
	assert long_tokens > short_tokens


def test_calculate_embedding_cost(embedding_generator):
	"""Test embedding cost calculation."""
	text = "This is a test sentence."
	cost_per_token = 0.0001
	cost = embedding_generator.calculate_embedding_cost(text, cost_per_token)
	assert cost > 0
	assert isinstance(cost, float)


def test_deduplicate_chunks_no_duplicates(embedding_generator, sample_chunks):
	"""Test deduplication with no existing duplicates."""
	collection = embedding_generator.create_collection("test-dedup")
	unique, duplicates = embedding_generator.deduplicate_chunks(sample_chunks, collection)
	assert len(unique) == len(sample_chunks)
	assert len(duplicates) == 0


def test_deduplicate_chunks_with_duplicates(embedding_generator, sample_chunks):
	"""Test deduplication detects exact duplicates."""
	collection = embedding_generator.create_collection("test-dedup-dup")
	# Add first batch
	embedding_generator.embed_and_index_chunks(sample_chunks[:1], collection)
	# Try to add same chunk again
	unique, duplicates = embedding_generator.deduplicate_chunks(sample_chunks[:1], collection)
	assert len(unique) == 0
	assert len(duplicates) == 1


def test_embed_and_index_chunks(embedding_generator, sample_chunks):
	"""Test embedding and indexing chunks."""
	collection = embedding_generator.create_collection("test-embed")
	result = embedding_generator.embed_and_index_chunks(sample_chunks, collection)

	assert result["chroma_collection"] is not None
	assert result["bm25_index"] is not None
	assert len(result["chunk_ids"]) == len(sample_chunks)
	assert len(result["duplicates_skipped"]) == 0
	assert collection.count() == len(sample_chunks)


def test_embed_and_index_chunks_maintains_metadata(embedding_generator, sample_chunks):
	"""Test that metadata is preserved in ChromaDB."""
	collection = embedding_generator.create_collection("test-metadata")
	embedding_generator.embed_and_index_chunks(sample_chunks, collection)

	# Verify metadata
	for i, chunk in enumerate(sample_chunks):
		chunk_id = f"{chunk.source}_{chunk.chunk_index}"
		results = collection.get(ids=[chunk_id])
		assert len(results["metadatas"]) > 0
		metadata = results["metadatas"][0]
		assert metadata["source"] == chunk.source
		assert metadata["section_heading"] == chunk.section_heading


def test_sync_indexes_success(embedding_generator, sample_chunks):
	"""Test index synchronization validation."""
	collection = embedding_generator.create_collection("test-sync")
	bm25_data = embedding_generator.embed_and_index_chunks(sample_chunks, collection)
	# Should not raise
	embedding_generator.sync_indexes(collection, bm25_data)


def test_sync_indexes_mismatch(embedding_generator, sample_chunks):
	"""Test that sync_indexes detects mismatches."""
	collection = embedding_generator.create_collection("test-sync-fail")
	embedding_generator.embed_and_index_chunks(sample_chunks, collection)
	# Artificially create mismatch
	bad_bm25_data = {"chunk_ids": ["fake1", "fake2"]}
	with pytest.raises(AssertionError, match="Index mismatch"):
		embedding_generator.sync_indexes(collection, bad_bm25_data)


def test_bm25_index_quality(embedding_generator, sample_chunks):
	"""Test that BM25 index is properly constructed."""
	collection = embedding_generator.create_collection("test-bm25")
	result = embedding_generator.embed_and_index_chunks(sample_chunks, collection)
	bm25_index = result["bm25_index"]

	# BM25 should have corpus size equal to number of chunks
	assert bm25_index.corpus_size == len(sample_chunks)

	# Query should work and return scores
	query = "machine learning neural networks"
	scores = bm25_index.get_scores(query.split())
	assert len(scores) == len(sample_chunks)
	assert all(score >= 0 for score in scores)
