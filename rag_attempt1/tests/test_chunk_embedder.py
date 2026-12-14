import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from rag_attempt1.chunk_embedder import ChunkEmbedder
from models.models import DocumentChunk


class MockEmbeddingResponse:
	"""Mock response from OpenAI embeddings API."""
	def __init__(self, embeddings: list[list[float]], indices: list[int]):
		self.data = [
			Mock(embedding=emb, index=idx)
			for emb, idx in zip(embeddings, indices)
		]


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
def mock_openai_client(mocker):
	"""Mock OpenAI client to avoid API calls and costs."""
	mock_client = Mock()
	mocker.patch("chunk_embedder.OpenAI", return_value=mock_client)
	return mock_client


@pytest.fixture
def chunk_embedder_with_mock(mock_openai_client):
	"""Create ChunkEmbedder with mocked OpenAI client."""
	return ChunkEmbedder(api_key="test-key", batch_size=100)


# ============================================================================
# Initialization Tests
# ============================================================================

def test_chunk_embedder_initialization(mock_openai_client):
	"""Test ChunkEmbedder initialization."""
	embedder = ChunkEmbedder(api_key="test-key", batch_size=50)
	assert embedder.batch_size == 50
	assert embedder.MODEL_NAME == "text-embedding-3-small"
	assert embedder.EMBEDDING_DIMENSION == 1536


def test_chunk_embedder_default_batch_size(mock_openai_client):
	"""Test ChunkEmbedder default batch size."""
	embedder = ChunkEmbedder(api_key="test-key")
	assert embedder.batch_size == 100


# ============================================================================
# Single Chunk Embedding Tests
# ============================================================================

def test_embed_single_chunk(chunk_embedder_with_mock, sample_chunks, mock_openai_client):
	"""Test embedding a single chunk."""
	# Setup mock response
	mock_embedding = np.random.randn(1536).tolist()
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=[mock_embedding],
		indices=[0]
	)

	result = chunk_embedder_with_mock.embed_chunk(sample_chunks[0])

	assert isinstance(result, np.ndarray)
	assert result.shape == (1536,)
	assert result.dtype == np.float32
	mock_openai_client.embeddings.create.assert_called_once()


def test_embed_chunk_calls_api_with_correct_model(chunk_embedder_with_mock, sample_chunks, mock_openai_client):
	"""Test that embed_chunk calls OpenAI with correct model."""
	mock_embedding = np.random.randn(1536).tolist()
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=[mock_embedding],
		indices=[0]
	)

	chunk_embedder_with_mock.embed_chunk(sample_chunks[0])

	call_args = mock_openai_client.embeddings.create.call_args
	assert call_args.kwargs["model"] == "text-embedding-3-small"
	assert call_args.kwargs["input"] == [sample_chunks[0].content]


# ============================================================================
# Batch Embedding Tests
# ============================================================================

def test_embed_multiple_chunks(chunk_embedder_with_mock, sample_chunks, mock_openai_client):
	"""Test embedding multiple chunks at once."""
	# Setup mock response for 3 chunks
	mock_embeddings = [np.random.randn(1536).tolist() for _ in range(3)]
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=mock_embeddings,
		indices=[0, 1, 2]
	)

	result = chunk_embedder_with_mock.embed_chunks(sample_chunks)

	assert result.shape == (3, 1536)
	assert result.dtype == np.float32
	assert np.all(np.isfinite(result))


def test_embed_chunks_maintains_order(chunk_embedder_with_mock, sample_chunks, mock_openai_client):
	"""Test that embeddings maintain input order."""
	mock_embeddings = [
		[1.0] * 1536,  # First embedding
		[2.0] * 1536,  # Second embedding
		[3.0] * 1536,  # Third embedding
	]
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=mock_embeddings,
		indices=[0, 1, 2]
	)

	result = chunk_embedder_with_mock.embed_chunks(sample_chunks)

	# Check that embeddings are in correct order
	assert np.allclose(result[0], 1.0)
	assert np.allclose(result[1], 2.0)
	assert np.allclose(result[2], 3.0)


def test_embed_chunks_empty_list(chunk_embedder_with_mock):
	"""Test embedding empty list of chunks."""
	result = chunk_embedder_with_mock.embed_chunks([])

	assert result.shape == (0, 1536)
	assert result.dtype == np.float32


# ============================================================================
# Batch Processing Tests
# ============================================================================

def test_embed_chunks_batches_correctly(chunk_embedder_with_mock, mock_openai_client):
	"""Test that large chunk lists are batched correctly."""
	# Create 250 chunks with batch_size=100 (should require 3 API calls)
	chunks = [
		DocumentChunk(
			content=f"Chunk {i}",
			source="test.md",
			chunk_index=i
		)
		for i in range(250)
	]

	# Setup mock to return proper embeddings for each batch
	def mock_embeddings_create(**kwargs):
		inputs = kwargs.get("input")
		batch_size = len(inputs) if isinstance(inputs, list) else 1
		embeddings = [np.random.randn(1536).tolist() for _ in range(batch_size)]
		indices = list(range(batch_size))
		return MockEmbeddingResponse(embeddings=embeddings, indices=indices)

	mock_openai_client.embeddings.create.side_effect = mock_embeddings_create

	result = chunk_embedder_with_mock.embed_chunks(chunks)

	assert result.shape == (250, 1536)
	# Should make 3 API calls: 100 + 100 + 50
	assert mock_openai_client.embeddings.create.call_count == 3


def test_embed_chunks_respects_batch_size(chunk_embedder_with_mock, mock_openai_client):
	"""Test that batch_size parameter is respected."""
	embedder = ChunkEmbedder(api_key="test-key", batch_size=20)

	chunks = [
		DocumentChunk(content=f"Chunk {i}", source="test.md", chunk_index=i)
		for i in range(55)  # 55 chunks with batch_size=20 = 3 API calls (20+20+15)
	]

	def mock_embeddings_create(**kwargs):
		inputs = kwargs.get("input")
		batch_size = len(inputs)
		embeddings = [np.random.randn(1536).tolist() for _ in range(batch_size)]
		indices = list(range(batch_size))
		return MockEmbeddingResponse(embeddings=embeddings, indices=indices)

	mock_openai_client.embeddings.create.side_effect = mock_embeddings_create

	result = embedder.embed_chunks(chunks)

	assert result.shape == (55, 1536)
	assert mock_openai_client.embeddings.create.call_count == 3


# ============================================================================
# API Error Handling Tests
# ============================================================================

def test_embed_chunks_handles_api_error(chunk_embedder_with_mock, sample_chunks, mock_openai_client):
	"""Test that API errors are propagated."""
	mock_openai_client.embeddings.create.side_effect = Exception("API Error")

	with pytest.raises(Exception, match="API Error"):
		chunk_embedder_with_mock.embed_chunks(sample_chunks)


def test_embed_chunk_handles_api_error(chunk_embedder_with_mock, sample_chunks, mock_openai_client):
	"""Test that single chunk embedding handles API errors."""
	mock_openai_client.embeddings.create.side_effect = Exception("API Error")

	with pytest.raises(Exception, match="API Error"):
		chunk_embedder_with_mock.embed_chunk(sample_chunks[0])


# ============================================================================
# Embedding Format Tests
# ============================================================================

def test_embedding_dtype_is_float32(chunk_embedder_with_mock, sample_chunks, mock_openai_client):
	"""Test that embeddings are returned as float32."""
	mock_embedding = np.random.randn(1536).tolist()
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=[mock_embedding],
		indices=[0]
	)

	result = chunk_embedder_with_mock.embed_chunk(sample_chunks[0])

	assert result.dtype == np.float32


def test_embeddings_are_normalized(chunk_embedder_with_mock, sample_chunks, mock_openai_client):
	"""Test that embeddings are valid numeric values."""
	mock_embedding = np.random.randn(1536).tolist()
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=[mock_embedding],
		indices=[0]
	)

	result = chunk_embedder_with_mock.embed_chunk(sample_chunks[0])

	# Check no NaN or Inf values
	assert np.all(np.isfinite(result))
	# Check reasonable range (OpenAI embeddings are typically normalized)
	assert np.all(np.abs(result) < 100)  # Loose check


# ============================================================================
# Cost Estimation Tests
# ============================================================================

def test_get_embedding_cost_basic(chunk_embedder_with_mock):
	"""Test basic cost estimation."""
	texts = ["This is a sample text."]  # ~5 tokens
	cost = chunk_embedder_with_mock.get_embedding_cost(texts, cost_per_1k_tokens=0.02)

	assert isinstance(cost, float)
	assert cost > 0
	assert cost < 0.001  # Should be very small for 1 short text


def test_get_embedding_cost_scales_with_text_length(chunk_embedder_with_mock):
	"""Test that cost scales with text length."""
	short_text = ["Short"]
	long_text = ["This is a much longer text " * 20]

	short_cost = chunk_embedder_with_mock.get_embedding_cost(short_text)
	long_cost = chunk_embedder_with_mock.get_embedding_cost(long_text)

	assert long_cost > short_cost


def test_get_embedding_cost_multiple_texts(chunk_embedder_with_mock):
	"""Test cost estimation with multiple texts."""
	texts = [f"Text {i} " * 10 for i in range(10)]
	cost = chunk_embedder_with_mock.get_embedding_cost(texts)

	assert isinstance(cost, float)
	assert cost > 0


def test_get_embedding_cost_zero_texts(chunk_embedder_with_mock):
	"""Test cost estimation with no texts."""
	cost = chunk_embedder_with_mock.get_embedding_cost([])

	assert cost == 0.0


# ============================================================================
# Integration Tests
# ============================================================================

def test_embed_chunks_integration_with_document_chunk(chunk_embedder_with_mock, sample_chunks, mock_openai_client):
	"""Test that embedder correctly extracts content from DocumentChunks."""
	mock_embeddings = [np.random.randn(1536).tolist() for _ in range(len(sample_chunks))]
	mock_openai_client.embeddings.create.return_value = MockEmbeddingResponse(
		embeddings=mock_embeddings,
		indices=list(range(len(sample_chunks)))
	)

	result = chunk_embedder_with_mock.embed_chunks(sample_chunks)

	call_args = mock_openai_client.embeddings.create.call_args
	input_texts = call_args.kwargs["input"]

	# Verify correct texts were sent
	assert len(input_texts) == len(sample_chunks)
	for i, chunk in enumerate(sample_chunks):
		assert input_texts[i] == chunk.content


def test_model_name_constant(chunk_embedder_with_mock):
	"""Test that model name matches OpenAI's text-embedding-3-small."""
	assert chunk_embedder_with_mock.MODEL_NAME == "text-embedding-3-small"
	assert chunk_embedder_with_mock.EMBEDDING_DIMENSION == 1536


def test_multiple_batches_concatenated_correctly(chunk_embedder_with_mock, mock_openai_client):
	"""Test that embeddings from multiple batches are concatenated correctly."""
	# 25 chunks with batch_size=10 = 3 batches (10+10+5)
	chunks = [
		DocumentChunk(content=f"Chunk {i}", source="test.md", chunk_index=i)
		for i in range(25)
	]

	# Track which batch is being processed
	batch_count = [0]

	def mock_embeddings_create(**kwargs):
		batch_count[0] += 1
		inputs = kwargs.get("input")
		batch_size = len(inputs)
		# Different embedding for each batch to verify concatenation
		embeddings = [
			[float(batch_count[0])] * 1536 for _ in range(batch_size)
		]
		indices = list(range(batch_size))
		return MockEmbeddingResponse(embeddings=embeddings, indices=indices)

	mock_openai_client.embeddings.create.side_effect = mock_embeddings_create
	embedder = ChunkEmbedder(api_key="test-key", batch_size=10)

	result = embedder.embed_chunks(chunks)

	assert result.shape == (25, 1536)
	# First 10 should be ~1.0, next 10 should be ~2.0, last 5 should be ~3.0
	assert np.allclose(result[0:10, 0], 1.0)
	assert np.allclose(result[10:20, 0], 2.0)
	assert np.allclose(result[20:25, 0], 3.0)
