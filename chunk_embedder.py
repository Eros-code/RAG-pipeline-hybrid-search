import logging
import numpy as np
from typing import Union, Optional
from openai import OpenAI
from models.models import DocumentChunk

logger = logging.getLogger(__name__)


class ChunkEmbedder:
	"""Embed document chunks using OpenAI's text-embedding-3-small model."""

	MODEL_NAME = "text-embedding-3-small"
	EMBEDDING_DIMENSION = 1536

	def __init__(self, api_key: Optional[str] = None, batch_size: int = 100):
		"""Initialize ChunkEmbedder with OpenAI client.

		Args:
			api_key: OpenAI API key. If None, uses OPENAI_API_KEY environment variable.
			batch_size: Number of texts to embed in each API call.
		"""
		self.client = OpenAI(api_key=api_key)
		self.batch_size = batch_size
		logger.info(f"ChunkEmbedder initialized with model={self.MODEL_NAME}, batch_size={batch_size}")

	def embed_chunk(self, chunk: DocumentChunk) -> np.ndarray:
		"""Embed a single chunk.

		Args:
			chunk: DocumentChunk to embed.

		Returns:
			NumPy array of shape (1536,) with the embedding vector.
		"""
		embedding = self._embed_texts([chunk.content])[0]
		return embedding

	def embed_chunks(self, chunks: list[DocumentChunk]) -> np.ndarray:
		"""Embed multiple chunks in batches.

		Args:
			chunks: List of DocumentChunks to embed.

		Returns:
			NumPy array of shape (len(chunks), 1536) with embedding vectors.
		"""
		if not chunks:
			return np.empty((0, self.EMBEDDING_DIMENSION), dtype=np.float32)

		texts = [chunk.content for chunk in chunks]
		embeddings = self._embed_texts(texts)
		return np.asarray(embeddings, dtype=np.float32)

	def _embed_texts(self, texts: list[str]) -> list[np.ndarray]:
		"""Batch embed texts using OpenAI API, handling pagination.

		Args:
			texts: List of text strings to embed.

		Returns:
			List of embedding vectors as NumPy arrays.
		"""
		if not texts:
			return []

		all_embeddings = []

		for i in range(0, len(texts), self.batch_size):
			batch = texts[i : i + self.batch_size]
			logger.info(f"Embedding batch {i // self.batch_size + 1}: {len(batch)} texts")

			try:
				response = self.client.embeddings.create(
					model=self.MODEL_NAME,
					input=batch
				)

				# Extract embeddings and sort by index to maintain order
				batch_embeddings = sorted(response.data, key=lambda x: x.index)
				for item in batch_embeddings:
					all_embeddings.append(np.array(item.embedding, dtype=np.float32))

				logger.info(f"Successfully embedded batch, total so far: {len(all_embeddings)}")
			except Exception as e:
				logger.error(f"Error embedding batch: {e}")
				raise

		return all_embeddings

	def get_embedding_cost(self, texts: list[str], cost_per_1k_tokens: float = 0.02) -> float:
		"""Estimate cost for embedding texts based on token count.

		Note: text-embedding-3-small costs approximately $0.02 per 1 million tokens.
		This is a rough estimate using 1 token ≈ 4 characters.

		Args:
			texts: List of texts to estimate cost for.
			cost_per_1k_tokens: Cost per 1,000 tokens (default: $0.02 per 1M = $0.00002 per 1k).

		Returns:
			Estimated cost in dollars.
		"""
		# Rough estimate: 1 token ≈ 4 characters
		total_chars = sum(len(text) for text in texts)
		estimated_tokens = total_chars / 4
		return (estimated_tokens / 1000) * cost_per_1k_tokens