from models.models import DocumentChunk
import numpy as np
import logging
import chromadb
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class ChunkDeduplicator:
	"""Detect and filter duplicate document chunks using exact string matching and semantic similarity."""

	def __init__(self, semantic_similarity_threshold: float = 0.95):
		"""
		Initialize ChunkDeduplicator.

		Args:
			semantic_similarity_threshold: Similarity threshold (0.0-1.0).
				Chunks with similarity > threshold are considered duplicates.
				Higher = stricter (fewer chunks kept), Lower = more permissive.
		"""
		self.SEMANTIC_SIMILARITY_THRESHOLD = semantic_similarity_threshold

	@staticmethod
	def _make_chunk_id(source: str, chunk_index: int) -> str:
		"""Generate a unique chunk ID."""
		return f"{source}_{chunk_index}"

	@staticmethod
	def _collection_has_documents(collection: chromadb.Collection) -> bool:
		"""Check if collection contains any documents."""
		return collection.count() > 0

	def deduplicate_exact_string_chunks(
		self,
		chunks: list[DocumentChunk],
		existing_data: dict
	) -> tuple[list[DocumentChunk], list[str]]:
		"""
		Remove exact string duplicate chunks (intra-batch and vs existing data).

		Args:
			chunks: DocumentChunks to check for duplicates.
			existing_data: Dict with "documents" key containing existing chunk texts.

		Returns:
			Tuple of (unique_chunks, skipped_chunk_ids)
		"""
		if not chunks:
			return [], []

		# Build O(1) lookup set of normalized existing texts
		seen_texts = {
			doc.lower().strip()
			for doc in (existing_data.get("documents") or [])
			if doc
		}

		unique_chunks = []
		duplicates_skipped = []

		logger.info(f"Checking {len(chunks)} chunks for exact duplicates against {len(seen_texts)} existing documents")

		for chunk in chunks:
			chunk_id = self._make_chunk_id(chunk.source, chunk.chunk_index)
			normalized = chunk.content.lower().strip()

			if normalized in seen_texts:
				duplicates_skipped.append(chunk_id)
				logger.warning(f"Skipped exact duplicate: {chunk_id}")
			else:
				unique_chunks.append(chunk)
				seen_texts.add(normalized)
				logger.info(f"Passed exact check: {chunk_id}")

		return unique_chunks, duplicates_skipped

	def _fetch_existing_embeddings(self, collection: chromadb.Collection) -> np.ndarray:
		"""Fetch existing embeddings from collection for comparison."""
		if not self._collection_has_documents(collection):
			return np.array([])

		existing = collection.get(include=["embeddings"])
		raw_existing = existing.get("embeddings")
		if raw_existing is None or len(raw_existing) == 0:
			return np.array([])

		return np.asarray(raw_existing, dtype=np.float32)

	def _compute_similarity_matrices(
		self,
		embeddings: np.ndarray,
		existing_embeddings: np.ndarray
	) -> tuple[np.ndarray, np.ndarray | None]:
		"""
		Compute intra-batch and inter-batch similarity matrices.

		Returns:
			Tuple of (intra_sim_matrix, inter_max_sims or None)
		"""
		# Intra-batch: compare new chunks against each other
		intra_sim_matrix = cosine_similarity(embeddings)

		# Inter-batch: compare new chunks against existing, return max similarity for each new chunk
		inter_max_sims = None
		if existing_embeddings.size > 0:
			inter_sim_matrix = cosine_similarity(embeddings, existing_embeddings)
			inter_max_sims = np.max(inter_sim_matrix, axis=1)

		return intra_sim_matrix, inter_max_sims

	def _filter_duplicates_by_similarity(
		self,
		chunks: list[DocumentChunk],
		intra_sim_matrix: np.ndarray,
		inter_max_sims: np.ndarray | None,
		threshold: float
	) -> tuple[list[int], list[str]]:
		"""
		Identify non-duplicate chunk indices and skipped IDs.

		Returns:
			Tuple of (kept_indices, skipped_chunk_ids)
		"""
		kept_indices: list[int] = []
		skipped_ids: list[str] = []

		for i, chunk in enumerate(chunks):
			chunk_id = self._make_chunk_id(chunk.source, chunk.chunk_index)

			# 1. Check against existing documents in ChromaDB
			if inter_max_sims is not None and inter_max_sims[i] > threshold:
				skipped_ids.append(chunk_id)
				logger.warning(f"Skipped DB near-duplicate ({inter_max_sims[i]:.3f}): {chunk_id}")
				continue

			# 2. Check against chunks already kept in this batch
			if any(intra_sim_matrix[i, j] > threshold for j in kept_indices):
				skipped_ids.append(chunk_id)
				logger.warning(f"Skipped intra-batch near-duplicate: {chunk_id}")
				continue

			kept_indices.append(i)

		return kept_indices, skipped_ids

	def deduplicate_similar_chunks(
		self,
		chunks: list[DocumentChunk],
		embeddings: np.ndarray,
		collection: chromadb.Collection,
		threshold: float | None = None
	) -> tuple[list[DocumentChunk], np.ndarray, list[str]]:
		"""
		Deduplicate chunks using precomputed embeddings (both intra-batch and vs ChromaDB).

		Args:
			chunks: DocumentChunks to check for semantic duplicates.
			embeddings: Precomputed embeddings for each chunk.
			collection: ChromaDB collection with existing embeddings.
			threshold: Similarity threshold (uses default if None).

		Returns:
			Tuple of (unique_chunks, unique_embeddings, skipped_chunk_ids)
		"""
		if threshold is None:
			threshold = self.SEMANTIC_SIMILARITY_THRESHOLD

		if not chunks:
			return [], np.array([]), []

		embeddings = np.asarray(embeddings, dtype=np.float32)

		# Stage 1: Fetch existing embeddings
		existing_embeddings = self._fetch_existing_embeddings(collection)

		# Stage 2: Compute similarity matrices
		intra_sim_matrix, inter_max_sims = self._compute_similarity_matrices(embeddings, existing_embeddings)

		# Stage 3: Identify duplicates by similarity
		kept_indices, skipped_ids = self._filter_duplicates_by_similarity(
			chunks, intra_sim_matrix, inter_max_sims, threshold
		)

		# Build result with kept chunks
		unique_chunks = [chunks[i] for i in kept_indices]
		unique_embeddings = embeddings[kept_indices] if kept_indices else np.array([])

		return unique_chunks, unique_embeddings, skipped_ids