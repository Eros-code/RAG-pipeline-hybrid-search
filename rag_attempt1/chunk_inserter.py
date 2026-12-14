import chromadb
import logging
from typing import Optional
from models.models import DocumentChunk
from rag_attempt1.chunk_embedder import ChunkEmbedder
from rag_attempt1.chunk_deduplicator import ChunkDeduplicator
from rank_bm25 import BM25Okapi
import numpy as np

logger = logging.getLogger(__name__)


class ChunkInserter:
	"""Insert deduplicated and embedded chunks into ChromaDB with parallel BM25 indexing."""

	def __init__(
		self,
		collection: chromadb.Collection,
		embedder: ChunkEmbedder,
		deduplicator: Optional[ChunkDeduplicator] = None,
		build_bm25: bool = True
	):
		"""
		Initialize ChunkInserter.

		Args:
			collection: ChromaDB collection to insert chunks into.
			embedder: ChunkEmbedder instance for embedding chunks.
			deduplicator: ChunkDeduplicator instance (creates default if None).
			build_bm25: Whether to build BM25 index after insertion.
		"""
		self.collection = collection
		self.embedder = embedder
		self.deduplicator = deduplicator or ChunkDeduplicator()
		self.build_bm25 = build_bm25
		self.bm25_index: Optional[BM25Okapi] = None

	@staticmethod
	def _make_chunk_id(source: str, chunk_index: int) -> str:
		"""Generate a unique chunk ID."""
		return f"{source}_{chunk_index}"

	def insert_chunks(self, chunks: list[DocumentChunk]) -> dict:
		"""
		Insert chunks after deduplication and embedding.

		Pipeline:
		  1. Exact string deduplication
		  2. Embed chunks
		  3. Semantic similarity deduplication
		  4. Store in ChromaDB
		  5. Build BM25 index

		Args:
			chunks: DocumentChunks to insert.

		Returns:
			Dict with keys:
			  - chunk_ids: List of inserted chunk IDs
			  - duplicates_skipped: List of skipped duplicate IDs
			  - bm25_index: BM25Okapi index (if build_bm25=True)
			  - collection: ChromaDB collection
		"""
		if not chunks:
			logger.warning("No chunks provided for insertion")
			return self._make_response([], [])

		logger.info(f"Starting insertion pipeline for {len(chunks)} chunks")

		# Stage 1: Exact string deduplication
		existing_data = self._fetch_collection_data()
		unique_chunks, exact_duplicates = self.deduplicator.deduplicate_exact_string_chunks(
			chunks, existing_data
		)

		if not unique_chunks:
			logger.info("All chunks were exact duplicates")
			return self._make_response([], exact_duplicates)

		# Stage 2: Embed surviving chunks
		logger.info(f"Embedding {len(unique_chunks)} chunks")
		embeddings = self.embedder.embed_chunks(unique_chunks)

		# Stage 3: Semantic similarity deduplication
		unique_chunks, embeddings, similar_duplicates = self.deduplicator.deduplicate_similar_chunks(
			unique_chunks, embeddings, self.collection
		)

		all_skipped = exact_duplicates + similar_duplicates

		if not unique_chunks:
			logger.info("All remaining chunks were semantic duplicates")
			return self._make_response([], all_skipped)

		# Stage 4: Store in ChromaDB
		logger.info(f"Storing {len(unique_chunks)} chunks in ChromaDB")
		self._upsert_to_chroma(unique_chunks, embeddings)

		# Stage 5: Build BM25 index
		if self.build_bm25:
			self._build_bm25_index()

		# Get final chunk IDs
		final_data = self._fetch_collection_data()
		chunk_ids = final_data.get("ids", [])

		logger.info(f"Insertion complete: {len(chunk_ids)} total chunks, {len(all_skipped)} duplicates skipped")
		return self._make_response(chunk_ids, all_skipped)

	def insert_chunk(self, chunk: DocumentChunk) -> dict:
		"""
		Insert a single chunk (convenience method).

		Args:
			chunk: DocumentChunk to insert.

		Returns:
			Same as insert_chunks()
		"""
		return self.insert_chunks([chunk])

	def _fetch_collection_data(self) -> dict:
		"""Fetch all documents and IDs from collection."""
		if self.collection.count() == 0:
			return {"ids": [], "documents": []}
		return self.collection.get(include=["documents"])

	def _upsert_to_chroma(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None:
		"""Store chunks and embeddings in ChromaDB."""
		if not chunks:
			return

		ids = [self._make_chunk_id(c.source, c.chunk_index) for c in chunks]
		documents = [c.content for c in chunks]
		metadatas = [c.metadata for c in chunks]

		self.collection.upsert(
			ids=ids,
			documents=documents,
			embeddings=embeddings.tolist(),
			metadatas=metadatas
		)

		logger.info(f"Upserted {len(chunks)} chunks to ChromaDB")

	def _build_bm25_index(self) -> None:
		"""Build BM25 index from all documents in collection."""
		data = self._fetch_collection_data()
		all_docs = data.get("documents", [])

		if not all_docs:
			logger.warning("No documents to build BM25 index from")
			self.bm25_index = None
			return

		tokenized = [doc.lower().split() for doc in all_docs]
		self.bm25_index = BM25Okapi(tokenized)
		logger.info(f"Built BM25 index with {len(all_docs)} documents")

	def get_bm25_index(self) -> Optional[BM25Okapi]:
		"""Get the BM25 index."""
		return self.bm25_index

	def sync_indexes(self) -> None:
		"""Verify ChromaDB and BM25 indexes are synchronized."""
		chroma_count = self.collection.count()

		if self.bm25_index is None:
			if chroma_count > 0:
				raise ValueError(
					f"ChromaDB has {chroma_count} chunks but BM25 index is None. "
					"Set build_bm25=True to maintain both indexes."
				)
			return

		bm25_count = self.bm25_index.corpus_size

		if chroma_count != bm25_count:
			raise ValueError(
				f"Index mismatch: ChromaDB has {chroma_count} chunks, BM25 has {bm25_count} chunks. "
				"Rebuild the BM25 index."
			)

		logger.info(f"✓ Indexes synced: {chroma_count} chunks")

	def _make_response(self, chunk_ids: list[str], duplicates_skipped: list[str]) -> dict:
		"""Format insertion response."""
		return {
			"chunk_ids": chunk_ids,
			"duplicates_skipped": duplicates_skipped,
			"bm25_index": self.bm25_index,
			"collection": self.collection
		}