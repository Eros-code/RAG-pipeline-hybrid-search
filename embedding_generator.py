import chromadb
import tiktoken
from dataclasses import dataclass
from typing import Optional
from chromadb.errors import NotFoundError
from concurrent.futures import ThreadPoolExecutor
from rank_bm25 import BM25Okapi
import logging
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

@dataclass
class DocumentChunk:
	"""Normalized document chunk with content and metadata."""
	content: str
	source: str
	chunk_index: Optional[int] = None
	section_heading: Optional[str] = None
	chunking_strategy: Optional[str] = None
	character_count: Optional[int] = None
	metadata: dict = None

	def __post_init__(self):
		if self.character_count is None:
			self.character_count = len(self.content)
		if self.metadata is None:
			self.metadata = {}
		self.metadata.update({
			"source": self.source,
			"chunk_id": self.chunk_index,
			"section_heading": self.section_heading,
			"chunking_strategy": self.chunking_strategy,
			"character_count": self.character_count,
		})

class EmbeddingGenerator:
    def __init__(self, model: str, name: str, client: Optional[chromadb.Client] = None, embedding_function=None):
        self.model = model
        self.name = name
        self.client = client
        self.embedding_function = embedding_function

    # If you don’t specify an embedding function when creating a collection, Chroma will set it to be the DefaultEmbeddingFunction
    def create_collection(self, collection_name: str):
        if not self.client:
            raise ValueError("Chroma client is not initialized.")

        if not self.embedding_function:
            collection = self.client.create_collection(
                name=collection_name
            )
        else:
            collection = self.client.create_collection(
                name=collection_name,
                embedding_function=self.embedding_function
            )
        return collection

    def calculate_token_count(self, text:str, model: str = None) -> int:
        if model is None:
            model = self.model
        encoding = tiktoken.get_encoding(model)
        return len(encoding.encode(text))

    def calculate_embedding_cost(self, text: str, cost_per_token: float, model: str = None) -> float:
        token_count = self.calculate_token_count(text, model)
        return token_count * cost_per_token

    def embed_chunks(self, chunks: list[DocumentChunk]) -> np.ndarray:
        """Batch embed a list of DocumentChunks into a float32 NumPy array."""
        if not chunks:
            return np.empty((0, 0), dtype=np.float32)

        texts = [c.content for c in chunks]
        raw_embeddings = self.embedding_function(texts)  # or self.model.encode(texts)
        return np.asarray(raw_embeddings, dtype=np.float32)


    def deduplicate_exact_string_chunks(
        self, 
        chunks: list[DocumentChunk], 
        collection
    ) -> tuple[list[DocumentChunk], list[str]]:
        """Remove exact string duplicate chunks (intra-batch and vs DB). Returns unique chunks and skipped IDs."""
        if not chunks:
            return [], []

        # Intra-batch exact duplicates are handled by the seen_texts set as we iterate through chunks

        # Only fetch documents (skip metadatas/embeddings to keep memory usage low)
        existing = collection.get(include=["documents"]) if collection.count() > 0 else {"documents": []}
        
        # Build an O(1) lookup set of normalized existing texts
        seen_texts = {
            doc.lower().strip() 
            for doc in (existing.get("documents") or []) 
            if doc
        }

        unique_chunks = []
        duplicates_skipped = []

        logger.info(f"Checking {len(chunks)} chunks for exact duplicates against {len(seen_texts)} existing documents")

        for chunk in chunks:
            chunk_id = f"{chunk.source}_{chunk.chunk_index}"
            normalized = chunk.content.lower().strip()

            if normalized in seen_texts:
                duplicates_skipped.append(chunk_id)
                logger.warning(f"Skipped exact duplicate: {chunk_id}")
            else:
                unique_chunks.append(chunk)
                seen_texts.add(normalized)  # Also prevents intra-batch exact duplicates!
                logger.info(f"Passed exact check: {chunk_id}")

        return unique_chunks, duplicates_skipped


    def deduplicate_similar_chunks(
        self, 
        chunks: list[DocumentChunk], 
        embeddings: np.ndarray, 
        collection, 
        threshold: float = 0.95
    ) -> tuple[list[DocumentChunk], np.ndarray, list[str]]:
        """
        Deduplicate chunks using precomputed embeddings (both intra-batch and vs ChromaDB).
        Returns (unique_chunks, unique_embeddings, skipped_ids).
        """
        if not chunks:
            return [], np.array([]), []

        embeddings = np.asarray(embeddings, dtype=np.float32)
        unique_chunks: list[DocumentChunk] = []
        unique_embeddings: list[np.ndarray] = []
        skipped_ids: list[str] = []

        # Fetch existing embeddings from ChromaDB once for inter-batch comparison
        existing_embeddings = np.array([])
        if collection.count() > 0:
            existing = collection.get(include=["embeddings"])
            raw_existing = existing.get("embeddings")
            if raw_existing is not None and len(raw_existing) > 0:
                existing_embeddings = np.asarray(raw_existing, dtype=np.float32)

        # Pair wise cosine-similarity for intra-batch comparison
        # Precompute intra-batch similarity matrix in one vectorized step
        intra_sim_matrix = cosine_similarity(embeddings)

        # Precompute inter-batch similarity matrix against DB (if DB isn't empty)
        inter_max_sims = None
        if existing_embeddings.size > 0:
            inter_sim_matrix = cosine_similarity(embeddings, existing_embeddings)
            inter_max_sims = np.max(inter_sim_matrix, axis=1)

        kept_indices: list[int] = []

        for i, chunk in enumerate(chunks):
            chunk_id = f"{chunk.source}_{chunk.chunk_index}"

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
            unique_chunks.append(chunk)
            unique_embeddings.append(embeddings[i])

        final_embeddings = np.array(unique_embeddings, dtype=np.float32) if unique_embeddings else np.array([])
        return unique_chunks, final_embeddings, skipped_ids

    
    def insert_chunks(self, chunks: list[DocumentChunk], collection):
        """Embed and index chunks, deduplicating exact and semantic matches first."""
        if not chunks:
            return self._build_index_response(collection, [])

        # 1. Exact string deduplication (free, before embedding)
        chunks, exact_duplicates = self.deduplicate_exact_string_chunks(chunks, collection)
        if not chunks:
            logger.info("All chunks were exact duplicates; nothing new to embed or insert.")
            return self._build_index_response(collection, exact_duplicates)

        # 2. Batch embed surviving chunks once
        embeddings = self.embed_chunks(chunks)

        # 3. Semantic cosine similarity deduplication (matches signature & 3-tuple return)
        unique_chunks, unique_embeddings, similar_duplicates = self.deduplicate_similar_chunks(
            chunks=chunks,
            embeddings=embeddings,
            collection=collection,
            threshold=0.95
        )
        all_skipped = exact_duplicates + similar_duplicates

        # 4. Upsert into ChromaDB WITH precomputed embeddings (prevents re-embedding)
        if unique_chunks:
            ids = [f"{c.source}_{c.chunk_index}" for c in unique_chunks]
            documents = [c.content for c in unique_chunks]
            metadatas = [c.metadata for c in unique_chunks]

            collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=unique_embeddings.tolist(),
                metadatas=metadatas
            )
            logger.info(
                f"Stored {len(unique_chunks)} chunks "
                f"(skipped {len(exact_duplicates)} exact duplicates and {len(similar_duplicates)} similar duplicates)"
            )
        else:
            logger.info("All remaining chunks were semantic duplicates; nothing new to insert.")

        return self._build_index_response(collection, all_skipped)

    def _build_index_response(self, collection, duplicates_skipped: list[str]) -> dict:
        """Build BM25 index across the full collection so sync_indexes() always stays accurate."""
        if collection.count() == 0:
            return {
                "chroma_collection": collection,
                "bm25_index": None,
                "chunk_ids": [],
                "duplicates_skipped": duplicates_skipped
            }

        all_data = collection.get(include=["documents"])
        all_ids = all_data["ids"]
        all_docs = all_data["documents"]

        with ThreadPoolExecutor() as executor:
            tokenized = list(executor.map(lambda d: d.lower().split(), all_docs))
            bm25_index = BM25Okapi(tokenized)

        return {
            "chroma_collection": collection,
            "bm25_index": bm25_index,
            "chunk_ids": all_ids,
            "duplicates_skipped": duplicates_skipped
        }


    def sync_indexes(self, chroma_collection, bm25_data: dict):
        """Verify both indexes have same chunk count."""
        chroma_count = chroma_collection.count()
        bm25_count = len(bm25_data["chunk_ids"])
        assert chroma_count == bm25_count, f"Index mismatch: ChromaDB={chroma_count}, BM25={bm25_count}"
        logger.info(f"✓ Indexes synced: {chroma_count} chunks")

    def get_collection(self, collection_name: str):
        """Retrieve an existing collection by name."""
        try:
            collection = self.client.get_collection(name=collection_name)
            logger.info(f"Retrieved collection: {collection_name}")
            return collection
        except NotFoundError as e:
            logger.error(f"Collection not found: {collection_name}")
            raise