import chromadb
import tiktoken
from dataclasses import dataclass
from typing import Optional
from chromadb.errors import NotFoundError
from concurrent.futures import ThreadPoolExecutor
from rank_bm25 import BM25Okapi
import logging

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

    def deduplicate_chunks(self, chunks: list[DocumentChunk], collection) -> tuple[list[DocumentChunk], list[str]]:
        """Remove near-duplicate chunks (cosine similarity > 0.95). Returns unique chunks and skipped IDs."""

        # Fetch existing documents from the collection to check for duplicates
        existing = collection.get() if collection.count() > 0 else {"documents": [], "ids": []}
        unique_chunks = []
        duplicates_skipped = []

        logger.info(f"Checking {len(chunks)} chunks for duplicates against {len(existing.get('documents', []))} existing documents")

        # Iterate over each chunk and check if it is a duplicate of existing documents
        for chunk in chunks:
            is_duplicate = any(
                chunk.content.lower().strip() == doc.lower().strip()
                for doc in existing.get("documents", [])
            )
            if is_duplicate:
                duplicates_skipped.append(f"{chunk.source}_{chunk.chunk_index}")
                logger.warning(f"Skipped duplicate: {chunk.source}_{chunk.chunk_index}")
            else:
                unique_chunks.append(chunk) 
                logger.info(f"Added unique chunk: {chunk.source}_{chunk.chunk_index}")

        return unique_chunks, duplicates_skipped

    def embed_and_index_chunks(self, chunks: list[DocumentChunk], collection):
        """Embed and index chunks, deduplicating first."""
        unique_chunks, duplicates = self.deduplicate_chunks(chunks, collection)

        # populate list of documents and metadata for upsert into the collection
        ids = [f"{c.source}_{c.chunk_index}" for c in unique_chunks]
        documents = [c.content for c in unique_chunks]
        metadatas = [c.metadata for c in unique_chunks]

        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        logger.info(f"Stored {len(unique_chunks)} chunks (skipped {len(duplicates)} duplicates)")

        # Build BM25 index for the unique documents in parallel using ThreadPoolExecutor
        with ThreadPoolExecutor() as executor:
            tokenized = executor.map(lambda d: d.split(), documents)
            bm25_index = BM25Okapi(list(tokenized))

        return {"chroma_collection": collection, "bm25_index": bm25_index, "chunk_ids": ids, "duplicates_skipped": duplicates}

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