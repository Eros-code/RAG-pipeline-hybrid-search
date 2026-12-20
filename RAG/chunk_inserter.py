from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
import logging
import uuid
from typing import List
from langchain_core.documents import Document
from qdrant_client import QdrantClient

logger = logging.getLogger(__name__)

def get_local_vector_store(client: QdrantClient) -> QdrantVectorStore:
    dense_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
    # Initialize local vector store with dense and sparse embeddings
    logger.info("Initializing local vector store with dense and sparse embeddings.")
    return QdrantVectorStore(
        client=client,
        collection_name="hybrid_collection", # Omit embedding_function to use default
        embedding=dense_embeddings,
        vector_name="dense",
        sparse_embedding=sparse_embeddings,
        sparse_vector_name="sparse_bm25",
        retrieval_mode=RetrievalMode.HYBRID,
    )

def get_vector_store(client: QdrantClient, api_key: str = "", model_name: str = "text-embedding-3-small") -> QdrantVectorStore:
    dense_embeddings = OpenAIEmbeddings(api_key=api_key, model=model_name)
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
    return QdrantVectorStore(
        client=client,
        collection_name="hybrid_collection",
        embedding=dense_embeddings,
        vector_name="dense",
        sparse_embedding=sparse_embeddings,
        sparse_vector_name="sparse_bm25",
        retrieval_mode=RetrievalMode.HYBRID,
    )


def bulk_upload_chunks(
    chunks: List[Document],
    vectorstore: QdrantVectorStore,
    batch_size: int = 128,
) -> None:
    """Bulk-embeds and upserts mixed-metadata chunks into Qdrant in batches."""
    if not chunks:
        logger.warning("No chunks provided for upload.")
        return

    # Track per-file chunk index so deterministic IDs stay stable per document
    file_counters: dict[str, int] = {}
    ids: List[str] = []

    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        idx = file_counters.get(source, 0)
        file_counters[source] = idx + 1

        # Qdrant requires valid UUIDs (or unsigned ints) for point IDs
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}::chunk_{idx}"))
        ids.append(point_id)

    total = len(chunks)
    logger.info(f"Starting bulk upload of {total} chunks in batches of {batch_size}...")

    for start in range(0, total, batch_size):
        end = start + batch_size
        vectorstore.add_documents(
            documents=chunks[start:end],
            ids=ids[start:end],
        )
        logger.info(f"Uploaded chunks {start + 1}–{min(end, total)} / {total}")

    logger.info("Bulk upload complete.")