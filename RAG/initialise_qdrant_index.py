import os
from qdrant_client import QdrantClient, models
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import FastEmbedSparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("initialise_qdrant_index")


def _create_hybrid_collection_if_not_exists(
    client: QdrantClient,
    collection_name: str,
    dense_vector_size: int,
) -> None:
    """Creates a Qdrant collection with named dense (cosine) and sparse (BM25) indexes."""
    if not client.collection_exists(collection_name):
        logger.info(f"Creating collection '{collection_name}' with dense vector size {dense_vector_size} and sparse BM25 index")
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=dense_vector_size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse_bm25": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,  # Enables true BM25 IDF weighting
                )
            },
        )
    else:
        logger.info(f"Collection '{collection_name}' already exists")


def initialise_local_qdrant_index():
    url = os.getenv("QDRANT_HOST", "qdrant")
    port = int(os.getenv("QDRANT_PORT", 6333))
    collection_name = "hybrid_collection"

    logger.info(f"Initialising local Qdrant index at {url}:{port}")
    client = QdrantClient(url=url, port=port)

    try:
        logger.info(f"Creating hybrid collection '{collection_name}' if it does not exist")
        _create_hybrid_collection_if_not_exists(
            client=client,
            collection_name=collection_name,
            dense_vector_size=384,
        )
    except Exception as e:
        logger.error(f"Failed to initialise local Qdrant index: {e}")
        raise


def initialise_production_qdrant_index(
    client: QdrantClient,
    api_key: str,
    model_name: str = "text-embedding-3-small",
) -> None:
    collection_name = "hybrid_collection"

    dense_embeddings = OpenAIEmbeddings(api_key=api_key, model=model_name)
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

    # text-embedding-3-small = 1536 dims; text-embedding-3-large = 3072 dims
    vector_size = 3072 if model_name == "text-embedding-3-large" else 1536

    try:
        logger.info(f"Creating hybrid collection '{collection_name}' if it does not exist")
        _create_hybrid_collection_if_not_exists(
            client=client,
            collection_name=collection_name,
            dense_vector_size=vector_size,
        )
    except Exception as e:
        logger.error(f"Failed to initialise production Qdrant index: {e}")
        raise


if __name__ == "__main__":
    if os.getenv("QDRANT_ENV") == "production":
        api_key = os.environ["OPENAI_API_KEY"]
        model_name = os.getenv("OPENAI_MODEL_NAME", "text-embedding-3-small")

        # Works for both self-hosted prod Docker (url="qdrant")
        # and Qdrant Cloud (url="https://qdrant.io", api_key=...)
        client = QdrantClient(
            url=os.getenv("QDRANT_URL", "http://qdrant"),
            api_key=os.getenv("QDRANT_API_KEY"),
        )
        initialise_production_qdrant_index(
            client=client,
            api_key=api_key,
            model_name=model_name,
        )
    else:
        initialise_local_qdrant_index()