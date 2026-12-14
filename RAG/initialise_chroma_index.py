import chromadb
from chromadb import Schema, VectorIndexConfig, SparseVectorIndexConfig, K
from chromadb.utils.embedding_functions import (
    DefaultEmbeddingFunction,
    ChromaBm25EmbeddingFunction,
    OpenAIEmbeddingFunction
)

def initialise_local_chroma_index() -> chromadb.api.models.Collection:
    client = chromadb.Client()

    # Configure both dense (semantic) and sparse BM25 (keyword) indexes
    schema = (
        Schema()
        .create_index(
            config=VectorIndexConfig(
                space="cosine",
                embedding_function=DefaultEmbeddingFunction(),
            )
        )
        .create_index(
            key="sparse_bm25",
            config=SparseVectorIndexConfig(
                source_key=K.DOCUMENT,
                embedding_function=ChromaBm25EmbeddingFunction(),
                bm25=True,
            ),
        )
    )

    # Pass the schema directly (do not pass a separate embedding_function argument)
    collection = client.get_or_create_collection(
        name="hybrid_collection",
        schema=schema,
    )
    return collection

def initialise_production_chroma_index(client: chromadb.Client, api_key: str, model_name: str = "text-embedding-3-small") -> chromadb.api.models.Collection:
    # Configure both dense (semantic) and sparse BM25 (keyword) indexes
    schema = (
        Schema()
        .create_index(
            config=VectorIndexConfig(
                space="cosine",
                embedding_function=OpenAIEmbeddingFunction(api_key=api_key, model_name=model_name),
            )
        )
        .create_index(
            key="sparse_bm25",
            config=SparseVectorIndexConfig(
                source_key=K.DOCUMENT,
                embedding_function=ChromaBm25EmbeddingFunction(),
                bm25=True,
            ),
        )
    )

    # Pass the schema directly (do not pass a separate embedding_function argument)
    collection = client.get_or_create_collection(
        name="hybrid_collection",
        schema=schema,
    )
    return collection