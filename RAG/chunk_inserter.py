from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
import chromadb

def get_local_vector_store(client: chromadb.Client):
    dense_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
    return QdrantVectorStore(
        client=client,
        collection_name="hybrid_collection", # Omit embedding_function to use default
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        create_collection_if_not_exists=False,  # Ensures it attaches strictly to your existing collection
    )

def get_vector_store(client: chromadb.Client, api_key: str = "", model_name: str = "text-embedding-3-small"):
    dense_embeddings = OpenAIEmbeddings(api_key=api_key, model=model_name)
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
    return QdrantVectorStore(
        client=client,
        collection_name="hybrid_collection",
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        create_collection_if_not_exists=False,  # Ensures it attaches strictly to your existing collection
    )

# TODO: Add error handling and logging for failed chunk insertions
# TODO: Add batching for large number of chunks to improve insertion efficiency
def insert_chunks(vector_store: QdrantVectorStore, chunks: list[str]):
    for chunk in chunks:
        vector_store.add_texts([chunk])