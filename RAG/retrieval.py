from chromadb import K, Knn, Search, Rrf
from typing import List, Float, Literal
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_core.runnables import chain

def dense_retrieval(query: str, vector_store: Chroma, k: int = 10):
    docs = vector_store.similarity_search(query, k=k)
    return docs

def sparse_retrieval(query: str, vector_store: Chroma, k: int = 10) -> list[Document]:
    sparse_search = (
        Search()
        .rank(Knn(query=query, key="sparse_bm25", limit=300)) # limit is max no. results to consider for ranking
        .limit(k) # max number of results to return after ranking
        .select(K.DOCUMENT, K.SCORE)
    )

    docs = vector_store.hybrid_search(sparse_search)
    return docs

# Hybrid search with Reciprocal Rank Fusion for combining ranking strategies.

# RRF formula: score = -sum(weight_i / (k + rank_i)) for each ranking strategy
# The negative is used because RRF produces higher scores for better results,
# but Chroma uses ascending order (lower scores = better results).

def hybrid_retrieval(query: str, vector_store: Chroma, k: int = 10, weights: List[Float] = [2.0, 1.0]):
    hybrid_rank = Rrf(
        ranks=[
            Knn(query=query, return_rank=True, limit=300),
            Knn(query=query, key="sparse_bm25", return_rank=True, limit=300),
        ],
        weights=weights,
        k=k,
    )

    hybrid_search = (
        Search()
        .rank(hybrid_rank)
        .limit(k)
        .select(K.DOCUMENT, K.SCORE)
    )

    docs = vector_store.hybrid_search(hybrid_search)
    return docs

def get_retriever_runnable(
    mode: Literal["dense", "sparse", "hybrid"],
    vector_store: Chroma,
    k: int = 10,
    weights: list[float] | None = None,
):
    @chain
    def retrieve(query: str) -> list[Document]:
        if mode == "dense":
            return dense_retrieval(query, vector_store, k=k)
        elif mode == "sparse":
            return sparse_retrieval(query, vector_store, k=k)
        else:
            return hybrid_retrieval(query, vector_store, k=k, weights=weights)

    return retrieve  # This IS a Runnable[str, list[Document]] for LCEL!
