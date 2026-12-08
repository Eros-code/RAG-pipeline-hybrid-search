# RAG-pipeline-hybrid-search
A production-grade Retrieval-Augmented Generation system that ingests a company’s internal documentation, indexes it with both dense vector and sparse keyword search, retrieves the most relevant context for any question, and generates grounded answers with inline source citations.

## Requirements:
- docker
- uv

## Tech stack:

| COMPONENT       | TOOL / LIBRARY                | WHY THIS CHOICE?                 |
| :-------------  | :---------------------------  | :------------------------------  |
| Language        | Python 3.11+                  | Ecosystem standard               |
| Embeddings      | OpenAI text-embedding-3-small | Cost-effective, high quality     |
| Vector Store    | ChromaDB or Qdrant            | File-based or containerized      |
| Sparse Search   | BM25 via rank bm25 _          | Keyword matching for exact terms |
| LLM             | GPT-4o or Claude Sonnet       | Strong grounding and citation    |
| Chunking        | LangChain text splitters      | Configurable overlap and size     |
| API             | FastAPI                       | Async-native, production-grade   |
| Containerization| Docker                        | Reproducible deployment          |

## Chunking strategies:

| Strategy | Use Case | Splits On | Speed | Quality | Cost |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fixed** | Fast retrieval when speed > quality | Fixed character boundaries | ⚡ Fastest | ⭐ Low (may break sentences) | 💰 Lowest (fewer embeddings) |
| **Recursive** | General-purpose RAG (default for most cases) | Progressively smaller boundaries (\n\n → \n → . → space) | ⚡⚡ Fast | ⭐⭐⭐ High (respects logic) | 💰 Medium |
| **Structure** | Document-aware retrieval (preserves hierarchy) | Sentence/paragraph boundaries without embeddings | ⚡⚡ Medium | ⭐⭐⭐⭐ Very high (respects semantics) | 💰 Low-Medium |
| **Semantic** | Maximum relevance (best retrieval quality) | Embedding-based similarity clustering | 🐢 Slower | ⭐⭐⭐⭐⭐ Highest (groups by meaning) | 💰💰 Highest (requires embeddings) |

## Retrieval methods:

| Method | Type | Use Case | Speed | Quality | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Dense** | Vector similarity | Semantic/conceptual search | ⚡⚡ Fast | ⭐⭐⭐⭐ High (meaning-based) | Topic relevance, paraphrasing, related concepts |
| **Sparse** | BM25 keyword matching | Exact phrase/term search | ⚡ Fastest | ⭐⭐⭐ Medium (keyword precision) | Exact matches, technical terms, acronyms |
| **Hybrid** (Recommended) | Dense + Sparse (RRF) | Combined semantic + keyword | ⚡⚡ Fast | ⭐⭐⭐⭐⭐ Highest (both signals) | Production RAG, general-purpose search |


**RRF Formula:** `final_score = weights[0] / (rank_dense + rrf_k) + weights[1] / (rank_sparse + rrf_k)`

## Testing:

```
uv run pytest
```

## References:

### Retrieval Methods
- ChromaDB Hybrid Search: https://docs.trychroma.com/guides/improving-retrieval/hybrid-search
- Reciprocal Rank Fusion (RRF): https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
- BM25 Algorithm (Okapi BM25): https://en.wikipedia.org/wiki/Okapi_BM25
- rank-bm25 library: https://github.com/dorianbrown/rank_bm25

### General RAG
- Bashi Smith (Tutorial): https://www.youtube.com/watch?v=6RADVVSDZK8
- Bashi Smith (Resources): https://drive.google.com/drive/u/0/folders/1juyW1jEWgVNw12la8twx53PhwMhkrnK3 (pages 16-19)
