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


## Testing:

```
uv run pytest
```

References: 
- Bashi Smith https://www.youtube.com/watch?v=6RADVVSDZK8
- Bashi Smith https://drive.google.com/drive/u/0/folders/1juyW1jEWgVNw12la8twx53PhwMhkrnK3 pages 16 - 19