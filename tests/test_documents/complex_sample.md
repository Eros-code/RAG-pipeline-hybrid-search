# Advanced Markdown Document for RAG Testing

## Overview

This document contains **complex markdown** with *various* formatting, special characters (café, naïve, Zürich), and international text: 日本語 (Japanese), 中文 (Chinese).

> **Note:** This is a blockquote with special characters: ™, ®, ©, €, £, ¥, émoji 🎯📚✨

---

## Table of Contents
1. [Introduction](#introduction)
2. [Core Concepts](#core-concepts)
3. [Implementation](#implementation)
4. [Advanced Topics](#advanced-topics)

---

## Introduction

The Retrieval-Augmented Generation (RAG) pipeline combines:
- **Large Language Models (LLMs)** for text generation
- **Vector databases** for semantic search
- **Keyword indices** for exact matching

### Key Equation

The hybrid retrieval score is calculated as:

$$\text{score} = \alpha \cdot \text{dense\_score} + (1 - \alpha) \cdot \text{sparse\_score}$$

---

## Core Concepts

### Dense Retrieval
Vectors represent semantic meaning in high-dimensional space:
- Uses sentence-transformers (MiniLM, E5, etc.)
- Captures contextual relationships
- **Pros:** Better semantic understanding
- **Cons:** Requires embedding computation

### Sparse Retrieval
Traditional keyword-based BM25 ranking:
```
score(D, Q) = Σ IDF(qi) * (f(qi, D) * (k1 + 1)) / (f(qi, D) + k1 * (1 - b + b * |D| / avgdl))
```

Where:
| Variable | Meaning |
|----------|---------|
| IDF | Inverse Document Frequency |
| f(qi, D) | Frequency of query term in document |
| k1, b | Tuning parameters |

---

## Implementation

### Python Code Example

```python
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import numpy as np

class HybridRetriever:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", alpha: float = 0.5):
        """Initialize hybrid retriever with dense and sparse components."""
        self.dense_model = SentenceTransformer(model_name)
        self.alpha = alpha
        self.documents = []
        self.bm25 = None
    
    def add_documents(self, docs: list[str]) -> None:
        """Add documents to the retriever."""
        self.documents = docs
        tokenized_docs = [doc.split() for doc in docs]
        self.bm25 = BM25Okapi(tokenized_docs)
    
    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        """Retrieve top-k documents using hybrid approach."""
        # Dense retrieval
        query_embedding = self.dense_model.encode(query)
        doc_embeddings = self.dense_model.encode(self.documents)
        dense_scores = np.dot(doc_embeddings, query_embedding)
        
        # Sparse retrieval
        sparse_scores = self.bm25.get_scores(query.split())
        
        # Hybrid combination
        combined_scores = self.alpha * dense_scores + (1 - self.alpha) * sparse_scores
        top_indices = np.argsort(combined_scores)[::-1][:top_k]
        
        return [(idx, combined_scores[idx]) for idx in top_indices]
```

### Configuration

```yaml
retrieval:
  dense:
    model: "sentence-transformers/all-MiniLM-L6-v2"
    pooling: "mean"
    normalize: true
  sparse:
    algorithm: "BM25"
    tokenizer: "whitespace"
  hybrid:
    alpha: 0.5  # Weight for dense vs sparse (0.5 = equal)
```

---

## Advanced Topics

### Performance Optimization
- **Caching:** Store embeddings to avoid recomputation
- **Quantization:** Reduce embedding dimensionality
- **Indexing:** Use FAISS for fast nearest neighbor search

### Special Characters Test
Currency symbols: ¢ ¥ € £
Mathematical: ∑ ∫ √ ∞ ≈ ≠ ≤ ≥
Arrows: → ← ↑ ↓ ↔
Accents: à á â ã ä å ç è é

### Footnotes and References
[^1]: This is a footnote with citation
[^2]: Another note about implementation details

---

## Conclusion

This comprehensive approach combines the strengths of both dense and sparse retrieval methods, achieving better precision and recall than either method alone. The hybrid RAG pipeline is production-ready for enterprise applications.

**Last Updated:** 2024-12-18
**Version:** 2.1.0
**Status:** ✅ Stable

---

[^1]: See the original paper by Lewis et al. (2020)
[^2]: Performance depends heavily on the choice of embedding model and α parameter tuning
