import logging
import numpy as np
from dataclasses import dataclass
from typing import Optional
from chromadb.api.types import EmbeddingFunction
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


class BM25EmbeddingWrapper(EmbeddingFunction):
	"""Wraps BM25 scores as embeddings for ChromaDB compatibility."""

	def __init__(self, documents: list[str]):
		"""Initialize with documents to build BM25 index."""
		if documents:
			tokenized = [doc.lower().split() for doc in documents]
			self.bm25 = BM25Okapi(tokenized)
		else:
			self.bm25 = None

	def __call__(self, input):
		"""Return BM25 scores as single-dimension embeddings."""
		if self.bm25 is None:
			if isinstance(input, str):
				return [[0.0]]
			else:
				return [[0.0] for _ in input]

		if isinstance(input, str):
			query_tokens = input.lower().split()
			scores = self.bm25.get_scores(query_tokens)
			return [[float(s)] for s in scores]
		else:
			results = []
			for query in input:
				query_tokens = query.lower().split()
				scores = self.bm25.get_scores(query_tokens)
				results.append([float(s) for s in scores])
			return results


@dataclass
class RetrievalResult:
	"""Result from hybrid retrieval."""
	chunk_id: str
	content: str
	source: str
	section_heading: Optional[str]
	dense_score: float
	sparse_score: float
	hybrid_score: float
	metadata: dict = None


class HybridRetrievalEngine:
	"""Hybrid retrieval combining dense (vector) and sparse (BM25) search via ChromaDB."""

	def __init__(self, dense_collection, sparse_collection):
		"""
		Initialize retrieval engine with two ChromaDB collections.
		
		Args:
			dense_collection: ChromaDB collection with dense vector embeddings
			sparse_collection: ChromaDB collection with BM25 embeddings
		"""
		self.dense_collection = dense_collection
		self.sparse_collection = sparse_collection

	def dense_retrieve(self, query: str, top_k: int = 10) -> dict:
		"""Retrieve using vector similarity (dense embeddings)."""
		try:
			results = self.dense_collection.query(
				query_texts=[query],
				n_results=top_k,
				include=["documents", "metadatas", "distances"]
			)
			logger.info(f"Dense retrieval returned {len(results['ids'][0]) if results['ids'] else 0} results")
			return results
		except Exception as e:
			logger.error(f"Dense retrieval failed: {e}")
			return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

	def sparse_retrieve(self, query: str, top_k: int = 10) -> dict:
		"""Retrieve using BM25 keyword matching via ChromaDB."""
		try:
			results = self.sparse_collection.query(
				query_texts=[query],
				n_results=top_k,
				include=["documents", "metadatas", "distances"]
			)
			logger.info(f"Sparse retrieval returned {len(results['ids'][0]) if results['ids'] else 0} results")
			return results
		except Exception as e:
			logger.error(f"Sparse retrieval failed: {e}")
			return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

	def rrf_merge(self, dense_results: dict, sparse_results: dict,
	              weights: tuple = (0.5, 0.5), rrf_k: float = 60.0,
	              top_k: int = 10) -> dict:
		"""
		Merge dense and sparse results using weighted Reciprocal Rank Fusion (RRF).
		
		Formula:
		  dense_rrf = 1 / (rank_dense + rrf_k)
		  sparse_rrf = 1 / (rank_sparse + rrf_k)
		  final_score = weights[0] * dense_rrf + weights[1] * sparse_rrf
		"""
		if sum(weights) != 1.0:
			logger.warning(f"Weights {weights} don't sum to 1.0, normalizing")
			total = sum(weights)
			weights = (weights[0] / total, weights[1] / total)

		merged_scores = {}

		# Add dense retrieval scores with RRF and weighting
		if dense_results.get("ids") and len(dense_results["ids"]) > 0:
			dense_ids = dense_results["ids"][0]
			dense_distances = dense_results.get("distances", [[]])[0]
			dense_sims = [1 - d for d in dense_distances]

			for rank, (chunk_id, sim) in enumerate(zip(dense_ids, dense_sims)):
				rrf_score = 1 / (rank + 1 + rrf_k)
				weighted_rrf = weights[0] * rrf_score
				merged_scores[chunk_id] = merged_scores.get(chunk_id, {})
				merged_scores[chunk_id]["dense_score"] = sim
				merged_scores[chunk_id]["dense_weighted_rrf"] = weighted_rrf

		# Add sparse retrieval scores with RRF and weighting
		if sparse_results.get("ids") and len(sparse_results["ids"]) > 0:
			sparse_ids = sparse_results["ids"][0]
			sparse_distances = sparse_results.get("distances", [[]])[0]
			sparse_sims = [1 - d for d in sparse_distances]

			for rank, (chunk_id, sim) in enumerate(zip(sparse_ids, sparse_sims)):
				rrf_score = 1 / (rank + 1 + rrf_k)
				weighted_rrf = weights[1] * rrf_score
				merged_scores[chunk_id] = merged_scores.get(chunk_id, {})
				merged_scores[chunk_id]["sparse_score"] = sim
				merged_scores[chunk_id]["sparse_weighted_rrf"] = weighted_rrf

		# Calculate hybrid scores and sort
		hybrid_ranked = []
		for chunk_id, scores in merged_scores.items():
			dense_weighted = scores.get("dense_weighted_rrf", 0)
			sparse_weighted = scores.get("sparse_weighted_rrf", 0)
			hybrid_score = dense_weighted + sparse_weighted
			hybrid_ranked.append({
				"chunk_id": chunk_id,
				"dense_score": scores.get("dense_score", 0),
				"sparse_score": scores.get("sparse_score", 0),
				"hybrid_score": hybrid_score
			})

		# Sort by hybrid score descending
		hybrid_ranked.sort(key=lambda x: x["hybrid_score"], reverse=True)
		return {"ranked": hybrid_ranked[:top_k]}

	def hybrid_retrieve(self, query: str, top_k: int = 10,
	                   weights: tuple = (0.5, 0.5)) -> list:
		"""
		Retrieve using hybrid search (dense + sparse with weighted RRF merging).
		
		Args:
			query: User query string
			top_k: Number of results to return
			weights: Tuple of (dense_weight, sparse_weight) for RRF weighting
		
		Returns:
			List of RetrievalResult objects ranked by hybrid score
		"""
		logger.info(f"Hybrid retrieval for query: '{query}' with weights {weights}")

		dense_results = self.dense_retrieve(query, top_k=top_k * 2)
		sparse_results = self.sparse_retrieve(query, top_k=top_k * 2)

		merged = self.rrf_merge(dense_results, sparse_results,
		                        weights=weights, top_k=top_k)

		results = []
		for item in merged["ranked"]:
			chunk_id = item["chunk_id"]
			try:
				doc_data = self.dense_collection.get(ids=[chunk_id], include=["documents", "metadatas"])
				if doc_data["ids"]:
					content = doc_data["documents"][0]
					metadata = doc_data["metadatas"][0] if doc_data["metadatas"] else {}

					result = RetrievalResult(
						chunk_id=chunk_id,
						content=content,
						source=metadata.get("source", "unknown"),
						section_heading=metadata.get("section_heading"),
						dense_score=item["dense_score"],
						sparse_score=item["sparse_score"],
						hybrid_score=item["hybrid_score"],
						metadata=metadata
					)
					results.append(result)
			except Exception as e:
				logger.warning(f"Failed to fetch full content for {chunk_id}: {e}")

		logger.info(f"Hybrid retrieval returned {len(results)} results")
		return results
