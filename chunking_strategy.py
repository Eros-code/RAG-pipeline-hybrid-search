import logging
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter

logger = logging.getLogger(__name__)


class ChunkingStrategy:
	SUPPORTED_STRATEGIES = {
		"fixed",
		"recursive",
		"structure",
		"semantic",
	}

	def __init__(
		self,
		strategy: str = "structure",
		chunk_size: int = 1024,
		chunk_overlap: int = 128,
		embedding_model=None,
	):
		if strategy not in self.SUPPORTED_STRATEGIES:
			raise ValueError(
				f"Unsupported chunking strategy: {strategy}"
			)
		self.strategy = strategy
		self.chunk_size = chunk_size
		self.chunk_overlap = chunk_overlap
		self.embedding_model = embedding_model

		self.recursive_splitter = RecursiveCharacterTextSplitter(
			chunk_size=chunk_size,
			chunk_overlap=chunk_overlap,
		)
		self.fixed_splitter = CharacterTextSplitter(
			chunk_size=chunk_size,
			chunk_overlap=chunk_overlap,
		)

	def chunk_text(self, text: str) -> list[str]:
		"""Split text using the configured strategy."""
		if self.strategy == "fixed":
			return self._fixed_chunking(text)
		elif self.strategy == "recursive":
			return self._recursive_chunking(text)
		elif self.strategy == "structure":
			return self._structure_chunking(text)
		elif self.strategy == "semantic":
			return self._semantic_chunking(text)
		else:
			raise ValueError(f"Unsupported chunking strategy: {self.strategy}")

	def _fixed_chunking(self, text: str) -> list[str]:
		"""Split text into fixed-size chunks with overlap."""
		return self.fixed_splitter.split_text(text)

	def _recursive_chunking(self, text: str) -> list[str]:
		"""Split text recursively on logical boundaries."""
		return self.recursive_splitter.split_text(text)

	def _structure_chunking(self, text: str) -> list[str]:
		"""Split on sentence/paragraph boundaries (default strategy)."""
		# Split on double newlines (paragraphs) first, then sentences if needed
		paragraphs = text.split('\n\n')
		chunks = []

		for para in paragraphs:
			if len(para) <= self.chunk_size:
				chunks.append(para)
			else:
				# Further split long paragraphs on sentence boundaries
				sentences = re.split(r'(?<=[.!?])\s+', para)
				current_chunk = ""
				for sentence in sentences:
					if len(current_chunk) + len(sentence) + 1 <= self.chunk_size:
						current_chunk += (" " if current_chunk else "") + sentence
					else:
						if current_chunk:
							chunks.append(current_chunk)
						current_chunk = sentence
				if current_chunk:
					chunks.append(current_chunk)

		return [c.strip() for c in chunks if c.strip()]

	def _semantic_chunking(self, text: str) -> list[str]:
		"""Split based on semantic similarity using embeddings."""
		if not self.embedding_model:
			logger.warning("No embedding model provided for semantic chunking, falling back to recursive")
			return self._recursive_chunking(text)

		# Start with recursive chunks as base
		base_chunks = self.recursive_splitter.split_text(text)

		# For now, return base chunks (full semantic chunking requires batch embeddings)
		# TODO: Implement actual semantic similarity-based merging when embeddings are ready
		logger.info(f"Semantic chunking: produced {len(base_chunks)} chunks")
		return base_chunks

    # TODO: Track which strategy each chunk used.
