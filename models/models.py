from dataclasses import dataclass, field
from typing import Optional, TypedDict


@dataclass
class Document:
	"""Normalized document with content and metadata."""
	content: str
	source: str
	section_heading: Optional[str] = None
	page_number: Optional[int] = None
	metadata: dict = None

	def __post_init__(self):
		if self.metadata is None:
			self.metadata = {}
		self.metadata.update({
			"source": self.source,
			"section_heading": self.section_heading,
			"page_number": self.page_number,
		})

@dataclass
class DocumentChunk:
	"""Normalized document chunk with content and metadata.
	
	After initialization, character_count is always set (computed from content length if not provided).
	metadata dict is always present and populated with chunk information.
	"""
	content: str
	source: str
	chunk_index: Optional[int] = None
	section_heading: Optional[str] = None
	chunking_strategy: Optional[str] = None
	character_count: Optional[int] = None
	metadata: Optional[dict] = field(default=None)

	def __post_init__(self):
		"""Compute character_count and populate metadata dict with chunk info."""
		if self.character_count is None:
			self.character_count = len(self.content)
		if self.metadata is None:
			self.metadata = {}
		self.metadata.update({
			"source": self.source,
			"chunk_index": self.chunk_index,
			"section_heading": self.section_heading,
			"chunking_strategy": self.chunking_strategy,
			"character_count": self.character_count,
		})

