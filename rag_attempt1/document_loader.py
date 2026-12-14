import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List
from bs4 import BeautifulSoup
from langchain_docling import DoclingLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter
from rag_attempt1.chunking_strategy import ChunkingStrategy

logger = logging.getLogger(__name__)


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


class DocumentLoader:
	"""Load and normalize documents from multiple formats (PDF, HTML, Markdown, Text)."""

	SUPPORTED_FORMATS = {".pdf", ".html", ".md", ".txt", ".markdown"}

	def __init__(
		self,
		chunk_size: int = 1024,
		chunk_overlap: int = 128,
		chunking_strategy: str = "structure",
		embedding_model=None,
	):
		"""Initialize loader with chunking parameters."""
		self.chunk_size = chunk_size
		self.chunk_overlap = chunk_overlap
		self.markdown_splitter = MarkdownHeaderTextSplitter(
			headers_to_split_on=[
				("#", "H1"),
				("##", "H2"),
				("###", "H3"),
			],
		)
		self.chunker = ChunkingStrategy(
			strategy=chunking_strategy,
			chunk_size=chunk_size,
			chunk_overlap=chunk_overlap,
			embedding_model=embedding_model,
		)

	def load(self, file_path: str | Path) -> List[Document]:
		"""Load document and return normalized documents."""
		file_path = Path(file_path)
		if not file_path.exists():
			raise FileNotFoundError(f"File not found: {file_path}")

		suffix = file_path.suffix.lower()
		if suffix not in self.SUPPORTED_FORMATS:
			raise ValueError(f"Unsupported format: {suffix}. Supported: {self.SUPPORTED_FORMATS}")

		if suffix == ".pdf":
			return self._load_pdf(file_path)
		elif suffix == ".html":
			return self._load_html(file_path)
		elif suffix in {".md", ".markdown"}:
			return self._load_markdown(file_path)
		else:  # .txt
			return self._load_text(file_path)

	def _load_pdf(self, file_path: Path) -> List[Document]:
		"""Load PDF using DoclingLoader for better structure preservation."""
		try:
			loader = DoclingLoader(file_path=str(file_path))
			docs = loader.load()

			results = []
			for doc in docs:
				page_num = doc.metadata.get("page_number")
				results.append(Document(
					content=doc.page_content,
					source=file_path.name,
					page_number=page_num,
				))
			return results
		except Exception as e:
			logger.error(f"Failed to load PDF {file_path}: {e}")
			raise

	def _load_html(self, file_path: Path) -> List[Document]:
		"""Load HTML by extracting text from DOM tree, respecting heading hierarchy."""
		try:
			with open(file_path, "r", encoding="utf-8") as f:
				soup = BeautifulSoup(f, "html.parser")

			# Remove script and style tags
			for tag in soup(["script", "style"]):
				tag.decompose()

			results = []
			current_section = None

			# Extract headings and content in order
			for element in soup.find_all(["h1", "h2", "h3", "p", "div", "li"]):
				if element.name in {"h1", "h2", "h3"}:
					current_section = element.get_text(strip=True)
				elif element.name in {"p", "li"}:
					text = element.get_text(strip=True)
					if text:
						results.append(Document(
							content=text,
							source=file_path.name,
							section_heading=current_section,
						))

			return results if results else [Document(content="", source=file_path.name)]
		except Exception as e:
			logger.error(f"Failed to load HTML {file_path}: {e}")
			raise

	def _load_markdown(self, file_path: Path) -> List[Document]:
		"""Load Markdown by parsing headers and splitting on structure."""
		try:
			with open(file_path, "r", encoding="utf-8") as f:
				content = f.read()

			# Use markdown header splitter for structured parsing
			docs = self.markdown_splitter.split_text(content)

			results = []
			for doc in docs:
				results.append(Document(
					content=doc.page_content,
					source=file_path.name,
					section_heading=doc.metadata.get("H1") or doc.metadata.get("H2") or doc.metadata.get("H3"),
					metadata=doc.metadata,
				))
			return results if results else [Document(content=content, source=file_path.name)]
		except Exception as e:
			logger.error(f"Failed to load Markdown {file_path}: {e}")
			raise

	def _load_text(self, file_path: Path) -> List[Document]:
		"""Load plain text and split by common section patterns."""
		try:
			with open(file_path, "r", encoding="utf-8") as f:
				content = f.read()

			# Try to detect section headers (lines in ALL CAPS or numbered sections)
			sections = self._extract_text_sections(content)

			results = []
			for section_heading, section_content in sections:
				# Further split long sections using configured chunking strategy
				chunks = self.chunker.chunk_text(section_content)
				for chunk in chunks:
					if chunk.strip():
						results.append(Document(
							content=chunk,
							source=file_path.name,
							section_heading=section_heading,
						))

			return results if results else [Document(content=content, source=file_path.name)]
		except Exception as e:
			logger.error(f"Failed to load text {file_path}: {e}")
			raise

	@staticmethod
	def _extract_text_sections(content: str) -> List[tuple[str, str]]:
		"""Extract sections from plain text using common heading patterns."""
		# Pattern for lines that look like section headers (ALL CAPS or numbered)
		section_pattern = r"^([A-Z][A-Z\s\-\d]+)\n"
		sections = re.split(section_pattern, content)

		results = []
		for i in range(1, len(sections), 2):
			heading = sections[i].strip() if i < len(sections) else None
			body = sections[i + 1] if i + 1 < len(sections) else ""
			results.append((heading, body))

		return results if results else [(None, content)]

	def load_directory(self, dir_path: str | Path, recursive: bool = True) -> List[Document]:
		"""Load all supported documents from directory."""
		dir_path = Path(dir_path)
		if not dir_path.is_dir():
			raise NotADirectoryError(f"Not a directory: {dir_path}")

		pattern = "**/*" if recursive else "*"
		files = [f for f in dir_path.glob(pattern) if f.is_file() and f.suffix.lower() in self.SUPPORTED_FORMATS]

		all_docs = []
		for file_path in files:
			try:
				docs = self.load(file_path)
				all_docs.extend(docs)
				logger.info(f"Loaded {len(docs)} documents from {file_path.name}")
			except Exception as e:
				logger.warning(f"Skipped {file_path.name}: {e}")

		return all_docs


if __name__ == "__main__":
	logging.basicConfig(level=logging.INFO)
	# Example usage:
	# loader = DocumentLoader()
	# docs = loader.load("path/to/document.pdf")
	# for doc in docs:
	#     print(f"Source: {doc.source}, Section: {doc.section_heading}")
	#     print(doc.content[:100])
	pass

