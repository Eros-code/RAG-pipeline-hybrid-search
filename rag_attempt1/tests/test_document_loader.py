import pytest
from pathlib import Path
from rag_attempt1.document_loader import DocumentLoader, Document


@pytest.fixture
def loader():
	"""Create a DocumentLoader instance for testing."""
	return DocumentLoader(chunk_size=512, chunk_overlap=64)


@pytest.fixture
def test_docs_dir():
	"""Return path to test documents directory."""
	return Path("tests/test_documents")


def test_document_dataclass():
	"""Test Document dataclass initialization and metadata."""
	doc = Document(
		content="Test content",
		source="test.txt",
		section_heading="Test Section",
		page_number=1,
	)
	assert doc.content == "Test content"
	assert doc.source == "test.txt"
	assert doc.section_heading == "Test Section"
	assert doc.page_number == 1
	assert doc.metadata["source"] == "test.txt"


def test_load_markdown(loader, test_docs_dir):
	"""Test loading Markdown documents with section extraction."""
	md_file = test_docs_dir / "sample.md"
	docs = loader.load(md_file)
	assert len(docs) > 0
	assert all(isinstance(d, Document) for d in docs)
	assert all(d.source == "sample.md" for d in docs)
	# Check that sections are extracted
	assert any(d.section_heading for d in docs)


def test_load_html(loader, test_docs_dir):
	"""Test loading HTML documents with heading tracking."""
	html_file = test_docs_dir / "sample.html"
	docs = loader.load(html_file)
	assert len(docs) > 0
	assert all(isinstance(d, Document) for d in docs)
	assert all(d.source == "sample.html" for d in docs)
	# HTML should extract content from multiple tags
	assert all(len(d.content) > 0 for d in docs)


def test_load_text(loader, test_docs_dir):
	"""Test loading plain text documents with section detection."""
	txt_file = test_docs_dir / "sample.txt"
	docs = loader.load(txt_file)
	assert len(docs) > 0
	assert all(isinstance(d, Document) for d in docs)
	assert all(d.source == "sample.txt" for d in docs)
	# Plain text should respect chunk size limit
	assert all(len(d.content) <= loader.chunk_size * 1.5 for d in docs)


def test_load_pdf(loader, test_docs_dir):
	"""Test loading PDF documents."""
	pdf_file = test_docs_dir / "sample.pdf"

	docs = loader.load(pdf_file)
	assert len(docs) > 0
	assert all(isinstance(d, Document) for d in docs)
	assert all(d.source == "sample.pdf" for d in docs)


def test_unsupported_format(loader, test_docs_dir):
	"""Test that unsupported formats raise ValueError."""
	csv_file = test_docs_dir / "sample.csv"
	with pytest.raises(ValueError, match="Unsupported format"):
		loader.load(csv_file)


def test_file_not_found(loader):
	"""Test that missing files raise FileNotFoundError."""
	with pytest.raises(FileNotFoundError):
		loader.load("nonexistent_file.txt")


def test_load_directory(loader, test_docs_dir):
	"""Test batch loading all documents from a directory."""
	docs = loader.load_directory(test_docs_dir, recursive=False)
	assert len(docs) > 0
	# Should load at least markdown, html, and text files
	sources = {d.source for d in docs}
	assert "sample.md" in sources
	assert "sample.html" in sources
	assert "sample.txt" in sources


def test_metadata_preservation(loader, test_docs_dir):
	"""Test that all metadata is correctly preserved."""
	docs = loader.load(test_docs_dir / "sample.md")
	for doc in docs:
		assert doc.metadata["source"] == "sample.md"
		assert "source" in doc.metadata
		assert "page_number" in doc.metadata
		assert "section_heading" in doc.metadata


def test_content_normalization(loader, test_docs_dir):
	"""Test that all content is normalized to plaintext."""
	for file_name in ["sample.md", "sample.html", "sample.txt"]:
		file_path = test_docs_dir / file_name
		if file_path.exists():
			docs = loader.load(file_path)
			# All content should be non-empty strings
			assert all(isinstance(d.content, str) for d in docs)
			assert all(len(d.content) > 0 for d in docs)
			# No HTML tags should remain
			assert all("<" not in d.content for d in docs)
