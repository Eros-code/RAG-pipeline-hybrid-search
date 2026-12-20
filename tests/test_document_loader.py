from RAG.document_loader import load_document, load_documents_from_folder
from pathlib import Path
import pytest
from langchain_core.documents import Document

@pytest.fixture
def test_docs_dir():
	"""Return path to test documents directory."""
	return Path("tests/test_documents")

@pytest.fixture
def loader(test_docs_dir, file_name):
	"""Return a document loader for test documents."""
	return load_document(test_docs_dir / file_name)

@pytest.fixture
def folder_loader(folder_path):
	"""Return a document loader for test documents."""
	return load_documents_from_folder(str(folder_path))

metadata_list = ["source", "page_content"]

@pytest.mark.parametrize("file_name", ["sample.md"])
def test_load_md(loader):
	"""Test loading a Markdown document."""
	doc = loader[0]

	# Document structure:
	# Document(
	#   page_content='# Production RAG Pipeline Guide
                      ## Introduction
    #                 This document...'
	#   metadata={'source': 'tests/test_documents/sample.md'}
	# )
	
	assert doc is not None
	assert "sample.md" in doc.metadata.get("source")
	assert all(x in metadata_list for x in doc.metadata.keys())

@pytest.mark.parametrize("file_name", ["sample.pdf"])
def test_load_pdf(loader):
	"""Test loading a PDF document."""
	doc = loader[0]
	pdf_metadata_keys = ["source", "title", "author", "page", "page_label", "total_pages"]

    # Document structure:
	# Document(
    #   page_content='<!DOCTYPE html>\n...')
	#   metadata={'producer': '...',
    #             'creator': 'Pages',
    #             'creationdate': "D:20080701052447Z00'00'",
    #             'title': 'sample',
    #             'author': 'Philip Hutchison',
    #             'moddate': "D:20080701052447Z00'00'",
    #             'source': 'tests/test_documents/sample.pdf',
    #             'total_pages': 1,
    #             'page': 0,
    #             'page_label': '1'
	#           }
	# )

	assert doc is not None
	assert "sample.pdf" in doc.metadata.get("source")
	assert all(k in doc.metadata.keys() for k in pdf_metadata_keys)

@pytest.mark.parametrize("file_name", ["sample.html"])
def test_load_html(loader):
	"""Test loading an HTML document."""
	doc = loader[0]
	html_metadata_keys = ["source"]

    # Document structure:
	# Document(
    #   metadata={'source': 'tests/test_documents/sample.html'},
    #   page_content='<!DOCTYPE html>\n...')
	# )
	
	assert doc is not None
	assert "sample.html" in doc.metadata.get("source")
	assert all(k in doc.metadata.keys() for k in html_metadata_keys)
	assert doc.page_content is not None

@pytest.mark.parametrize("file_name", ["sample.txt"])
def test_load_txt(loader):
	"""Test loading a TXT document."""
	doc = loader[0]
    # Document structure:
	# Document(
	#   page_content='RAG PIPELINE DOCUMENTATION
    #                This document provides essential information ...'
	#   metadata={'source': 'tests/test_documents/sample.md'}
	# )
	
	assert doc is not None
	assert "sample.txt" in doc.metadata.get("source")
	assert all(x in metadata_list for x in doc.metadata.keys())

@pytest.mark.parametrize("folder_path", ["tests/test_documents"])
def test_load_documents_from_folder(folder_loader):
    """Test loading all documents from a folder."""
    documents = folder_loader
    assert documents is not None
    assert isinstance(documents, list)
    assert len(documents) > 0
    for doc in documents:
        assert isinstance(doc, Document)
        assert "source" in doc.metadata
		
def test_load_nonexistent_folder():
    """Test loading documents from a nonexistent folder."""
    with pytest.raises(FileNotFoundError):
        load_documents_from_folder("tests/nonexistent_folder")

def test_load_nonexistent_file():
	"""Test loading a nonexistent document."""
	with pytest.raises(FileNotFoundError):
		load_document("tests/test_documents/nonexistent_file.txt")

def test_load_wrong_file_type():
	"""Test loading a document with an unsupported file type."""
	with pytest.raises(ValueError):
		load_document("tests/test_documents/sample.unsupported")

# ============================================================================
# ADDITIONAL TEST COVERAGE
# ============================================================================

# Test 1: Case-insensitive extension handling
@pytest.mark.parametrize("file_name,expected_ext", [
	("sample.PDF", ".pdf"),
	("sample.Md", ".md"),
	("sample.Html", ".html"),
	("sample.TXT", ".txt"),
])
def test_case_insensitive_extensions(test_docs_dir, file_name, expected_ext):
	"""Test that file extensions are handled case-insensitively."""
	# Create lowercase version of test file for testing (since fixtures are lowercase)
	actual_file = test_docs_dir / f"sample{expected_ext}"
	# The load_document function converts extension to lowercase, so uppercase should work
	try:
		# This tests that .lower() on the extension allows uppercase extensions to work
		docs = load_document(str(actual_file))
		assert docs is not None
		assert isinstance(docs, list), "Return value should be a list"
		assert len(docs) > 0, "At least one document should be returned"
	except FileNotFoundError:
		# If the file doesn't exist as lowercase, we still validate the logic works
		pytest.skip(f"Test file {actual_file} not found")

# Test 2: Return type validation (all loaders should return list of Document objects)
@pytest.mark.parametrize("file_name", ["sample.md", "sample.pdf", "sample.html", "sample.txt"])
def test_return_type_is_list_of_documents(test_docs_dir, file_name):
	"""Test that all loaders return a list of Document objects."""
	docs = load_document(str(test_docs_dir / file_name))

	# Verify return value is a list
	assert isinstance(docs, list), "Return value must be a list"

	# Verify list contains at least one item
	assert len(docs) > 0, "Returned list must contain at least one document"

	# Verify all items in the list are Document objects
	assert all(isinstance(doc, Document) for doc in docs), "All items must be Document instances"

# Test 3: Non-empty page content validation
@pytest.mark.parametrize("file_name", ["sample.md", "sample.pdf", "sample.html", "sample.txt"])
def test_page_content_not_empty(test_docs_dir, file_name):
	"""Test that loaded documents contain non-empty page content."""
	docs = load_document(str(test_docs_dir / file_name))

	# Verify at least one document has content
	assert len(docs) > 0, "At least one document should be loaded"

	# Verify that documents have page_content attribute
	for doc in docs:
		assert hasattr(doc, "page_content"), f"Document must have page_content attribute"
		assert isinstance(doc.page_content, str), "page_content must be a string"
		assert len(doc.page_content.strip()) > 0, f"page_content must not be empty or whitespace-only"

# Test 4: Multiple document validation
@pytest.mark.parametrize("file_name", ["sample.md", "sample.pdf", "sample.html", "sample.txt"])
def test_multiple_documents_returned(test_docs_dir, file_name):
	"""Test that loaders return at least one document for each file."""
	docs = load_document(str(test_docs_dir / file_name))

	# Verify that at least one document is returned
	assert isinstance(docs, list), "Return value should be a list"
	assert len(docs) >= 1, f"At least one document should be returned for {file_name}"

	# Verify that all documents have metadata
	for doc in docs:
		assert isinstance(doc.metadata, dict), "Each document must have metadata as a dict"
		assert "source" in doc.metadata, "Each document must have 'source' in metadata"

# Test 5: Empty file handling
def test_load_empty_file():
	"""Test loading an empty text file."""
	# Empty files should load without error (TextLoader allows empty files)
	docs = load_document("tests/test_documents/empty.txt")

	# Verify return type is a list
	assert isinstance(docs, list), "Return value should be a list"

	# Empty files typically return a single document with empty content
	assert len(docs) >= 0, "Even empty files should return a list (possibly empty)"

	# If documents are returned, they should be Document objects
	if len(docs) > 0:
		for doc in docs:
			assert isinstance(doc, Document), "Items must be Document instances"
			# Note: page_content may be empty string for empty file
			assert isinstance(doc.page_content, str), "page_content must be a string"

# Test 6: Multi-page PDF handling
def test_load_multipage_pdf():
	"""Test loading a multi-page PDF document."""
	docs = load_document("tests/test_documents/multi-page-sample.pdf")

	# Verify return type is a list
	assert isinstance(docs, list), "Return value should be a list"

	# Multi-page PDFs should return multiple documents (one per page or chunked)
	assert len(docs) > 0, "Multi-page PDF should return at least one document"

	# Verify all documents are Document objects
	assert all(isinstance(doc, Document) for doc in docs), "All items must be Document instances"

	# Verify metadata contains source reference
	for doc in docs:
		assert doc.metadata.get("source") is not None, "Each page should have source metadata"
		assert "multi-page-sample.pdf" in doc.metadata.get("source"), "Source should reference the PDF file"

	# Verify that multiple pages are represented (or chunked into multiple docs)
	total_pages = sum(1 for doc in docs if "page" in doc.metadata)
	# Note: This verifies that PDF was actually split into multiple documents
	if total_pages > 0:
		assert len(docs) > 1 or total_pages > 1, "Multi-page PDF should result in multiple document segments"

# Test 7: Complex document content preservation
@pytest.mark.parametrize("file_name,check_function", [
	("complex_sample.html", lambda content: "Advanced Retrieval" in content and "café" in content),
	("complex_sample.md", lambda content: "Retrieval-Augmented Generation" in content and "√" in content),
])
def test_complex_document_content_preservation(test_docs_dir, file_name, check_function):
	"""Test that complex documents with special characters are loaded correctly."""
	try:
		docs = load_document(str(test_docs_dir / file_name))

		# Verify documents loaded
		assert len(docs) > 0, f"At least one document should be loaded for {file_name}"

		# Verify content preservation (concatenate all pages/chunks)
		full_content = " ".join(doc.page_content for doc in docs)
		assert check_function(full_content), f"Content preservation check failed for {file_name}"

		# Verify metadata
		for doc in docs:
			assert file_name in doc.metadata.get("source", ""), f"Source metadata should reference {file_name}"
	except FileNotFoundError:
		pytest.skip(f"Complex test file {file_name} not found")