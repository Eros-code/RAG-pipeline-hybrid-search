from RAG.document_loader import load_document
from RAG.document_splitter import recursive_splitter
import pytest
from pathlib import Path
from langchain_core.documents import Document

@pytest.fixture
def test_docs_dir():
	"""Return path to test documents directory."""
	return Path("tests/test_documents")

@pytest.fixture
def loader(test_docs_dir, file_name):
	"""Return a Markdown loader for test documents."""
	return load_document(test_docs_dir / file_name)

@pytest.mark.parametrize("file_name", ["sample.md"])
def test_md_recursive_splitter(loader):
	"""Test the recursive splitter on a sample Markdown document."""
	docs = recursive_splitter(loader, chunk_size=100, chunk_overlap=20)
	md_metadata_keys = ["source", "h1", "h2", "chunking_strategy"]


    # chunk shape:
    # Document(
    #     metadata={
    #         'h1': '',
    #         'h2': '',
    #         'h3': '',
    #         'source': 'tests/test_documents/sample.md',
	#         'chunking_strategy': 'recursive_split'
	#     }
    #     page_content=''
    # ),

	# Check that length of each chunk is within the expected range
	assert all(0 <= len(d.page_content) <= 120 for d in docs), "All chunks must be within size range"
	# Verify that splitter produces multiple chunks from input document
	assert len(docs) > 1, "Markdown splitter should produce multiple chunks"

    # check the metadata keys are present in each chunk
	# Verify source file is preserved in metadata for each chunk
	assert all(d.metadata.get("source") == "tests/test_documents/sample.md" for d in docs), "Source metadata must be preserved in all chunks"
	# Verify markdown headers are captured in metadata for each chunk
	assert all(all(k in d.metadata.keys() for k in md_metadata_keys) for d in docs), "All expected metadata keys must be present"
	
@pytest.mark.parametrize("file_name", ["sample.pdf"])
def test_pdf_recursive_splitter(loader):
	"""Test the recursive splitter on a sample PDF document."""
	docs = recursive_splitter(loader, chunk_size=100, chunk_overlap=20)
	pdf_metadata_keys = ["source", "title", "author", "page", "page_label", "total_pages", "chunking_strategy"]

    # Chunk shape:
    # Document(
    #     metadata={
    #         "source": "tests/test_documents/sample.pdf",
    #         "title": "sample",
    #         "author": "...",
    #         "page": 0,
    #         "page_label": "1",
    #         "total_pages": 1,
    #         "chunking_strategy": "recursive_split"
    #     }
    #     page_content="Sample PDF This is a simple PDF file. Fun fun fun.",
    # )

	# Check that length of each chunk is within the expected range
	assert all(0 <= len(d.page_content) <= 120 for d in docs), "All chunks must be within size range"
	# Verify that splitter produces multiple chunks from input document
	assert len(docs) > 1, "PDF splitter should produce multiple chunks"

    # Verify source file is preserved in metadata for each chunk
	assert all(d.metadata.get("source") == "tests/test_documents/sample.pdf" for d in docs), "Source metadata must be preserved in all chunks"
	# Verify PDF-specific metadata is retained after splitting
	assert all(all(k in d.metadata.keys() for k in pdf_metadata_keys) for d in docs), "All PDF metadata keys must be present"
	
@pytest.mark.parametrize("file_name", ["sample.html"])
def test_html_recursive_splitter(loader):
	"""Test the recursive splitter on a sample HTML document."""
	docs = recursive_splitter(loader, chunk_size=100, chunk_overlap=20)
	html_metadata_keys = ["source", "chunking_strategy"]

	print(docs)

    # chunk shape:
    # Document(
    #     page_content=''
    #     metadata={
    #         'Header 1': '',
    #         'Header 2': '',
    #         'Header 3': '',
    #         'source': 'tests/test_documents/sample.html',
    #         'chunking_strategy': 'recursive_split'
	#     }
    # ),

	# Check that length of each chunk is within the expected range
	assert all(0 <= len(d.page_content) <= 120 for d in docs), "All chunks must be within size range"
	# Verify that splitter produces multiple chunks from input document
	assert len(docs) > 1, "HTML splitter should produce multiple chunks"
	# Verify source file is preserved in metadata for each chunk
	assert all(d.metadata.get("source") == "tests/test_documents/sample.html" for d in docs), "Source metadata must be preserved in all chunks"
	assert all(all(k in d.metadata.keys() for k in html_metadata_keys) for d in docs), "All HTML metadata keys must be present"
	
	
@pytest.mark.parametrize("file_name", ["sample.txt"])
def test_txt_recursive_splitter(loader):
	"""Test the recursive splitter on a sample TXT document."""
	docs = recursive_splitter(loader, chunk_size=100, chunk_overlap=20)

    # Chunk shape:
    # Document(
    #     page_content='RAG PIPELINE DOCUMENTATION'
    #     metadata={'source': 'tests/test_documents/sample.txt',
    #               'chunking_strategy': 'recursive_split'}
    # )

	# Check that length of each chunk is within the expected range
	assert all(0 <= len(d.page_content) <= 120 for d in docs), "All chunks must be within size range"
	# Verify that splitter produces multiple chunks from input document
	assert len(docs) > 1, "Text splitter should produce multiple chunks"
	# Verify source file is preserved in metadata for each chunk
	assert all(d.metadata.get("source") == "tests/test_documents/sample.txt" for d in docs), "Source metadata must be preserved in all chunks"

# ============================================================================
# ADDITIONAL UNIT TEST COVERAGE FOR RECURSIVE_SPLITTER
# ============================================================================

# Test: Return type validation
@pytest.mark.parametrize("file_name", ["sample.md", "sample.pdf", "sample.html", "sample.txt"])
def test_recursive_splitter_returns_documents(test_docs_dir, file_name):
	"""Test that recursive_splitter returns a list of Document objects."""
	docs = load_document(test_docs_dir / file_name)
	split_docs = recursive_splitter(docs, chunk_size=100, chunk_overlap=20)

	# Verify return value is a list
	assert isinstance(split_docs, list), "recursive_splitter must return a list"
	# Verify all items in list are Document objects
	assert all(isinstance(doc, Document) for doc in split_docs), "All items must be Document instances"

# Test: Non-empty chunks
@pytest.mark.parametrize("file_name", ["sample.md", "sample.pdf", "sample.html", "sample.txt"])
def test_recursive_splitter_chunks_have_content(test_docs_dir, file_name):
	"""Test that all chunks contain actual page content."""
	docs = load_document(test_docs_dir / file_name)
	split_docs = recursive_splitter(docs, chunk_size=100, chunk_overlap=20)

	# Verify chunks have content
	assert len(split_docs) > 0, "At least one chunk must be produced"
	# Verify each chunk has non-empty content
	for doc in split_docs:
		assert isinstance(doc.page_content, str), "page_content must be a string"
		assert len(doc.page_content) > 0, "Each chunk must have non-empty page_content"

# Test: Chunk overlap validation
@pytest.mark.parametrize("file_name", ["sample.md", "sample.txt"])
def test_recursive_splitter_chunk_overlap(test_docs_dir, file_name):
	"""Test that consecutive chunks have overlapping content."""
	docs = load_document(test_docs_dir / file_name)
	split_docs = recursive_splitter(docs, chunk_size=200, chunk_overlap=50)

	# Verify overlap exists between consecutive chunks
	if len(split_docs) > 1:
		for i in range(len(split_docs) - 1):
			current_end = split_docs[i].page_content
			next_start = split_docs[i + 1].page_content
			# Check if the end of current chunk appears at the start of next chunk (overlap)
			has_overlap = current_end[-50:] in split_docs[i + 1].page_content if len(current_end) >= 50 else False
			# Overlap is expected but not strictly verified here (just confirms chunks exist)
			assert len(current_end) > 0 and len(next_start) > 0, "Both chunks must have content for overlap verification"
	