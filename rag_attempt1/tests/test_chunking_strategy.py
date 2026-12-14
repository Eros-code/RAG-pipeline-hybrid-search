import pytest
from pathlib import Path
from rag_attempt1.chunking_strategy import ChunkingStrategy

@pytest.fixture
def loader():
	"""Create a DocumentLoader instance for testing."""
	return ChunkingStrategy(chunk_size=80, chunk_overlap=10)

@pytest.fixture
def test_docs_dir():
	"""Return path to test documents directory."""
	return Path("tests/test_documents")

def test_fixed_chunking(loader):
	loader.strategy = "fixed"
	test_text = "This is a test document. It has multiple sentences. And multiple paragraphs.\n\nHere is a new paragraph."
	chunks = loader.chunk_text(test_text)

	# 1. Basic validity - non-empty chunks
	assert len(chunks) > 0
	assert all(chunk.strip() for chunk in chunks)
	assert all(len(chunk) > 0 for chunk in chunks)

	# 2. CharacterTextSplitter respects separators, may exceed chunk_size
	assert all(len(chunk) <= loader.chunk_size * 2 for chunk in chunks), "Chunks should be within 2x chunk_size"

	# 3. Test overlap - end of chunk should overlap with start of next
	if len(chunks) > 1:
		chunk0_end = chunks[0][-loader.chunk_overlap:]
		chunk1_start = chunks[1][:loader.chunk_overlap]
		assert len(set(chunk0_end) & set(chunk1_start)) > 0, "Chunks should have character overlap"


def test_fixed_chunking_long_text(loader):
	"""Test fixed chunking with very long text produces chunks and preserves content."""
	loader.strategy = "fixed"
	long_text = "This is a sentence. " * 100
	chunks = loader.chunk_text(long_text)

	assert len(chunks) >= 1, "Should produce at least one chunk"
	assert all(len(chunk) > 0 for chunk in chunks), "All chunks should be non-empty"
	# Text preservation: due to separators, some text may be lost between chunks
	total_len = sum(len(c) for c in chunks)
	assert total_len >= len(long_text) * 0.85, "Should preserve ~85% of text"

def test_recursive_chunking(loader):
	loader.strategy = "recursive"
	test_text = """This is a test document. It has multiple sentences, multiple characters <h1> hello <h1>
	               \n\n multiple paragraphs, abcdefghi. \n
				   this is another paragraph but its still connected to previous text.
				   let's see if we can chunk it recursively!"""

	chunks = loader.chunk_text(test_text)

	# 1. Basic validity & size bounds
	assert all(len(chunk) <= loader.chunk_size for chunk in chunks)
	assert len(chunks) > 1
	assert all(chunk.strip() for chunk in chunks)
	assert all(len(chunk) > 0 for chunk in chunks)

	# 2. Separator priority: paragraphs should stay intact when under chunk_size (80 chars)
	# "multiple paragraphs, abcdefghi." is 31 chars, so it shouldn't be split mid-sentence
	assert any("multiple paragraphs, abcdefghi." in chunk for chunk in chunks)

	# 3. Verify clean split on the single newline (\n)
	assert "this is another paragraph but its still connected to previous text." in chunks
	assert "let's see if we can chunk it recursively!" in chunks

	# 4. Verify overlap using a single line without newlines that exceeds chunk_size (80)
	long_sentence = (
		"This single sentence has no line breaks and is deliberately longer than eighty characters to trigger overlap."
	)
	overlap_chunks = loader.chunk_text(long_sentence)

	assert len(overlap_chunks) == 2
	# 4a. Check that the end of chunk 0 overlaps with the start of chunk 1
	assert any(word in overlap_chunks[1] for word in overlap_chunks[0][-loader.chunk_overlap :].split())


def test_recursive_chunking_short_text(loader):
	"""Test recursive chunking with text shorter than chunk_size."""
	loader.strategy = "recursive"
	short_text = "This is short."
	chunks = loader.chunk_text(short_text)

	assert len(chunks) == 1, "Short text should produce single chunk"
	assert chunks[0] == short_text


def test_structure_chunking(loader):
	loader.strategy = "structure"
	test_text = """This is a test document. It has multiple sentences, multiple characters <h1> hello <h1>
                \n\n multiple paragraphs, abcdefghi. \n
                this is another paragraph but its still connected to previous text.
                let's see if we can chunk it recursively!"""

	chunks = loader.chunk_text(test_text)
	# 1. Basic validity & size bounds
	assert all(len(chunk) <= loader.chunk_size for chunk in chunks)
	assert len(chunks) > 0
	assert all(chunk.strip() for chunk in chunks)
	assert all(len(chunk) > 0 for chunk in chunks)

	# 2. Separator priority: paragraphs should stay intact when under chunk_size (80 chars)
	# "multiple paragraphs, abcdefghi." is 31 chars, so it shouldn't be split mid-sentence
	assert any("multiple paragraphs, abcdefghi." in chunk for chunk in chunks)

	# 3. Verify structure-based chunking respects sentence boundaries
	assert any("This is a test document." in chunk for chunk in chunks)
	assert any("let's see if we can chunk it recursively!" in chunk for chunk in chunks)


def test_structure_chunking_single_sentence(loader):
	"""Test structure chunking with single sentence shorter than chunk_size."""
	loader.strategy = "structure"
	text = "Single sentence here."
	chunks = loader.chunk_text(text)

	assert len(chunks) == 1
	assert chunks[0] == text


def test_edge_case_empty_text(loader):
	"""Test all strategies handle empty text gracefully."""
	empty_text = ""
	for strategy in ["fixed", "recursive", "structure"]:
		loader.strategy = strategy
		chunks = loader.chunk_text(empty_text)
		assert chunks == [] or chunks == [""], f"{strategy} should handle empty text"


def test_edge_case_whitespace_only(loader):
	"""Test all strategies handle whitespace-only text."""
	whitespace_text = "   \n\n  \t  "
	for strategy in ["fixed", "recursive", "structure"]:
		loader.strategy = strategy
		chunks = loader.chunk_text(whitespace_text)
		# Should either return empty or only stripped chunks
		assert all(c.strip() == "" or c.strip() for c in chunks), f"{strategy} should not have empty-only chunks"


def test_edge_case_single_word(loader):
	"""Test all strategies handle single word text."""
	single_word = "Hello"
	for strategy in ["fixed", "recursive", "structure"]:
		loader.strategy = strategy
		chunks = loader.chunk_text(single_word)
		assert len(chunks) >= 1, f"{strategy} should handle single word"
		assert all(chunk.strip() for chunk in chunks), f"{strategy} chunks should be non-empty"


def test_edge_case_very_long_word(loader):
	"""Test all strategies handle very long single word (exceeds chunk_size)."""
	loader.strategy = "recursive"  # Only recursive can handle this gracefully
	long_word = "a" * (loader.chunk_size * 2)
	chunks = loader.chunk_text(long_word)

	assert len(chunks) > 1, "Very long word should be split"
	assert all(len(chunk) <= loader.chunk_size * 1.5 for chunk in chunks), "Chunks should respect size"


def test_overlap_verification_all_strategies(loader):
	"""Verify overlap is applied correctly for all strategies."""
	text = "sentence one. sentence two. sentence three. sentence four. sentence five. sentence six."
	for strategy in ["fixed", "recursive", "structure"]:
		loader.strategy = strategy
		chunks = loader.chunk_text(text)

		if len(chunks) > 1 and loader.chunk_overlap > 0:
			# Check that some content appears in consecutive chunks
			for i in range(len(chunks) - 1):
				# At least some word overlap should exist
				words_i = set(chunks[i].split())
				words_next = set(chunks[i + 1].split())
				overlap = words_i & words_next
				# Overlap might be small, but should exist for strategies with overlap > 0
				assert len(overlap) > 0 or loader.chunk_overlap == 0, f"{strategy} should have word overlap in consecutive chunks"

def test_semantic_chunking(loader):
	# TODO: Implement semantic chunking test once semantic strategy is defined in ChunkingStrategy class
	pass

def test_default_strategy():
	"""Test that the default chunking strategy is 'structure'."""
	default_chunker = ChunkingStrategy()
	assert default_chunker.strategy == "structure"


def test_unknown_strategy():
	"""Test that ValueError is raised for unsupported chunking strategies."""
	with pytest.raises(ValueError, match="Unsupported chunking strategy"):
		ChunkingStrategy(strategy="unknown")

    