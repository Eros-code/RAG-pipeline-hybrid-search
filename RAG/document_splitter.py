import unicodedata

from langchain_text_splitters import (
    HTMLSectionSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
    Language,
)
import os
import logging

from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

logger = logging.getLogger(__name__)

def semantic_chunker_splitter(documents, api_key: str, model: str = 'text-embedding-3-small'):
    
    embeddings = OpenAIEmbeddings(openai_api_key=api_key, model=model)

    splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="gradient",
        breakpoint_threshold_amount=0.8
    )
    return splitter.split_documents(documents)

    # TODO: Consider using HTMLSemanticPreservingSplitter for html

def recursive_split_markdown(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
        md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
                ("####", "h4"),
            ],
            strip_headers=True,
        )
        sections = md_splitter.split_text(documents[0].page_content)

        # Ensure 'source' metadata is present even if the file was empty
        for section in sections:
            section.metadata.update(documents[0].metadata)

        splitter = RecursiveCharacterTextSplitter.from_language(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            language=Language.MARKDOWN
        )
        return splitter.split_documents(sections)

def recursive_split_html(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
    # Use HTMLSectionSplitter to split HTML content into sections based on headers
    html_splitter = HTMLSectionSplitter(headers_to_split_on=[
        ("h1", "Header 1"),
        ("h2", "Header 2"),
        ("h3", "Header 3"),
    ]
    )
    sections = html_splitter.split_text(documents[0].page_content)

    for section in sections:
        section.metadata.update(documents[0].metadata)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(sections)

def recursive_split_pdf(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
    keep_keys = ["source", "title", "author", "page", "page_label", "page_number", "total_pages", "chunking_strategy"]
    for doc in documents:
        # trim metadata to only keep relevant keys
        doc.metadata = {k: v for k, v in doc.metadata.items() if k in keep_keys}

        # clean PDF ligatures like 'ﬁ' -> 'fi'
        doc.page_content = unicodedata.normalize("NFKC", doc.page_content)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)

def recursive_splitter(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
    for doc in documents:
        source = doc.metadata.get("source", "")
        file_type = os.path.splitext(source)[1]
        doc.metadata.update({"chunking_strategy": "recursive_split"})

    if file_type == ".md":
        return recursive_split_markdown(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    elif file_type == '.html':
        return recursive_split_html(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    elif file_type == '.pdf':
        return recursive_split_pdf(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    return splitter.split_documents(documents)
