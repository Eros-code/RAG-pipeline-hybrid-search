from langchain_text_splitters import ( 
    RecursiveCharacterTextSplitter,
    Language,
)
import os

from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

def semantic_chunker_splitter(documents, api_key: str, model: str = 'text-embedding-3-small'):
    
    embeddings = OpenAIEmbeddings(openai_api_key=api_key, model=model)

    splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="gradient",
        breakpoint_threshold_amount=0.8
    )
    return splitter.split_documents(documents)

def recursive_splitter(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
    for doc in documents:
        source = doc.metadata.get("source", "")
        file_type = os.path.splitext(source)[1]

    if file_type == ".md":
        splitter = RecursiveCharacterTextSplitter.from_language(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            language=Language.MARKDOWN
        )
    elif file_type == '.html':
        splitter = RecursiveCharacterTextSplitter.from_language(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            language=Language.HTML
        )
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    return splitter.split_documents(documents)
