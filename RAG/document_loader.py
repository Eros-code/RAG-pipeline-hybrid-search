from pathlib import Path
from typing import Optional, List
from langchain_community.document_loaders import (
    PyPDFLoader, UnstructuredHTMLLoader,
    TextLoader, UnstructuredMarkdownLoader
)

def load_document(file_path: str):
    file_extension = Path(file_path).suffix.lower()
    if file_extension == ".pdf":
        return PyPDFLoader(file_path).load()
    elif file_extension == ".html":
        return UnstructuredHTMLLoader(file_path).load()
    elif file_extension == ".md":
        return UnstructuredMarkdownLoader(file_path).load()
    elif file_extension == ".txt":
        return TextLoader(file_path).load()
    else:
        raise ValueError(f"Unsupported file type: {file_extension}")