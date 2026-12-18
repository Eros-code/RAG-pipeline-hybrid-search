from pathlib import Path
from typing import Optional, List
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)

def load_document(file_path: str):
    file_extension = Path(file_path).suffix.lower()

    if not Path(file_path).exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if file_extension == ".pdf":
        return PyPDFLoader(file_path).load()
    elif file_extension == ".html":
        return TextLoader(file_path, autodetect_encoding=True).load()
    elif file_extension == ".md":
        return TextLoader(file_path, autodetect_encoding=True).load()
    elif file_extension == ".txt":
        return TextLoader(file_path).load()
    else:
        raise ValueError(f"Unsupported file type: {file_extension}")