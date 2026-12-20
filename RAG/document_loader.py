from pathlib import Path
from typing import Optional, List
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)

import logging
logger = logging.getLogger(__name__)

def load_document(file_path: str):
    file_extension = Path(file_path).suffix.lower()

    if not Path(file_path).exists():
        logger.error(f"File not found: {file_path}")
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
        logger.warning(f"Unsupported file type for file: {file_path}")
        raise ValueError(f"Unsupported file type: {file_extension}")

def load_documents_from_folder(folder_path: str) -> List:
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        logger.error(f"Folder not found or is not a directory: {folder_path}")
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    documents = []
    for file_path in folder.iterdir():
        if file_path.is_file():
            try:
                documents.extend(load_document(str(file_path)))
            except ValueError:
                continue
    return documents