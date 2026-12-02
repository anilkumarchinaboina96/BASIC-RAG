"""Read the raw documents from the data directory."""

from glob import glob
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from hr_assistant import config

def load_documents(file_path: str = config.DATA_FILE_PATH):
    """Load every text file matched by the specified glob."""
    documents = []

    for matched_path in glob(file_path):
        if Path(matched_path).is_file():
            documents.extend(TextLoader(matched_path, encoding="utf-8").load())

    if not documents:
        raise FileNotFoundError(f"No documents found for pattern: {file_path}")

    return documents