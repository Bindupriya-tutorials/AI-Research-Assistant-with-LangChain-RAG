"""
document_loader.py

Loads all .txt files from a folder and splits them into smaller chunks
so they can be embedded and stored in the vector database.
"""

import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents(data_path: str = "data/sample_docs"):
    """
    Reads every .txt file in the given folder and loads it as a LangChain
    Document object.
    """
    documents = []

    for filename in os.listdir(data_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(data_path, filename)
            loader = TextLoader(file_path, encoding="utf-8")
            documents.extend(loader.load())

    print(f"Loaded {len(documents)} document(s) from '{data_path}'")
    return documents


def split_documents(documents, chunk_size: int = 500, chunk_overlap: int = 50):
    """
    Splits documents into smaller overlapping chunks.
    Overlap helps preserve context between chunks so we don't lose meaning
    at the boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks


def load_and_split(data_path: str = "data/sample_docs"):
    docs = load_documents(data_path)
    return split_documents(docs)
