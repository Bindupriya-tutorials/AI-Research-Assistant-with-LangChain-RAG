"""
vector_store.py

Handles turning document chunks into embeddings and storing them in a FAISS
vector index so we can later search for the most relevant chunks for a
given query (this is the "Retrieval" part of RAG).
"""

import os
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

VECTOR_STORE_PATH = "vector_store"


def build_vector_store(chunks, save_path: str = VECTOR_STORE_PATH):
    """
    Creates embeddings for each chunk and saves them into a local FAISS
    index so we don't have to re-embed everything every time we run the app.
    """
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    print("Creating embeddings and building FAISS index... this may take a moment")
    vector_store = FAISS.from_documents(chunks, embeddings)

    vector_store.save_local(save_path)
    print(f"Vector store saved to '{save_path}'")

    return vector_store


def load_vector_store(save_path: str = VECTOR_STORE_PATH):
    """
    Loads a previously saved FAISS index from disk.
    """
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = FAISS.load_local(
        save_path, embeddings, allow_dangerous_deserialization=True
    )
    return vector_store


def get_or_create_vector_store(chunks, save_path: str = VECTOR_STORE_PATH):
    """
    Convenience function: loads the vector store if it already exists on
    disk, otherwise builds a new one from the given chunks.
    """
    if os.path.exists(save_path):
        print("Existing vector store found, loading from disk...")
        return load_vector_store(save_path)

    return build_vector_store(chunks, save_path)
