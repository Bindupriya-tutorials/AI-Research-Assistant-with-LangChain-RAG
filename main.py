"""
main.py

Command-line entry point for the AI Research Assistant.
Run this file to start chatting with your documents in the terminal.

Usage:
    python main.py
"""

import os
from dotenv import load_dotenv

from src.document_loader import load_and_split
from src.vector_store import get_or_create_vector_store
from src.chatbot import build_chatbot, ask_question

DATA_PATH = "data/sample_docs"


def main():
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not found. Please add it to a .env file.")
        print("See .env.example for the expected format.")
        return

    print("=" * 60)
    print(" AI Research Assistant (LangChain + RAG)")
    print("=" * 60)

    # Step 1: Load and chunk the documents
    chunks = load_and_split(DATA_PATH)

    # Step 2: Build (or load) the vector store
    vector_store = get_or_create_vector_store(chunks)

    # Step 3: Build the conversational RAG chain
    chain = build_chatbot(vector_store)

    print("\nAssistant is ready! Ask a question about the documents in")
    print(f"'{DATA_PATH}', or type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break

        if not user_input:
            continue

        answer, sources = ask_question(chain, user_input)

        print(f"\nAssistant: {answer}\n")

        if sources:
            source_files = {os.path.basename(doc.metadata.get("source", "unknown")) for doc in sources}
            print(f"(Sources used: {', '.join(source_files)})\n")


if __name__ == "__main__":
    main()
