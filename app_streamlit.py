"""
app_streamlit.py

Optional web interface for the AI Research Assistant, built with Streamlit.

Run with:
    streamlit run app_streamlit.py
"""

import os
import streamlit as st
from dotenv import load_dotenv

from src.document_loader import load_and_split
from src.vector_store import get_or_create_vector_store
from src.chatbot import build_chatbot, ask_question

DATA_PATH = "data/sample_docs"

load_dotenv()

st.set_page_config(page_title="AI Research Assistant", page_icon="🤖")
st.title("🤖 AI Research Assistant")
st.caption("LLM-powered chatbot using LangChain + Retrieval-Augmented Generation")

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY not found. Please add it to your .env file.")
    st.stop()


@st.cache_resource(show_spinner="Setting up the assistant (loading docs + building index)...")
def load_chain():
    chunks = load_and_split(DATA_PATH)
    vector_store = get_or_create_vector_store(chunks)
    return build_chatbot(vector_store)


chain = load_chain()

# Keep chat history in Streamlit's session state so it persists across reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input
user_question = st.chat_input("Ask something about the documents...")

if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.write(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, sources = ask_question(chain, user_question)
            st.write(answer)

            if sources:
                source_files = sorted({
                    os.path.basename(doc.metadata.get("source", "unknown")) for doc in sources
                })
                st.caption(f"Sources: {', '.join(source_files)}")

    st.session_state.messages.append({"role": "assistant", "content": answer})

with st.sidebar:
    st.header("About")
    st.write(
        "This assistant answers questions using a small set of sample "
        "documents about AI, Machine Learning, and Deep Learning. "
        "It retrieves relevant text chunks and passes them to an LLM "
        "along with the conversation history."
    )
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
