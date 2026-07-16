# AI Research Assistant (LangChain + RAG)

A simple LLM-powered chatbot that can answer questions about a set of
documents using Retrieval-Augmented Generation (RAG). Built as a way to
learn how LangChain, vector databases, and conversational memory work
together in a real project.

## What it does

- Loads text documents and splits them into chunks
- Converts the chunks into embeddings and stores them in a FAISS vector
  database
- When you ask a question, it retrieves the most relevant chunks and
  passes them to an LLM (OpenAI's GPT models) to generate an answer
- Remembers previous messages in the conversation so you can ask
  follow-up questions
- Uses a custom prompt so the model sticks to the provided context instead
  of making things up

## Tech stack

- Python
- LangChain
- OpenAI API (chat model + embeddings)
- FAISS (vector similarity search)
- Streamlit (optional web UI)

## Project structure

```
ai-research-assistant/
├── main.py                 # CLI chatbot
├── app_streamlit.py        # Optional web UI
├── requirements.txt
├── .env.example
├── data/
│   └── sample_docs/        # Sample .txt files used as the knowledge base
├── src/
│   ├── document_loader.py  # Loads + chunks documents
│   ├── vector_store.py     # Builds/loads the FAISS vector store
│   └── chatbot.py          # RAG chain + conversational memory + prompt
```

## Setup

1. Clone the repo and go into the project folder:
   ```bash
   git clone https://github.com/your-username/ai-research-assistant.git
   cd ai-research-assistant
   ```

2. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate   # on Windows: venv\Scripts\activate
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Add your OpenAI API key:
   - Copy `.env.example` to `.env`
   - Add your key: `OPENAI_API_KEY=your_key_here`

## Usage

Run in the terminal:
```bash
python main.py
```

Or run the web version:
```bash
streamlit run app_streamlit.py
```

The first run will build a vector index from the sample documents in
`data/sample_docs/` (this can take a few seconds). After that, the index
is saved locally in a `vector_store/` folder so it doesn't need to be
rebuilt every time.

You can replace the files in `data/sample_docs/` with your own `.txt`
files to ask questions about different content - just delete the
`vector_store/` folder afterward so it gets rebuilt with the new data.

## Example questions

- "What is the difference between supervised and unsupervised learning?"
- "What is RAG and why is it useful?"
- "Explain what a transformer model does."

## What I learned / what this covers

- How to chunk and embed documents for semantic search
- How retrieval works with vector similarity search (FAISS)
- Prompt engineering: writing a prompt template that constrains the model
  to answer from context
- Adding conversational memory so the chatbot handles follow-up questions
- Wiring all of this together using LangChain's `ConversationalRetrievalChain`

## Possible improvements

- Support for PDF and Word documents, not just `.txt`
- Swap FAISS for a hosted vector DB (e.g. Pinecone or Chroma) for larger
  document sets
- Add citation highlighting so the exact source sentence is shown
- Deploy the Streamlit app so it's publicly accessible

## License

This project is for educational purposes.
