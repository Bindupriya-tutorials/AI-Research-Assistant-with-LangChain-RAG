"""
chatbot.py

This is the core of the AI Research Assistant. It combines:
- Retrieval: pulling relevant chunks from the vector store based on the query
- Prompt engineering: a custom prompt template that tells the LLM how to behave
- Conversational memory: keeping track of chat history so follow-up questions
  make sense (e.g. "what about the second one?")
"""

from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate


# Custom prompt template - this is where prompt engineering happens.
# We tell the model exactly how to use the retrieved context and how to
# behave when it doesn't know the answer.
QA_PROMPT_TEMPLATE = """You are a helpful AI research assistant. Use the
following pieces of context to answer the user's question as clearly and
accurately as possible.

If you don't know the answer based on the context provided, just say that
you don't have enough information to answer - do not try to make up an
answer.

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Helpful Answer:"""


def build_chatbot(vector_store, model_name: str = "gpt-4o-mini", temperature: float = 0.2):
    """
    Builds and returns a ConversationalRetrievalChain that combines the
    retriever (vector store) with the LLM and conversational memory.
    """

    llm = ChatOpenAI(model=model_name, temperature=temperature)

    # k=3 means we retrieve the top 3 most relevant chunks for each question
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # ConversationBufferMemory keeps track of the full chat history so the
    # chatbot can understand follow-up questions in context.
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        input_key="question",
        output_key="answer",
        return_messages=False,
    )

    prompt = PromptTemplate(
        template=QA_PROMPT_TEMPLATE,
        input_variables=["context", "chat_history", "question"],
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt},
        return_source_documents=True,
    )

    return chain


def ask_question(chain, question: str):
    """
    Sends a question to the chatbot chain and returns the answer along with
    the source document chunks that were used to generate it.
    """
    result = chain.invoke({"question": question})

    answer = result["answer"]
    sources = result.get("source_documents", [])

    return answer, sources
