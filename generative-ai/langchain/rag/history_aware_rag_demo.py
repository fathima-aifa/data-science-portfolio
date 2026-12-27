
import streamlit as st

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains import (
    create_retrieval_chain,
    create_history_aware_retriever,
)
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


# 1. Initialize Ollama models
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model="mistral")


# 2. Load the document
document = TextLoader("product-data.txt").load()


# 3. Split the document into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(document)


# 4. Create Chroma vector store
vector_store = Chroma.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever()


# 5. Create history-aware retriever prompt
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant that reformulates follow-up
questions into standalone questions.

Use the chat history and the latest user input to create
a self-contained question.

Do NOT answer the question, only rewrite it."""),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


# 6. Create history-aware retriever
history_aware_retriever = create_history_aware_retriever(
    llm,
    retriever,
    contextualize_q_prompt
)


# 7. Create question-answering prompt
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an assistant for answering questions.

Answer the question using ONLY the information
provided in the context below.

If the answer is not explicitly available in the
context, respond with:
"I don't have that information in the provided documents."

Do not use your general knowledge.
Do not make assumptions or invent information.

Limit your response to three concise sentences.

Context:
{context}
"""),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


# 8. Create question-answering chain
qa_chain = create_stuff_documents_chain(llm, qa_prompt)


# 9. Create RAG chain using history-aware retriever
rag_chain = create_retrieval_chain(
    history_aware_retriever,
    qa_chain
)


# 10. Set up chat history
history_for_chain = StreamlitChatMessageHistory()

chain_with_history = RunnableWithMessageHistory(
    rag_chain,
    lambda session_id: history_for_chain,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)


# 11. Create Streamlit interface
st.write("Chat with Document")

question = st.text_input("Your Question")

if question:
    response = chain_with_history.invoke(
        {"input": question},
        {"configurable": {"session_id": "abc123"}},
    )

    st.write(response["answer"])
