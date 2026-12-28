import streamlit as st

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# Initialize Ollama models
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model="mistral")

# Load the legal document
document = TextLoader("Legal_Document_Analysis_Data.txt").load()

# Split the document into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(document)

# Create Chroma vector store
vector_store = Chroma.from_documents(chunks, embeddings)

# Create retriever
retriever = vector_store.as_retriever()

# Create prompt template
prompt_template = ChatPromptTemplate.from_messages([
    ("system", """You are a legal document analysis assistant.

    Answer the user's questions using ONLY the information
    provided in the context.

    If the answer is not available in the context,
    say that you don't have enough information.

    Do not make assumptions or invent information.

    Keep your answers clear and concise.

    Context:
    {context}
    """),
    ("human", "{input}")
])

# Create QA chain
qa_chain = create_stuff_documents_chain(llm, prompt_template)

# Create RAG chain
rag_chain = create_retrieval_chain(retriever, qa_chain)

# Streamlit chatbot interface
st.title("Legal Document Chatbot")

st.write("Ask questions about the legal agreement.")

question = st.text_input("Enter your question:")

if question:
    response = rag_chain.invoke({"input": question})
    st.write(response["answer"])