
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain


# Initialize Ollama models
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model="llama3.2")


# Load the document
document = TextLoader("product-data.txt").load()


# Split the document into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(document)


# Create Chroma vector store
vector_store = Chroma.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever()


# Create prompt template
prompt_template = ChatPromptTemplate.from_messages([
    ("system", """You are an assistant for answering questions.
    Use the provided context to respond. If the answer
    isn't clear, acknowledge that you don't know.
    Limit your response to three concise sentences.
    {context}
    """),
    ("human", "{input}")
])


# Create QA chain
qa_chain = create_stuff_documents_chain(llm, prompt_template)


# Create RAG chain
rag_chain = create_retrieval_chain(retriever, qa_chain)


# Ask the user for a question
print("Chat with Document")

question = input("Your Question: ")

if question:
    response = rag_chain.invoke({"input": question})
    print(response["answer"])
