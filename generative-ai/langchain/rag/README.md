# RAG – Working with Documents

A practical implementation of Retrieval-Augmented Generation (RAG) using LangChain and Ollama.

This implementation demonstrates how to retrieve relevant information from an external document and generate context-based answers using a Large Language Model.

## Implementation

- Loaded sample product information from a text file.
- Split the document into chunks using `RecursiveCharacterTextSplitter`.
- Generated embeddings using Ollama's `nomic-embed-text` model.
- Stored document embeddings in Chroma vector store.
- Retrieved relevant document chunks based on user queries.
- Used the retrieved context with the Mistral model to generate answers.

## Testing and Observations

- Tested the application with questions whose answers were available and unavailable in the source document.
- Observed how the application retrieves relevant information and generates context-based answers.
- Learned that prompt instructions can reduce hallucinations but cannot completely eliminate them.
- Understood the importance of testing and prompt refinement in RAG applications.

## Technologies

- Python
- LangChain
- Ollama – Mistral
- Nomic Embed Text
- Chroma

## Files

- `rag_demo.py` – RAG implementation.
- `product-data.txt` – Sample data used for retrieval.
