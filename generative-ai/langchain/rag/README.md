# RAG – Working with Documents

A practical implementation of Retrieval-Augmented Generation (RAG) using LangChain and Ollama.

This project demonstrates how to retrieve relevant information from external documents and generate context-based answers using a Large Language Model. It also includes an extension to support conversational follow-up questions using chat history.

## Implementation

### Basic RAG

- Loaded sample product information from a text file.
- Split the document into chunks using `RecursiveCharacterTextSplitter`.
- Generated embeddings using Ollama's `nomic-embed-text` model.
- Stored document embeddings in Chroma vector store.
- Retrieved relevant document chunks based on user queries.
- Used the retrieved context with the Mistral model to generate answers.

### History-Aware RAG

- Created a history-aware retriever using `create_history_aware_retriever`.
- Used `MessagesPlaceholder` to include previous conversation messages in the prompts.
- Implemented conversation history using `StreamlitChatMessageHistory`.
- Used `RunnableWithMessageHistory` to maintain chat history across questions.
- Integrated the application with Streamlit to support conversational interactions.

## Testing and Observations

### Basic RAG

- Tested the application with questions whose answers were available and unavailable in the source document.
- Observed how the application retrieves relevant information and generates context-based answers.
- Learned that prompt instructions can reduce hallucinations but cannot completely eliminate them.
- Understood the importance of testing and prompt refinement in RAG applications.

### History-Aware RAG

- Tested a question about recommending a gaming smartphone under $500.
- Asked a follow-up question: "Is this 6GB?"
- The application correctly understood that the follow-up referred to the XYZ smartphone mentioned in the previous conversation.
- Observed how chat history helps the retriever understand incomplete follow-up questions.

## Technologies

- Python
- LangChain
- Ollama – Mistral
- Nomic Embed Text
- Chroma
- Streamlit

## Files

- `rag_demo.py` – Basic RAG implementation.
- `history_aware_rag_demo.py` – History-Aware RAG implementation.
- `product-data.txt` – Sample data used for retrieval.
