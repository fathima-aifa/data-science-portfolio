
# Legal Document Chatbot using RAG

A document-based chatbot that uses Retrieval-Augmented Generation (RAG) to answer questions about a legal agreement.

## Implementation

- Loaded a legal document using LangChain's `TextLoader`.
- Split the document into smaller chunks using `RecursiveCharacterTextSplitter`.
- Generated embeddings using Ollama's Nomic Embed Text model.
- Stored document embeddings in the Chroma vector database.
- Retrieved relevant document chunks based on user questions.
- Used a Mistral model through Ollama to generate context-based answers.
- Created a simple chatbot interface using Streamlit.

## Testing

Tested the chatbot with questions about:
- Key obligations of each party in the contract.
- Legal risks and compliance issues.
- Non-compete clauses and legal precedents.
- Recommendations for contract enforceability.
- Federal and state law compliance.

## Technologies

- Python
- LangChain
- Ollama
- Mistral
- Nomic Embed Text
- Chroma
- Streamlit

## Files

- `legal_bot.py` – Main chatbot implementation.
- `legal_document_analysis_data.txt` – Source legal document.
- `questions.txt` – Questions used to test the chatbot.
