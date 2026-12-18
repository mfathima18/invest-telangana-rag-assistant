# Invest Telangana Global Summit 2026 – Hybrid RAG Assistant

## Project Overview

The **Invest Telangana Hybrid RAG Assistant** is an AI-powered question-answering application developed to retrieve and provide information from the Invest Telangana Global Summit 2026 report.

The application uses Retrieval-Augmented Generation (RAG) to generate context-aware answers based on the information available in the provided PDF document.

Users can interact with the report through a conversational interface built using Streamlit.

## Problem Statement

Large PDF reports contain valuable information, but manually searching through multiple pages to find specific information can be time-consuming.

This project addresses that problem by developing an intelligent document-question-answering system that retrieves relevant information and generates natural-language responses.

## Project Objectives

- Extract and process information from PDF documents.
- Split extracted text into manageable chunks.
- Generate vector embeddings for semantic search.
- Implement hybrid retrieval using dense and keyword-based search.
- Combine retrieval results using Reciprocal Rank Fusion (RRF).
- Generate context-based answers using Google Gemini.
- Build an interactive chatbot using Streamlit.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | RAG pipeline development |
| Google Gemini | LLM and embeddings |
| FAISS | Vector similarity search |
| BM25 | Keyword-based retrieval |
| Reciprocal Rank Fusion | Combining retrieval results |
| Streamlit | Chatbot interface |
| PyPDF | PDF text extraction |

## System Architecture

The application follows a Retrieval-Augmented Generation architecture.

1. **Document Ingestion:** Extract text and metadata from the PDF report.
2. **Text Chunking:** Split extracted text into smaller chunks with overlapping content.
3. **Embedding Generation:** Convert text chunks into vector representations.
4. **Dense Retrieval:** Use FAISS to retrieve semantically relevant chunks.
5. **Keyword Retrieval:** Use BM25 to retrieve chunks based on keyword relevance.
6. **Hybrid Retrieval:** Combine both retrieval methods using Reciprocal Rank Fusion.
7. **Answer Generation:** Pass the retrieved context and user question to Google Gemini.
8. **Response Presentation:** Display the generated answer and retrieved source information through Streamlit.

## Hybrid Retrieval

This project combines two retrieval techniques:

**Dense Retrieval (FAISS)**
- Retrieves information based on semantic similarity.
- Helps identify relevant content even when the user's wording differs from the report.

**Sparse Retrieval (BM25)**
- Retrieves information based on keyword matching.
- Helps identify specific terms, names and phrases.

**Reciprocal Rank Fusion (RRF)**
- Combines rankings from both retrieval methods.
- Helps produce a unified list of relevant document chunks.

## Project Structure

```text
invest_telangana_rag_assistant/
│
├── data/
│   └── raw/
│
├── vectorstore/
│
├── src/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── retrieval.py
│   ├── generation.py
│   └── config.py
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/mfathima18/invest-telangana-rag-assistant.git
cd invest-telangana-rag-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Key

Create a `.env` file in the project root directory.

```env
GOOGLE_API_KEY=your_google_api_key
```

Never upload your API key to GitHub.

### 5. Add the PDF report

Place the Invest Telangana Global Summit 2026 PDF report inside:

```text
data/raw/
```

### 6. Generate the FAISS vector database

Run the embedding-generation script:

```bash
python src/embeddings.py
```

Ensure that the script creates the required FAISS index files inside the `vectorstore/` directory.

### 7. Run the Streamlit application

```bash
python -m streamlit run app.py
```

## Sample Questions

Users can ask questions such as:

- What are the key objectives of the summit?
- What are Telangana's economic growth targets?
- What policies were introduced during the summit?
- What is the Telangana Rising 2047 vision?

The assistant retrieves relevant information from the report and generates answers using the retrieved context.

## Key Features

- PDF-based question answering.
- Semantic and keyword-based hybrid retrieval.
- Context-grounded response generation.
- Source page references.
- Conversational chatbot interface.
- Gemini-powered natural-language responses.

## Future Enhancements

- Support for multiple PDF documents.
- Improved retrieval evaluation.
- Conversation memory.
- Deployment through Streamlit Community Cloud.
- Response quality and hallucination evaluation.

## Author

**Mehraj Fathima**

GitHub: https://github.com/mfathima18

---

*This project was developed as a practical implementation of Retrieval-Augmented Generation, hybrid information retrieval and LLM-based document question answering.*
## Application Screenshot

![Invest Telangana RAG Assistant](screenshots/streamlit_app.png)
