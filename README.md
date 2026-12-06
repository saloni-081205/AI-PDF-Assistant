# AI-Powered PDF Assistant

An AI-powered document question-answering system built using Retrieval-Augmented Generation (RAG). It allows users to upload multiple PDF documents, ask questions in natural language, and generate summaries using Google's Gemini API.

## Features

- **PDF Processing:** Extract text from PDF documents using PyMuPDF.
- **Intelligent Chunking:** Divide document content into smaller, searchable sections.
- **Semantic Search:** Generate embeddings using Sentence Transformers and search using FAISS.
- **Hybrid Retrieval:** Combine semantic search and BM25 keyword search using Reciprocal Rank Fusion (RRF).
- **AI-Powered Q&A:** Generate context-aware answers using the Gemini API.
- **Multiple PDF Support:** Search across multiple uploaded documents.
- **Document Summarization:** Generate summaries using a map-reduce approach.
- **Follow-up Questions:** Use conversation context to understand follow-up queries.
- **Source References:** Display relevant document names and page numbers.

## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| PDF Extraction | PyMuPDF |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| Keyword Search | BM25 |
| Retrieval Strategy | Hybrid Search + RRF |
| Generative AI | Google Gemini API |
| Environment Management | python-dotenv |

## Architecture

1. User uploads one or more PDF documents.
2. PyMuPDF extracts text from the documents.
3. Extracted text is divided into smaller chunks.
4. Sentence Transformers converts chunks into embeddings.
5. FAISS stores and searches document vectors.
6. BM25 performs keyword-based retrieval.
7. Hybrid retrieval combines the search results.
8. Relevant context is sent to Gemini.
9. Gemini generates an answer grounded in the retrieved context.
10. The application displays the answer with source-page references.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI-PDF-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a reference.

Add your Gemini API key:

```env
GEMINI_API_KEY=your_actual_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never share your API key publicly.

### 5. Run the application

```bash
streamlit run app.py
```

## How to Use

1. Open the application in your browser.
2. Upload one or more PDF documents.
3. Select the documents you want to search.
4. Generate a summary or ask questions.
5. View AI-generated responses and their source pages.

## Future Improvements

- OCR support for scanned PDFs.
- Improved document structure detection and retrieval accuracy.
- Persistent document storage and caching.
- Evaluation using retrieval and answer-quality metrics.
- Deployment as a publicly accessible application.

## Author

Developed as a practical Generative AI and RAG portfolio project.