# RAG-Based PDF Chatbot

An AI-powered PDF question-answering application that uses Retrieval-Augmented Generation (RAG) to answer questions from uploaded PDF documents using a locally running LLM.
## 🚀 Live Demo

Try the application here:

[**Open RAG PDF Chatbot**](https://rag-pdf-chatbot-g6g245pc2qvhaihpjutekx.streamlit.app/)
## 📸 Screenshots

![Screenshot 1](screenshots/Screenshot%202026-12-22%20162711.png)

![Screenshot 2](screenshots/Screenshot%202026-12-22%20163004.png)

![Screenshot 3](screenshots/Screenshot%202026-12-22%20163049.png)

![Screenshot 4](screenshots/Screenshot%202026-12-22%20163124.png)

![Screenshot 5](screenshots/Screenshot%202026-12-22%20163141.png)

## Project Overview

This project allows users to upload PDF documents and ask questions about their content. It retrieves relevant information using semantic and keyword-based search, then generates answers grounded in the retrieved PDF content.

The application runs locally using Ollama, so it does not require paid LLM API keys.

## Key Features

- Upload and process PDF documents.
- Extract text from PDFs using PyMuPDF.
- OCR support for scanned PDF pages using Tesseract.
- Split extracted text into smaller chunks.
- Generate embeddings using Sentence Transformers.
- Semantic search using FAISS.
- Keyword search using BM25.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Generate answers using the Qwen 2.5 1.5B local model.
- Display PDF page citations with generated answers.
- Support follow-up questions.
- View retrieved source chunks.
- Chat history and document-based question answering.

## Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| PDF Processing | PyMuPDF |
| OCR | Tesseract, Pytesseract |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Search | FAISS |
| Keyword Search | BM25 |
| Retrieval | Hybrid Search, RRF |
| LLM | Qwen 2.5 1.5B |
| Local Model Runtime | Ollama |
| Image Processing | Pillow |

## RAG Workflow

1. Upload a PDF document.
2. Extract text and perform OCR when required.
3. Split the extracted text into chunks.
4. Convert chunks into vector embeddings.
5. Store embeddings in a FAISS index.
6. Retrieve relevant chunks using semantic and keyword search.
7. Combine retrieval rankings using Reciprocal Rank Fusion.
8. Pass relevant context to the local Qwen model.
9. Generate an answer with PDF page citations.

## Project Architecture

```text
PDF Upload
    |
    v
Text Extraction + OCR
    |
    v
Text Chunking
    |
    v
Embedding Generation
    |
    v
FAISS + BM25 Indexing
    |
    v
Hybrid Retrieval (RRF)
    |
    v
Relevant Context
    |
    v
Qwen 2.5 1.5B (Ollama)
    |
    v
Answer + Page Citations
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/piradidurgaprasad9504-ui/RAG-PDF-Chatbot.git
cd RAG-PDF-Chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install streamlit pymupdf sentence-transformers faiss-cpu langchain-text-splitters ollama pytesseract Pillow rank-bm25 numpy
```

### 5. Install Ollama and download the model

Install Ollama from https://ollama.com/

Then run:

```bash
ollama pull qwen2.5:1.5b
```

### 6. Configure Tesseract OCR

Install Tesseract OCR and ensure its executable path is configured in the application.

Example Windows path:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

### 7. Run the application

```bash
streamlit run app.py
```

## Example Questions

- What are Convolutional Neural Networks?
- What are the applications of CNNs?
- How does a pooling layer transform an input feature map?
- What is the difference between Max Pooling and Average Pooling?
- Why does pooling make a CNN more robust to variations in feature positions?

## Important Notes

- The application uses a local LLM through Ollama.
- No paid API key is required.
- Answer quality depends on PDF content, retrieval quality, and the local language model.
- Page citations identify retrieved PDF pages; citation validation is heuristic and does not guarantee that every individual claim is fully supported.

## Future Improvements

- Improve sentence-level citation verification.
- Add reranking for better retrieval accuracy.
- Support multiple PDF documents.
- Improve answer evaluation and hallucination detection.
- Optimize performance for low-resource systems.

## Author

**Durga Prasad**

- GitHub: https://github.com/piradidurgaprasad9504-ui
- LinkedIn: https://linkedin.com/in/piradi-durga-prasad
