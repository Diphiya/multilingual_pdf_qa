# Multilingual PDF Question Answering (RAG) App

This project is a **Retrieval-Augmented Generation (RAG)** system for PDF documents.  
It allows users to upload PDFs, extract text, and query them interactively through a **Streamlit** web interface.  
The system uses **Sentence-Transformers embeddings** and **FAISS** vector search for fast retrieval.

---

## Features

- Upload PDF documents and automatically extract text.
- Generate embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- Store embeddings in **FAISS vector store** for efficient semantic search.
- Ask questions about PDF content and get relevant answers.
- Easy-to-use **web interface via Streamlit**.
- Supports multiple PDFs and multilingual text.

---

## Project Structure

multilingual_pdf_qa/
│
├─ app/
│ ├─ init.py
│ ├─ main.py # Streamlit app entry point
│ ├─ rag_pipeline.py # RAG pipeline logic
│ ├─ retrieval.py # Vector store and FAISS utilities
│ └─ pdf_loader.py # PDF text extraction functions
│
├─ pdf/ # Sample PDF files
├─ demo_screenshots/ # Screenshots of the app in action
├─ requirements.txt # Python dependencies
└─ README.md
Create a virtual environment (recommended):
python -m venv venv

Install dependencies:
pip install -r requirements.txt

Run the Streamlit app:

python -m streamlit run main.py
