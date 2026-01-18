# app/pdf_loader.py
import fitz  # PyMuPDF

def load_pdf_text(file_path):
    doc = fitz.open(file_path)
    texts = []
    for page in doc:
        text = page.get_text("text")
        if text.strip():
            texts.append(text.strip())
    return texts
