# app/main.py
import os
import streamlit as st

from app.rag_pipeline import RAGPipeline

# -------------------------------
# Streamlit App Setup
# -------------------------------
st.set_page_config(page_title="Multilingual PDF QA", layout="wide")
st.title("📄 Multilingual PDF Question Answering")
st.write("Upload PDFs, ask questions, and get answers based on their content!")

# -------------------------------
# Initialize RAG Pipeline
# -------------------------------
@st.cache_resource(show_spinner=False)
def init_pipeline():
    return RAGPipeline()

rag = init_pipeline()

# -------------------------------
# Upload PDFs
# -------------------------------
st.sidebar.header("Upload PDFs")
uploaded_files = st.sidebar.file_uploader(
    "Choose one or more PDF files", type=["pdf"], accept_multiple_files=True
)

pdf_folder = "pdf"
os.makedirs(pdf_folder, exist_ok=True)

# Track which PDFs have been ingested
if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = set()

if uploaded_files:
    for uploaded_file in uploaded_files:
        save_path = os.path.join(pdf_folder, uploaded_file.name)

        # Only ingest once per session
        if uploaded_file.name not in st.session_state.ingested_files:
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            st.sidebar.success(f"Saved {uploaded_file.name}")

            try:
                rag.add_pdf(save_path)
                st.session_state.ingested_files.add(uploaded_file.name)
                st.sidebar.success(f"Ingested {uploaded_file.name}")
            except Exception as e:
                st.sidebar.error(f"Failed to ingest {uploaded_file.name}: {e}")
        else:
            st.sidebar.info(f"{uploaded_file.name} already ingested.")

# -------------------------------
# Ask a Question
# -------------------------------
st.header("Ask a Question")

query = st.text_input("Enter your question here:")
top_k = st.slider("Number of results to show", 1, 10, 3)

if st.button("Get Answer") and query:
    with st.spinner("Searching…"):
        try:
            results = rag.query(query, k=top_k)
        except Exception as e:
            st.error(f"Query failed: {e}")
            results = []

    if results:
        st.subheader("Top Results:")
        for i, r in enumerate(results, 1):
            clean = r.strip().replace("\n", " ")
            st.markdown(f"**{i}.** {clean}")
    else:
        st.warning("No relevant content found. Try rephrasing your question.")
