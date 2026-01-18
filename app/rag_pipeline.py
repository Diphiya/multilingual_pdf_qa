from sentence_transformers import SentenceTransformer
from app.retrieval import VectorStore
from app.pdf_loader import load_pdf_text

class RAGPipeline:
    def __init__(self, chunk_size=120, chunk_overlap=20):
        print("Loading embedding model: sentence-transformers/all-MiniLM-L6-v2")
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

        test_embedding = self.model.encode("test")
        embedding_dim = test_embedding.shape[0]

        self.vector_store = VectorStore(embedding_dim)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        print(f"RAGPipeline initialized (embedding_dim={embedding_dim})")

    def chunk_text(self, text):
        words = text.split()
        chunks = []
        step = max(1, self.chunk_size - self.chunk_overlap)

        for i in range(0, len(words), step):
            chunk_words = words[i:i + self.chunk_size]
            chunk = " ".join(chunk_words).strip()
            if chunk:
                chunks.append(chunk)

        return chunks

    def add_pdf(self, pdf_path: str):
        all_text = load_pdf_text(pdf_path)
        if not all_text:
            print(f"No text found in {pdf_path}")
            return

        chunks = []
        for page_text in all_text:
            page_chunks = self.chunk_text(page_text)
            chunks.extend(page_chunks)

        cleaned_chunks = [c.strip() for c in chunks if c.strip()]
        if not cleaned_chunks:
            print("Warning: No valid chunks extracted.")
            return

        embeddings = self.model.encode(cleaned_chunks)
        self.vector_store.add(embeddings, cleaned_chunks)

        print(f"Ingested {len(cleaned_chunks)} chunks from {pdf_path}")

    def query(self, question: str, k: int = 3):
        query_embedding = self.model.encode(question)
        results = self.vector_store.search(query_embedding, k)
        cleaned = [r.strip().replace("\n", " ") for r in results if r.strip()]
        return cleaned
