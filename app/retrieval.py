# app/retrieval.py

import faiss
import numpy as np

class VectorStore:
    def __init__(self, embedding_dim: int):
        """
        Initialize FAISS index and store texts in memory
        """
        self.index = faiss.IndexFlatL2(int(embedding_dim))
        self.texts = []

    def add(self, embeddings, texts):
        """
        Add embeddings and corresponding texts to the vector store
        """
        embeddings = np.array(embeddings).astype("float32")
        self.index.add(embeddings)
        self.texts.extend(texts)
        print(f"Added {len(texts)} items to the vector store.")

    # Alias for compatibility
    def add_texts(self, embeddings, texts):
        self.add(embeddings, texts)

    def search(self, query_embedding, k=3):
        """
        Search for top-k most similar texts
        """
        query_embedding = np.array([query_embedding]).astype("float32")
        distances, indices = self.index.search(query_embedding, k)
        results = []
        for i in indices[0]:
            if i < len(self.texts):
                results.append(self.texts[i])
        return results
