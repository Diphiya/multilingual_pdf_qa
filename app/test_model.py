from sentence_transformers import SentenceTransformer
import sys

print("Starting script...", flush=True)

print("Loading model...", flush=True)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Model loaded", flush=True)

dim = model.get_sentence_embedding_dimension()
print("Embedding dimension:", dim, flush=True)

emb = model.encode("Hello world")
print("Embedding shape:", emb.shape, flush=True)

print("DONE", flush=True)
