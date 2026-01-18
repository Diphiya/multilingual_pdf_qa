from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def get_embedding_model(model_name=None):
    model_name = model_name or DEFAULT_MODEL

    print(f"Loading embedding model: {model_name}")

    model = SentenceTransformer(model_name)

    # ✅ HARD ASSERT (fail fast)
    if model is None or len(model._modules) == 0:
        raise RuntimeError("Embedding model failed to load properly")

    return model
