from sentence_transformers import SentenceTransformer
import numpy as np

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model

def encode_query(text: str) -> list[float]:
    model = get_model()
    vector = model.encode([text])[0]
    return vector.tolist()