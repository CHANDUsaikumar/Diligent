from sentence_transformers import SentenceTransformer
from typing import List, Optional

_MODEL: Optional[SentenceTransformer] = None


def _get_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    """Load and cache a SentenceTransformer model instance.

    Caching the model avoids reloading it on repeated calls and is useful for
    long-lived processes (FastAPI apps, workers).
    """
    global _MODEL
    if _MODEL is None:
        try:
            _MODEL = SentenceTransformer(model_name)
        except Exception as e:
            raise RuntimeError(f"Failed to load SentenceTransformer '{model_name}': {e}")
    return _MODEL


class EmbeddingEncoder:
    """Wrapper around SentenceTransformer with a simple API.

    Methods
    - encode(texts: List[str]) -> List[List[float]]
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = _get_model(model_name)

    def encode(self, texts: List[str]) -> List[List[float]]:
        vectors = self.model.encode(texts, show_progress_bar=False)
        # ensure a plain list of lists is returned
        return [v.tolist() if hasattr(v, "tolist") else list(v) for v in vectors]


def embed_text(text: str, model_name: str = "all-MiniLM-L6-v2") -> List[float]:
    """Convert a single piece of text into an embedding vector.

    Args:
        text: input string to embed
        model_name: sentence-transformers model name

    Returns:
        A list[float] representing the embedding vector.
    """
    model = _get_model(model_name)
    vec = model.encode([text], show_progress_bar=False)[0]
    return vec.tolist() if hasattr(vec, "tolist") else list(vec)
