"""Sentence Transformers BGE embedding generator for chunks and queries."""

from functools import lru_cache
from sentence_transformers import SentenceTransformer
from config.settings import EMBEDDING_MODEL

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def _get_model(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model."""
    return SentenceTransformer(model_name)


def embed_texts(texts: list[str], model_name: str = EMBEDDING_MODEL) -> list[list[float]]:
    """Generate normalized embeddings for a list of document chunks."""
    if not texts:
        return []
    model = _get_model(model_name)
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def embed_query(query: str, model_name: str = EMBEDDING_MODEL) -> list[float]:
    """Generate a normalized embedding for a user query."""
    text = f"{BGE_QUERY_PREFIX}{query}" if "bge" in model_name.lower() else query
    model = _get_model(model_name)
    vector = model.encode(text, normalize_embeddings=True, show_progress_bar=False)
    return vector.tolist()
