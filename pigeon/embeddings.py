"""Embedding generation using sentence-transformers."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from pigeon.config import settings


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """
    Load and cache the sentence transformer model.

    Returns:
        SentenceTransformer: The loaded model
    """
    return SentenceTransformer(settings.embedding_model)


def generate_embedding(text: str) -> list[float]:
    """
    Generate embedding for a single text.

    Args:
        text: The text to embed

    Returns:
        List of floats representing the embedding vector
    """
    model = get_model()
    embedding = model.encode(text, convert_to_numpy=True)
    return embedding.tolist()


def generate_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for multiple texts efficiently.

    Args:
        texts: List of texts to embed

    Returns:
        List of embedding vectors, one for each input text
    """
    model = get_model()
    embeddings = model.encode(texts, convert_to_numpy=True)
    return [emb.tolist() for emb in embeddings]
