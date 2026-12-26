"""Bi-encoder that turns text into vectors for dense search (MiniLM)."""

from functools import lru_cache

from backend.veritas.config import settings


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embed_model, device=settings.device)


def embed(texts: list[str]) -> list[list[float]]:
    vecs = get_embedder().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    return vecs.tolist()
