"""Cross-encoder that scores a question and a passage together (MS MARCO MiniLM)."""

from functools import lru_cache

from backend.veritas.config import settings


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.rerank_model, device=settings.device)
