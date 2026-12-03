from __future__ import annotations

from .chat import Answer, LKYBot
from .config import Settings
from .gemini import GeminiClient
from .retriever import Retriever, load_chunks, load_embeddings


def load_bot(settings: Settings | None = None) -> LKYBot:
    """Load chunks (+ embeddings if present) and return a ready bot."""
    settings = settings or Settings()
    chunks = load_chunks(settings.chunks_path)
    client = GeminiClient(settings.api_key)
    embeddings = load_embeddings(settings.embeddings_path, chunks)

    def embed_query(q: str):
        return client.embed(settings.embed_model, [q], task_type="RETRIEVAL_QUERY", dim=settings.embed_dim)[0]

    retriever = Retriever(chunks, embeddings, embed_query if embeddings is not None else None)
    return LKYBot(retriever, client, settings)


__all__ = ["Answer", "LKYBot", "Settings", "GeminiClient", "Retriever", "load_bot"]
