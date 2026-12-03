"""Settings, read from environment variables, a local .env file, or Streamlit secrets."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read_dotenv(path: Path) -> dict[str, str]:
    """Minimal .env reader (KEY=value per line), so no extra dependency is needed."""
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


_DOTENV = _read_dotenv(ROOT / ".env")


def get_setting(name: str, default: str | None = None) -> str | None:
    if os.getenv(name):
        return os.getenv(name)
    if name in _DOTENV:
        return _DOTENV[name]
    try:  # Streamlit Community Cloud keeps secrets in st.secrets
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


@dataclass
class Settings:
    api_key: str | None = field(default_factory=lambda: get_setting("GEMINI_API_KEY"))
    # Answer model. If its daily quota is used up, the bot switches to the fallback model.
    gen_model: str = field(default_factory=lambda: get_setting("GEN_MODEL", "gemini-2.5-flash"))
    fallback_model: str = field(default_factory=lambda: get_setting("FALLBACK_MODEL", "gemma-4-31b-it"))
    judge_model: str = field(default_factory=lambda: get_setting("JUDGE_MODEL", "gemma-4-31b-it"))
    embed_model: str = field(default_factory=lambda: get_setting("EMBED_MODEL", "gemini-embedding-001"))
    embed_dim: int = 768
    # Free tier for gemini-embedding-001: ~30k tokens/min, 100 requests/min, 1,000 requests/day.
    # 350-word chunks keep the corpus under 1,000 texts; 40 texts per batch (~20k tokens) + 65 s pause
    # stays under 30k tokens/min. (60 per batch was too close: dense speeches went over the limit.)
    chunk_words: int = 350
    embed_batch: int = field(default_factory=lambda: int(get_setting("EMBED_BATCH", "40")))
    embed_pause: float = field(default_factory=lambda: float(get_setting("EMBED_PAUSE", "65")))
    top_k: int = 6
    max_chunks_per_doc: int = 2
    data_dir: Path = ROOT / "data"

    @property
    def chunks_path(self) -> Path:
        return self.data_dir / "chunks.jsonl"

    @property
    def embeddings_path(self) -> Path:
        return self.data_dir / "embeddings.npy"
