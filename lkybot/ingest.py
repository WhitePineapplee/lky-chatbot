from __future__ import annotations

import argparse
import csv
import io
import json
import time
from pathlib import Path

import numpy as np
import requests

from .config import Settings
from .retriever import chunk_fingerprint
from .text import chunk_text, clean_text, doc_date, title_block

USER_AGENT = "Mozilla/5.0 (educational research; LKY speech RAG demo)"


def read_sources(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def download(sources: list[dict], raw_dir: Path, pause: float = 1.0, session=None) -> list[str]:
    """Download each PDF once (cached in data/raw). Returns the doc_ids that failed."""
    session = session or requests.Session()
    raw_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, src in enumerate(sources, 1):
        target = raw_dir / f"{src['doc_id']}.pdf"
        if target.exists() and target.stat().st_size > 1000:
            continue
        try:
            resp = session.get(src["url"], timeout=60, headers={"User-Agent": USER_AGENT})
            if resp.status_code != 200 or not resp.content.startswith(b"%PDF"):
                raise ValueError(f"HTTP {resp.status_code}, not a PDF")
            target.write_bytes(resp.content)
            print(f"[{i}/{len(sources)}] downloaded {src['doc_id']}")
        except Exception as err:  # keep going: one missing speech should not stop the build
            failed.append(src["doc_id"])
            print(f"[{i}/{len(sources)}] FAILED {src['doc_id']}: {err}")
        time.sleep(pause)  # be polite to the archive's server
    return failed


def extract_pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    if len(text.strip()) < 200:  # some scans have a weak text layer: try a second extractor
        try:
            import pdfplumber

            with pdfplumber.open(io.BytesIO(data)) as pdf:
                text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        except Exception:
            pass
    return text


def build_chunks(sources: list[dict], raw_dir: Path, extract=extract_pdf_text,
                 target_words: int = 350) -> tuple[list[dict], dict]:
    chunks: list[dict] = []
    stats = {"documents": 0, "skipped": [], "words": 0}
    for src in sources:
        pdf = raw_dir / f"{src['doc_id']}.pdf"
        if not pdf.exists():
            stats["skipped"].append(src["doc_id"])
            continue
        text = clean_text(extract(pdf.read_bytes()))
        if len(text.split()) < 80:
            stats["skipped"].append(src["doc_id"])
            continue
        stats["documents"] += 1
        stats["words"] += len(text.split())
        title = title_block(text) or src["label"]
        for n, piece in enumerate(chunk_text(text, target_words=target_words)):
            chunks.append({
                "chunk_id": f"{src['doc_id']}#{n}",
                "doc_id": src["doc_id"],
                "label": src["label"],
                "title": title,
                "date": doc_date(src["doc_id"]),
                "url": src["url"],
                "text": piece,
            })
    stats["chunks"] = len(chunks)
    return chunks, stats


def write_chunks(chunks: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def embed_chunks(chunks: list[dict], client, settings: Settings, log=print) -> bool:
    """Embed all chunks, pacing requests for the free tier. Resumable: progress is saved after every
    batch, so if the daily quota runs out you can simply run the command again the next day.
    Returns True when every chunk has a vector."""
    from .gemini import GeminiError, QuotaExceeded

    fingerprint = chunk_fingerprint(chunks)
    partial = settings.data_dir / "embeddings.partial.npy"
    partial_meta = partial.with_suffix(".json")
    vectors: list = []
    if partial.exists() and partial_meta.exists() and json.loads(partial_meta.read_text()).get("fingerprint") == fingerprint:
        vectors = list(np.load(partial))
        log(f"resuming: {len(vectors)}/{len(chunks)} chunks already embedded")

    texts = [f"{c['label']} ({c['date']}). {c['text']}" for c in chunks]
    step = settings.embed_batch
    minute_waits = 0
    while len(vectors) < len(texts):
        batch = texts[len(vectors): len(vectors) + step]
        try:
            vectors.extend(client.embed(settings.embed_model, batch, task_type="RETRIEVAL_DOCUMENT",
                                        dim=settings.embed_dim, batch_size=len(batch)))
            minute_waits = 0
        except QuotaExceeded as err:
            log(f"daily embedding quota reached at {len(vectors)}/{len(texts)} ({err.message[:100]}). "
                "Progress saved: run `python -m lkybot.ingest --embed-only` again after the quota resets.")
            return False
        except GeminiError as err:
            # per-minute token limit: the window is rolling, so wait a full minute and retry this batch
            if err.status == 429 and minute_waits < 5:
                minute_waits += 1
                log(f"per-minute limit hit at {len(vectors)}/{len(texts)}; waiting 70 s and retrying…")
                time.sleep(70)
                continue
            raise
        finally:
            if vectors:
                np.save(partial, np.asarray(vectors, dtype=np.float32))
                partial_meta.write_text(json.dumps({"fingerprint": fingerprint, "count": len(vectors)}))
        log(f"embedded {len(vectors)}/{len(texts)}")
        if len(vectors) < len(texts):
            time.sleep(settings.embed_pause)  # stay under the free tier's tokens-per-minute limit

    np.save(settings.embeddings_path, np.asarray(vectors, dtype=np.float32))
    settings.embeddings_path.with_suffix(".json").write_text(json.dumps({
        "model": settings.embed_model, "dim": settings.embed_dim, "count": len(vectors),
        "fingerprint": fingerprint}, indent=2))
    partial.unlink(missing_ok=True)
    partial_meta.unlink(missing_ok=True)
    return True


def build(settings: Settings, embed: bool = False, log=print, embed_only: bool = False) -> dict:
    if embed_only:
        from .retriever import load_chunks

        chunks, stats = load_chunks(settings.chunks_path), {}
    else:
        sources = read_sources(settings.data_dir / "sources.csv")
        raw_dir = settings.data_dir / "raw"
        failed = download(sources, raw_dir)
        chunks, stats = build_chunks(sources, raw_dir, target_words=settings.chunk_words)
        write_chunks(chunks, settings.chunks_path)
        stats["download_failed"] = failed
        log(f"{stats['documents']} speeches, {stats['words']:,} words -> {stats['chunks']} chunks")
    if embed or embed_only:
        from .gemini import GeminiClient

        minutes = len(chunks) / settings.embed_batch * settings.embed_pause / 60
        log(f"embedding {len(chunks)} chunks, about {minutes:.0f} minutes on the free tier…")
        done = embed_chunks(chunks, GeminiClient(settings.api_key), settings, log=log)
        stats["embedded"] = done
        if done:
            log(f"embeddings saved to {settings.embeddings_path}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embed", action="store_true", help="also build Gemini embeddings")
    parser.add_argument("--embed-only", action="store_true", help="only (re)build or resume the embeddings")
    args = parser.parse_args()
    print(json.dumps(build(Settings(), embed=args.embed, embed_only=args.embed_only), indent=2))
