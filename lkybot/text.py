"""Cleaning and chunking of National Archives of Singapore (NAS) speech transcripts.

NAS PDFs are typed transcripts: every page starts with a bare page number and a file path line such as
"lky\\1965\\lky1214a.doc", lines are hard-wrapped, and sentences often continue across pages.
"""
from __future__ import annotations

import re
from datetime import date

_PATH_LINE = re.compile(r"^\s*(lky|LKY)[\\/][^\s]*\.(doc|docx|txt)\s*$")
_PAGE_NUM = re.compile(r"^\s*[-(]?\s*\d{1,3}\s*[.)]?\s*-?\s*$")
_DOC_DATE = re.compile(r"lky(\d{4})(\d{2})(\d{2})", re.I)


def clean_text(raw: str) -> str:
    """Remove page furniture, re-join hard-wrapped lines, and join paragraphs split by page breaks."""
    paragraphs: list[str] = []
    current: list[str] = []
    for line in raw.replace("\r", "").split("\n"):
        if _PATH_LINE.match(line) or _PAGE_NUM.match(line):
            continue  # page furniture: does not end a paragraph (sentences run across pages)
        if not line.strip():
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        current.append(line.strip())
    if current:
        paragraphs.append(" ".join(current))

    merged: list[str] = []
    for para in paragraphs:
        para = re.sub(r"(\w)-\s+(\w)", r"\1\2", para)  # hyphenated line breaks
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        # a paragraph that ends mid-sentence and a next one starting in lower case = one paragraph
        if merged and not re.search(r"[.!?:;\"')\]]$", merged[-1]) and para[:1].islower():
            merged[-1] = f"{merged[-1]} {para}"
        else:
            merged.append(para)
    return "\n\n".join(merged)


def doc_date(doc_id: str) -> str | None:
    """'lky19651214a' -> '1965-12-14'. Returns year-only strings for undated ids such as lky19500000."""
    match = _DOC_DATE.search(doc_id)
    if not match:
        return None
    y, m, d = (int(g) for g in match.groups())
    if m == 0 or d == 0:
        return str(y)
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return str(y)


def title_block(text: str, max_chars: int = 300) -> str:
    """The official heading of a NAS transcript is its first paragraph, typed in capitals."""
    first = text.split("\n\n", 1)[0].strip()
    letters = [c for c in first if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.7:
        return first[:max_chars]
    return ""


def chunk_text(text: str, target_words: int = 350, overlap_words: int = 40) -> list[str]:
    """Paragraph-aware chunks of about `target_words` words with a small overlap.

    Paragraphs are kept whole when possible so an answer can quote complete sentences; a paragraph
    longer than the target is split on sentence boundaries.
    """
    units: list[str] = []
    for para in text.split("\n\n"):
        words = para.split()
        if len(words) <= target_words:
            units.append(para)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buf: list[str] = []
            for s in sentences:
                if buf and len(" ".join(buf + [s]).split()) > target_words:
                    units.append(" ".join(buf))
                    buf = []
                buf.append(s)
            if buf:
                units.append(" ".join(buf))

    chunks: list[str] = []
    current: list[str] = []
    for unit in units:
        if current and len(" ".join(current + [unit]).split()) > target_words:
            chunks.append("\n\n".join(current))
            tail = " ".join(" ".join(current).split()[-overlap_words:]) if overlap_words else ""
            current = [f"… {tail}"] if tail else []
        current.append(unit)
    if current and (not chunks or len(" ".join(current).split()) > overlap_words + 15):
        chunks.append("\n\n".join(current))
    return chunks
