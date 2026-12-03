"""Small REST client for the Gemini API (text generation + embeddings).

Written against the plain REST endpoints with `requests` instead of an SDK, so every request body is
visible and easy to test with a fake session. It handles the two errors I hit most on the free tier:
  * 429 per-minute limits / 503 overload -> wait and retry (uses the server's retryDelay if given)
  * 429 per-day quota -> raise QuotaExceeded at once, so the caller can switch to a fallback model
"""
from __future__ import annotations

import re
import time
from typing import Iterable

import requests

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"Gemini API error {status}: {message}")
        self.status = status
        self.message = message


class QuotaExceeded(GeminiError):
    """The daily free-tier quota for this model is used up; retrying today will not help."""


class GeminiClient:
    def __init__(self, api_key: str, session: requests.Session | None = None,
                 max_retries: int = 3, base_delay: float = 4.0, sleep=time.sleep):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Put it in .env or the environment.")
        self.api_key = api_key
        self.session = session or requests.Session()
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.sleep = sleep

    # ------------------------------------------------------------------ transport
    def _post(self, path: str, body: dict) -> dict:
        url = f"{BASE_URL}/{path}"
        for attempt in range(self.max_retries + 1):
            resp = self.session.post(url, json=body, timeout=120,
                                     headers={"x-goog-api-key": self.api_key})
            if resp.status_code == 200:
                return resp.json()
            message = _error_message(resp)
            delay = _retry_delay(resp)  # None when the server asks us to wait more than 90 s
            if resp.status_code == 429 and delay is None and _is_daily_quota(resp):
                raise QuotaExceeded(429, message)  # daily limit: waiting a few seconds will not help
            if resp.status_code in (429, 500, 503) and attempt < self.max_retries:
                self.sleep(delay or self.base_delay * (2 ** attempt))
                continue
            raise GeminiError(resp.status_code, message)
        raise GeminiError(0, "unreachable")

    # ------------------------------------------------------------------ generation
    def generate(self, model: str, system: str, messages: list[dict], temperature: float = 0.4,
                 max_output_tokens: int = 1200, thinking_budget: int | None = None) -> str:
        """messages: [{"role": "user"|"model", "text": "..."}]. Returns the reply text.

        Thinking models spend output tokens on thinking first; a budget that is too small ends in an empty
        answer (finishReason=MAX_TOKENS). Gemma 4 therefore always gets at least 4096 tokens, and Gemini 2.5
        Flash can have thinking switched off (thinking_budget=0) for small utility calls."""
        if model.startswith("gemma-4"):
            max_output_tokens = max(max_output_tokens, 4096)
        contents = [{"role": m["role"], "parts": [{"text": m["text"]}]} for m in messages]
        body: dict = {"contents": contents,
                      "generationConfig": {"temperature": temperature, "maxOutputTokens": max_output_tokens}}
        if thinking_budget is not None and model.startswith("gemini-2.5-flash"):
            body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": thinking_budget}
        if model.startswith("gemma"):
            # Gemma models on the Gemini API do not accept a system instruction: prepend it instead.
            first = contents[0]["parts"][0]
            first["text"] = f"{system}\n\n---\n\n{first['text']}"
        else:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        data = self._post(f"models/{model}:generateContent", body)
        candidates = data.get("candidates") or []
        if not candidates:
            raise GeminiError(200, f"no candidates returned (blocked?): {str(data.get('promptFeedback'))[:200]}")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if not text.strip():
            raise GeminiError(200, f"empty answer, finishReason={candidates[0].get('finishReason')}")
        return text.strip()

    # ------------------------------------------------------------------ embeddings
    def embed(self, model: str, texts: Iterable[str], task_type: str, dim: int = 768,
              batch_size: int = 100, pause: float = 0.0) -> list[list[float]]:
        texts = list(texts)
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            body = {"requests": [{
                "model": f"models/{model}",
                "content": {"parts": [{"text": t}]},
                "taskType": task_type,
                "outputDimensionality": dim,
            } for t in batch]}
            data = self._post(f"models/{model}:batchEmbedContents", body)
            out.extend(e["values"] for e in data["embeddings"])
            if pause and i + batch_size < len(texts):
                self.sleep(pause)
        return out


def _error_message(resp) -> str:
    try:
        return resp.json().get("error", {}).get("message", resp.text)[:500]
    except Exception:
        return resp.text[:500]


def _is_daily_quota(resp) -> bool:
    text = resp.text or ""
    long_wait = re.search(r'"retryDelay":\s*"(\d+)', text)
    return "PerDay" in text or "per day" in text.lower() or bool(long_wait and int(long_wait.group(1)) > 90)


def _retry_delay(resp) -> float | None:
    """Use the server's RetryInfo (e.g. "retryDelay": "17s") when it is short enough to wait."""
    match = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', resp.text or "")
    if match:
        seconds = float(match.group(1))
        return seconds + 1 if seconds <= 90 else None
    return None
