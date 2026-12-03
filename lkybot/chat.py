"""The question -> retrieve -> answer -> verify pipeline."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .gemini import GeminiError, QuotaExceeded
from .persona import SYSTEM_PROMPT, build_messages

_CITATION = re.compile(r"\[(\d{1,2})\]")
_ENGLISH = set("the a an and of to in is are was were what how why do did does you your for on with about "
               "should would could which who when where it this that be have has i we".split())
TRANSLATE_PROMPT = ("Rewrite the user's question as a short English search query (at most 12 words) for a "
                    "database of Lee Kuan Yew's speeches. Reply with the query only.")


def looks_non_english(text: str) -> bool:
    words = re.findall(r"[a-zA-Z']+", text.lower())
    return len(words) >= 3 and sum(w in _ENGLISH for w in words) / len(words) < 0.15
_QUOTE = re.compile(r"[\"“]([^\"”]{20,600})[\"”]")


@dataclass
class Answer:
    text: str
    hits: list
    cited: list[int]
    flags: list[str] = field(default_factory=list)
    model: str = ""
    retrieval_mode: str = ""
    seconds: float = 0.0

    def cited_sources(self) -> list[tuple[int, dict]]:
        return [(n, self.hits[n - 1].chunk) for n in self.cited]


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def check_citations(text: str, n_sources: int) -> tuple[str, list[int], list[str]]:
    """Keep valid [n] markers, drop markers that point at no source, report what happened."""
    flags: list[str] = []
    cited: list[int] = []

    def keep(match):
        n = int(match.group(1))
        if 1 <= n <= n_sources:
            if n not in cited:
                cited.append(n)
            return match.group(0)
        flags.append(f"removed citation [{n}] that matched no source")
        return ""

    cleaned = _CITATION.sub(keep, text)
    return cleaned, sorted(cited), flags


def unverified_quotes(text: str, source_texts: list[str], min_words: int = 6) -> list[str]:
    """Quotations (6+ words) that do not appear word for word in any retrieved excerpt."""
    haystack = _norm(" ".join(source_texts))
    bad = []
    for quote in _QUOTE.findall(text):
        if len(quote.split()) >= min_words and _norm(quote) not in haystack:
            bad.append(quote)
    return bad


class LKYBot:
    def __init__(self, retriever, client, settings):
        self.retriever = retriever
        self.client = client
        self.settings = settings
        self._translations: dict[str, str] = {}

    def _search_query(self, question: str, history: list[dict] | None) -> str:
        # short follow-ups ("why?", "and China?") need the previous question to retrieve well
        if history and len(question.split()) < 6:
            last_user = next((t["content"] for t in reversed(history) if t["role"] == "user"), "")
            question = f"{last_user} {question}"
        if looks_non_english(question):
            question = f"{question} {self._english_query(question)}"
        return question

    def _english_query(self, question: str) -> str:
        """The speeches are in English. My eval showed an Indonesian question about corruption retrieving
        speeches about Malaysia, so non-English questions get an English search query (one short call,
        cached; retrieval only, the answer is still written in the user's language)."""
        if question not in self._translations:
            try:
                self._translations[question] = self.client.generate(
                    self.settings.gen_model, TRANSLATE_PROMPT, [{"role": "user", "text": question}],
                    temperature=0.0, max_output_tokens=200, thinking_budget=0).strip().splitlines()[0][:200]
            except Exception:
                self._translations[question] = ""  # retrieval still works on the original words
        return self._translations[question]

    def retrieve(self, question: str, history: list[dict] | None = None) -> list:
        s = self.settings
        return self.retriever.search(self._search_query(question, history), k=s.top_k,
                                     max_per_doc=s.max_chunks_per_doc)

    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        start = time.time()
        hits = self.retrieve(question, history)
        s = self.settings
        messages = build_messages(question, hits, history)

        model = s.gen_model
        try:
            raw = self.client.generate(model, SYSTEM_PROMPT, messages)
        except (QuotaExceeded, GeminiError) as err:
            if isinstance(err, QuotaExceeded) or err.status in (429, 503):
                model = s.fallback_model  # free-tier daily limit or overload: switch model
                raw = self.client.generate(model, SYSTEM_PROMPT, messages)
            else:
                raise

        text, cited, flags = check_citations(raw, len(hits))
        bad_quotes = unverified_quotes(text, [h.chunk["text"] for h in hits])
        flags += [f'quotation not found in the sources: "{q[:80]}…"' for q in bad_quotes]
        if hits and not cited:
            flags.append("answer cites no source")
        return Answer(text=text.strip(), hits=hits, cited=cited, flags=flags, model=model,
                      retrieval_mode=self.retriever.last_mode, seconds=round(time.time() - start, 2))
