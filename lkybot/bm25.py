from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = set("""a an and are as at be been but by do does for from had has have he her his i if in into is it
its me my no not of on or our she so than that the their them then there these they this to was we were what
when which who will with would you your yang dan di ke dari untuk dengan ini itu apa bagaimana""".split())

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in STOPWORDS or len(tok) < 2:
            continue
        # light suffix stripping so "communists"/"communist", "bilingualism"/"bilingual" meet
        for suffix in ("ism", "ing", "ed", "es", "s"):
            if len(tok) > 4 and tok.endswith(suffix):
                tok = tok[: -len(suffix)]
                break
        tokens.append(tok)
    return tokens


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d) for d in documents]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        self.tf = [Counter(t) for t in self.doc_tokens]
        df: Counter = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = len(documents)
        # BM25+ style idf that never goes negative
        self.idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def scores(self, query: str) -> list[float]:
        q_terms = tokenize(query)
        out = []
        for tf, dl in zip(self.tf, self.doc_len):
            score = 0.0
            for term in q_terms:
                f = tf.get(term)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                score += self.idf.get(term, 0.0) * f * (self.k1 + 1) / denom
            out.append(score)
        return out

    def top(self, query: str, k: int) -> list[tuple[int, float]]:
        scored = [(i, s) for i, s in enumerate(self.scores(query)) if s > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]
