import numpy as np

from lkybot.chat import LKYBot, check_citations, looks_non_english, unverified_quotes
from lkybot.config import Settings
from lkybot.gemini import QuotaExceeded
from lkybot.retriever import Retriever
from tests.test_retriever import CHUNKS, EMB


class FakeClient:
    def __init__(self, replies, fail_first=False):
        self.replies = list(replies)
        self.calls = []
        self.fail_first = fail_first

    def generate(self, model, system, messages, **kw):
        self.calls.append((model, messages))
        if self.fail_first and len(self.calls) == 1:
            raise QuotaExceeded(429, "PerDay")
        return self.replies.pop(0)


def bot(client):
    return LKYBot(Retriever(CHUNKS, EMB, embed_query=lambda q: [1, 0, 0]), client, Settings(api_key="x"))


def test_check_citations_drops_invalid_numbers():
    text, cited, flags = check_citations("Clean government [1][3]. Also [9].", n_sources=3)
    assert cited == [1, 3] and "[9]" not in text and flags


def test_unverified_quotes_detects_invented_quotation():
    sources = ["We fought corruption with strict laws and clean ministers."]
    assert unverified_quotes('I said "we fought corruption with strict laws and clean ministers"', sources) == []
    assert unverified_quotes('I said "artificial intelligence will decide the fate of nations"', sources)


def test_ask_grounds_prompt_and_flags_problems():
    client = FakeClient(['We were strict [1]. As I put it, "corruption is the price of weak leaders everywhere" [7].'])
    answer = bot(client).ask("How did you fight corruption?")
    prompt = client.calls[0][1][-1]["text"]
    assert prompt.startswith("EXCERPTS") and "[1] Corruption" in prompt
    assert answer.cited == [1]
    assert any("[7]" in f for f in answer.flags) and any("quotation not found" in f for f in answer.flags)


def test_falls_back_to_second_model_on_daily_quota():
    client = FakeClient(["Fallback answer [1]."], fail_first=True)
    answer = bot(client).ask("corruption?")
    assert answer.model == Settings().fallback_model and answer.text == "Fallback answer [1]."


def test_short_follow_up_reuses_previous_question_for_retrieval():
    b = bot(FakeClient([]))
    history = [{"role": "user", "content": "How did you fight corruption?"}, {"role": "assistant", "content": "..."}]
    assert "corruption" in b._search_query("And why?", history)


def test_non_english_question_gets_an_english_search_query():
    assert looks_non_english("Bagaimana Singapura memberantas korupsi?")
    assert not looks_non_english("How did you fight corruption?")
    client = FakeClient(["how Singapore fought corruption", "Kami tegas [1]."])
    answer = bot(client).ask("Bagaimana Singapura memberantas korupsi?")
    assert "corruption" in client.calls[1][1][-1]["text"]  # English excerpts were retrieved
    assert answer.hits[0].chunk["doc_id"] == "a" and answer.text == "Kami tegas [1]."
