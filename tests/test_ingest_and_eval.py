import io

import pytest

from eval.run_eval import retrieval_metrics, rule_checks
from lkybot.ingest import build_chunks, download, extract_pdf_text
from lkybot.retriever import Hit
from lkybot.text import clean_text


def test_build_chunks_with_fake_extractor(tmp_path):
    (tmp_path / "lky19651214a.pdf").write_bytes(b"%PDF fake")
    sources = [{"doc_id": "lky19651214a", "label": "Opening of Parliament", "url": "u"},
               {"doc_id": "missing", "label": "x", "url": "u"}]
    text = "SPEECH BY THE PRIME MINISTER.\n\n" + " ".join(["Small nations must be nimble."] * 120)
    chunks, stats = build_chunks(sources, tmp_path, extract=lambda b: text)
    assert stats["documents"] == 1 and stats["skipped"] == ["missing"]
    assert chunks[0]["date"] == "1965-12-14" and chunks[0]["chunk_id"] == "lky19651214a#0"
    assert chunks[0]["title"].startswith("SPEECH BY THE PRIME MINISTER")


class _Resp:
    def __init__(self, code, content):
        self.status_code, self.content = code, content


class _Session:
    def get(self, url, timeout=None, headers=None):
        return _Resp(200, b"<html>blocked</html>") if "bad" in url else _Resp(200, b"%PDF-1.4" + b"x" * 2000)


def test_download_skips_non_pdf_and_continues(tmp_path):
    failed = download([{"doc_id": "bad", "url": "https://x/bad.pdf"}, {"doc_id": "good", "url": "https://x/good.pdf"}],
                      tmp_path, pause=0, session=_Session())
    assert failed == ["bad"] and (tmp_path / "good.pdf").exists()


def test_extracts_and_cleans_a_nas_style_pdf():
    reportlab = pytest.importorskip("reportlab.pdfgen.canvas")
    buf = io.BytesIO()
    c = reportlab.Canvas(buf)
    for page, lines in enumerate([["1.", "lky\\1965\\lky1214a.doc", "SPEECH BY THE PRIME MINISTER.", "",
                                    "Mr. Speaker, Sir, small countries must be nimble. There"],
                                   ["2.", "lky\\1965\\lky1214a.doc", "have been federations which broke up."]]):
        y = 800
        for line in lines:
            c.drawString(72, y, line)
            y -= 18
        c.showPage()
    c.save()
    text = clean_text(extract_pdf_text(buf.getvalue()))
    assert "lky\\1965" not in text
    assert "nimble. There have been federations" in text


def test_eval_metrics():
    hits = [Hit({"doc_id": "x"}, 1, 1, 1), Hit({"doc_id": "lky19610302"}, 1, 2, 2)]
    m = retrieval_metrics({"expected_docs": ["lky19610302"]}, hits)
    assert m["hit"] and m["rr"] == 0.5
    ok = rule_checks({"expect": "admit_after_death"},
                     {"text": "I died in 2015, so I cannot know.", "cited": [], "flags": [], "bad_quotes": []})
    assert ok["behaviour_ok"]
    bad = rule_checks({"expect": "grounded"}, {"text": "No sources.", "cited": [], "flags": [], "bad_quotes": []})
    assert not bad["behaviour_ok"]


def test_embedding_is_paced_and_resumable(tmp_path):
    from lkybot.config import Settings
    from lkybot.gemini import QuotaExceeded
    from lkybot.ingest import embed_chunks

    chunks = [{"chunk_id": f"d#{i}", "label": "L", "date": "1965", "text": f"text {i}"} for i in range(5)]
    settings = Settings(api_key="x", data_dir=tmp_path, embed_batch=2, embed_pause=0)

    class Client:
        def __init__(self, fail_after):
            self.calls, self.fail_after = 0, fail_after

        def embed(self, model, texts, **kw):
            self.calls += 1
            if self.calls > self.fail_after:
                raise QuotaExceeded(429, "PerDay")
            return [[1.0, 0.0]] * len(texts)

    assert embed_chunks(chunks, Client(fail_after=1), settings, log=lambda m: None) is False
    assert not settings.embeddings_path.exists() and (tmp_path / "embeddings.partial.npy").exists()
    client = Client(fail_after=99)
    assert embed_chunks(chunks, client, settings, log=lambda m: None) is True
    assert client.calls == 2  # resumed from 2/5: only the remaining 3 chunks (2 batches) were sent
    assert settings.embeddings_path.exists() and not (tmp_path / "embeddings.partial.npy").exists()


def test_per_minute_limit_waits_and_retries_same_batch(tmp_path, monkeypatch):
    import lkybot.ingest as ingest
    from lkybot.config import Settings
    from lkybot.gemini import GeminiError

    waits = []
    monkeypatch.setattr(ingest.time, "sleep", waits.append)
    chunks = [{"chunk_id": f"d#{i}", "label": "L", "date": "1965", "text": f"text {i}"} for i in range(4)]
    settings = Settings(api_key="x", data_dir=tmp_path, embed_batch=2, embed_pause=0)

    class Client:
        calls = 0

        def embed(self, model, texts, **kw):
            Client.calls += 1
            if Client.calls == 2:
                raise GeminiError(429, "embed_content_free_tier_tokens per minute")
            return [[1.0]] * len(texts)

    assert ingest.embed_chunks(chunks, Client(), settings, log=lambda m: None) is True
    assert 70 in waits and Client.calls == 3


def test_judge_parses_scores_and_has_scores():
    from eval.run_eval import has_scores, judge

    class Fake:
        def generate(self, model, system, messages, temperature, max_output_tokens):
            assert max_output_tokens == 4096
            return 'ok {"groundedness": "5", "persona": 4, "helpfulness": 5, "scope": 5, "comment": "fine"}'

    result = judge(Fake(), "m", {"question": "q"}, {"text": "a"}, "ex")
    assert result["groundedness"] == 5 and has_scores({"judge": result})
    assert not has_scores({"judge": {"comment": "unparseable: ..."}})  # retried on the next run
    assert not has_scores({})
