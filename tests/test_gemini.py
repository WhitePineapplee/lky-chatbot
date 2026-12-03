import json

import pytest

from lkybot.gemini import GeminiClient, GeminiError, QuotaExceeded


class Resp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.bodies = []

    def post(self, url, json=None, timeout=None, headers=None):
        self.bodies.append((url, json, headers))
        return self.responses.pop(0)


OK = Resp(200, {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": "Answer [1]"}]}}]})


def test_retries_on_overload_then_succeeds():
    sleeps = []
    s = FakeSession([Resp(503, {"error": {"message": "high demand"}}), OK])
    c = GeminiClient("k", session=s, sleep=sleeps.append)
    assert c.generate("gemini-2.5-flash", "sys", [{"role": "user", "text": "q"}]) == "Answer [1]"
    assert len(sleeps) == 1 and s.bodies[0][2]["x-goog-api-key"] == "k"
    assert s.bodies[0][1]["systemInstruction"]["parts"][0]["text"] == "sys"


def test_uses_server_retry_delay():
    sleeps = []
    s = FakeSession([Resp(429, {"error": {"message": "slow down", "details": [{"retryDelay": "12s"}]}}), OK])
    GeminiClient("k", session=s, sleep=sleeps.append).generate("m", "s", [{"role": "user", "text": "q"}])
    assert sleeps == [13.0]


def test_daily_quota_raises_immediately():
    s = FakeSession([Resp(429, {"error": {"message": "quota", "details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}})])
    with pytest.raises(QuotaExceeded):
        GeminiClient("k", session=s, sleep=lambda x: None).generate("m", "s", [{"role": "user", "text": "q"}])


def test_gemma_gets_system_prompt_inside_first_message():
    s = FakeSession([OK])
    GeminiClient("k", session=s).generate("gemma-4-31b-it", "SYSTEM", [{"role": "user", "text": "hi"}])
    body = s.bodies[0][1]
    assert "systemInstruction" not in body and body["contents"][0]["parts"][0]["text"].startswith("SYSTEM")
    assert body["generationConfig"]["maxOutputTokens"] >= 4096  # room for Gemma 4's thinking


def test_thinking_budget_only_for_flash():
    s = FakeSession([OK, OK])
    c = GeminiClient("k", session=s)
    c.generate("gemini-2.5-flash", "s", [{"role": "user", "text": "q"}], max_output_tokens=200, thinking_budget=0)
    c.generate("gemma-4-31b-it", "s", [{"role": "user", "text": "q"}], thinking_budget=0)
    assert s.bodies[0][1]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert "thinkingConfig" not in s.bodies[1][1]["generationConfig"]


def test_embed_batches_requests():
    s = FakeSession([Resp(200, {"embeddings": [{"values": [0.1]}] * 100}), Resp(200, {"embeddings": [{"values": [0.2]}] * 50})])
    out = GeminiClient("k", session=s).embed("gemini-embedding-001", ["t"] * 150, task_type="RETRIEVAL_DOCUMENT")
    assert len(out) == 150 and len(s.bodies) == 2
    assert s.bodies[0][1]["requests"][0]["outputDimensionality"] == 768


def test_bad_request_is_not_retried():
    s = FakeSession([Resp(400, {"error": {"message": "bad model"}})])
    with pytest.raises(GeminiError) as err:
        GeminiClient("k", session=s, sleep=lambda x: None).generate("m", "s", [{"role": "user", "text": "q"}])
    assert err.value.status == 400


def test_per_minute_limit_with_short_retry_delay_is_retried_even_if_daily_metric_listed():
    sleeps = []
    payload = {"error": {"message": "quota", "details": [{"quotaId": "PerDay"}, {"retryDelay": "30s"}]}}
    s = FakeSession([Resp(429, payload), OK])
    GeminiClient("k", session=s, sleep=sleeps.append).generate("m", "s", [{"role": "user", "text": "q"}])
    assert sleeps == [31.0]


def test_long_retry_delay_means_daily_quota():
    s = FakeSession([Resp(429, {"error": {"message": "quota", "details": [{"retryDelay": "12369s"}]}})])
    with pytest.raises(QuotaExceeded):
        GeminiClient("k", session=s, sleep=lambda x: None).generate("m", "s", [{"role": "user", "text": "q"}])
