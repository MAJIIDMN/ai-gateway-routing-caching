"""The OpenAI-compatible HTTP API on the project's base config: streaming, limits, usage log."""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient
from gatewaykit.api import create_app
from gatewaykit.config import load_config
from gatewaykit.gateway import Gateway

A = {"Authorization": "Bearer demo-key-team-a"}
B = {"Authorization": "Bearer demo-key-team-b"}
C = {"Authorization": "Bearer demo-key-team-c"}


def body(text, **extra):
    return {"model": "auto", "messages": [{"role": "user", "content": text}], **extra}


@pytest.fixture
def client(tmp_path):
    usage = tmp_path / "usage.sqlite"
    overrides = {
        "usage": {"impl": "sqlite", "path": str(usage)},
        "limits": {
            "require_key": True,
            "keys": [
                {"tenant": "team-a", "key": "demo-key-team-a"},
                {"tenant": "team-b", "key": "demo-key-team-b", "requests_per_min": 2},
                {"tenant": "team-c", "key": "demo-key-team-c", "budget_usd": 1e-9},
            ],
        },
    }
    app = create_app(Gateway(load_config("configs/base.yaml", overrides)))
    with TestClient(app) as c:
        c.usage_path = usage
        yield c


def test_stream_sends_openai_chunks_and_ends_with_done(client):
    meta = {"expected": "Paris", "difficulty": "easy"}
    r = client.post(
        "/v1/chat/completions",
        headers=A,
        json=body("Capital of France?", stream=True, metadata=meta),
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    first = json.loads(events[0])
    assert first["object"] == "chat.completion.chunk" and first["model"] in {"small", "large"}


def test_spent_budget_returns_402_with_a_clear_message(client):
    assert client.post("/v1/chat/completions", headers=C, json=body("one")).status_code == 200
    r = client.post("/v1/chat/completions", headers=C, json=body("two"))
    assert r.status_code == 402
    error = r.json()["error"]
    assert (error["type"], error["code"]) == ("insufficient_quota", "budget_exceeded")
    assert "budget" in error["message"].lower()


def test_rate_limit_returns_429_with_retry_after(client):
    for i in range(2):
        assert client.post("/v1/chat/completions", headers=B, json=body(f"q{i}")).status_code == 200
    r = client.post("/v1/chat/completions", headers=B, json=body("q3"))
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "rate_limit_exceeded"
    assert float(r.headers["retry-after"]) > 0


def test_every_request_is_logged_with_model_tokens_cost_latency_and_cache(client):
    client.post("/v1/chat/completions", headers=A, json=body("What is 2 + 2?"))
    client.post("/v1/chat/completions", headers=A, json=body("What is 2 + 2?"))
    with sqlite3.connect(client.usage_path) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM gatewaykit_usage WHERE tenant = 'team-a'").fetchall()
    assert len(rows) == 2
    first, second = rows
    assert first["model"] == "small" and first["upstream_model"] == "cheap-mini"
    assert first["prompt_tokens"] > 0 and first["cost_usd"] > 0 and first["latency_ms"] > 0
    assert (first["cache"], second["cache"], second["cost_usd"]) == ("miss", "exact", 0)
    usage = client.get("/v1/usage", headers=A).json()
    assert usage["requests"] == 2 and usage["cache_hits"] == 1


def test_wrong_key_is_rejected(client):
    r = client.post(
        "/v1/chat/completions", headers={"Authorization": "Bearer nope"}, json=body("x")
    )
    assert r.status_code == 401
