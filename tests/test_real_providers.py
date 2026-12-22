"""configs/real.yaml against mocked upstreams: the OpenAI and Ollama wire formats, no network."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from gatewaykit.api import create_app
from gatewaykit.config import load_config
from gatewaykit.core.schemas import ChatCompletionRequest
from gatewaykit.gateway import Gateway


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ak-test")
    monkeypatch.setenv("GATEWAY_KEY_TEAM_A", "key-a")
    monkeypatch.setenv("GATEWAY_KEY_TEAM_B", "key-b")


def completion(text, model):
    return {
        "id": "x",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13},
    }


class Upstream:
    """Records requests; answers JSON, SSE, or an error status."""

    def __init__(self, text="B", status=200):
        self.text, self.status, self.seen = text, status, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.seen.append((request, body))
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "down"}})
        if body.get("stream"):
            chunks = [
                {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"content": self.text}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 1}},
            ]
            sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=completion(self.text, body["model"]))


def anthropic_upstream(seen: list):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request, json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                "type": "message",
                "content": [{"type": "text", "text": "Paris"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 9, "output_tokens": 1},
            },
        )

    return handler


def gateway(ollama: Upstream, openai: Upstream, anthropic_seen: list | None = None) -> Gateway:
    cfg = load_config(
        "configs/real.yaml",
        {
            "router": {"impl": "static", "model": "small"},
            "usage": {"impl": "memory"},
            "resilience": {"max_retries": 0, "backoff_base_s": 0},
        },
    )
    deps = {
        "ollama": {"transport": httpx.MockTransport(ollama)},
        "openai": {"transport": httpx.MockTransport(openai)},
        "anthropic": {
            "transport": httpx.MockTransport(
                anthropic_upstream([] if anthropic_seen is None else anthropic_seen)
            )
        },
    }
    return Gateway(cfg, provider_deps=deps)


def ask(gw, model="auto"):
    request = ChatCompletionRequest(
        model=model,
        messages=[{"role": "user", "content": "Which letter?"}],
        metadata={"expected": "B"},
    )
    return asyncio.run(gw.handle(request, "key-a"))


def test_cheap_tier_goes_to_ollama_in_the_openai_wire_format():
    ollama, openai = Upstream("B"), Upstream("never")
    result = ask(gateway(ollama, openai))
    request, body = ollama.seen[0]
    assert str(request.url) == "http://localhost:11434/v1/chat/completions"
    assert body["model"] == "llama3.2:3b"
    assert "metadata" not in body and "authorization" not in request.headers
    assert result.response.text == "B"
    assert (result.record.provider, result.record.prompt_tokens) == ("ollama", 11)
    assert result.record.cost_usd == 0.0
    assert not openai.seen


def test_ollama_down_falls_back_to_openai_with_the_bearer_key():
    ollama, openai = Upstream(status=500), Upstream("B")
    result = ask(gateway(ollama, openai))
    request, body = openai.seen[0]
    assert str(request.url) == "https://api.openai.com/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer sk-test"
    assert body["model"] == "gpt-4o-mini"
    assert result.record.fallback_used and result.record.provider == "openai"
    assert result.record.extra.get("unpriced") is True  # no invented prices for real models


def test_strong_tier_falls_back_from_openai_to_anthropic_messages():
    seen = []
    result = ask(gateway(Upstream("never"), Upstream(status=503), seen), model="large")
    request, body = seen[0]
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == "ak-test"
    assert body["model"] == "claude-sonnet-5-6"
    assert body["messages"] == [{"role": "user", "content": "Which letter?"}]
    assert result.response.text == "Paris"
    assert (result.record.provider, result.record.prompt_tokens) == ("anthropic", 9)
    assert result.record.fallback_used


def test_strong_tier_streams_openai_sse_through_the_gateway():
    openai = Upstream("Paris")
    app = create_app(gateway(Upstream(status=500), openai))
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer key-a"},
            json={
                "model": "large",
                "stream": True,
                "messages": [{"role": "user", "content": "Capital?"}],
            },
        )
    assert response.status_code == 200
    events = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    text = "".join(
        (json.loads(e)["choices"][0]["delta"].get("content") or "")
        for e in events[:-1]
        if json.loads(e)["choices"]
    )
    assert text == "Paris"
    assert openai.seen[0][1]["model"] == "gpt-4o" and openai.seen[0][1]["stream"] is True


def test_real_config_needs_its_keys_in_the_environment(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    cfg = load_config("configs/real.yaml", {"router": {"impl": "static", "model": "small"}})
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Gateway(cfg)
