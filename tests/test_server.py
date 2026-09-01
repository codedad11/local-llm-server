"""Tests for local-llm-server endpoints (offline, TestClient)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from local_llm_server.server import app


def test_list_models():
    client = TestClient(app)
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "list"
    assert len(data["data"]) == 1
    assert data["data"][0]["id"] == "mock-model"


def test_chat_completion():
    client = TestClient(app)
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-model",
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert len(data["choices"]) == 1
    assert "capital of France" in data["choices"][0]["message"]["content"]
    assert data["usage"]["total_tokens"] > 0
