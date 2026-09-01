"""Local LLM inference server - OpenAI-compatible API (offline mock model)."""

from __future__ import annotations

import time
import uuid
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "mock-model"
    messages: list[Message]
    temperature: float = 0.7
    max_tokens: Optional[int] = None


class Choice(BaseModel):
    index: int
    message: Message
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: dict


class Model(BaseModel):
    id: str
    object: str = "model"
    owned_by: str = "local"


class MockModel:
    """Deterministic mock model: echoes the last user message."""

    def __init__(self, name: str = "mock-model"):
        self.name = name

    def generate(self, messages: list[Message], max_tokens: Optional[int] = None):
        user_text = " ".join(m.content for m in messages if m.role == "user")
        response = f"[mock-model] {user_text[:120]}"
        tokens = len(response.split())
        return response, tokens


app = FastAPI(title="Local LLM Server (mock)", version="0.1.0")
_model = MockModel()


@app.get("/v1/models")
def list_models():
    return {"data": [Model(id=_model.name).model_dump()], "object": "list"}


@app.post("/v1/chat/completions")
def chat_completion(req: ChatCompletionRequest):
    response_text, tokens = _model.generate(req.messages, req.max_tokens)
    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model=req.model,
        choices=[Choice(index=0, message=Message(role="assistant", content=response_text))],
        usage={"prompt_tokens": 0, "completion_tokens": tokens, "total_tokens": tokens},
    ).model_dump()


def start_server(host: str = "127.0.0.1", port: int = 8000):
    import uvicorn

    uvicorn.run(app, host=host, port=port)
