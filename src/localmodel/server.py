"""OpenAI-compatible REST API (chat completions and model list)."""

from __future__ import annotations

import json
import time
from threading import Lock
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .registry import get_model
from .runner import Runner
from .store import installed_models


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.95
    stream: Optional[bool] = False


class _State:
    """Keeps one model loaded at a time; switching models reloads."""

    def __init__(self) -> None:
        self.runner: Optional[Runner] = None
        self.lock = Lock()

    def get(self, model_id: str) -> Runner:
        with self.lock:
            if self.runner is None or self.runner.model_id != model_id:
                self.runner = Runner(model_id)
            return self.runner


def create_app() -> FastAPI:
    app = FastAPI(title="localmodel", version="0.1.0")
    state = _State()

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {"id": m, "object": "model", "owned_by": "localmodel"}
                for m in installed_models()
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatRequest):
        if req.model not in installed_models():
            try:
                get_model(req.model)
            except KeyError:
                raise HTTPException(404, f"Unknown model '{req.model}'")
            raise HTTPException(404, f"Model '{req.model}' is not downloaded")

        runner = state.get(req.model)
        messages = [m.model_dump() for m in req.messages]
        opts = dict(
            max_tokens=req.max_tokens or 512,
            temperature=req.temperature if req.temperature is not None else 0.7,
            top_p=req.top_p if req.top_p is not None else 0.95,
        )
        created = int(time.time())
        cid = f"chatcmpl-{created}"

        if not req.stream:
            with state.lock:
                out = runner.chat(messages, **opts)
            choice = out["choices"][0]
            return {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [
                    {
                        "index": 0,
                        "message": choice["message"],
                        "finish_reason": choice.get("finish_reason"),
                    }
                ],
                "usage": out.get("usage"),
            }

        def event_stream():
            with state.lock:
                for chunk in runner.chat_stream(messages, **opts):
                    delta = chunk["choices"][0]
                    payload = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta.get("delta", {}),
                                "finish_reason": delta.get("finish_reason"),
                            }
                        ],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app
