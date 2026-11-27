"""Chat model backends. The agent depends only on the `ChatModel` protocol.

The default is a local model served by Ollama (qwen2.5:7b), so the full evaluation runs on a
laptop GPU at no API cost. Another backend only has to implement `chat`.
"""

from __future__ import annotations

import json
import os
from typing import Any, Protocol

import httpx


class ChatModel(Protocol):
    name: str

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             schema: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return an assistant message: {"role": "assistant", "content": str,
        "tool_calls": [{"function": {"name": str, "arguments": dict}}]}."""
        ...


class LLMError(RuntimeError):
    pass


class OllamaChat:
    def __init__(self, model: str | None = None, host: str | None = None, num_ctx: int = 16384,
                 temperature: float = 0.0, seed: int = 0, timeout: float = 300,
                 transport: httpx.BaseTransport | None = None):
        self.name = model or os.environ.get("BIOAGENT_MODEL", "qwen2.5:7b")
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.options = {"num_ctx": num_ctx, "temperature": temperature, "seed": seed}
        self.client = httpx.Client(timeout=timeout, transport=transport)
        self.tokens = {"prompt": 0, "completion": 0}

    def chat(self, messages, tools=None, schema=None):
        body: dict[str, Any] = {"model": self.name, "messages": messages, "stream": False,
                                "options": self.options}
        if tools:
            body["tools"] = tools
        if schema:
            body["format"] = schema
        try:
            r = self.client.post(f"{self.host}/api/chat", json=body)
        except httpx.TransportError as e:
            raise LLMError(f"cannot reach Ollama at {self.host}: {e}") from e
        if r.status_code != 200:
            raise LLMError(f"Ollama returned {r.status_code}: {r.text[:300]}")
        data = r.json()
        self.tokens["prompt"] += int(data.get("prompt_eval_count") or 0)
        self.tokens["completion"] += int(data.get("eval_count") or 0)
        msg = data.get("message") or {}
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            calls.append({"function": {"name": fn.get("name", ""), "arguments": args}})
        return {"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls}
