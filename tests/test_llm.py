import json

import httpx
import pytest

from bioagent.llm import LLMError, OllamaChat


def transport(handler):
    return httpx.MockTransport(handler)


def test_parses_tool_calls_including_string_arguments():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "", "tool_calls": [
            {"function": {"name": "regimen_risk", "arguments": {"drugs": ["a", "b"]}}},
            {"function": {"name": "search_literature", "arguments": '{"query": "x"}'}}]},
            "prompt_eval_count": 10, "eval_count": 3})

    llm = OllamaChat(model="m", host="localhost:1", transport=transport(handler))
    msg = llm.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}], schema={"type": "object"})
    assert [c["function"]["arguments"] for c in msg["tool_calls"]] == [{"drugs": ["a", "b"]}, {"query": "x"}]
    assert seen["format"] == {"type": "object"} and seen["options"]["temperature"] == 0.0
    assert seen["stream"] is False and llm.tokens == {"prompt": 10, "completion": 3}


def test_unparseable_string_arguments_are_kept_raw():
    def handler(request):
        return httpx.Response(200, json={"message": {"tool_calls": [
            {"function": {"name": "t", "arguments": "{oops"}}]}})

    msg = OllamaChat(host="http://h", transport=transport(handler)).chat([])
    assert msg["tool_calls"][0]["function"]["arguments"] == {"_raw": "{oops"}


def test_http_error_raises_llm_error():
    llm = OllamaChat(host="http://h", transport=transport(lambda r: httpx.Response(404, text="model not found")))
    with pytest.raises(LLMError, match="404"):
        llm.chat([])


def test_connection_error_raises_llm_error():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="cannot reach"):
        OllamaChat(host="http://h", transport=transport(handler)).chat([])
