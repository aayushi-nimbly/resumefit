import json

import httpx
import pytest

from resumefit.config import Settings
from resumefit.llm import ChatMessage, LLMUnavailableError, get_llm
from resumefit.llm.ollama import OllamaProvider
from resumefit.llm.openai_compat import OpenAICompatibleProvider


def openai_provider(handler, dims=3) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        base_url="https://api.example.com/v1/",
        api_key="secret",
        chat_model="chat-m",
        embed_model="embed-m",
        embed_dimensions=dims,
        query_prefix="q: ",
        transport=httpx.MockTransport(handler),
    )


def test_openai_compatible_chat_sends_schema_and_auth():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"a": 1}'}}]})

    reply = openai_provider(handler).chat(
        [ChatMessage("user", "hi")], json_schema={"type": "object"}
    )

    assert reply == '{"a": 1}'
    assert seen["url"] == "https://api.example.com/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["response_format"]["json_schema"]["schema"] == {"type": "object"}


def test_openai_compatible_embed_keeps_input_order_and_prefix():
    def handler(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.content)["input"]
        assert inputs == ["q: a", "q: b"]
        rows = [{"index": 1, "embedding": [0, 1, 0]}, {"index": 0, "embedding": [1, 0, 0]}]
        return httpx.Response(200, json={"data": rows})

    vectors = openai_provider(handler).embed(["a", "b"], kind="query")
    assert vectors == [[1, 0, 0], [0, 1, 0]]


def test_openai_compatible_errors_are_unavailable():
    provider = openai_provider(lambda r: httpx.Response(401, text="bad key"))
    with pytest.raises(LLMUnavailableError, match="401"):
        provider.chat([ChatMessage("user", "hi")])


def test_wrong_embedding_size_is_reported():
    def handler(request):
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 2]}]})

    with pytest.raises(LLMUnavailableError, match="EMBED_DIMENSIONS"):
        openai_provider(handler).embed(["a"], kind="document")


def test_get_llm_picks_the_configured_provider():
    assert isinstance(get_llm(Settings(llm_provider="ollama")), OllamaProvider)
    assert isinstance(
        get_llm(Settings(llm_provider="openai", openai_api_key="k")), OpenAICompatibleProvider
    )
