"""LLM provider for any OpenAI-compatible API (OpenAI, OpenRouter, Groq, LM Studio, vLLM, ...)."""

import logging
import time
from collections.abc import Sequence
from typing import Any

import httpx

from resumefit.llm.base import ChatMessage, EmbedKind, LLMUnavailableError, ProviderStatus

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 64


class OpenAICompatibleProvider:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None,
        chat_model: str,
        embed_model: str,
        embed_dimensions: int,
        document_prefix: str = "",
        query_prefix: str = "",
        timeout: float = 120.0,
        max_output_tokens: int | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.embed_dimensions = embed_dimensions
        self.max_output_tokens = max_output_tokens
        self._prefix = {"document": document_prefix, "query": query_prefix}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport
        )

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._client.post(path, json=payload)
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"LLM API is not reachable: {exc}") from exc
        if response.status_code != 200:
            raise LLMUnavailableError(
                f"LLM API {path} failed ({response.status_code}): {response.text[:300]}"
            )
        return response.json()

    def embed(self, texts: Sequence[str], *, kind: EmbedKind) -> list[list[float]]:
        prefix = self._prefix[kind]
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = [prefix + text for text in texts[start : start + EMBED_BATCH_SIZE]]
            data = self._post("/embeddings", {"model": self.embed_model, "input": batch})
            rows = sorted(data["data"], key=lambda row: row["index"])
            vectors.extend(row["embedding"] for row in rows)

        for vector in vectors:
            if len(vector) != self.embed_dimensions:
                raise LLMUnavailableError(
                    f"{self.embed_model} returned {len(vector)} dimensions, "
                    f"expected {self.embed_dimensions} (check EMBED_DIMENSIONS)"
                )
        return vectors

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.chat_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }
        if self.max_output_tokens:
            payload["max_tokens"] = self.max_output_tokens
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": json_schema},
            }

        started = time.perf_counter()
        data = self._post("/chat/completions", payload)
        usage = data.get("usage") or {}
        logger.info(
            "chat model=%s took=%.1fs prompt_tokens=%s output_tokens=%s",
            self.chat_model,
            time.perf_counter() - started,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )
        return data["choices"][0]["message"]["content"]

    def status(self) -> ProviderStatus:
        try:
            response = self._client.get("/models", timeout=5.0)
            response.raise_for_status()
        except httpx.HTTPError:
            return ProviderStatus(reachable=False)
        # Not every compatible server lists all models, so only report what it does list.
        listed = {m.get("id") for m in response.json().get("data", [])}
        if not listed:
            return ProviderStatus(reachable=True)
        missing = [m for m in (self.chat_model, self.embed_model) if m not in listed]
        return ProviderStatus(reachable=True, missing_models=missing)
