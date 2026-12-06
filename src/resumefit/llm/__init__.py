from resumefit.config import Settings, get_settings
from resumefit.llm.base import (
    ChatMessage,
    EmbedKind,
    LLMProvider,
    LLMUnavailableError,
    ProviderStatus,
)

__all__ = [
    "ChatMessage",
    "EmbedKind",
    "LLMProvider",
    "LLMUnavailableError",
    "ProviderStatus",
    "get_llm",
]


def get_llm(settings: Settings | None = None) -> LLMProvider:
    settings = settings or get_settings()
    common = {
        "chat_model": settings.chat_model,
        "embed_model": settings.embed_model,
        "embed_dimensions": settings.embed_dimensions,
        "document_prefix": settings.embed_document_prefix,
        "query_prefix": settings.embed_query_prefix,
        "timeout": settings.llm_timeout_seconds,
        "max_output_tokens": settings.llm_max_output_tokens,
    }
    if settings.llm_provider == "openai":
        from resumefit.llm.openai_compat import OpenAICompatibleProvider

        return OpenAICompatibleProvider(
            base_url=settings.openai_base_url, api_key=settings.openai_api_key, **common
        )

    from resumefit.llm.ollama import OllamaProvider

    return OllamaProvider(
        base_url=settings.ollama_url, context_tokens=settings.llm_context_tokens, **common
    )
