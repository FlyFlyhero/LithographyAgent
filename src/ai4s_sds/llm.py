"""Build chat / embedding models from the role settings in config.toml."""
from __future__ import annotations

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .settings import get_settings


def get_chat_model(role: str) -> ChatOpenAI:
    """Return a new ChatOpenAI client for a role, e.g. ``"critic"``."""
    settings = get_settings()
    cfg = settings.model(role)
    provider = settings.provider(cfg.provider)
    return ChatOpenAI(
        model=cfg.model,
        api_key=provider.resolve_api_key(),
        base_url=provider.resolve_base_url(),
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        timeout=cfg.timeout,
        extra_body=cfg.extra_body,
        # OpenAI-compatible gateways only support Chat Completions.
        use_responses_api=False,
    )


def get_embedding_model() -> OpenAIEmbeddings:
    settings = get_settings()
    cfg = settings.embedding
    provider = settings.provider(cfg.provider)
    return OpenAIEmbeddings(
        api_key=provider.resolve_api_key(),
        base_url=provider.resolve_base_url(),
        model=cfg.model,
        check_embedding_ctx_length=False,
        # text-embedding-v3/v4 support reduced dimensions; must match the
        # pgvector index.
        dimensions=cfg.dimensions,
    )
