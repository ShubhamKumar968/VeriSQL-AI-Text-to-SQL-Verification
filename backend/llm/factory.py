"""Swap providers with one config value (LLM_PROVIDER=auto|local|gemini|groq|ollama)."""
from __future__ import annotations

from backend.config import Settings, get_settings
from backend.llm.provider import LLMError, LLMProvider


def resolve_provider_name(settings: Settings) -> str:
    if settings.llm_provider != "auto":
        return settings.llm_provider
    if settings.gemini_api_key.strip():
        return "gemini"
    if settings.groq_api_key.strip():
        return "groq"
    return "local"


def get_provider(settings: Settings | None = None) -> LLMProvider:
    s = settings or get_settings()
    name = resolve_provider_name(s)
    if name == "local":
        from ml.local_llm import LocalHybridProvider
        return LocalHybridProvider()
    if name == "gemini":
        from backend.llm.gemini import GeminiProvider
        return GeminiProvider(s.gemini_api_key, s.gemini_model)
    if name == "groq":
        from backend.llm.groq import GroqProvider
        return GroqProvider(s.groq_api_key, s.groq_model)
    if name == "ollama":
        from backend.llm.ollama import OllamaProvider
        return OllamaProvider(s.ollama_model, s.ollama_host)
    raise LLMError(f"Unknown LLM_PROVIDER: {s.llm_provider!r} (expected 'auto', 'local', 'gemini', 'groq' or 'ollama')")
