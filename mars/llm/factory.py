"""Provider selection. Swapping `LLM_PROVIDER` is the only thing that should change."""

from __future__ import annotations

from mars.config.settings import get_env
from mars.llm.base import LLMProvider
from mars.llm.claude import ClaudeProvider
from mars.llm.gemini import GeminiProvider

_PROVIDERS: dict[str, type[LLMProvider]] = {
    "gemini": GeminiProvider,
    "claude": ClaudeProvider,
}


def get_provider() -> LLMProvider:
    name = (get_env("LLM_PROVIDER") or "gemini").lower()
    try:
        provider_cls = _PROVIDERS[name]
    except KeyError:
        raise ValueError(
            f"Unknown LLM_PROVIDER: {name!r} (expected one of {sorted(_PROVIDERS)})"
        ) from None
    return provider_cls()
