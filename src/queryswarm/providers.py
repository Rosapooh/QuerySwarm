"""Chooses the model provider from QUERYSWARM_PROVIDER: "claude" (default) or "gemini"."""

from __future__ import annotations

from collections.abc import Callable

from anthropic import AsyncAnthropic

from . import config
from .gemini import GeminiClient, GeminiLLM
from .llm import LLM


def llm_factory() -> Callable[[], LLM]:
    """Return a function that makes a FRESH LLM (its own usage counter) on one shared API client.

    The client is created on first use, so a server can start without credentials.
    """
    if config.PROVIDER == "claude":
        claude: list[AsyncAnthropic] = []

        def make_claude() -> LLM:
            if not claude:
                claude.append(AsyncAnthropic())
            return LLM(client=claude[0])

        return make_claude

    if config.PROVIDER == "gemini":
        gemini: list[GeminiClient] = []

        def make_gemini() -> LLM:
            if not gemini:
                gemini.append(GeminiClient())
            return GeminiLLM(gemini[0])

        return make_gemini

    raise ValueError(f"unknown QUERYSWARM_PROVIDER {config.PROVIDER!r}; use 'claude' or 'gemini'")


def model_name() -> str:
    return config.GEMINI_MODEL if config.PROVIDER == "gemini" else config.MODEL
