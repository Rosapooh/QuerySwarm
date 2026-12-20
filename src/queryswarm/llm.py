"""Thin wrapper around the Anthropic SDK shared by every agent.

Centralises three things so agents stay focused on their own job:
  * refusal handling plus the server-side fallback opt-in
  * token usage and cost accounting across all agents
  * one place to swap in a fake client for tests
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

from anthropic import AsyncAnthropic
from pydantic import BaseModel

from . import config

T = TypeVar("T", bound=BaseModel)


class AgentRefusedError(RuntimeError):
    """Raised when the model (and its fallback) declined the request."""


class QuotaExhaustedError(RuntimeError):
    """Raised when the provider's daily quota is used up, so retrying now is pointless."""


CLAUDE_PRICES = (
    config.PRICE_INPUT_PER_MTOK,
    config.PRICE_OUTPUT_PER_MTOK,
    config.PRICE_CACHE_READ_PER_MTOK,
    config.PRICE_CACHE_WRITE_PER_MTOK,
)


@dataclass
class UsageTracker:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    calls: int = 0
    by_agent: dict[str, int] = field(default_factory=dict)
    prices: tuple[float, float, float, float] = CLAUDE_PRICES  # input, output, cache read, cache write

    def add(self, agent: str, usage: Any) -> None:
        if usage is None:
            return
        self.calls += 1
        self.input_tokens += usage.input_tokens or 0
        self.output_tokens += usage.output_tokens or 0
        self.cache_read_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0
        self.cache_write_tokens += getattr(usage, "cache_creation_input_tokens", 0) or 0
        self.by_agent[agent] = self.by_agent.get(agent, 0) + (usage.output_tokens or 0)

    @property
    def estimated_cost_usd(self) -> float:
        """Token cost only; web search requests are billed separately."""
        tokens = (self.input_tokens, self.output_tokens, self.cache_read_tokens, self.cache_write_tokens)
        return sum(n * price for n, price in zip(tokens, self.prices, strict=True)) / 1_000_000


class LLM:
    quota_exhausted = False

    def __init__(self, client: AsyncAnthropic | None = None, model: str = config.MODEL):
        self.client = client or AsyncAnthropic()
        self.model = model
        self.usage = UsageTracker()

    def _base(self, effort: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "betas": [config.FALLBACK_BETA],
            "fallbacks": "default",
            "output_config": {"effort": effort},
        }

    @staticmethod
    def _check_refusal(agent: str, response: Any) -> None:
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None)
            raise AgentRefusedError(f"{agent}: request declined (category={category})")

    async def parse(
        self,
        *,
        agent: str,
        system: str,
        prompt: str,
        schema: type[T],
        effort: str = "high",
        max_tokens: int = 16000,
    ) -> T:
        """One request whose reply is validated against a Pydantic schema."""
        response = await self.client.beta.messages.parse(
            **self._base(effort),
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_format=schema,
        )
        self.usage.add(agent, response.usage)
        self._check_refusal(agent, response)
        if response.parsed_output is None:
            raise RuntimeError(f"{agent}: no structured output (stop_reason={response.stop_reason})")
        return response.parsed_output

    async def create(
        self, *, agent: str, effort: str = "medium", max_tokens: int = 16000, **kwargs: Any
    ) -> Any:
        """A raw turn, used by agents that run their own tool loop."""
        response = await self.client.beta.messages.create(
            **self._base(effort), max_tokens=max_tokens, **kwargs
        )
        self.usage.add(agent, response.usage)
        self._check_refusal(agent, response)
        return response

    async def stream_text(
        self,
        *,
        agent: str,
        system: str,
        prompt: str,
        effort: str = "high",
        max_tokens: int = 64000,
        on_text: Callable[[str], None] | None = None,
    ) -> str:
        """Stream a long-form answer (avoids HTTP timeouts on big outputs)."""
        async with self.client.beta.messages.stream(
            **self._base(effort),
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            if on_text is not None:
                async for text in stream.text_stream:
                    on_text(text)
            message = await stream.get_final_message()
        self.usage.add(agent, message.usage)
        self._check_refusal(agent, message)
        return "".join(b.text for b in message.content if b.type == "text")
