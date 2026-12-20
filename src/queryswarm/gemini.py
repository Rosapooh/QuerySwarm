"""Google Gemini backend: the same three methods as LLM, so the engine doesn't know the difference.

Uses the Interactions API over plain HTTP in stateless mode (the full history is sent each
turn and nothing is stored). Replies are translated into the block format AgentRunner expects.

The free tier has tight limits, so one GeminiClient is shared by every run. It spaces requests
to stay under a per-minute limit, retries temporary errors, and stops when the daily quota is used up.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from types import SimpleNamespace
from typing import Any

import httpx

from . import config
from .llm import LLM, AgentRefusedError, QuotaExhaustedError, T, UsageTracker

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
BLOCKED_CODES = {"safety", "prohibited_content", "blocklist", "content_blocked"}
STOP_REASONS = {"completed": "end_turn", "requires_action": "tool_use", "incomplete": "max_tokens"}


class GeminiError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"Gemini API error {status}: {message}")
        self.status = status


class MinuteLimiter:
    """At most `per_minute` requests in any 60-second window. Callers wait their turn."""

    def __init__(
        self,
        per_minute: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        if per_minute < 1:
            raise ValueError("per_minute must be at least 1")
        self.per_minute = per_minute
        self._clock, self._sleep = clock, sleep
        self._sent: deque[float] = deque()

    async def wait(self) -> None:
        while True:
            now = self._clock()
            while self._sent and now - self._sent[0] >= 60:
                self._sent.popleft()
            if len(self._sent) < self.per_minute:
                self._sent.append(now)  # no await since the check, so no other task can take this slot
                return
            await self._sleep(60 - (now - self._sent[0]))


class GeminiClient:
    """HTTP, rate limiting and retries. Share one instance between all GeminiLLM objects."""

    def __init__(
        self,
        api_key: str | None = None,
        per_minute: int = config.GEMINI_RPM,
        max_retries: int = 4,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise GeminiError(401, "GEMINI_API_KEY is not set")
        self.http = httpx.AsyncClient(
            base_url=BASE_URL, headers={"x-goog-api-key": key}, timeout=180, transport=transport
        )
        self.limiter = MinuteLimiter(per_minute)
        self.judge_limiter = MinuteLimiter(config.GEMINI_JUDGE_RPM)  # each model has its own quota
        self.max_retries = max_retries
        self._sleep = sleep

    async def post(self, path: str, body: dict[str, Any], limiter: MinuteLimiter | None = None) -> dict:
        response = await self._send(path, body, limiter or self.limiter)
        try:
            return json.loads(await response.aread())
        finally:
            await response.aclose()

    async def stream(self, path: str, body: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        response = await self._send(path, {**body, "stream": True}, self.limiter)
        try:
            async for line in response.aiter_lines():
                data = line[5:].strip() if line.startswith("data:") else ""
                if data.startswith("{"):
                    yield json.loads(data)
        finally:
            await response.aclose()

    async def _send(self, path: str, body: dict[str, Any], limiter: MinuteLimiter) -> httpx.Response:
        """Return an open, successful response. Retries happen only before any output is read."""
        for attempt in range(self.max_retries + 1):
            await limiter.wait()
            last_try = attempt == self.max_retries
            try:
                request = self.http.build_request("POST", path, json=body)
                response = await self.http.send(request, stream=True)
            except httpx.TransportError as exc:
                if last_try:
                    raise GeminiError(0, f"could not reach the API ({type(exc).__name__})") from exc
                await self._sleep(2**attempt)
                continue
            if response.status_code == 200:
                return response

            text = (await response.aread()).decode("utf-8", "replace")
            await response.aclose()
            code, message = _error_details(text)
            if code in BLOCKED_CODES:
                raise AgentRefusedError(f"request declined (category={code})")
            if response.status_code == 429 and re.search(r"per\s*_?day|daily", text, re.IGNORECASE):
                raise QuotaExhaustedError("Gemini's daily quota is used up; it resets at midnight Pacific.")
            if response.status_code not in RETRY_STATUS or last_try:
                raise GeminiError(response.status_code, message)
            await self._sleep(_retry_delay(response, text) or 5 * 2**attempt)
        raise AssertionError("unreachable")


def _error_details(text: str) -> tuple[str, str]:
    try:
        error = json.loads(text)["error"]
        return str(error.get("code", "")).lower(), str(error.get("message", ""))[:300]
    except (ValueError, KeyError, TypeError, AttributeError):
        return "", text[:300]


def _retry_delay(response: httpx.Response, text: str) -> float | None:
    """Seconds the server asked us to wait, from the header or the message; at most 90."""
    header = response.headers.get("retry-after", "")
    match = re.search(r'retry(?:Delay"?\s*:\s*"| in )(\d+(?:\.\d+)?)', text, re.IGNORECASE)
    value = header if header.isdigit() else match.group(1) if match else None
    return min(float(value) + 1, 90) if value else None


class GeminiLLM(LLM):
    def __init__(self, client: GeminiClient, model: str = config.GEMINI_MODEL):
        # Deliberately skips LLM.__init__: no Anthropic client is created.
        self.client = client
        self.model = model
        self.usage = UsageTracker(prices=config.GEMINI_PRICES)
        self.quota_exhausted = False

    def _body(self, system: str, steps: Any, effort: str, max_tokens: int) -> dict[str, Any]:
        return {
            "model": self.model,
            "store": False,
            "system_instruction": system,
            "input": steps,
            "generation_config": {"thinking_level": effort, "max_output_tokens": max_tokens},
        }

    async def _post(self, path: str, body: dict[str, Any], limiter: MinuteLimiter | None = None) -> dict:
        try:
            return await self.client.post(path, body, limiter)
        except QuotaExhaustedError:
            self.quota_exhausted = True  # the engine isolates task failures, so leave a visible mark
            raise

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
        body = self._body(system, prompt, effort, max_tokens)
        body["response_format"] = {
            "type": "text",
            "mime_type": "application/json",
            "schema": schema.model_json_schema(),
        }
        data = await self._post("/interactions", body)
        self.usage.add(agent, _usage(data))
        if data.get("status") != "completed":
            raise RuntimeError(f"{agent}: no structured output (status={data.get('status')})")
        return schema.model_validate_json(_text(data))

    async def create(
        self,
        *,
        agent: str,
        messages: list[dict[str, Any]],
        system: str = "",
        tools: list[dict[str, Any]] | None = None,
        effort: str = "medium",
        max_tokens: int = 16000,
        **_: Any,  # Claude-only options such as cache_control
    ) -> Any:
        body = self._body(system, _to_steps(messages), effort, max_tokens)
        functions = [
            {
                "type": "function",
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            }
            for t in tools or []
            if "input_schema" in t  # tools hosted by Anthropic don't exist here
        ]
        if functions:
            body["tools"] = functions
        data = await self._post("/interactions", body)
        self.usage.add(agent, _usage(data))

        stop_reason = STOP_REASONS.get(data.get("status", ""))
        if stop_reason is None:
            raise RuntimeError(f"{agent}: unexpected Gemini status {data.get('status')!r}")
        content = [_to_block(step) for step in data.get("steps", [])]
        return SimpleNamespace(stop_reason=stop_reason, content=content, container=None, usage=None)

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
        parts: list[str] = []
        final: dict[str, Any] = {}
        body = self._body(system, prompt, effort, max_tokens)
        try:
            async for event in self.client.stream("/interactions", body):
                kind, delta = event.get("event_type"), event.get("delta") or {}
                if kind == "step.delta" and delta.get("type") == "text":
                    parts.append(delta["text"])
                    if on_text is not None:
                        on_text(delta["text"])
                elif kind == "interaction.completed":
                    final = event["interaction"]
                elif "error" in event:
                    raise GeminiError(0, str(event["error"])[:300])
        except QuotaExhaustedError:
            self.quota_exhausted = True
            raise
        self.usage.add(agent, _usage(final))
        if not parts or not final:
            raise RuntimeError(f"{agent}: the answer stream ended early")
        return "".join(parts)

    async def decide(self, *, agent: str, text: str, questions: dict[str, dict]) -> dict[str, dict]:
        """Ask a Gemini Decision model yes/no and scoring questions about a text. It writes no text."""
        body = {"model": config.GEMINI_JUDGE_MODEL, "input": text, "questions": questions}
        data = await self._post("/decisions", body, self.client.judge_limiter)
        self.usage.add(agent, _usage(data))
        return data["answers"]


def _usage(data: dict[str, Any]) -> Any:
    u = data.get("usage") or {}
    cached = u.get("total_cached_tokens") or 0
    return SimpleNamespace(
        input_tokens=(u.get("total_input_tokens") or 0) - cached,
        output_tokens=(u.get("total_output_tokens") or 0) + (u.get("total_thought_tokens") or 0),
        cache_read_input_tokens=cached,
    )


def _step_text(step: dict[str, Any]) -> str:
    return "".join(c.get("text", "") for c in step.get("content", []) if c.get("type") == "text")


def _text(data: dict[str, Any]) -> str:
    return "".join(_step_text(s) for s in data.get("steps", []) if s.get("type") == "model_output")


def _to_block(step: dict[str, Any]) -> Any:
    """One Gemini step as an agent block. The raw step is kept so it can be sent back unchanged."""
    if step["type"] == "function_call":
        args = step.get("arguments")
        args = {} if args is None else args
        return SimpleNamespace(type="tool_use", id=step["id"], name=step["name"], input=args, step=step)
    if step["type"] == "model_output":
        return SimpleNamespace(type="text", text=_step_text(step), step=step)
    return SimpleNamespace(type=step["type"], step=step)


def _to_steps(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """AgentRunner's message history as Gemini input steps."""
    steps: list[dict[str, Any]] = []
    names: dict[str, str] = {}  # call id -> tool name; Gemini wants both on a result
    for message in messages:
        content = message["content"]
        if message["role"] == "assistant":
            steps.extend(block.step for block in content)
            names.update({block.id: block.name for block in content if block.type == "tool_use"})
        elif isinstance(content, str):
            steps.append({"type": "user_input", "content": content})
        else:
            for result in content:
                text = f"ERROR: {result['content']}" if result.get("is_error") else result["content"]
                steps.append(
                    {
                        "type": "function_result",
                        "name": names[result["tool_use_id"]],
                        "call_id": result["tool_use_id"],
                        "result": [{"type": "text", "text": text}],
                    }
                )
    return steps
