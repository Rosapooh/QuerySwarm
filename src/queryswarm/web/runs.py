"""Run management: each run executes in the background and records an append-only event log.

Clients stream the log over SSE. Because the log is kept, a client that reconnects
(or opens the run late) replays everything it missed, then follows live.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import anthropic

from ..engine import SwarmEngine
from ..llm import LLM


class TooManyRunsError(RuntimeError):
    pass


@dataclass
class Run:
    id: str
    query: str
    events: list[dict[str, Any]] = field(default_factory=list)
    finished: bool = False
    task: asyncio.Task[None] | None = None
    _changed: asyncio.Event = field(default_factory=asyncio.Event)

    def publish(self, event: str, data: dict[str, Any]) -> None:
        self.events.append({"seq": len(self.events), "type": event, "data": data})
        changed, self._changed = self._changed, asyncio.Event()
        changed.set()  # wake every stream waiting for new events

    def finish(self) -> None:
        self.finished = True
        changed, self._changed = self._changed, asyncio.Event()
        changed.set()

    async def stream(self, start: int = 0) -> AsyncIterator[dict[str, Any]]:
        i = start
        while True:
            while i < len(self.events):
                yield self.events[i]
                i += 1
            if self.finished:
                return
            await self._changed.wait()


def _friendly_error(exc: BaseException) -> str:
    if isinstance(exc, anthropic.AuthenticationError):
        return "Not authenticated with the Claude API. Run `ant auth login` or set ANTHROPIC_API_KEY."
    if isinstance(exc, anthropic.RateLimitError):
        return "Rate limited by the Claude API. Try again shortly."
    if isinstance(exc, anthropic.APIConnectionError):
        return "Could not reach the Claude API."
    if isinstance(exc, anthropic.APIStatusError):
        return f"Claude API error {exc.status_code}: {exc.message}"
    return f"{type(exc).__name__}: {exc}"


class RunManager:
    def __init__(self, make_llm: Callable[[], LLM], max_active: int = 2, keep: int = 50):
        self.make_llm = make_llm
        self.max_active = max_active
        self.keep = keep
        self.runs: OrderedDict[str, Run] = OrderedDict()

    @property
    def active(self) -> int:
        return sum(not r.finished for r in self.runs.values())

    def get(self, run_id: str) -> Run | None:
        return self.runs.get(run_id)

    def start(self, query: str) -> Run:
        if self.active >= self.max_active:
            raise TooManyRunsError(f"at most {self.max_active} runs at a time")
        run = Run(id=uuid.uuid4().hex[:12], query=query)
        self.runs[run.id] = run
        self._evict()
        run.task = asyncio.create_task(self._execute(run))
        return run

    async def _execute(self, run: Run) -> None:
        start = time.perf_counter()
        try:
            engine = SwarmEngine(llm=self.make_llm(), on_event=run.publish)
            result = await engine.run(run.query)
            usage = result.usage
            run.publish(
                "done",
                {
                    "answer": result.answer,
                    "seconds": round(result.seconds, 1),
                    "succeeded": result.succeeded,
                    "total": len(result.results),
                    "usage": {
                        "calls": usage.calls,
                        "input_tokens": usage.input_tokens,
                        "output_tokens": usage.output_tokens,
                        "cost_usd": round(usage.estimated_cost_usd, 4),
                    },
                },
            )
        except asyncio.CancelledError:
            run.publish("error", {"message": "Run cancelled."})
            raise
        except Exception as exc:
            run.publish(
                "error", {"message": _friendly_error(exc), "seconds": round(time.perf_counter() - start, 1)}
            )
        finally:
            run.finish()

    def _evict(self) -> None:
        while len(self.runs) > self.keep:
            oldest_id = next((rid for rid, r in self.runs.items() if r.finished), None)
            if oldest_id is None:
                return
            del self.runs[oldest_id]

    async def shutdown(self) -> None:
        tasks = [r.task for r in self.runs.values() if r.task and not r.task.done()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
