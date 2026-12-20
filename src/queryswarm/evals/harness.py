"""Runs every (item, system) pair, then judges each answer. Records quality, latency and cost."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from ..llm import LLM, QuotaExhaustedError
from .dataset import EvalItem
from .judge import DecisionJudge, Judge, default_judge
from .systems import System


@dataclass
class RunRecord:
    id: str
    category: str
    system: str
    answer: str
    error: str | None
    seconds: float
    cost_usd: float
    input_tokens: int
    output_tokens: int
    api_calls: int
    judge_cost_usd: float = 0.0
    coverage: float = 0.0  # share of key points covered, 0-1
    overall: int = 0  # judge's 1-10 score; 0 if the run failed
    correctness: int = 0
    completeness: int = 0
    clarity: int = 0
    verdict: dict[str, Any] | None = None
    model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


async def run_eval(
    items: list[EvalItem],
    systems: list[System],
    make_llm: Callable[[], LLM],
    judge: Judge | DecisionJudge | None = None,
    concurrency: int = 2,
    on_progress: Callable[[RunRecord], None] | None = None,
    skip: set[tuple[str, str]] | None = None,
) -> list[RunRecord]:
    """make_llm must return a FRESH LLM each call, so every run's usage is counted separately.

    skip: (item id, system name) pairs that are already done. Raises QuotaExhaustedError when the
    provider's daily quota runs out; interrupted runs aren't recorded, so they can be resumed.
    """
    judge = judge or default_judge()
    skip = skip or set()
    semaphore = asyncio.Semaphore(concurrency)

    async def one(item: EvalItem, system: System) -> RunRecord:
        async with semaphore:
            llm = make_llm()
            start = time.perf_counter()
            answer, error = "", None
            try:
                answer = await system.answer(item.query, llm)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            _stop_if_out_of_quota(llm)
            record = RunRecord(
                id=item.id,
                category=item.category,
                system=system.name,
                answer=answer,
                error=error,
                seconds=round(time.perf_counter() - start, 2),
                cost_usd=round(llm.usage.estimated_cost_usd, 4),
                input_tokens=llm.usage.input_tokens,
                output_tokens=llm.usage.output_tokens,
                api_calls=llm.usage.calls,
            )
            if error is None:
                judge_llm = make_llm()
                try:
                    verdict = await judge.grade(item, answer, judge_llm)
                    record.coverage = round(verdict.coverage(len(item.key_points)), 3)
                    record.overall = verdict.overall
                    record.correctness = verdict.correctness
                    record.completeness = verdict.completeness
                    record.clarity = verdict.clarity
                    record.verdict = verdict.model_dump()
                except Exception as exc:
                    record.error = f"judge failed: {type(exc).__name__}: {exc}"
                _stop_if_out_of_quota(judge_llm)
                record.judge_cost_usd = round(judge_llm.usage.estimated_cost_usd, 4)
        if on_progress:
            on_progress(record)
        return record

    jobs = [one(item, system) for item in items for system in systems if (item.id, system.name) not in skip]
    return list(await asyncio.gather(*jobs))


def _stop_if_out_of_quota(llm: LLM) -> None:
    # A swarm can still answer after some tasks failed, so an answer doesn't prove the quota held out.
    if getattr(llm, "quota_exhausted", False):
        raise QuotaExhaustedError("daily quota used up")
