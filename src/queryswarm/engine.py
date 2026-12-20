"""SwarmEngine: plan -> execute the task DAG in parallel -> synthesize.

         query
           │
     ┌─────▼──────┐
     │Coordinator │  builds a validated task DAG over the agent roster
     └─────┬──────┘
   ┌───────┼────────┐
┌──▼─┐  ┌──▼─┐   ┌──▼─┐
│ t1 │  │ t2 │   │ t3 │   independent tasks run concurrently
└──┬─┘  └──┬─┘   └──┬─┘
   └───┬───┘        │
    ┌──▼─┐          │     t4 starts as soon as t1 and t2 finish
    │ t4 │          │
    └──┬─┘          │
     ┌─▼────────────▼┐
     │  Synthesizer  │  final answer
     └───────────────┘
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from . import config
from .agent import AgentRunner, AgentSpec
from .coordinator import Coordinator
from .llm import LLM, UsageTracker
from .providers import llm_factory
from .roster import default_agents
from .schemas import TaskPlan, TaskResult, TaskSpec
from .synthesizer import Synthesizer

# Structured progress events: (event_type, payload). Event types, in order:
#   plan_started, plan_ready, task_started, task_finished, synth_started, answer_delta
EventHandler = Callable[[str, dict[str, Any]], None]


@dataclass
class SwarmResult:
    query: str
    plan: TaskPlan
    results: list[TaskResult]
    answer: str
    usage: UsageTracker
    seconds: float

    @property
    def succeeded(self) -> int:
        return sum(r.status == "done" for r in self.results)


def usage_snapshot(usage: UsageTracker) -> dict[str, Any]:
    return {
        "calls": usage.calls,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cost_usd": round(usage.estimated_cost_usd, 4),
    }


class SwarmEngine:
    def __init__(
        self,
        agents: list[AgentSpec] | None = None,
        llm: LLM | None = None,
        max_parallel: int = config.MAX_PARALLEL_AGENTS,
        on_event: EventHandler | None = None,
    ):
        self.llm = llm or llm_factory()()
        self.agents = {a.name: a for a in (agents or default_agents())}
        self.coordinator = Coordinator(self.llm, list(self.agents.values()))
        self.runner = AgentRunner(self.llm)
        self.synthesizer = Synthesizer(self.llm)
        self.max_parallel = max_parallel
        self._on_event = on_event

    def emit(self, event: str, **data: Any) -> None:
        if self._on_event is not None:
            self._on_event(event, data)

    async def run(self, query: str) -> SwarmResult:
        start = time.perf_counter()

        self.emit("plan_started")
        plan = await self.coordinator.plan(query)
        self.emit("plan_ready", reasoning=plan.reasoning, tasks=[t.model_dump() for t in plan.tasks])

        results = await self.execute(query, plan)

        if not any(r.status == "done" for r in results):
            raise RuntimeError("every task failed; nothing to synthesize")
        self.emit("synth_started")
        answer = await self.synthesizer.synthesize(
            query, results, on_text=lambda text: self.emit("answer_delta", text=text)
        )

        return SwarmResult(
            query=query,
            plan=plan,
            results=results,
            answer=answer,
            usage=self.llm.usage,
            seconds=time.perf_counter() - start,
        )

    async def execute(self, query: str, plan: TaskPlan) -> list[TaskResult]:
        """Run every task as soon as its dependencies finish, up to max_parallel at once."""
        semaphore = asyncio.Semaphore(self.max_parallel)
        futures: dict[str, asyncio.Task[TaskResult]] = {}

        def finished(result: TaskResult) -> TaskResult:
            self.emit("task_finished", **result.model_dump(), usage=usage_snapshot(self.llm.usage))
            return result

        async def run_task(task: TaskSpec) -> TaskResult:
            upstream = [await futures[d] for d in task.depends_on]
            blocked = [u.task_id for u in upstream if u.status != "done"]
            if blocked:
                return finished(
                    TaskResult(
                        task_id=task.id,
                        agent=task.agent,
                        status="skipped",
                        error=f"dependencies did not finish: {', '.join(blocked)}",
                    )
                )
            async with semaphore:
                self.emit("task_started", task_id=task.id, agent=task.agent)
                try:
                    out = await self.runner.run(self.agents[task.agent], _task_prompt(query, task, upstream))
                except Exception as exc:  # isolate failures: dependents are skipped, others carry on
                    return finished(
                        TaskResult(task_id=task.id, agent=task.agent, status="failed", error=str(exc))
                    )
            return finished(
                TaskResult(
                    task_id=task.id,
                    agent=task.agent,
                    status="done",
                    output=out.text,
                    tool_calls=out.tool_calls,
                )
            )

        # The plan is validated as acyclic, so awaiting dependencies can't deadlock.
        # All futures are created before any of them starts running.
        for task in plan.tasks:
            futures[task.id] = asyncio.create_task(run_task(task))
        return [await futures[t.id] for t in plan.tasks]


def _task_prompt(query: str, task: TaskSpec, upstream: list[TaskResult]) -> str:
    parts = [f"Overall user query (for context):\n{query}", f"Your task:\n{task.instruction}"]
    if upstream:
        context = "\n\n".join(f"--- Output of task {u.task_id} ({u.agent}) ---\n{u.output}" for u in upstream)
        parts.append(f"Results from earlier tasks you depend on:\n{context}")
    return "\n\n".join(parts)
