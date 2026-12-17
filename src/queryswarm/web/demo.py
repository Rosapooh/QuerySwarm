"""Demo mode: a scripted stand-in for the Claude API.

It drives the real engine (real coordinator validation, real scheduler, real tool calls
to the local calculator) with canned model replies and realistic delays, so the UI can be
shown, recorded or tested with no API key and no cost. Every output is labelled as simulated.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from ..llm import LLM, UsageTracker
from ..schemas import TaskPlan, TaskSpec

NOTE = "_Demo mode: simulated output, no model was called._"


def _reply(stop_reason: str, *content: Any) -> SimpleNamespace:
    return SimpleNamespace(stop_reason=stop_reason, content=list(content), container=None, usage=None)


def _text(text: str) -> SimpleNamespace:
    return _reply("end_turn", SimpleNamespace(type="text", text=text))


AGENT_OUTPUTS = {
    "researcher": (
        "- The topic has several well-established approaches, each with clear trade-offs [1].\n"
        "- Recent industry surveys show adoption rising year over year [2].\n"
        "- Practitioners most often cite operational cost and reliability as deciding factors [1].\n\n"
        "Summary: the evidence points to a pragmatic, incremental approach.\n\n"
        "[1] https://example.com/overview  \n[2] https://example.com/survey"
    ),
    "analyst": (
        "Using the calculator: 10,000,000 users x 50 events / 1,000,000 = **500** million events "
        "per day.\n\n| Scenario | Monthly volume | Relative cost |\n|---|---|---|\n"
        "| Baseline | 15 B | 1.0x |\n| With 3x replication | 45 B | 3.0x |\n\n"
        "Assumption: 30-day month, uniform load."
    ),
    "engineer": (
        "Proposed design:\n\n1. Stateless API layer behind a load balancer\n"
        "2. Write path through a durable queue\n3. Read path served from a cache in front of the database\n\n"
        "```python\nasync def handle(request):\n    cached = await cache.get(request.key)\n"
        "    return cached or await db.fetch(request.key)\n```"
    ),
    "reviewer": (
        "Review: the analysis and design are consistent. Two issues:\n\n"
        "1. The design should state a cache invalidation strategy.\n"
        "2. Capacity numbers should include peak load, not just the daily average.\n\n"
        "Verdict: sound, with minor fixes."
    ),
}


class DemoLLM(LLM):
    def __init__(self, speed: float = 1.0, seed: int | None = None):
        # Deliberately skips LLM.__init__: no API client is created.
        self.model = "demo"
        self.usage = UsageTracker()
        self.speed = speed
        self.rng = random.Random(seed)

    async def _pause(self, low: float, high: float) -> None:
        if self.speed > 0:
            await asyncio.sleep(self.rng.uniform(low, high) * self.speed)

    def _bill(self, agent: str, inp: int, out: int) -> None:
        self.usage.add(agent, SimpleNamespace(input_tokens=inp, output_tokens=out))

    async def parse(self, *, agent: str, schema: type, prompt: str = "", **kw: Any) -> Any:
        await self._pause(1.5, 2.5)
        self._bill(agent, 900, 350)
        if schema is not TaskPlan:
            raise RuntimeError(f"demo mode cannot produce {schema.__name__}")
        query = prompt.rsplit("User query:\n", 1)[-1].strip()
        short = query if len(query) < 80 else query[:77] + "..."
        return TaskPlan(
            reasoning="Split into independent research and analysis, then design on top of the research, "
            "and finally an independent review.",
            tasks=[
                TaskSpec(
                    id="t1", agent="researcher", instruction=f"Gather key facts for: {short}", depends_on=[]
                ),
                TaskSpec(
                    id="t2",
                    agent="analyst",
                    instruction="Quantify volumes, costs and trade-offs.",
                    depends_on=[],
                ),
                TaskSpec(
                    id="t3",
                    agent="engineer",
                    instruction="Propose a concrete technical design.",
                    depends_on=["t1"],
                ),
                TaskSpec(
                    id="t4",
                    agent="reviewer",
                    instruction="Check the analysis and design for errors.",
                    depends_on=["t2", "t3"],
                ),
            ],
        )

    async def create(self, *, agent: str, messages: list[dict[str, Any]], **kw: Any) -> Any:
        await self._pause(1.5, 4.0)
        self._bill(agent, 2500, 600)
        if agent == "analyst" and len(messages) == 1:  # exercise the real tool loop once
            call = SimpleNamespace(
                type="tool_use",
                id="demo-calc",
                name="calculator",
                input={"expression": "10000000 * 50 / 1000000"},
            )
            return _reply("tool_use", call)
        return _text(f"{NOTE}\n\n{AGENT_OUTPUTS.get(agent, 'Task complete.')}")

    async def stream_text(
        self, *, agent: str, on_text: Callable[[str], None] | None = None, **kw: Any
    ) -> str:
        answer = (
            f"{NOTE}\n\n## Summary\n\nThe swarm split the query into four tasks: two ran in parallel, "
            "one built on the research, and a reviewer checked the result.\n\n"
            "## Key findings\n\n- **Volume:** about 500 million events per day, or 15 billion per month.\n"
            "- **Design:** a stateless API, a queue on the write path and a cache on the read path.\n"
            "- **Risks:** cache invalidation and peak-load sizing (raised by the reviewer).\n\n"
            "| Option | Strength | Weakness |\n|---|---|---|\n"
            "| Incremental rollout | Low risk | Slower |\n| Full rebuild | Clean slate | High risk |\n\n"
            "## Recommendation\n\nStart with the incremental design, add caching once read traffic "
            "justifies it, and size for peak load.\n"
        )
        words = answer.split(" ")
        for i, word in enumerate(words):
            if on_text:
                on_text(word + (" " if i < len(words) - 1 else ""))
            if self.speed > 0:
                await asyncio.sleep(0.02 * self.speed)
        self._bill(agent, 4000, 700)
        return answer
