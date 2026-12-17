"""Synthesizer: merges every task result into one final answer for the user."""

from __future__ import annotations

from collections.abc import Callable

from .llm import LLM
from .schemas import TaskResult

SYSTEM = """You write the final answer for a team of AI agents.
You get the user's query and the outputs of the tasks the team ran.
- Answer the query directly and completely, in well-structured Markdown.
- Use only information from the task outputs; keep any source links they cite.
- Resolve contradictions between agents, or point them out if you can't.
- If a task failed or was skipped, say what is missing instead of inventing it."""


def format_results(results: list[TaskResult]) -> str:
    blocks = []
    for r in results:
        header = f"### Task {r.task_id} ({r.agent}) - {r.status}"
        body = r.output if r.status == "done" else f"(no output: {r.error})"
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks)


class Synthesizer:
    name = "synthesizer"

    def __init__(self, llm: LLM):
        self.llm = llm

    async def synthesize(
        self, query: str, results: list[TaskResult], on_text: Callable[[str], None] | None = None
    ) -> str:
        prompt = f"User query:\n{query}\n\nTask outputs:\n{format_results(results)}"
        return await self.llm.stream_text(
            agent=self.name, system=SYSTEM, prompt=prompt, effort="high", on_text=on_text
        )
