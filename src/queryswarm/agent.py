"""Agents: a declarative spec plus one generic, hand-written tool-use loop.

Any agent is just an AgentSpec (name, role, system prompt, tools, effort).
AgentRunner drives the model <-> tool loop for all of them, so adding a new
agent needs no new loop code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import config
from .llm import LLM
from .tools import Tool


@dataclass(frozen=True)
class AgentSpec:
    name: str
    role: str  # one line, shown to the coordinator when it assigns tasks
    system: str
    tools: list[Tool] = field(default_factory=list)
    server_tools: list[dict[str, Any]] = field(default_factory=list)  # e.g. web_search()
    effort: str = "medium"


@dataclass
class AgentOutput:
    text: str
    tool_calls: int


class AgentRunner:
    def __init__(self, llm: LLM, max_turns: int = config.MAX_AGENT_TURNS):
        self.llm = llm
        self.max_turns = max_turns

    async def run(self, spec: AgentSpec, prompt: str) -> AgentOutput:
        tools_by_name = {t.name: t for t in spec.tools}
        tool_defs = [*spec.server_tools, *(t.definition() for t in spec.tools)]
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        container_id: str | None = None
        tool_calls = 0

        for _ in range(self.max_turns):
            kwargs: dict[str, Any] = {}
            if tool_defs:
                kwargs["tools"] = tool_defs
            if container_id:
                kwargs["container"] = container_id

            response = await self.llm.create(
                agent=spec.name,
                effort=spec.effort,
                system=spec.system,
                messages=messages,
                cache_control={"type": "ephemeral"},  # history grows each turn; reuse the prefix
                **kwargs,
            )
            container = getattr(response, "container", None)
            if container is not None:
                container_id = container.id  # keep server-tool state across turns

            # Append the full content unchanged so tool and thinking blocks stay valid.
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "pause_turn":
                continue  # a server tool loop paused; resend to resume

            if response.stop_reason == "tool_use":
                calls = [b for b in response.content if b.type == "tool_use"]
                tool_calls += len(calls)
                results = [await self._execute(b, tools_by_name) for b in calls]
                messages.append({"role": "user", "content": results})  # all results in one message
                continue

            if response.stop_reason == "max_tokens":
                raise RuntimeError(f"{spec.name}: reply cut off at max_tokens")

            text = "".join(b.text for b in response.content if b.type == "text").strip()
            return AgentOutput(text=text, tool_calls=tool_calls)

        raise RuntimeError(f"{spec.name}: no final answer after {self.max_turns} turns")

    @staticmethod
    async def _execute(block: Any, tools: dict[str, Tool]) -> dict[str, Any]:
        result: dict[str, Any] = {"type": "tool_result", "tool_use_id": block.id}
        tool_impl = tools.get(block.name)
        if tool_impl is None:
            return {**result, "content": f"Unknown tool: {block.name}", "is_error": True}
        if not isinstance(block.input, dict):
            return {**result, "content": "Tool input must be a JSON object", "is_error": True}
        try:
            return {**result, "content": await tool_impl(block.input)}
        except Exception as exc:  # report the failure to the model so it can recover
            return {**result, "content": f"{type(exc).__name__}: {exc}", "is_error": True}
