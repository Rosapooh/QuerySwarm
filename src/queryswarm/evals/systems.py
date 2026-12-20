"""The systems under test.

* SwarmSystem        - the full QuerySwarm pipeline (coordinator -> agents -> synthesizer)
* SingleAgentSystem  - the baseline: ONE agent with the same model and every tool the
                       swarm has, so the comparison isolates the multi-agent design itself.
"""

from __future__ import annotations

from typing import Protocol

from ..agent import AgentRunner, AgentSpec
from ..engine import SwarmEngine
from ..llm import LLM
from ..roster import default_agents


class System(Protocol):
    name: str

    async def answer(self, query: str, llm: LLM) -> str: ...


class SwarmSystem:
    name = "swarm"

    async def answer(self, query: str, llm: LLM) -> str:
        result = await SwarmEngine(llm=llm).run(query)
        return result.answer


def _generalist() -> AgentSpec:
    agents = default_agents()
    tools = {t.name: t for a in agents for t in a.tools}
    server_tools = {t["name"]: t for a in agents for t in a.server_tools}
    facts = (
        "Use web search for facts that need sources (cite URLs)."
        if server_tools
        else "You have no web access: never invent sources or URLs, and flag uncertain facts."
    )
    return AgentSpec(
        name="generalist",
        role="Does everything alone.",
        system=(
            "You are an expert assistant. Answer the user's query completely and accurately "
            f"in well-structured Markdown. {facts} Use the calculator for every computation."
        ),
        tools=list(tools.values()),
        server_tools=list(server_tools.values()),
        effort="high",
    )


class SingleAgentSystem:
    name = "single"

    def __init__(self, max_turns: int = 20):
        self.spec = _generalist()
        self.max_turns = max_turns

    async def answer(self, query: str, llm: LLM) -> str:
        out = await AgentRunner(llm, max_turns=self.max_turns).run(self.spec, query)
        return out.text


SYSTEMS: dict[str, type] = {"swarm": SwarmSystem, "single": SingleAgentSystem}
