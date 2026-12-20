"""The default agent roster. Pass your own list to SwarmEngine(agents=[...]) to replace it."""

from __future__ import annotations

from . import config
from .agent import AgentSpec
from .tools import calculator, current_datetime, web_search


def _researcher() -> AgentSpec:
    if config.WEB_SEARCH:
        return AgentSpec(
            name="researcher",
            role="Finds up-to-date facts on the web and reports them with source URLs.",
            system=(
                "You are a research specialist. Use web search to answer your task. "
                "Prefer primary, recent sources. Cite the URL for every fact. "
                "Report findings as concise bullet points, then a one-paragraph summary."
            ),
            tools=[current_datetime],
            server_tools=[web_search(max_uses=5)],
            effort="medium",
        )
    # A model told to "cite the URL" without a search tool invents URLs, so the prompt changes too.
    return AgentSpec(
        name="researcher",
        role="Recalls established facts from its own knowledge (no web access) and flags uncertainty.",
        system=(
            "You are a research specialist without web access. Answer from your own knowledge. "
            "Never invent sources or URLs. Say clearly which facts may be outdated or uncertain. "
            "Report findings as concise bullet points, then a one-paragraph summary."
        ),
        tools=[current_datetime],
        effort="medium",
    )


def default_agents() -> list[AgentSpec]:
    return [
        _researcher(),
        AgentSpec(
            name="analyst",
            role="Does quantitative analysis, comparisons and calculations; never guesses numbers.",
            system=(
                "You are a quantitative analyst. Use the calculator tool for every computation; "
                "never do arithmetic in your head. Show inputs, method and results clearly, "
                "and state your assumptions."
            ),
            tools=[calculator],
            effort="high",
        ),
        AgentSpec(
            name="engineer",
            role="Designs systems and writes code, architecture plans and technical explanations.",
            system=(
                "You are a senior software engineer. Produce correct, idiomatic, production-quality "
                "code and designs. Explain trade-offs briefly. Use fenced code blocks."
            ),
            effort="high",
        ),
        AgentSpec(
            name="reviewer",
            role="Critically checks other tasks' outputs for errors, gaps and unsupported claims.",
            system=(
                "You are a rigorous reviewer. Check the outputs you are given for factual errors, "
                "logical gaps, bugs and unsupported claims. List each issue with a concrete fix, "
                "then give an overall verdict."
            ),
            effort="high",
        ),
    ]
