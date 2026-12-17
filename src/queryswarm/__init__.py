"""QuerySwarm: a multi-agent orchestration engine built on the Claude API."""

from .agent import AgentRunner, AgentSpec
from .engine import SwarmEngine, SwarmResult
from .roster import default_agents
from .tools import Tool, tool, web_search

__all__ = [
    "AgentRunner",
    "AgentSpec",
    "SwarmEngine",
    "SwarmResult",
    "Tool",
    "default_agents",
    "tool",
    "web_search",
]
