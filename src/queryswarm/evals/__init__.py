"""Evaluation harness: benchmark QuerySwarm against a single-agent baseline."""

from .dataset import EvalItem, load_benchmark
from .harness import RunRecord, run_eval
from .judge import Judge, Verdict
from .report import render_markdown, summarize
from .systems import SingleAgentSystem, SwarmSystem

__all__ = [
    "EvalItem",
    "Judge",
    "RunRecord",
    "SingleAgentSystem",
    "SwarmSystem",
    "Verdict",
    "load_benchmark",
    "render_markdown",
    "run_eval",
    "summarize",
]
