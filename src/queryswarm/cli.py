"""Command-line entry point: queryswarm "your query" [--out answer.md]"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

import anthropic

from .engine import SwarmEngine
from .gemini import GeminiError
from .llm import QuotaExhaustedError


def _log(stage: str, message: str) -> None:
    print(f"[{stage:>5}] {message}", file=sys.stderr, flush=True)


def _on_event(event: str, data: dict[str, Any]) -> None:
    """Turn the engine's structured events into readable progress lines."""
    if event == "plan_started":
        _log("plan", "Coordinator is planning...")
    elif event == "plan_ready":
        _log("plan", data["reasoning"])
        for t in data["tasks"]:
            deps = f" <- {', '.join(t['depends_on'])}" if t["depends_on"] else ""
            _log("plan", f"  {t['id']} [{t['agent']}]{deps}: {t['instruction']}")
    elif event == "task_started":
        _log("task", f"  {data['task_id']} [{data['agent']}] started")
    elif event == "task_finished":
        detail = f"{data['tool_calls']} tool calls" if data["status"] == "done" else data["error"]
        _log("task", f"  {data['task_id']} {data['status']} ({detail})")
    elif event == "synth_started":
        _log("synth", "Synthesizing final answer...")


def main() -> None:
    parser = argparse.ArgumentParser(prog="queryswarm", description="Multi-agent query engine")
    parser.add_argument("query", help="What you want the swarm to do")
    parser.add_argument("--out", type=Path, help="Write the final answer to this Markdown file")
    args = parser.parse_args()

    try:
        result = asyncio.run(SwarmEngine(on_event=_on_event).run(args.query))
    except anthropic.AuthenticationError:
        sys.exit("Not authenticated. Run `ant auth login` or set ANTHROPIC_API_KEY.")
    except anthropic.APIConnectionError:
        sys.exit("Network error: could not reach the Claude API.")
    except anthropic.APIStatusError as exc:
        sys.exit(f"API error {exc.status_code}: {exc.message}")

    except (GeminiError, QuotaExhaustedError) as exc:
        sys.exit(str(exc))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result.answer, encoding="utf-8")
        _log("done", f"Answer written to {args.out}")
    else:
        print(result.answer)

    u = result.usage
    _log(
        "done",
        f"{result.succeeded}/{len(result.results)} tasks ok, {result.seconds:.0f}s, "
        f"{u.calls} API calls, {u.input_tokens:,} in / {u.output_tokens:,} out tokens, "
        f"~${u.estimated_cost_usd:.2f} (excl. web search)",
    )


if __name__ == "__main__":
    main()
