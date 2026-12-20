"""Aggregate run records into summary statistics and a Markdown report."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any

from .harness import RunRecord


def _stats(records: list[RunRecord]) -> dict[str, Any]:
    ok = [r for r in records if r.error is None]
    return {
        "runs": len(records),
        "succeeded": len(ok),
        # Failed runs count as zero, so unreliability is penalised in the quality scores.
        "overall": round(mean(r.overall for r in records), 2) if records else 0.0,
        "coverage": round(mean(r.coverage for r in records), 3) if records else 0.0,
        "correctness": round(mean(r.correctness for r in ok), 2) if ok else 0.0,
        "seconds": round(mean(r.seconds for r in ok), 1) if ok else 0.0,
        "cost_usd": round(mean(r.cost_usd for r in records), 4) if records else 0.0,
        "tokens": round(mean(r.input_tokens + r.output_tokens for r in records)) if records else 0,
        "api_calls": round(mean(r.api_calls for r in records), 1) if records else 0.0,
    }


def summarize(records: list[RunRecord]) -> dict[str, Any]:
    by_system: dict[str, list[RunRecord]] = defaultdict(list)
    by_system_cat: dict[tuple[str, str], list[RunRecord]] = defaultdict(list)
    for r in records:
        by_system[r.system].append(r)
        by_system_cat[(r.system, r.category)].append(r)

    systems = sorted(by_system)
    summary: dict[str, Any] = {
        "systems": {s: _stats(by_system[s]) for s in systems},
        "categories": {f"{s}/{c}": _stats(rs) for (s, c), rs in sorted(by_system_cat.items())},
        "judge_cost_usd": round(sum(r.judge_cost_usd for r in records), 4),
        "total_cost_usd": round(sum(r.cost_usd + r.judge_cost_usd for r in records), 4),
    }

    if "swarm" in by_system and "single" in by_system:
        swarm = {r.id: r for r in by_system["swarm"]}
        single = {r.id: r for r in by_system["single"]}
        wins = ties = losses = 0
        for qid in swarm.keys() & single.keys():
            diff = swarm[qid].overall - single[qid].overall
            wins += diff > 0
            ties += diff == 0
            losses += diff < 0
        summary["head_to_head"] = {"swarm_wins": wins, "ties": ties, "single_wins": losses}
    return summary


def render_markdown(records: list[RunRecord], title: str = "QuerySwarm evaluation") -> str:
    s = summarize(records)
    lines = [f"# {title}", ""]

    lines += [
        "## Overall",
        "",
        "| System | Overall (1-10) | Key-point coverage | Correctness (1-5) "
        "| Success | Avg latency | Avg cost | Avg tokens | Avg API calls |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, st in s["systems"].items():
        lines.append(
            f"| {name} | {st['overall']:.2f} | {st['coverage']:.0%} | {st['correctness']:.2f} | "
            f"{st['succeeded']}/{st['runs']} | {st['seconds']:.1f}s | ${st['cost_usd']:.3f} | "
            f"{st['tokens']:,} | {st['api_calls']:.1f} |"
        )

    if "head_to_head" in s:
        h = s["head_to_head"]
        lines += [
            "",
            f"**Head to head (overall score per query):** swarm wins {h['swarm_wins']}, "
            f"ties {h['ties']}, single agent wins {h['single_wins']}.",
        ]

    lines += [
        "",
        "## By category",
        "",
        "| System / category | Overall | Coverage | Avg cost |",
        "|---|---|---|---|",
    ]
    for key, st in s["categories"].items():
        lines.append(f"| {key} | {st['overall']:.2f} | {st['coverage']:.0%} | ${st['cost_usd']:.3f} |")

    lines += [
        "",
        "## Per query",
        "",
        "| Query | System | Overall | Coverage | Latency | Cost | Error |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in sorted(records, key=lambda r: (r.id, r.system)):
        err = (r.error or "")[:60].replace("|", "/")
        lines.append(
            f"| {r.id} | {r.system} | {r.overall} | {r.coverage:.0%} | {r.seconds:.1f}s | "
            f"${r.cost_usd:.3f} | {err} |"
        )

    lines += [
        "",
        f"Judge cost: ${s['judge_cost_usd']:.2f}. Total cost: ${s['total_cost_usd']:.2f} "
        "(token cost only; web search fees are extra). Latency includes waiting for API rate limits.",
        "",
    ]
    return "\n".join(lines)
