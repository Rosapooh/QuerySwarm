"""queryswarm-eval: run the benchmark and write results.jsonl + summary.md

Examples:
    queryswarm-eval --limit 3                 # quick smoke run on 3 queries
    queryswarm-eval --ids q01,q07 --systems swarm
    queryswarm-eval                           # full benchmark, both systems
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

from anthropic import AsyncAnthropic

from ..llm import LLM
from .dataset import DEFAULT_BENCHMARK, load_benchmark
from .harness import RunRecord, run_eval
from .report import render_markdown
from .systems import SYSTEMS


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="queryswarm-eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--systems", default="swarm,single", help="Comma-separated: swarm,single")
    parser.add_argument("--ids", help="Comma-separated query ids to run (default: all)")
    parser.add_argument("--limit", type=int, help="Run only the first N queries")
    parser.add_argument("--concurrency", type=int, default=2, help="Runs in flight at once")
    parser.add_argument("--out-dir", type=Path, default=Path("evals/results"))
    parser.add_argument("--yes", action="store_true", help="Skip the confirmation prompt")
    args = parser.parse_args()

    items = load_benchmark(args.benchmark)
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [i for i in items if i.id in wanted]
    if args.limit:
        items = items[: args.limit]

    names = [n.strip() for n in args.systems.split(",") if n.strip()]
    unknown = [n for n in names if n not in SYSTEMS]
    if unknown or not items:
        sys.exit(f"Nothing to run (unknown systems: {unknown}, queries: {len(items)})")
    systems = [SYSTEMS[n]() for n in names]

    runs = len(items) * len(systems)
    print(
        f"{len(items)} queries x {len(systems)} systems = {runs} runs, each judged once. "
        "This calls the Claude API and costs real money.",
        file=sys.stderr,
    )
    if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
        sys.exit("Aborted.")

    client = AsyncAnthropic()

    def progress(r: RunRecord) -> None:
        status = f"ERROR {r.error}" if r.error else f"overall {r.overall}/10, coverage {r.coverage:.0%}"
        print(f"  {r.id} [{r.system}] {status} ({r.seconds:.0f}s, ${r.cost_usd:.3f})", file=sys.stderr)

    records = asyncio.run(
        run_eval(
            items,
            systems,
            make_llm=lambda: LLM(client=client),
            concurrency=args.concurrency,
            on_progress=progress,
        )
    )

    out = args.out_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict()) + "\n")
    report = render_markdown(records)
    (out / "summary.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
