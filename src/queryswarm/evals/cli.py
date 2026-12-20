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

from .. import config
from ..llm import QuotaExhaustedError
from ..providers import llm_factory, model_name
from .dataset import DEFAULT_BENCHMARK, load_benchmark
from .harness import RunRecord, run_eval
from .report import render_markdown
from .systems import SYSTEMS


def _load(path: Path) -> list[RunRecord]:
    if not path.exists():
        sys.exit(f"Nothing to resume: {path} does not exist")
    lines = path.read_text(encoding="utf-8").splitlines()
    return [RunRecord(**json.loads(line)) for line in lines if line.strip()]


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
    parser.add_argument("--resume", type=Path, help="Continue an unfinished results folder")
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

    out = args.resume or args.out_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    results_file = out / "results.jsonl"
    records = _load(results_file) if args.resume else []
    other_models = {r.model for r in records} - {model_name()}
    if other_models:
        sys.exit(f"Those results used {', '.join(sorted(other_models))}, not {model_name()}; don't mix them.")
    done = {(r.id, r.system) for r in records}

    runs = sum((i.id, s.name) not in done for i in items for s in systems)
    price = (
        "This uses your Gemini quota."
        if config.PROVIDER == "gemini"
        else "This calls the Claude API and costs real money."
    )
    print(
        f"{len(items)} queries x {len(systems)} systems on {model_name()}: {runs} runs to do, "
        f"each judged once. {price}",
        file=sys.stderr,
    )
    if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
        sys.exit("Aborted.")

    out.mkdir(parents=True, exist_ok=True)

    def progress(r: RunRecord) -> None:
        r.model = model_name()
        records.append(r)
        with results_file.open("a", encoding="utf-8") as f:  # saved at once, so a crash loses nothing
            f.write(json.dumps(r.to_dict()) + "\n")
        status = f"ERROR {r.error}" if r.error else f"overall {r.overall}/10, coverage {r.coverage:.0%}"
        print(f"  {r.id} [{r.system}] {status} ({r.seconds:.0f}s, ${r.cost_usd:.3f})", file=sys.stderr)

    try:
        asyncio.run(
            run_eval(
                items,
                systems,
                make_llm=llm_factory(),
                concurrency=args.concurrency,
                on_progress=progress,
                skip=done,
            )
        )
    except QuotaExhaustedError:
        sys.exit(
            f"Daily quota used up; {len(records)} results are saved. "
            f"After it resets, run the same command again with: --resume {out}"
        )

    report = render_markdown(records)
    (out / "summary.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
