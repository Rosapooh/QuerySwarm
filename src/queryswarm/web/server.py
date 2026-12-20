"""queryswarm-web: start the web UI.

queryswarm-web            # live mode: real Claude API calls
queryswarm-web --demo     # simulated agents: no API key, no cost

For a public live deployment set QUERYSWARM_ACCESS_CODE (required to start a run) and
QUERYSWARM_DAILY_BUDGET_USD (new runs are refused once today's estimated spend reaches it).
"""

from __future__ import annotations

import argparse
import os
import sys

import uvicorn

from ..providers import model_name
from .app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(prog="queryswarm-web", description="QuerySwarm web UI")
    parser.add_argument("--demo", action="store_true", help="Simulated agents: no API key, no cost")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    access_code = os.getenv("QUERYSWARM_ACCESS_CODE", "").strip() or None
    budget_env = os.getenv("QUERYSWARM_DAILY_BUDGET_USD", "").strip()
    daily_budget = float(budget_env) if budget_env else None

    public = args.host not in ("127.0.0.1", "localhost")
    if public and not args.demo and not access_code:
        sys.exit(
            "Refusing to start: live mode on a public address needs QUERYSWARM_ACCESS_CODE, "
            "otherwise anyone can start runs billed to your Claude account."
        )

    mode = "DEMO (simulated)" if args.demo else f"LIVE ({model_name()})"
    extras = []
    if access_code:
        extras.append("access code required")
    if daily_budget is not None:
        extras.append(f"daily budget ${daily_budget:g}")
    suffix = f" ({', '.join(extras)})" if extras else ""
    print(f"QuerySwarm UI [{mode}]{suffix} on http://{args.host}:{args.port}", file=sys.stderr)
    uvicorn.run(
        create_app(demo=args.demo, access_code=access_code, daily_budget_usd=daily_budget),
        host=args.host,
        port=args.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
