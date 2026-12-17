"""queryswarm-web: start the web UI.

queryswarm-web            # live mode: real Claude API calls
queryswarm-web --demo     # simulated agents: no API key, no cost
"""

from __future__ import annotations

import argparse
import sys

import uvicorn

from .app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(prog="queryswarm-web", description="QuerySwarm web UI")
    parser.add_argument("--demo", action="store_true", help="Simulated agents: no API key, no cost")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.host not in ("127.0.0.1", "localhost") and not args.demo:
        print(
            "Warning: the UI has no authentication. Anyone who can reach this address "
            "can start runs billed to your Claude account.",
            file=sys.stderr,
        )
    mode = "DEMO (simulated)" if args.demo else "LIVE (Claude API)"
    print(f"QuerySwarm UI [{mode}] on http://{args.host}:{args.port}", file=sys.stderr)
    uvicorn.run(create_app(demo=args.demo), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
