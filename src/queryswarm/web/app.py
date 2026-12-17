"""FastAPI application: REST endpoints plus an SSE event stream per run."""

from __future__ import annotations

import hmac
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .. import config
from ..llm import LLM
from ..roster import default_agents
from .demo import DemoLLM
from .runs import BudgetExceededError, DailyBudget, RunManager, TooManyRunsError

STATIC = Path(__file__).parent / "static"


class RunRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)


def create_app(
    demo: bool = False,
    demo_speed: float = 1.0,
    max_active: int = 2,
    access_code: str | None = None,
    daily_budget_usd: float | None = None,
) -> FastAPI:
    """access_code: if set, starting a run needs header X-Access-Code with this value.
    daily_budget_usd: if set, new runs are refused once today's estimated spend reaches it."""
    if demo:
        make_llm: Callable[[], LLM] = lambda: DemoLLM(speed=demo_speed)  # noqa: E731
    else:
        from anthropic import AsyncAnthropic

        client_holder: dict[str, AsyncAnthropic] = {}

        def make_llm() -> LLM:
            if "client" not in client_holder:  # created on first run, so startup needs no credentials
                client_holder["client"] = AsyncAnthropic()
            return LLM(client=client_holder["client"])

    manager = RunManager(make_llm, max_active=max_active, budget=DailyBudget(daily_budget_usd))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await manager.shutdown()

    app = FastAPI(title="QuerySwarm", lifespan=lifespan)
    app.state.manager = manager

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/config")
    async def get_config() -> dict:
        return {
            "demo": demo,
            "model": "simulated" if demo else config.MODEL,
            "access_code_required": bool(access_code),
            "agents": [
                {
                    "name": a.name,
                    "role": a.role,
                    "tools": [t.name for t in a.tools] + [t["name"] for t in a.server_tools],
                }
                for a in default_agents()
            ],
        }

    @app.post("/api/runs", status_code=201)
    async def create_run(body: RunRequest, x_access_code: str | None = Header(default=None)) -> dict:
        if access_code and not hmac.compare_digest((x_access_code or "").encode(), access_code.encode()):
            raise HTTPException(status_code=401, detail="Wrong or missing access code.")
        try:
            run = manager.start(body.query.strip())
        except (TooManyRunsError, BudgetExceededError) as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return {"run_id": run.id}

    @app.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str, request: Request) -> StreamingResponse:
        run = manager.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="unknown run")
        last = request.headers.get("last-event-id")
        start = int(last) + 1 if last and last.isdigit() else 0

        async def sse() -> AsyncIterator[str]:
            async for event in run.stream(start):
                yield f"id: {event['seq']}\ndata: {json.dumps(event)}\n\n"

        return StreamingResponse(
            sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
