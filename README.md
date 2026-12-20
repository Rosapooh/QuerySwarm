# QuerySwarm

![CI](https://github.com/Rosapooh/QuerySwarm/actions/workflows/ci.yml/badge.svg)

**A multi-agent orchestration engine built on the Claude API.**
Send in any query. A coordinator agent breaks it into a graph of tasks and assigns each one
to a specialist agent. The engine runs those tasks in parallel, honouring their dependencies,
and a synthesizer merges the results into one answer.

The orchestration, the agent loop and the scheduler are written by hand in plain `asyncio`;
no agent framework is used.

```
            query
              │
        ┌─────▼──────┐
        │Coordinator │  plans a task DAG over the agent roster (validated, self-repairing)
        └─────┬──────┘
      ┌───────┼────────┐
   ┌──▼─┐  ┌──▼─┐   ┌──▼─┐
   │ t1 │  │ t2 │   │ t3 │   independent tasks run concurrently (bounded)
   └──┬─┘  └──┬─┘   └──┬─┘
      └───┬───┘        │
       ┌──▼─┐          │     t4 starts the moment t1 and t2 finish
       │ t4 │          │
       └──┬─┘          │
        ┌─▼────────────▼┐
        │  Synthesizer  │  final answer, streamed
        └───────────────┘
```

## Features

| Capability | Where |
|---|---|
| LLM task planning into a dependency graph (DAG) | `coordinator.py` |
| Plan validation (unknown agents, missing deps, cycles, size) + one auto-repair retry | `validate_plan`, `Coordinator.plan` |
| Dependency-aware parallel scheduler with a concurrency limit | `SwarmEngine.execute` |
| Failure isolation: a failed task skips only its dependents | `SwarmEngine.execute` |
| One generic hand-written tool loop for every agent (client and server tools, `pause_turn`) | `agent.py` |
| Declarative agents: an agent is just an `AgentSpec` | `roster.py` |
| `@tool` decorator that turns any Python function into a strict-schema tool | `tools.py` |
| Safe AST calculator (no `eval`) | `tools.py` |
| Structured outputs validated by Pydantic | `schemas.py`, `llm.py` |
| Refusal handling with server-side fallback, streaming, prompt caching | `llm.py` |
| Token and cost tracking per agent | `UsageTracker` |
| Offline test suite with a scripted fake LLM | `tests/` |

## Default agent roster

| Agent | Role | Tools |
|---|---|---|
| `researcher` | Up-to-date facts with sources | web search, current date/time |
| `analyst` | Calculations and comparisons | calculator |
| `engineer` | Code, architecture, technical design | none |
| `reviewer` | Checks other agents' work for errors | none |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev]"
```

> **Windows PowerShell:** if `activate` fails with *"running scripts is disabled on this system"*,
> either run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first (this affects
> only the current window), or skip activation and call the tools directly, e.g.
> `.venv\Scripts\queryswarm-web.exe --demo`.

Authenticate with the Claude API (needs a Claude Console account, which is separate from claude.ai):

```bash
ant auth login        # browser sign-in, or set ANTHROPIC_API_KEY instead
```

### Using Google Gemini instead (has a free tier)

Set `GEMINI_API_KEY` (from Google AI Studio) and choose the provider. In PowerShell:

```powershell
$env:QUERYSWARM_PROVIDER = "gemini"
$env:QUERYSWARM_GEMINI_RPM = "10"     # your requests-per-minute limit, from AI Studio
```

Every command then runs on `gemini-3.5-flash-lite`, and evaluations are graded by
`gemini-decision-2`. Requests are spaced to stay under the per-minute limit, and temporary errors are
retried. There is no web search on Gemini, so the researcher answers from the model's own knowledge
and is told not to invent sources. Costs show as $0 because free-tier prices are assumed.

## Usage

CLI:

```bash
queryswarm "Compare PostgreSQL and MongoDB for a 10M-user chat app, estimate monthly storage for 50 messages/user/day at 1 KB each, and sketch the schema." --out answers/chat-db.md
```

Python, with your own agents and tools:

```python
from queryswarm import AgentSpec, SwarmEngine, default_agents, tool


@tool(description="Look up an order by id.", schema={"order_id": {"type": "string"}})
def lookup_order(order_id: str) -> str: ...


support = AgentSpec(
    name="support",
    role="Looks up customer orders.",
    system="You are a support agent.",
    tools=[lookup_order],
    effort="low",
)

result = await SwarmEngine(agents=[*default_agents(), support]).run("Where is order A-100?")
print(result.answer)
```

There is a runnable version in `examples/custom_agents.py`.

## Web UI

```bash
queryswarm-web --demo      # simulated agents: no API key, no cost (great for demos and recordings)
queryswarm-web             # live: real Claude API calls
```

Then open <http://127.0.0.1:8000>. The page shows:

- **A live task graph:** the coordinator's plan drawn as a DAG. Nodes pulse while their agent
  works and turn green, red or amber (done, failed or skipped as a dependent of a failed task).
- **Task details:** click any node to see its agent, instruction, tool-call count and full output.
- **The streaming answer:** the synthesizer's Markdown answer appears as it's written.
- **Live stats:** elapsed time, API calls, tokens and estimated cost.

How it works: `POST /api/runs` starts a run in the background, and `GET /api/runs/{id}/events`
streams the engine's structured events as Server-Sent Events. Each run keeps an append-only
event log, so a client that reconnects resumes from `Last-Event-ID` without missing or
duplicating anything. Model output is rendered by a small Markdown renderer that escapes all
HTML first, so an answer can't inject script into the page. The server binds to localhost, caps
concurrent runs and limits query length.

### Public deployment

Live mode on a public address needs two environment variables; without an access code the
server refuses to start:

| Variable | Effect |
|---|---|
| `QUERYSWARM_ACCESS_CODE` | Visitors must enter this code to start a run (the page shows a field for it). |
| `QUERYSWARM_DAILY_BUDGET_USD` | New runs are refused once today's estimated token spend (UTC) reaches this amount. |

The budget is kept in memory, so it resets if the server restarts; set a spend limit in the
Claude Console as well. `render.yaml` deploys to Render this way: set `ANTHROPIC_API_KEY` and
`QUERYSWARM_ACCESS_CODE` in the service's Environment tab.

## Evaluation: does multi-agent actually beat one agent?

`queryswarm-eval` benchmarks the swarm against a **single-agent baseline**: one agent with
the same model and every tool the swarm has. Because the model and tools match, the comparison
measures only the multi-agent design itself.

- **Benchmark:** 20 queries in `evals/benchmark.jsonl` across four categories:
  quantitative analysis, engineering design, technical knowledge, and mixed. The maths answers
  were computed and checked in advance.
- **Judge:** an LLM grades each answer **blind** (it never sees which system wrote it). It
  checks every key point (a wrong number counts as missed) and scores correctness, completeness
  and clarity, plus an overall 1-10 score.
- **Metrics:** quality, key-point coverage, success rate, latency and cost per query, a
  head-to-head win/tie/loss count, and a per-category breakdown. A crashed run scores 0, so
  unreliability shows up in the quality numbers.

```bash
queryswarm-eval --limit 3          # cheap smoke run on 3 queries
queryswarm-eval                    # full benchmark: 20 queries x 2 systems
```

Each run writes `evals/results/<timestamp>/results.jsonl` (every answer and verdict) and
`summary.md` (the tables). It asks for confirmation first because it uses your API quota or money.
Results are saved after every run; if a daily quota stops it, continue with `--resume <folder>`.

<!-- Paste the Overall table from your latest summary.md here. -->

**Known limitations:** the judge is the same model family as the systems it grades, and 20
queries is a small sample, so treat small score differences as noise. Run the benchmark more
than once before drawing conclusions.

## Tests and CI

```bash
pytest                         # offline: a scripted fake LLM, no API key needed
ruff check . && ruff format --check .
```

GitHub Actions (`.github/workflows/ci.yml`) runs lint plus the test suite on Python
3.10-3.13 for every push and pull request.

## Configuration

| Environment variable | Default |
|---|---|
| `QUERYSWARM_PROVIDER` | `claude` (or `gemini`) |
| `QUERYSWARM_MODEL` | `claude-opus-5-5` |
| `QUERYSWARM_GEMINI_MODEL` | `gemini-3.5-flash-lite` |
| `QUERYSWARM_GEMINI_JUDGE_MODEL` | `gemini-decision-2` |
| `QUERYSWARM_GEMINI_RPM` | `10` |
| `QUERYSWARM_MAX_PARALLEL` | `4` |
| `QUERYSWARM_MAX_AGENT_TURNS` | `10` |
| `QUERYSWARM_MAX_TASKS` | `8` |

## Design decisions

- **No framework.** Every control-flow decision is visible, small and unit-tested.
- **Plans are untrusted.** The coordinator's plan is model output, so it is validated before
  anything runs; an invalid plan gets one repair attempt with the exact errors.
- **Wide, not deep.** Tasks start the moment their own dependencies finish, not in fixed waves.
- **Tool calls are untrusted too.** Tool arguments are checked, exceptions go back to the model
  as `is_error` results so it can recover, and the calculator never calls `eval`.
- **Bounded cost.** Caps on tasks, turns per agent, searches and parallelism.

## Roadmap ideas

- Per-agent model choice (e.g. `claude-haiku-5-5` for cheap lookups) with a cost/quality comparison
- FastAPI server + web UI that streams the task graph live
- OpenTelemetry tracing per task and per tool call
- Shared memory / blackboard that agents can read and write
