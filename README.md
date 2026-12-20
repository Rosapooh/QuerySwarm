<h1 align="center">QuerySwarm</h1>

<p align="center"><b>A team of AI agents that plans, works in parallel and delivers one answer</b></p>

<p align="center">
  <img src="https://github.com/Rosapooh/QuerySwarm/actions/workflows/ci.yml/badge.svg" alt="CI status">
  <img src="https://img.shields.io/badge/Python%203.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Pydantic-E92063?style=flat-square&logo=pydantic&logoColor=white" alt="Pydantic">
  <img src="https://img.shields.io/badge/Claude-D97757?style=flat-square&logo=anthropic&logoColor=white" alt="Claude">
  <img src="https://img.shields.io/badge/Gemini-4285F4?style=flat-square&logo=googlegemini&logoColor=white" alt="Gemini">
</p>

QuerySwarm is a multi-agent AI engine written in Python. It takes a complex question, splits it into
smaller tasks, gives each task to a specialist AI agent, and combines their work into one answer.

A single AI model has to research, calculate, design and check its own work in one go. QuerySwarm
gives those jobs to separate agents, each with its own instructions and tools, and runs them in
parallel where it can. The planning, scheduling and agent logic are written from scratch, without an
agent framework.

## How it works

```mermaid
flowchart TD
    Q([Your question]) --> C[Coordinator<br>plans a task graph]
    C --> V{Is the plan valid?}
    V -- "No: one retry" --> C
    V -- Yes --> R[Researcher]
    V -- Yes --> A[Analyst]
    R --> E[Engineer]
    A --> W[Reviewer]
    E --> W
    W --> S[Synthesizer<br>combines the results]
    S --> F([Final answer, shown live])
    classDef start fill:#1f4e79,stroke:#1f4e79,color:#ffffff
    classDef step fill:#e8f1fa,stroke:#4a86b8,color:#12304a
    classDef store fill:#fdf1dc,stroke:#d09a3a,color:#4a3208
    classDef good fill:#e3f4e8,stroke:#4a9d66,color:#12381f
    classDef bad fill:#fbe6e4,stroke:#c8645a,color:#4d1712
    class Q,F start
    class C,S step
    class V store
    class R,A,E,W good
```

*An example plan. The coordinator creates a different graph for each question.*

1. **Plan.** A coordinator reads the question and creates a graph of tasks, choosing an agent for each.
2. **Check.** The plan is tested for unknown agents, missing dependencies, cycles and too many tasks.
   A bad plan gets one chance to be corrected.
3. **Run.** Independent tasks run at the same time. A task that needs another task's result starts as
   soon as that result is ready.
4. **Combine.** A synthesizer merges the results into one answer and says clearly if anything is missing.

## Agents

| Agent | Job | Tools |
|---|---|---|
| Researcher | Finds facts and flags uncertainty | Web search (Claude only), date and time |
| Analyst | Does calculations and comparisons | Calculator |
| Engineer | Designs systems and writes code | None |
| Reviewer | Checks the other agents' work for mistakes | None |

## Key features

- **Two AI providers:** runs on Claude or Google Gemini, chosen with one setting.
- **Failure isolation:** if a task fails, only the tasks that depend on it are skipped.
- **Error recovery:** tool errors go back to the agent so it can try again, and temporary API errors
  are retried.
- **Live web page:** shows the task graph, each agent's output and the answer as it is written.
- **Demo mode:** runs the full process with simulated agents, without an API key.
- **Usage tracking:** counts tokens and API calls, and estimates the cost of each run.
- **Access control:** public live use requires an access code and can have a daily spending limit.

## Evaluation

```mermaid
flowchart LR
    B([20 questions]) --> S[Swarm]
    B --> O[Single agent<br>same model and tools]
    S --> J[AI judge<br>does not know who answered]
    O --> J
    J --> R([Quality, speed, tokens, cost])
    classDef start fill:#1f4e79,stroke:#1f4e79,color:#ffffff
    classDef step fill:#e8f1fa,stroke:#4a86b8,color:#12304a
    classDef store fill:#fdf1dc,stroke:#d09a3a,color:#4a3208
    classDef good fill:#e3f4e8,stroke:#4a9d66,color:#12381f
    classDef bad fill:#fbe6e4,stroke:#c8645a,color:#4d1712
    class B,R start
    class S,O good
    class J store
```

More agents are not automatically better, so QuerySwarm includes a benchmark to test it. It compares
the swarm with a single agent that uses the same model and tools, on 20 questions covering analysis,
engineering, general knowledge and mixed topics. An AI judge grades each answer without knowing which
system wrote it. The report covers quality, speed, tokens and cost.

## Specifications

| | |
|---|---|
| Language | Python 3.10+ |
| Concurrency | asyncio, up to 4 agents at once |
| AI models | Claude Opus 5.5 or Gemini 3.5 Flash-Lite by default |
| Web | FastAPI with Server-Sent Events |
| Data validation | Pydantic |
| Limits | 8 tasks per question, 10 turns per agent |
| Testing | pytest, with simulated models and no API key |
| Continuous integration | GitHub Actions on Python 3.10 to 3.13 |
