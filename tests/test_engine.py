"""Offline tests: a scripted fake LLM stands in for the API (no key or network needed)."""

import asyncio
from types import SimpleNamespace

import pytest

from queryswarm.agent import AgentRunner, AgentSpec
from queryswarm.coordinator import PlanError, validate_plan
from queryswarm.engine import SwarmEngine
from queryswarm.llm import LLM, UsageTracker
from queryswarm.schemas import TaskPlan, TaskSpec
from queryswarm.tools import calculator, tool


def block(**kw):
    return SimpleNamespace(**kw)


def reply(stop_reason, *content):
    return SimpleNamespace(stop_reason=stop_reason, content=list(content), container=None, usage=None)


def text(t):
    return reply("end_turn", block(type="text", text=t))


class FakeLLM(LLM):
    """parse() returns scripted plans; create() is answered by a per-agent function."""

    def __init__(self, plans, respond):
        self.usage = UsageTracker()
        self.plans = list(plans)
        self.respond = respond  # (agent, messages) -> reply
        self.prompts: dict[str, str] = {}
        self.order: list[str] = []

    async def parse(self, **kw):
        return self.plans.pop(0)

    async def create(self, *, agent, messages, **kw):
        first = messages[0]["content"]
        self.prompts.setdefault(agent + ":" + first[-20:], first)
        self.order.append(agent)
        await asyncio.sleep(0)
        return self.respond(agent, messages)

    async def stream_text(self, *, prompt, **kw):
        return "FINAL\n" + prompt


AGENTS = [
    AgentSpec(name="a", role="agent a", system="s"),
    AgentSpec(name="b", role="agent b", system="s"),
]


def plan(*tasks):
    return TaskPlan(
        reasoning="r",
        tasks=[TaskSpec(id=i, agent=a, instruction=f"do {i}", depends_on=d) for i, a, d in tasks],
    )


# ------------------------------------------------------------------ plan validation


def test_validate_plan_accepts_dag():
    validate_plan(plan(("t1", "a", []), ("t2", "b", []), ("t3", "a", ["t1", "t2"])), {"a", "b"})


@pytest.mark.parametrize(
    "bad, message",
    [
        (plan(("t1", "zzz", [])), "unknown agent"),
        (plan(("t1", "a", ["t9"])), "unknown task"),
        (plan(("t1", "a", ["t2"]), ("t2", "a", ["t1"])), "cycle"),
        (plan(("t1", "a", []), ("t1", "b", [])), "not unique"),
        (TaskPlan(reasoning="r", tasks=[]), "no tasks"),
    ],
)
def test_validate_plan_rejects_bad_plans(bad, message):
    with pytest.raises(PlanError, match=message):
        validate_plan(bad, {"a", "b"})


# ------------------------------------------------------------------ agent tool loop


def test_agent_runner_executes_tools_and_reports_errors():
    @tool(description="boom", schema={})
    def explode():
        raise RuntimeError("kaboom")

    seen = []

    def respond(agent, messages):
        if len(messages) == 1:
            return reply(
                "tool_use",
                block(type="tool_use", id="c1", name="calculator", input={"expression": "6*7"}),
                block(type="tool_use", id="c2", name="explode", input={}),
                block(type="tool_use", id="c3", name="nope", input={}),
            )
        seen.extend(messages[-1]["content"])
        return text("answer is 42")

    spec = AgentSpec(name="x", role="r", system="s", tools=[calculator, explode])
    out = asyncio.run(AgentRunner(FakeLLM([], respond)).run(spec, "hi"))

    assert out.text == "answer is 42" and out.tool_calls == 3
    assert seen[0]["content"] == "42" and "is_error" not in seen[0]
    assert seen[1]["is_error"] and "kaboom" in seen[1]["content"]
    assert seen[2]["is_error"] and "Unknown tool" in seen[2]["content"]


def test_agent_runner_resumes_pause_turn():
    calls = []

    def respond(agent, messages):
        calls.append(1)
        return reply("pause_turn", block(type="server_tool_use")) if len(calls) == 1 else text("done")

    out = asyncio.run(AgentRunner(FakeLLM([], respond)).run(AGENTS[0], "hi"))
    assert out.text == "done" and len(calls) == 2


def test_calculator_rejects_code():
    assert calculator.func("(1200 * 0.07) / 12") == pytest.approx(7.0)
    with pytest.raises(ValueError):
        calculator.func("__import__('os').system('echo hi')")


# ------------------------------------------------------------------ engine


def test_engine_passes_dependency_outputs_downstream():
    p = plan(("t1", "a", []), ("t2", "b", []), ("t3", "a", ["t1", "t2"]))
    llm = FakeLLM([p], lambda agent, m: text(f"output-from-{m[0]['content'].split('do ')[1][:2]}"))
    result = asyncio.run(SwarmEngine(agents=AGENTS, llm=llm).run("query"))

    assert [r.status for r in result.results] == ["done", "done", "done"]
    t3_prompt = next(v for v in llm.prompts.values() if "do t3" in v)
    assert "output-from-t1" in t3_prompt and "output-from-t2" in t3_prompt
    assert "Task t3" in result.answer


def test_engine_skips_dependents_of_failed_task_but_runs_the_rest():
    p = plan(("t1", "a", []), ("t2", "b", []), ("t3", "a", ["t1"]))

    def respond(agent, messages):
        if "do t1" in messages[0]["content"]:
            raise RuntimeError("tool backend down")
        return text("fine")

    result = asyncio.run(SwarmEngine(agents=AGENTS, llm=FakeLLM([p], respond)).run("q"))
    status = {r.task_id: r.status for r in result.results}
    assert status == {"t1": "failed", "t2": "done", "t3": "skipped"}
    assert result.succeeded == 1
