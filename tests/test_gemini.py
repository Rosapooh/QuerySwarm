"""Offline tests for the Gemini backend: a mock HTTP transport stands in for Google's servers."""

import asyncio
import json

import httpx
import pytest

from queryswarm import config
from queryswarm.agent import AgentRunner, AgentSpec
from queryswarm.evals import EvalItem, run_eval
from queryswarm.evals.judge import DecisionJudge
from queryswarm.gemini import GeminiClient, GeminiError, GeminiLLM, MinuteLimiter
from queryswarm.llm import AgentRefusedError, QuotaExhaustedError
from queryswarm.roster import default_agents
from queryswarm.schemas import TaskPlan
from queryswarm.tools import calculator, web_search

USAGE = {
    "total_input_tokens": 100,
    "total_cached_tokens": 40,
    "total_output_tokens": 7,
    "total_thought_tokens": 3,
}


def output(text):
    return {"type": "model_output", "content": [{"type": "text", "text": text}]}


def reply(status, *steps):
    return httpx.Response(200, json={"status": status, "steps": list(steps), "usage": USAGE})


def make_llm(*responses):
    """A GeminiLLM whose server returns the given responses in order. Also returns requests and sleeps."""
    queue, requests, sleeps = list(responses), [], []

    def handler(request):
        requests.append((request.url.path, json.loads(request.content)))
        return queue.pop(0)

    async def sleep(seconds):
        sleeps.append(seconds)

    client = GeminiClient("k", per_minute=1000, transport=httpx.MockTransport(handler), sleep=sleep)
    return GeminiLLM(client), requests, sleeps


def ask(llm):
    return llm.create(agent="a", messages=[{"role": "user", "content": "hi"}])


def test_tool_loop_sends_history_and_errors_back():
    thought = {"type": "thought", "signature": "sig"}
    good = {"type": "function_call", "id": "c1", "name": "calculator", "arguments": {"expression": "6*7"}}
    bad = {"type": "function_call", "id": "c2", "name": "nope", "arguments": {}}
    llm, requests, _ = make_llm(
        reply("requires_action", thought, good, bad), reply("completed", output("It is 42"))
    )
    spec = AgentSpec(name="x", role="r", system="s", tools=[calculator], server_tools=[web_search()])
    out = asyncio.run(AgentRunner(llm).run(spec, "hi"))

    assert out.text == "It is 42" and out.tool_calls == 2
    first, second = requests[0][1], requests[1][1]
    assert [t["name"] for t in first["tools"]] == ["calculator"]  # Claude's hosted search is dropped
    assert first["store"] is False
    assert second["input"][1:4] == [thought, good, bad]  # model steps go back unchanged
    ok, failed = second["input"][4:]
    assert ok["call_id"] == "c1" and ok["result"][0]["text"] == "42"
    assert failed["name"] == "nope" and failed["result"][0]["text"].startswith("ERROR: Unknown tool")
    assert (llm.usage.calls, llm.usage.input_tokens, llm.usage.output_tokens) == (2, 120, 20)
    assert llm.usage.cache_read_tokens == 80 and llm.usage.estimated_cost_usd == 0


def test_truncated_reply_is_an_error():
    llm, _, _ = make_llm(reply("incomplete", output("It i")))
    with pytest.raises(RuntimeError, match="max_tokens"):
        asyncio.run(AgentRunner(llm).run(AgentSpec(name="x", role="r", system="s"), "hi"))


def test_parse_validates_structured_output():
    plan = {"reasoning": "r", "tasks": [{"id": "t1", "agent": "a", "instruction": "i", "depends_on": []}]}
    llm, requests, _ = make_llm(reply("completed", output(json.dumps(plan))))
    result = asyncio.run(llm.parse(agent="c", system="s", prompt="p", schema=TaskPlan))
    assert result.tasks[0].id == "t1"
    assert "tasks" in requests[0][1]["response_format"]["schema"]["properties"]


def sse(*events):
    return httpx.Response(
        200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    )


def test_stream_text_streams_and_detects_a_cut_stream():
    deltas = [{"event_type": "step.delta", "delta": {"type": "text", "text": t}} for t in ("Hel", "lo")]
    end = {"event_type": "interaction.completed", "interaction": {"status": "completed", "usage": USAGE}}
    llm, _, _ = make_llm(sse(*deltas, end), sse(*deltas))
    seen = []
    answer = asyncio.run(llm.stream_text(agent="s", system="s", prompt="p", on_text=seen.append))
    assert answer == "Hello" and seen == ["Hel", "lo"] and llm.usage.calls == 1
    with pytest.raises(RuntimeError, match="ended early"):
        asyncio.run(llm.stream_text(agent="s", system="s", prompt="p"))


def error(status, message, code="x", **kw):
    return httpx.Response(status, json={"error": {"code": code, "message": message}}, **kw)


def test_retries_temporary_errors_and_honours_the_servers_delay():
    llm, requests, sleeps = make_llm(
        error(429, "Quota exceeded per minute. Please retry in 12.5s."),
        error(503, "busy", headers={"retry-after": "3"}),
        error(500, "oops"),
        reply("completed", output("ok")),
    )
    asyncio.run(ask(llm))
    assert len(requests) == 4 and sleeps == [13.5, 4, 20]


def test_permanent_errors_are_not_retried():
    llm, requests, _ = make_llm(error(400, "bad field"), error(400, "blocked", code="safety"))
    with pytest.raises(GeminiError, match="bad field"):
        asyncio.run(ask(llm))
    with pytest.raises(AgentRefusedError):
        asyncio.run(ask(llm))
    assert len(requests) == 2


def test_daily_quota_stops_at_once():
    llm, requests, _ = make_llm(error(429, "limit GenerateRequestsPerDayPerProject"))
    with pytest.raises(QuotaExhaustedError):
        asyncio.run(ask(llm))
    assert llm.quota_exhausted and len(requests) == 1


def test_minute_limiter_spaces_requests():
    now = [0.0]

    async def sleep(seconds):
        now[0] += seconds

    async def go():
        limiter = MinuteLimiter(2, clock=lambda: now[0], sleep=sleep)
        times = []
        for _ in range(5):
            await limiter.wait()
            times.append(now[0])
        return times

    assert asyncio.run(go()) == [0, 0, 60, 60, 120]


ITEM = EvalItem(id="a", category="c", query="Q", key_points=["p1", "p2"])


def test_decision_judge_maps_scores():
    score = {"type": "score"}
    answers = {
        "point_0": {"type": "noul", "noul": 0.9},
        "point_1": {"type": "noul", "noul": 0.2},
        "correctness": {**score, "score": 4.0},
        "completeness": {**score, "score": 2.0},
        "clarity": {**score, "score": 0.0},
        "overall": {**score, "score": 4.0},
    }
    llm, requests, _ = make_llm(httpx.Response(200, json={"answers": answers, "usage": USAGE}))
    v = asyncio.run(DecisionJudge().grade(ITEM, "the answer", llm))
    assert requests[0][0].endswith("/decisions")
    assert [k.covered for k in v.key_points] == [True, False] and v.coverage(2) == 0.5
    assert (v.correctness, v.completeness, v.clarity, v.overall) == (5, 3, 1, 10)


class System:
    name = "swarm"

    def __init__(self):
        self.calls = []

    async def answer(self, query, llm):
        self.calls.append(query)
        llm.quota_exhausted = True  # e.g. one task failed, but the swarm still produced an answer
        return "partial"


def test_eval_discards_runs_cut_short_by_quota_and_skips_done_ones():
    system, saved = System(), []

    def make():
        return make_llm()[0]

    with pytest.raises(QuotaExhaustedError):
        asyncio.run(run_eval([ITEM], [system], make, judge=DecisionJudge(), on_progress=saved.append))
    assert saved == []
    skipped = asyncio.run(run_eval([ITEM], [system], make, judge=DecisionJudge(), skip={("a", "swarm")}))
    assert skipped == [] and len(system.calls) == 1


def test_researcher_is_not_told_to_cite_urls_without_search(monkeypatch):
    monkeypatch.setattr(config, "WEB_SEARCH", False)
    researcher = default_agents()[0]
    assert researcher.server_tools == [] and "Never invent sources" in researcher.system
