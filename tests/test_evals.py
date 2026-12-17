"""Offline tests for the evaluation harness (fake systems and a fake judge)."""

import asyncio

from queryswarm.evals import EvalItem, Verdict, load_benchmark, render_markdown, run_eval, summarize
from queryswarm.evals.judge import KeyPointCheck
from queryswarm.llm import UsageTracker


class FakeLLM:
    def __init__(self):
        self.usage = UsageTracker()


class FakeSystem:
    def __init__(self, name, answers, fail_on=()):
        self.name, self.answers, self.fail_on = name, answers, set(fail_on)

    async def answer(self, query, llm):
        if query in self.fail_on:
            raise RuntimeError("boom")
        return self.answers[query]


class FakeJudge:
    """Scores 'good' answers 9 with every key point covered, anything else 4 with half covered."""

    async def grade(self, item, answer, llm):
        good = answer == "good"
        points = [
            KeyPointCheck(point=p, covered=good or i % 2 == 0, note="") for i, p in enumerate(item.key_points)
        ]
        return Verdict(
            key_points=points,
            correctness=5 if good else 2,
            completeness=4,
            clarity=4,
            overall=9 if good else 4,
            rationale="",
        )


ITEMS = [
    EvalItem(id="a", category="analysis", query="QA", key_points=["p1", "p2"]),
    EvalItem(id="b", category="knowledge", query="QB", key_points=["p1", "p2"]),
]


def test_benchmark_file_is_valid():
    items = load_benchmark()
    assert len(items) == 20
    assert {i.category for i in items} == {"analysis", "engineering", "knowledge", "mixed"}
    assert all(len(i.key_points) >= 3 for i in items)


def test_verdict_clamps_and_computes_coverage():
    v = Verdict(
        key_points=[
            KeyPointCheck(point="x", covered=True, note=""),
            KeyPointCheck(point="y", covered=False, note=""),
            KeyPointCheck(point="extra", covered=True, note=""),
        ],
        correctness=9,
        completeness=0,
        clarity=3,
        overall=15,
        rationale="",
    ).clamped()
    assert (v.correctness, v.completeness, v.overall) == (5, 1, 10)
    assert v.coverage(expected=2) == 0.5  # an extra point from the judge is ignored


def test_run_eval_scores_systems_and_records_failures():
    swarm = FakeSystem("swarm", {"QA": "good", "QB": "good"})
    single = FakeSystem("single", {"QA": "good", "QB": "meh"}, fail_on={"QA"})
    records = asyncio.run(run_eval(ITEMS, [swarm, single], make_llm=FakeLLM, judge=FakeJudge()))

    by = {(r.id, r.system): r for r in records}
    assert by[("a", "swarm")].overall == 9 and by[("a", "swarm")].coverage == 1.0
    assert by[("a", "single")].error == "RuntimeError: boom" and by[("a", "single")].overall == 0
    assert by[("b", "single")].overall == 4 and by[("b", "single")].coverage == 0.5

    s = summarize(records)
    assert s["systems"]["swarm"]["overall"] == 9.0
    assert s["systems"]["single"]["overall"] == 2.0  # failed run counts as 0
    assert s["systems"]["single"]["succeeded"] == 1
    assert s["head_to_head"] == {"swarm_wins": 2, "ties": 0, "single_wins": 0}

    md = render_markdown(records)
    assert "| swarm | 9.00 | 100% |" in md
    assert "swarm wins 2" in md
