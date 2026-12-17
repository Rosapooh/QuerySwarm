"""Web layer tests: drive the real FastAPI app in demo mode (instant, no network)."""

import json

from fastapi.testclient import TestClient

from queryswarm.web import create_app


def read_events(client, run_id, headers=None):
    events = []
    with client.stream("GET", f"/api/runs/{run_id}/events", headers=headers or {}) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def test_config_reports_demo_mode_and_roster():
    with TestClient(create_app(demo=True, demo_speed=0)) as client:
        cfg = client.get("/api/config").json()
        assert cfg["demo"] is True
        assert {a["name"] for a in cfg["agents"]} == {"researcher", "analyst", "engineer", "reviewer"}
        assert client.get("/").status_code == 200


def test_full_run_streams_events_in_order():
    with TestClient(create_app(demo=True, demo_speed=0)) as client:
        run_id = client.post("/api/runs", json={"query": "Design a chat backend"}).json()["run_id"]
        events = read_events(client, run_id)

    types = [e["type"] for e in events]
    assert types[0] == "plan_started" and types[1] == "plan_ready" and types[-1] == "done"
    assert types.count("task_started") == 4 and types.count("task_finished") == 4
    assert "answer_delta" in types
    assert [e["seq"] for e in events] == list(range(len(events)))

    finished = {e["data"]["task_id"]: e["data"] for e in events if e["type"] == "task_finished"}
    assert all(f["status"] == "done" for f in finished.values())
    assert finished["t2"]["tool_calls"] == 1  # the analyst really called the local calculator

    # Dependencies are respected: t3 starts only after t1 finishes; t4 after t2 and t3.
    order = [(e["type"], e["data"].get("task_id")) for e in events]
    assert order.index(("task_finished", "t1")) < order.index(("task_started", "t3"))
    assert order.index(("task_finished", "t3")) < order.index(("task_started", "t4"))

    done = events[-1]["data"]
    assert done["succeeded"] == 4 and done["usage"]["calls"] > 0
    streamed = "".join(e["data"]["text"] for e in events if e["type"] == "answer_delta")
    assert streamed == done["answer"]


def test_reconnect_resumes_after_last_event_id():
    with TestClient(create_app(demo=True, demo_speed=0)) as client:
        run_id = client.post("/api/runs", json={"query": "Design a chat backend"}).json()["run_id"]
        full = read_events(client, run_id)
        resumed = read_events(client, run_id, headers={"Last-Event-ID": "4"})
    assert resumed == full[5:]


def test_rejects_bad_requests():
    with TestClient(create_app(demo=True, demo_speed=0)) as client:
        assert client.post("/api/runs", json={"query": "x"}).status_code == 422
        assert client.post("/api/runs", json={"query": "y" * 3000}).status_code == 422
        assert client.get("/api/runs/nope/events").status_code == 404


def test_limits_concurrent_runs():
    with TestClient(create_app(demo=True, demo_speed=1.0, max_active=1)) as client:
        assert client.post("/api/runs", json={"query": "first query"}).status_code == 201
        assert client.post("/api/runs", json={"query": "second query"}).status_code == 429


def test_access_code_is_required_when_configured():
    with TestClient(create_app(demo=True, demo_speed=0, access_code="s3cret")) as client:
        assert client.get("/api/config").json()["access_code_required"] is True
        body = {"query": "Design a chat backend"}
        assert client.post("/api/runs", json=body).status_code == 401
        assert client.post("/api/runs", json=body, headers={"X-Access-Code": "wrong"}).status_code == 401
        resp = client.post("/api/runs", json=body, headers={"X-Access-Code": "s3cret"})
        assert resp.status_code == 201
        read_events(client, resp.json()["run_id"])


def test_daily_budget_blocks_new_runs_once_spent():
    with TestClient(create_app(demo=True, demo_speed=0, daily_budget_usd=1e-9)) as client:
        run_id = client.post("/api/runs", json={"query": "first query"}).json()["run_id"]
        assert read_events(client, run_id)[-1]["type"] == "done"
        resp = client.post("/api/runs", json={"query": "second query"})
        assert resp.status_code == 429 and "spending limit" in resp.json()["detail"]


def test_daily_budget_resets_on_a_new_day():
    import datetime as dt

    from queryswarm.web.runs import DailyBudget

    day = [dt.date(2026, 1, 1)]
    budget = DailyBudget(1.0, today=lambda: day[0])
    budget.add(1.5)
    assert budget.exhausted()
    day[0] = dt.date(2026, 1, 2)
    assert not budget.exhausted() and budget.spent_usd == 0
