"""Typed contracts that flow through the engine."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TaskSpec(BaseModel):
    id: str = Field(description="Short unique id, e.g. 't1'.")
    agent: str = Field(description="Name of the agent from the roster that should do this task.")
    instruction: str = Field(description="Self-contained instruction for that agent.")
    depends_on: list[str] = Field(description="Ids of tasks whose output this task needs. Empty if none.")


class TaskPlan(BaseModel):
    reasoning: str = Field(description="One or two sentences on how the query was split.")
    tasks: list[TaskSpec]


class TaskResult(BaseModel):
    task_id: str
    agent: str
    status: Literal["done", "failed", "skipped"]
    output: str = ""
    error: str | None = None
    tool_calls: int = 0
