"""Benchmark dataset: one JSON object per line with id, category, query and key_points."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, field_validator

DEFAULT_BENCHMARK = Path(__file__).resolve().parents[3] / "evals" / "benchmark.jsonl"


class EvalItem(BaseModel):
    id: str
    category: str
    query: str
    key_points: list[str]

    @field_validator("key_points")
    @classmethod
    def _non_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("each item needs at least one key point")
        return v


def load_benchmark(path: Path = DEFAULT_BENCHMARK) -> list[EvalItem]:
    items = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            items.append(EvalItem.model_validate(json.loads(line)))
        except Exception as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate ids")
    return items
