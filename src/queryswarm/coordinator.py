"""Coordinator: turns a query into a validated task graph (DAG) over the agent roster."""

from __future__ import annotations

from . import config
from .agent import AgentSpec
from .llm import LLM
from .schemas import TaskPlan

SYSTEM = """You are the coordinator of a team of specialist AI agents.
Split the user's query into a small graph of tasks and assign each task to the best agent.
Rules:
- Use only agents from the roster, by exact name.
- Each instruction must be self-contained: the agent sees only its instruction,
  the original query and the outputs of the tasks it depends on.
- Add a dependency only when a task truly needs another task's output;
  independent tasks run in parallel, so keep the graph wide rather than deep.
- Use as few tasks as the query needs (a simple query may need only one).
- Do not add a final "combine everything" task; a synthesizer does that automatically."""


class PlanError(ValueError):
    pass


def validate_plan(plan: TaskPlan, agent_names: set[str], max_tasks: int = config.MAX_TASKS) -> None:
    """Reject plans the engine can't execute: raises PlanError with every problem found."""
    problems: list[str] = []
    ids = [t.id for t in plan.tasks]
    if not plan.tasks:
        problems.append("plan has no tasks")
    if len(plan.tasks) > max_tasks:
        problems.append(f"plan has {len(plan.tasks)} tasks; the maximum is {max_tasks}")
    if len(ids) != len(set(ids)):
        problems.append("task ids are not unique")
    known = set(ids)
    for t in plan.tasks:
        if t.agent not in agent_names:
            problems.append(f"task {t.id}: unknown agent '{t.agent}'")
        for dep in t.depends_on:
            if dep not in known:
                problems.append(f"task {t.id}: depends on unknown task '{dep}'")
            if dep == t.id:
                problems.append(f"task {t.id}: depends on itself")
    if not problems and _has_cycle(plan):
        problems.append("task dependencies contain a cycle")
    if problems:
        raise PlanError("; ".join(problems))


def _has_cycle(plan: TaskPlan) -> bool:
    deps = {t.id: t.depends_on for t in plan.tasks}
    state: dict[str, int] = {}  # 1 = visiting, 2 = done

    def visit(node: str) -> bool:
        if state.get(node) == 1:
            return True
        if state.get(node) == 2:
            return False
        state[node] = 1
        if any(visit(d) for d in deps.get(node, [])):
            return True
        state[node] = 2
        return False

    return any(visit(n) for n in deps)


class Coordinator:
    name = "coordinator"

    def __init__(self, llm: LLM, agents: list[AgentSpec], max_tasks: int = config.MAX_TASKS):
        self.llm = llm
        self.agents = agents
        self.max_tasks = max_tasks

    def _roster(self) -> str:
        lines = []
        for a in self.agents:
            tool_names = [t.name for t in a.tools] + [t["name"] for t in a.server_tools]
            tools = f" (tools: {', '.join(tool_names)})" if tool_names else ""
            lines.append(f"- {a.name}: {a.role}{tools}")
        return "\n".join(lines)

    async def plan(self, query: str) -> TaskPlan:
        prompt = f"Agent roster:\n{self._roster()}\n\nMaximum tasks: {self.max_tasks}\n\nUser query:\n{query}"
        names = {a.name for a in self.agents}
        plan = await self.llm.parse(
            agent=self.name, system=SYSTEM, prompt=prompt, schema=TaskPlan, effort="high"
        )
        try:
            validate_plan(plan, names, self.max_tasks)
            return plan
        except PlanError as exc:
            # One repair attempt: show the coordinator exactly what was wrong.
            repaired = await self.llm.parse(
                agent=self.name,
                system=SYSTEM,
                prompt=f"{prompt}\n\nYour previous plan was invalid: {exc}\n"
                f"Previous plan: {plan.model_dump_json()}\nReturn a corrected plan.",
                schema=TaskPlan,
                effort="high",
            )
            validate_plan(repaired, names, self.max_tasks)
            return repaired
