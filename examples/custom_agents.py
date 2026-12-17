"""Plug your own agents and tools into QuerySwarm.

Run:  python examples/custom_agents.py
"""

import asyncio

from queryswarm import AgentSpec, SwarmEngine, default_agents, tool

# A toy in-memory "database" standing in for a real API or SQL query.
_ORDERS = {"A-100": ("shipped", 129.99), "A-101": ("processing", 42.50), "A-102": ("refunded", 15.00)}


@tool(
    description="Look up an order by id. Returns its status and total in USD.",
    schema={"order_id": {"type": "string", "description": "e.g. A-100"}},
)
def lookup_order(order_id: str) -> str:
    if order_id not in _ORDERS:
        raise KeyError(f"no order {order_id}")
    status, total = _ORDERS[order_id]
    return f"order {order_id}: status={status}, total=${total:.2f}"


support_agent = AgentSpec(
    name="support",
    role="Looks up customer orders in the order system.",
    system="You are a customer-support agent. Use lookup_order to answer questions about orders.",
    tools=[lookup_order],
    effort="low",
)


async def main() -> None:
    engine = SwarmEngine(
        agents=[*default_agents(), support_agent],
        on_event=lambda event, data: print(f"[{event}] {data}"),
    )
    result = await engine.run(
        "What are the statuses of orders A-100 and A-101, and what is their combined total?"
    )
    print("\n" + result.answer)


if __name__ == "__main__":
    asyncio.run(main())
