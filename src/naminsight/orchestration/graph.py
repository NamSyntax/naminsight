"""The durable graph carries references only. The journal owns actual approvals and results."""

from collections.abc import Awaitable, Callable
from typing import TypedDict

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from naminsight.domain import DataError


class Gate(TypedDict):
    actor: str
    thread: str
    run_id: str
    fingerprint: str
    approved: bool


def approval(state: Gate) -> dict[str, bool]:
    decision = interrupt({"run_id": state["run_id"], "fingerprint": state["fingerprint"]})
    if decision["fingerprint"] != state["fingerprint"]:
        raise DataError("approval_mismatch")
    return {"approved": decision["approved"] is True}


def build(saver: AsyncSqliteSaver, execute: Callable[[Gate], Awaitable[dict]]):
    async def dispatch(state: Gate) -> dict:
        return await execute(state)

    graph = StateGraph(Gate)
    graph.add_node("approval", approval)
    graph.add_node("execute", dispatch)
    graph.add_edge(START, "approval")
    graph.add_conditional_edges("approval", lambda s: "execute" if s["approved"] else END)
    graph.add_edge("execute", END)
    return graph.compile(checkpointer=saver)
