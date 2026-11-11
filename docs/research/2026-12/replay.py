"""Offline observations for c4805cd. This describes behaviour, not desired assertions."""

import asyncio
import json
import logging
import os
import sys
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
PASS = '{"evaluation":"PASS","error_type":"None"}'
FAIL = '{"evaluation":"FAIL","error_type":"Code_Error"}'


def sql(statement):
    return json.dumps({"tool": "sql", "payload": {"query": statement}})


class Scripted:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = 0

    async def ainvoke(self, _messages):
        self.calls += 1
        return AIMessage(content=next(self.outputs))


async def replay():
    from src.agents.critic import critic_node
    from src.core.llm_factory import LLMFactory
    from src.core.workflow import app_workflow as graph
    from src.core.workflow import finalize_node
    from src.tools.sql_engine import SQLEngine

    async def turn(thread, question=None):
        config = {"configurable": {"thread_id": thread}}
        inputs = None
        if question is not None:
            inputs = {
                "messages": [HumanMessage(content=question)],
                "iteration_count": 0,
            }
        async for _ in graph.astream(inputs, config):
            pass
        return await graph.aget_state(config)

    query = sql("SELECT COUNT(*) FROM customers")
    changed = sql("SELECT COUNT(*) FROM orders")
    chart = json.dumps({"tool": "python", "payload": {"code": "print(1)"}})
    report = {}
    with (
        patch("src.core.memory.LongTermMemory") as memory,
        patch.object(LLMFactory, "get_architect_llm") as planner,
        patch.object(LLMFactory, "get_dispatcher_llm") as worker,
        patch.object(SQLEngine, "run", new_callable=AsyncMock) as run_sql,
        patch(
            "src.agents.dispatcher.execute_python_code", new_callable=AsyncMock
        ) as run_chart,
    ):
        memory.return_value.retrieve_memory.return_value = None
        run_sql.return_value = '{"success":true,"data":"[]"}'
        run_chart.return_value = {"status": "success", "output": "ok"}
        for name, actions in (("sql", [query]), ("sql_chart", [query, chart])):
            planner.return_value = Scripted([*actions, "Done"])
            worker.return_value = Scripted(
                [x for action in actions for x in (action, PASS)]
            )
            state = await turn(name, "Show customer count")
            for _ in actions:
                assert state.next == ("dispatcher",)
                state = await turn(name)
            assert not state.next and state.values["final_response"] == "Done"
            report[name + "_llm_calls"] = (
                planner.return_value.calls + worker.return_value.calls
            )

        planner.return_value = Scripted([query, "Done"])
        worker.return_value = Scripted([changed, "invalid JSON"])
        run_sql.return_value = '{"success":false,"data":"simulated DB failure"}'
        pending = await turn("mismatch", "Count customers")
        completed = await turn("mismatch")
        tool_result = completed.values["tool_results"][-1]["result"]
        report["mismatch"] = {
            "pending": json.loads(pending.values["current_plan"])["payload"]["query"],
            "dispatched_to_mock": run_sql.await_args.kwargs["query"],
            "sql_success": json.loads(tool_result["output"])["success"],
            "outer_status": tool_result["status"],
            "critic_on_invalid_json": completed.values["critic_feedback"]["evaluation"],
            "critic_on_missing_result": (await critic_node({}))["critic_feedback"][
                "evaluation"
            ],
        }

        planner.return_value = Scripted([query])
        worker.return_value = Scripted([query, FAIL] * 8)
        state = await turn("retry", "Count customers")
        retries = []
        for _ in range(8):
            if state.next != ("dispatcher",):
                break
            state = await turn("retry")
            retries.append(state.values["retry_count"])
        report["retry"] = {
            "counters": retries,
            "iterations": state.values["iteration_count"],
            "next": state.next,
        }

        planner.return_value = Scripted(["100 customers", "12 orders"])
        await turn("memory", "How many customers?")
        state = await turn("memory", "How many orders?")
        store = memory.return_value.store_memory.call_args
        report["second_turn_stored"] = [*store.args, store.kwargs]
        report["finalize_after_plan_only"] = await finalize_node(
            {
                "messages": [
                    *state.values["messages"][:-1],
                    AIMessage(content=changed),
                ],
                "current_plan": changed,
            }
        )
    return report


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    # The original finalizer deletes residual files in ./exports. Isolate it.
    with (
        TemporaryDirectory() as temp,
        chdir(temp),
        patch.dict(
            os.environ,
            {"MAX_ITERATIONS": "5", "LANGSMITH_TRACING": "false"},
            clear=True,
        ),
        patch("dotenv.load_dotenv", return_value=False),
        patch("docker.from_env", return_value=None),
    ):
        print(json.dumps(asyncio.run(replay()), ensure_ascii=False, indent=2))
