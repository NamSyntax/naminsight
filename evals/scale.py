"""PostgreSQL query plans on a disposable dataset. Run via scripts/postgres_test.sh."""

import asyncio
import json
import os
import re
import statistics
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import asyncpg

from naminsight.analytics import compile_query, load_catalog, verify
from naminsight.domain import Intent

SOCKET = r"postgresql://postgres@/naminsight_demo\?host=/tmp/naminsight-pg\.[a-zA-Z0-9]{10}/socket"
DAYS = [date(2025, 1, 1) + timedelta(days=i) for i in range(365)]
START, END = date(2025, 6, 1), date(2025, 6, 8)
REPEATS = 5
CASES = {
    "completed": Intent(metric="order_value", status="Completed"),
    "open_ticket_buyers": Intent(metric="order_value", status="Completed", open_only=True),
    "seven_days": Intent(metric="order_value", status="Completed", start=START, end=END),
    "monthly": Intent(metric="order_value", group_by="month"),
}


async def install(conn: asyncpg.Connection) -> tuple[dict, dict]:
    """Extend the original seed. Compute expected values in Python before executing any reports."""
    customers = [(i, ("Silver", "Gold", "Platinum")[i % 3]) for i in range(3, 12_003)]
    tickets = [(5 + i, i // 3 + 3, (i // 3 + 3) % 23 != 0) for i in range(36_000)]
    statuses = ["Completed"] * 7 + ["Cancelled"] * 2 + ["Pending"]
    orders = [
        (5 + i, 3 + (i * 31) % 12_000, 1 + (i * 41) % 999, statuses[(i // 31) % 10], DAYS[i % 365])
        for i in range(120_000)
    ]
    await conn.copy_records_to_table("customers", records=customers, schema_name="demo")
    await conn.copy_records_to_table("support_tickets", records=tickets, schema_name="demo")
    await conn.copy_records_to_table("orders", records=orders, schema_name="demo")
    await conn.execute("ANALYZE demo.customers, demo.orders, demo.support_tickets")
    await conn.execute("SET LOCAL ROLE naminsight_reader")
    if await conn.fetchval("SELECT current_user") != "naminsight_reader":
        raise RuntimeError("Expected the demo reader")

    # Use raw fixture facts, not any aggregate, join or filter from the compiler.
    active = {buyer for _, buyer, resolved in tickets if not resolved}
    active.add(1)  # Original seed has three open tickets for buyer 1.
    monthly: Counter[str] = Counter()
    completed = eligible = weekly = 0
    seed = await conn.fetch("SELECT * FROM analytics.orders WHERE id < 5")
    for _, buyer, amount, status, day in [*seed, *orders]:
        monthly[day.isoformat()[:7]] += amount
        if status == "Completed":
            completed += amount
            if buyer in active:
                eligible += amount
            if START <= day < END:
                weekly += amount
    expected = {
        "completed": ((completed,),),
        "open_ticket_buyers": ((eligible,),),
        "seven_days": ((weekly,),),
        "monthly": tuple(sorted(monthly.items())),
    }
    sizes = {
        "orders": len(orders) + len(seed),
        "customers": len(customers) + 2,
        "tickets": len(tickets) + 4,
        "buyers_with_open_tickets": len(active),
    }
    return sizes, expected


def nodes(plan: dict) -> list[dict]:
    """Keep the plan shape and important row counts without repeating inclusive buffer totals."""
    keys = (
        "Node Type",
        "Relation Name",
        "Index Name",
        "Join Type",
        "Plan Rows",
        "Actual Rows",
        "Actual Loops",
        "Rows Removed by Filter",
        "Sort Method",
        "Sort Space Used",
        "Sort Space Type",
    )
    return [{key: plan[key] for key in keys if key in plan}] + [
        node for child in plan.get("Plans", []) for node in nodes(child)
    ]


async def measure(conn: asyncpg.Connection, intent: Intent, expected: tuple) -> dict:
    query = compile_query(load_catalog(), intent, "postgres", set())
    rows = await conn.fetch(query.sql, *query.params)
    result = verify(intent, [dict(row) for row in rows])
    if result.rows != expected:
        raise RuntimeError(f"Reference mismatch for {intent}")
    plans = []
    for _ in range(REPEATS):
        raw = await conn.fetchval(
            "EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) " + query.sql, *query.params
        )
        plans.append(json.loads(raw)[0])
    times = [plan["Execution Time"] for plan in plans]
    median = statistics.median(times)
    representative = plans[times.index(median)]
    plan = representative["Plan"]
    operations = nodes(plan)
    return {
        "sql": query.sql,
        "params": query.params,
        "expected_rows": expected,
        "verified": True,
        "checks": result.checks,
        "execution_ms": times,
        "median_execution_ms": median,
        "planning_ms": representative["Planning Time"],
        "buffers": {key: value for key, value in plan.items() if key.endswith(" Blocks")},
        "indexes": sorted({node["Index Name"] for node in operations if "Index Name" in node}),
        "operations": operations,
    }


async def benchmark() -> dict:
    dsn = os.environ.get("NAMINSIGHT_TEST_ADMIN_DSN", "")
    if not re.fullmatch(SOCKET, dsn):
        raise SystemExit("Use scripts/postgres_test.sh with its private demo socket")
    conn = await asyncpg.connect(dsn, timeout=5, command_timeout=15)
    try:
        if not await conn.fetchval(
            "SELECT current_database()='naminsight_demo' AND inet_server_addr() IS NULL"
        ):
            raise RuntimeError("Expected disposable PostgreSQL socket")
        counts = """SELECT (SELECT count(*) FROM demo.customers), (SELECT count(*) FROM demo.orders),
                           (SELECT count(*) FROM demo.support_tickets)"""
        if tuple(await conn.fetchrow(counts)) != (2, 4, 4):
            raise RuntimeError("Expected original demo fixture")
        tx = conn.transaction()
        await tx.start()
        try:
            sizes, expected = await install(conn)
            report = {
                "postgres": await conn.fetchval("SHOW server_version"),
                "work_mem": await conn.fetchval("SHOW work_mem"),
                "block_size": await conn.fetchval("SHOW block_size"),
                "fixture": sizes,
                "reader": await conn.fetchval("SELECT current_user"),
                "repeats": REPEATS,
                "queries": {
                    name: await measure(conn, intent, expected[name])
                    for name, intent in CASES.items()
                },
            }
        finally:
            await tx.rollback()
        if tuple(await conn.fetchrow(counts)) != (2, 4, 4):
            raise RuntimeError("Fixture rollback check failed")
        return {**report, "rollback_verified": True}
    finally:
        await conn.close()


if __name__ == "__main__":
    target = Path(__file__).parent / "reports" / "scale.json"
    target.write_text(json.dumps(asyncio.run(benchmark()), indent=2) + "\n", encoding="utf-8")
