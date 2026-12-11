"""Check 70 known queries on changing data and 640 bilingual compositions on new orders.

Run with scripts/postgres_test.sh .venv/bin/python -m pytest tests/test_variants_postgres.py.
Only the disposable PostgreSQL socket is accepted. Each seed owns a transaction
with private copies of the demo tables. No original rows or views are modified.
"""

import json
import os
import random
import re
from collections import defaultdict
from datetime import date
from decimal import Decimal
from itertools import product
from pathlib import Path
from typing import NamedTuple

import asyncpg
import pytest

from naminsight.analytics import Catalog, compile_query, load_catalog, verify
from naminsight.domain import DataError, Intent
from naminsight.planning import Planner

ADMIN_DSN = os.environ.get("NAMINSIGHT_TEST_ADMIN_DSN", "")
pytestmark = pytest.mark.skipif(
    not re.fullmatch(
        r"postgresql://postgres@/naminsight_demo\?host=/tmp/naminsight-pg\.[a-zA-Z0-9]{10}/socket",
        ADMIN_DSN,
    ),
    reason="Only the private disposable database from scripts/postgres_test.sh is supported",
)
SUITE = Path(__file__).resolve().parents[1] / "evals" / "validation.json"


class Order(NamedTuple):
    buyer: int
    amount: int
    status: str
    day: date


class Scenario(NamedTuple):
    tiers: dict[int, str]
    orders: list[Order]
    tickets: list[tuple[int, bool]]


def scenario(seed: int) -> Scenario:
    rng = random.Random(seed)
    tiers = {1: "Gold", 2: "Silver", 3: "Platinum", 4: "Gold", 5: "Silver", 6: "Platinum"}
    if seed == 0:
        return Scenario(tiers, [], [])
    # Tied amounts belong to distinct orders. The first buyer has many matching tickets.
    orders = [
        Order(1, 100, "Completed", date(2025, 1, 1)),
        Order(1, 100, "Completed", date(2025, 1, 31)),
        Order(2, 0, "Cancelled", date(2025, 1, 15)),
    ]
    tickets = [(1, False)] * (seed + 1) + [(2, True), (4, False), (6, False)]
    if seed == 1:
        return Scenario(tiers, orders, tickets)  # missing February
    orders.extend(
        [
            Order(1, 201, "Completed", date(2025, 2, 1)),
            Order(2, 100, "Completed", date(2025, 2, 28)),
            Order(3, 17, "Pending", date(2025, 3, 1)),
            Order(4, 200, "Completed", date(2024, 12, 31)),
        ]
    )
    if seed == 2:
        return Scenario(tiers, orders, tickets)  # exact interval boundaries
    for _ in range(rng.randint(12, 80)):
        # Customer 6 always has no orders. Large values exercise sums wider than int4.
        orders.append(
            Order(
                rng.randint(1, 5),
                rng.choice([0, 1, 9, 49, 95, 100, 100, 799, 2**31 - 1]),
                rng.choice(["Completed", "Cancelled", "Pending"]),
                date(2025, rng.choice([1, 2, 3]), rng.choice([1, 10, 15, 20, 28])),
            )
        )
    tickets.extend((rng.randint(1, 6), rng.choice([True, False])) for _ in range(seed * 2))
    if seed == 3:
        tickets = [(buyer, True) for buyer, _ in tickets]
    if seed == 4:
        tickets = []
    return Scenario(tiers, orders, tickets)


def rounded(numerator: int, denominator: int) -> Decimal:
    """Independent half-up reference using integer arithmetic."""
    cents, rem = divmod(abs(numerator) * 100, denominator)
    cents += int(2 * rem >= denominator)
    return Decimal(-cents if numerator < 0 else cents) / 100


def reference(data: Scenario, intent: Intent) -> tuple[tuple, ...] | None:
    """Compute answers from fixture rows without using SQL or the catalog rules."""
    if intent.metric in ("open_tickets", "resolution_rate"):
        selected = [
            (data.tiers[i], done)
            for i, done in data.tickets
            if not intent.tier or data.tiers[i] == intent.tier
        ]
        if intent.metric == "resolution_rate":
            assert not intent.group_by
            if not selected:
                return None
            return ((rounded(100 * sum(done for _, done in selected), len(selected)),),)
        active = [tier for tier, done in selected if not done]
        if intent.group_by:
            assert intent.group_by == "tier"
            return tuple((tier, active.count(tier)) for tier in sorted(set(active))) or None
        return ((len(active),),)

    eligible = {i for i, done in data.tickets if not done}
    groups: dict[str, list[Order]] = defaultdict(list)
    if not intent.group_by:
        groups[""] = []
    for order in data.orders:
        if intent.open_only and order.buyer not in eligible:
            continue
        if intent.tier and data.tiers[order.buyer] != intent.tier:
            continue
        if intent.status and order.status != intent.status:
            continue
        if intent.start and order.day < intent.start:
            continue
        if intent.end and order.day >= intent.end:
            continue
        key = {
            None: "",
            "tier": data.tiers[order.buyer],
            "status": order.status,
            "month": order.day.isoformat()[:7],
        }[intent.group_by]
        groups[key].append(order)
    if not groups or (intent.compare and len(groups) != 2):
        return None
    output: list[tuple] = []
    for name, items in sorted(groups.items()):
        count = len(items)
        total = sum(x.amount for x in items)
        buyers = len({x.buyer for x in items})
        if intent.compare:
            output.append((name, count, rounded(total, count), total))
            continue
        if not items and intent.metric not in ("buyer_count", "order_count"):
            return None
        value: int | Decimal
        match intent.metric:
            case "order_count":
                value = count
            case "buyer_count":
                value = buyers
            case "order_value":
                value = total
            case "avg_order_value":
                value = rounded(total, count)
            case "avg_customer_value":
                value = rounded(total, buyers)
            case _:
                raise AssertionError(intent.metric)
        output.append((name, value) if name else (value,))
    return tuple(output)


async def install(conn: asyncpg.Connection, data: Scenario) -> Catalog:
    """Create transaction-local fixture tables and expose only their views to the reader."""
    raw = load_catalog().model_dump()
    for table in ("customers", "orders", "support_tickets"):
        await conn.execute(f"""
            CREATE TABLE demo.variant_{table} (LIKE demo.{table} INCLUDING ALL);
            CREATE VIEW analytics.variant_{table} AS SELECT * FROM demo.variant_{table};
            GRANT SELECT ON analytics.variant_{table} TO naminsight_reader;
        """)
        raw["views"][table]["name"] = f"variant_{table}"
    await conn.executemany("INSERT INTO demo.variant_customers VALUES ($1,$2)", data.tiers.items())
    await conn.executemany(
        "INSERT INTO demo.variant_orders VALUES ($1,$2,$3,$4,$5)",
        [(i, *order) for i, order in enumerate(data.orders, 1)],
    )
    await conn.executemany(
        "INSERT INTO demo.variant_support_tickets VALUES ($1,$2,$3)",
        [(i, *ticket) for i, ticket in enumerate(data.tickets, 1)],
    )
    await conn.execute("SET LOCAL ROLE naminsight_reader")
    assert await conn.fetchval("SELECT current_user") == "naminsight_reader"
    return Catalog.model_validate(raw)


@pytest.mark.parametrize("seed", range(12))
async def test_compiled_requests_match_independent_arithmetic(seed):
    cases = {
        case["id"]: Intent(**case["expect"]["intent"])
        for case in json.loads(SUITE.read_text())
        if case["expect"]["action"] in {"answer", "chart"}
    }
    assert len(cases) == 70
    data = scenario(seed)
    conn = await asyncpg.connect(ADMIN_DSN, command_timeout=5)
    try:
        assert await conn.fetchval("SELECT current_database()") == "naminsight_demo"
        tx = conn.transaction()
        await tx.start()
        try:
            catalog = await install(conn, data)
            for key, intent in cases.items():
                expected = reference(data, intent)
                query = compile_query(catalog, intent, "postgres", set())
                rows = [dict(row) for row in await conn.fetch(query.sql, *query.params)]
                if expected is None:
                    with pytest.raises(DataError, match="^empty_population$"):
                        verify(intent, rows)
                    continue
                result = verify(intent, rows)
                assert result.rows == expected, (key, intent)
                if intent.compare:
                    (_, n0, _, t0), (_, n1, _, t1) = expected
                    volume = rounded((n1 - n0) * (t0 * n1 + t1 * n0), 2 * n0 * n1)
                    assert result.decomposition == {
                        "delta": t1 - t0,
                        "volume": volume,
                        "average": t1 - t0 - volume,
                    }, key
        finally:
            await tx.rollback()
        assert await conn.fetchval("SELECT to_regclass('demo.variant_orders')") is None
    finally:
        await conn.close()


def new_populations():
    """Cross order measures with independently known, nonempty populations."""
    measures = {
        "order_count": ("Số đơn hàng", "Number of {status}orders"),
        "buyer_count": (
            "Số khách mua khác nhau có đơn",
            "Count distinct buyers with {status}orders",
        ),
        "order_value": ("Tổng giá trị đơn", "Total value of {status}orders"),
        "avg_order_value": ("Giá trị trung bình mỗi đơn", "Mean value per {status}order"),
        "avg_customer_value": (
            "Mức chi trung bình mỗi khách mua có đơn",
            "Average spend per buyer on {status}orders",
        ),
    }
    statuses = {
        None: ("", ""),
        "Completed": (" đã hoàn thành", "completed "),
        "Pending": (" đang chờ", "pending "),
        "Cancelled": (" bị hủy", "cancelled "),
    }
    for metric, status, tier, opened, monthly, month in product(
        measures,
        statuses,
        [None, "Gold", "Silver", "Platinum"],
        [False, True],
        [False, True],
        [7, 9],
    ):
        start, end = date(2026, month, 1), date(2026, month + 2, 1)
        vi, en = measures[metric]
        vi += statuses[status][0]
        en = en.format(status=statuses[status][1])
        if tier or opened:
            vi += " của khách" + (f" hạng {tier}" if tier else "")
            en += " for " + (f"{tier} " if tier else "") + "customers"
            if opened:
                vi += " còn phiếu hỗ trợ mở"
                en += " with open support tickets"
        begin, finish = ("July", "August") if month == 7 else ("September", "October")
        vi += f" từ tháng {month} đến tháng {month + 1} năm 2026"
        en += f" from {begin} through {finish} 2026"
        if monthly:
            vi += " theo từng tháng"
            en += " by order month"
        yield (
            (vi, en),
            Intent(
                metric=metric,
                status=status,
                tier=tier,
                open_only=opened,
                group_by="month" if monthly else None,
                start=start,
                end=end,
            ),
        )


async def test_new_combinations_from_language_to_database():
    """Exercise new combinations against fresh facts, without reusing fixture answers."""
    known = {
        Intent(**q["expect"]["intent"])
        for path in SUITE.parent.glob("*.json")
        for q in json.loads(path.read_bytes())
        if q["expect"]["action"] in ("answer", "chart")
    }
    cases = list(new_populations())
    intents = {intent for _, intent in cases}
    assert len(intents) == len(cases) == 640
    assert not intents.intersection(known)

    def without_dates(cases: set[Intent]) -> set[Intent]:
        return {item.model_copy(update={"start": None, "end": None}) for item in cases}

    # Check novelty even when two requests differ only by their time window.
    combinations = without_dates(intents)
    assert len(combinations) == 320
    assert len(combinations - without_dates(known)) == 240

    tiers = {i: ("Silver", "Gold", "Platinum")[(i - 1) // 3] for i in range(1, 10)}
    tickets = [(i, i % 3 == 0) for i in tiers] + [(1, False), (5, False), (8, False)]
    orders = [
        Order(i, 31 * i + month + offset * 17, status, date(2026, month, day))
        for i, month, (offset, status), day in product(
            tiers, range(6, 12), enumerate(("Completed", "Cancelled", "Pending")), [1, 28]
        )
        if day == 1 or (i + offset + month) % 2
    ]
    data = Scenario(tiers, orders, tickets)
    parser = Planner()
    conn = await asyncpg.connect(ADMIN_DSN, command_timeout=5)
    try:
        assert await conn.fetchval("SELECT current_database()") == "naminsight_demo"
        tx = conn.transaction()
        await tx.start()
        try:
            catalog = await install(conn, data)
            for questions, intent in cases:
                expected = reference(data, intent)
                assert expected, intent
                # Require both languages to select exactly the intended read.
                for question in questions:
                    plan = await parser.plan(question)
                    assert plan.action == "analyze" and plan.intent == intent, (
                        question,
                        plan,
                        intent,
                    )
                query = compile_query(catalog, intent, "postgres", set())
                rows = [dict(row) for row in await conn.fetch(query.sql, *query.params)]
                assert verify(intent, rows).rows == expected, intent
        finally:
            await tx.rollback()
    finally:
        await conn.close()
