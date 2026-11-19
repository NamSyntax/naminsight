"""Run via scripts/postgres_test.sh on the isolated test cluster."""

import asyncio
import os

import asyncpg
import pytest

from naminsight.adapters import database
from naminsight.analytics.catalog import SCHEMA
from naminsight.domain import DataError, Query

DSN = os.environ.get("NAMINSIGHT_TEST_DSN")
ADMIN = os.environ.get("NAMINSIGHT_TEST_ADMIN_DSN")
pytestmark = pytest.mark.skipif(not (DSN and ADMIN), reason="Use scripts/postgres_test.sh")


@pytest.fixture
async def db():
    engine = await database.open_database(DSN)
    try:
        yield engine
    finally:
        await engine.close()


async def test_reader_grants_and_role():
    conn = await asyncpg.connect(DSN)
    try:
        assert await conn.fetchval("SELECT current_user") == "naminsight_reader"
        assert await conn.fetchval("SHOW transaction_read_only") == "on"
        assert not await conn.fetchval("SELECT has_schema_privilege('demo', 'USAGE')")
        assert not await conn.fetchval(
            "SELECT has_database_privilege(current_database(), 'CREATE,TEMPORARY')"
        )
        rows = await conn.fetch(
            """SELECT table_schema, table_name, privilege_type
               FROM information_schema.table_privileges
               WHERE grantee = current_user"""
        )
        assert {tuple(r) for r in rows} == {("analytics", name, "SELECT") for name in SCHEMA}
    finally:
        await conn.close()
    with pytest.raises(DataError, match="database_role"):
        await database.open_database(ADMIN)


async def test_schema_and_seed_parity_after_second_install(db):
    assert db.dialect == "postgres"
    assert await db.check_schema(SCHEMA) == set()
    assert await db.check_schema(
        {"orders": {"order_date": "text", "missing": "bool"}, "demo": {"id": "int4"}}
    ) == {"orders.order_date", "orders.missing", "demo.id"}

    embedded = await database.open_database()
    try:
        for fields, table in [
            ("id, tier", "customers"),
            ("id, customer_id, amount, status, CAST(order_date AS TEXT) AS dt", "orders"),
            ("id, customer_id, CAST(resolved AS INTEGER) AS closed", "support_tickets"),
        ]:
            q = Query(sql=f"SELECT {fields} FROM analytics.{table} ORDER BY id")
            assert await db.fetch(q) == await embedded.fetch(q)
    finally:
        await embedded.close()


async def test_ticket_multiplicity_does_not_change_order_value(db):
    joined = Query(
        sql="""SELECT SUM(o.amount) AS total FROM analytics.orders AS o
               JOIN analytics.support_tickets AS t ON t.customer_id = o.customer_id
               WHERE o.status = $1 AND NOT t.resolved""",
        params=("Completed",),
    )
    exists = Query(
        sql="""SELECT SUM(o.amount) AS total FROM analytics.orders AS o
               WHERE o.status = $1 AND EXISTS
                  (SELECT 1 FROM analytics.support_tickets AS t
                    WHERE t.customer_id = o.customer_id AND NOT t.resolved)""",
        params=("Completed",),
    )
    assert await db.fetch(joined) == [{"total": 900}]
    assert await db.fetch(exists) == [{"total": 300}]


async def test_transaction_limits_and_recovery(db, monkeypatch):
    assert await db.fetch(Query(sql="SELECT current_setting('transaction_read_only') AS mode")) == [
        {"mode": "on"}
    ]
    monkeypatch.setattr(database, "MAX_ROWS", 2)
    with pytest.raises(DataError, match="result_limit"):
        await db.fetch(Query(sql="SELECT status FROM analytics.orders"))
    with pytest.raises(DataError, match="database_error"):
        await db.fetch(Query(sql="SELECT COUNT(*) FROM demo.orders"))
    with pytest.raises(DataError, match="database_error"):
        await db.fetch(Query(sql="SELECT invalid_name FROM analytics.orders"))
    assert await db.fetch(Query(sql="SELECT COUNT(*) AS n FROM analytics.orders")) == [{"n": 4}]


async def test_cancel_and_lock_timeout_return_only_pool_slot(monkeypatch):
    monkeypatch.setattr(database, "POOL_SIZE", 1)
    engine = await database.open_database(DSN)
    admin = await asyncpg.connect(ADMIN)
    q = Query(sql="SELECT COUNT(*) AS n FROM analytics.orders")
    try:
        # Hold a lock in this isolated fixture, without modifying any data.
        async with admin.transaction():
            await admin.execute("LOCK TABLE demo.orders IN ACCESS EXCLUSIVE MODE")
            task = asyncio.create_task(engine.fetch(q))
            try:
                async with asyncio.timeout(2):
                    while not await admin.fetchval(
                        """SELECT EXISTS (SELECT FROM pg_stat_activity
                             WHERE application_name = 'naminsight' AND wait_event_type = 'Lock')"""
                    ):
                        await admin.execute("SELECT pg_stat_clear_snapshot()")
                        await asyncio.sleep(0.01)
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert await engine.fetch(Query(sql="SELECT 1 AS x")) == [{"x": 1}]
            with pytest.raises(DataError, match="database_timeout"):
                await engine.fetch(q)
        assert await engine.fetch(q) == [{"n": 4}]
    finally:
        await admin.close()
        await engine.close()
