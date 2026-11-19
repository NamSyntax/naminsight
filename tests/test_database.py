"""Offline contract tests for the embedded synthetic dataset."""

import pytest

from naminsight.adapters import database
from naminsight.analytics.catalog import SCHEMA
from naminsight.domain import DataError, Query


@pytest.fixture
async def db():
    engine = await database.open_database()
    try:
        yield engine
    finally:
        await engine.close()


async def test_embedded_schema(db):
    assert db.dialect == "sqlite"
    assert await db.check_schema(SCHEMA) == set()
    assert await db.check_schema(
        {"orders": {"amount": "text", "currency": "text"}, "unknown": {"id": "int4"}}
    ) == {"orders.amount", "orders.currency", "unknown.id"}


async def test_bound_parameters_can_repeat_out_of_order(db):
    q = Query(sql="SELECT $2 AS first, $1 AS second, $2 AS last", params=("x", "y"))
    assert await db.fetch(q) == [{"first": "y", "second": "x", "last": "y"}]


async def test_empty_and_nonempty(db):
    query = "SELECT COUNT(*) AS n, SUM(amount) AS total FROM analytics.orders WHERE status = $1"
    assert await db.fetch(Query(sql=query, params=("Completed",))) == [{"n": 3, "total": 800}]
    assert await db.fetch(Query(sql=query, params=("Pending",))) == [{"n": 0, "total": None}]


@pytest.mark.parametrize("sql", ["", "BEGIN", "SELECT 1; SELECT 2"])
async def test_refuse_non_compiler_statement_shapes(db, sql):
    with pytest.raises(DataError, match="invalid_query"):
        await db.fetch(Query(sql=sql))


async def test_overflow_never_returns_a_partial_result(db, monkeypatch):
    monkeypatch.setattr(database, "MAX_ROWS", 3)
    with pytest.raises(DataError, match="result_limit"):
        await db.fetch(Query(sql="SELECT status FROM analytics.orders"))
    assert await db.fetch(Query(sql="SELECT 1 AS x")) == [{"x": 1}]
    # UTF-8 JSON array of this one row is 12 bytes including brackets.
    monkeypatch.setattr(database, "MAX_BYTES", 12)
    q = Query(sql="SELECT $1 AS x", params=("é",))
    assert await db.fetch(q) == [{"x": "é"}]
    monkeypatch.setattr(database, "MAX_BYTES", 11)
    with pytest.raises(DataError, match="result_limit"):
        await db.fetch(q)


async def test_driver_messages_not_exposed(db):
    with pytest.raises(DataError) as error:
        await db.fetch(Query(sql="SELECT private_column FROM analytics.orders"))
    assert str(error.value) == "database_error"
    assert not error.value.retryable


@pytest.mark.parametrize("dsn", ["", "not-a-dsn", "postgresql://reader:secret@localhost:bad/db"])
async def test_explicit_bad_configuration_never_uses_demo(dsn):
    with pytest.raises(DataError, match="^database_error$"):
        await database.open_database(dsn)
