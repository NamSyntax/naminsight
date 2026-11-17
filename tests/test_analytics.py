"""Independent acceptance fixtures for the compiler and aggregate verifier."""

import sqlite3
from collections.abc import Iterator
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from naminsight.analytics import Catalog, compile_query, load_catalog, verify
from naminsight.domain import DataError, Intent, Result

CATALOG = load_catalog()
COMPLETED = Intent(metric="order_value", status="Completed")
OPEN = COMPLETED.model_copy(update={"open_only": True})
COMPARISON = Intent(
    metric="order_value",
    status="Completed",
    compare=True,
    start=date(2025, 1, 1),
    end=date(2025, 3, 1),
)


@pytest.fixture
def db() -> Iterator[sqlite3.Connection]:
    # Leave constraints off here so tests can simulate a broken custom view.
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript("""
            ATTACH ':memory:' AS analytics;
            CREATE TABLE analytics.orders(id,customer_id,amount,status,order_date);
            CREATE TABLE analytics.customers(id,tier);
            CREATE TABLE analytics.support_tickets(id,customer_id,resolved);
            INSERT INTO analytics.customers VALUES (1,'Gold'),(2,'Gold');
            INSERT INTO analytics.orders VALUES
                (1,1,100,'Completed','2025-01-10'),(2,1,200,'Completed','2025-02-10'),
                (3,2,500,'Completed','2025-02-20'),(4,1,400,'Cancelled','2025-01-15');
            INSERT INTO analytics.support_tickets VALUES
                (1,1,false),(2,1,false),(3,1,false),(4,2,true);
        """)
        yield conn
    finally:
        conn.close()


def run(db: sqlite3.Connection, intent: Intent, catalog: Catalog = CATALOG) -> Result:
    query = compile_query(catalog, intent, "sqlite", set())
    params = {str(i): value for i, value in enumerate(query.params, 1)}
    raw = [dict(row) for row in db.execute(query.sql, params)]
    return verify(intent, raw)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("", 300),
        ("INSERT INTO analytics.support_tickets VALUES (5,1,false)", 300),
        ("INSERT INTO analytics.orders VALUES (5,1,100,'Completed','2025-01-10')", 400),
        ("INSERT INTO analytics.support_tickets VALUES (5,2,false)", 800),
    ],
)
def test_ticket_membership_does_not_multiply_orders(db, change, expected):
    db.execute(change)
    result = run(db, OPEN)
    assert result.rows == ((expected,),)
    assert "exists_in_reconciliation" in result.checks


def test_measures_and_denominators(db):
    assert run(db, COMPLETED).rows == ((800,),)
    for metric, expected in [("order_count", 2), ("buyer_count", 1)]:
        assert run(db, OPEN.model_copy(update={"metric": metric})).rows == ((expected,),)
    for metric, expected, denominator in [
        ("avg_order_value", 150, 2),
        ("avg_customer_value", 300, 1),
    ]:
        result = run(db, OPEN.model_copy(update={"metric": metric}))
        assert result.rows == ((expected,),)
        assert (result.numerator, result.denominator) == (300, denominator)
    result = run(db, Intent(metric="resolution_rate"))
    assert (result.rows, result.unit, result.numerator, result.denominator) == (
        ((25,),),
        "percent",
        1,
        4,
    )
    assert run(db, Intent(metric="open_tickets")).rows == ((3,),)
    assert run(db, Intent(metric="avg_order_value", status="Completed")).rows == (
        (Decimal("266.67"),),
    )


def test_grouped_metrics_and_half_open_boundaries(db):
    assert run(db, Intent(metric="order_count", group_by="status", chart="bar")).rows == (
        ("Cancelled", 1),
        ("Completed", 3),
    )
    db.execute("UPDATE analytics.customers SET tier='Silver' WHERE id=2")
    assert run(db, Intent(metric="resolution_rate", group_by="tier")).rows == (
        ("Gold", 0),
        ("Silver", 100),
    )
    assert run(db, Intent(metric="buyer_count", group_by="tier")).rows == (
        ("Gold", 1),
        ("Silver", 1),
    )
    partial = Intent(
        metric="order_value",
        tier="Gold",
        status="Completed",
        open_only=True,
        start=date(2025, 1, 10),
        end=date(2025, 2, 10),
    )
    assert run(db, partial).rows == ((100,),)
    assert run(db, partial.model_copy(update={"group_by": "month"})).rows == (("2025-01", 100),)


def test_count_zero_is_distinct_from_undefined_and_zero_value(db):
    assert run(db, Intent(metric="order_count", status="Pending")).rows == ((0,),)
    for metric in ("avg_order_value", "avg_customer_value", "order_value"):
        with pytest.raises(DataError, match="empty_population"):
            run(db, Intent(metric=metric, status="Pending"))
    with pytest.raises(DataError, match="empty_population"):
        run(db, Intent(metric="resolution_rate", tier="Silver"))
    db.execute("INSERT INTO analytics.orders VALUES (5,2,0,'Pending','2025-03-01')")
    assert run(db, Intent(metric="avg_order_value", status="Pending")).rows == ((0,),)


def test_two_month_decomposition(db):
    result = run(db, COMPARISON)
    assert result.rows == (("2025-01", 1, 100, 100), ("2025-02", 2, 350, 700))
    assert result.decomposition == {"delta": 600, "volume": 225, "average": 375}
    with pytest.raises(DataError, match="empty_population"):
        run(db, COMPARISON.model_copy(update={"tier": "Silver"}))
    db.execute("DELETE FROM analytics.orders WHERE id=1")
    with pytest.raises(DataError, match="empty_population"):
        run(db, COMPARISON)


def test_decomposition_uses_exact_averages_and_reconciles_even_across_new_year():
    comparison = Intent(
        metric="order_value", compare=True, start=date(2024, 12, 1), end=date(2025, 2, 1)
    )
    result = verify(
        comparison,
        [
            {"bucket": "2024-12", "n": 3, "entities": 3, "total": 100, "valued": 3},
            {"bucket": "2025-01", "n": 1, "entities": 1, "total": 50, "valued": 1},
        ],
    )
    assert result.decomposition == {
        "delta": -50,
        "volume": Decimal("-83.33"),
        "average": Decimal("33.33"),
    }


@pytest.mark.parametrize(
    "intent",
    [
        Intent(metric="order_count", compare=True),
        Intent(metric="order_count", chart="line"),
        Intent(metric="open_tickets", status="Completed"),
        Intent(metric="resolution_rate", open_only=True),
        Intent(metric="resolution_rate", start=date(2025, 1, 1)),
        Intent(metric="open_tickets", group_by="month"),
        COMPARISON.model_copy(update={"start": date(2025, 1, 2)}),
        COMPARISON.model_copy(update={"end": date(2025, 4, 1)}),
        COMPARISON.model_copy(update={"end": date(2024, 4, 1)}),
        COMPARISON.model_copy(update={"group_by": "tier"}),
        COMPLETED.model_copy(update={"group_by": "unknown"}),
    ],
)
def test_reject_invalid_combinations(intent):
    with pytest.raises(DataError, match="invalid_intent"):
        compile_query(CATALOG, intent, "postgres", set())


@pytest.mark.parametrize("dialect", ["postgres", "sqlite"])
def test_compiled_scope_and_schema_changes(dialect):
    intent = COMPARISON.model_copy(update={"open_only": True, "tier": "Gold"})
    query = compile_query(CATALOG, intent, dialect, set())
    assert query.params == ("Completed", "Gold", "2025-01-01", "2025-03-01")
    assert not any(parameter in query.sql for parameter in query.params)
    assert query == compile_query(CATALOG, intent, dialect, set())
    for field in (
        "orders.order_date",
        "support_tickets.resolved",
        "customers.tier",
        "orders.amount",
    ):
        with pytest.raises(DataError, match="missing_schema"):
            compile_query(CATALOG, intent, dialect, {field})
        compile_query(CATALOG, Intent(metric="order_count"), dialect, {field})


def test_second_catalog_remaps_columns_and_view(tmp_path: Path, db):
    alternate = tmp_path / "retail.toml"
    original = (Path(__file__).resolve().parents[1] / "catalog" / "demo.toml").read_text()
    alternate.write_text(
        original.replace('name = "orders"', 'name = "purchases"')
        .replace('amount = "amount"', 'amount = "price"')
        .replace('resolved = "resolved"', 'resolved = "done"')
    )
    db.executescript("""
        ALTER TABLE analytics.orders RENAME TO purchases;
        ALTER TABLE analytics.purchases RENAME COLUMN amount TO price;
        ALTER TABLE analytics.support_tickets RENAME COLUMN resolved TO done;
    """)
    retail = load_catalog(alternate)
    assert retail.required["purchases"]["price"] == "int4"
    assert run(db, OPEN, retail).rows == ((300,),)
    with pytest.raises(DataError, match="missing_schema"):
        compile_query(retail, OPEN, "postgres", {"purchases.price"})


@pytest.mark.parametrize("name", ["id", "incorrect.column", "two words", "a" * 64])
def test_reject_ambiguous_or_invalid_catalog_identifiers(name):
    data = CATALOG.model_dump()
    data["views"]["orders"]["columns"]["amount"] = name
    with pytest.raises(ValidationError):
        Catalog.model_validate(data)


@pytest.mark.parametrize(
    "change",
    [
        "INSERT INTO analytics.orders VALUES (5,1,NULL,'Completed','2025-01-10')",
        "INSERT INTO analytics.orders VALUES (1,1,90,'Completed','2025-01-10')",
    ],
)
def test_broken_view_is_not_verified(db, change):
    db.execute(change)
    with pytest.raises(DataError, match="verification_failed"):
        run(db, OPEN)


@pytest.mark.parametrize(
    "edit",
    [
        {"extra": "unexpected"},
        {"cross_total": 900},
        {"total": None},
        {"total": True},
        {"n": 1.5},
        {"n": Decimal("NaN")},
        {"n": -1},
    ],
)
def test_invalid_or_conflicting_evidence_is_not_verified(edit):
    row = {"n": 2, "entities": 2, "valued": 2, "total": 300, "cross_total": 300}
    with pytest.raises(DataError, match="verification_failed"):
        verify(OPEN, [row | edit])


@pytest.mark.parametrize(
    "buckets", [("2025-01", "2025-01"), ("2025-01", "2025-03"), ("2025-02", "2025-01")]
)
def test_unexpected_months_are_not_verified(buckets):
    with pytest.raises(DataError, match="verification_failed"):
        verify(
            COMPARISON,
            [{"n": 1, "entities": 1, "valued": 1, "total": 100, "bucket": b} for b in buckets],
        )


@pytest.mark.parametrize("metric", ["buyer_count", "avg_customer_value"])
def test_missing_customer_id_cannot_silently_change_denominator(db, metric):
    db.execute("UPDATE analytics.orders SET customer_id=NULL WHERE id=3")
    with pytest.raises(DataError, match="verification_failed"):
        run(db, Intent(metric=metric))
