import sqlite3

import pytest
from evals.compare import synthetic_scalar


def test_synthetic_aggregates_only():
    assert synthetic_scalar("SELECT COUNT(*) FROM analytics.orders") == 4
    assert (
        synthetic_scalar("SELECT COUNT(*) FROM analytics.orders WHERE order_date LIKE '2025-02-%'")
        == 2
    )
    assert (
        synthetic_scalar("SELECT SUM(amount) FROM analytics.orders WHERE status='Completed'") == 800
    )


@pytest.mark.parametrize(
    "text",
    [
        "SELECT id FROM analytics.orders",
        "SELECT COUNT(*) FROM sqlite_schema",
        "SELECT COUNT(*) FROM analytics.orders GROUP BY customer_id",
        "SELECT SUM(length(status)) FROM analytics.orders",
        "SELECT SUM(amount), COUNT(*) FROM analytics.orders",
        "SELECT COUNT(*) FROM analytics.orders; SELECT 2",
    ],
)
def test_direct_controls_are_isolated(text):
    with pytest.raises((ValueError, sqlite3.Error)):
        synthetic_scalar(text)
