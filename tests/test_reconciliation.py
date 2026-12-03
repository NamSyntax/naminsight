from datetime import date

import pytest

from naminsight.domain import DataError
from naminsight.planning import Planner, reconcile
from naminsight.planning.provider import Selection
from naminsight.planning.rules import Question


@pytest.mark.parametrize(
    "question, model, wanted",
    [
        ("Count cancelled orders from buyers with open tickets", "buyer_count", "order_count"),
        ("Có bao nhiêu người đã đặt đơn?", "order_count", "buyer_count"),
        (
            "Total value of orders for buyers with open support tickets",
            "open_tickets",
            "order_value",
        ),
        ("How many unresolved tickets are there?", "order_count", "open_tickets"),
        ("Count pending orders", "deny", "deny"),
        ("Count pending orders", "clarify", "clarify"),
        ("Order values for all customers", "avg_customer_value", "clarify"),
    ],
)
def test_bounded_reconciliation(question, model, wanted):
    parsed = Question(question, None, date(2025, 5, 5))
    assert parsed.check() is None
    assert reconcile(parsed, Selection(metric=model)).metric == wanted


def test_custom_ca_must_be_available_and_use_https(tmp_path):
    for url in ("https://127.0.0.1:8443/v1", "http://127.0.0.1/v1"):
        with pytest.raises(DataError, match="^model_config$"):
            Planner("local", url, "model", ca_file=str(tmp_path / "missing"))
