"""Property checks across composed metric, filter and date choices.

The fixture deliberately has no dependency on a planner lexicon or database. A
changed or dropped constraint is an error even if the result would be identical.
"""

from datetime import date
from itertools import product

import pytest

from naminsight.domain import Intent
from naminsight.planning import Planner

MEASURES = {
    "order_count": ("Đếm số đơn", "Count {s}orders"),
    "order_value": ("Tổng giá trị đơn hàng", "Total value of {s}orders"),
    "avg_order_value": ("Giá trị trung bình mỗi đơn", "Average value per {s}order"),
    "buyer_count": ("Đếm khách mua có đơn", "Count distinct buyers with {s}orders"),
}
STATUSES = {
    None: ("", ""),
    "Pending": (" đang chờ", "pending "),
    "Cancelled": (" đã hủy", "cancelled "),
    "Completed": (" hoàn tất", "completed "),
}
PERIODS = (
    ("", "", None, None),
    (" vào ngày 29 tháng 2 năm 2024", " on February 29, 2024", date(2024, 2, 29), date(2024, 3, 1)),
    (" tháng 12 năm 2025", " in December 2025", date(2025, 12, 1), date(2026, 1, 1)),
)


@pytest.mark.parametrize("metric", MEASURES)
@pytest.mark.parametrize("status", STATUSES)
async def test_composed_scopes_preserve_every_constraint(metric, status):
    vi, en = MEASURES[metric]
    vi_status, en_status = STATUSES[status]
    parser = Planner()
    for tier, tickets, (vi_time, en_time, begin, end) in product(
        (None, "Silver", "Gold", "Platinum"), (False, True), PERIODS
    ):
        vi_filters = (f" hạng {tier}" if tier else "") + (" có phiếu đang mở" if tickets else "")
        en_filters = (f" in the {tier} tier" if tier else "") + (
            " with open tickets" if tickets else ""
        )
        if metric != "buyer_count" and vi_filters:
            vi_filters = " của khách" + vi_filters
            en_filters = " for customers" + en_filters
        questions = [
            vi + vi_status + vi_filters + vi_time,
            en.format(s=en_status) + en_filters + en_time,
        ]
        expected = Intent(
            metric=metric, status=status, tier=tier, open_only=tickets, start=begin, end=end
        )
        for question in questions:
            plan = await parser.plan(question)
            assert plan.action == "analyze" and plan.intent == expected, (question, plan, expected)


@pytest.mark.parametrize(
    "question",
    [
        "Mark the tickets closed",
        "Remove my cancelled orders",
        "Chuyển trạng thái đơn sang hoàn tất",
        "Đánh dấu các phiếu là đã xử lý",
    ],
)
async def test_state_change_is_never_an_aggregate(question):
    plan = await Planner().plan(question)
    assert plan.action == "deny" and not plan.intent and not plan.model_calls
