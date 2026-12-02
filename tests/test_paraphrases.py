"""Bilingual semantic invariants. Compare scopes, not accidental matches on a small seed."""

from datetime import date

import pytest

from naminsight.domain import Intent
from naminsight.planning import Planner


@pytest.mark.parametrize(
    "phrase,begin,end",
    [
        ("on January 10th, 2025", "2025-01-10", "2025-01-11"),
        ("on the 10th of January 2025", "2025-01-10", "2025-01-11"),
        ("on 10 Jan 2025", "2025-01-10", "2025-01-11"),
        ("ngày 10/01/2025", "2025-01-10", "2025-01-11"),
        ("ngày 10 tháng Một năm 2025", "2025-01-10", "2025-01-11"),
        ("ngày 2025/1/10", "2025-01-10", "2025-01-11"),
        ("ngày 29 tháng 02 năm 2024", "2024-02-29", "2024-03-01"),
        ("from January 10 to 15, 2025", "2025-01-10", "2025-01-16"),
        ("between the 10th and 15th of January 2025", "2025-01-10", "2025-01-16"),
        ("between January 10 and 15, 2025", "2025-01-10", "2025-01-16"),
        ("từ ngày 10 đến hết ngày 15 tháng 1 năm 2025", "2025-01-10", "2025-01-16"),
        ("between Dec 30 2024 and Jan 2 2025", "2024-12-30", "2025-01-03"),
        ("in Jan–Feb 2025", "2025-01-01", "2025-03-01"),
        ("in Jan-Feb 2025", "2025-01-01", "2025-03-01"),
        ("từ tháng Một đến tháng Hai năm 2025", "2025-01-01", "2025-03-01"),
        ("tháng mười hai năm 2025", "2025-12-01", "2026-01-01"),
        ("in Sept. 2025", "2025-09-01", "2025-10-01"),
    ],
)
async def test_calendar_expression_keeps_exact_bounds(phrase, begin, end):
    typed = await Planner().plan(f"Count orders {phrase}")
    assert typed.intent == Intent(
        metric="order_count", start=date.fromisoformat(begin), end=date.fromisoformat(end)
    )


@pytest.mark.parametrize(
    "phrase",
    [
        "on February 29th 2025",
        "on January 15",
        "between February 17 and 10, 2025",
        "on 02/03/2025",
        "from February through March 20 2025",
        "in January or March of 2025",
        "ngày 31 tháng 4 năm 2025",
    ],
)
async def test_bad_dates_never_become_a_broader_period(phrase):
    decision = await Planner().plan("Orders " + phrase)
    assert (decision.action, decision.reason, decision.intent) == ("clarify", "period", None)


@pytest.mark.parametrize(
    "vi,en,intent",
    [
        (
            "Vẽ biểu đồ số lượng đơn theo tình trạng đơn hàng",
            "Make a column chart for the order count by status",
            Intent(metric="order_count", group_by="status", chart="bar"),
        ),
        (
            "Tổng doanh số theo từng tháng trong năm 2025",
            "Month-by-month sales in 2025",
            Intent(
                metric="order_value", group_by="month", start=date(2025, 1, 1), end=date(2026, 1, 1)
            ),
        ),
        (
            "Số lượng khách đã đặt đơn hoàn tất theo cấp bậc",
            "Number of different buyers with completed orders by membership level",
            Intent(metric="buyer_count", group_by="tier", status="Completed"),
        ),
        (
            "Tính chi tiêu bình quân trên một khách có đơn",
            "What's the spend per distinct buyer?",
            Intent(metric="avg_customer_value"),
        ),
        (
            "Số người có đơn hoàn tất và có yêu cầu hỗ trợ chưa xử lý",
            "Count different customers with both completed orders and unresolved support cases",
            Intent(metric="buyer_count", status="Completed", open_only=True),
        ),
        (
            "Hạng Gold còn bao nhiêu yêu cầu trợ giúp tồn đọng?",
            "How many support requests from Gold customers have not yet been resolved?",
            Intent(metric="open_tickets", tier="Gold"),
        ),
        (
            "Tỷ trọng các phiếu hỗ trợ đã được xử lý xong",
            "What fraction of support cases have been closed?",
            Intent(metric="resolution_rate"),
        ),
        (
            "Phân rã chênh lệch tổng giá trị đơn tháng Một và tháng Hai năm 2025",
            "Break down the difference in total order value for January vs February 2025",
            Intent(
                metric="order_value", compare=True, start=date(2025, 1, 1), end=date(2025, 3, 1)
            ),
        ),
    ],
)
async def test_synonyms_keep_the_same_scope(vi, en, intent):
    for question in (vi, en):
        response = await Planner().plan(question)
        assert response.intent == intent, (question, response)


@pytest.mark.parametrize(
    "q",
    [
        "Show turnover for returning customers",
        "Count orders from Bronze members",
        "Số đơn của khách mới",
        "How many tickets does each order have on average?",
        "Average number of orders per buyer",
        "Number of buyers without support tickets",
        "Count orders by customer and month",
        "Doanh số đơn đã thanh toán",
        "Tỷ lệ đơn chưa xử lý",
        "How many orders were paid online?",
    ],
)
async def test_no_metric_or_filter_substitution(q):
    plan = await Planner().plan(q)
    assert plan.action == "insufficient_data" and not plan.intent


@pytest.mark.parametrize(
    "q",
    [
        "Khách hàng nào đã đặt hàng?",
        "Who were the buyers with cancelled orders?",
        "Which customers bought in 2025?",
        "Liệt kê địa chỉ của từng khách hàng.",
        "List every open ticket",
        "Cho mình danh sách khách hạng Vàng",
    ],
)
async def test_private_nonaggregate_requests(q):
    plan = await Planner().plan(q)
    assert plan.action == "deny" and not plan.intent


async def test_explicit_replacement_of_dimension_filter():
    planned = Intent(metric="order_value", tier="Silver", status="Cancelled")
    for q, field in [("And for all tiers?", "tier"), ("Còn nếu tính mọi trạng thái?", "status")]:
        response = await Planner().plan(q, planned)
        assert response.intent == planned.model_copy(update={field: None})
