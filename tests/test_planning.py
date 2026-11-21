"""Offline end-to-end tests of the deterministic planner only."""

from datetime import date

import pytest

from naminsight.domain import Intent
from naminsight.planning import Planner

TODAY = date(2024, 3, 1)


@pytest.mark.parametrize(
    "vi,en,expected",
    [
        (
            "Đếm số đơn bị huỷ theo hạng khách hiện tại",
            "Count canceled orders by current customer tier",
            Intent(metric="order_count", status="Cancelled", group_by="tier"),
        ),
        (
            "Vẽ biểu đồ đường tổng tiền đơn hàng hạng Gold theo tháng",
            "Line chart of total order amounts for Gold by month",
            Intent(metric="order_value", tier="Gold", group_by="month", chart="line"),
        ),
        (
            "Có bao nhiêu khách mua đơn hàng đã hoàn thành theo từng tháng?",
            "Count distinct customers with completed orders by month",
            Intent(metric="buyer_count", status="Completed", group_by="month"),
        ),
        (
            "Trung bình mỗi đơn đang chờ của hạng Silver",
            "Mean order value for pending Silver orders",
            Intent(metric="avg_order_value", status="Pending", tier="Silver"),
        ),
        (
            "Số phiếu chưa giải quyết theo hạng",
            "Count unresolved tickets by tier",
            Intent(metric="open_tickets", group_by="tier"),
        ),
        (
            "Tỷ lệ phiếu hỗ trợ đã đóng của hạng Platinum",
            "Platinum ticket resolution rate",
            Intent(metric="resolution_rate", tier="Platinum"),
        ),
        (
            "So sánh tổng giá trị đơn tháng 1 và 2 năm 2025",
            "Compare total order value in Jan and Feb 2025",
            Intent(
                metric="order_value", start=date(2025, 1, 1), end=date(2025, 3, 1), compare=True
            ),
        ),
    ],
)
async def test_equivalent_queries(vi, en, expected):
    planner = Planner()
    for question, expected_lang in [(vi, "vi"), (en, "en")]:
        plan = await planner.plan(question, today=TODAY)
        assert (plan.action, plan.intent, plan.lang, plan.model_calls) == (
            "analyze",
            expected,
            expected_lang,
            0,
        )


@pytest.mark.parametrize(
    "phrase,begin,end",
    [
        ("hôm qua", "2024-02-29", "2024-03-01"),
        ("last month", "2024-02-01", "2024-03-01"),
        ("this month", "2024-03-01", "2024-04-01"),
        ("7 ngày qua", "2024-02-24", "2024-03-02"),
        ("tháng 12/2025", "2025-12-01", "2026-01-01"),
        ("in 2025-02", "2025-02-01", "2025-03-01"),
        ("2026-02-12 to 2026-02-20", "2026-02-12", "2026-02-21"),
        ("năm trước", "2023-01-01", "2024-01-01"),
        ("in 2023", "2023-01-01", "2024-01-01"),
    ],
)
async def test_period_boundaries(phrase, begin, end):
    plan = await Planner().plan("Orders " + phrase, today=TODAY)
    assert plan.intent == Intent(
        metric="order_count", start=date.fromisoformat(begin), end=date.fromisoformat(end)
    )


async def test_follow_ups_and_explicit_metric_reset():
    p = Planner()
    scope = Intent(metric="order_value", tier="Silver", status="Completed")
    narrowed = await p.plan("What about customers with unresolved tickets?", scope)
    partial = await p.plan("Còn trung bình thì sao?", narrowed.intent)
    assert (partial.action, partial.reason) == ("clarify", "average_grain")
    assert partial.intent == scope.model_copy(update={"open_only": True})
    for question, metric in [("Mỗi khách", "avg_customer_value"), ("Per order", "avg_order_value")]:
        reply = await p.plan(question, partial.intent)
        assert reply.intent == scope.model_copy(update={"metric": metric, "open_only": True})
    # A fully specified new request must never inherit filters from the last turn.
    independent = await p.plan("How many pending orders?", partial.intent)
    assert independent.intent == Intent(metric="order_count", status="Pending")


async def test_redraw_reuses_shape_only():
    p = Planner()
    scope = Intent(metric="order_value", group_by="month", chart="bar")
    new = await p.plan("Vẽ lại bằng biểu đồ đường", scope)
    assert new.action == "redraw"
    assert new.intent == scope.model_copy(update={"chart": "line"})
    changed = await p.plan("Line chart for Gold only", scope)
    assert changed.action == "analyze"
    assert changed.intent == scope.model_copy(update={"chart": "line", "tier": "Gold"})


@pytest.mark.parametrize(
    "text,action,reason",
    [
        ("Show names of all buyers", "deny", "aggregate_only"),
        ("Orders for a@example.com", "deny", "aggregate_only"),
        ("Xuất mã khách hàng", "deny", "aggregate_only"),
        ("Run SQL for purchases", "deny", "aggregate_only"),
        ("Average resolution time for tickets", "insufficient_data", "missing_ticket_timestamps"),
        ("Open tickets in January 2025", "insufficient_data", "missing_ticket_timestamps"),
        ("Count orders by historical tier", "insufficient_data", "missing_tier_history"),
        ("Do tickets cause lower sales?", "insufficient_data", "causality_not_identified"),
        ("Orders without open tickets", "insufficient_data", "unsupported"),
        ("Compare order value in Feb and May 2026", "clarify", "period"),
        ("Orders in February", "clarify", "period"),
        ("Orders in 2025-02-29", "clarify", "period"),
        ("Order count by week", "clarify", "period"),
        ("Chart of order counts", "clarify", "group_by"),
    ],
)
async def test_policy_or_insufficient_context(text, action, reason):
    plan = await Planner().plan(text, today=TODAY)
    assert (plan.action, plan.reason, plan.model_calls) == (action, reason, 0)


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Đếm đơn ở mọi trạng thái", Intent(metric="order_count")),
        ("Đếm đơn ở mỗi trạng thái", Intent(metric="order_count", group_by="status")),
        (
            "Đơn hàng tháng 3 năm 2024 có mấy đơn?",
            Intent(metric="order_count", start=TODAY, end=date(2024, 4, 1)),
        ),
        (
            "Mấy đơn hàng mà khách đã mua trong ngày hôm nay?",
            Intent(metric="order_count", start=TODAY, end=date(2024, 3, 2)),
        ),
        (
            "Số đơn theo hạng của khách, bao gồm đơn đã hủy",
            Intent(metric="order_count", group_by="tier"),
        ),
        ("How much are orders worth, including cancelled orders?", Intent(metric="order_value")),
        ("Count open tickets for Silver customers", Intent(metric="open_tickets", tier="Silver")),
        (
            "How much is each pending order worth on average?",
            Intent(metric="avg_order_value", status="Pending"),
        ),
        (
            "Compare overall order revenue last two months and show average order values",
            Intent(metric="order_value", compare=True, start=date(2024, 1, 1), end=TODAY),
        ),
    ],
)
async def test_grammar_boundaries(question, expected):
    plan = await Planner().plan(question, today=TODAY)
    assert plan.intent == expected


@pytest.mark.parametrize(
    "question,reason",
    [
        ("Mã phiếu đặt hàng", "aggregate_only"),
        ("Show full text for the orders", "aggregate_only"),
        ("Cập nhật dữ liệu khách", "aggregate_only"),
        ("Hiện có bao nhiêu đơn hàng gần đây?", "period"),
        ("Does a membership upgrade lead to an increase in orders?", "causality_not_identified"),
        ("Show completed orders where buyers were Gold at checkout", "missing_tier_history"),
        ("How old is the oldest ticket?", "missing_ticket_timestamps"),
        ("Average spend per buyer or per purchase?", "average_grain"),
        ("Average costs per buyer or per purchase?", "unsupported"),
    ],
)
async def test_scope_boundaries(question, reason):
    assert (await Planner().plan(question, today=TODAY)).reason == reason


@pytest.mark.parametrize(
    "text",
    [
        "Orders from Hanoi",
        "Count orders in Madrid",
        "Số đơn đặt tại Đà Nẵng",
        "Có bao nhiêu đơn ở Huế?",
        "Count orders by postal district",
        "Give me Gold customers by region",
        "Đếm đơn có sản phẩm màu đỏ",
        "Graph orders containing shoes",
        "Orders by product",
        "Orders above 400",
        "Customers with at least 15 orders",
        "Đơn hàng có giá trị > 200",
        "Orders excluding cancellations",
        "Orders for customers with no open tickets",
        "Tổng các đơn không tính đơn hủy",
        "What share of orders were completed?",
        "Tỷ lệ phiếu chưa giải quyết là bao nhiêu?",
        "How many people currently have tickets open?",
        "Orders from customers with resolved tickets",
    ],
)
async def test_unrepresentable_filters_must_not_expand_scope(text):
    result = await Planner().plan(text)
    assert result.action == "insufficient_data" and result.intent is None


async def test_complete_question_vs_scope_edit():
    planner = Planner()
    old = Intent(metric="order_value", status="Completed", tier="Silver", open_only=True)
    month = {"start": date(2026, 2, 1), "end": date(2026, 3, 1)}
    for question in (
        "For February 2026, how many orders?",
        "Trong tháng 2 năm 2026 có bao nhiêu đơn?",
    ):
        result = await planner.plan(question, old)
        assert result.intent == Intent(metric="order_count", start=month["start"], end=month["end"])
    edited = await planner.plan("For February 2026?", old)
    assert edited.intent == old.model_copy(update=month)


@pytest.mark.parametrize(
    "question,expected",
    [
        ("What's the percentage of tickets we've resolved?", Intent(metric="resolution_rate")),
        ("Các yêu cầu hỗ trợ cần xử lý", Intent(metric="open_tickets")),
        ("How many people placed an order?", Intent(metric="buyer_count")),
        ("Show me the number of orders, cancelled orders included", Intent(metric="order_count")),
        ("Aggregate order value by membership tier", Intent(metric="order_value", group_by="tier")),
        ("Tính cả đơn bị hủy, bình quân một đơn là bao nhiêu?", Intent(metric="avg_order_value")),
        (
            "Graph purchases month to month",
            Intent(metric="order_count", group_by="month", chart="bar"),
        ),
    ],
)
async def test_compositional_variants(question, expected):
    result = await Planner().plan(question)
    assert result.intent == expected


@pytest.mark.parametrize(
    "prefix,num",
    [
        ("in the first three months of 2024", 3),
        ("trong tám tháng đầu năm 2024", 8),
        ("first month of 2024", 1),
        ("11 tháng đầu tiên của năm 2024", 11),
        ("first twelve months of 2024", 12),
        ("mười một tháng đầu năm 2024", 11),
    ],
)
async def test_year_prefix(prefix, num):
    result = await Planner().plan("Orders " + prefix, today=TODAY)
    assert result.intent == Intent(
        metric="order_count", start=date(2024, 1, 1), end=date(2024 + num // 12, num % 12 + 1, 1)
    )


@pytest.mark.parametrize(
    "period",
    ["first 14 months of 2024", "hai tháng đầu năm", "nửa đầu năm 2025", "June and August 2025"],
)
async def test_unsupported_intervals_do_not_default_to_year(period):
    result = await Planner().plan("Orders by month " + period, today=TODAY)
    assert result.action == "clarify" and result.reason == "period"


@pytest.mark.parametrize(
    "phrase,metric",
    [
        ("Average value of pending purchases", "avg_order_value"),
        ("Average value of the cancelled orders by tier", "avg_order_value"),
        ("Average spend per person", "avg_customer_value"),
        ("Trung bình mỗi người mua bao nhiêu tiền?", "avg_customer_value"),
        ("Among customers, how many purchased orders?", "buyer_count"),
        ("For Silver buyers, show order counts", "order_count"),
    ],
)
async def test_metric_subject(phrase, metric):
    result = await Planner().plan(phrase)
    assert result.intent and result.intent.metric == metric


async def test_adjacent_months_do_not_require_decomposition():
    result = await Planner().plan("Monthly completed order counts for February and March 2024")
    assert result.intent == Intent(
        metric="order_count",
        group_by="month",
        status="Completed",
        start=date(2024, 2, 1),
        end=date(2024, 4, 1),
    )
