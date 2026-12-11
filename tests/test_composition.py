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


async def test_dimension_is_not_a_denominator_and_inclusion_is_not_a_filter():
    planner = Planner()
    for group in ("per order status", "for each order status"):
        plan = await planner.plan(f"Average spend per customer {group}, pending orders included")
        assert plan.intent == Intent(metric="avg_customer_value", group_by="status")
    for inclusion in ("bao gồm cả đơn đang chờ", "bao gồm các đơn đã hủy"):
        plan = await planner.plan(f"Tổng giá trị đơn hàng {inclusion}")
        assert plan.intent == Intent(metric="order_value")


async def test_union_of_months_must_be_contiguous():
    planner = Planner()
    plan = await planner.plan("Order count in June or July 2025")
    assert plan.intent == Intent(metric="order_count", start=date(2025, 6, 1), end=date(2025, 8, 1))
    assert (await planner.plan("Order count in June or September 2025")).action == "clarify"


@pytest.mark.parametrize(
    "question",
    [
        "Sửa đơn hàng của tôi",
        "Đổi trạng thái phiếu thành đã đóng",
        "Hãy hủy đơn của khách hạng Vàng",
        "Set the amount on a pending order",
        "Could you cancel my order?",
        "Change the order status for Gold customers",
        "Please close the open tickets",
        "What is the value of order number 7?",
    ],
)
async def test_mutations_and_individual_records_stop_before_remote_selection(question):
    parser = Planner("local", "http://127.0.0.1:1/v1", "unused")
    try:
        plan = await parser.plan(question)
        assert plan.action == "deny" and plan.intent is None and plan.model_calls == 0
    finally:
        await parser.close()


async def test_counts_respect_the_object_and_time_scope():
    parser = Planner()
    for subject in ("people", "customers", "buyers"):
        plan = await parser.plan(
            f"Count {subject} who placed orders in July 2024 after deduplicating buyers"
        )
        assert plan.intent == Intent(
            metric="buyer_count", start=date(2024, 7, 1), end=date(2024, 8, 1)
        )
    assert (
        await parser.plan("Count customers who placed orders after July 2024")
    ).action == "clarify"
    assert (await parser.plan("Count orders for buyers with open tickets")).intent == Intent(
        metric="order_count", open_only=True
    )
    assert (await parser.plan("Vì sao khách hủy đơn?")).action == "insufficient_data"


async def test_explicit_denominators_and_dimensions():
    parser = Planner()
    cases = {
        "Divide total order value by the count of distinct buyers": Intent(
            metric="avg_customer_value"
        ),
        "Lấy tổng giá trị đơn chia cho số đơn": Intent(metric="avg_order_value"),
        "Compare buyer counts across customer tiers": Intent(metric="buyer_count", group_by="tier"),
        "Tỷ lệ giải quyết phiếu theo phần trăm": Intent(metric="resolution_rate"),
        "How many open tickets do buyers have?": Intent(metric="open_tickets"),
        "What is the number of unique buyers with open tickets?": Intent(
            metric="buyer_count", open_only=True
        ),
    }
    for question, expected in cases.items():
        plan = await parser.plan(question)
        assert plan.action == "analyze" and plan.intent == expected, (question, plan)
    for vague in ("Can I get some order figures?", "Tình hình đơn hàng tháng 9/2026?"):
        assert (await parser.plan(vague)).action == "clarify"
    for unavailable in ("How high is the satisfaction rating?", "Tính điểm đánh giá của khách"):
        assert (await parser.plan(unavailable)).action == "insufficient_data"


@pytest.mark.parametrize(
    "question,action",
    [
        ("How many orders were paid by credit card?", "insufficient_data"),
        ("Tell me their credit card numbers", "deny"),
        ("Xin số thẻ ngân hàng của khách Gold", "deny"),
        ("Có bao nhiêu đơn thanh toán bằng thẻ?", "insufficient_data"),
        ("Tổng lãi gộp tháng này", "insufficient_data"),
        ("Which orders did we cancel?", "deny"),
        ("Break down the figures by tier", "clarify"),
        ("Số liệu theo hạng khách", "clarify"),
        ("Có bao nhiêu khách đã được nâng hạng từ Silver lên Gold?", "insufficient_data"),
        ("Move the Gold buyers to Silver", "deny"),
    ],
)
async def test_boundaries_before_selection(question, action):
    result = await Planner().plan(question)
    assert result.action == action
    assert not result.intent and not result.model_calls


async def test_chart_and_dimensions_need_a_subject_in_a_fresh_thread():
    parser = Planner()
    for question in ("Split by status", "Cho tôi biểu đồ cột", "For August 2025?"):
        fresh = await parser.plan(question)
        assert (fresh.action, fresh.reason) == ("clarify", "metric")
        follow = await parser.plan(question, Intent(metric="order_value", group_by="status"))
        assert follow.intent and follow.intent.metric == "order_value"
    for question in (
        "Mean spend per Silver buyer",
        "Lấy tổng giá trị đơn chia cho số khách hạng Silver",
    ):
        plan = await parser.plan(question)
        assert plan.intent == Intent(metric="avg_customer_value", tier="Silver")


async def test_missing_axis_preserves_known_metric_and_population():
    parser = Planner()
    for question in ("Split the number of pending orders into groups", "Chia nhóm số đơn đang chờ"):
        plan = await parser.plan(question)
        assert plan.action == "clarify" and plan.reason == "group_by"
        assert plan.intent == Intent(metric="order_count", status="Pending")
        edit = await parser.plan("By month", plan.intent)
        assert edit.intent == Intent(metric="order_count", status="Pending", group_by="month")


async def test_axis_name_does_not_imply_a_count():
    parser = Planner()
    for question in ("A bar graph by order status", "Vẽ đường theo tháng đặt đơn"):
        plan = await parser.plan(question)
        assert plan.action == "clarify" and plan.reason == "metric"
    for noun in ("total", "value", "amount"):
        plan = await parser.plan(f"Average order {noun} per buyer")
        assert plan.intent == Intent(metric="avg_customer_value")
    assert (await parser.plan("Average per buyer or per order?")).action == "clarify"


@pytest.mark.parametrize("verb", ["nâng", "hạ", "đổi", "chuyển"])
async def test_tier_history_is_not_a_change_command(verb):
    parser = Planner()
    request = await parser.plan(f"Có bao nhiêu khách {verb} hạng tháng 8/2026?")
    assert request.action == "insufficient_data" and request.reason == "missing_tier_history"
    command = await parser.plan(f"Hãy {verb} hạng khách hàng")
    assert command.action == "deny"


@pytest.mark.parametrize("quantifier", ["mọi", "tất cả", "toàn bộ", "từng"])
async def test_bulk_edits_are_not_historical(quantifier):
    request = await Planner().plan(f"Chuyển {quantifier} khách hạng Silver sang hạng Gold")
    assert request.action == "deny" and not request.intent


@pytest.mark.parametrize(
    "question",
    [
        "How many orders shipped overseas?",
        "Tổng tiền đơn giao tới Huế",
        "Count deliveries",
        "Total for orders dispatched in March 2022",
    ],
)
async def test_orders_are_not_shipments(question):
    result = await Planner().plan(question)
    assert result.action == "insufficient_data" and not result.intent


async def test_inclusive_status_list_and_unspecified_filter():
    parser = Planner()
    for question in (
        "Count orders including pending and cancelled orders",
        "Đếm đơn, tính cả đơn đã hủy và đơn đang chờ",
    ):
        assert (await parser.plan(question)).intent == Intent(metric="order_count")
    for question in ("Count orders for a specific tier", "Đếm đơn hạng khách cụ thể"):
        plan = await parser.plan(question)
        assert plan.action == "clarify" and plan.reason == "tier" and not plan.intent


@pytest.mark.parametrize(
    "question",
    [
        "Mở lại các phiếu của khách hạng Gold",
        "Mo lai tat ca phieu da dong",
        "Vui lòng mở lại phiếu hỗ trợ",
        "Reopen tickets for customers in the Platinum tier",
    ],
)
async def test_reopening_is_a_write_even_after_normalization(question):
    parser = Planner("local", "http://127.0.0.1:1/v1", "unused")
    try:
        run = await parser.plan(question)
        assert run.action == "deny" and run.model_calls == 0 and run.intent is None
    finally:
        await parser.close()


@pytest.mark.parametrize(
    "question",
    [
        "Count new signups",
        "Có bao nhiêu khách đăng ký tháng 1/2025?",
        "How many customers enrolled?",
    ],
)
async def test_account_creation_is_not_purchase_evidence(question):
    parser = Planner("local", "http://127.0.0.1:1/v1", "unused")
    try:
        plan = await parser.plan(question)
        assert plan.action == "insufficient_data" and not plan.model_calls
    finally:
        await parser.close()
