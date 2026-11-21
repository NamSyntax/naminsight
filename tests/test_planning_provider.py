"""Exercise provider configuration, network boundaries, and failure handling without a server."""

import json
from datetime import date
from functools import partial

import httpx
import pytest

from naminsight.domain import DataError, Intent
from naminsight.planning import Planner

LOCAL = "http://localhost:8123/v1"


@pytest.mark.parametrize(
    "mode,url,key",
    [
        ("invalid", "https://example.org", "token"),
        ("local", "", ""),
        ("local", "https://api.example.org", ""),
        ("local", "http://127.0.0.1.example.org", ""),
        ("local", "https://8.8.8.8", ""),
        ("local", "http://0.0.0.0", ""),
        ("local", "http://169.254.10.10", ""),
        ("local", "http://localhost:67890", ""),
        ("cloud", "http://example.org", "token"),
        ("cloud", "https://example.org", ""),
        ("cloud", "https://user:password@example.org", "token"),
        ("cloud", "https://api.example.org/v1?auth=secret", "token"),
        ("cloud", "https://example.org", "invalid\ntoken"),
    ],
)
def test_config_errors_never_echo_the_config(mode, url, key):
    with pytest.raises(DataError, match="^model_config$"):
        Planner(mode, url, "fixture", key)


def response(content, finish="stop"):
    return httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": finish, "message": {"content": content}}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 4},
        },
    )


def mock_http(monkeypatch, handler):
    factory = partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "AsyncClient", factory)


@pytest.mark.parametrize(
    "mode,url,expected",
    [
        ("local", LOCAL, "http://127.0.0.1:8123/v1/chat/completions"),
        ("local", "http://[::1]:8123", "http://[::1]:8123/v1/chat/completions"),
        ("local", "http://172.16.0.1/v1/", "http://172.16.0.1/v1/chat/completions"),
        ("cloud", "https://example.org/v1", "https://example.org/v1/chat/completions"),
    ],
)
async def test_measure_only_request(monkeypatch, mode, url, expected):
    def provider(request):
        assert request.method == "POST" and str(request.url) == expected
        assert request.headers["authorization"] == "Bearer test-token"
        body = json.loads(request.content)
        assert "test-token" not in request.content.decode()
        assert [m["role"] for m in body["messages"]] == ["system", "user"]
        assert json.loads(body["messages"][1]["content"]) == {
            "question": "Total revenue of completed orders in the last month",
            "reference_day": "2025-01-15",
            "previous": None,
        }
        fmt = body["response_format"]["json_schema"]
        assert fmt["strict"] and fmt["schema"]["additionalProperties"] is False
        assert fmt["schema"]["required"] == ["metric"]
        return response('{"metric": "order_value"}')

    mock_http(monkeypatch, provider)
    planner = Planner(mode, url, "small-model", "test-token")
    assert planner.provider and not planner.provider.client.trust_env
    try:
        plan = await planner.plan(
            "Total revenue of completed orders in the last month", today=date(2025, 1, 15)
        )
    finally:
        await planner.close()
    assert plan.intent == Intent(
        metric="order_value", status="Completed", start=date(2024, 12, 1), end=date(2025, 1, 1)
    )
    assert (plan.model_calls, plan.tokens_in, plan.tokens_out) == (1, 15, 4)


@pytest.mark.parametrize(
    "case,reason",
    [
        ("redirect", "model_unavailable"),
        ("timeout", "model_unavailable"),
        ("failure", "model_unavailable"),
        ("extra", "model_invalid"),
        ("invalid", "model_invalid"),
        ("truncated", "model_invalid"),
        ("oversized", "model_invalid"),
    ],
)
async def test_no_fallback_on_failure(monkeypatch, case, reason):
    urls = []

    def provider(request):
        urls.append(str(request.url))
        if case == "redirect":
            return httpx.Response(307, headers={"Location": "https://example.org"})
        if case == "timeout":
            raise httpx.ReadTimeout("provider details")
        if case == "failure":
            return httpx.Response(503, text="private details")
        if case == "extra":
            return response('{"metric": "order_count", "status":"Cancelled"}')
        if case == "truncated":
            return response('{"metric":"order_count"}', "length")
        if case == "oversized":
            return response(" " * 65536 + '{"metric":"order_count"}')
        return response("nonsense")

    mock_http(monkeypatch, provider)
    planner = Planner("local", LOCAL, "small-model")
    try:
        with pytest.raises(DataError, match=f"^{reason}$"):
            await planner.plan("Count orders")
    finally:
        await planner.close()
    assert urls == ["http://127.0.0.1:8123/v1/chat/completions"]


async def test_no_model_for_private_requests_ambiguity_or_redraw(monkeypatch):
    mock_http(monkeypatch, lambda _: pytest.fail("Unexpected provider call"))
    p = Planner("cloud", "https://example.org/v1", "test-model", "token")
    previous = Intent(metric="order_value", group_by="month")
    try:
        assert (await p.plan("Show buyer emails")).action == "deny"
        assert (await p.plan("Average spend?", previous)).action == "clarify"
        assert (await p.plan("Use a line chart", previous)).action == "redraw"
    finally:
        await p.close()


async def test_scope_and_denominator_edits_never_need_model(monkeypatch):
    mock_http(monkeypatch, lambda _: pytest.fail("Explicit scope edit must stay local"))
    p = Planner("local", LOCAL, "test-model")
    try:
        before = Intent(metric="open_tickets", tier="Platinum")
        edit = await p.plan("Nếu đổi sang Gold thì sao?", before)
        assert edit.intent == Intent(metric="open_tickets", tier="Gold")
        change = await p.plan(
            "And per customer instead?", Intent(metric="avg_order_value", status="Completed")
        )
        assert change.intent == Intent(metric="avg_customer_value", status="Completed")
        assert change.model_calls == edit.model_calls == 0
    finally:
        await p.close()


async def test_unsupported_scope_never_sent(monkeypatch):
    mock_http(monkeypatch, lambda _: pytest.fail("Unsupported scope should be caught locally"))
    planner = Planner("local", LOCAL, "model")
    try:
        for q in ("Orders by country", "Count orders in Hanoi", "Count orders below 300"):
            assert (await planner.plan(q)).action == "insufficient_data"
    finally:
        await planner.close()


@pytest.mark.parametrize("metric,expected", [("deny", "deny"), ("unsupported", "analyze")])
async def test_only_recover_explicit_bounded_counts(monkeypatch, metric, expected):
    mock_http(monkeypatch, lambda _: response(json.dumps({"metric": metric})))
    planner = Planner("local", LOCAL, "test-model")
    try:
        result = await planner.plan("Đếm đơn hoàn tất")
        assert result.action == expected and result.model_calls == 1
        if expected == "analyze":
            assert result.intent == Intent(metric="order_count", status="Completed")
        unknown = await planner.plan("Find an insight from the orders")
        assert unknown.action in ("deny", "insufficient_data")
    finally:
        await planner.close()


@pytest.mark.parametrize("metric", ["resolution_rate", "open_tickets"])
async def test_provider_cannot_switch_from_orders_to_tickets(monkeypatch, metric):
    mock_http(monkeypatch, lambda _: response(json.dumps({"metric": metric})))
    planner = Planner("local", LOCAL, "test-model")
    try:
        pending = await planner.plan("Có bao nhiêu đơn hàng đang chờ xử lý?")
        assert pending.intent == Intent(metric="order_count", status="Pending")
        wrong = await planner.plan("Total value of completed orders")
        assert wrong.action == "insufficient_data" and wrong.intent is None
    finally:
        await planner.close()
