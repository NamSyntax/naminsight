"""Approval and evidence invariants across real checkpoints, isolated scopes and failures."""

import asyncio
import os
import time
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest

from naminsight.adapters import journal
from naminsight.application import service
from naminsight.application.runs import Run, Scope
from naminsight.application.service import Decision, Service, open_service
from naminsight.config import Settings
from naminsight.domain import DataError, Intent, Plan

OWNER = Scope(actor="alice", thread="one")
OTHER_ACTOR = Scope(actor="bob", thread="one")
OTHER_THREAD = Scope(actor="alice", thread="two")
TOTAL = "What is the total value of all completed orders?"
WITH_TICKETS = "And if we include only customers with open tickets?"


@pytest.fixture(params=["sqlite", "postgres"] if os.getenv("NAMINSIGHT_TEST_DSN") else ["sqlite"])
def settings(request, tmp_path):
    return Settings(
        state=str(tmp_path / "runs.sqlite"),
        dsn=os.environ["NAMINSIGHT_TEST_DSN"] if request.param == "postgres" else "",
    )


@pytest.fixture
async def app(settings):
    async with open_service(settings) as instance:
        yield instance


@pytest.fixture
def reads(app, monkeypatch):
    spy = AsyncMock(wraps=app.db.fetch)
    monkeypatch.setattr(app.db, "fetch", spy)
    return spy


@pytest.fixture
def clock(monkeypatch):
    # Advance only wall time for lease checks, never the event loop's scheduling clock.
    fake = SimpleNamespace(
        now=time.time(), monotonic=time.monotonic, perf_counter=time.perf_counter
    )
    fake.time = lambda: fake.now
    monkeypatch.setattr(service, "time", fake)
    monkeypatch.setattr(journal, "time", fake)
    return fake


async def decide(app: Service, request: Run, decision: Decision = "approve") -> Run:
    assert request.action
    return await app.decide(request.scope, request.run_id, request.action.fingerprint, decision)


async def test_approve_snapshot_and_require_new_review_for_new_filter(app, reads):
    initial = await app.ask(OWNER, TOTAL)
    assert initial.status == "pending" and initial.action and not initial.evidence
    assert initial.action.query.params == ("Completed",)
    reads.assert_not_awaited()
    with pytest.raises(DataError, match="pending_review"):
        await app.ask(OWNER, TOTAL)
    done = await decide(app, initial)
    assert done.status == "succeeded" and done.evidence
    assert done.evidence.result.rows == ((800,),)
    assert done.evidence.query == initial.action.query
    reads.assert_awaited_once_with(initial.action.query)
    next_run = await app.ask(OWNER, WITH_TICKETS)
    assert next_run.status == "pending" and next_run.action
    assert next_run.run_id != done.run_id and not next_run.evidence
    with pytest.raises(DataError, match="approval_mismatch"):
        await app.decide(OWNER, next_run.run_id, initial.action.fingerprint, "approve")
    reads.assert_awaited_once()
    second = await decide(app, next_run)
    assert second.evidence and second.evidence.result.rows == ((300,),)
    assert second.evidence.result_id != done.evidence.result_id
    assert reads.await_args_list == [call(initial.action.query), call(next_run.action.query)]


@pytest.mark.parametrize(
    ("decision", "status"), [("reject", "rejected"), ("cancel", "cancelled"), ("expire", "expired")]
)
async def test_declined_decisions_stay_terminal(app, reads, decision, status):
    pending = await app.ask(OWNER, TOTAL)
    result = await decide(app, pending, decision)
    assert result.status == status and not result.evidence
    assert await decide(app, pending) == result
    reads.assert_not_awaited()


async def test_actor_and_thread_must_both_match(app, reads):
    pending = await app.ask(OWNER, TOTAL)
    assert pending.action
    for wrong_scope in (OTHER_ACTOR, OTHER_THREAD):
        assert await app.history(wrong_scope) == []
        with pytest.raises(DataError, match="not_found"):
            await app.decide(wrong_scope, pending.run_id, pending.action.fingerprint, "approve")
    reads.assert_not_awaited()
    result = await decide(app, pending)
    assert result.evidence
    for wrong_scope in (OTHER_ACTOR, OTHER_THREAD):
        with pytest.raises(DataError, match="not_found"):
            await app.get(wrong_scope, result.run_id)
        assert await app.history(wrong_scope) == []


async def test_modified_action_cannot_resume_original_checkpoint(app, reads):
    pending = await app.ask(OWNER, TOTAL)
    action = pending.action
    assert action
    different = action.model_copy(
        update={"query": action.query.model_copy(update={"params": ("Cancelled",)})}
    )
    assert await app.journal.replace(pending, pending.model_copy(update={"action": different}))
    with pytest.raises(DataError, match="approval_mismatch"):
        await decide(app, pending)
    outcome = await app.decide(OWNER, pending.run_id, different.fingerprint, "approve")
    assert outcome.status == "failed" and not outcome.evidence
    reads.assert_not_awaited()


async def test_schema_change_after_review_disables_only_affected_action(app, reads):
    pending = await app.ask(OWNER, TOTAL)
    app.missing.add("orders.amount")
    result = await decide(app, pending)
    assert result.reason == "missing_schema" and not result.evidence
    reads.assert_not_awaited()
    unaffected = await decide(app, await app.ask(OWNER, "How many orders are there?"))
    assert unaffected.evidence and unaffected.evidence.result.rows == ((4,),)


async def test_restart_resumes_approval_and_restores_typed_answer_once(settings, monkeypatch):
    async with open_service(settings) as first:
        plan = Plan(action="analyze", intent=Intent(metric="avg_order_value", status="Completed"))
        monkeypatch.setattr(first.planner, "plan", AsyncMock(return_value=plan))
        pending = await first.ask(OWNER, "Average value per completed order?")
    async with open_service(settings) as second:
        answer = await decide(second, pending)
        assert answer.evidence and answer.evidence.result.rows == ((Decimal("266.67"),),)
    async with open_service(settings) as third:
        spy = AsyncMock(wraps=third.db.fetch)
        monkeypatch.setattr(third.db, "fetch", spy)
        assert await third.get(OWNER, pending.run_id) == answer
        assert await decide(third, pending) == answer
        spy.assert_not_awaited()


async def test_policy_change_blocks_old_approval(settings):
    async with open_service(settings) as first:
        pending = await first.ask(OWNER, TOTAL)
    async with open_service(replace(settings, timezone="UTC")) as second:
        with pytest.raises(DataError, match="policy_changed"):
            await decide(second, pending)
        assert await second.history(OWNER) == []


async def test_two_service_instances_claim_at_most_once(settings, monkeypatch):
    async with open_service(settings) as a, open_service(settings) as b:
        pending = await a.ask(OWNER, TOTAL)
        spies = []
        for instance in [a, b]:
            spy = AsyncMock(wraps=instance.db.fetch)
            spies.append(spy)
            monkeypatch.setattr(instance.db, "fetch", spy)
        results = await asyncio.gather(decide(a, pending), decide(b, pending))
        assert sum(spy.await_count for spy in spies) == 1
        final = await b.get(OWNER, pending.run_id)
        assert final.status == "succeeded" and final in results


async def test_unknown_after_interrupted_claim_cannot_autorun(settings, clock, monkeypatch):
    async with open_service(settings) as first:
        pending = await first.ask(OWNER, TOTAL)
        claiming = pending.model_copy(update={"status": "running", "decision_at": clock.now})
        assert await first.journal.replace(pending, claiming)
    clock.now += settings.processing_seconds + 3
    async with open_service(settings) as second:
        spy = AsyncMock(wraps=second.db.fetch)
        monkeypatch.setattr(second.db, "fetch", spy)
        result = await decide(second, pending)
        assert result.status == "unknown" and not result.evidence
        spy.assert_not_awaited()


async def test_approval_expiry_and_journal_retention(app, reads, clock):
    pending = await app.ask(OWNER, TOTAL)
    clock.now = pending.action.expires_at
    assert (await app.get(OWNER, pending.run_id)).status == "expired"
    assert (await decide(app, pending)).status == "expired"
    reads.assert_not_awaited()
    clock.now = pending.keep_until
    assert await app.history(OWNER) == []
    with pytest.raises(DataError, match="not_found"):
        await app.get(OWNER, pending.run_id)
    await app.purge()
    assert await app.journal.db.execute_fetchall("SELECT id FROM runs") == []


@pytest.mark.parametrize(("retryable", "expected"), [(True, 2), (False, 1)])
async def test_failed_reads_are_bounded_and_never_evidence(app, reads, retryable, expected):
    reads.side_effect = DataError("database_unavailable", retryable=retryable)
    pending = await app.ask(OWNER, TOTAL)
    result = await decide(app, pending)
    assert result.status == "failed" and result.reason == "database_unavailable"
    assert result.attempts == expected and not result.evidence
    assert reads.await_args_list == [call(pending.action.query)] * expected
    assert await decide(app, pending) == result
    assert reads.await_count == expected


async def test_retry_once_only_while_the_same_approval_is_valid(app, reads, clock):
    pending = await app.ask(OWNER, TOTAL)
    reads.side_effect = [
        DataError("database_unavailable", True),
        [{"n": 3, "entities": 3, "valued": 3, "total": 800}],
    ]
    result = await decide(app, pending)
    assert result.status == "succeeded" and result.attempts == 2
    assert reads.await_args_list == [call(pending.action.query)] * 2
    later = await app.ask(OWNER, TOTAL)

    async def expire(query):
        clock.now = later.action.expires_at
        raise DataError("database_unavailable", True)

    reads.side_effect = expire
    blocked = await decide(app, later)
    assert blocked.status == "expired" and blocked.attempts == 1 and not blocked.evidence
    assert reads.await_count == 3


@pytest.mark.parametrize(
    "rows", [[], [{"n": 1}], [{"n": 2, "entities": 1, "valued": 2, "total": 999}]]
)
async def test_invalid_result_never_becomes_evidence(app, reads, rows):
    reads.return_value = rows
    result = await decide(app, await app.ask(OWNER, TOTAL))
    assert result.status == "failed" and result.reason == "verification_failed"
    assert result.attempts == 1 and not result.evidence


async def test_malformed_provider_response_cannot_succeed(app, reads, monkeypatch):
    async def malformed(*args):
        return Plan.model_validate_json('{"private":"provider-payload"}')

    monkeypatch.setattr(app.planner, "plan", malformed)
    result = await app.ask(OWNER, TOTAL)
    assert result.status == "failed" and not result.action and not result.evidence
    assert "provider-payload" not in result.dump()
    reads.assert_not_awaited()


async def test_processing_timeout_after_approval(settings, monkeypatch):
    async with open_service(replace(settings, processing_seconds=0.4)) as app:
        pending = await app.ask(OWNER, TOTAL)
        started = asyncio.Event()

        async def hang(query):
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(app.db, "fetch", hang)
        result = await asyncio.wait_for(decide(app, pending), timeout=3)
        assert started.is_set()
        assert result.status == "failed" and result.reason == "deadline" and not result.evidence
        assert result.attempts == 1 and result.timings["execution_ms"] > 0


async def test_cancellation_releases_scope_and_does_not_retry(app, reads):
    started = asyncio.Event()

    async def hang(query):
        started.set()
        await asyncio.Event().wait()

    reads.side_effect = hang
    pending = await app.ask(OWNER, TOTAL)
    job = asyncio.create_task(decide(app, pending))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        with pytest.raises(DataError, match="busy"):
            await decide(app, pending)
    finally:
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
    cancelled = await app.get(OWNER, pending.run_id)
    assert cancelled.status == "cancelled" and not cancelled.evidence
    assert cancelled.attempts == 1 and cancelled.timings["execution_ms"] > 0
    assert await decide(app, pending) == cancelled
    reads.assert_awaited_once()
    assert (await app.ask(OWNER, TOTAL)).status == "pending"


async def test_redraw_only_reuses_identical_snapshot_without_extending_ttl(
    app, reads, monkeypatch, clock
):
    original = Intent(metric="order_count", group_by="status")
    chart = original.model_copy(update={"chart": "bar"})
    planner = AsyncMock(
        side_effect=[
            Plan(action="analyze", intent=original),
            Plan(action="redraw", intent=chart),
            Plan(action="redraw", intent=chart.model_copy(update={"status": "Completed"})),
        ]
    )
    monkeypatch.setattr(app.planner, "plan", planner)
    initial = await decide(app, await app.ask(OWNER, "table"))
    assert initial.evidence
    clock.now += 10
    redraw = await app.ask(OWNER, "draw it")
    assert redraw.run_id != initial.run_id and redraw.keep_until == initial.keep_until
    assert redraw.evidence == initial.evidence and redraw.status == "succeeded"
    changed = await app.ask(OWNER, "draw only completed")
    assert changed.status == "insufficient_data" and not changed.evidence
    reads.assert_awaited_once()


async def test_one_actor_cannot_fill_the_whole_queue(settings):
    async with open_service(replace(settings, concurrency=1)) as app:
        entered = asyncio.Event()

        async def queue_second():
            entered.set()
            async with app._limit(OTHER_THREAD):
                pass

        async with app._limit(OWNER):
            job = asyncio.create_task(queue_second())
            await entered.wait()
            with pytest.raises(DataError, match="busy"):
                await app.ask(Scope(actor=OWNER.actor, thread="third"), TOTAL)
        await job
        assert (await app.ask(OTHER_ACTOR, TOTAL)).status == "pending"
