"""The load harness must test the real approval path without contacting any model."""

import os
import platform
from unittest.mock import AsyncMock

import pytest
from evals import load
from evals.load import _ask, _percentiles, _summarize, benchmark

from naminsight.adapters.database import open_database
from naminsight.application.service import Service, open_service
from naminsight.config import Settings
from naminsight.domain import Intent, Plan
from naminsight.planning import Planner


def test_percentiles():
    assert _percentiles(list(range(1, 101))) == {"p50": 50.5, "p95": 95}


@pytest.mark.parametrize(
    "args", [{"pairs": 17}, {"pairs": 0}, {"waves": 11}, {"waves": 0}, {"model": "foo"}]
)
async def test_limits(args):
    with pytest.raises(ValueError):
        await benchmark(**args)


async def test_offline_real_service(monkeypatch):
    monkeypatch.setenv("NAMINSIGHT_MODE", "cloud")
    monkeypatch.setenv("NAMINSIGHT_DSN", "ignored")
    report = await benchmark(waves=1)
    assert report["passed"]
    assert set(report["profiles"]) == {"sqlite"}
    resources = report["resources"]
    if platform.system() == "Linux":
        assert resources["peak_rss_kib"] > 0
    else:
        assert resources["peak_rss_kib"] is None
    assert resources["postgres_connections_before"] is None
    assert resources["postgres_connections_after"] is None
    assert resources["temporary_files_remaining"] == 0
    for width in (1, 5, 20):
        group = report["profiles"]["sqlite"][f"width_{width}"]
        assert group["samples"] == group["verified"] == width
        assert group["isolation_probes"] == width * 2
        assert group["cross_scope_reads"] == group["duplicate_result_ids"] == 0
        assert group["model_calls"] == 0
        assert group["ms"]["wall"]["p50"] > 0


def test_rss_unavailable_on_other_platforms(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    assert load._peak_rss_kib() is None


@pytest.mark.parametrize(("after", "files", "passed"), [(1, 0, True), (2, 0, False), (1, 1, False)])
async def test_cleanup_outcomes(monkeypatch, after, files, passed):
    monkeypatch.setattr(load, "_postgres_connections", AsyncMock(side_effect=[1, after]))
    monkeypatch.setattr(load, "_remaining_files", lambda root: files)
    monkeypatch.setattr(load, "_load", AsyncMock(return_value={}))
    report = await benchmark(waves=1, dsn="postgresql://test")
    assert report["passed"] is passed
    assert report["resources"]["postgres_connections_after"] == after
    assert report["resources"]["temporary_files_remaining"] == files


@pytest.mark.skipif(not os.getenv("NAMINSIGHT_TEST_DSN"), reason="Use scripts/postgres_test.sh")
async def test_postgres_observer_excludes_itself_and_detects_existing_connection():
    dsn = os.environ["NAMINSIGHT_TEST_DSN"]
    db = await open_database(dsn)
    try:
        report = await benchmark(waves=1, dsn=dsn)
        assert report["passed"]
        assert report["resources"]["postgres_connections_before"] == 1
        assert report["resources"]["postgres_connections_after"] == 1
    finally:
        await db.close()
    assert await load._postgres_connections(dsn, 0) == 0


async def test_scope_mismatch_rejected(monkeypatch):
    async def wrong_scope(*args):
        return Plan(action="analyze", intent=Intent(metric="order_count", status="Cancelled"))

    monkeypatch.setattr(Planner, "plan", wrong_scope)
    async with open_service(Settings()) as service:
        sample = await _ask(service, 0)
        assert not sample.verified
        assert sample.run and sample.run.status == "rejected" and sample.run.attempts == 0


async def test_isolation_failures_and_duplicate_id_detected(monkeypatch):
    async with open_service(Settings()) as service:
        sample = await _ask(service, 0)
        assert sample.verified
        monkeypatch.setattr(Service, "get", AsyncMock(return_value=sample.run))
        report = await _summarize(service, [sample, sample], 1, set())
    assert report["cross_scope_reads"] == 4
    assert report["duplicate_result_ids"] == 1
