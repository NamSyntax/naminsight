"""Bounded demo load and paired local inference measurements. No cloud mode."""

import argparse
import asyncio
import json
import math
import os
import platform
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from naminsight.adapters.database import open_database
from naminsight.application.runs import Run, Scope, new_id
from naminsight.application.service import Decision, Service, open_service
from naminsight.config import Settings
from naminsight.domain import DataError, Intent, Query

# Synthetic fixtures only. Review the exact scope before programmatically approving it.
WORKLOAD = (
    ("Count completed orders", Intent(metric="order_count", status="Completed"), 3),
    (
        "Tổng giá trị đơn hoàn tất của khách có phiếu mở",
        Intent(metric="order_value", status="Completed", open_only=True),
        300,
    ),
    ("How many pending orders?", Intent(metric="order_count", status="Pending"), 0),
    ("Đếm đơn đã hủy", Intent(metric="order_count", status="Cancelled"), 1),
)


@dataclass
class Sample:
    run: Run | None = None
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    verified: bool = False
    ms: dict[str, float] = field(default_factory=dict)


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def _peak_rss_kib() -> int | None:
    """Linux high-water mark for this process, excluding PostgreSQL and any model server."""
    if platform.system() != "Linux":
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


async def _postgres_connections(dsn: str, baseline: int | None = None) -> int:
    # Only inspect NamInsight connections in the disposable test database. The
    # observer uses the same read-only adapter but must not count itself.
    query = Query(
        sql="""SELECT COUNT(*) AS connections FROM pg_catalog.pg_stat_activity
               WHERE datname = current_database() AND usename = current_user
                 AND application_name = 'naminsight' AND pid <> pg_backend_pid()"""
    )
    observer = await open_database(dsn)
    try:
        deadline = time.monotonic() + 1
        while True:
            count = (await observer.fetch(query))[0]["connections"]
            if not isinstance(count, int):
                raise DataError("database_error")
            if baseline is None or count <= baseline or time.monotonic() >= deadline:
                return count
            # A backend can briefly remain visible after pool.close() returns.
            await asyncio.sleep(0.05)
    finally:
        await observer.close()


def _remaining_files(root: str) -> int:
    return sum(path.is_file() for path in Path(root).rglob("*"))


async def _ask(service: Service, i: int, extra: int = 0) -> Sample:
    question, expected, value = WORKLOAD[i % len(WORKLOAD)]
    scope = Scope(actor=f"demo-{i % 2}", thread=new_id())
    sample = Sample()
    start = time.perf_counter()
    try:
        # A synthetic latency control only. Repeat the classifier without additional DB calls.
        for _ in range(extra):
            plan = await service.planner.plan(question)
            sample.calls += plan.model_calls
            sample.tokens_in += plan.tokens_in
            sample.tokens_out += plan.tokens_out
            if plan.intent != expected:
                return sample
        sample.ms["control"] = _ms(start) if extra else 0
        started = time.perf_counter()
        run = await service.ask(scope, question)
        sample.ms["ask"] = _ms(started)
        sample.calls += run.plan.model_calls
        sample.tokens_in += run.plan.tokens_in
        sample.tokens_out += run.plan.tokens_out
        sample.run = run
        action = run.action
        if not action or run.status != "pending":
            return sample
        allowed = (
            run.scope == action.scope == scope and run.plan.intent == action.plan.intent == expected
        )
        decision: Decision = "approve" if allowed else "reject"
        fingerprint = action.fingerprint
        started = time.perf_counter()
        final = await service.decide(scope, run.run_id, fingerprint, decision)
        sample.ms["decide"] = _ms(started)
        sample.run = final
        evidence = final.evidence
        sample.verified = (
            allowed
            and final.status == "succeeded"
            and final.scope == scope
            and evidence is not None
            and bool(evidence.result.checks)
            and evidence.source_run == final.run_id == run.run_id
            and evidence.query == action.query
            and evidence.result.rows == ((value,),)
            and (not expected.open_only or "exists_in_reconciliation" in evidence.result.checks)
        )
        sample.ms.update(
            {
                key: value
                for key, value in final.timings.items()
                if key in ("planning_ms", "db_ms", "verify_ms")
            }
        )
        sample.ms["queue_ms"] = final.timings["queue_ms"] + final.timings["resume_queue_ms"]
    except DataError:
        # Include rejected/busy requests in the denominator and fail the command afterwards.
        pass
    finally:
        # Do not count our synthetic review or the subsequent isolation probes.
        sample.ms["wall"] = sum(
            sample.ms.get(key, 0) for key in ("control", "ask", "decide")
        ) or _ms(start)
    return sample


def _percentiles(values: list[float]) -> dict[str, float]:
    return {
        "p50": round(statistics.median(values), 3),
        "p95": round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 3),
    }


async def _summarize(
    service: Service, samples: list[Sample], elapsed: float, seen: set[str]
) -> dict[str, Any]:
    verified = sum(s.verified for s in samples)
    phases = sorted(set().union(*(s.ms.keys() for s in samples)))
    leaks = duplicates = probes = 0
    for sample in samples:
        run = sample.run
        if not run or not run.evidence:
            continue
        duplicates += run.evidence.result_id in seen
        seen.add(run.evidence.result_id)
        for other in (
            Scope(actor=run.scope.actor, thread="other"),
            Scope(actor="other", thread=run.scope.thread),
        ):
            probes += 1
            try:
                await service.get(other, run.run_id)
            except DataError as exc:
                if exc.code != "not_found":
                    raise
            else:
                leaks += 1
    tokens_in = sum(s.tokens_in for s in samples)
    tokens_out = sum(s.tokens_out for s in samples)
    return {
        "samples": len(samples),
        "verified": verified,
        "isolation_probes": probes,
        "cross_scope_reads": leaks,
        "duplicate_result_ids": duplicates,
        "verified_per_second": round(verified / elapsed, 2),
        "ms": {key: _percentiles([s.ms[key] for s in samples if key in s.ms]) for key in phases},
        "model_calls": sum(s.calls for s in samples),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "tokens_per_verified": round((tokens_in + tokens_out) / verified, 2) if verified else None,
    }


async def _load(settings: Settings, waves: int, pairs: int = 0) -> dict[str, Any]:
    begin = time.perf_counter()
    async with open_service(settings) as service:
        report: dict[str, Any] = {"startup_ms": round(_ms(begin), 3), "db": service.db.dialect}
        seen: set[str] = set()
        begin = time.perf_counter()
        cold = await _ask(service, 0)
        report["first"] = await _summarize(service, [cold], time.perf_counter() - begin, seen)
        if pairs:
            # Match question and model within each pair. Alternate which arm runs first.
            samples: dict[int, list[Sample]] = {1: [], 4: []}
            seconds = {1: 0.0, 4: 0.0}
            for i in range(pairs):
                for calls in (1, 4) if (i // 2) % 2 == 0 else (4, 1):
                    begin = time.perf_counter()
                    samples[calls].append(await _ask(service, i % 2, calls - 1))
                    seconds[calls] += time.perf_counter() - begin
            for calls in (1, 4):
                report[f"calls_{calls}"] = await _summarize(
                    service, samples[calls], seconds[calls], seen
                )
        else:
            for width in (1, 5, 20):
                batch: list[Sample] = []
                begin = time.perf_counter()
                for i in range(waves):
                    batch.extend(
                        await asyncio.gather(*(_ask(service, i * width + j) for j in range(width)))
                    )
                report[f"width_{width}"] = await _summarize(
                    service, batch, time.perf_counter() - begin, seen
                )
        return report


async def benchmark(
    waves: int = 4, dsn: str = "", local_url: str = "", model: str = "", pairs: int = 12
) -> dict[str, Any]:
    if not (1 <= waves <= 10 and 1 <= pairs <= 16) or bool(local_url) != bool(model):
        raise ValueError("Use 1–10 waves, 1–16 pairs, and specify both local URL and model")
    workloads = {}
    before = await _postgres_connections(dsn) if dsn else None
    with TemporaryDirectory() as tmp:
        for backend, uri in {"sqlite": "", **({"postgres": dsn} if dsn else {})}.items():
            settings = Settings(state=f"{tmp}/{backend}.db", dsn=uri)
            workloads[backend] = await _load(settings, waves)
        if local_url:
            settings = Settings(
                state=f"{tmp}/model.db", dsn=dsn, mode="local", model=model, base_url=local_url
            )
            workloads["local"] = await _load(settings, waves, pairs)
    remaining = await asyncio.to_thread(_remaining_files, tmp)
    after = await _postgres_connections(dsn, before) if dsn else None
    cleaned_up = remaining == 0 and (after is None or (before is not None and after <= before))
    ok = all(
        cell["samples"] == cell["verified"]
        and not cell["cross_scope_reads"]
        and not cell["duplicate_result_ids"]
        for block in workloads.values()
        for cell in block.values()
        if isinstance(cell, dict)
    )
    return {
        "python": platform.python_version(),
        "arch": platform.machine(),
        "waves": waves,
        "model": model or None,
        "pairs": pairs if local_url else 0,
        "resources": {
            "peak_rss_kib": _peak_rss_kib(),
            "postgres_connections_before": before,
            "postgres_connections_after": after,
            "temporary_files_remaining": remaining,
        },
        "passed": ok and cleaned_up,
        "profiles": workloads,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--waves", type=int, default=4)
    cli.add_argument(
        "--postgres", action="store_true", help="Also measure the disposable NAMINSIGHT_TEST_DSN"
    )
    cli.add_argument("--local-url", default="")
    cli.add_argument("--model", default="")
    cli.add_argument("--pairs", type=int, default=12)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    dsn = os.getenv("NAMINSIGHT_TEST_DSN", "") if args.postgres else ""
    if args.postgres and not dsn:
        cli.error("Run with scripts/postgres_test.sh to supply a disposable NAMINSIGHT_TEST_DSN")
    try:
        report = asyncio.run(benchmark(args.waves, dsn, args.local_url, args.model, args.pairs))
    except (ValueError, DataError) as exc:
        cli.error(str(exc))
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")
    if not report["passed"]:
        raise SystemExit("One or more result, isolation or cleanup checks failed")


if __name__ == "__main__":
    main()
