"""Orchestrate one bounded analytical action without giving the model execution rights."""

import asyncio
import hashlib
import time
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from naminsight.access import AccessPolicy
from naminsight.adapters.database import Database, open_database
from naminsight.adapters.journal import Journal, connect
from naminsight.analytics import Catalog, compile_query, load_catalog, verify
from naminsight.application.runs import Action, Evidence, Run, Scope, Status, new_id
from naminsight.config import Settings
from naminsight.domain import DataError, Intent, Plan
from naminsight.orchestration.graph import Gate, build
from naminsight.planning import Planner

type Decision = Literal["approve", "reject", "cancel", "expire"]
POLICY_VERSION = "aggregate-v1"


def _elapsed(start: float) -> float:
    return round(1000 * (time.perf_counter() - start), 3)


def _config(run_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": run_id}, "recursion_limit": 6}


def _outcome(error: DataError) -> Status:
    if error.code in {"empty_population", "missing_schema", "invalid_intent"}:
        return "insufficient_data"
    return "failed"


class Service:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        catalog: Catalog,
        missing: set[str],
        planner: Planner,
        journal: Journal,
        saver: AsyncSqliteSaver,
        access: AccessPolicy | None = None,
    ):
        self.access = access
        self.settings = settings
        self.db = db
        self.catalog = catalog
        self.missing = missing
        self.planner = planner
        self.journal = journal
        self.saver = saver
        self.graph = build(saver, self._execute)
        self._semaphore = asyncio.Semaphore(settings.concurrency)
        self._busy: set[Scope] = set()
        self._last_purge = 0.0
        # Timeout and cancellation unwind the graph before its final journal update.
        self._inflight: dict[str, tuple[float, int]] = {}
        # Invalidate pending reviews and cached snapshots if the data source or policy changes.
        namespace = "|".join(
            (
                POLICY_VERSION,
                settings.dsn,
                settings.mode,
                settings.model,
                settings.base_url,
                settings.model_ca_file,
                settings.timezone,
                catalog.model_dump_json(),
            )
        )
        if self.access:
            namespace += "|" + self.access.version
        self.policy = hashlib.sha256(namespace.encode()).hexdigest()

    def _authorize(self, scope: Scope, intent: Intent | None = None) -> None:
        if not self.access:
            return
        if intent is None:
            self.access.role(scope.actor)
        elif not self.access.permits(scope.actor, intent):
            raise DataError("role_restricted")

    def can_export(self, scope: Scope, run: Run) -> bool:
        """CSV is a separate permission from displaying a verified aggregate."""
        return (
            run.scope == scope
            and bool(run.evidence)
            and run.keep_until > time.time()
            and self._current(run).status == "succeeded"
            and (not self.access or self.access.role(scope.actor) == "analyst")
        )

    async def purge(self) -> None:
        self._last_purge = time.monotonic()
        for run_id in await self.journal.purge():
            await self.saver.adelete_thread(run_id)

    @asynccontextmanager
    async def _limit(self, scope: Scope) -> AsyncIterator[float]:
        width = self.settings.concurrency
        if (
            scope in self._busy
            or len(self._busy) >= width * 3
            or sum(s.actor == scope.actor for s in self._busy) >= width * 2
        ):
            raise DataError("busy")
        self._busy.add(scope)
        started = time.perf_counter()
        try:
            if time.monotonic() - self._last_purge > 60:
                await self.purge()
            try:
                await asyncio.wait_for(self._semaphore.acquire(), timeout=3)
            except TimeoutError:
                raise DataError("busy") from None
            try:
                yield _elapsed(started)
            finally:
                self._semaphore.release()
        finally:
            self._busy.discard(scope)

    def _current(self, run: Run) -> Run:
        self._authorize(run.scope, run.plan.intent)
        if run.policy != self.policy:
            raise DataError("policy_changed")
        now = time.time()
        if run.status == "pending" and run.action and now >= run.action.expires_at:
            return run.model_copy(update={"status": "expired"})
        if (
            run.status == "running"
            and now - (run.decision_at or 0) > self.settings.processing_seconds + 2
        ):
            return run.model_copy(update={"status": "unknown"})
        return run

    async def get(self, scope: Scope, run_id: str) -> Run:
        self._authorize(scope)
        return self._current(await self.journal.get(scope, run_id))

    async def history(self, scope: Scope, limit: int = 10) -> list[Run]:
        self._authorize(scope)
        recent = await self.journal.recent(scope, min(max(limit, 1), 50))
        return [self._current(run) for run in recent if run.policy == self.policy]

    async def ask(self, scope: Scope, question: str) -> Run:
        """Create a new run. Only typed context from the last turn may be inherited."""
        async with self._limit(scope) as queued:
            started = time.perf_counter()
            previous = next(iter(await self.history(scope, 1)), None)
            if previous and previous.status in ("pending", "running"):
                raise DataError("pending_review")
            if previous and previous.status not in ("succeeded", "clarify"):
                previous = None
            today = datetime.now(ZoneInfo(self.settings.timezone)).date()
            now = time.time()
            run_id = new_id()
            keep_until = now + self.settings.retention_seconds
            plan = Plan(action="clarify")
            action = None
            evidence = None
            status: Status
            reason = ""
            try:
                async with asyncio.timeout(self.settings.processing_seconds):
                    plan = await self.planner.plan(
                        question, previous.plan.intent if previous else None, today
                    )
                    if (
                        plan.intent
                        and self.access
                        and not self.access.permits(scope.actor, plan.intent)
                    ):
                        plan = plan.model_copy(
                            update={"action": "deny", "reason": "role_restricted", "intent": None}
                        )
                    reason = plan.reason
                    if plan.action == "analyze":
                        if not plan.intent:
                            raise DataError("invalid_intent")
                        query = compile_query(
                            self.catalog, plan.intent, self.db.dialect, self.missing
                        )
                        action = Action(
                            scope=scope,
                            run_id=run_id,
                            plan=plan,
                            query=query,
                            catalog=self.catalog.version,
                            source=self.db.dialect,
                            policy=self.policy,
                            expires_at=time.time() + self.settings.approval_seconds,
                        )
                        gate = Gate(
                            actor=scope.actor,
                            thread=scope.thread,
                            run_id=run_id,
                            fingerprint=action.fingerprint,
                            approved=False,
                        )
                        paused = await self.graph.ainvoke(gate, _config(run_id))
                        if not paused.get("__interrupt__"):
                            raise DataError("approval_unavailable")
                        status = "pending"
                    elif plan.action == "redraw":
                        if not previous or not previous.evidence or not plan.intent:
                            raise DataError("invalid_intent")
                        before = previous.plan.intent
                        if (
                            not before
                            or not (before.group_by or before.compare)
                            or (
                                before.model_copy(update={"chart": plan.intent.chart})
                                != plan.intent
                            )
                        ):
                            raise DataError("invalid_intent")
                        evidence = previous.evidence
                        keep_until = previous.keep_until
                        status = "succeeded"
                    else:
                        status = plan.action
            except DataError as exc:
                status, reason = _outcome(exc), exc.code
            except ValueError:
                action, evidence = None, None
                status, reason = "failed", "model_invalid"
            except TimeoutError:
                action, evidence = None, None
                status, reason = "failed", "deadline"
            run = Run(
                scope=scope,
                run_id=run_id,
                created_at=now,
                keep_until=keep_until,
                catalog=self.catalog.version,
                source=self.db.dialect,
                policy=self.policy,
                status=status,
                reason=reason,
                action=action,
                plan=plan,
                evidence=evidence,
                timings={"queue_ms": queued, "planning_ms": _elapsed(started)},
            )
            await self.journal.add(run)
            return run

    async def decide(self, scope: Scope, run_id: str, fingerprint: str, decision: Decision) -> Run:
        """Claim a snapshot exactly once, then resume only its matching checkpoint."""
        self._authorize(scope)
        if decision not in ("approve", "reject", "expire", "cancel"):
            raise DataError("invalid_decision")
        async with self._limit(scope) as queued:
            pending = await self.journal.get(scope, run_id)
            action = pending.action
            if not action or fingerprint != action.fingerprint or action.scope != scope:
                raise DataError("approval_mismatch")
            current = self._current(pending)
            if pending.status != "pending":
                return current
            now = time.time()
            state: Status = "running"
            if current.status == "expired" or decision == "expire":
                state = "expired"
            elif decision != "approve":
                state = "cancelled" if decision == "cancel" else "rejected"

            timings = {
                **pending.timings,
                "resume_queue_ms": queued,
                "review_ms": round(
                    (now - action.expires_at + self.settings.approval_seconds) * 1000, 3
                ),
            }
            claimed = pending.model_copy(
                update={
                    "status": state,
                    "decision_at": now,
                    "timings": timings,
                }
            )
            if not await self.journal.replace(pending, claimed):
                return await self.get(scope, run_id)

            budget = self.settings.processing_seconds - pending.processing_ms / 1000
            try:
                async with asyncio.timeout(max(0, budget)):
                    await self.graph.ainvoke(
                        Command(
                            resume={"approved": state == "running", "fingerprint": fingerprint}
                        ),
                        _config(run_id),
                    )
            except asyncio.CancelledError:
                await self._stop(claimed, "cancelled", "cancelled")
                raise
            except TimeoutError:
                await self._stop(claimed, "failed", "deadline")
            except Exception:
                # Fail closed. Never expose an exception carrying SQL, rows, prompts or DSNs.
                await self._stop(claimed, "failed", "workflow_error")
            finally:
                self._inflight.pop(run_id, None)
                await self.saver.adelete_thread(run_id)
            final = await self.get(scope, run_id)
            if final.status == "running":
                await self._stop(claimed, "unknown", "unconfirmed")
                return await self.get(scope, run_id)
            return final

    async def _stop(self, run: Run, status: Status, code: str) -> None:
        if run.status == "running":
            progress = self._inflight.get(run.run_id)
            updates: dict = {"status": status, "reason": code}
            if progress:
                start, attempts = progress
                updates.update(
                    attempts=attempts, timings={**run.timings, "execution_ms": _elapsed(start)}
                )
            await self.journal.replace(run, run.model_copy(update=updates))

    def _check(self, run: Run, action: Action, intent: Intent, fingerprint: str) -> None:
        self._authorize(run.scope, intent)
        expected = compile_query(self.catalog, intent, self.db.dialect, self.missing)
        if (
            run.status != "running"
            or action.fingerprint != fingerprint
            or action.scope != run.scope
            or action.run_id != run.run_id
            or action.policy != self.policy
            or action.query != expected
            or action.plan != run.plan
            or action.source != self.db.dialect
            or action.catalog != self.catalog.version
        ):
            raise DataError("approval_mismatch")
        if time.time() >= action.expires_at:
            raise DataError("expired")

    async def _execute(self, gate: Gate) -> dict:
        """A transient read can repeat once. No model or editing after the review."""
        start = time.perf_counter()
        scope = Scope(actor=gate["actor"], thread=gate["thread"])
        run = await self.journal.get(scope, gate["run_id"])
        action, intent = run.action, run.plan.intent
        if not gate["approved"] or not action or not intent:
            raise DataError("approval_mismatch")
        timings = dict(run.timings)
        attempts = 0
        try:
            while True:
                self._check(run, action, intent, gate["fingerprint"])
                attempts += 1
                self._inflight[run.run_id] = (start, attempts)
                try:
                    rows = await self.db.fetch(action.query)
                    break
                except DataError as exc:
                    if not exc.retryable or attempts >= min(2, action.max_attempts):
                        raise
                    await asyncio.sleep(0.05)
            timings["db_ms"] = _elapsed(start)
            read_at = time.time()
            result = verify(intent, rows)
            evidence = Evidence(
                result_id=new_id(),
                source_run=run.run_id,
                query=action.query,
                read_at=read_at,
                result=result,
            )
            timings["verify_ms"] = round(_elapsed(start) - timings["db_ms"], 3)
            finished = run.model_copy(update={"status": "succeeded", "evidence": evidence})
        except DataError as exc:
            status = "expired" if exc.code == "expired" else _outcome(exc)
            finished = run.model_copy(update={"status": status, "reason": exc.code})
        timings["execution_ms"] = _elapsed(start)
        finished = finished.model_copy(update={"attempts": attempts, "timings": timings})
        if not await self.journal.replace(run, finished):
            raise DataError("unconfirmed")
        return {"approved": False}


@asynccontextmanager
async def open_service(
    settings: Settings | None = None, *, access: AccessPolicy | None = None
) -> AsyncIterator[Service]:
    cfg = settings or Settings.from_env()
    async with AsyncExitStack() as stack:
        planner = Planner(cfg.mode, cfg.base_url, cfg.model, cfg.api_key, ca_file=cfg.model_ca_file)
        stack.push_async_callback(planner.close)
        db = await open_database(cfg.dsn or None)
        stack.push_async_callback(db.close)
        catalog = load_catalog()
        missing = await db.check_schema(catalog.required)
        connection = await connect(cfg.state)
        stack.push_async_callback(connection.close)
        service = Service(
            cfg,
            db,
            catalog,
            missing,
            planner,
            Journal(connection),
            AsyncSqliteSaver(connection),
            access,
        )
        await service.purge()
        yield service
