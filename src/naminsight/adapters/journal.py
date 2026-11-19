"""Local, expiring run journal. Compare-and-swap prevents two clients executing a step."""

import asyncio
import time
from pathlib import Path

import aiosqlite

from naminsight.application.runs import Run, Scope
from naminsight.domain import DataError


def _prepare_file(path: str) -> None:
    if path != ":memory:":
        target = Path(path)
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        target.touch(mode=0o600, exist_ok=True)
        target.chmod(0o600)


async def connect(path: str) -> aiosqlite.Connection:
    await asyncio.to_thread(_prepare_file, path)
    db = await aiosqlite.connect(path, isolation_level=None)
    try:
        await db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA busy_timeout=5000;
            PRAGMA secure_delete=ON;
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, actor TEXT, thread TEXT, expires REAL, body TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS owner ON runs(actor,thread);
            CREATE INDEX IF NOT EXISTS ttl ON runs(expires);
        """)
        return db
    except BaseException:
        await db.close()
        raise


class Journal:
    def __init__(self, db: aiosqlite.Connection):
        self.db = db

    async def add(self, run: Run) -> None:
        await self.db.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
            (run.run_id, run.scope.actor, run.scope.thread, run.keep_until, run.dump()),
        )

    async def replace(self, previous: Run, new: Run) -> bool:
        rows = await self.db.execute_fetchall(
            "UPDATE runs SET body=? WHERE id=? AND actor=? AND thread=? AND body=? RETURNING id",
            (
                new.dump(),
                previous.run_id,
                previous.scope.actor,
                previous.scope.thread,
                previous.dump(),
            ),
        )
        return bool(rows)

    async def get(self, scope: Scope, run_id: str) -> Run:
        rows = await self.db.execute_fetchall(
            "SELECT body FROM runs WHERE id=? AND actor=? AND thread=? AND expires>?",
            (run_id, scope.actor, scope.thread, time.time()),
        )
        if not rows:
            raise DataError("not_found")
        return Run.load(next(iter(rows))[0])

    async def recent(self, scope: Scope, limit: int = 10) -> list[Run]:
        rows = await self.db.execute_fetchall(
            """SELECT body FROM runs WHERE actor=? AND thread=? AND expires>?
               ORDER BY rowid DESC LIMIT ?""",
            (scope.actor, scope.thread, time.time(), limit),
        )
        return [Run.load(row[0]) for row in rows]

    async def purge(self) -> list[str]:
        rows = await self.db.execute_fetchall(
            "DELETE FROM runs WHERE expires<=? RETURNING id", (time.time(),)
        )
        return [row[0] for row in rows]
