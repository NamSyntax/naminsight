"""Read-only execution of catalog-compiled actions. No user SQL entry point."""

import asyncio
import json
import sqlite3
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Literal, Protocol

import asyncpg

from naminsight.domain import Cell, DataError, Query

MAX_ROWS = 500
MAX_BYTES = 256 * 1024
POOL_SIZE = 5
ACQUIRE_SECONDS = 2
STATEMENT_SECONDS = 5

type Required = dict[str, dict[str, str]]
type Rows = list[dict[str, Cell]]


class Database(Protocol):
    @property
    def dialect(self) -> Literal["postgres", "sqlite"]: ...
    async def check_schema(self, required: Required) -> set[str]: ...
    async def fetch(self, query: Query) -> Rows: ...
    async def close(self) -> None: ...


def _missing(required: Required, actual: dict[tuple[str, str], str]) -> set[str]:
    return {
        f"{table}.{column}"
        for table, columns in required.items()
        for column, expected in columns.items()
        if actual.get((table, column)) != expected
    }


def _check_statement(query: Query) -> None:
    # The compiler checks the full AST and catalog. Enforce its single-statement
    # format here too. Parameters are always bound separately.
    if not query.sql.startswith("SELECT ") or ";" in query.sql:
        raise DataError("invalid_query")


class _Result:
    """Fail the whole action on overflow. A partial aggregate could be misleading."""

    def __init__(self) -> None:
        self.rows: Rows = []
        self.size = 2  # JSON array brackets

    def add(self, record: Mapping[str, Cell]) -> None:
        if len(self.rows) >= MAX_ROWS:
            raise DataError("result_limit")
        row = dict(record)
        encoded = json.dumps(row, ensure_ascii=False, default=str, separators=(",", ":"))
        self.size += len(encoded.encode()) + bool(self.rows)
        if self.size > MAX_BYTES:
            raise DataError("result_limit")
        self.rows.append(row)


@contextmanager
def _driver_errors() -> Iterator[None]:
    """Only expose stable codes. Async task cancellation must propagate."""
    try:
        yield
    except (TimeoutError, asyncpg.QueryCanceledError, asyncpg.LockNotAvailableError):
        raise DataError("database_timeout") from None
    except (
        OSError,
        asyncpg.PostgresConnectionError,
        asyncpg.CannotConnectNowError,
        asyncpg.TooManyConnectionsError,
    ):
        raise DataError("database_unavailable", retryable=True) from None
    except (asyncpg.PostgresError, asyncpg.InterfaceError, ValueError, sqlite3.Error):
        raise DataError("database_error") from None


async def _check_reader(conn: asyncpg.Connection) -> None:
    privileged = await conn.fetchval(
        """SELECT rolsuper OR rolcreaterole OR rolcreatedb OR rolreplication OR rolbypassrls
             FROM pg_catalog.pg_roles WHERE rolname = current_user"""
    )
    if privileged is not False:
        raise DataError("database_role")


class _Postgres:
    dialect: Literal["postgres"] = "postgres"

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def check_schema(self, required: Required) -> set[str]:
        # Match accessible view columns and their physical types, never sample data.
        sql = """
            SELECT c.table_name, c.column_name, c.udt_name
              FROM information_schema.columns AS c
              JOIN information_schema.views AS v USING (table_schema, table_name)
             WHERE c.table_schema = 'analytics' AND c.udt_schema = 'pg_catalog'
               AND c.table_name = ANY($1::text[])
               AND has_column_privilege(format('%I.%I', c.table_schema, c.table_name),
                                        c.column_name, 'SELECT')
        """
        with _driver_errors():
            async with self._pool.acquire(timeout=ACQUIRE_SECONDS) as conn:
                columns = await conn.fetch(sql, list(required))
        return _missing(required, {(t, c): kind for t, c, kind in columns})

    async def fetch(self, query: Query) -> Rows:
        _check_statement(query)
        result = _Result()
        with _driver_errors():
            # The absolute deadline also bounds multiple cursor fetches. Scope the
            # transaction to the actual read, never to the wait for approval.
            async with (
                asyncio.timeout(ACQUIRE_SECONDS + STATEMENT_SECONDS + 1),
                self._pool.acquire(timeout=ACQUIRE_SECONDS) as conn,
                conn.transaction(readonly=True),
            ):
                async for row in conn.cursor(query.sql, *query.params, prefetch=32):
                    result.add(row)
        return result.rows

    async def close(self) -> None:
        with _driver_errors():
            async with asyncio.timeout(STATEMENT_SECONDS):
                await self._pool.close()


# Tiny, deterministic embedded fixture. The PostgreSQL integration suite compares
# every cell against the versioned seed in db/seeds, including dates and booleans.
_DEMO = """
    ATTACH DATABASE ':memory:' AS analytics;
    CREATE TABLE analytics.customers (id INT4 PRIMARY KEY, tier TEXT NOT NULL);
    CREATE TABLE analytics.orders (
        id INT4 PRIMARY KEY, customer_id INT4 NOT NULL, amount INT4 NOT NULL,
        status TEXT NOT NULL, order_date DATE NOT NULL
    );
    CREATE TABLE analytics.support_tickets (
        id INT4 PRIMARY KEY, customer_id INT4 NOT NULL, resolved BOOL NOT NULL
    );
    INSERT INTO analytics.customers VALUES (1, 'Gold'), (2, 'Gold');
    INSERT INTO analytics.orders VALUES
        (1, 1, 100, 'Completed', '2025-01-10'),
        (2, 1, 200, 'Completed', '2025-02-10'),
        (3, 2, 500, 'Completed', '2025-02-20'),
        (4, 1, 400, 'Cancelled', '2025-01-15');
    INSERT INTO analytics.support_tickets VALUES
        (1, 1, false), (2, 1, false), (3, 1, false), (4, 2, true);
    PRAGMA query_only = ON;
"""


class _Demo:
    dialect: Literal["sqlite"] = "sqlite"

    def __init__(self) -> None:
        self._conn = sqlite3.connect(":memory:")
        self._conn.executescript(_DEMO)
        self._conn.row_factory = sqlite3.Row

    async def check_schema(self, required: Required) -> set[str]:
        with _driver_errors():
            actual = {
                (table, column["name"]): column["type"].lower()
                for table in required
                for column in self._conn.execute(
                    "SELECT name, type FROM pragma_table_info(?, 'analytics')", (table,)
                )
            }
        return _missing(required, actual)

    async def fetch(self, query: Query) -> Rows:
        _check_statement(query)
        result = _Result()
        deadline = time.monotonic() + STATEMENT_SECONDS
        # Bind by name, not occurrence order. Reconciliation can reuse $1.
        params = {str(i): p for i, p in enumerate(query.params, 1)}
        with _driver_errors():
            self._conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
            try:
                for row in self._conn.execute(query.sql, params):
                    result.add(row)
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode == sqlite3.SQLITE_INTERRUPT:
                    raise DataError("database_timeout") from None
                raise
            finally:
                self._conn.set_progress_handler(None, 0)
        return result.rows

    async def close(self) -> None:
        self._conn.close()


async def open_database(dsn: str | None = None) -> Database:
    """An explicit DSN selects PostgreSQL. Never fall back on configuration errors."""
    if dsn is None:
        return _Demo()
    if not dsn.startswith(("postgresql://", "postgres://")):
        raise DataError("database_error")
    with _driver_errors():
        pool = await asyncpg.create_pool(
            dsn,
            min_size=1,
            max_size=POOL_SIZE,
            timeout=ACQUIRE_SECONDS,
            command_timeout=STATEMENT_SECONDS,
            init=_check_reader,
            server_settings={
                "application_name": "naminsight",
                "default_transaction_read_only": "on",
                "statement_timeout": f"{STATEMENT_SECONDS}s",
                "lock_timeout": "1s",
                "idle_in_transaction_session_timeout": "10s",
                "search_path": "pg_catalog, analytics",
                "timezone": "UTC",
                "datestyle": "ISO, YMD",
            },
        )
    return _Postgres(pool)
