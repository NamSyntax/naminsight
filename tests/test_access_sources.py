"""Provision a second reader and database only inside a disposable browser test cluster."""

import asyncio
import os
import re
from pathlib import Path

import asyncpg


async def provision(folder: Path) -> None:
    dsn = os.environ["NAMINSIGHT_TEST_ADMIN_DSN"]
    if not re.fullmatch(
        r"postgresql://postgres@/naminsight_demo\?host=/tmp/naminsight-pg\.[a-zA-Z0-9]{10}/socket",
        dsn,
    ):
        raise SystemExit("Use scripts/postgres_test.sh")
    first = await asyncpg.connect(dsn)
    try:
        if not await first.fetchval(
            "SELECT current_database()='naminsight_demo' AND inet_server_addr() IS NULL"
        ):
            raise SystemExit("Expected a disposable socket")
        await first.execute("CREATE ROLE ni_counter LOGIN")
        await first.execute("CREATE DATABASE ni_counts")
    finally:
        await first.close()
    second = await asyncpg.connect(dsn.replace("/naminsight_demo?", "/ni_counts?"))
    try:
        # A distinctive count for the viewer and no private ticket/customer records.
        await second.execute("""
            CREATE SCHEMA analytics;
            CREATE VIEW analytics.customers AS SELECT 1 AS id,'Gold'::text AS tier WHERE false;
            CREATE VIEW analytics.support_tickets AS SELECT 1 AS id,1 AS customer_id,false AS resolved WHERE false;
            CREATE VIEW analytics.orders AS
              SELECT i AS id, 1 AS customer_id,0 AS amount,
                     CASE WHEN i=1 THEN 'Cancelled' ELSE 'Completed' END AS status,
                     '2025-02-15'::date AS order_date
              FROM generate_series(1,10) AS i;
            GRANT USAGE ON SCHEMA analytics TO ni_counter;
            GRANT SELECT ON ALL TABLES IN SCHEMA analytics TO ni_counter;
        """)
    finally:
        await second.close()
    for account, user, database in (
        ("analyst", "naminsight_reader", "naminsight_demo"),
        ("viewer", "ni_counter", "ni_counts"),
    ):
        source = folder / (account + "@example.test.dsn")
        source.write_text(dsn.replace("postgres@/naminsight_demo?", user + "@/" + database + "?"))
        source.chmod(0o600)


if __name__ == "__main__":
    asyncio.run(provision(Path.cwd()))
