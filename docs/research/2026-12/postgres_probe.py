"""Reproduce the c4805cd SQL observations on Linux with local rootless Podman."""

import asyncio
import json
import math
import os
import random
import secrets
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import asyncpg
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.tools.sql_engine import SQLEngine, SQLOutput

IMAGE = "docker.io/library/postgres@sha256:5431b29c59f807043386076eca4cada025b77cf0a4210578a98ec39f833ad9d9"
READER = "postgresql://naminsight_reader@/naminsight"


@contextmanager
def temporary_server():
    with TemporaryDirectory() as base:
        sock = Path(base, "pg")
        sock.mkdir()
        cid = subprocess.check_output(
            [
                "podman",
                "run",
                "-d",
                "--rm",
                "--network=none",
                "--memory=384m",
                "--tmpfs",
                "/var/lib/postgresql/data:rw,size=256m",
                "-v",
                f"{sock}:/var/run/postgresql:Z",
                "-e",
                "POSTGRES_USER=user",
                "-e",
                "POSTGRES_DB=naminsight",
                "-e",
                "POSTGRES_PASSWORD=" + secrets.token_urlsafe(24),
                IMAGE,
                "-c",
                "listen_addresses=",
            ],
            text=True,
        ).strip()
        try:
            for _ in range(120):
                logs = subprocess.check_output(
                    ["podman", "logs", cid], stderr=subprocess.STDOUT
                )
                after_init = logs.partition(b"PostgreSQL init process complete")[2]
                if b"ready to accept connections" in after_init:
                    break
                time.sleep(0.25)
            else:
                raise TimeoutError("Temporary PostgreSQL did not start")
            # All connections go to the private Unix socket, independent of local PG settings.
            with patch.dict(
                os.environ, {"PGHOST": str(sock), "PGPORT": "5432"}, clear=True
            ):
                yield
        finally:
            subprocess.run(
                ["podman", "stop", "-t", "3", cid],
                check=True,
                stdout=subprocess.DEVNULL,
            )


async def pooled(engine, pool, query, use_frame):
    engine.validate_query(query)
    rows = [dict(record) for record in await pool.fetch(query)]
    if use_frame:
        data = pd.DataFrame(rows).to_json(orient="records")
    else:
        # Comparison valid only for the int and string projection below.
        data = json.dumps(rows, separators=(",", ":"))
    return SQLOutput(success=True, data=data).model_dump_json()


async def measure(engine, pool, n_rows):
    query = f"SELECT i AS id, i * 10 AS cents, 'Gold' AS tier FROM generate_series(1,{n_rows}) AS g(i)"
    variants = {
        "current": lambda: engine.run(query=query),
        "pool_pandas": lambda: pooled(engine, pool, query, True),
        "pool_json": lambda: pooled(engine, pool, query, False),
    }
    samples = {name: [] for name in variants}
    rng = random.Random(42)
    reference = await variants["current"]()
    assert json.loads(reference)["success"]
    names = list(variants)
    for i in range(105):
        rng.shuffle(names)
        for name in names:
            start = time.perf_counter_ns()
            result = await variants[name]()
            elapsed_ms = (time.perf_counter_ns() - start) / 1e6
            assert result == reference, name
            if i >= 5:
                samples[name].append(elapsed_ms)
    return {
        "bytes": len(reference.encode()),
        "p50_p95_ms": {
            key: [
                round(statistics.median(xs), 3),
                round(sorted(xs)[math.ceil(0.95 * len(xs)) - 1], 3),
            ]
            for key, xs in samples.items()
        },
    }


async def main():
    engine = SQLEngine(READER)
    admin = await asyncpg.connect(user="user", database="naminsight")
    try:
        report = {
            "postgres": await admin.fetchval("SHOW server_version"),
            "initial_public_tables": await admin.fetchval(
                "SELECT COUNT(*) FROM pg_tables WHERE schemaname='public'"
            ),
            "initial_reader": await admin.fetchval(
                "SELECT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='naminsight_reader')"
            ),
            "first_query": (
                await engine.execute("SELECT COUNT(*) FROM customers")
            ).model_dump(),
        }
        await admin.execute("""
            CREATE ROLE naminsight_reader LOGIN;
            CREATE TABLE customers (id int PRIMARY KEY, tier text);
            CREATE TABLE orders (id int PRIMARY KEY, customer_id int, amount int, status text);
            CREATE TABLE support_tickets (id int PRIMARY KEY, customer_id int, resolved boolean);
            INSERT INTO customers VALUES (1,'Gold'), (2,'Gold');
            INSERT INTO orders VALUES (1,1,100,'Completed'), (2,1,200,'Completed'),
                                      (3,2,500,'Completed'), (4,1,400,'Cancelled');
            INSERT INTO support_tickets VALUES (1,1,false),(2,1,false),(3,1,false),(4,2,true);
            GRANT SELECT ON customers, orders, support_tickets TO naminsight_reader;
        """)
    finally:
        await admin.close()
    for name, query in {
        "join": """SELECT SUM(o.amount) AS amount FROM orders o
            JOIN support_tickets t ON t.customer_id=o.customer_id
            WHERE o.status='Completed' AND NOT t.resolved""",
        "exists": """SELECT SUM(o.amount) AS amount FROM orders o
            WHERE o.status='Completed' AND EXISTS (SELECT 1 FROM support_tickets t
            WHERE t.customer_id=o.customer_id AND NOT t.resolved)""",
    }.items():
        out = await engine.execute(query)
        assert out.success
        report[name] = json.loads(out.data)
    async with asyncpg.create_pool(READER, min_size=1, max_size=1) as pool:
        for n_rows in (1, 1000, 10000):
            report[str(n_rows)] = await measure(engine, pool, n_rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    with temporary_server():
        asyncio.run(main())
