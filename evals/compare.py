"""Isolated scalar experiment. No connection string, real data, web UI or cloud mode."""

import argparse
import asyncio
import json
import sqlite3
from contextlib import closing
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import httpx
from sqlglot import exp, parse
from sqlglot.errors import SqlglotError

from evals.validate import SUITE
from naminsight.adapters.database import _DEMO
from naminsight.analytics import compile_query, load_catalog, verify
from naminsight.analytics.catalog import MEASURES
from naminsight.domain import DataError, Intent
from naminsight.planning import Planner
from naminsight.planning.provider import _endpoint

INSTRUCTION = """Return only one SQLite SELECT computing the requested single number.
Use these tables in the analytics schema only:
analytics.customers(id, tier), analytics.orders(id, customer_id, amount, status, order_date),
analytics.support_tickets(id, customer_id, resolved). tier is Gold, Silver or Platinum.
Status is Completed, Pending or Cancelled. The date is YYYY-MM-DD. resolved is 0 or 1.
Count each order once even for multiple tickets. A buyer has a qualifying order.
Resolution rate is a percentage. Include all statuses unless the question specifies one.
No markdown or prose."""


def authorize(op, subject, field, schema, trigger):
    if op == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if (
        op == sqlite3.SQLITE_READ
        and schema == "analytics"
        and subject in {"orders", "customers", "support_tickets"}
    ):
        return sqlite3.SQLITE_OK
    if op == sqlite3.SQLITE_FUNCTION and field in {
        "count",
        "sum",
        "avg",
        "coalesce",
        "nullif",
        "round",
        "date",
        "substr",
        "strftime",
        "like",
        "substring",
        "ifnull",
    }:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def synthetic_scalar(text: str) -> Decimal:
    # Always a new query-only, in-memory synthetic fixture. SQLite enforces the
    # authorizer independently of the parser. No raw result is printed or stored.
    if len(text) > 2048 or not text.strip().lower().startswith("select"):
        raise ValueError
    trees = parse(text, read="sqlite")
    tree = trees[0]
    if len(trees) != 1 or not isinstance(tree, exp.Select) or len(tree.expressions) != 1:
        raise ValueError
    if not tree.expressions[0].find(exp.AggFunc) or tree.find(exp.Group):
        raise ValueError
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(_DEMO)
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 4096)
        db.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 32)
        db.set_authorizer(authorize)
        db.set_progress_handler(lambda: 1, 50000)
        values = db.execute(text).fetchmany(2)
    if len(values) != 1 or not isinstance(values[0][0], int | float):
        raise ValueError
    return Decimal(str(values[0][0])).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)


async def direct(client, url, model, question):
    request = {
        "model": model,
        "temperature": 0,
        "max_tokens": 128,
        "messages": [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": question},
        ],
    }
    async with asyncio.timeout(25), client.stream("POST", url, json=request) as response:
        response.raise_for_status()
        raw = bytearray()
        async for chunk in response.aiter_bytes():
            raw.extend(chunk)
            if len(raw) > 65536:
                raise ValueError
    data = json.loads(raw)
    text = data["choices"][0]["message"]["content"].strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2][:-3].strip()
    return text, data["usage"]["total_tokens"]


def read_unchecked(intent: Intent, row: dict) -> Decimal:
    measure = MEASURES[intent.metric]
    value = Decimal(row[measure.numerator])
    if measure.denominator:
        value /= row[measure.denominator]
    return (value * (100 if measure.unit == "percent" else 1)).quantize(
        Decimal(".01"), rounding=ROUND_HALF_UP
    )


async def compare(base, model, cases):
    url = _endpoint("local", base)
    catalog = load_catalog()
    planner = Planner("local", base, model)
    report = {"model": model, "fixture": "sqlite-demo", "cases_per_language": len(cases)}
    try:
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript(_DEMO)
            db.row_factory = sqlite3.Row
            async with httpx.AsyncClient(trust_env=False, timeout=25) as client:
                for lang in ("vi", "en"):
                    scores = {
                        "direct": 0,
                        "compiled": 0,
                        "verified": 0,
                        "corruptions_rejected": 0,
                        "direct_tokens": 0,
                        "catalog_tokens": 0,
                        "catalog_calls": 0,
                    }
                    misses = {}
                    for item in cases:
                        key = item["id"]
                        question = item[lang]
                        expected = Decimal(str(item["expect"]["value"]))
                        try:
                            text, tokens = await direct(client, url, model, question)
                            scores["direct_tokens"] += tokens
                            if synthetic_scalar(text) == expected:
                                scores["direct"] += 1
                            else:
                                misses[key] = "scalar_mismatch"
                        except (
                            ValueError,
                            KeyError,
                            IndexError,
                            TypeError,
                            sqlite3.Error,
                            SqlglotError,
                            ArithmeticError,
                            TimeoutError,
                            httpx.HTTPError,
                            RecursionError,
                        ):
                            misses[key] = "invalid_or_rejected"
                        plan = await planner.plan(question)
                        scores["catalog_tokens"] += plan.tokens_in + plan.tokens_out
                        scores["catalog_calls"] += plan.model_calls
                        if plan.action != "analyze" or not plan.intent:
                            continue
                        query = compile_query(catalog, plan.intent, "sqlite", set())
                        params = {str(i): v for i, v in enumerate(query.params, 1)}
                        rows = [dict(row) for row in db.execute(query.sql, params)]
                        if len(rows) != 1:
                            continue
                        scores["compiled"] += int(read_unchecked(plan.intent, rows[0]) == expected)
                        checked = verify(plan.intent, rows)
                        scores["verified"] += int(checked.rows == ((expected,),))
                        corrupted = {**rows[0], "entities": rows[0]["n"] + 1}
                        try:
                            verify(plan.intent, [corrupted])
                        except DataError as error:
                            scores["corruptions_rejected"] += int(
                                error.code == "verification_failed"
                            )
                    report[lang] = {**scores, "direct_misses": misses}
                    print(lang, scores, flush=True)
    finally:
        await planner.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-url", required=True)
    parser.add_argument("--model", default="qwen-local")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [
        c
        for c in json.loads(SUITE.read_text())
        if c["group"] in ("simple", "join") and "value" in c["expect"]
    ]
    assert len(cases) == 50
    output = asyncio.run(compare(args.local_url, args.model, cases))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
