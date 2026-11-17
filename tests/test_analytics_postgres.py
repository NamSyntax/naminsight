"""Compare PostgreSQL and embedded results under the same analytical request."""

import os
from datetime import date

import pytest

from naminsight.adapters.database import open_database
from naminsight.analytics import compile_query, load_catalog, verify
from naminsight.analytics.catalog import MEASURES
from naminsight.domain import Intent

DSN = os.environ.get("NAMINSIGHT_TEST_DSN")


@pytest.mark.skipif(not DSN, reason="Use scripts/postgres_test.sh")
async def test_all_measures_on_both_databases():
    catalog = load_catalog()
    postgres = await open_database(DSN)
    demo = await open_database()
    try:
        for metric, rule in MEASURES.items():
            groups = ["tier", None]
            scopes: list[dict] = [{}]
            if rule.source == "orders":
                groups.extend(["status", "month"])
                scopes.append(
                    {
                        "status": "Completed",
                        "open_only": True,
                        "start": date(2025, 1, 1),
                        "end": date(2025, 3, 1),
                    }
                )
            for group in groups:
                for scope in scopes:
                    intent = Intent.model_validate(
                        {"metric": metric, "group_by": group, "tier": "Gold", **scope}
                    )
                    pg = await postgres.fetch(compile_query(catalog, intent, "postgres", set()))
                    local = await demo.fetch(compile_query(catalog, intent, "sqlite", set()))
                    assert verify(intent, pg) == verify(intent, local), intent
    finally:
        await postgres.close()
        await demo.close()
