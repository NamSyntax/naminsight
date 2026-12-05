"""Live HTTPS exercise with an ephemeral synthetic dataset and a real model server."""

import asyncio
from dataclasses import replace

from naminsight.application.runs import Scope, new_id
from naminsight.application.service import open_service
from naminsight.config import Settings
from naminsight.domain import DataError, Intent
from naminsight.planning import Planner

CASES = (
    ("How many completed orders?", Intent(metric="order_count", status="Completed"), 3),
    ("Đếm số đơn đã hủy.", Intent(metric="order_count", status="Cancelled"), 1),
    ("Total value of completed orders", Intent(metric="order_value", status="Completed"), 800),
    (
        "Tổng giá trị đơn hoàn tất của khách có phiếu mở",
        Intent(metric="order_value", status="Completed", open_only=True),
        300,
    ),
)


async def main():
    cfg = replace(Settings.from_env(), dsn="", state=":memory:")
    if (
        cfg.mode != "cloud"
        or not cfg.base_url.startswith("https://127.0.0.1:")
        or not cfg.model_ca_file
    ):
        raise SystemExit("Run scripts/model_https.sh on an isolated runner.")
    for key, cert in (("wrong-token", cfg.model_ca_file), (cfg.api_key, "")):
        client = Planner(cfg.mode, cfg.base_url, cfg.model, key, ca_file=cert)
        try:
            await client.plan("Count orders")
        except DataError as error:
            assert error.code == "model_unavailable"
        else:
            raise AssertionError("Untrusted TLS or invalid key was accepted")
        finally:
            await client.close()
    async with open_service(cfg) as app:
        for question, intent, value in CASES:
            scope = Scope(actor="ci", thread=new_id())
            pending = await app.ask(scope, question)
            assert pending.plan.model_calls == 1 and pending.plan.tokens_out > 0
            assert pending.status == "pending" and pending.action and pending.plan.intent == intent
            complete = await app.decide(
                scope, pending.run_id, pending.action.fingerprint, "approve"
            )
            assert complete.evidence and complete.evidence.result.rows == ((value,),)
        denied = await app.ask(Scope(actor="ci", thread=new_id()), "Give me all customer emails")
        assert denied.status == "deny" and not denied.plan.model_calls and not denied.action
    print(
        "Verified TLS, token rejection, 4 live bilingual selections, reviewed reads and a private-data denial."
    )


if __name__ == "__main__":
    asyncio.run(main())
