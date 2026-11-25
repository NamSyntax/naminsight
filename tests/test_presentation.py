import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from naminsight.application.runs import Evidence, Scope
from naminsight.application.service import open_service
from naminsight.config import Settings
from naminsight.domain import DataError, Query, Result
from naminsight.presentation.report import (
    chart,
    csv_bytes,
    review,
    summary,
    table,
)

CASES = json.loads(Path("docs/research/2026-12/cases.json").read_text())["cases"]
OWNER = Scope(actor="test", thread="vi-en")


def cli(tmp_path, *cmd, choice="y"):
    environment = {k: v for k, v in os.environ.items() if not k.startswith("NAMINSIGHT_")}
    environment["NAMINSIGHT_STATE"] = str(tmp_path / "cli.sqlite")
    return subprocess.run(
        [sys.executable, "-m", "naminsight.presentation.cli", *cmd],
        input=choice + "\n",
        text=True,
        capture_output=True,
        env=environment,
        check=True,
    ).stdout


def test_cli_approve_show_and_reject(tmp_path):
    text = cli(tmp_path, "ask", "How many completed orders?")
    assert "## 3" in text
    run_id = text.split("Source run ")[1].strip()
    assert "## 3" in cli(tmp_path, "show", run_id)
    assert "Rejected" in cli(tmp_path, "ask", "Count orders", choice="n")
    assert run_id in cli(tmp_path, "history")


def test_demo_is_isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMINSIGHT_MODE", "cloud")
    monkeypatch.setenv("NAMINSIGHT_DSN_FILE", str(tmp_path / "unavailable"))
    child = subprocess.run(
        [sys.executable, "-m", "naminsight.presentation.cli", "demo"],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "300 đơn vị mẫu" in child.stdout


@pytest.mark.parametrize("lang", ["vi", "en"])
@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
async def test_bilingual_development_scenarios(lang, case):
    async with open_service(Settings(dsn=os.getenv("NAMINSIGHT_TEST_DSN", ""))) as service:
        last = None
        for item in [case, *([case["follow_up"]] if "follow_up" in case else [])]:
            expected = item["expect"]
            run = await service.ask(OWNER, item[lang])
            if run.action:
                assert run.status == "pending" and not run.evidence
                assert run.action.query.sql in review(run, service.catalog)
                run = await service.decide(OWNER, run.run_id, run.action.fingerprint, "approve")
            if expected["action"] not in ("answer", "chart"):
                assert run.status == expected["action"]
                assert not run.evidence
                if "reason" in expected:
                    assert run.reason == expected["reason"]
                if expected.get("tool_calls", expected.get("tool_calls_before_clarification")) == 0:
                    assert run.attempts == 0
                continue
            assert run.status == "succeeded"
            ev = run.evidence
            assert ev and ev.result_id[:12] in summary(run, service.catalog)
            assert ev.result_id != last
            last = ev.result_id
            data = list(csv.reader(io.StringIO(csv_bytes(ev).decode("utf-8-sig"))))
            assert data[0] == list(ev.result.columns)
            assert data[1:] == [list(map(str, row)) for row in ev.result.rows]
            if expected["action"] == "chart":
                fig = chart(run, service.catalog)
                assert fig.layout.meta["result_id"] == ev.result_id
                assert fig.data[0].type == expected["mark"]
                assert dict(zip(fig.data[0].x, fig.data[0].y, strict=True)) == {
                    row["status"]: row["count"] for row in expected["rows"]
                }
            else:
                assert ev.result.rows == ((expected["value"],),)
                if "numerator" in expected:
                    assert ev.result.numerator == expected["numerator"]
                    assert ev.result.denominator == expected["denominator"]


def test_table_pagination_and_csv_formula_escaping():
    result = Result(
        columns=("name", "value"),
        rows=tuple(("+sample", i) for i in range(12)),
        checks=("sample",),
        unit="units",
    )
    evidence = Evidence(
        result_id="x", source_run="a", read_at=0, query=Query(sql="demo"), result=result
    )
    assert len(table(evidence, 0).splitlines()) == 12
    assert len(table(evidence, 1).splitlines()) == 4
    with pytest.raises(DataError):
        table(evidence, 2)
    assert b"'+sample,11" in csv_bytes(evidence)


def test_credentials_not_logged(tmp_path, monkeypatch):
    secret = tmp_path / "secret"
    secret.write_text("key-1234\n")
    monkeypatch.setenv("NAMINSIGHT_API_KEY_FILE", str(secret))
    cfg = Settings.from_env()
    assert cfg.api_key == "key-1234"
    assert "key-1234" not in repr(cfg)
    monkeypatch.setenv("NAMINSIGHT_API_KEY", "conflict")
    with pytest.raises(DataError):
        Settings.from_env()


def test_chainlit_fails_startup_without_exposing_configuration(tmp_path):
    environment = {
        k: v for k, v in os.environ.items() if not k.startswith(("NAMINSIGHT_", "CHAINLIT_"))
    }
    environment.update(
        NAMINSIGHT_DSN="invalid-secret-config",
        CHAINLIT_NO_TELEMETRY="true",
        PYTHONPATH=str(Path.cwd()),
    )
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import asyncio, app; from chainlit.config import config; asyncio.run(config.code.on_app_startup())",
        ],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert child.returncode != 0 and "invalid_config" in child.stderr
    assert "invalid-secret-config" not in child.stderr + child.stdout
