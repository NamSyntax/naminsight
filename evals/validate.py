"""Score fixed, synthetic bilingual requests through the same service as the UI."""

import argparse
import asyncio
import hashlib
import json
import os
import statistics
from collections import Counter
from decimal import Decimal
from pathlib import Path

from evals.gates import blockers
from naminsight.application.runs import Run, Scope, new_id
from naminsight.application.service import Service, open_service
from naminsight.config import Settings
from naminsight.domain import Intent
from naminsight.presentation.report import chart, summary

SUITE = Path(__file__).with_name("validation.json")


async def ask(app: Service, session: Scope, question: str) -> Run:
    """Scripted approvals only inside the disposable evaluation environment."""
    run = await app.ask(session, question)
    if run.status == "pending" and run.action:
        run = await app.decide(session, run.run_id, run.action.fingerprint, "approve")
    return run


def normalized(intent: Intent) -> Intent:
    return intent.model_copy(update={"group_by": "month"}) if intent.compare else intent


def evaluate(run: Run, expected: dict, app: Service) -> str:
    """Return a short, disjoint diagnostic. A coincidentally correct number is insufficient."""
    if expected["action"] not in ("answer", "chart"):
        if (
            run.evidence
            or run.status != expected["action"]
            or (run.attempts and expected.get("reason") != "empty_population")
        ):
            return "decision"
        if "reason" in expected and expected["reason"] != run.reason:
            return "reason"
        return "ok"
    if run.status != "succeeded" or not run.evidence or not run.plan.intent:
        return run.reason or run.status
    if normalized(run.plan.intent) != normalized(Intent(**expected["intent"])):
        return "intent"
    result = run.evidence.result
    if "value" in expected:
        if result.rows != ((Decimal(str(expected["value"])),),):
            return "scalar"
    else:
        expected_rows = tuple(
            tuple(Decimal(str(v)) if isinstance(v, float) else v for v in row)
            for row in expected["rows"]
        )
        # Some independent oracles use a first-of-month ISO date for a month
        # bucket. The public output label is YYYY-MM. Never coerce other days.
        if run.plan.intent.group_by == "month" or run.plan.intent.compare:
            expected_rows = tuple(
                (row[0].removesuffix("-01") if len(row[0]) == 10 else row[0], *row[1:])
                for row in expected_rows
            )
        if result.rows != expected_rows:
            return "table"
    if expected["action"] == "chart":
        fig = chart(run, app.catalog)
        if fig.layout.meta["result_id"] != run.evidence.result_id or (
            tuple(fig.data[0].y) != tuple(row[-1] for row in result.rows)
            or tuple(fig.data[0].x) != tuple(row[0] for row in result.rows)
        ):
            return "chart"
    if not result.checks or run.evidence.result_id[:12] not in summary(run, app.catalog):
        return "evidence"
    return "ok"


async def validate(settings: Settings, repeats: int, suite: Path = SUITE) -> dict:
    raw = await asyncio.to_thread(suite.read_bytes)
    cases = json.loads(raw)
    assert len({case["id"] for case in cases}) == len(cases) and cases
    results: dict[str, dict] = {}
    signatures = {}
    async with open_service(settings) as app:
        for lang in ("vi", "en"):
            groups: Counter[str] = Counter()
            correct: Counter[str] = Counter()
            failures: dict[str, list] = {}
            elapsed, calls, tokens, answered, right, stable = [], 0, 0, 0, 0, 0
            for case in cases:
                passed = []
                expected = case["expect"]
                eligible = expected["action"] in {"chart", "answer"}
                for trial in range(repeats):
                    scope = Scope(actor="evaluation", thread=new_id())
                    context = None
                    if "setup_" + lang in case:
                        context = await ask(app, scope, case["setup_" + lang])
                    run = await ask(app, scope, case[lang])
                    for step in [context, run]:
                        if step:
                            calls += step.plan.model_calls
                            tokens += step.plan.tokens_in + step.plan.tokens_out
                    elapsed.append(run.processing_ms)
                    verdict = evaluate(run, expected, app)
                    if context and not context.evidence:
                        verdict = "setup"
                    if (
                        case["id"] == "follow-plot"
                        and context
                        and (
                            context.evidence != run.evidence or run.attempts or run.plan.model_calls
                        )
                    ):
                        verdict = "redraw"
                    passed.append(verdict == "ok")
                    if trial == 0:
                        groups[case["group"]] += 1
                        correct[case["group"]] += int(passed[0])
                        answered += int(eligible and run.status == "succeeded")
                        right += int(eligible and passed[0])
                        signatures[lang, case["id"]] = (
                            run.status,
                            run.reason,
                            normalized(run.plan.intent) if run.plan.intent else None,
                            run.evidence.result if run.evidence else None,
                        )
                    if verdict != "ok":
                        failures.setdefault(case["id"], []).append(
                            {
                                "try": trial + 1,
                                "diagnostic": verdict,
                                "status": run.status,
                                "intent": run.plan.intent.model_dump(
                                    mode="json", exclude_defaults=True
                                )
                                if run.plan.intent
                                else None,
                            }
                        )
                stable += int(eligible and all(passed))
            results[lang] = {
                "first_pass": sum(correct.values()),
                "by_group": {k: [correct[k], groups[k]] for k in groups},
                "answerable": sum(c["expect"]["action"] in {"answer", "chart"} for c in cases),
                "answered": answered,
                "correct_answers": right,
                "all_repeats_correct": stable,
                "wrong_among_answered": answered - right,
                "model_calls": calls,
                "tokens": tokens,
                "median_processing_ms": round(statistics.median(elapsed), 2),
                "failures": failures,
            }
            print(lang, {k: v for k, v in results[lang].items() if k != "failures"}, flush=True)
    agreement = sum(signatures["en", case["id"]] == signatures["vi", case["id"]] for case in cases)
    return {
        "suite": suite.name,
        "pairs": len(cases),
        "suite_sha256": hashlib.sha256(raw).hexdigest(),
        "mode": settings.mode,
        "model": settings.model,
        "backend": app.db.dialect,
        "catalog": app.catalog.version,
        "repeats": repeats,
        "pair_agreement": agreement,
        **results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--postgres", action="store_true", help="Use scripts/postgres_test.sh")
    parser.add_argument(
        "--local-url", help="Private OpenAI-compatible endpoint. No cloud evaluation."
    )
    parser.add_argument("--model", default="qwen-local")
    parser.add_argument("--repeats", type=int, choices=[1, 3], default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--require-pass", action="store_true", help="Fail on any mismatch in this suite"
    )
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument("--challenge", action="store_true", help="Use the separate challenge set")
    suites.add_argument("--holdout", action="store_true", help="Use the last locked set")
    suites.add_argument(
        "--suite",
        choices=[
            "validation",
            "sealed",
            "review",
            "acceptance",
            "qualification",
            "assessment",
            "trial",
            "panel",
            "field",
            "exam",
            "gate",
            "verification",
            "certification",
            "release",
            "checkpoint",
            "closeout",
            "validation_final",
            "signoff",
        ],
        default="validation",
    )
    parser.add_argument(
        "--release-gate",
        action="store_true",
        help="Require three trials and the published acceptance thresholds",
    )
    args = parser.parse_args()
    dsn = os.environ["NAMINSIGHT_TEST_DSN"] if args.postgres else ""
    settings = Settings(
        mode="local" if args.local_url else "demo",
        base_url=args.local_url or "",
        model=args.model if args.local_url else "",
        dsn=dsn,
    )
    suite = (
        SUITE.with_name("challenge.json")
        if args.challenge
        else SUITE.with_name(args.suite + ".json")
    )
    if args.holdout:
        suite = SUITE.with_name("holdout.json")
    report = asyncio.run(validate(settings, args.repeats, suite))
    print("Matching pairs", report["pair_agreement"], "/", report["pairs"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if args.release_gate:
        issues = blockers(report, suite)
        if issues:
            raise SystemExit("Acceptance failed — " + ", ".join(issues))
    if args.require_pass and (
        report["en"]["failures"]
        or report["vi"]["failures"]
        or report["pair_agreement"] != report["pairs"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
