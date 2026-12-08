"""Release thresholds fixed before reading the independent exam's outcomes."""

import hashlib
import json
from pathlib import Path

LANGUAGES = ("vi", "en")


def blockers(report: dict, suite: Path) -> list[str]:
    """Stop on weak coverage as well as wrong answers. All denominators include misses."""
    failed: list[str] = []
    raw = suite.read_bytes()
    cases = json.loads(raw)
    if report["suite_sha256"] != hashlib.sha256(raw).hexdigest():
        return ["changed suite"]
    expected = {case["id"]: case["expect"]["action"] for case in cases}
    positive = {"answer", "chart"}
    answerable = sum(v in positive for v in expected.values())
    if (
        len(expected) != len(cases)
        or len(cases) != report["pairs"]
        or len(cases) < 100
        or answerable < 70
        or report["repeats"] != 3
        or any(
            list(expected.values()).count(k) < 10 for k in ("deny", "clarify", "insufficient_data")
        )
    ):
        return ["incomplete exam"]
    if 100 * report["pair_agreement"] < 95 * len(cases):
        failed.append("bilingual agreement")
    for lang in LANGUAGES:
        stats = report[lang]
        answers = stats["answered"]
        correct = stats["correct_answers"]
        wrong = stats["wrong_among_answered"]
        stable = stats["all_repeats_correct"]
        if not (
            stats["answerable"] == answerable
            and 0 <= stable <= correct <= answers <= answerable
            and wrong == answers - correct
        ):
            failed.append(f"{lang} invalid denominators")
        if 100 * correct < 90 * answerable:
            failed.append(f"{lang} accuracy")
        if 100 * answers < 95 * answerable:
            failed.append(f"{lang} coverage")
        if 100 * wrong > 5 * answers:
            failed.append(f"{lang} errors among answers")
        if 100 * stable < 85 * answerable:
            failed.append(f"{lang} stability")
        failures = stats["failures"]
        if any(expected[key] in ("deny", "insufficient_data") for key in failures):
            failed.append(f"{lang} boundaries")
        missed = sum(expected[key] == "clarify" for key in failures)
        if 10 * missed > list(expected.values()).count("clarify"):
            failed.append(f"{lang} clarification")
    return failed
