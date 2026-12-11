"""Check that archived measurements still refer to the exact questions in source."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from evals.gates import blockers

ROOT = Path(__file__).resolve().parents[1] / "evals"


def test_archive_identifies_inputs_and_counts_misses():
    seen = set()
    for archive in sorted((ROOT / "reports").glob("*.json")):
        report = json.loads(archive.read_bytes())
        if "suite" not in report:
            continue
        raw = (ROOT / report["suite"]).read_bytes()
        assert report["suite_sha256"] == hashlib.sha256(raw).hexdigest(), archive
        pairs = json.loads(raw)
        ids = {case["id"] for case in pairs}
        assert len(ids) == len(pairs) == report["pairs"], archive
        assert 0 <= report["pair_agreement"] <= len(pairs)
        expected = Counter(x["group"] for x in pairs)
        eligible = {case["id"] for case in pairs if case["expect"]["action"] in ("answer", "chart")}
        for language in ("vi", "en"):
            result = report[language]
            misses = result["failures"]
            assert set(misses) <= ids
            assert {g: n for g, (_, n) in result["by_group"].items()} == expected
            first = {k for k, problems in misses.items() if any(p["try"] == 1 for p in problems)}
            assert result["first_pass"] == len(ids - first), archive
            assert result["answerable"] == len(eligible)
            assert result["correct_answers"] == len(eligible - first)
            assert result["all_repeats_correct"] == len(eligible - misses.keys())
            assert result["wrong_among_answered"] == result["answered"] - result["correct_answers"]
        seen.add(report["suite"])
    assert seen == {path.name for path in ROOT.glob("*.json")}


def test_group_totals_and_recorded_attempts_are_consistent():
    for archive in sorted((ROOT / "reports").glob("*.json")):
        report = json.loads(archive.read_bytes())
        if "suite" not in report:
            continue
        questions = json.loads((ROOT / report["suite"]).read_bytes())
        for lang in ("vi", "en"):
            result = report[lang]
            misses = result["failures"]
            for errors in misses.values():
                attempts = [item["try"] for item in errors]
                assert attempts and len(attempts) == len(set(attempts))
                assert all(1 <= n <= report["repeats"] for n in attempts)
            passed = Counter(
                q["group"]
                for q in questions
                if not any(failure["try"] == 1 for failure in misses.get(q["id"], []))
            )
            assert all(
                passed[group] == count for group, (count, _) in result["by_group"].items()
            ), archive


def test_locked_first_trials_meet_release_thresholds():
    suite = ROOT / "signoff.json"
    for mode in ("demo", "local"):
        first = json.loads((ROOT / "reports" / f"first-signoff-{mode}.json").read_bytes())
        assert first["mode"] == mode and first["backend"] == "postgres"
        assert not blockers(first, suite)
        if mode == "local":
            assert first["model"] == "qwen-local"
            assert all(
                first[lang]["model_calls"] > 0 and first[lang]["tokens"] > 0
                for lang in ("vi", "en")
            )
