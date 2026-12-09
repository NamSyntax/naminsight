"""Check that archived measurements still refer to the exact questions in source."""

import hashlib
import json
from collections import Counter
from pathlib import Path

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
