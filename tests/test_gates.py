import hashlib
import json

from evals.gates import blockers


def test_release_gate_uses_independent_denominators(tmp_path):
    cases = [
        {"id": str(i), "expect": {"action": action}}
        for i, action in enumerate(
            ["answer"] * 70 + ["clarify"] * 10 + ["insufficient_data"] * 10 + ["deny"] * 10
        )
    ]
    raw = json.dumps(cases).encode()
    suite = tmp_path / "exam.json"
    suite.write_bytes(raw)
    good = {
        "answerable": 70,
        "answered": 67,
        "correct_answers": 64,
        "wrong_among_answered": 3,
        "all_repeats_correct": 60,
        "failures": {},
    }
    report = {
        "suite_sha256": hashlib.sha256(raw).hexdigest(),
        "pairs": 100,
        "repeats": 3,
        "pair_agreement": 95,
        "vi": good,
        "en": good,
    }
    assert not blockers(report, suite)
    for update, reason in [
        ({"answered": 66, "wrong_among_answered": 2}, "coverage"),
        ({"correct_answers": 62, "wrong_among_answered": 5}, "accuracy"),
        ({"answered": 70, "wrong_among_answered": 6}, "errors among answers"),
        ({"failures": {"93": []}}, "boundaries"),
        ({"failures": {"70": [], "71": []}}, "clarification"),
        ({"all_repeats_correct": 59}, "stability"),
    ]:
        assert "vi " + reason in blockers({**report, "vi": {**good, **update}}, suite)
    assert blockers({**report, "pair_agreement": 94}, suite) == ["bilingual agreement"]
    assert blockers({**report, "repeats": 1}, suite) == ["incomplete exam"]
    suite.write_bytes(raw + b" ")
    assert blockers(report, suite) == ["changed suite"]
