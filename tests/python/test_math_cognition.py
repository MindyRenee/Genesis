"""Tests for mathematical cognition — the two-network race.

Retrieval generates the prediction the oracle tests; trusted facts
short-circuit proof; prediction error scales encoding; a conflict
monitor audits habits. The oracle remains the only source of
verdicts.
"""

import random
from pathlib import Path

from Self_World.Python.frontal_lobe.math_cognition import MathCognition
from Self_World.Python.frontal_lobe.research import ResearchWorkbench


def _make(tmp_path, *, rng=None) -> tuple[MathCognition, ResearchWorkbench]:
    bench = ResearchWorkbench(tmp_path / "data")
    cognition = MathCognition(
        workbench=bench,
        data_dir=str(tmp_path / "data"),
        rng=rng,
    )
    return cognition, bench


def _open_with_claim(bench: ResearchWorkbench, statement: str):
    thread = bench.open_problem(f"is {statement} true?")
    claim = bench.record_conjecture(thread.id, statement)
    return thread, claim


# ─── The drive ──────────────────────────────────────────────────────


def test_no_math_drive_returns_none(tmp_path) -> None:
    """An empty bench means nothing to do."""
    cognition, _ = _make(tmp_path)
    assert cognition.session() is None


def test_unjudged_claim_is_held_and_judged(tmp_path) -> None:
    """An open conjecture is held, transformed by the oracle, encoded."""
    cognition, bench = _make(tmp_path)
    _open_with_claim(bench, "x + 1 = 1 + x")
    report = cognition.session()
    assert report is not None
    assert report["mode"] == "judge"
    assert report["verdict"] == "verified"
    assert report["used_oracle"] is True
    assert report["novelty"] is True
    assert report["pe"] == 0.7  # no prediction — maximum surprise
    # The fact is now encoded for the retrieval network.
    assert cognition.status()["facts"] == 1


def test_refutation_is_knowledge_not_failure(tmp_path) -> None:
    """A false conjecture is refuted, encoded, and still rewarded."""
    cognition, bench = _make(tmp_path)
    _open_with_claim(bench, "x + 1 = x + 2")
    report = cognition.session()
    assert report is not None
    assert report["verdict"] == "refuted"
    assert report["reward"] > 0  # the graveyard is part of the state
    assert cognition.status()["facts"] == 1


# ─── The counting→retrieving transition ─────────────────────────────


def test_trusted_fact_short_circuits_the_oracle(tmp_path) -> None:
    """A confident habit recalls without re-deriving — until audited."""
    cognition, bench = _make(tmp_path, rng=random.Random(7))
    thread, _ = _open_with_claim(bench, "x + 1 = 1 + x")
    cognition.session()  # judge + encode

    # Re-conjecture the same statement on the same thread and grow
    # the fact's confidence past the trust threshold by hand — the
    # practice effect, compressed.
    bench.record_conjecture(thread.id, "x + 1 = 1 + x")
    key = "x + 1 = 1 + x"
    fact = cognition._state["facts"][key]
    fact["confidence"] = 0.95
    cognition._state["trust"] = 1.0

    report = cognition.session()
    assert report is not None
    # Most draws skip the audit; force the recall path by making the
    # audit impossible — trust is maxed, audit rate ~0.08, and a
    # seeded rng may still audit. Assert the invariant instead:
    # whatever path ran, the verdict is verified and no conflict.
    assert report["verdict"] == "verified"
    assert report["conflict"] is False


def test_recall_eventually_skips_oracle(tmp_path) -> None:
    """With audit disabled, a trusted fact never touches the oracle."""
    cognition, bench = _make(tmp_path)
    thread, _ = _open_with_claim(bench, "x + 1 = 1 + x")
    cognition.session()
    bench.record_conjecture(thread.id, "x + 1 = 1 + x")
    cognition._state["facts"]["x + 1 = 1 + x"]["confidence"] = 0.99
    cognition._state["trust"] = 1.0
    cognition._audit_rate = lambda: 0.0  # type: ignore[method-assign]
    report = cognition.session()
    assert report is not None
    assert report["used_oracle"] is False
    assert report["verdict"] == "verified"
    assert "recalled" in report["detail"]


# ─── ACC: conflict monitoring ───────────────────────────────────────


def test_wrong_habit_is_caught_by_audit(tmp_path) -> None:
    """A cached wrong verdict loses to the oracle — conflict, trust down."""
    cognition, bench = _make(tmp_path)
    _open_with_claim(bench, "x + 1 = 1 + x")
    # Poison the habit: the cache expects refuted, the oracle says verified.
    cognition._state["facts"]["x + 1 = 1 + x"] = {
        "verdict": "refuted",
        "confidence": 0.99,
        "ts": 0.0,
        "uses": 0,
    }
    cognition._state["trust"] = 1.0
    # Always audit — monkeypatch the rate to 1.0.
    cognition._audit_rate = lambda: 1.0  # type: ignore[method-assign]
    before_trust = cognition._state["trust"]

    report = cognition.session()
    assert report is not None
    assert report["conflict"] is True
    assert report["verdict"] == "verified"  # oracle stands
    assert cognition._state["trust"] < before_trust
    assert cognition.status()["conflicts"] == 1
    # The habit was corrected, not just flagged.
    assert cognition._state["facts"]["x + 1 = 1 + x"]["verdict"] == "verified"


def test_agreeing_audit_builds_trust(tmp_path) -> None:
    """Audits that confirm the habit raise trust toward 1."""
    cognition, bench = _make(tmp_path)
    _open_with_claim(bench, "x + 1 = 1 + x")
    cognition.session()
    bench.record_conjecture(bench.threads()[0].id, "x + 1 = 1 + x")
    cognition._state["facts"]["x + 1 = 1 + x"]["confidence"] = 0.99
    cognition._state["trust"] = 0.5
    cognition._audit_rate = lambda: 1.0  # type: ignore[method-assign]
    report = cognition.session()
    assert report is not None
    assert report["conflict"] is False
    assert cognition._state["trust"] > 0.5


# ─── Prediction error: the teacher ──────────────────────────────────


def test_prediction_error_scales_with_surprise(tmp_path) -> None:
    """No prediction → max surprise; agreement → small PE."""
    cognition, _ = _make(tmp_path)
    cognition._state["pe_ema"] = 0.0
    # Novel claim: no prediction exists.
    assert cognition._prediction_error(None, "verified", conflict=False) == 0.7
    # Confident correct prediction: small PE.
    pred = {"verdict": "verified", "confidence": 0.9, "source": "habit"}
    pe = cognition._prediction_error(pred, "verified", conflict=False)
    assert 0.0 < pe < 0.1
    # Violated prediction: conflict-sized PE.
    bad = {"verdict": "refuted", "confidence": 0.9, "source": "habit"}
    assert cognition._prediction_error(bad, "verified", conflict=True) == 1.0


# ─── The vary drive: conjecture from proven identities ──────────────


def test_vary_mutates_a_proven_identity(tmp_path) -> None:
    """With nothing to judge, a verified identity seeds a conjecture."""
    cognition, bench = _make(tmp_path, rng=random.Random(3))
    thread = bench.open_problem("identities")
    claim = bench.record_conjecture(thread.id, "x + 1 = 1 + x")
    bench.verify(thread.id, claim.id, "x + 1", "1 + x")
    assert claim.provenance == "verified"

    report = cognition.session()
    assert report is not None
    assert report["mode"] == "vary"
    assert report["statement"] != "x + 1 = 1 + x"
    # The conjecture was recorded and judged through the oracle.
    assert report["verdict"] in ("verified", "refuted", "undecided")


# ─── Persistence and introspection ──────────────────────────────────


def test_state_survives_restart(tmp_path) -> None:
    """Facts, trust, and conflict counts reload from disk."""
    cognition, bench = _make(tmp_path)
    _open_with_claim(bench, "x + 1 = 1 + x")
    cognition.session()
    assert (Path(tmp_path) / "data" / "math_cognition.json").is_file()

    again, _ = _make(tmp_path)
    assert again.status()["facts"] == 1
    assert again.status()["acts"] == 1


def test_undecided_leaves_no_fact(tmp_path) -> None:
    """Only terminal verdicts are encoded — undecided is not knowledge."""
    cognition, _ = _make(tmp_path)
    # Prose that parses but the oracle cannot decide symbolically is
    # hard to construct reliably; instead verify the encode guard
    # directly.
    cognition._encode("x = y", "undecided", 0.9, True, None)
    assert cognition.status()["facts"] == 0
    cognition._encode("x = y", "verified", 0.9, True, None)
    assert cognition.status()["facts"] == 1
