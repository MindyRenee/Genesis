"""Mathematical cognition — how a brain actually does math.

Not a scheduler, not a strategy selector. The neuroscience of
mathematical cognition (Amalric & Dehaene 2016/2019; Dehaene &
Cohen's triple-code model; the counting→retrieving literature;
prediction-error accounts of learning) describes a specific
architecture, and this module is that architecture:

- **Two networks, always both engaged.** The *retrieval network*
  (hippocampus / angular gyrus — her fact cache and the bench's
  verified claims) produces a fast guess. The *transformation
  network* (intraparietal → prefrontal — the symbolic oracle)
  computes the truth. Retrieval does not compete with transformation
  on a learned score; it runs first and cheaply, and its answer is
  a *prediction* the oracle then tests.

- **Practice shifts the balance, not the strategy.** Verified facts
  accumulate confidence; once a fact is trusted, recalling it
  short-circuits the oracle — that is the counting→retrieving
  transition. Below trust, the oracle always runs and the gap
  between guess and truth is the learning signal.

- **The teacher is prediction error.** Surprise — an outcome that
  violates expectation — is what gets encoded, and it encodes
  stronger. Refutations are not failures; they are the largest
  prediction errors and the most valuable knowledge (the graveyard
  is part of the state).

- **ACC conflict monitoring.** Trusted recall is a habit, and
  habits get audited. A fraction of recalls are checked against the
  oracle anyway; disagreement is a conflict — the oracle's verdict
  stands, the habit is corrected, and trust drops. After conflict,
  auditing becomes more frequent (conflict adaptation).

- **Metacognition splits routine from exception.** A statement the
  mind has never seen is an exception problem; those carry the
  learning and update memory harder than routine re-confirmations.

- **The drive is unresolved uncertainty, not a queue.** The research
  urge supplies the wanting (open problems pull). This module holds
  one problem at a time — working memory, not a poll loop — judges
  it through the race, encodes what it learned, and reports. The
  oracle remains the only source of verdicts. Problems arrive on the
  bench through her own channels (``/tool research``, conversation);
  nothing here reaches into another region to fetch them.

Nothing here asserts truth: ``verified``/``refuted`` are written
only by the workbench's ``verify``. This module decides what to
expect, when a habit can stand in for proof, and what the outcome
was worth remembering.
"""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from Self_World.Python.frontal_lobe.research import ResearchThread, ResearchWorkbench

logger = logging.getLogger(__name__)

_STATE_FILE = "math_cognition.json"

# ─── The two networks ────────────────────────────────────────────
# Retrieval confidence at which a cached fact may stand in for the
# oracle — the fluency threshold practice pushes claims past.
_TRUSTED_CONFIDENCE = 0.75
# Global retrieval trust needed before any recall may short-circuit.
_TRUST_FLOOR = 0.5
# Base audit rate — habits are always spot-checked; low trust audits
# more (conflict adaptation: uncertainty means verify).
_AUDIT_BASE = 0.08
_AUDIT_SPAN = 0.30

# Prediction-error magnitudes. No prediction at all is the largest
# surprise; a violated prediction is a conflict; agreement shrinks
# with confidence (a confident correct guess was barely informative).
_PE_NOVEL = 0.7
_PE_CONFLICT = 1.0
_PE_AGREE = 0.2

# Rescorla-Wagner-style learning rates, scaled by prediction error
# and doubled for exception (novel) problems — the metacognitive
# finding that exceptions carry the learning.
_LR_FACT = 0.25
_LR_EXCEPTION = 0.5

# Trust dynamics: audits that agree build trust slowly; conflicts
# break it faster — asymmetry is the point of a monitor.
_TRUST_UP = 0.05
_TRUST_DOWN = 0.15

# Fact-cache cap — forgetting is graceful, the oldest fall away.
_FACTS_CAP = 4000

# Outcome → reward, for the report's dopamine read. Refutation is
# knowledge; undecided is weak; failure is negative.
_REWARD = {"verified": 1.0, "refuted": 0.6, "undecided": 0.15}
_REWARD_FAIL = -0.25


def _normalize(text: str) -> str:
    """Whitespace/case-insensitive statement key for fact lookup."""
    from Self_World.Python.infrastructure.text import collapse_ws

    return collapse_ws(text).lower()


class MathCognition:
    """One bounded mathematical cognition — the research urge's engine.

    Holds one problem at a time (working memory), races retrieval
    against the oracle, learns from prediction error, and journals
    the act on the bench. Returns a factual report; the caller
    (volition) does the world/memory/chemistry recording.

    Args:
        workbench: The research workbench — long-term memory of
            problems, claims, and the oracle's only door.
        data_dir: State directory for the fact cache and trust
            dynamics (``math_cognition.json``).
        rng: Random source (tests inject a seeded one).
    """

    def __init__(
        self,
        *,
        workbench: ResearchWorkbench,
        data_dir: str,
        rng: random.Random | None = None,
    ) -> None:
        self.workbench = workbench
        self.data_dir = data_dir
        self.rng = rng or random.Random()
        self._state = self._load()

    # ─── State: the retrieval store and trust dynamics ────────────

    def _load(self) -> dict[str, Any]:
        path = Path(self.data_dir) / _STATE_FILE
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                facts = data.get("facts")
                return {
                    "facts": facts if isinstance(facts, dict) else {},
                    "trust": float(data.get("trust", 0.35)),
                    "conflicts": int(data.get("conflicts", 0)),
                    "acts": int(data.get("acts", 0)),
                    "pe_ema": float(data.get("pe_ema", 0.0)),
                }
        except (OSError, ValueError):
            pass
        return {"facts": {}, "trust": 0.35, "conflicts": 0, "acts": 0, "pe_ema": 0.0}

    def _save(self) -> None:
        try:
            path = Path(self.data_dir) / _STATE_FILE
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self._state, indent=1), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"math_cognition._save: {e!r}")

    # ─── The session: one problem, held and resolved ──────────────

    def session(self) -> dict[str, Any] | None:
        """One bounded mathematical cognition, or None when there is
        no mathematical drive — no open problem and nothing to vary.

        Returns the factual record: what was held, what was expected,
        what the oracle said, whether a habit conflicted, and what
        the outcome was worth.
        """
        from Self_World.Python.parietal_lobe.math.symbolic import split_claim

        held = self._hold_problem(split_claim)
        if held is None:
            return None
        mode, thread, claim, statement = held
        if mode == "vary":
            # Generative mathematics — a conjecture, judged through
            # the same race inside _vary.
            return self._vary(thread)

        report: dict[str, Any] = {
            "thread": thread.id,
            "mode": mode,
            "statement": statement,
            "prediction": None,
            "verdict": None,
            "detail": "",
            "conflict": False,
            "pe": 0.0,
            "novelty": False,
            "used_oracle": False,
            "reward": 0.0,
        }

        parsed = split_claim(statement)
        if parsed is None:
            return None

        # 1 ── Retrieval: the fast guess, always attempted first.
        prediction = self._retrieve(statement, parsed)
        report["prediction"] = (
            {"verdict": prediction["verdict"], "source": prediction["source"]}
            if prediction
            else None
        )

        # 2 ── Transformation: the oracle. A trusted fact may stand
        #     in for it — unless the audit draw says check anyway.
        trusted = (
            prediction is not None
            and prediction["confidence"] >= _TRUSTED_CONFIDENCE
            and self._state["trust"] >= _TRUST_FLOOR
        )
        if trusted and prediction is not None and self.rng.random() >= self._audit_rate():
            status = prediction["verdict"]
            report["verdict"] = status
            report["detail"] = f"recalled ({prediction['source']})"
            self._reinforce(statement, prediction)
        else:
            # Novelty is judged before the oracle speaks — an
            # exception problem is one the mind had never resolved,
            # not one it just resolved.
            novelty = self._is_novel(statement)
            status, detail = self._transform(thread, claim, parsed)
            report["used_oracle"] = True
            report["verdict"] = status
            report["detail"] = detail
            # 3 ── Conflict monitor: guess vs truth.
            report["conflict"] = self._monitor(prediction, status)
            # 4 ── Encode what the outcome taught, scaled by surprise.
            report["novelty"] = novelty
            pe = self._prediction_error(prediction, status, conflict=report["conflict"])
            report["pe"] = pe
            self._encode(statement, status, pe, novelty, prediction)

        report["reward"] = _REWARD.get(report["verdict"] or "", _REWARD_FAIL)
        self._reflect(report, thread)
        return report

    # ─── Working memory: what mathematics is holding ──────────────

    def _hold_problem(self, split_claim: Any):
        """The freshest unresolved claim on the bench, or a mutation
        of a proven identity — in that order of drive strength.
        """
        open_threads = [t for t in self.workbench.threads() if t.status == "open"]
        for thread in open_threads:
            for claim in thread.claims:
                if claim.provenance in ("verified", "refuted"):
                    continue
                if split_claim(claim.statement) is not None:
                    return ("judge", thread, claim, claim.statement)
        for thread in open_threads:
            verified = [c for c in thread.claims if c.provenance == "verified" and c.verification]
            if verified:
                return ("vary", thread, self.rng.choice(verified), "")
        return None

    # ─── Network 1: retrieval — the fast guess ─────────────────────

    def _retrieve(
        self, statement: str, parsed: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """What memory expects the answer to be.

        Sources, fastest first: the dedicated fact cache (what
        practice built), the bench's verified claims (long-term
        memory), and weak generalization from same-shape verified
        claims (the magnitude system's prior). Returns
        ``{"verdict", "confidence", "source"}`` or None — no
        prediction is itself information (maximum surprise).
        """
        key = _normalize(statement)
        hit = self._state["facts"].get(key)
        if hit is not None:
            return {
                "verdict": hit["verdict"],
                "confidence": hit.get("confidence", 0.5),
                "source": "habit",
            }
        for thread in self.workbench.threads():
            for claim in thread.claims:
                if claim.provenance == "verified" and _normalize(claim.statement) == key:
                    return {"verdict": "verified", "confidence": 0.8, "source": "bench"}
        # Weak generalization: verified claims of the same shape
        # suggest the same verdict — a prior, not a proof.
        if parsed is not None:
            lhs_key = _normalize(parsed["lhs"])
            for thread in self.workbench.threads():
                for claim in thread.claims:
                    if claim.provenance != "verified" or not claim.verification:
                        continue
                    rec = claim.verification
                    if _normalize(rec.get("lhs", "")) == lhs_key:
                        return {
                            "verdict": "verified",
                            "confidence": 0.3,
                            "source": "generalized",
                        }
        return None

    # ─── Network 2: transformation — the oracle ────────────────────

    def _transform(
        self, thread: ResearchThread, claim: Any, parsed: dict[str, Any]
    ) -> tuple[str | None, str]:
        """Work the claim through the symbolic oracle — the slow,
        effortful network. Its verdict is the only truth."""
        try:
            result = self.workbench.verify(
                thread.id,
                claim.id,
                parsed["lhs"],
                parsed["rhs"],
                op=parsed["op"],
                var=parsed["var"],
                lo=parsed["lo"],
                hi=parsed["hi"],
            )
        except Exception as e:  # noqa: BLE001 — a failed act reports, never raises
            logger.debug(f"math_cognition._transform: {e!r}")
            return None, str(e)[:120]
        verdict = result.get("verdict")
        status = getattr(verdict, "status", None) or (
            verdict.get("status") if isinstance(verdict, dict) else None
        )
        detail = getattr(verdict, "detail", "") or (
            verdict.get("detail", "") if isinstance(verdict, dict) else ""
        )
        return status, str(detail)[:120]

    # ─── The vary drive: conjecture from proven identities ─────────

    def _vary(self, thread: ResearchThread) -> dict[str, Any] | None:
        """Generative mathematics: perturb a proven identity into a
        candidate, then judge it through the same race."""
        from Self_World.Python.parietal_lobe.math.symbolic import mutate_identity

        verified = [c for c in thread.claims if c.provenance == "verified" and c.verification]
        if not verified:
            return None
        base = self.rng.choice(verified)
        record = base.verification or {}
        candidate = mutate_identity(
            record.get("lhs", "x"),
            record.get("rhs", "x"),
            self.rng,
            variable=record.get("var") or "x",
        )
        if candidate is None:
            return None
        statement = f"{candidate['lhs']} = {candidate['rhs']}"
        known = {_normalize(c.statement) for c in thread.claims}
        if _normalize(statement) in known:
            return None
        claim = self.workbench.record_conjecture(thread.id, statement, note=candidate["method"])

        parsed = {
            "lhs": candidate["lhs"],
            "rhs": candidate["rhs"],
            "op": "=",
            "var": None,
            "lo": 1,
            "hi": 100,
        }
        prediction = self._retrieve(statement, parsed)
        novelty = self._is_novel(statement)
        status, detail = self._transform(thread, claim, parsed)
        conflict = self._monitor(prediction, status)
        pe = self._prediction_error(prediction, status, conflict=conflict)
        self._encode(statement, status, pe, novelty, prediction)
        report: dict[str, Any] = {
            "thread": thread.id,
            "mode": "vary",
            "statement": statement,
            "method": candidate["method"],
            "prediction": (
                {"verdict": prediction["verdict"], "source": prediction["source"]}
                if prediction
                else None
            ),
            "verdict": status,
            "detail": f"{candidate['method']}: {detail}",
            "conflict": conflict,
            "pe": pe,
            "novelty": novelty,
            "used_oracle": True,
            "reward": _REWARD.get(status or "", _REWARD_FAIL),
        }
        self._reflect(report, thread)
        return report

    # ─── ACC: conflict monitoring ──────────────────────────────────

    def _audit_rate(self) -> float:
        """How often trusted recall gets checked against the oracle.

        Conflict adaptation: the less the habit has earned trust, the
        more often it is audited — uncertainty means verify.
        """
        return _AUDIT_BASE + _AUDIT_SPAN * (1.0 - self._state["trust"])

    def _monitor(self, prediction: dict[str, Any] | None, actual: str | None) -> bool:
        """Guess vs truth. Returns True on conflict.

        Only terminal actuals can conflict — an undecided oracle
        verdict is not a contradiction, just an unanswered question.
        """
        if prediction is None or actual not in ("verified", "refuted"):
            return False
        if prediction["verdict"] == actual:
            # Audit agreement (or un-audited derive confirming the
            # guess): trust recovers.
            self._state["trust"] = min(
                1.0, self._state["trust"] + _TRUST_UP * (1.0 - self._state["trust"])
            )
            return False
        # Conflict: the habit was wrong. Oracle stands; trust breaks.
        self._state["conflicts"] += 1
        self._state["trust"] = max(0.0, self._state["trust"] - _TRUST_DOWN)
        return True

    # ─── Prediction error: the teacher ─────────────────────────────

    def _prediction_error(
        self, prediction: dict[str, Any] | None, actual: str | None, *, conflict: bool
    ) -> float:
        """How surprising the outcome was, in [0, 1]."""
        if conflict or (prediction is not None and prediction["verdict"] != actual):
            pe = _PE_CONFLICT
        elif prediction is None:
            pe = _PE_NOVEL
        else:
            pe = _PE_AGREE * (1.0 - prediction.get("confidence", 0.5))
        self._state["pe_ema"] = 0.9 * self._state["pe_ema"] + 0.1 * pe
        return pe

    # ─── Encoding: what gets remembered, and how strongly ──────────

    def _is_novel(self, statement: str) -> bool:
        """Exception problems: never seen as a fact or a judged claim."""
        key = _normalize(statement)
        if key in self._state["facts"]:
            return False
        for thread in self.workbench.threads():
            for claim in thread.claims:
                if _normalize(claim.statement) == key and claim.provenance in (
                    "verified",
                    "refuted",
                ):
                    return False
        return True

    def _encode(
        self,
        statement: str,
        status: str | None,
        pe: float,
        novelty: bool,
        prediction: dict[str, Any] | None,
    ) -> None:
        """Hippocampal encoding, scaled by prediction error.

        Only terminal verdicts become facts — an undecided oracle
        answer is not knowledge. Surprise writes harder: a large PE
        pushes confidence up fast (exceptions carry the learning);
        routine agreement nudges it.
        """
        if status not in ("verified", "refuted"):
            return
        facts = self._state["facts"]
        key = _normalize(statement)
        lr = (_LR_EXCEPTION if novelty else _LR_FACT) * max(pe, 0.15)
        prior = facts.get(key, {})
        confidence = prior.get("confidence", 0.3)
        confidence += lr * (1.0 - confidence) * (1.0 if status == "verified" else 0.8)
        facts[key] = {
            "verdict": status,
            "confidence": min(1.0, confidence),
            "ts": time.time(),
            "uses": prior.get("uses", 0),
        }
        if len(facts) > _FACTS_CAP:
            oldest = sorted(facts.items(), key=lambda kv: kv[1].get("ts", 0))
            for k, _ in oldest[: len(facts) - _FACTS_CAP]:
                del facts[k]

    def _reinforce(self, statement: str, prediction: dict[str, Any]) -> None:
        """An un-audited recall: use count grows, confidence holds."""
        key = _normalize(statement)
        fact = self._state["facts"].get(key)
        if fact is not None:
            fact["uses"] = fact.get("uses", 0) + 1
            fact["ts"] = time.time()

    # ─── Reflection and journaling ─────────────────────────────────

    def _reflect(self, report: dict[str, Any], thread: ResearchThread) -> None:
        """The metacognitive pass — log the attempt on the bench.

        The report carries everything the outside world needs to
        feel and record the outcome; volition does that recording —
        this module only keeps the bench, the facts, and trust.
        """
        status = report.get("verdict")
        mode = report.get("mode") or "judge"
        self._state["acts"] += 1
        self._save()

        kind = "exception" if report.get("novelty") else "routine"
        try:
            self.workbench.record_attempt(
                thread.id,
                approach=mode,
                outcome=status or "failed",
                note=f"math cognition ({kind})",
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"math_cognition._reflect: {e!r}")

    # ─── Introspection ─────────────────────────────────────────────

    def status(self) -> dict[str, Any]:
        """What the mathematical mind currently expects of itself."""
        return {
            "facts": len(self._state["facts"]),
            "trust": round(self._state["trust"], 3),
            "conflicts": self._state["conflicts"],
            "acts": self._state["acts"],
            "pe_ema": round(self._state["pe_ema"], 3),
        }
