"""Drift detection: compare a fresh capture against a stored baseline.

Two comparisons are supported:

1. :func:`compare_snapshots` — fresh :class:`Snapshot` vs stored
   baseline :class:`Snapshot`. Deterministic rest state means tight
   tolerances are viable; circadian-sensitive chemicals (see
   ``CIRCADIAN_SENSITIVE``) get wider bands for time-of-day effects.
2. :func:`check_snapshot_vs_defaults` — :class:`Snapshot` vs the
   genetic ``DEFAULT_BASELINES``. A coarse sanity gate: catches a
   fundamentally broken substrate even when no baseline file exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from Self_World.Python.genesis_client.protocol import PHASE_NAMES

from .baseline import CHEM_ORDER, CIRCADIAN_SENSITIVE, DEFAULT_BASELINES, Snapshot

# (warn_abs, fail_abs) per signal. Calibrated against repeated fresh
# captures, which are bit-identical when taken at the same circadian
# phase — so any drift above the warn band is real change, not noise.
_CHEM_WARN = 0.03
_CHEM_FAIL = 0.10
_CIRCADIAN_WARN = {"melatonin": 0.15, "dopamine": 0.05, "serotonin": 0.04, "histamine": 0.05}
_CIRCADIAN_FAIL = {"melatonin": 0.45, "dopamine": 0.12, "serotonin": 0.10, "histamine": 0.12}

_SCALAR_BANDS: dict[str, tuple[float, float]] = {
    "arousal": (0.05, 0.15),
    "valence": (0.05, 0.15),
    "global_tone": (0.05, 0.15),
    "plasticity_gate": (0.05, 0.15),
    "encoding_weight": (0.05, 0.15),
    "consolidation_weight": (0.05, 0.15),
    "retrieval_weight": (0.05, 0.15),
    "coupling_drift": (0.02, 0.08),
    "mean_receptor_sensitivity": (0.03, 0.10),
    "bdnf_effective": (0.05, 0.15),
    "cortisol_effective": (0.05, 0.15),
    "surprise_ema": (0.05, 0.20),
    "free_energy": (0.05, 0.20),
    "precision": (0.05, 0.20),
    "allostatic_load": (0.05, 0.20),
}

# Coarse sanity tolerances vs genetic defaults (no baseline file).
_SANITY_TOL = 0.12
# Per-chemical overrides for signals whose *resting* level legitimately
# sits off the genetic set-point — circadian phase, time awake, or the
# coupling equilibrium, not a broken substrate.
_SANITY_TOL_OVERRIDES = {
    "melatonin": 0.45,
    "dopamine": 0.12,
    "serotonin": 0.10,
    "histamine": 0.12,
    # Acetylcholine isn't circadian — it's Process-S-sensitive. The
    # basal forebrain's A1 suppression sags the cholinergic setpoint
    # as sleep pressure builds over a long unstimulated settle
    # (state::basal_forebrain), which is the designed physiology, not
    # a broken substrate. A ~0.14 sag over ~17 min of waking in the model
    # must not read as failure.
    "acetylcholine": 0.22,
    # Adenosine is Process S: level is the memory of time spent awake,
    # accumulated one-way from the ion layer's ATP-deficit/pump-work
    # drive (state::ions chemical_drive -> apply_ion_drive). It never
    # drains while awake, so "rest" after a long settle sits well above
    # the 0.20 genetic default — ~0.34 after 1000 s and still climbing.
    # That is sleep pressure doing its job, not drift.
    "adenosine": 0.25,
    # GABA's rest point is a coupling equilibrium, not the set-point:
    # the wake-side chemicals (DA, NE, ACh, histamine, orexin) pull it
    # below the 0.50 default until it settles ~0.30 — stable, not
    # drifting. The homeostatic force still owns the long-run anchor.
    "gaba": 0.25,
}
_SANITY_ZERO_CAP = 0.25  # cortisol/CRH rest near zero; above this is stress, not rest


@dataclass
class DriftEntry:
    """One compared field."""

    field: str
    baseline: float | str
    current: float | str
    delta: float | str
    severity: str  # "ok" | "warn" | "fail"


@dataclass
class DriftReport:
    """Full comparison outcome."""

    entries: list[DriftEntry] = field(default_factory=list)
    passed: bool = True

    @property
    def failures(self) -> list[DriftEntry]:
        """Entries with severity == fail."""
        return [e for e in self.entries if e.severity == "fail"]

    @property
    def warnings(self) -> list[DriftEntry]:
        """Entries with severity == warn."""
        return [e for e in self.entries if e.severity == "warn"]

    def summary_lines(self) -> list[str]:
        """Human-readable report lines."""
        lines = [
            f"drift check: {'PASS' if self.passed else 'FAIL'} "
            f"({len(self.failures)} fail, {len(self.warnings)} warn, "
            f"{len(self.entries)} fields)"
        ]
        for e in self.entries:
            if e.severity == "ok":
                continue
            lines.append(
                f"  [{e.severity.upper():<4}] {e.field}: "
                f"baseline={e.baseline} current={e.current} delta={e.delta}"
            )
        return lines


def _band(value: float, warn: float, fail: float) -> str:
    if abs(value) >= fail:
        return "fail"
    if abs(value) >= warn:
        return "warn"
    return "ok"


def _fmt(value: float) -> float:
    return round(value, 5)


def _ordered_chemicals(chemicals: dict[str, float]) -> list[str]:
    """Chemical names in protocol order, then any extras alphabetically.

    ``CHEM_ORDER`` is the wire order from ``protocol.CHEM_NAMES`` —
    reports read in the same sequence the daemon reports them, so a
    drift entry's position is stable across captures regardless of
    dict insertion order.
    """
    known = [name for name in CHEM_ORDER if name in chemicals]
    extras = sorted(name for name in chemicals if name not in CHEM_ORDER)
    return known + extras


def compare_snapshots(baseline: Snapshot, current: Snapshot) -> DriftReport:
    """Compare a fresh snapshot against a stored baseline."""
    report = DriftReport()

    # Provenance: when each capture was taken. A stale baseline is the
    # first suspect when levels drift — the report says so up front.
    report.entries.append(
        DriftEntry(
            field="baseline_captured_at_unix",
            baseline=_fmt(baseline.captured_at_unix),
            current=_fmt(current.captured_at_unix),
            delta=_fmt(current.captured_at_unix - baseline.captured_at_unix),
            severity="ok",
        )
    )

    for name in _ordered_chemicals(baseline.chemicals):
        base_val = baseline.chemicals[name]
        cur_val = current.chemicals.get(name)
        if cur_val is None:
            report.entries.append(
                DriftEntry(
                    field=f"chem.{name}",
                    baseline=base_val,
                    current="missing",
                    delta="missing",
                    severity="fail",
                )
            )
            continue
        delta = cur_val - base_val
        if name in CIRCADIAN_SENSITIVE:
            sev = _band(delta, _CIRCADIAN_WARN[name], _CIRCADIAN_FAIL[name])
        else:
            sev = _band(delta, _CHEM_WARN, _CHEM_FAIL)
        report.entries.append(
            DriftEntry(
                field=f"chem.{name}",
                baseline=_fmt(base_val),
                current=_fmt(cur_val),
                delta=_fmt(delta),
                severity=sev,
            )
        )

    for sig, (warn, fail) in _SCALAR_BANDS.items():
        base_sig = getattr(baseline, sig, None)
        cur_sig = getattr(current, sig, None)
        if base_sig is None or cur_sig is None:
            continue
        delta = cur_sig - base_sig
        report.entries.append(
            DriftEntry(
                field=sig,
                baseline=_fmt(base_sig),
                current=_fmt(cur_sig),
                delta=_fmt(delta),
                severity=_band(delta, warn, fail),
            )
        )

    # Phase must match exactly — a resting-phase flip means the
    # threshold classifier or the underlying dynamics moved.
    phase_sev = "ok" if baseline.phase == current.phase else "fail"
    base_phase = PHASE_NAMES.get(baseline.phase, str(baseline.phase))
    cur_phase = PHASE_NAMES.get(current.phase, str(current.phase))
    report.entries.append(
        DriftEntry(
            field="phase",
            baseline=base_phase,
            current=cur_phase,
            delta="changed" if phase_sev == "fail" else "same",
            severity=phase_sev,
        )
    )

    report.passed = not report.failures
    return report


def check_snapshot_vs_defaults(snapshot: Snapshot) -> DriftReport:
    """Coarse sanity gate: resting levels vs genetic set-points."""
    report = DriftReport()
    for name in _ordered_chemicals(DEFAULT_BASELINES):
        default = DEFAULT_BASELINES[name]
        cur = snapshot.chemicals.get(name)
        if cur is None:
            report.entries.append(
                DriftEntry(
                    field=f"chem.{name}",
                    baseline=default,
                    current="missing",
                    delta="missing",
                    severity="fail",
                )
            )
            continue
        if default == 0.0:
            # Stress hormones rest at zero; anything above the cap
            # means the capture was not actually at rest.
            sev = "ok" if cur <= _SANITY_ZERO_CAP else "fail"
            delta = cur
        else:
            tol = _SANITY_TOL_OVERRIDES.get(name, _SANITY_TOL)
            delta = cur - default
            sev = _band(delta, tol / 2.0, tol)
        report.entries.append(
            DriftEntry(
                field=f"chem.{name}",
                baseline=default,
                current=_fmt(cur),
                delta=_fmt(delta),
                severity=sev,
            )
        )
    if snapshot.coupling_drift >= 0.08:
        report.entries.append(
            DriftEntry(
                field="coupling_drift",
                baseline=0.0,
                current=_fmt(snapshot.coupling_drift),
                delta=_fmt(snapshot.coupling_drift),
                severity="fail",
            )
        )
    report.passed = not report.failures
    return report
