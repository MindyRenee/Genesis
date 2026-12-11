"""The neurochemical mirror — Python words pinned to Rust math.

Every chemical model class under the brain packages is a *descriptor*:
a fact sheet whose values are synchronized with
``src/state/neurochemical.rs`` (the region's release equation, receptor
adaptation, and kinetics — math on the Rust side, words here). The
docstring on each class says so; this file makes the claim load-bearing.

The Rust side owns the dynamics. The Python side owns the vocabulary.
Nothing here recomputes the math — the mirror would double-apply it —
but when one side moves, the other must follow, and only a test that
reads both sources can see the drift. The constants are grepped from
``neurochemical.rs`` the way ``test_gear_sync`` greps ``tick.rs``: a
test that imports the Python field cannot catch the field going stale,
so the source of truth is read directly.

Wired here (every descriptor field a spec reader can consume):
``receptor_adaptation_multiplier``, ``receptor_subtype_balance``, the
per-chemical kinetics (degradation, metabolic, clearance, coupling,
asymptotes, thresholds), and the descriptive metadata pinned in
``test_api_surface`` (subtypes, origin, projections, role).
"""

from __future__ import annotations

import pathlib
import re

import pytest

# Rust variant name → the Python descriptor class that mirrors it.
# Literal on purpose: the table is the join key, and a moved class
# should fail loudly here, not silently resolve to the wrong mirror.
_SPEC_CLASSES = {
    "Dopamine": "basal_ganglia.dopamine.Dopamine",
    "Serotonin": "brainstem.serotonin.Serotonin",
    "Norepinephrine": "brainstem.norepinephrine.Norepinephrine",
    "Acetylcholine": "basal_forebrain.acetylcholine.Acetylcholine",
    "GABA": "basal_ganglia.gaba.GABA",
    "Glutamate": "frontal_lobe.glutamate.Glutamate",
    "Cortisol": "hypothalamus.cortisol.Cortisol",
    "Oxytocin": "hypothalamus.oxytocin.Oxytocin",
    "Endorphin": "limbic_system.endorphin.Endorphin",
    "Histamine": "hypothalamus.histamine.Histamine",
    "Adenosine": "basal_forebrain.adenosine.Adenosine",
    "BDNF": "temporal_lobe.bdnf.BDNF",
    "Endocannabinoid": "cerebellum.endocannabinoid.Endocannabinoid",
    "Vasopressin": "hypothalamus.vasopressin.Vasopressin",
    "CRH": "hypothalamus.crh.CRH",
    "Orexin": "hypothalamus.orexin.Orexin",
    "Epinephrine": "brainstem.epinephrine.Epinephrine",
    "Melatonin": "hypothalamus.melatonin.Melatonin",
}

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_NEURO_RS = (_ROOT / "src" / "state" / "neurochemical.rs").read_text(encoding="utf-8")


def _load(spec_path: str):
    module_name, class_name = spec_path.rsplit(".", 1)
    module = __import__(module_name, fromlist=[class_name])
    return getattr(module, class_name)()


def _match_arms(fn_name: str) -> dict[str, str]:
    """The ``Self::Variant => expr`` arms of one Rust matcher.

    Extracted by brace matching from the function's signature so a
    second matcher with the same arm names cannot bleed in.
    """
    sig = re.search(rf"fn {fn_name}\(self\) -> [\w:;<>\[\] ]+ \{{", _NEURO_RS)
    assert sig, f"{fn_name} not found in neurochemical.rs"
    depth = 0
    body = ""
    for ch in _NEURO_RS[sig.start():]:
        body += ch
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
    arms = {}
    for line in body.splitlines():
        m = re.match(r"\s*Self::(\w+) => (.*?),\s*(?://.*)?$", line)
        if m:
            arms[m.group(1)] = m.group(2).strip()
    return arms


def _rust_const(name: str) -> float:
    """One ``pub const NAME: f32 = value;`` from neurochemical.rs."""
    m = re.search(rf"pub const {name}: f32 = ([\d.e+-]+);", _NEURO_RS)
    assert m, f"{name} not found in neurochemical.rs"
    return float(m.group(1))


def _inline_literal(pattern: str) -> float:
    """A named inline literal, e.g. ``let upper_asymptote = 0.95;``."""
    m = re.search(pattern, _NEURO_RS)
    assert m, f"inline literal not found: {pattern}"
    return float(m.group(1))


def _param_default(name: str) -> float:
    """One ``name: value,`` line of NeuroTickParams::DEFAULT."""
    m = re.search(rf"^\s*{name}: ([\d.]+),", _NEURO_RS, re.MULTILINE)
    assert m, f"{name} default not found in neurochemical.rs"
    return float(m.group(1))


# ─── Receptor adaptation ────────────────────────────────────────────


def test_receptor_adaptation_multiplier_mirrors_rust() -> None:
    """Each descriptor's adaptation multiplier is the Rust matcher's arm.

    The multiplier scales the base adaptation rate for the three
    receptor-adaptation mechanisms (neurochemical.rs applies it at
    ``adaptation_rate * chem_id.receptor_adaptation_multiplier()``); the
    descriptor records the same spread as documentation-as-data.
    """
    arms = _match_arms("receptor_adaptation_multiplier")
    assert set(arms) == set(_SPEC_CLASSES), (
        "the Rust matcher and the Python mirror disagree on the chemical set: "
        f"rust-only={sorted(set(arms) - set(_SPEC_CLASSES))} "
        f"python-only={sorted(set(_SPEC_CLASSES) - set(arms))}"
    )
    for variant, spec_path in sorted(_SPEC_CLASSES.items()):
        spec = _load(spec_path)
        assert spec.receptor_adaptation_multiplier == float(arms[variant]), (
            f"{variant}: descriptor says {spec.receptor_adaptation_multiplier}, "
            f"neurochemical.rs says {arms[variant]}"
        )


def test_receptor_subtype_balance_mirrors_rust() -> None:
    """Each descriptor's subtype balance is the Rust matcher's arm.

    ``default_receptor_subtypes`` returns ``[f32; 2]`` — the D1/D2,
    5-HT1A/2A, OX1R/OX2R, alpha/beta-AR, MT1/MT2 balances; the
    descriptor's ``receptor_subtype_balance`` records the same pair.
    """
    arms = _match_arms("default_receptor_subtypes")
    for variant, spec_path in sorted(_SPEC_CLASSES.items()):
        spec = _load(spec_path)
        rust = arms.get(variant)
        if rust is None:  # the `_ => [1.0, 1.0]` catch-all
            rust = "[1.0, 1.0]"
        expected = tuple(float(x) for x in re.findall(r"[\d.]+", rust))
        assert len(expected) == 2, f"{variant}: unparsable arm {rust!r}"
        assert tuple(spec.receptor_subtype_balance) == expected, (
            f"{variant}: descriptor says {spec.receptor_subtype_balance}, "
            f"neurochemical.rs says {expected}"
        )


# ─── Per-chemical kinetics ──────────────────────────────────────────


def test_acetylcholine_degradation_mirrors_rust() -> None:
    """ACh's excess-degradation rate is ACH_DEGRADATION_RATE."""
    spec = _load(_SPEC_CLASSES["Acetylcholine"])
    assert spec.degradation_rate == _rust_const("ACH_DEGRADATION_RATE")


def test_cortisol_kinetics_mirror_rust() -> None:
    """Cortisol's metabolic leak, nonlinear clearance, and HPA feedback.

    The feedback is a dimensionless gain applied against
    ACTH_APPROACH_RATE (``cort_eff × gain × rate × dt``) — the Rust
    comment explains why an absolute per-tick rate was abandoned.
    """
    spec = _load(_SPEC_CLASSES["Cortisol"])
    assert spec.metabolic_decay_rate == _rust_const("CORTISOL_METABOLIC_RATE")
    assert spec.clearance_rate == _rust_const("CORTISOL_CLEARANCE_RATE")
    assert spec.hpa_feedback_gain == _rust_const("HPA_CORTISOL_FEEDBACK_GAIN")


def test_crh_metabolic_decay_mirrors_rust() -> None:
    """CRH's metabolic decay is CRH_METABOLIC_RATE (the fast portal
    component, t½ ≈ 6 min)."""
    spec = _load(_SPEC_CLASSES["CRH"])
    assert spec.metabolic_decay_rate == _rust_const("CRH_METABOLIC_RATE")


def test_melatonin_kinetics_mirror_rust() -> None:
    """Melatonin's clearance rate and the 0.80 nocturnal peak.

    The peak is written into the secretion rate's calibration
    (``R = 0.80 · k_clear``); the approach to steady state runs through
    the metabolic rate itself — the old standalone approach rate was
    superseded (neurochemical.rs records why).
    """
    spec = _load(_SPEC_CLASSES["Melatonin"])
    assert spec.metabolic_rate == _rust_const("MELATONIN_METABOLIC_RATE")
    assert spec.peak_level == _inline_literal(
        r"MELATONIN_SECRETION_RATE: f32 = ([\d.]+) \* MELATONIN_METABOLIC_RATE"
    )


def test_adenosine_kinetics_mirror_rust() -> None:
    """The two-process sleep-pressure constants, both sides of one law.

    Rise: ``r' = accumulation_rate · (1 + activity_coupling · arousal)
    · drowsy_factor`` toward the 0.95 upper asymptote. Fall: first-order
    clearance with τ = clearance_tau_hours toward the 0.20 lower
    asymptote (the baseline never moves).
    """
    spec = _load(_SPEC_CLASSES["Adenosine"])
    assert spec.accumulation_rate == _param_default("adenosine_accumulation_rate")
    assert spec.clearance_tau_hours == _param_default("adenosine_clearance_tau_hours")
    assert spec.activity_coupling == _param_default("adenosine_activity_coupling")
    assert spec.upper_asymptote == _inline_literal(
        r"let upper_asymptote = ([\d.]+);"
    )
    assert spec.lower_asymptote == _inline_literal(
        r"let lower_asymptote = ([\d.]+);"
    )


def test_endocannabinoid_activity_coupling_mirrors_rust() -> None:
    """eCB synthesis scales with activity via ecb_activity_coupling."""
    spec = _load(_SPEC_CLASSES["Endocannabinoid"])
    assert spec.activity_coupling == _param_default("ecb_activity_coupling")


def test_orexin_narcolepsy_threshold_mirrors_rust() -> None:
    """Below 0.10 orexin, histamine is pulled down — the cataplexy force."""
    spec = _load(_SPEC_CLASSES["Orexin"])
    assert spec.narcolepsy_threshold == _inline_literal(
        r"let narcolepsy_force = \(([\d.]+) - orexin_level\)"
    )


# ─── The mirror is complete ─────────────────────────────────────────


@pytest.mark.parametrize("spec_path", sorted(_SPEC_CLASSES.values()))
def test_every_descriptor_declares_the_mirrored_fields(spec_path: str) -> None:
    """Every chemical model carries the full mirrored fact sheet.

    A descriptor missing a field would silently drop out of the parity
    checks above; this pin keeps the sheet complete so the mirror stays
    total — every value a spec reader can consume is present.
    """
    spec = _load(spec_path)
    assert spec.baseline is not None
    assert spec.max_impulse is not None
    assert spec.receptor_adaptation_multiplier is not None
    assert isinstance(spec.receptor_subtypes, tuple) and len(spec.receptor_subtypes) == 2
    assert all(isinstance(s, str) and s for s in spec.receptor_subtypes)
    assert len(spec.receptor_subtype_balance) == 2
    assert isinstance(spec.origin, tuple) and spec.origin
    assert isinstance(spec.projections, tuple) and spec.projections
    assert isinstance(spec.receptors, tuple) and spec.receptors
    assert isinstance(spec.brain_waves, tuple) and spec.brain_waves
    assert isinstance(spec.circadian_modifier, str) and spec.circadian_modifier
    assert isinstance(spec.role, str) and spec.role
