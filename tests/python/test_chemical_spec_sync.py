"""Python chemical specs stay synchronized with the Rust substrate.

Each neurochemical spec dataclass declares ``"All values synchronized
with Self_World/Rust/state/neurochemical.rs"``. This test is the reader that makes
that claim checkable: it parses the Rust constant tables and asserts
the Python spec fields still match. Descriptor fields with no Rust
counterpart (projections, receptors, roles, brain_waves, wave_sign,
max_impulse — the last is a Python-side transduction cap) are
exercised through the chemistry atlas instead.

The per-chemical spec modules live in their anatomical homes
(``Self_World/Rust/basal_ganglia/dopamine.rs``,
``Self_World/Rust/hypothalamus/cortisol.rs``, …) and are re-exported
through ``Self_World/Rust/neurochemical/mod.rs``. Each module is
located by its ``pub const NAME`` — the same identity the shared
state vector and the wire protocol use — so the test does not depend
on directory layout.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytest

from Self_World.Python import chemistry

REPO = Path(__file__).resolve().parents[2]
RUST_ROOT = REPO / "Self_World/Rust"
RUST_STATE = REPO / "Self_World/Rust/state/neurochemical.rs"

_FLOAT = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
_NAME_RE = re.compile(r'pub const NAME:\s*&str\s*=\s*"([^"]+)"')


@lru_cache(maxsize=1)
def _rust_files_by_chemical() -> dict[str, Path]:
    """Map chemical name → spec module, found by its ``NAME`` const."""
    out: dict[str, Path] = {}
    for path in RUST_ROOT.rglob("*.rs"):
        text = path.read_text()
        if "pub const INDEX" not in text:
            continue
        match = _NAME_RE.search(text)
        if match:
            out[match.group(1)] = path
    return out


def _rust_file(spec: Any) -> Path:
    files = _rust_files_by_chemical()
    path = files.get(spec.name)
    assert path is not None, f"no Rust spec module declares NAME = {spec.name!r}"
    return path


def _rust_const(path: Path, name: str) -> float | None:
    """Parse ``pub const NAME: f32 = <float>;`` (or [f32; 2] arrays)."""
    text = path.read_text()
    match = re.search(rf"pub const {name}\s*:\s*[^=]+?=\s*({_FLOAT})", text)
    return float(match.group(1)) if match else None


def _rust_pair(path: Path, name: str) -> tuple[float, float] | None:
    text = path.read_text()
    pair = rf"\[({_FLOAT}),\s*({_FLOAT})\]"
    match = re.search(rf"pub const {name}\s*:\s*\[f32;\s*2\]\s*=\s*{pair}", text)
    return (float(match.group(1)), float(match.group(2))) if match else None


def _specs_by_class() -> dict[str, Any]:
    """Spec instances keyed by class name, via the atlas sources."""
    import importlib

    from Self_World.Python import chemistry as chem

    out = {}
    for module_name, class_name in chem._SOURCES:
        cls = getattr(importlib.import_module(module_name), class_name)
        out[class_name] = cls()
    return out


# Python spec class names — the atlas (_SOURCES) is the authority on
# which (module, class) pairs exist; this list only names them for
# parametrization.
_CLASS_NAMES = (
    "Dopamine",
    "Serotonin",
    "Norepinephrine",
    "Acetylcholine",
    "GABA",
    "Glutamate",
    "Cortisol",
    "Oxytocin",
    "Endorphin",
    "Histamine",
    "Adenosine",
    "BDNF",
    "Endocannabinoid",
    "Vasopressin",
    "CRH",
    "Orexin",
    "Epinephrine",
    "Melatonin",
)


@pytest.mark.parametrize("class_name", _CLASS_NAMES)
def test_core_constants_match_rust(class_name: str) -> None:
    spec = _specs_by_class()[class_name]
    rust_file = _rust_file(spec)

    index = _rust_const(rust_file, "INDEX")
    assert index == spec.index, f"{class_name}.index"

    name = re.search(r'pub const NAME: &str = "([^"]+)"', rust_file.read_text())
    assert name is not None and name.group(1) == spec.name, f"{class_name}.name"

    baseline = _rust_const(rust_file, "BASELINE")
    assert baseline == spec.baseline, f"{class_name}.baseline"

    adaptation = _rust_const(rust_file, "RECEPTOR_ADAPTATION_MULTIPLIER")
    assert adaptation == spec.receptor_adaptation_multiplier, (
        f"{class_name}.receptor_adaptation_multiplier"
    )

    balance = _rust_pair(rust_file, "RECEPTOR_SUBTYPE_BALANCE")
    assert balance == tuple(spec.receptor_subtype_balance), f"{class_name}.receptor_subtype_balance"


def _state_const(name: str) -> float:
    """Parse ``pub const NAME: f32 = <float>;`` from state/neurochemical.rs."""
    match = re.search(rf"pub const {name}:\s*f32\s*=\s*({_FLOAT});", RUST_STATE.read_text())
    assert match, f"missing {name} in neurochemical.rs"
    return float(match.group(1))


def test_hpa_axis_constants_match_rust() -> None:
    """The cortisol spec's HPA kinetics mirror state/neurochemical.rs."""
    cortisol = chemistry.spec("cortisol")
    assert cortisol is not None

    assert _state_const("CORTISOL_CLEARANCE_RATE") == cortisol.clearance_rate
    assert _state_const("ACTH_APPROACH_RATE") == cortisol.acth_approach_rate
    assert _state_const("HPA_BASAL_DRIVE") == cortisol.hpa_basal_drive
    assert _state_const("HPA_CORTISOL_FEEDBACK_GAIN") == cortisol.hpa_cortisol_feedback_gain


# (class name, Python spec field, Rust const in state/neurochemical.rs)
# Every dynamics constant a Python spec declares must appear here —
# the spec docstrings claim synchronization, this table is what makes
# that claim checkable.
_DYNAMICS_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("Cortisol", "metabolic_decay_rate", "CORTISOL_METABOLIC_RATE"),
    ("Cortisol", "crh_to_acth_gain", "CRH_TO_ACTH_GAIN"),
    ("CRH", "metabolic_decay_rate", "CRH_METABOLIC_RATE"),
    ("Melatonin", "peak_level", "MELATONIN_PEAK_LEVEL"),
    ("Melatonin", "metabolic_decay_rate", "MELATONIN_METABOLIC_RATE"),
    ("Adenosine", "lower_asymptote", "ADENOSINE_LOWER_ASYMPTOTE"),
    ("Adenosine", "upper_asymptote", "ADENOSINE_UPPER_ASYMPTOTE"),
    ("Endorphin", "metabolic_decay_rate", "ENDORPHIN_METABOLIC_RATE"),
    ("Vasopressin", "metabolic_decay_rate", "VASOPRESSIN_METABOLIC_RATE"),
    ("Epinephrine", "metabolic_decay_rate", "EPINEPHRINE_METABOLIC_RATE"),
    ("Oxytocin", "metabolic_decay_rate", "OXYTOCIN_METABOLIC_RATE"),
)


@pytest.mark.parametrize("class_name,field,const_name", _DYNAMICS_FIELDS)
def test_declared_dynamics_match_rust(class_name: str, field: str, const_name: str) -> None:
    spec = _specs_by_class()[class_name]
    assert getattr(spec, field) == _state_const(const_name), f"{class_name}.{field} vs {const_name}"


def test_tick_params_match_specs() -> None:
    """NeuroTickParams::DEFAULT fields the Python specs declare."""
    specs = _specs_by_class()
    state = RUST_STATE.read_text()
    # Scope to the DEFAULT const — the same names appear as vector
    # fields elsewhere in the file with different values.
    default_block = re.search(r"pub const DEFAULT: Self = Self \{(.*?)\};", state, re.DOTALL)
    assert default_block, "missing NeuroTickParams::DEFAULT"
    block = default_block.group(1)

    def default_param(name: str) -> float:
        match = re.search(rf"{name}:\s*({_FLOAT})", block)
        assert match, f"missing {name} in NeuroTickParams::DEFAULT"
        return float(match.group(1))

    assert default_param("cortisol_max") == specs["Cortisol"].hard_clamp_max
    assert default_param("ne_max") == specs["Norepinephrine"].hard_clamp_max
    assert default_param("bdnf_recovery_rate") == specs["BDNF"].recovery_rate
    assert default_param("adenosine_accumulation_rate") == specs["Adenosine"].accumulation_rate
    assert default_param("adenosine_clearance_tau_hours") == specs["Adenosine"].clearance_tau_hours
    assert default_param("adenosine_activity_coupling") == specs["Adenosine"].activity_coupling
    assert default_param("ecb_activity_coupling") == specs["Endocannabinoid"].activity_coupling
    assert _state_const("ACH_DEGRADATION_RATE") == specs["Acetylcholine"].degradation_rate


def test_atlas_covers_the_whole_vector() -> None:
    """Every CHEM_* slot in the shared vector has a written spec."""
    from Self_World.Python.genesis_client.protocol import CHEM_NAMES

    atlas = chemistry.atlas()
    assert set(atlas) == set(CHEM_NAMES.values())
    assert len(atlas) == len(CHEM_NAMES)
