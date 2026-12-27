"""Python chemical specs stay synchronized with the Rust substrate.

Each neurochemical spec dataclass declares ``"All values synchronized
with src/state/neurochemical.rs"``. This test is the reader that makes
that claim checkable: it parses the Rust constant tables and asserts
the Python spec fields still match. Descriptor fields with no Rust
counterpart (projections, receptors, roles) are exercised through the
chemistry atlas instead.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from Self_World.Python import chemistry

REPO = Path(__file__).resolve().parents[2]
RUST_NEUROCHEMICAL = REPO / "Self_World/Rust/src/neurochemical"
RUST_STATE = REPO / "Self_World/Rust/src/state/neurochemical.rs"

# Python spec class → Rust module file stem (lowercased chemical name).
_MODULE_STEM = {
    "Dopamine": "dopamine",
    "Serotonin": "serotonin",
    "Norepinephrine": "norepinephrine",
    "Acetylcholine": "acetylcholine",
    "GABA": "gaba",
    "Glutamate": "glutamate",
    "Cortisol": "cortisol",
    "Oxytocin": "oxytocin",
    "Endorphin": "endorphin",
    "Histamine": "histamine",
    "Adenosine": "adenosine",
    "BDNF": "bdnf",
    "Endocannabinoid": "endocannabinoid",
    "Vasopressin": "vasopressin",
    "CRH": "crh",
    "Orexin": "orexin",
    "Epinephrine": "epinephrine",
    "Melatonin": "melatonin",
}

_FLOAT = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"


def _rust_const(path: Path, name: str) -> float | None:
    """Parse ``pub const NAME: f32 = <float>;`` (or [f32; 2] arrays)."""
    text = path.read_text()
    match = re.search(rf"pub const {name}\s*:\s*[^=]+=\s*({_FLOAT})", text)
    return float(match.group(1)) if match else None


def _rust_pair(path: Path, name: str) -> tuple[float, float] | None:
    text = path.read_text()
    pair = rf"\[({_FLOAT}),\s*({_FLOAT})\]"
    match = re.search(rf"pub const {name}\s*:\s*\[f32;\s*2\]\s*=\s*{pair}", text)
    return (float(match.group(1)), float(match.group(2))) if match else None


def _specs_by_class() -> dict[str, object]:
    """Spec instances keyed by class name, via the atlas sources."""
    import importlib

    from Self_World.Python import chemistry as chem

    out = {}
    for module_name, class_name in chem._SOURCES:
        cls = getattr(importlib.import_module(module_name), class_name)
        out[class_name] = cls()
    return out


@pytest.mark.parametrize("class_name", sorted(_MODULE_STEM))
def test_core_constants_match_rust(class_name: str) -> None:
    spec = _specs_by_class()[class_name]
    rust_file = RUST_NEUROCHEMICAL / f"{_MODULE_STEM[class_name]}.rs"
    assert rust_file.exists(), f"missing Rust spec for {class_name}"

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
    assert balance == tuple(spec.receptor_subtype_balance), (
        f"{class_name}.receptor_subtype_balance"
    )


def test_hpa_axis_constants_match_rust() -> None:
    """The cortisol spec's HPA kinetics mirror state/neurochemical.rs."""
    cortisol = chemistry.spec("cortisol")
    assert cortisol is not None
    state = RUST_STATE.read_text()

    def const(name: str) -> float:
        match = re.search(rf"pub const {name}: f32 = ({_FLOAT});", state)
        assert match, f"missing {name} in neurochemical.rs"
        return float(match.group(1))

    assert const("CORTISOL_CLEARANCE_RATE") == cortisol.clearance_rate
    assert const("ACTH_APPROACH_RATE") == cortisol.acth_approach_rate
    assert const("HPA_BASAL_DRIVE") == cortisol.hpa_basal_drive
    assert const("HPA_CORTISOL_FEEDBACK_GAIN") == cortisol.hpa_cortisol_feedback_gain


def test_tick_params_match_specs() -> None:
    """NeuroTickParams::DEFAULT fields the Python specs declare."""
    specs = _specs_by_class()
    state = RUST_STATE.read_text()
    # Scope to the DEFAULT const — the same names appear as vector
    # fields elsewhere in the file with different values.
    default_block = re.search(
        r"pub const DEFAULT: Self = Self \{(.*?)\};", state, re.DOTALL
    )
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
    assert (
        default_param("adenosine_clearance_tau_hours")
        == specs["Adenosine"].clearance_tau_hours
    )
    assert (
        default_param("adenosine_activity_coupling")
        == specs["Adenosine"].activity_coupling
    )
    assert (
        default_param("ecb_activity_coupling")
        == specs["Endocannabinoid"].activity_coupling
    )
    assert const_ach(specs) == specs["Acetylcholine"].degradation_rate


def const_ach(specs: dict[str, object]) -> float:
    state = RUST_STATE.read_text()
    match = re.search(r"pub const ACH_DEGRADATION_RATE: f32 = ([-+]?\d+(?:\.\d+)?);", state)
    assert match
    return float(match.group(1))


def test_atlas_covers_the_whole_vector() -> None:
    """Every CHEM_* slot in the shared vector has a written spec."""
    from Self_World.Python.genesis_client.protocol import CHEM_NAMES

    atlas = chemistry.atlas()
    assert set(atlas) == set(CHEM_NAMES.values())
    assert len(atlas) == len(CHEM_NAMES)
