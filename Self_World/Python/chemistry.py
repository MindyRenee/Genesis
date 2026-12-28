"""Chemistry — the atlas of her neurochemical specs.

Every neurochemical is a frozen spec dataclass homed in the region
that owns its biology (``hypothalamus/cortisol.py``,
``limbic_system/endorphin.py``, …). Each spec declares the chemical's
index in the shared state vector, its role, the structures it acts
on, the receptors it binds, and the kinetic constants synchronized
with ``Self_World/Rust/state/neurochemical.rs`` and
``Self_World/Rust/neurochemical/``.

The dynamics live in Rust; these dataclasses are the written
description — this atlas is where that description is read. It
aggregates the specs lazily (region packages sit inside import
cycles, so nothing is imported until asked) and renders any one of
them as a plain dict for status surfaces and self-inquiry.

What ``level`` means everywhere in this atlas: every chemical's
level is **fractional receptor occupancy** — the fraction of the
effective receptor pool actually transducing signal — computed in
Rust from a physical concentration by each chemical's Hill
isotherm ``occ = C^h / (EC50^h + C^h)``. It is deliberately NOT a
normalized 0–1 concentration fraction: occupancy is bounded by
pharmacology, and each chemical's achievable band — the
``LEVEL_MIN``/``LEVEL_MAX`` pair in its
``Self_World/Rust/neurochemical/<name>.rs`` module — derives from
measured concentration extremes, not convention.
Baseline 0.35 for dopamine is ~35% occupancy — an engaged,
above-tonic set-point — while cortisol's 0.0 is a literal floor:
zero stress increment is a real physiological state. Read every
level as *how much of the receptor pool is engaged*, in that
chemical's own units and band; the concentration underneath is
Rust's business, never Python's.
"""

from __future__ import annotations

import importlib
from typing import Any

#: (module, class) for each of the 18 chemicals in the shared vector,
#: in CHEM_* index order — the same order the wire protocol and the
#: Rust state vector use.
_SOURCES: tuple[tuple[str, str], ...] = (
    ("Self_World.Python.basal_ganglia.dopamine", "Dopamine"),
    ("Self_World.Python.brainstem.serotonin", "Serotonin"),
    ("Self_World.Python.brainstem.norepinephrine", "Norepinephrine"),
    ("Self_World.Python.basal_forebrain.acetylcholine", "Acetylcholine"),
    ("Self_World.Python.basal_ganglia.gaba", "GABA"),
    ("Self_World.Python.frontal_lobe.glutamate", "Glutamate"),
    ("Self_World.Python.hypothalamus.cortisol", "Cortisol"),
    ("Self_World.Python.hypothalamus.oxytocin", "Oxytocin"),
    ("Self_World.Python.limbic_system.endorphin", "Endorphin"),
    ("Self_World.Python.hypothalamus.histamine", "Histamine"),
    ("Self_World.Python.basal_forebrain.adenosine", "Adenosine"),
    ("Self_World.Python.temporal_lobe.bdnf", "BDNF"),
    ("Self_World.Python.limbic_system.endocannabinoid", "Endocannabinoid"),
    ("Self_World.Python.hypothalamus.vasopressin", "Vasopressin"),
    ("Self_World.Python.hypothalamus.crh", "CRH"),
    ("Self_World.Python.hypothalamus.orexin", "Orexin"),
    ("Self_World.Python.brainstem.epinephrine", "Epinephrine"),
    ("Self_World.Python.hypothalamus.melatonin", "Melatonin"),
)

_cache: dict[str, Any] | None = None


def _load() -> dict[str, Any]:
    """Instantiate every spec once, keyed by chemical name."""
    global _cache
    if _cache is None:
        specs: dict[str, Any] = {}
        for module_name, class_name in _SOURCES:
            cls = getattr(importlib.import_module(module_name), class_name)
            spec = cls()
            specs[spec.name] = spec
        _cache = specs
    return _cache


def spec(name: str) -> Any | None:
    """The spec dataclass for a chemical name, or None."""
    if not isinstance(name, str):
        return None
    return _load().get(name.strip().lower())


def atlas() -> dict[str, Any]:
    """Every chemical spec, keyed by name — the full written atlas."""
    return dict(_load())


def names() -> list[str]:
    """All chemical names in shared-vector (CHEM_* index) order."""
    return list(_load())


def _optional_fields(spec: Any) -> dict[str, Any]:
    """The fields only some chemicals declare — each read literally
    so every spec field stays live for introspection; chemicals
    declare different subsets, so absent fields are skipped."""
    readers = (
        ("brain_waves", lambda s: list(s.brain_waves)),
        ("wave_sign", lambda s: s.wave_sign),
        ("max_impulse", lambda s: s.max_impulse),
        ("metabolic_decay_rate", lambda s: s.metabolic_decay_rate),
        ("clearance_rate", lambda s: s.clearance_rate),
        ("acth_approach_rate", lambda s: s.acth_approach_rate),
        ("hpa_cortisol_feedback_gain", lambda s: s.hpa_cortisol_feedback_gain),
        ("hpa_basal_drive", lambda s: s.hpa_basal_drive),
        ("crh_to_acth_gain", lambda s: s.crh_to_acth_gain),
        ("hard_clamp_max", lambda s: s.hard_clamp_max),
        ("peak_level", lambda s: s.peak_level),
        ("approach_rate", lambda s: s.approach_rate),
        ("degradation_rate", lambda s: s.degradation_rate),
        ("accumulation_rate", lambda s: s.accumulation_rate),
        ("clearance_tau_hours", lambda s: s.clearance_tau_hours),
        ("lower_asymptote", lambda s: s.lower_asymptote),
        ("upper_asymptote", lambda s: s.upper_asymptote),
        ("recovery_rate", lambda s: s.recovery_rate),
        ("activity_coupling", lambda s: s.activity_coupling),
    )
    out: dict[str, Any] = {}
    for key, read in readers:
        try:
            out[key] = read(spec)
        except AttributeError:
            continue
    return out


def describe(spec: Any) -> dict[str, Any]:
    """One chemical's full written spec as a plain dict — every
    declared field, for status surfaces and self-inquiry."""
    return {
        "index": spec.index,
        "name": spec.name,
        "role": spec.role,
        "origin": list(spec.origin),
        "projections": list(spec.projections),
        "receptors": list(spec.receptors),
        "receptor_subtypes": list(spec.receptor_subtypes),
        "receptor_subtype_balance": list(spec.receptor_subtype_balance),
        "receptor_adaptation_multiplier": spec.receptor_adaptation_multiplier,
        "baseline": spec.baseline,
        "circadian_modifier": spec.circadian_modifier,
        "fields": _optional_fields(spec),
    }
