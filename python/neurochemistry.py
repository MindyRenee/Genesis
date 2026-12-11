"""Neurochemical spec registry — the organism's chemical fact sheet.

Every modulatory chemical carries a descriptor dataclass in its
region package (``basal_ganglia.dopamine.Dopamine`` and kin): a
frozen record synchronized with ``src/state/neurochemical.rs`` —
the release equation, receptor adaptation, and kinetics are math on
the Rust side; the descriptor is the vocabulary side, the words a
spec reader can consume (receptors it signals through, projections,
circadian rule, role).

This module is the join: ``CHEM_*`` id → descriptor instance. The
wave transduction reads ``brain_waves``/``max_impulse`` off its
peptide subset; introspection reads the whole sheet — receptors,
subtypes, circadian modifier, role — so the chemical set's declared
pharmacology is data, not scattered literals.

The descriptor set is pinned to the Rust chemical table by
``python/tests/test_neuro_mirror.py`` — when one side moves, the
other must follow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from basal_forebrain.acetylcholine import Acetylcholine
from basal_forebrain.adenosine import Adenosine
from basal_ganglia.dopamine import Dopamine
from basal_ganglia.gaba import GABA
from brainstem.epinephrine import Epinephrine
from brainstem.norepinephrine import Norepinephrine
from brainstem.serotonin import Serotonin
from cerebellum.endocannabinoid import Endocannabinoid
from frontal_lobe.glutamate import Glutamate
from hypothalamus.cortisol import Cortisol
from hypothalamus.crh import CRH
from hypothalamus.histamine import Histamine
from hypothalamus.melatonin import Melatonin
from hypothalamus.orexin import Orexin
from hypothalamus.oxytocin import Oxytocin
from hypothalamus.vasopressin import Vasopressin
from limbic_system.endorphin import Endorphin
from temporal_lobe.bdnf import BDNF

from genesis_client.protocol import (
    CHEM_ACETYLCHOLINE,
    CHEM_ADENOSINE,
    CHEM_BDNF,
    CHEM_CORTISOL,
    CHEM_CRH,
    CHEM_DOPAMINE,
    CHEM_ENDOCANNABINOID,
    CHEM_ENDORPHIN,
    CHEM_EPINEPHRINE,
    CHEM_GABA,
    CHEM_GLUTAMATE,
    CHEM_HISTAMINE,
    CHEM_MELATONIN,
    CHEM_NOREPINEPHRINE,
    CHEM_OREXIN,
    CHEM_OXYTOCIN,
    CHEM_SEROTONIN,
    CHEM_VASOPRESSIN,
)


@dataclass(frozen=True)
class ChemicalSpec:
    """One chemical's declared fact sheet, keyed by its body id."""

    chem_id: int
    spec: Any  # heterogeneous per-chemical descriptor dataclass


#: Every chemical descriptor, indexed by its ``CHEM_*`` id — the same
#: order ``src/state/neurochemical.rs`` declares its enum. The tuple
#: is the registry; ``spec_for``/``all_specs`` are the read surface.
_SPECS: tuple[ChemicalSpec, ...] = (
    ChemicalSpec(CHEM_DOPAMINE, Dopamine()),
    ChemicalSpec(CHEM_SEROTONIN, Serotonin()),
    ChemicalSpec(CHEM_NOREPINEPHRINE, Norepinephrine()),
    ChemicalSpec(CHEM_ACETYLCHOLINE, Acetylcholine()),
    ChemicalSpec(CHEM_GABA, GABA()),
    ChemicalSpec(CHEM_GLUTAMATE, Glutamate()),
    ChemicalSpec(CHEM_CORTISOL, Cortisol()),
    ChemicalSpec(CHEM_OXYTOCIN, Oxytocin()),
    ChemicalSpec(CHEM_ENDORPHIN, Endorphin()),
    ChemicalSpec(CHEM_HISTAMINE, Histamine()),
    ChemicalSpec(CHEM_ADENOSINE, Adenosine()),
    ChemicalSpec(CHEM_BDNF, BDNF()),
    ChemicalSpec(CHEM_ENDOCANNABINOID, Endocannabinoid()),
    ChemicalSpec(CHEM_VASOPRESSIN, Vasopressin()),
    ChemicalSpec(CHEM_CRH, CRH()),
    ChemicalSpec(CHEM_OREXIN, Orexin()),
    ChemicalSpec(CHEM_EPINEPHRINE, Epinephrine()),
    ChemicalSpec(CHEM_MELATONIN, Melatonin()),
)

_BY_ID: dict[int, ChemicalSpec] = {entry.chem_id: entry for entry in _SPECS}


def spec_for(chem_id: int) -> ChemicalSpec | None:
    """The spec entry for a ``CHEM_*`` id, or ``None`` if unknown."""
    return _BY_ID.get(chem_id)


def all_specs() -> tuple[ChemicalSpec, ...]:
    """Every registered chemical spec, in ``CHEM_*`` id order."""
    return _SPECS


def spec_sheet() -> list[dict[str, object]]:
    """The full pharmacology sheet as plain data — for introspection.

    Each entry carries the descriptor's declared metadata: name,
    baseline, receptors and subtypes it signals through, projections,
    circadian rule, and role. Kinetics fields (degradation, coupling,
    thresholds) stay on the descriptor — they mirror Rust constants
    and are pinned by ``test_neuro_mirror``, not rendered here.
    """
    sheet: list[dict[str, object]] = []
    for entry in all_specs():
        spec = entry.spec
        sheet.append(
            {
                "chem_id": entry.chem_id,
                "name": spec.name,
                "baseline": spec.baseline,
                "role": spec.role,
                "receptors": list(spec.receptors),
                "receptor_subtypes": list(spec.receptor_subtypes),
                "receptor_subtype_balance": list(spec.receptor_subtype_balance),
                "origin": list(spec.origin),
                "projections": list(spec.projections),
                "brain_waves": list(spec.brain_waves),
                "circadian_modifier": spec.circadian_modifier,
            }
        )
    return sheet
