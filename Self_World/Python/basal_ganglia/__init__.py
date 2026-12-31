"""Basal ganglia — action selection, reinforcement learning, and motor control.

The basal ganglia are a group of subcortical nuclei critical for
action selection, habit formation, and reinforcement learning. They
receive input from the cortex and thalamus, process it through
direct/indirect pathways, and output back to the cortex via the thalamus.

Key structures:
    - Striatum (input nucleus):
      * Caudate nucleus — cognitive loops, goal-directed behavior
      * Putamen — motor loops, procedural learning
      * Nucleus accumbens (ventral striatum) — reward, motivation
    - Globus pallidus (internal GPi, external GPe) — output nuclei
    - Subthalamic nucleus (STN) — hyperdirect pathway
    - Substantia nigra:
      * Pars compacta (SNc) — dopamine source (VTA for ventral)
      * Pars reticulata (SNr) — output nucleus

The concrete selector is implemented in :mod:`basal_ganglia`. The
reinforcement learner (``td.py``) and the action–outcome loop
(``action_feedback.py``) live in this package, alongside
``volition.py`` (urge handling and voluntary action selection — the
mind's Go/NoGo read of the same dopamine signal) and the
``dopamine.py``/``gaba.py`` chemical descriptors synchronized with
``Self_World/Rust/state/neurochemical.rs``. The procedural-memory components
remain shared subsystems homed in ``memory``.

════════════════════════════════════════════════════════════════════════
MATHEMATICAL FOUNDATION: DIRECT/INDIRECT PATHWAYS
════════════════════════════════════════════════════════════════════════

The basal ganglia implement action selection through parallel direct
and indirect pathways:

Direct pathway (facilitates movement):
    Cortex → Striatum (D1 MSNs) → GPi/SNr (inhibition) → Thalamus (disinhibition) → Cortex
    Dopamine (D1 receptors) enhances this pathway → Go signal

Indirect pathway (suppresses movement):
    Cortex → Striatum (D2 MSNs) → GPe (inhibition) → STN (disinhibition)
        → GPi/SNr (excitation) → Thalamus (inhibition) → Cortex
    Dopamine (D2 receptors) inhibits this pathway → No-Go signal

Hyperdirect pathway (rapid global suppression):
    Cortex → STN → GPi/SNr → Thalamus (inhibition) → Cortex

Dopamine from SNc/VTA modulates the balance:
    - High dopamine: direct pathway enhanced, indirect suppressed → movement facilitation
    - Low dopamine: direct suppressed, indirect enhanced → bradykinesia (Parkinson's)

════════════════════════════════════════════════════════════════════════
MATHEMATICAL FOUNDATION: THE ACTION–OUTCOME LOOP
════════════════════════════════════════════════════════════════════════

The striatum learns action→outcome associations: begin records an
action and the state Genesis predicts it will produce; observe
records the independently observed post-action state (never by
copying the intended outcome), computes a structured discrepancy,
updates the learned action model, and diagnoses likely causes. The
reward shaping that drives the value update:

    ok=True (any discrepancy)  +1.0 − 0.4 · |discrepancy|
    failure (ordinary cause)   −0.5 − 0.3 · |discrepancy|
    failure (terminal cause)   −1.0
    failure (waitable cause)   −0.4
    unscored observation       +0.5 − |discrepancy|
    final reward clamped to    [−1.0, +1.0]

    where:
        discrepancy = weighted field distance between predicted and
                      observed post-action state, [0, 1] — missing
                      fields count half weight, compared fields are
                      weighted by ``_FIELD_WEIGHTS``

Successes whose outcome differed from the prediction are worth less
than exact matches (the discrepancy-weighted terms), so the action
model — not just the value — is what gets trained. Repeated failures
of the same action in the same context are diagnosed into a causal
hypothesis (model_repeated_failure) instead of being retried blind.

In Genesis: basal_ganglia/action_feedback.py ActionFeedback
implements the loop; ActionPrediction, Discrepancy, ActionRevision,
and CausalHypothesis are its records.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .basal_ganglia import ActionBid, BasalGanglia, SelectionResult

# Members load lazily: the worlds sit inside import cycles, so an eager
# import here would deadlock the graph the first time any submodule is
# touched. ``__getattr__`` resolves each exported name to the submodule
# that defines it on first access; the TYPE_CHECKING block above keeps
# the same names visible to static checkers.

# exported name -> (module, attribute defined there)
_EXPORTS: dict[str, tuple[str, str]] = {
    "ActionBid": ("Self_World.Python.basal_ganglia.basal_ganglia", "ActionBid"),
    "BasalGanglia": ("Self_World.Python.basal_ganglia.basal_ganglia", "BasalGanglia"),
    "SelectionResult": ("Self_World.Python.basal_ganglia.basal_ganglia", "SelectionResult"),
}


def __getattr__(name: str) -> Any:  # noqa: V103 — PEP 562 lazy-import hook
    """Resolve an exported name or ``pkg.module`` on first access."""
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attr)
        globals()[name] = value
        return value
    try:
        module = importlib.import_module(f"{__name__}.{name}")
    except ModuleNotFoundError as error:
        if error.name != f"{__name__}.{name}":
            raise
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    globals()[name] = module
    return module


def __dir__() -> list[str]:
    """Expose the lazy members to ``dir()`` without importing them."""
    return sorted(set(globals()) | set(__all__) | set(_EXPORTS))


__all__ = [
    "ActionBid",
    "BasalGanglia",
    "SelectionResult",
]
