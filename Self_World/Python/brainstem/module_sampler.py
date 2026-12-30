"""Module sampler — statistical attribution of execution to brain parts.

Hardware telemetry can see which *process* is firing (per-lobe
telemetry), but not which *subsystem* inside the conscious process is
doing the work. This sampler closes that gap the way neuroscience
does: it doesn't declare which region is active, it *observes* where
execution lives.

A daemon thread samples ``sys._current_frames()`` at a fixed rate. A
thread is credited only when its *leaf* frame is executing Genesis
bytecode — under the GIL at most one thread runs at a time, so each
sample answers "which brain part is executing right now". Threads
parked in ``sleep``/``recv``/``join`` contribute nothing, exactly like
an idle region contributes nothing to an EEG trace: a C-level wait
pushes no Python frame, so a parked leaf sits on the same instruction
sample after sample, and a frame is credited only when it has moved
since the last tick. When the leaf is
inside ``genesis_client`` (an IPC call in flight), the sample is
credited to the deepest cognitive frame — the module that
initiated the call.

Because attribution follows the package layout — which already mirrors
her brain anatomy — it survives refactors, catches work nobody thought
to instrument (learner, inner life, speech, the sampler itself), and
can never drift from a hand-maintained stage table.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import threading
import time
from collections.abc import Callable

import Self_World.Python.genesis_client as genesis_client
from Self_World.Python.genesis_client.protocol import (
    MODULE_ATTENTION,
    MODULE_DREAMING,
    MODULE_EMOTION,
    MODULE_INTENTION,
    MODULE_LANGUAGE,
    MODULE_MEMORY,
    MODULE_METACOGNITION,
    MODULE_MOTOR,
    MODULE_REASONING,
    MODULE_SENSORY,
)
from Self_World.Python.genesis_client.threads import named_thread
from Self_World.Python.infrastructure.pulse import Pulse

logger = logging.getLogger(__name__)


def _package_root() -> str:
    """The directory holding the region packages — the whole-brain tree.

    This module lives inside a brain-region subpackage, so the
    region-tree root is the directory *above* its own package —
    ``Self_World/Python/`` in a checkout, the site root in an installed
    layout. Resolving through the imported package (rather
    than walking ``__file__`` parents for ``__init__.py``) makes it
    correct in both: a checkout wraps the regions in the world
    directory, an install does not — the filesystem walk used to stop
    at ``site-packages/brainstem`` and attribute nothing.
    """
    parts = __name__.split(".")
    # A ``World.Python.``-rooted import sees the regions as subpackages
    # of the world's Python root — anchor on ``World.Python``, whose
    # directory IS the region-tree root; a ``python.``-rooted import
    # anchors on ``python.<region>``; otherwise the first component
    # IS the region package.
    anchored_on_world_python = len(parts) > 2 and parts[1] == "Python"
    if anchored_on_world_python:
        anchor = ".".join(parts[:2])
    elif parts[0] == "python":
        anchor = ".".join(parts[:2])
    else:
        anchor = parts[0]
    pkg = sys.modules.get(anchor)
    if pkg is not None:
        path = getattr(pkg, "__path__", None)
        pkg_dir = path[0] if path else os.path.dirname(pkg.__file__ or "")
        # ``World.Python`` already is the region root — its parent is
        # the world dir, one level too far out. A region-package
        # anchor needs the parent step to reach the same root.
        return pkg_dir if anchored_on_world_python else os.path.dirname(pkg_dir)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


_PKG_DIR = _package_root()
_CLIENT_DIR = genesis_client.__path__[0]

# The three worlds are the checkout's package roots: the region tree
# (``_PKG_DIR``) is the self world — brain and chemicals; the inner
# and outer worlds sit beside it. Files under any of them attribute
# by the same directory tables — ``workstation/``,
# ``discord/``, and ``games/`` keep their manifest modules wherever
# their world is filed. In an
# installed layout the worlds collapse into one site root, which
# ``_PKG_DIR`` already covers.
# ``_PKG_DIR`` is ``<world>/Python`` in a checkout, so the checkout
# root — where the three world dirs live — is two levels up. In an
# installed layout ``_PKG_DIR`` is the site root itself and the world
# dirs below simply won't exist, leaving the ``[_PKG_DIR]`` fallback.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_PKG_DIR))
_WORLD_DIRS = [
    os.path.join(_PROJECT_ROOT, name) for name in ("Self_World", "Inner_World", "Outer_World")
]
_WORLD_DIRS = [d for d in _WORLD_DIRS if os.path.isdir(d)] or [_PKG_DIR]


def _sibling_dir(package: str) -> str | None:
    """Real directory of a support package in the checkout.

    The support packages (``infrastructure``, ``eval``) live inside
    ``Self_World/Python/`` beside the region tree in a checkout and inside
    the site root when installed, so the region-tree relpath alone
    cannot find them — resolving by import works in either layout.
    """
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, AttributeError, ValueError):
        return None
    if spec is None:
        return None
    if spec.submodule_search_locations:
        return os.path.abspath(spec.submodule_search_locations[0])
    if spec.origin:
        return os.path.dirname(os.path.abspath(spec.origin))
    return None


_INFRA_DIR = _sibling_dir("Self_World.Python.infrastructure")
_EVAL_DIR = _sibling_dir("eval")

# Subsystem directory → manifest module. The brain-region packages
# are the anatomical homes of their modules, so both the region
# directory name and any nested subsystem directory resolve here.
_DIR_MODULE = {
    "reasoning": MODULE_REASONING,
    "memory": MODULE_MEMORY,
    "concepts": MODULE_MEMORY,
    "perception": MODULE_SENSORY,
    "temporal_lobe": MODULE_SENSORY,
    "occipital_lobe": MODULE_SENSORY,  # vision — eye and visual stream
    "parietal_lobe": MODULE_SENSORY,
    "thalamus": MODULE_ATTENTION,  # relay/gate — attention switching
    "frontal_lobe": MODULE_INTENTION,  # executive / goal direction
    "basal_ganglia": MODULE_INTENTION,  # action selection
    "cerebellum": MODULE_MOTOR,
    "limbic_system": MODULE_EMOTION,
    "neurochemical": MODULE_EMOTION,
    "brainstem": MODULE_EMOTION,  # arousal / neurochemical regulation
    "hypothalamus": MODULE_EMOTION,  # homeostatic nuclei (VLPO, HPA, SCN)
    "insula": MODULE_EMOTION,  # interoceptive cortex — somatic markers
    "basal_forebrain": MODULE_EMOTION,  # ACh / adenosine source nuclei
    "sleep": MODULE_DREAMING,
    "tools": MODULE_INTENTION,
    "workstation": MODULE_REASONING,  # the model of the environment and other minds
    "discord": MODULE_SENSORY,  # the public channel — an ear
    "games": MODULE_REASONING,  # play in the outer environment
    "eval": MODULE_METACOGNITION,  # measuring herself
}

# Files inside infrastructure/ that attribute to something other
# than the default (metacognition — support systems).
_INFRA_FILE_MODULE = {
    "persistence.py": MODULE_MEMORY,
}

# Organism-level py-modules that live *beside* the region tree at the
# repository root (resolved by real path — in an installed layout they
# sit inside the site root and resolve by basename instead, so both
# ``_FILE_MODULE`` and this table name them).
_ROOT_FILE_MODULE: dict[str, int] = {}
for _root_name, _root_mod in (
    ("mind", MODULE_METACOGNITION),  # the assembled organ
    ("turn", MODULE_METACOGNITION),  # one turn across regions — orchestration
    ("genesis_cli", MODULE_METACOGNITION),  # launcher / body rebirth watcher
    ("commitment", MODULE_INTENTION),  # boundary machinery — volition's digitizer
    ("discord.feed", MODULE_SENSORY),  # the public channel — an ear
):
    try:
        _spec = importlib.util.find_spec(_root_name)
    except (ImportError, AttributeError, ValueError):
        _spec = None
    if _spec is not None and _spec.origin:
        _ROOT_FILE_MODULE[os.path.abspath(_spec.origin)] = _root_mod

# Individual module files → manifest module. Checked before the
# directory table so a file that belongs to one brain part attributes
# to that part wherever it is filed — several of these now live
# inside a brain-region package rather than at the package root.
_FILE_MODULE = {
    "abstract_reasoning.py": MODULE_REASONING,
    "acquisition.py": MODULE_LANGUAGE,
    "answer_composer.py": MODULE_LANGUAGE,
    "assessment.py": MODULE_METACOGNITION,
    "attention.py": MODULE_ATTENTION,
    "base.py": MODULE_LANGUAGE,
    "brain_waves.py": MODULE_METACOGNITION,
    "canvas.py": MODULE_MOTOR,
    "cognitive_map.py": MODULE_MEMORY,
    "commitment.py": MODULE_INTENTION,
    "comprehension.py": MODULE_LANGUAGE,
    "concept_learner.py": MODULE_LANGUAGE,
    "composer.py": MODULE_METACOGNITION,
    "conversation.py": MODULE_LANGUAGE,
    "discord.feed.py": MODULE_SENSORY,
    "discord_ear.py": MODULE_SENSORY,
    "dual.py": MODULE_MEMORY,
    "emotional_regulator.py": MODULE_EMOTION,
    "emotion.py": MODULE_EMOTION,
    "executive.py": MODULE_INTENTION,
    "figurative.py": MODULE_LANGUAGE,
    "flow.py": MODULE_LANGUAGE,
    "generator.py": MODULE_LANGUAGE,
    "genesis_cli.py": MODULE_METACOGNITION,
    "global_workspace.py": MODULE_ATTENTION,
    "grammar.py": MODULE_LANGUAGE,
    "graph_walk.py": MODULE_LANGUAGE,
    "growth_ledger.py": MODULE_METACOGNITION,
    "identity.py": MODULE_METACOGNITION,
    "improvement.py": MODULE_METACOGNITION,
    "introspection.py": MODULE_METACOGNITION,
    "journal.py": MODULE_METACOGNITION,
    "learning.py": MODULE_METACOGNITION,
    "memory_store.py": MODULE_MEMORY,
    "meta_cognitive_router.py": MODULE_METACOGNITION,
    "mind.py": MODULE_METACOGNITION,
    "module_sampler.py": MODULE_METACOGNITION,
    "morphology.py": MODULE_LANGUAGE,
    "mtl_bridge.py": MODULE_MEMORY,
    "narrative.py": MODULE_METACOGNITION,
    "optic_nerve.py": MODULE_SENSORY,
    "plasticity.py": MODULE_MEMORY,
    "pragmatics.py": MODULE_LANGUAGE,
    "proposals.py": MODULE_METACOGNITION,
    "prosody.py": MODULE_LANGUAGE,
    "question_composer.py": MODULE_LANGUAGE,
    "question_handler.py": MODULE_LANGUAGE,
    "response_styler.py": MODULE_LANGUAGE,
    "saliency.py": MODULE_ATTENTION,
    "self_inquiry.py": MODULE_METACOGNITION,
    "self_model.py": MODULE_METACOGNITION,
    "self_monitor.py": MODULE_LANGUAGE,
    "semantic_grounding.py": MODULE_LANGUAGE,
    "wake_cycle.py": MODULE_DREAMING,
    "speech.py": MODULE_MOTOR,
    "statistical_learner.py": MODULE_LANGUAGE,
    "status.py": MODULE_METACOGNITION,
    "stdp.py": MODULE_MEMORY,
    "synapses.py": MODULE_MEMORY,
    "system_monitor.py": MODULE_METACOGNITION,
    "thought_composer.py": MODULE_LANGUAGE,
    "thoughts.py": MODULE_METACOGNITION,
    "field_probe.py": MODULE_SENSORY,
    "field_audio.py": MODULE_SENSORY,
    "topic_resolver.py": MODULE_LANGUAGE,
    "turn.py": MODULE_METACOGNITION,
    "user_profile.py": MODULE_METACOGNITION,
    "voice.py": MODULE_LANGUAGE,
    "vision.py": MODULE_SENSORY,  # the mathematical eye + scene readout
    "visual_cortex.py": MODULE_SENSORY,  # the learned ventral stream
    "vocabulary.py": MODULE_LANGUAGE,
    "volition.py": MODULE_INTENTION,
    "vq_codebook.py": MODULE_MEMORY,
    "wordnet_dictionary.py": MODULE_MEMORY,
    "_wake.py": MODULE_METACOGNITION,
}


def _is_outside(path: str, base: str) -> bool:
    """True when ``path`` is not inside ``base``.

    ``relpath`` answers ".." for the base's parent and for every
    ancestor above it — but a *sibling whose name begins with dots*
    (``..cache/``, ``..hidden/x.py``) also relpaths to a string
    starting with ".." while still being a legitimate in-tree file.
    Only an exact ``..`` or a ``../`` prefix means outside.
    """
    rel = os.path.relpath(path, base)
    return rel == os.pardir or rel.startswith(os.pardir + os.sep)


def _module_of_filename(filename: str) -> int | None:
    """Resolve a code filename to a manifest module, or None."""
    rel = None
    for _wd in _WORLD_DIRS:
        if _is_outside(filename, _wd):
            continue
        rel = os.path.relpath(filename, _wd)
        break
    if rel is None:
        # Outside every world: the support packages and the
        # organism-level root modules, resolved by their own anchors.
        # They sit inside the worlds in a checkout and inside the
        # site root when installed, so they only reach this branch in
        # the checkout layout.
        if _INFRA_DIR and not _is_outside(filename, _INFRA_DIR):
            return _INFRA_FILE_MODULE.get(os.path.basename(filename), MODULE_METACOGNITION)
        if _EVAL_DIR and not _is_outside(filename, _EVAL_DIR):
            return MODULE_METACOGNITION
        return _ROOT_FILE_MODULE.get(os.path.abspath(filename))
    parts = rel.split(os.sep)
    if parts[0] in ("Python", "python") and len(parts) > 1:
        # The checkout files the worlds' Python trees one level down
        # (``World/Python/<region>/x.py``), and an install can keep a
        # ``python`` namespace package — look one level deeper for the
        # region either way.
        parts = parts[1:]
    if len(parts) == 1:
        return _FILE_MODULE.get(parts[0])
    # A named module file keeps its own attribution even when it is
    # filed inside a brain-region package.
    per_file = _FILE_MODULE.get(parts[-1])
    if per_file is not None:
        return per_file
    # The immediate directory names the module's home — a subsystem
    # filed inside a brain-region package (frontal_lobe/reasoning/)
    # still attributes to its own function, not the host region's.
    module = _DIR_MODULE.get(parts[-2]) if len(parts) > 1 else None
    if module is None:
        module = _DIR_MODULE.get(parts[0])
    if module is None and parts[0] == "infrastructure":
        return _INFRA_FILE_MODULE.get(parts[-1], MODULE_METACOGNITION)
    return module


def _module_for_frame(frame) -> int | None:
    """Attribute a thread's stack to a manifest module.

    Leaf in the region tree → that subsystem's module. Leaf inside
    genesis_client (IPC in flight) → the deepest cognitive
    frame, the module that initiated the call. Anything else → None
    (thread parked in stdlib — no Genesis code executing).
    """
    filename = frame.f_code.co_filename
    # Pseudo-filenames ("<frozen importlib._bootstrap>", "<string>")
    # and empty names are not paths — relpath raises "no path
    # specified" on them. They can never attribute to a module.
    if not filename or filename.startswith("<"):
        return None
    leaf_mod = _module_of_filename(filename)
    if leaf_mod is not None:
        return leaf_mod
    if not _is_outside(filename, _CLIENT_DIR):
        # Leaf is inside the IPC client — the caller's subsystem owns it.
        f = frame.f_back
        while f is not None:
            mod = _module_of_filename(f.f_code.co_filename)
            if mod is not None:
                return mod
            f = f.f_back
    return None


class ModuleSampler:
    """Samples running threads and credits execution time to modules.

    ``credit`` is called as ``credit(module_id, seconds)`` — in the
    Mind this is ``_credit_module``, accumulating into the per-module
    work counter that the metronome normalizes into ``cpu_share`` for
    UPDATE_MODULE_STATUS / GET_LOBE_TELEMETRY.
    """

    SAMPLE_HZ = 25.0

    def __init__(self, credit: Callable[[int, float], None]) -> None:
        """Initialize the sampler with the callback receiving module-time credit."""
        self._credit = credit
        self._stop = Pulse()
        self._thread: threading.Thread | None = None
        # thread ident → (id of leaf frame, f_lasti) at the last
        # sample. An identical pair twice in a row means the leaf has
        # not advanced — the thread is parked in a C-level wait, not
        # executing.
        self._prev: dict[int, tuple[int, int]] = {}

    def start(self) -> None:
        """Start the sampling thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        # A restart must not inherit the last run's leaf positions —
        # a thread whose leaf happens to match a stale entry would be
        # skipped as "parked" on the first tick after restart.
        self._prev.clear()
        self._thread = named_thread("module-sampler", self._run, comm="g-sampler")
        self._thread.start()

    def stop(self) -> None:
        """Signal the sampling thread to exit and join it."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def _run(self) -> None:
        """Sample running frames until stopped, crediting real elapsed.

        The credited dt is the measured interval between samples, not
        the nominal period — ``Event.wait`` only promises to block *at
        least* that long, so crediting the nominal value systematically
        undercounts the wall time the sampled frames actually occupied.
        """
        interval = 1.0 / self.SAMPLE_HZ
        last = time.monotonic()
        while not self._stop.wait(interval):
            now = time.monotonic()
            try:
                self._sample(now - last)
            except Exception as e:  # noqa: BLE001 — telemetry must never kill the loop
                logger.debug(f"brainstem.module_sampler._sample: {e!r}")
            last = now

    def _sample(self, dt: float) -> None:
        """One sample tick: credit each *executing* thread's module dt.

        A thread is credited only when its leaf frame advanced since
        the previous sample — a different frame or a different
        instruction offset. C-level waits (``time.sleep``, a lock
        acquire, a blocking ``recv``) push no Python frame, so a
        parked thread keeps the identical leaf ``(frame, f_lasti)``
        for the whole wait — skipping it is what makes the
        docstring's "parked contributes nothing" actually true. The
        same shape covers long C-level compute (a big numpy call),
        which errs toward undercount — honest, and far smaller than
        crediting a 10 s park as 10 s of work.
        """
        current: dict[int, tuple[int, int]] = {}
        for ident, frame in sys._current_frames().items():
            leaf = (id(frame), frame.f_lasti)
            current[ident] = leaf
            if self._prev.get(ident) == leaf:
                continue  # leaf unmoved — parked, not executing
            module = _module_for_frame(frame)
            if module is not None:
                self._credit(module, dt)
        self._prev = current
