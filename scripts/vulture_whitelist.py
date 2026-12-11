"""Vulture whitelist — names that are alive but invisible to static scan.

Vulture cannot see dynamic dispatch, protocol hooks, or pytest's
fixture machinery. The names below are referenced through those
mechanisms; listing them here keeps the dead-code scan honest without
touching the live code. Everything in this file has a comment saying
*how* it is reached — a name whose mechanism disappears should leave
this file too.

Run the scan as::

    vulture python/ genesis_client/ infrastructure/ eval/ \\
        *.py scripts/*.py scripts/vulture_whitelist.py --min-confidence 60
"""

from __future__ import annotations

# ─── Dynamic dispatch by constructed name ────────────────────────────
# volition.py::_run_volition_episode — `getattr(self, f"_perform_{kind}")`
# dispatches every intention kind to its episode handler.
from basal_ganglia.volition import VolitionMixin as _VolitionMixin

_VolitionMixin._perform_learn
_VolitionMixin._perform_learn_code
_VolitionMixin._perform_act
_VolitionMixin._perform_research
_VolitionMixin._perform_speech
_VolitionMixin._perform_reach_out
_VolitionMixin._perform_look
_VolitionMixin._perform_meditate
_VolitionMixin._perform_create
_VolitionMixin._perform_introspect
_VolitionMixin._perform_self_mission

# ─── Standard-library protocol hooks ─────────────────────────────────
# html.parser.HTMLParser overrides (tools/web_search.py::_TextExtractor).
from tools.web_search import _TextExtractor as _TextExtractor

_TextExtractor.handle_starttag
_TextExtractor.handle_startendtag
_TextExtractor.handle_endtag
_TextExtractor.handle_data

# http.server.BaseHTTPRequestHandler overrides
# (parietal_lobe/arc_phone_bridge.py — the phone bridge's JSON API).
from parietal_lobe.arc_phone_bridge import _ArcRequestHandler as _ArcRequestHandler

_ArcRequestHandler.do_GET
_ArcRequestHandler.do_POST
_ArcRequestHandler.do_DELETE
_ArcRequestHandler.log_message

# torch.nn.Module repr hook (temporal_lobe/light_cone_torch.py).
from temporal_lobe.light_cone_torch import LightConeTorch as _LightConeTorch

_LightConeTorch.extra_repr

# Module __dir__ protocol (python/__init__.py — dir(module) support).
import python as _genesis_pkg

_genesis_pkg.__dir__

# sounddevice callback signature — `time_info` is part of the
# PortAudio callback contract even when the block loop ignores it.
from brainstem.field_audio import FieldListener as _FieldListener

_FieldListener._on_block

# Context-manager protocol — __exit__ receives the exception triple
# whether or not the body inspects it.
from genesis_client.client import GenesisClient as _GenesisClient

_GenesisClient.__exit__
# The terminal tier of the retention ladder — the daemon command the
# client mirrors. The mind measures verdicts and never executes them
# (pinned in test_api_surface); the capability stays wired.
_GenesisClient.delete_episode

# Live-thought listener protocol seam — the single-process CLI's
# collector accepts the hook other listener implementations share.
from genesis_cli import ThoughtCollector as _ThoughtCollector

_ThoughtCollector.set_at_prompt

# Android adapter handles — lifecycle.stop() closes them through a
# (attribute, label) table via getattr/setattr, invisible to a scan.
from mind import Mind as _Mind

_Mind.android_microphone_adapter
_Mind.android_camera_adapter


# ─── Protocol-hook parameters ────────────────────────────────────────
# The callback contract fixes the signature; the body may not need
# every parameter. Referencing the names as attributes marks them used
# without touching the live signatures.
class _HookParams:
    """Stand-in namespace for protocol parameters."""

    attrs: object  # html.parser starttag handlers
    time_info: object  # sounddevice block callbacks
    exc_val: object  # __exit__ exception triple
    exc_tb: object  # __exit__ exception triple
    at_prompt: object  # live-thought listener protocol
    server_version: object  # http.server handler attribute


_HookParams.attrs
_HookParams.time_info
_HookParams.exc_val
_HookParams.exc_tb
_HookParams.at_prompt
_HookParams.server_version


# ─── pytest / mock machinery ─────────────────────────────────────────
class _PytestNames:
    """Stand-in namespace for pytest and mock conventions."""

    pytestmark: object  # module-level marker convention
    side_effect: object  # unittest.mock attribute


_PytestNames.pytestmark
_PytestNames.side_effect

# ─── pytest machinery ────────────────────────────────────────────────
# conftest.py::pytest_configure — pytest calls it by name.
# conftest fixtures — pytest instantiates fixtures by parameter name
# (autouse ones without any test naming them at all): the sensor
# reset, affect reset, and the sentiment/verb lexicon teachers in
# conftest.py, plus the per-module autouse fixtures in
# test_brain_waves, test_field_audio, test_field_stimulus, and
# test_swallow.
# `pytestmark` — the module-level marker convention.
# `side_effect` — unittest.mock attribute, set on Mock objects.


class _PytestFixtures:
    """Stand-in namespace for pytest fixture/hook names."""

    pytest_configure: object  # conftest hook — pytest calls by name
    connected_sensors: object  # conftest autouse fixture
    reset_core_affect: object  # conftest fixture
    learned_sentiment: object  # conftest fixture
    learned_verbs: object  # conftest fixture
    _fresh_oscillator: object  # test_brain_waves autouse fixture
    _clean_oscillator: object  # test_field_audio autouse fixture
    _reset_module_state: object  # test_field_stimulus autouse fixture
    _clean_tallies: object  # test_swallow autouse fixture


_PytestFixtures.pytest_configure
_PytestFixtures.connected_sensors
_PytestFixtures.reset_core_affect
_PytestFixtures.learned_sentiment
_PytestFixtures.learned_verbs
_PytestFixtures._fresh_oscillator
_PytestFixtures._clean_oscillator
_PytestFixtures._reset_module_state
_PytestFixtures._clean_tallies

# ─── Capability surface awaiting its caller ──────────────────────────
# tools/browser.py — the browser's input actions. The shared browser
# is fetch/search-only today (navigate → extract); click/key/move_mouse
# are the input arm of the same tool, kept for the tool layer.
from tools.browser import _Browser as _Browser

_Browser.click
_Browser.key
_Browser.move_mouse

# The prefrontal's induction-organ handles — the persistent instances
# the ARC-1 path claims when it arrives (the classes and their API are
# pinned in test_api_surface; the organs themselves are constructed by
# the prefrontal and network-grounded).
from frontal_lobe.prefrontal import FrontalLobe as _FrontalLobe

_FrontalLobe.spatial_reasoner
_FrontalLobe.dlpfc

# ─── Neurochemical descriptor kinetics ───────────────────────────────
# The chemical spec dataclasses' kinetics fields (degradation,
# clearance, coupling, thresholds, asymptotes) mirror constants in
# src/state/neurochemical.rs. Their consumer is the parity suite —
# python/tests/test_neuro_mirror.py greps the Rust source and compares
# field-by-field — which sits outside the scan's exclude list, so the
# fields read as dead to vulture while being load-bearing in CI.
# The descriptive metadata (receptors, projections, circadian, role)
# is wired for real through neurochemistry.spec_sheet → status.
class _NeuroMirrorFields:
    """Stand-in namespace for descriptor kinetics field names."""

    receptor_adaptation_multiplier: object  # all 18 specs
    degradation_rate: object  # acetylcholine
    metabolic_decay_rate: object  # cortisol, crh
    clearance_rate: object  # cortisol
    hpa_feedback_gain: object  # cortisol
    accumulation_rate: object  # adenosine
    clearance_tau_hours: object  # adenosine
    activity_coupling: object  # adenosine, endocannabinoid
    upper_asymptote: object  # adenosine
    lower_asymptote: object  # adenosine
    peak_level: object  # melatonin
    narcolepsy_threshold: object  # orexin


_NeuroMirrorFields.receptor_adaptation_multiplier
_NeuroMirrorFields.degradation_rate
_NeuroMirrorFields.metabolic_decay_rate
_NeuroMirrorFields.clearance_rate
_NeuroMirrorFields.hpa_feedback_gain
_NeuroMirrorFields.accumulation_rate
_NeuroMirrorFields.clearance_tau_hours
_NeuroMirrorFields.activity_coupling
_NeuroMirrorFields.upper_asymptote
_NeuroMirrorFields.lower_asymptote
_NeuroMirrorFields.peak_level
_NeuroMirrorFields.narcolepsy_threshold

# ─── Situation-model event index bookkeeping ─────────────────────────
# EntityState.location_seq is the event-log stamp of the entity's
# latest location change — the temporal index the event-indexed model
# (Zwaan & Radvansky) keeps so location claims can be ordered against
# event seqs. Written on every location transition; read by the
# event-time queries the model's indices exist for.
from parietal_lobe.situation_model import EntityState as _EntityState

_EntityState.location_seq

# BrainWaveOscillator._advance_phase — retained stable name for phase
# advancement per its docstring; production paths call
# _advance_phase_exact/_advance_relaxation directly.
from thalamus.brain_waves import BrainWaveOscillator as _BrainWaveOscillator

_BrainWaveOscillator._advance_phase


# ─── Config-schema reservations ──────────────────────────────────────
# VolitionConfig.max_concurrent_volitions — the bound on concurrent
# volition episodes. The executor is strictly serial today: one
# episode per arbitration win on the cognitive cycle, no worker pool
# (_advance_volition_episode docstring: "There is no queue and no
# worker"). The field reserves the schema slot for the day a
# concurrent executor lands; there is nothing live to read it.
from infrastructure.config import VolitionConfig as _VolitionConfig

_VolitionConfig.max_concurrent_volitions

# ─── Attribute-table dispatch ────────────────────────────────────────
# EmotionalRegulator._daemon_pid — read and written through the
# (attr, pidfile) table in _own_pids() via getattr/setattr, so the
# daemon's pidfile cache refreshes generically; the attribute name
# lives in the table, not in a literal attribute access.
from limbic_system.emotional_regulator import EmotionalRegulator as _EmotionalRegulator

_EmotionalRegulator._daemon_pid


# ─── Third-party library attributes ──────────────────────────────────
# speech.py::_init_google configures the optional speech_recognition
# backend — energy_threshold/dynamic_energy_threshold are attributes
# of that library's Recognizer class (the voice extra is not a hard
# dependency, so the class cannot be imported here). The names belong
# to the external API being set, not to a Genesis attribute.
class _RecognizerConfig:
    energy_threshold: float
    dynamic_energy_threshold: bool


_RecognizerConfig.energy_threshold
_RecognizerConfig.dynamic_energy_threshold
