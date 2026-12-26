"""Global workspace — the brain's cognitive access broadcast system.

Implements Dehaene & Changeux's Global Workspace Theory (GWT) as a
rate-based neural-mass model in the tradition of Wilson & Cowan
(1972) and the Dehaene group's GNW simulations (Dehaene et al.,
1998, 2005; Dehaene & Changeux, 2011). Each workspace competitor is
a population of excitatory neurons with a sigmoidal rate-transfer
function; competition between populations is mediated by a shared
GABAergic inhibitory pool, and ignited assemblies are sustained by
slow NMDA-like reverberation.

# Global Workspace Theory

The brain has many specialized, modular processors (vision, hearing,
memory, emotion, motor planning) that operate in parallel and
noncognitively. Most processing never reaches awareness. But when
information in a module reaches sufficient activation, it is broadcast
to a "global workspace" — a central bottleneck that distributes the
information to all other modules. This broadcast is the neural
correlate of cognitive access (Dehaene & Naccache, 2001; Dehaene,
2014; Baars, 1988).

Key properties:

1. **Ignition**: When a module's activation crosses threshold, it
   "ignites" the workspace — a sudden, all-or-none broadcast. This
   matches the P3b ERP component, which marks cognitive access
   (Sergent et al., 2005; Dehaene & Changeux, 2011).

2. **Limited capacity**: Only 3-4 items can be simultaneously in the
   workspace (Cowan's K≈4, Cowan 2001). This is the "bottleneck" —
   competing broadcasts inhibit each other through the shared
   inhibitory pool, and only the strongest survive.

3. **Cross-module integration**: Broadcasting enables integration
   across modules that normally operate independently. A percept can
   trigger a memory, which triggers an emotion, which triggers a
   motor plan — all because the percept was broadcast globally.

4. **Competition**: Multiple modules may try to broadcast simultaneously.
   The workspace selects the most activated items through a
   winner-take-all process implemented by GABAergic inhibition, not
   by negative synapses — long-range cortico-cortical connections
   are glutamatergic (excitatory) in biology; suppression is carried
   by inhibition.

5. **Recurrence and reverberation**: Ignition is not a one-shot
   threshold crossing. In the GNW model, feedforward AMPA-mediated
   drive triggers a fast recurrent response, after which slow
   NMDA-mediated currents (voltage-gated: they require the assembly
   to already be depolarized) sustain the ignited assembly while
   competing assemblies are suppressed through inhibition
   (Dehaene & Changeux, 2011; Wang, 2001; Wong & Wang, 2006).
   Ignition is also *stochastic* — near threshold, whether an
   assembly ignites is probabilistic, modeled here with Gaussian
   noise on the net input.

# The rate model

Each competitor ``i`` (workspace incumbents, the broadcast candidate,
and the pending pool) is a firing-rate variable ``a_i ∈ [0, 1]``
with two internal state variables:

- ``input_i`` — the AMPA-like feedforward drive of the current
  broadcast. Decays with ``tau_input``; it is the only term that
  distinguishes a fresh broadcast from established content.
- ``reverberation_i`` — an NMDA-like slow current: a low-pass of the
  assembly's own rate, charged only while the assembly is ignited
  (sustained). It decays with ``tau_reverberation`` and provides the
  hysteresis that lets an ignited item resist displacement. Pending
  (subliminal) items never reverberate — local recurrent activity
  without workspace access.

The net input to population ``i`` during a settle substep is::

    net_i = input_i
          + Σ_j [recurrence·c_ij − lateral·(1−c_ij)] · a_j   (AMPA + lateral)
          + reverberation · h_i                  (NMDA, ignited only)
          + local_recurrence · a_i               (pending items only)
          - inhibition · G                       (GABA, shared pool)
          + noise

where ``w_ij`` is topic coherence in [0, 1] — purely excitatory,
never negative. Pending competitors contribute at
``pending_influence`` weight. The transfer function is logistic::

    S(net) = 1 / (1 + exp(-gain · (net - theta)))

and activation relaxes toward it with time constant
``tau_excitatory``. The inhibitory pool ``G`` is itself a rate
variable driven by total cognitive-pool activity and relaxing with
``tau_inhibitory`` — the soft capacity bottleneck.

Between broadcasts, ``tick(dt)`` applies the same computation as a
bounded per-tick drift (the metronome tick is a maintenance step in
seconds, not neural milliseconds): activation leaks at
``decay_rate``, inputs and reverberation currents decay with their
own time constants, and each item drifts toward its Wilson-Cowan
equilibrium at ``coupling_rate`` (capped by ``max_coupling_delta``).
Items below the collapse floor are evicted — an assembly that has
fallen below ~0.1 firing rate is functionally silent.

For Genesis, modules are the cognitive subsystems: perception, emotion,
memory, reasoning, self-model, narrative, etc. When any of these
produces highly activated information, it enters the workspace and
becomes available to all others.

References:
- Baars, B. J. (1988). Cambridge University Press.
- Dehaene, S., & Naccache, L. (2001). Cognition, 79(1-2).
- Dehaene, S., & Changeux, J.-P. (2011). Neuron, 70(2).
- Dehaene, S. (2014). Viking Press.
- Cowan, N. (2001). The magical number 4 in short-term memory.
  Behavioral and Brain Sciences.
- Sergent, C., et al. (2005). Nature Neuroscience, 8(10).
- Wilson, H. R., & Cowan, J. D. (1972). Excitatory and inhibitory
  interactions in localized populations of model neurons. Biophysical
  Journal, 12(1).
- Wang, X.-J. (2001). Synaptic reverberation underlying mnemonic
  persistent activity. Trends in Neurosciences.
- Wong, K.-F., & Wang, X.-J. (2006). A recurrent network mechanism of
  time integration in perceptual decisions. J. Neuroscience.
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from brain_waves import BrainWave, BrainWaveState

logger = logging.getLogger(__name__)


class WorkspaceModule(Protocol):
    """Protocol for modules that can receive workspace broadcasts.

    Any module that wants to receive broadcasts must implement
    ``receive_broadcast``. This is a structural (duck-typed) protocol,
    so modules don't need to explicitly inherit from it.
    """

    def receive_broadcast(self, item: WorkspaceItem) -> None:
        """Receive a broadcast item from the global workspace.

        Args:
            item: The workspace item that was broadcast.
        """
        ...


@dataclass(slots=True)
class WorkspaceItem:
    """A single item in the global workspace.

    An item represents a piece of information that has crossed the
    ignition threshold and been broadcast. It carries:
    - The content (what was broadcast)
    - The source module (where it came from)
    - The activation level (population firing rate, 0..1)
    - A timestamp (when it entered the workspace)
    - Optional metadata

    Items decay over time — if not refreshed, they fall out of the
    workspace, modeling the fleeting nature of cognitive access.

    Two dynamical state variables support the rate model:

    - ``input``: the AMPA-like feedforward drive of the broadcast
      that created (or last refreshed) this item. Decays with
      ``tau_input``; after it is gone, persistence depends entirely
      on recurrent support.
    - ``reverberation``: the NMDA-like slow current — a low-pass of
      the assembly's own firing rate, charged only while ignited.
      Provides hysteresis against displacement; decays with
      ``tau_reverberation``.
    """

    content: Any
    source: str
    activation: float
    timestamp: int = field(default_factory=lambda: int(time.time() * 1000))
    metadata: dict[str, Any] = field(default_factory=dict)
    # How many times this item has been refreshed (sustained attention)
    refresh_count: int = 0
    # AMPA-like feedforward drive of the originating broadcast [0, 1]
    input: float = 0.0
    # NMDA-like reverberation current [0, 1]
    reverberation: float = 0.0

    @property
    def age_ms(self) -> int:
        """How old this item is (milliseconds since creation)."""
        return int(time.time() * 1000) - self.timestamp


class GlobalWorkspace:
    """The global workspace — cognitive access broadcast system.

    Receives broadcasts from modules when their information crosses
    an ignition threshold, distributes to all registered modules, and
    maintains a limited-capacity buffer of currently cognitive items.

    The workspace has a limited capacity (default 4, matching Cowan's
    K≈4). When capacity is exceeded, the weakest items are evicted
    (competitive inhibition). Items also decay over time if not
    refreshed, modeling the transient nature of cognitive access.

    # Integration

    Modules register with the workspace via ``register_module()``.
    When a module has highly-activated information, it calls
    ``broadcast()``. The workspace:
    1. Checks if the item's activation exceeds the ignition threshold
    2. If so, adds it to the workspace (evicting weak items if full)
    3. Distributes it to all registered modules via ``receive_broadcast()``

    This enables cross-module integration: a percept broadcast to the
    workspace is received by memory (triggering retrieval), emotion
    (triggering affective response), and reasoning (triggering inference).

    # Thread safety

    The workspace is accessed from both the cognition thread (during
    think()) and the inner-life/metronome thread (spontaneous
    thoughts, tick, subliminal drain). ``self._lock`` — an
    ``threading.RLock`` — protects ``_items``, ``_pending``,
    ``_inhibition_level``, and ``_broadcast_count``. Distribution to
    modules and the ``on_ignition`` hook run *outside* the lock so a
    slow or re-entrant module cannot deadlock the workspace.
    """

    # Firing rate below which an assembly is functionally silent —
    # evicted from the workspace by tick(). ~0.1 is the noise floor
    # of cortical firing-rate codes.
    _COLLAPSE_FLOOR = 0.1

    def __init__(
        self,
        ignition_threshold: float = 0.7,
        capacity: int = 4,
        decay_rate: float = 0.05,
        settle_steps: int = 8,
        settle_dt: float = 0.025,
        recurrence: float = 1.1,
        lateral_inhibition: float = 0.4,
        input_gain: float = 1.0,
        inhibition: float = 0.9,
        reverberation: float = 0.6,
        sigmoid_theta: float = 0.55,
        sigmoid_gain: float = 6.0,
        tau_excitatory: float = 0.05,
        tau_inhibitory: float = 0.10,
        tau_reverberation: float = 0.8,
        tau_input: float = 0.15,
        local_recurrence: float = 0.5,
        ignition_reverberation: float = 0.15,
        noise: float = 0.02,
        seed: int = 0,
        coupling_rate: float = 0.10,
        max_coupling_delta: float = 0.15,
        pending_capacity: int = 8,
        pending_ttl_s: float = 120.0,
        pending_influence: float = 0.5,
    ) -> None:
        """Initialize the global workspace.

        Args:
            ignition_threshold: Minimum activation for a broadcast to
                "ignite" the workspace. Default 0.7. Below this,
                information stays noncognitive (local processing only).
            capacity: Maximum number of simultaneous items (Cowan's K).
                Default 4. When exceeded, weakest items are evicted.
            decay_rate: Passive leak per second applied to activation
                in tick(). Default 0.05. Items that aren't refreshed
                fade from cognition.
            settle_steps: Integration substeps run on each broadcast
                to let the recurrent competition resolve. Default 8.
            settle_dt: Simulated seconds per settle substep. Default
                0.025 — eight substeps ≈ 200 ms, the timescale of
                cortical ignition (Dehaene & Changeux, 2011).
            recurrence: AMPA-like recurrent excitation per unit of
                topic coherence. Long-range connections are
                glutamatergic — excitatory only. Default 1.1.
            lateral_inhibition: GABAergic lateral inhibition between
                topic-incoherent assemblies, per unit of disjointness.
                This is the winner-take-all mechanism: coherent
                assemblies excite, incoherent ones suppress through
                shared interneuron pools. Default 1.0.
            input_gain: Weight of the AMPA-like feedforward drive.
                Bottom-up drive is what triggers ignition. Default 1.0.
            inhibition: GABAergic gain of the shared inhibitory pool.
                Default 0.9.
            reverberation: NMDA-like slow self-reverberation gain for
                ignited assemblies. Default 1.4.
            sigmoid_theta: Inflection point of the rate-transfer
                function. Default 0.55.
            sigmoid_gain: Steepness of the transfer function — the
                all-or-none nonlinearity behind ignition. Default 6.0.
            tau_excitatory: Rate relaxation time constant (s).
                Default 0.05.
            tau_inhibitory: Inhibitory pool time constant (s).
                Default 0.10.
            tau_reverberation: NMDA current decay (s). Default 0.4.
            tau_input: Feedforward drive decay (s). Default 0.15.
            local_recurrence: Weak self-excitation sustaining pending
                (subliminal) activity without workspace access.
                Default 0.5.
            ignition_reverberation: Fraction of the settled rate
                assigned to the NMDA current at the moment of
                ignition — the partial depolarization that lets the
                slow current begin flowing. Default 0.3.
            noise: Std-dev of Gaussian noise added to each net input
                during settle — ignition near threshold is
                probabilistic. Default 0.02.
            seed: RNG seed for the noise. Default 0 (deterministic).
            coupling_rate: Per-tick drift rate toward the
                Wilson-Cowan equilibrium in tick(). Default 0.10.
            max_coupling_delta: Absolute cap on one tick's drift of a
                single item. Ticks can carry large dt, so the step is
                clamped. Default 0.15.
            pending_capacity: Maximum size of the pending buffer
                (below-threshold broadcasts awaiting coalition).
                Default 8.
            pending_ttl_s: Wall-clock seconds a pending item survives
                without being refreshed or ignited. Default 120.
            pending_influence: Weight at which pending items contribute
                to couplings on workspace items. Subliminal content is
                pulled up by coherence but only weakly pushes on
                cognitive content. Default 0.5.
        """
        self.ignition_threshold = ignition_threshold
        self.capacity = capacity
        self.decay_rate = decay_rate
        self.settle_steps = settle_steps
        self.settle_dt = settle_dt
        self.recurrence = recurrence
        self.lateral_inhibition = lateral_inhibition
        self.input_gain = input_gain
        self.inhibition = inhibition
        self.reverberation = reverberation
        self.sigmoid_theta = sigmoid_theta
        self.sigmoid_gain = sigmoid_gain
        self.tau_excitatory = tau_excitatory
        self.tau_inhibitory = tau_inhibitory
        self.tau_reverberation = tau_reverberation
        self.tau_input = tau_input
        self.local_recurrence = local_recurrence
        self.ignition_reverberation = ignition_reverberation
        self.noise = noise
        self._rng = random.Random(seed)
        self.coupling_rate = coupling_rate
        self.max_coupling_delta = max_coupling_delta
        self.pending_capacity = pending_capacity
        self.pending_ttl_s = pending_ttl_s
        self.pending_influence = pending_influence
        self._lock = threading.RLock()
        self._modules: list[WorkspaceModule] = []
        self._items: list[WorkspaceItem] = []
        self._pending: list[WorkspaceItem] = []
        self._broadcast_count: int = 0
        # GABAergic inhibitory pool — a rate variable driven by total
        # cognitive-pool activity. Persists across settles and ticks.
        self._inhibition_level: float = 0.0
        # Regions that produce a spoken answer register here. Heard
        # speech is a broadcast like any other; the first region that
        # returns words is the reply. There is no cognition engine
        # sitting above them taking the turn.
        self._responders: list[Callable[[WorkspaceItem], str | None]] = []
        # Optional hook fired once per fresh ignition (candidate or
        # coalition), after distribution. Signature: (item,
        # via_recurrent) — via_recurrent is True when ignition owed to
        # recurrent dynamics (pending co-ignition, or a sub-threshold
        # input pulled over by coherent support) rather than raw
        # feedforward drive. Refreshes don't fire it — sustained
        # attention is not a new ignition.
        self.on_ignition: Callable[[WorkspaceItem, bool], None] | None = None
        # Subliminal items that expired from the pending pool without
        # igniting. Drained via drain_subliminal() — callers can route
        # them into curiosity or memory rather than letting them vanish.
        self._expired: deque[WorkspaceItem] = deque(maxlen=20)

    # ── Registration ─────────────────────────────────────────────

    def register_module(self, module: WorkspaceModule) -> None:
        """Register a module to receive workspace broadcasts.

        Registered modules will have ``receive_broadcast()`` called
        whenever an item ignites the workspace. This is how cross-module
        integration happens.

        Args:
            module: Any object implementing ``receive_broadcast(item)``.
        """
        with self._lock:
            if module not in self._modules:
                self._modules.append(module)

    def register_responder(self, responder: Callable[[WorkspaceItem], str | None]) -> None:
        """Register a region that can answer a heard utterance.

        A responder is a region, not an engine. It receives the same
        broadcast every other region receives and returns words if the
        broadcast is speech it can answer. The first non-empty reply
        is the one spoken.
        """
        with self._lock:
            if responder not in self._responders:
                self._responders.append(responder)

    def respond_to(self, item: WorkspaceItem) -> str | None:
        """Ask registered regions for a reply to an ignited item.

        Only heard speech is answered. Other broadcasts stay what they
        are: information available to every region, not a prompt.
        """
        if item.metadata.get("kind") != "heard":
            return None
        with self._lock:
            responders = list(self._responders)
        for responder in responders:
            try:
                reply = responder(item)
            except Exception:
                logger.debug("region responder failed", exc_info=True)
                continue
            if reply:
                return reply
        return None

    def unregister_module(self, module: WorkspaceModule) -> None:
        """Remove a module from the broadcast distribution list."""
        with self._lock:
            if module in self._modules:
                self._modules.remove(module)

    # ── Broadcast ────────────────────────────────────────────────

    def broadcast(
        self,
        content: Any,
        source: str,
        activation: float,
        metadata: dict[str, Any] | None = None,
        brain_waves: BrainWaveState | None = None,
    ) -> bool:
        """Attempt to broadcast an item to the global workspace.

        If the item's activation exceeds the ignition threshold, it
        enters the workspace and is distributed to all registered
        modules. If activation is below threshold, the item joins a
        short-lived pending buffer instead: during subsequent
        broadcasts it participates in the recurrent competition and
        can still ignite if coherent content pulls it over threshold.

        Args:
            content: The information being broadcast (any type).
            source: Which module is broadcasting (e.g., "perception").
            activation: How strongly activated the information is (0..1).
            metadata: Optional additional information about the broadcast.
            brain_waves: Optional brain wave state. Gamma synchrony
                lowers the ignition threshold (more cognitive access
                via long-range integration). Delta raises it (deep
                rest suppresses cognitive access).

        Returns:
            True if the broadcast ignited (crossed threshold), False
            if it was below threshold (remained noncognitive). Note
            this reports the *candidate's* ignition; pending items
            that co-ignite during the same settle are broadcast and
            counted but do not flip this return value.
        """
        effective_threshold = self._effective_threshold(brain_waves)
        with self._lock:
            to_distribute, ignited, just_ignited, recurrent_ignitions, modules = (
                self._contend(content, source, activation, metadata, effective_threshold)
            )

        # Distribute outside the lock to avoid holding it while
        # modules process the broadcast (they may be slow or re-entrant).
        for item in to_distribute:
            self._distribute(item, modules)
            if id(item) in just_ignited and self.on_ignition is not None:
                try:
                    self.on_ignition(item, id(item) in recurrent_ignitions)
                except Exception as e:  # noqa: BLE001
                    # The ignition hook must never crash the workspace
                    logger.debug(f"frontal_lobe.global_workspace.broadcast: {e!r}")
        return ignited

    def _effective_threshold(self, brain_waves: BrainWaveState | None) -> float:
        """Brain-wave-modulated ignition threshold.
        Gamma: long-range synchrony → easier ignition (lower threshold).
        Delta: deep rest → harder ignition (higher threshold)."""
        effective = self.ignition_threshold
        if brain_waves is not None:
            if brain_waves.dominant == BrainWave.GAMMA:
                effective -= 0.1 * brain_waves.integration
            elif brain_waves.dominant == BrainWave.DELTA:
                effective += 0.15
            effective = max(0.3, min(0.95, effective))
        return effective

    def _contend(
        self,
        content: Any,
        source: str,
        activation: float,
        metadata: dict[str, Any] | None,
        effective_threshold: float,
    ) -> tuple[list[WorkspaceItem], bool, set[int], set[int], list[WorkspaceModule]]:
        """The in-lock competition: refresh fast path, candidate
        ignition, coalition ignitions from the pending pool, and
        capacity enforcement. Must be called with ``self._lock`` held.

        Returns (items to distribute, whether the candidate ignited,
        ids that just ignited, ids that ignited recurrently, module
        snapshot for distribution)."""
        to_distribute: list[WorkspaceItem] = []
        ignited = False
        just_ignited: set[int] = set()
        recurrent_ignitions: set[int] = set()
        # Refresh fast path — same content+source already in the
        # workspace updates the incumbent and rebroadcasts. A refresh
        # is a new AMPA volley plus a partial NMDA recharge: sustained
        # attention literally re-depolarizes the assembly.
        for item in self._items:
            if item.source == source and _content_equal(item.content, content):
                item.activation = max(item.activation, activation)
                item.refresh_count += 1
                item.input = max(item.input, min(1.0, activation))
                item.reverberation = max(item.reverberation, item.activation * 0.5)
                to_distribute.append(item)
                ignited = True
                break
        else:
            self._expire_pending()
            candidate = WorkspaceItem(
                content=content,
                source=source,
                activation=min(1.0, activation),
                metadata=dict(metadata or {}),
                input=min(1.0, activation),
            )
            # Recurrent competition among incumbents, the candidate,
            # and the pending pool. Settled activations decide
            # co-ignitions and eviction order; the candidate's own
            # ignition is all-or-none on its input (feedforward
            # drive) OR on its settled activation (recurrent
            # support from coherent incumbents).
            self._settle(candidate, effective_threshold)
            ignited = (
                activation >= effective_threshold or candidate.activation >= effective_threshold
            )
            if ignited:
                self._items.append(candidate)
                just_ignited.add(id(candidate))
                # Ignition partially engages the NMDA reverberation —
                # the assembly is depolarized enough for its slow
                # current to begin flowing (Mg²⁺ block relieved), but
                # the current charges gradually over subsequent
                # settles rather than appearing fully formed.
                candidate.reverberation = max(
                    candidate.reverberation,
                    candidate.activation * self.ignition_reverberation,
                )
                if activation < effective_threshold:
                    recurrent_ignitions.add(id(candidate))
                self._broadcast_count += 1
                to_distribute.append(candidate)
            else:
                self._upsert_pending(candidate)

            # Coalition ignition — pending items the settle pulled
            # over threshold join the workspace and broadcast.
            still_pending: list[WorkspaceItem] = []
            for p in self._pending:
                if p.activation >= effective_threshold:
                    self._items.append(p)
                    p.reverberation = max(
                        p.reverberation, p.activation * self.ignition_reverberation
                    )
                    just_ignited.add(id(p))
                    recurrent_ignitions.add(id(p))
                    self._broadcast_count += 1
                    to_distribute.append(p)
                else:
                    still_pending.append(p)
            self._pending = still_pending

            # Tag recurrent ignitions on the item itself so
            # receivers can treat emerged content differently
            # from driven content.
            for item in self._items:
                if id(item) in recurrent_ignitions:
                    item.metadata["ignition"] = "recurrent"

            self._enforce_capacity(just_ignited)

        with self._lock:
            modules = list(self._modules)
        return to_distribute, ignited, just_ignited, recurrent_ignitions, modules

    def _distribute(self, item: WorkspaceItem, modules: list[WorkspaceModule]) -> None:
        """Distribute an item to the given module snapshot."""
        for module in modules:
            try:
                module.receive_broadcast(item)
            except Exception as e:  # noqa: BLE001
                # A module failing to receive shouldn't crash the workspace
                logger.debug(f"frontal_lobe.global_workspace._distribute: {e!r}")

    def _enforce_capacity(self, protected: set[int] | None = None) -> None:
        """Evict weakest items if over capacity (competitive inhibition).

        Items whose ids are in ``protected`` (fresh ignitions this
        settle) are only evited when every unprotected item is gone —
        a just-ignited broadcast isn't immediately silenced by the
        bottleneck it triggered.
        """
        while len(self._items) > self.capacity:
            pool = [
                (i, item)
                for i, item in enumerate(self._items)
                if protected is None or id(item) not in protected
            ]
            if not pool:
                pool = list(enumerate(self._items))
            weakest_idx, _ = min(pool, key=lambda pair: pair[1].activation)
            self._items.pop(weakest_idx)

    def _coherence(self, a: WorkspaceItem, b: WorkspaceItem) -> float:
        """Topic coherence between two items, in [0, 1].

        Jaccard similarity of topic sets, used as the synaptic weight
        of the AMPA-like recurrent connection. Items without topics
        are weakly coupled (0.5) — neither strongly bound nor
        disconnected.
        """
        topics_a = {str(t) for t in a.metadata.get("topics", []) if t}
        topics_b = {str(t) for t in b.metadata.get("topics", []) if t}
        if not topics_a or not topics_b:
            return 0.5
        union = topics_a | topics_b
        return len(topics_a & topics_b) / len(union) if union else 0.5

    # ── Rate-model dynamics ──────────────────────────────────────

    def _transfer(self, net: float) -> float:
        """Sigmoid rate-transfer function S(net) ∈ (0, 1).

        The all-or-none nonlinearity: below ``sigmoid_theta`` the
        population rate collapses, above it the rate saturates.
        This is what makes ignition threshold-like rather than
        graded.
        """
        z = self.sigmoid_gain * (net - self.sigmoid_theta)
        z = max(-30.0, min(30.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def _inhibitory_target(self, cognitive: list[WorkspaceItem]) -> float:
        """GABAergic drive: total cognitive-pool activity normalized
        by capacity. Pending (subliminal) items do not drive the
        inhibitory pool — they are not competing for access."""
        total = sum(item.activation for item in cognitive)
        return min(1.0, total / max(1, self.capacity))

    def _net_input(
        self,
        item: WorkspaceItem,
        competitors: list[WorkspaceItem],
        activations: list[float],
        workspace_ids: set[int],
        candidate: WorkspaceItem,
        pending_ids: set[int],
        sustained_ids: set[int],
        inhibition_level: float,
    ) -> float:
        """Net synaptic input to one population during a substep.

        Components, all in the Wilson-Cowan tradition:
        - ``input``: AMPA-like feedforward drive (workspace items and
          the candidate only — pending items are driven by local
          recurrence, not by a fresh volley).
        - AMPA recurrence: ``recurrence · coherence_ij · a_j`` —
          glutamatergic, excitatory only — opposed by lateral
          inhibition ``-lateral_inhibition · (1 - coherence_ij) · a_j``
          through shared interneuron pools. Pending presynaptic
          partners contribute at ``pending_influence``.
        - NMDA reverberation: ``reverberation · h_i`` for sustained
          (ignited) assemblies only — the voltage-gated slow current.
        - Local recurrence: ``local_recurrence · a_i`` for pending
          items — subliminal activity persists in local circuits.
        - GABA inhibition: ``-inhibition · G``, shared pool.
        """
        exc = 0.0
        item_id = id(item)
        for j, other in enumerate(competitors):
            if other is item:
                continue
            coherence = self._coherence(item, other)
            # Pair weight decomposes into an AMPA-like excitatory
            # channel (∝ coherence) and a GABA-like lateral-inhibitory
            # channel (∝ disjointness) — the winner-take-all mechanism.
            weight = self.recurrence * coherence - self.lateral_inhibition * (
                1.0 - coherence
            )
            influence = (
                1.0
                if id(other) in workspace_ids or other is candidate
                else self.pending_influence
            )
            exc += weight * activations[j] * influence
        net = exc - self.inhibition * inhibition_level
        if item_id in sustained_ids:
            net += self.reverberation * item.reverberation
        if item_id not in workspace_ids and item is not candidate:
            # Pending item: no feedforward drive remains; local
            # recurrent circuits sustain the subliminal trace.
            net += self.local_recurrence * item.activation
        else:
            net += self.input_gain * item.input
        if self.noise > 0.0:
            net += self._rng.gauss(0.0, self.noise)
        return net

    def _settle(self, candidate: WorkspaceItem, effective_threshold: float) -> None:
        """Run the recurrent competition over incumbents + candidate +
        pending as a Wilson-Cowan-style rate simulation.

        Each of ``settle_steps`` substeps of ``settle_dt`` simulated
        seconds integrates, from a synchronous snapshot:

        - AMPA-like recurrence weighted by topic coherence
          (excitatory only — long-range connections are glutamatergic);
        - NMDA-like reverberation for ignited assemblies, charged as
          a low-pass of their own rate;
        - a shared GABAergic inhibitory pool driven by total
          cognitive activity (the soft capacity bottleneck);
        - Gaussian noise on each net input (stochastic ignition).

        Incumbents and a threshold-crossing candidate are "sustained"
        — eligible for reverberation. Pending items never are.
        """
        competitors = [*self._items, candidate, *self._pending]
        if len(competitors) < 2:
            # A lone competitor still gets its transfer-function
            # relaxation — feedforward drive alone decides ignition.
            if len(competitors) == 1:
                item = competitors[0]
                sustained = (
                    {id(item)}
                    if item is candidate and item.input >= effective_threshold
                    else set()
                )
                for _ in range(self.settle_steps):
                    net = self._net_input(
                        item,
                        competitors,
                        [item.activation],
                        {id(i) for i in self._items},
                        candidate,
                        {id(p) for p in self._pending},
                        sustained,
                        self._inhibition_level,
                    )
                    target = self._transfer(net)
                    item.activation += (self.settle_dt / self.tau_excitatory) * (
                        target - item.activation
                    )
                    item.activation = max(0.0, min(1.0, item.activation))
                    if id(item) in sustained:
                        item.reverberation += (self.settle_dt / self.tau_reverberation) * (
                            item.activation - item.reverberation
                        )
            return

        workspace_ids = {id(item) for item in self._items}
        pending_ids = {id(p) for p in self._pending}
        cognitive = [*self._items, candidate]
        sustained = set(workspace_ids)
        if candidate.input >= effective_threshold:
            sustained.add(id(candidate))

        for _ in range(self.settle_steps):
            activations = [item.activation for item in competitors]
            # GABA pool relaxes toward the cognitive drive.
            g_target = self._inhibitory_target(cognitive)
            self._inhibition_level += (self.settle_dt / self.tau_inhibitory) * (
                g_target - self._inhibition_level
            )
            deltas: list[float] = []
            for item in competitors:
                net = self._net_input(
                    item,
                    competitors,
                    activations,
                    workspace_ids,
                    candidate,
                    pending_ids,
                    sustained,
                    self._inhibition_level,
                )
                target = self._transfer(net)
                deltas.append((self.settle_dt / self.tau_excitatory) * (target - item.activation))
            for item, delta in zip(competitors, deltas, strict=True):
                item.activation = max(0.0, min(1.0, item.activation + delta))
                if id(item) in sustained:
                    # NMDA reverberation: slow low-pass of own rate.
                    item.reverberation += (self.settle_dt / self.tau_reverberation) * (
                        item.activation - item.reverberation
                    )
                    item.reverberation = max(0.0, min(1.0, item.reverberation))

    def _expire_pending(self) -> None:
        """Drop pending items older than the pending TTL.

        Expired items go to the drain buffer — content that was active
        enough to be broadcast but never ignited is still meaningful
        (it was almost cognitive). Callers decide what to do with it.
        """
        ttl_ms = self.pending_ttl_s * 1000.0
        expired = [p for p in self._pending if p.age_ms > ttl_ms]
        self._expired.extend(expired)
        self._pending = [p for p in self._pending if p.age_ms <= ttl_ms]

    def drain_subliminal(self) -> list[WorkspaceItem]:
        """Return and clear pending items that expired without igniting.

        These are "almost-thoughts" — content that entered the
        pending buffer, competed, lost, and timed out. The
        caller decides their fate (curiosity topics, memory traces).
        """
        with self._lock:
            drained = list(self._expired)
            self._expired.clear()
        return drained

    def _upsert_pending(self, candidate: WorkspaceItem) -> None:
        """Add or refresh a below-threshold candidate in the pending pool."""
        for p in self._pending:
            if p.source == candidate.source and _content_equal(p.content, candidate.content):
                p.activation = max(p.activation, candidate.activation)
                p.timestamp = candidate.timestamp
                p.input = max(p.input, candidate.input)
                return
        self._pending.append(candidate)
        while len(self._pending) > self.pending_capacity:
            weakest = min(self._pending, key=lambda p: p.activation)
            self._pending.remove(weakest)

    def tick(self, dt: float = 1.0) -> list[WorkspaceItem]:
        """Advance workspace dynamics by dt.

        Applies, under the lock:

        - passive leak to activation at ``decay_rate`` per second
          (the membrane leak — contents fade without refresh);
        - decay of feedforward inputs (``tau_input``) and NMDA
          reverberation currents (``tau_reverberation``);
        - a gentle leak on pending (subliminal) traces;
        - one bounded drift step toward each item's Wilson-Cowan
          equilibrium — coherent items mutually sustain, incoherent
          items are suppressed by the shared inhibitory pool, and the
          crowded workspace decays faster;
        - pending expiry by TTL.

        This models the transient nature of cognitive access — items
        fade if not refreshed (sustained attention), and competition
        between items unfolds continuously between broadcasts rather
        than only at ignition time.

        Args:
            dt: Time step in seconds.

        Returns:
            List of items that were evicted due to decay.
        """
        with self._lock:
            self._expire_pending()
            evicted: list[WorkspaceItem] = []
            surviving: list[WorkspaceItem] = []

            # Passive leak + current decay on cognitive items.
            input_decay = math.exp(-dt / self.tau_input) if dt > 0 else 1.0
            rev_decay = math.exp(-dt / self.tau_reverberation) if dt > 0 else 1.0
            leak = max(0.0, 1.0 - self.decay_rate * dt)
            for item in self._items:
                item.activation *= leak
                if item.activation < 0.0:
                    item.activation = 0.0
                item.input *= input_decay
                item.reverberation *= rev_decay
                surviving.append(item)

            # Subliminal traces fade too — local recurrent activity
            # decays without reafferent drive, just slower than the
            # leak on cognitive items.
            pending_leak = max(0.0, 1.0 - self.decay_rate * dt * 0.5)
            for p in self._pending:
                p.activation *= pending_leak
                p.input *= input_decay

            # Bounded drift toward the Wilson-Cowan equilibrium.
            # Scaled by min(dt, 1): the drift is a per-tick competitive
            # event, not continuous integration, and production ticks
            # carry large dt.
            if len(surviving) > 1:
                scale = min(dt, 1.0)
                workspace_ids = {id(item) for item in surviving}
                activations = [item.activation for item in surviving]
                g_target = self._inhibitory_target(surviving)
                self._inhibition_level += (1.0 - math.exp(-dt / self.tau_inhibitory)) * (
                    g_target - self._inhibition_level
                )
                for i, item in enumerate(surviving):
                    net = self._net_input_drift(
                        item, surviving, activations, workspace_ids, i
                    )
                    target = self._transfer(net)
                    delta = self.coupling_rate * scale * (target - item.activation)
                    delta = max(
                        -self.max_coupling_delta,
                        min(self.max_coupling_delta, delta),
                    )
                    item.activation = max(0.0, min(1.0, item.activation + delta))
            elif len(surviving) == 1:
                # A lone assembly still feels the inhibitory pool and
                # its own decaying reverberation — drift toward
                # equilibrium rather than freezing.
                item = surviving[0]
                g_target = self._inhibitory_target(surviving)
                self._inhibition_level += (1.0 - math.exp(-dt / self.tau_inhibitory)) * (
                    g_target - self._inhibition_level
                )
                net = (
                    self.input_gain * item.input
                    + self.reverberation * item.reverberation
                    - self.inhibition * self._inhibition_level
                )
                if self.noise > 0.0:
                    net += self._rng.gauss(0.0, self.noise)
                target = self._transfer(net)
                delta = self.coupling_rate * min(dt, 1.0) * (target - item.activation)
                delta = max(-self.max_coupling_delta, min(self.max_coupling_delta, delta))
                item.activation = max(0.0, min(1.0, item.activation + delta))

            self._items = [item for item in surviving if item.activation >= self._COLLAPSE_FLOOR]
            evicted = [item for item in surviving if item.activation < self._COLLAPSE_FLOOR]
            return evicted

    def _net_input_drift(
        self,
        item: WorkspaceItem,
        survivors: list[WorkspaceItem],
        activations: list[float],
        workspace_ids: set[int],
        index: int,
    ) -> float:
        """Net input for the tick drift step — same Wilson-Cowan
        components as ``_net_input`` but without noise and with all
        competitors already ignited (no pending pool in tick)."""
        exc = 0.0
        for j, other in enumerate(survivors):
            if j == index:
                continue
            coherence = self._coherence(item, other)
            weight = self.recurrence * coherence - self.lateral_inhibition * (
                1.0 - coherence
            )
            exc += weight * activations[j]
        net = self.input_gain * item.input + exc
        net += self.reverberation * item.reverberation
        net -= self.inhibition * self._inhibition_level
        return net

    # ── Queries ──────────────────────────────────────────────────

    @property
    def items(self) -> list[WorkspaceItem]:
        """Currently cognitive items in the workspace."""
        with self._lock:
            return list(self._items)

    @property
    def is_empty(self) -> bool:
        """Whether the workspace is currently empty (no cognitive content)."""
        with self._lock:
            return len(self._items) == 0

    @property
    def pending_count(self) -> int:
        """Items waiting in the pending buffer.

        Subliminal content that failed to ignite but hasn't expired.
        Not part of the workspace — not cognitive — but available for
        coalition ignition on subsequent broadcasts.
        """
        with self._lock:
            return len(self._pending)

    @property
    def broadcast_count(self) -> int:
        """Total number of successful broadcasts since creation."""
        with self._lock:
            return self._broadcast_count

    @property
    def registered_modules(self) -> list[WorkspaceModule]:
        """List of registered modules."""
        with self._lock:
            return list(self._modules)

    def get_dominant(self) -> WorkspaceItem | None:
        """Get the most activated item (the dominant cognitive content).

        In GWT, the most activated item is the "focus of cognition"
        — what the mind is currently most aware of. Less-activated items
        are in the "fringe" of cognition.
        """
        with self._lock:
            if not self._items:
                return None
            return max(self._items, key=lambda item: item.activation)

    @property
    def integration(self) -> float:
        """How globally integrated the workspace state is [0, 1].

        Integration measures whether the workspace is acting as a
        **unified cognitive field** — multiple modules contributing
        coherent content — or is fragmented (disjoint topics from a
        single source) or empty.

        This is the workspace-level counterpart to the cognitive
        trajectory model's precision and the Rust active inference
        engine's free energy. Where those measure how well the system
        predicts itself, integration measures how **unified** the
        current cognitive field is.

        The measure combines three factors:

        1. **Topic coherence**: average pairwise Jaccard similarity of
           topic sets across items. High when items share topics
           (the workspace is about one thing). Low when items have
           disjoint topics (the workspace is scattered).

        2. **Source diversity**: fraction of distinct sources among
           items. High when multiple modules contributed (perception +
           deliberation + inner_life). Low when one source dominates
           (narrow, not cross-module integration).

        3. **Activation**: mean activation of items. High when content
           is strongly cognitive. Low when items are fading.

        Integration = coherence × diversity × activation.

        This follows the Integrated Information Theory principle that
        integration requires both **differentiation** (multiple
        distinct elements) and **integration** (they form a unified
        whole). One factor being zero makes the product zero: a
        workspace with one source (no differentiation) or disjoint
        topics (no integration) or no activation (not cognitive) has
        zero integration (Tononi, 2004; Baars, 1988).

        Returns:
            Integration in [0, 1]. 0.0 if empty or one item (no
            cross-module integration possible). Higher when multiple
            items from diverse sources share topics at high
            activation.
        """
        with self._lock:
            items = list(self._items)

        if not items:
            return 0.0

        if len(items) == 1:
            # One item: present but not integrated — no cross-module
            # content to unify. Give a small value scaled by activation
            # so a strongly cognitive single item is "more present"
            # than a weak one, but neither is "integrated."
            return items[0].activation * 0.2

        # ── Topic coherence: average pairwise Jaccard similarity ──
        topic_sets: list[set[str]] = []
        for item in items:
            raw = item.metadata.get("topics", [])
            if raw:
                topics = {str(t) for t in raw if t}
                if topics:
                    topic_sets.append(topics)

        if len(topic_sets) < 2:
            # Not enough topic-bearing items to measure coherence.
            # Neutral: we can't say it's coherent or fragmented.
            coherence = 0.5
        else:
            total_overlap = 0.0
            pairs = 0
            for i in range(len(topic_sets)):
                for j in range(i + 1, len(topic_sets)):
                    union = topic_sets[i] | topic_sets[j]
                    if union:
                        total_overlap += len(topic_sets[i] & topic_sets[j]) / len(union)
                    pairs += 1
            coherence = total_overlap / pairs if pairs > 0 else 0.5

        # ── Source diversity: fraction of distinct sources ──
        sources = {item.source for item in items}
        diversity = len(sources) / len(items)

        # ── Activation: mean activation ──
        mean_activation = sum(item.activation for item in items) / len(items)

        return max(0.0, min(1.0, coherence * diversity * mean_activation))

    def clear(self) -> None:
        """Clear all items from the workspace."""
        with self._lock:
            self._items.clear()
            self._pending.clear()
            self._inhibition_level = 0.0


def _content_equal(a: Any, b: Any) -> bool:
    """Check if two content values are equal (handles unhashable types)."""
    if a is b:
        return True
    try:
        return a == b
    except Exception as e:
        logger.exception(f"content comparison failed: {e}")
        return False
