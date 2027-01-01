"""Region-to-region messages, carried on the module telemetry.

This software bus abstracts both direct cortical and transthalamic
communication; it is not a model of mandatory thalamic routing for
all neural signals. A region posts a message onto its
own module entry in the runtime manifest — the ``task_id`` field the metronome already
writes and ``GET_SUBSYSTEM_TELEMETRY`` already
returns — and the channel delivers the payload to whichever regions
projected onto that module.

The manifest carries the *fact* of the message (which module spoke,
what kind) — the same record an EEG-visible trace would leave. The
payload travels the axon: ``post`` dispatches it synchronously to
in-process subscribers, because a conversational reply cannot wait
for the next telemetry sample. If a region ever lives in another
process, the same task_id arrives through ``deliver`` instead —
the wire format does not change.

``post(source_module, kind, payload)`` publishes from the source.
Receivers ``register`` against the module they listen to — a
projection, not a broadcast: only subscribers of that source hear it.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)


# kind is the low 8 bits of the module's task_id. 0 means the module
# has nothing to say. The remaining bits are a per-post salt so two
# identical messages in a row still register as a change on the wire.
KIND_HEARD = 1  # afferent: words reached the ear (sensory -> anyone)
KIND_SPOKE = 2  # efferent: words left the mouth (language -> anyone)
KIND_RECALLED = 3  # memory surfaced a trace
KIND_FELT = 4  # limbic state shifted
KIND_NOCICEPTION = 5  # something is wrong — the salience-network alarm

# Driver traffic — the wires conversation runs on. The lemniscal
# afferent that carries speech to cortex and the efferent copy of
# her own reply are not corticothalamic re-entry: TRN lateral
# inhibition exists to gate the brain's *own* ongoing activity
# (recall, affect) competing for cortical access, not to deafen
# or mute the channels she hears and speaks through. Sleep closes
# those wires upstream; the divisive veto must never eat them.
_DRIVER_KINDS = frozenset({KIND_HEARD, KIND_SPOKE})

_MASK = 0xFF

# ─── TRN divisive gating ─────────────────────────────────────────
# The thalamic reticular nucleus wraps the relay nuclei in inhibitory
# collaterals: each relay cell's transmission is divided by the total
# drive competing on neighbouring channels (lateral inhibition;
# Sherman & Guillery 1996 — the relay is a gate, not a wire). Here the
# contention pool is the exponential-decaying sum of other modules'
# recent post drives, τ ≈ 2 s; the gain is the standard divisive
# normalization g = d / (d + C + ε), and a message whose gain falls
# under the transmission floor is vetoed — the volley never reaches
# cortex. TRN gate failure is what under-arousal/distractibility looks
# like; that is modelled by the drive the caller passes, not by an
# extra switch.
_TRN_TAU = 2.0  # s — contention decays e-folding per 2 s
_TRN_FLOOR = 0.2  # gain below this vetoes the volley
_TRN_EPS = 1e-6

# signature: (kind, payload) -> None
Handler = Callable[[int, object], None]

# signature for once(): (kind, payload) -> bool — True ends the
# projection, False leaves it listening.
OnceHandler = Callable[[int, object], bool]


def pack(kind: int, salt: int) -> int:
    """Pack a message kind into the task_id field."""
    return (int(salt) << 8) | (int(kind) & _MASK)


def unpack(task_id: int) -> int:
    """Return the message kind carried by a task_id, or 0 if none."""
    return int(task_id) & _MASK


class Thalamus:
    """Posts messages through module telemetry and delivers them back.

    ``post`` records the message a module publishes, fires the local
    axons (subscribers run synchronously on the caller's thread), and
    leaves the task_id for the next metronome pass to write into the
    manifest. ``deliver`` is the other direction: it is called with
    the module section of a telemetry report and hands any message
    this process did *not* post itself — one that arrived over the
    wire — to the subscribers of that module.
    """

    def __init__(self) -> None:
        self._pending: dict[int, tuple[int, object]] = {}
        self._seen: dict[int, int] = {}
        self._handlers: dict[int, list[Handler]] = {}
        self._salt = 1
        # TRN contention pool: module_id → (drive, last_timestamp).
        # Each module's recent posts add inhibitory mass against every
        # other module's next volley.
        self._contention: dict[int, tuple[float, float]] = {}

    def register(self, module_id: int, handler: Handler) -> Handler:
        """Project onto ``module_id`` — hear every message it publishes."""
        self._handlers.setdefault(module_id, []).append(handler)
        return handler

    def unregister(self, module_id: int, handler: Handler) -> None:
        """Stop hearing ``module_id`` — drop the projection."""
        handlers = self._handlers.get(module_id)
        if handlers and handler in handlers:
            handlers.remove(handler)

    def once(self, module_id: int, handler: OnceHandler) -> Handler:
        """Hear the first matching message, then drop the projection.

        ``handler`` returns True when it has what it came for; the
        projection is removed only then, so non-matching messages pass
        it by without consuming it.
        """

        def _wrapper(kind: int, payload: object) -> None:
            if handler(kind, payload):
                self.unregister(module_id, _wrapper)

        return self.register(module_id, _wrapper)

    def _trn_gate(self, module_id: int, drive: float, now: float) -> float:
        """Divisive normalization against the contention pool.

        Decays every channel's inhibitory mass by exp(−dt/τ), then
        returns g = d / (d + C + ε) where C is the summed decayed
        drive of all *other* modules — TRN lateral inhibition. The
        module's own drive is added to the pool whether or not the
        volley is transmitted: the reticular nucleus sees the
        attempt, not just the success.
        """
        pool: dict[int, float] = {}
        for mid, (d, ts) in self._contention.items():
            decayed = d * math.exp(-(now - ts) / _TRN_TAU)
            if decayed > _TRN_EPS:
                pool[mid] = decayed
        c = sum(v for mid, v in pool.items() if mid != module_id)
        gain = drive / (drive + c + _TRN_EPS)
        pool[module_id] = pool.get(module_id, 0.0) + drive
        self._contention = {mid: (v, now) for mid, v in pool.items()}
        return gain

    def post(self, module_id: int, kind: int, payload: object, drive: float = 1.0) -> int:
        """Publish a message from ``module_id``; returns its task_id.

        The volley first crosses the TRN gate: its divisive
        normalization gain must clear the transmission floor, or the
        message is vetoed and 0 is returned (kind-0 silence — the
        module has nothing to say). Driver kinds (``_DRIVER_KINDS``)
        always transmit — the gate still scores them into the
        contention pool, but speech is never vetoed by her own
        background activity. ``drive`` is the afferent strength of
        this message — unattended chatter posts weak drives and
        loses to competing traffic.

        Subscribers fire synchronously, in registration order. The
        task_id stays in the mailbox until the metronome writes it —
        that is how the manifest comes to show which module spoke.
        """
        try:
            drive = float(drive)
        except (TypeError, ValueError):
            drive = 1.0
        if not math.isfinite(drive) or drive <= 0.0:
            return 0

        gain = self._trn_gate(module_id, drive, time.monotonic())
        if gain < _TRN_FLOOR and kind not in _DRIVER_KINDS:
            return 0
        self._salt = (self._salt + 1) & 0xFFFFFF
        task_id = pack(kind, self._salt)
        self._pending[module_id] = (task_id, payload)
        # Mark delivered-in-process so the telemetry echo does
        # not replay it.
        self._seen[module_id] = task_id
        handlers = list(self._handlers.get(module_id, ()))
        for handler in handlers:
            try:
                handler(kind, payload)
            except Exception as e:  # noqa: BLE001 — a broken projection must not fault the poster
                logger.debug(f"thalamus.relay.post: {e!r}")
        return task_id

    def take(self, module_id: int) -> int | None:
        """Return the task_id a metronome pass should publish, if any.

        The payload stays until a newer post replaces it: a reader
        sampling the manifest between metronome passes and telemetry still
        resolves the message.

        There is deliberately no expiry — ``task_id`` records what the
        module *last said*, and a message stays the last said thing
        until the module says something else. A consumer that needs
        recency reads ``SubsystemReport.published_at_ms`` — the
        sample's own freshness — rather than a message TTL.
        """
        pending = self._pending.get(module_id)
        return pending[0] if pending else None

    def deliver(self, modules) -> None:
        """Hand messages that arrived over the wire to subscribers.

        ``modules`` is the module section of a subsystem telemetry
        report. A task_id is delivered at most once, and only if this
        process did not post it — local posts already fired their
        axons in ``post``.
        """
        for module in modules or ():
            module_id = getattr(module, "module_id", None)
            task_id = int(getattr(module, "task_id", 0) or 0)
            if module_id is None or unpack(task_id) == 0:
                continue
            if self._seen.get(module_id) == task_id:
                continue
            self._seen[module_id] = task_id
            posted = self._pending.get(module_id)
            payload = posted[1] if posted and posted[0] == task_id else None
            handlers = list(self._handlers.get(module_id, ()))
            for handler in handlers:
                try:
                    handler(unpack(task_id), payload)
                except Exception as e:  # noqa: BLE001 — a broken projection must not kill the carrier
                    logger.debug(f"thalamus.relay.deliver: {e!r}")
