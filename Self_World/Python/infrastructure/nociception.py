"""Nociception — the alarm her body feels when something is wrong.

One funnel for every error Genesis detects, whatever produced it:

- caught Python exceptions (``journal.record_error``)
- WARNING+-and-up log records, including the tailed ``daemon.log`` /
  ``retina.log`` streams — the Rust half's own cry for help — and the
  systemd journal watcher (``_ErrorAlarmHandler`` in ``genesis_cli``)
- module error codes read back off the daemon's manifest
  (``metronome`` telemetry poll)

Each producer calls :func:`signal`; the Mind-registered body routes
delivered alarms through the afferent pathways she already owns — the
interoceptive relay's unconditioned NE burst and PBN→CeA conditioning,
the ACC's ERN/FRN, the thalamic alert wire, and her own telemetry —
so an error is *felt*, *known*, and *motivating* rather than merely
logged. Nothing here is an urge: the alarm acts on her through her own
body, the way pain acts on a person.

Two timescales, because an error is both an event and a condition:

- **Alarm (phasic).** The same site cannot re-pain inside
  ``_MIN_INTERVAL_S`` — real nociception adapts, a repeating failure
  is one alarm, not a storm, and a permanently elevated cortisol would
  be the chronic-stress pathology, not the acute alarm.
- **Fault (tonic).** Every report — delivered or habituated — refreshes
  the site's entry in ``_faults``. A fault that keeps firing is still
  active even while its alarm is gated; the state only expires
  ``_FAULT_TTL_S`` after the last report. ``distress()`` reads the
  aggregate, and the metronome feeds it to the safeguard urge's
  integrity-threat signals and the metacognition heartbeat's
  ``error_code`` — she *is* injured while the faults are active, not
  just at the moment each alarm sounds.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)

# (site, summary, severity) — severity scales the impulse cascade.
_BodyFn = Callable[[str, str, float], None]

_body: _BodyFn | None = None
_last_signal: dict[str, float] = {}

# site -> (last_report, peak_severity): the ongoing fault state.
_faults: dict[str, tuple[float, float]] = {}

# One alarm per site per window. Five seconds is shorter than the
# catecholamine decay and longer than a crash-loop's retry cadence,
# so a flapping subsystem hurts once per bout, not once per attempt.
_MIN_INTERVAL_S = 5.0

# How long a site stays injured after its last report. Matches the
# distress window the metacognition heartbeat used to carry — long
# enough that a fault which stopped firing still reads as recent
# damage, short enough that a healed system recovers.
_FAULT_TTL_S = 90.0


def set_body(fn: _BodyFn | None) -> None:
    """Register the Mind-side responder, or clear it on teardown."""
    global _body
    _body = fn


def _sweep_faults(now: float) -> None:
    expired = [site for site, (seen, _sev) in _faults.items() if now - seen > _FAULT_TTL_S]
    for site in expired:
        del _faults[site]


def active_sites() -> dict[str, float]:
    """Sites currently injured: site -> peak severity, unexpired."""
    now = time.monotonic()
    _sweep_faults(now)
    return {site: sev for site, (_seen, sev) in _faults.items()}


def distress() -> float:
    """Aggregate fault state in [0, 1] — how injured she is right now.

    The worst site sets the floor; each additional simultaneous fault
    compounds it, saturating at full distress.
    """
    sites = active_sites()
    if not sites:
        return 0.0
    severities = sorted(sites.values(), reverse=True)
    return min(1.0, severities[0] + 0.2 * (len(severities) - 1))


def signal(site: str, summary: str, *, severity: float = 1.0) -> bool:
    """Report one error to her body. Returns True if it was delivered.

    Every report refreshes the fault state — habituated alarms still
    count as ongoing damage. Delivery is gated per site; the state is
    not. Never raises — an alarm that can crash its mind is worse than
    no alarm.
    """
    now = time.monotonic()
    severity = max(0.0, min(1.0, severity))
    _sweep_faults(now)
    prev = _faults.get(site)
    _faults[site] = (now, severity if prev is None else max(prev[1], severity))
    if now - _last_signal.get(site, 0.0) < _MIN_INTERVAL_S:
        return False
    _last_signal[site] = now
    fn = _body
    if fn is None:
        return False
    try:
        fn(site, summary, severity)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"nociception.signal: body rejected {site}: {e!r}")
        return False
    return True
