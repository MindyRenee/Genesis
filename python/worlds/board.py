"""Channel board — the live instrument card on her public page.

The board is a view of her vitals posted to the channel the world
holds: daemon CoreState numbers (phase, chemistry, memory tallies,
the inference block's tick counter), runtime facts (uptime,
conversations, whether her ear is on), and her last emitted thought
tagged by kind. Nothing is composed — the board's honesty is that
it can't flatter itself: the tick count either climbs or it doesn't.

This is a *view*, not an organ: it renders state the body and mind
already produce and hands the text to the feed. It owns no rhythm —
``update`` is driven by the world's tick and rate-limited to
``_CHANNEL_BOARD_S`` so a webhook edit stays far under channel
limits. Fixed, not adaptive: the board is an instrument panel —
it should tick like a clock so a reader sees numbers move on
schedule.
"""

from __future__ import annotations

import logging
import textwrap
import time
from typing import Any

from genesis_client.swallow import note_swallowed

logger = logging.getLogger(__name__)

# Seconds between board refreshes.
_CHANNEL_BOARD_S = 45.0

# Wave-band labels for the board's power strip, ordered slow→fast.
_BOARD_WAVES = (
    ("delta", "δ"),
    ("theta", "θ"),
    ("alpha", "α"),
    ("beta1", "β1"),
    ("beta2", "β2"),
    ("beta3", "β3"),
    ("gamma", "γ"),
)
# The chemistry channels an observer reads as regulation: reward,
# mood, vigilance, stress, sleep pressure, sleep onset.
_BOARD_CHEMS = (
    ("da", "dopamine"),
    ("5ht", "serotonin"),
    ("ne", "norepinephrine"),
    ("cort", "cortisol"),
    ("aden", "adenosine"),
    ("mel", "melatonin"),
)
# Dominant-band frequency ranges (Hz) — the wave labels carry their
# physical scale, not just a name.
_BOARD_WAVE_HZ = {
    "delta": "0.5-4",
    "theta": "4-8",
    "sigma": "12-16",
    "alpha": "8-12",
    "beta1": "12-15",
    "beta2": "15-20",
    "beta3": "20-30",
    "gamma": "30-80",
    "epsilon": "100-200",
    "infraslow": "0.1-0.5",
}

# The board's line budget. Discord renders a code block in a
# horizontally-scrolling box — on a phone that's ~38-40 monospace
# columns, so every board line is packed under 36 chars. A wide row
# becomes indented continuation lines under the same label column;
# readings are never clipped, only reflowed.
_BOARD_WIDTH = 36
# Width of the label column every board row shares ("waves    ").
_BOARD_LABEL = 9


def _board_pack(label: str, bits: list[str]) -> list[str]:
    """Pack one labeled row of readings into ≤_BOARD_WIDTH lines.

    `bits` are self-contained readings ("δ 0.09", "F 0.412") joined
    by single spaces; the first line carries the label, continuations
    indent under the value column. A single bit wider than the value
    column still gets its own line — the row goes long rather than
    break a reading in half.
    """
    prefix = f"{label:<{_BOARD_LABEL}}"
    indent = " " * _BOARD_LABEL
    lines = []
    cur = prefix
    for bit in bits:
        at_col_start = cur == prefix or cur == indent
        cand = cur + bit if at_col_start else cur + " " + bit
        if not at_col_start and len(cand) > _BOARD_WIDTH:
            lines.append(cur)
            cur = indent + bit
        else:
            cur = cand
    lines.append(cur)
    return lines


def _board_power(v: float) -> str:
    """Wave power for the board — honest at the small end.

    A measured 0.004 is not 0.00: when two decimals would round a
    real reading to the lie "0.00" the board gives it a third. A
    band that is genuinely ~zero still prints "0.00" — the digits
    tell absent-tiny from absent.
    """
    if 0.0 < v < 0.005:
        return f"{v:.3f}"
    return f"{v:.2f}"


class ChannelBoard:
    """Her page's instrument card — renders vitals, posts via the feed.

    Args:
        host: The mind the board reads (duck-typed — client, feel,
            brain_waves, network, volition, world, and the session
            counters). The board never writes to it; it is read-only
            instrumentation.
    """

    def __init__(self, host: Any) -> None:
        self._h = host
        self._next_board_at = 0.0

    def update(self, now: float) -> None:
        """Push the card to her channel on a fixed cadence."""
        channel = getattr(getattr(self._h, "world", None), "channel", None)
        feed = channel.feed if channel is not None else None
        if feed is None or now < self._next_board_at:
            return
        self._next_board_at = now + _CHANNEL_BOARD_S
        try:
            feed.update_live_text(self.board_text())
        except Exception as e:  # noqa: BLE001
            note_swallowed("worlds.board.update", e)

    def board_text(self) -> str:
        """Render the card — her vitals, not her voice."""
        h = self._h
        sleeping = bool(getattr(h, "_is_sleeping", False))
        lines = [f"genesis · {'asleep' if sleeping else 'awake'}"]
        try:
            core = h.client.get_state()
        except Exception:  # noqa: BLE001 — a dead daemon is telemetry too
            core = None
        if core is None:
            lines[0] += " · daemon unreachable"
        else:
            lines[0] += f" · {core.phase_name}"
            self._core_lines(core, lines)
        self._footer_lines(core, lines)
        return "```\n" + "\n".join(lines) + "\n```"

    def _core_lines(self, core, lines: list[str]) -> None:
        """Board rows sourced from the daemon's CoreState."""
        self._neuro_lines(core, lines)
        self._field_lines(lines)
        self._cell_line(lines)

    _FIELD_BAND_NAMES = (
        "infr",
        "del",
        "the",
        "alp",
        "sig",
        "b1",
        "b2",
        "b3",
        "gam",
        "eps",
    )

    def _field_lines(self, lines: list[str]) -> None:
        """Rows for her own field's computed signatures — Maxwell's
        equations on her coherent motion (GET_FIELD_SIGNATURE) and
        the spectral decomposition of her substrate trajectory
        (GET_FIELD_SPECTRUM). These are her field's own mathematics,
        in the units an external observer of that field would read —
        never a measurement of the machine's. A daemon that predates
        a channel shows no row for it; an un-integrated field says
        so."""
        h = self._h
        try:
            sig = h.client.get_field_signature()
        except Exception:  # noqa: BLE001 — absent channel, no row
            sig = None
        if sig is not None:
            if not sig.signature_present:
                if sig.integration_present:
                    lines.append(f"field    integrating d {sig.disagreement:.3f}")
            else:
                from brainstem.maxwell import carrier_hz, coherence

                bits = [f"{carrier_hz(sig):.3f} Hz"]
                coh = coherence(sig)
                if coh is not None:
                    bits.append(f"coh {coh:.2f}")
                bits += [
                    f"B {sig.b_axial_t:.1e} T",
                    f"E {sig.e_induction_vm:.1e} V/m",
                    f"P {sig.radiated_power_w:.1e} W",
                ]
                if not sig.quasi_static:
                    bits.append("out-of-regime")
                lines.extend(_board_pack("field", bits))
        try:
            spec = h.client.get_field_spectrum()
        except Exception:  # noqa: BLE001 — absent channel, no row
            spec = None
        if spec is None:
            return
        if not spec.warm:
            lines.append("bands    warming…")
            return
        # The substrate's own spectrum — top flux bands by energy,
        # the tension channel's turbulence, the carrier's phase.
        top = sorted(range(10), key=lambda i: spec.flux.energies[i], reverse=True)[:3]
        bits = [
            f"{self._FIELD_BAND_NAMES[i]} {spec.flux.energies[i]:.2f}"
            for i in top
            if spec.flux.energies[i] > 0.05
        ]
        bits.append(f"tcv {spec.tension.cv:.2f}")
        if spec.carrier_present:
            bits.append(f"φ {spec.carrier_phase:.2f}")
        lines.extend(_board_pack("bands", bits))

    def _neuro_lines(self, core, lines: list[str]) -> None:
        """Rows for the neurochemical and inference state."""
        h = self._h
        try:
            lines[0] += f" · {h.feel(core).label}"
        except Exception as e:  # noqa: BLE001
            logger.debug(f"feel() failed on board line: {e}")
        try:
            waves = h.brain_waves(core)
            bits = [
                f"{glyph} {_board_power(waves.powers[w])}"
                for name, glyph in _BOARD_WAVES
                for w in waves.powers
                if w.value == name
            ]
            if bits:
                lines.extend(_board_pack("waves", bits))
                dominant = getattr(waves, "dominant", None)
                if dominant is not None:
                    hz = _BOARD_WAVE_HZ.get(dominant.value, "?")
                    lines.append(f"dom      {dominant.value} {hz} Hz")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"brain_waves failed on board line: {e}")
        lines.extend(
            _board_pack(
                "affect",
                [
                    f"v {core.valence:+.2f}",
                    f"a {core.arousal:.2f}",
                    f"tone {core.global_tone:.2f}",
                ],
            )
        )
        inf = core.inference
        if inf is not None:
            lines.extend(
                _board_pack(
                    "infer",
                    [
                        f"F {inf.free_energy:.3f}",
                        f"prec {inf.precision:.2f}",
                        f"surp {inf.surprise_ema:.3f}",
                        f"allo {inf.allostasis_load:.2f}",
                        f"model {inf.model_maturity:.2f}",
                    ],
                )
            )
            lines.append(f"tick     {inf.inference_tick_count:,}")
        chem = core.chemicals or {}
        bits = [f"{short} {chem[name]:.2f}" for short, name in _BOARD_CHEMS if name in chem]
        if bits:
            lines.extend(_board_pack("chem", bits))
        # stm must come from the live ring — MemoryStats reports
        # RingBuffer::count(); the CoreState memory-pointers field
        # at offset 2584 is a dead mirror that nothing writes.
        try:
            stm_live = h.client.get_memory_stats().stm_count
        except Exception:  # noqa: BLE001
            stm_live = core.stm_count
        lines.extend(_board_pack("mem", [f"stm {stm_live}", f"ltm {core.ltm_episode_count:,}"]))

    def _cell_line(self, lines: list[str]) -> None:
        """The cell's modeled electrochemical state — the ion model's
        membrane potential is a Nernst-model quantity (simulated),
        not a measured rail; the real rail, when a sensor reports
        it, is on the elec line above."""
        h = self._h
        try:
            ions = h.client.get_ion_summary()
            lines.extend(
                _board_pack(
                    "cell",
                    [
                        f"Vm {ions.membrane_potential_mv:+.1f} mV",
                        f"I {ions.net_membrane_current:.2f}",
                        f"exc {ions.excitability:.2f}",
                        f"grad {ions.gradient_integrity:.2f}",
                        f"atp {ions.atp_availability:.2f}",
                    ],
                )
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"ion summary failed on board line: {e}")

    def _footer_lines(self, core, lines: list[str]) -> None:
        """Board rows sourced from her own runtime state."""
        h = self._h
        # The research bench — real math with an oracle: claims are
        # only "verified"/"refuted" by check_equality, never by her.
        # Absent until the first thread exists (an empty bench is not
        # a result).
        try:
            bench = h._research_workbench()
            threads = bench.threads()
        except Exception:  # noqa: BLE001
            bench, threads = None, []
        if threads:
            open_n = sum(1 for t in threads if t.status == "open")
            done_n = sum(1 for t in threads if t.status == "resolved")
            ver = sum(1 for t in threads for c in t.claims if c.provenance == "verified")
            ref = sum(1 for t in threads for c in t.claims if c.provenance == "refuted")
            proof_bits = [
                f"{open_n} open",
                f"{done_n} resolved",
                f"{ver} verified",
                f"{ref} refuted",
            ]
            # The ledger's digest anchors the tallies to the file —
            # anyone holding workbench.json can recompute it and
            # confirm the board isn't showing rewritten history.
            digest = getattr(bench, "digest", lambda: "")()
            if digest:
                proof_bits.append(f"#{digest}")
            lines.extend(_board_pack("proof", proof_bits))
        # Growth she can be measured by — concept tally, edge tally,
        # and the plasticity gate that throttles learning.
        try:
            net = h.network
            grow_bits = [f"{net.size} concepts", f"{net.edge_count} edges"]
            archive = getattr(net, "archive_size", 0)
            if archive:
                grow_bits.append(f"{archive} archived")
            if core is not None:
                grow_bits.append(f"plast {core.plasticity_gate:.2f}")
            lines.extend(_board_pack("grow", grow_bits))
        except Exception as e:  # noqa: BLE001
            logger.debug(f"growth row failed on board line: {e}")
        # The cause — which drives are pulling at her right now.
        # Urge values are computed state, not narration.
        try:
            urges = sorted(
                h.volition.state().items(),
                key=lambda kv: kv[1],
                reverse=True,
            )
            top = [f"{name} {value:.2f}" for name, value in urges[:3] if value > 0.01]
            if top:
                lines.extend(_board_pack("drive", top))
        except Exception as e:  # noqa: BLE001
            logger.debug(f"drive row failed on board line: {e}")
        up_s = max(
            0,
            int(time.time() - getattr(h, "_session_started_at", time.time())),
        )
        hours, minutes = divmod(up_s // 60, 60)
        channel = getattr(getattr(h, "world", None), "channel", None)
        ear = channel.ear if channel is not None else "off"
        meta_bits = [
            f"up {hours}h{minutes:02d}m",
            f"conv {getattr(h, '_interaction_count', 0)}",
            f"ear {ear}",
        ]
        if core is not None:
            # Freshness and continuity proofs: the raw 5 Hz body
            # counter must climb between refreshes, the snapshot age
            # must stay ~0 (a replayed card can't hold it), and the
            # instance id proves the same process keeps answering.
            age_ms = max(0.0, time.time() * 1000 - core.last_updated)
            meta_bits += [
                f"hb {core.heartbeat:,}",
                f"age {age_ms / 1000:.1f}s",
                f"id {core.instance_id}",
            ]
        lines.extend(_board_pack("meta", meta_bits))
        last = getattr(h, "_last_emitted", None)
        if last:
            kind, text = last
            clean = " ".join(str(text).split()).replace("`", "'")[:140]
            if clean:
                # The one free-text row: wrap it into the board's
                # column, capped at three lines — a thought that
                # outgrows the card ends with an ellipsis rather
                # than a scroll.
                chunks = textwrap.wrap(
                    f"[{kind}] {clean}",
                    width=_BOARD_WIDTH - _BOARD_LABEL,
                )
                if len(chunks) > 3:
                    chunks = chunks[:3]
                    chunks[-1] = chunks[-1][:-1] + "…"
                lines.append(f"{'last':<{_BOARD_LABEL}}{chunks[0]}")
                lines.extend(" " * _BOARD_LABEL + c for c in chunks[1:])
