"""Consolidation — the mind's own STM→LTM promotion pass.

Port of ``ConsolidationEngine::consolidate`` (src/daemon/consolidation.rs)
onto the mind's local :class:`EpisodicStore`. The daemon still owns the
STM ring buffer — it is body working memory — so the pass works in two
IPC round-trips:

1. ``scan_stm`` returns unconsolidated ring entries with their slots.
2. Each entry is scored (``salience * consolidation_weight``, gated by
   the memory plasticity gate and the Overwhelmed phase) and stored
   into the local episodic store.
3. ``commit_consolidation`` marks the promoted slots and records the
   new LTM count in the core state's memory pointers.

No daemon lock is held across the store writes — the body and the
mind's memory are finally separate organs.
"""

from __future__ import annotations

import logging
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from genesis_client import GenesisClient

from .episodic import EpisodicStore, compact_tag_from_12

logger = logging.getLogger(__name__)

# Mirror of CONSOLIDATION_THRESHOLD in src/daemon/tick.rs.
CONSOLIDATION_THRESHOLD = 0.15

# MentalPhase::Overwhelmed blocks consolidation entirely (plasticity
# is shut down under overload). Phase IDs mirror src/state/zones.rs.
_PHASE_OVERWHELMED = 7


@dataclass(slots=True)
class StmEntry:
    slot: int
    timestamp: int
    event_type: int
    source_module: int
    salience: float
    emotional_tag: list[float]
    text: str


def decode_stm_scan(resp: bytes) -> list[StmEntry]:
    """Decode a SCAN_STM payload into unconsolidated entries."""
    if len(resp) < 4:
        return []
    (count,) = struct.unpack_from("<I", resp, 0)
    out: list[StmEntry] = []
    off = 4
    for _ in range(count):
        if off + 8 + 8 + 1 + 1 + 4 + 48 + 2 > len(resp):
            break
        slot, ts = struct.unpack_from("<QQ", resp, off)
        off += 16
        event_type = resp[off]
        source_module = resp[off + 1]
        off += 2
        (salience,) = struct.unpack_from("<f", resp, off)
        off += 4
        tag = list(struct.unpack_from("<12f", resp, off))
        off += 48
        (text_len,) = struct.unpack_from("<H", resp, off)
        off += 2
        text = resp[off : off + text_len].decode("utf-8", errors="replace")
        off += text_len
        out.append(StmEntry(slot, ts, event_type, source_module, salience, tag, text))
    return out


def consolidate(client: GenesisClient, store: EpisodicStore) -> int:
    """Run one consolidation pass. Returns episodes promoted to LTM."""
    entries = decode_stm_scan(client.scan_stm())
    if not entries:
        return 0

    state = client.get_state()
    gate = getattr(state, "memory_plasticity_gate", None)
    if gate is None:
        gate = getattr(state, "plasticity_gate", 0.5)
    weight = getattr(state, "consolidation_weight", 0.5)
    phase = getattr(state, "emergent_phase", -1)

    if gate <= 0.1 or phase == _PHASE_OVERWHELMED:
        return 0

    promoted: list[tuple[int, int]] = []
    for e in entries:
        if e.salience * weight < CONSOLIDATION_THRESHOLD:
            continue
        tag = [max(0.0, min(1.0, float(v))) for v in e.emotional_tag[:12]]
        tag += [0.0] * (12 - len(tag))
        eid = store.store(
            e.timestamp,
            e.salience,
            tag,
            compact_tag_from_12(tag),
            e.event_type,
            e.source_module,
            e.text,
        )
        if eid is not None:
            promoted.append((e.slot, e.timestamp))

    if not promoted:
        return 0
    client.commit_consolidation(promoted, store.count())
    return len(promoted)
