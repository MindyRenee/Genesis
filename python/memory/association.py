"""Association engine — Python port of src/daemon/association.rs.

Finds connections between memories and creates associative links, and
runs free-association dream passes. Operates entirely on the mind's
local :class:`EpisodicStore` — no IPC, no daemon locks.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from genesis_client.exceptions import EpisodeNotFound

from .episodic import ASSOCIATION_THRESHOLD, EpisodicStore, hamming_distance, simhash

# Over-fetch compensates for meta-memories filtered out below.
ASSOCIATION_CANDIDATE_LIMIT = 20
MAX_DREAM_HOPS = 10

_META_PREFIXES = ("[association]", "[dream-insight]")


def _is_meta_memory(text: str) -> bool:
    return text.startswith(_META_PREFIXES)


def _truncate_text(text: str, max_len: int) -> str:
    sanitized = text.replace("\t", " ")
    if len(sanitized) <= max_len:
        return sanitized
    return sanitized[:max_len] + "…"


@dataclass
class AssociationResult:
    new_associations: int = 0
    scanned: int = 0
    duplicates: int = 0


@dataclass
class DreamResult:
    insights: int = 0
    chain: list[int] = field(default_factory=list)
    max_depth: int = 0


def _find_associations(
    store: EpisodicStore, episode_hash: int, limit: int
) -> list[tuple[int, int]]:
    """(episode_id, hamming_distance) within threshold, closest first."""
    results = [
        (eid, dist)
        for eid, h in store.active_entries()
        if (dist := hamming_distance(episode_hash, h)) <= ASSOCIATION_THRESHOLD
    ]
    results.sort(key=lambda t: t[1])
    return results[:limit]


def _hash_exists_recent(
    store: EpisodicStore, target_hash: int, threshold: int, scan_count: int
) -> bool:
    ids = store.active_episode_ids()
    for eid in ids[-scan_count:]:
        h = store.episode_hash(eid)
        if h is not None and hamming_distance(target_hash, h) < threshold:
            return True
    return False


def associate(store: EpisodicStore, recent_ids: list[int], now_ms: int) -> AssociationResult:
    """Association pass over recently-stored episodes."""
    result = AssociationResult()
    for episode_id in recent_ids:
        result.scanned += 1
        try:
            episode = store.retrieve_episode(episode_id)
        except EpisodeNotFound:
            continue
        if _is_meta_memory(episode.text):
            continue

        associations = _find_associations(
            store, episode.association_hash, ASSOCIATION_CANDIDATE_LIMIT
        )
        for assoc_id, dist in associations:
            if assoc_id == episode_id:
                continue
            assoc_text = store.episode_text(assoc_id)
            if assoc_text is None or _is_meta_memory(assoc_text):
                continue

            ep_a = _truncate_text(episode.text, 200)
            ep_b = _truncate_text(assoc_text, 200)
            meta_text = (
                f"[association] episode {episode_id} ↔ episode {assoc_id}"
                f" (distance: {dist})\t{ep_a}\t{ep_b}"
            )
            meta_hash = simhash(meta_text)
            if _hash_exists_recent(store, meta_hash, 5, 200):
                result.duplicates += 1
                continue

            salience = 0.3 + (1.0 - dist / ASSOCIATION_THRESHOLD) * 0.4
            if (
                store.store_meta_episode(
                    now_ms, 2, 0, salience, [0.5] * 12, [0.5, 0.0, 0.2, 0.5], meta_text
                )
                is not None
            ):
                result.new_associations += 1
    return result


def dream(store: EpisodicStore, now_ms: int, max_hops: int = MAX_DREAM_HOPS) -> DreamResult:
    """Free-association dream pass through the memory graph."""
    result = DreamResult()
    ids = store.active_episode_ids()
    if not ids:
        return result

    rng = random.Random(now_ms)
    start_id = ids[rng.randrange(len(ids))]
    chain = [start_id]
    visited = {start_id}
    current_hash = store.episode_hash(start_id)
    if current_hash is None:
        return result

    for _ in range(max_hops):
        associations = _find_associations(store, current_hash, 5)
        if not associations:
            break
        next_id, _dist = associations[rng.randrange(len(associations))]
        if next_id in visited:
            break
        chain.append(next_id)
        visited.add(next_id)

        if len(chain) >= 3:
            start, end = chain[0], chain[-1]
            start_hash = store.episode_hash(start)
            end_hash = store.episode_hash(end)
            if start_hash is not None and end_hash is not None:
                direct_dist = hamming_distance(start_hash, end_hash)
                if direct_dist > ASSOCIATION_THRESHOLD:
                    start_text = store.episode_text(start) or ""
                    end_text = store.episode_text(end) or ""
                    insight_text = (
                        f"[dream-insight] episode {start} connects to episode {end}"
                        f" through {len(chain) - 1} hops (direct distance: {direct_dist})"
                        f"\t{_truncate_text(start_text, 200)}"
                        f"\t{_truncate_text(end_text, 200)}"
                    )
                    if (
                        store.store_meta_episode(
                            now_ms, 2, 9, 0.7, [0.5] * 12, [0.6, 0.2, 0.1, 0.6], insight_text
                        )
                        is not None
                    ):
                        result.insights += 1

        next_hash = store.episode_hash(next_id)
        if next_hash is None:
            break
        current_hash = next_hash

    result.max_depth = len(chain)
    result.chain = chain
    return result


def now_ms() -> int:
    return int(time.time() * 1000)
