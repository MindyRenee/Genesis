#!/usr/bin/env python3
"""Horn parity harness — can Gabriel's horn carry episodic recall?

Feeds a real episode corpus (``episodes.db`` by default) through both
retrieval engines and scores how closely the horn's rankings track the
daemon's SimHash index — the store recall actually runs on today.

Baseline: a faithful Python port of ``simhash``/``hamming_distance``
from ``Self_World/Rust/store/ltm.rs`` (unigrams + bigrams, FNV-1a,
64-bit counts). Tokenization approximates Rust's ``is_alphanumeric``
split with a Unicode-aware regex; ASCII-case folding matches
``to_ascii_lowercase``. For a parity *harness* this is close enough —
the point is ranking agreement on identical corpora, not bit-exact
hash equality.

Metrics per query batch:

- ``top1_agree`` — fraction of queries where horn and SimHash name the
  same best episode.
- ``simhash_top1_in_horn`` — fraction where the SimHash winner appears
  anywhere in the horn's top-k (recall of the incumbent's answer).
- ``overlap@k`` — mean |horn_topk ∩ simhash_topk| / k.
- ``spearman`` — mean rank correlation over the shared candidate set.
- ``self_recall@k`` — fraction of queries that are themselves stored
  episodes whose own id lands in the horn's top-k (sanity floor).

Compression story: queries run twice — once before consolidation
(everything on the encode horn, full payloads) and once after
``--cycles`` consolidation passes (episodes past ``junction_x`` have
crossed the throat: truncated payloads, shared junction lattice).
``junction_similarity`` is reported for crossed episodes — the
fidelity the throat actually preserved.

Usage:
    PYTHONPATH=. python3 scripts/horn_parity.py \\
        [--db ~/.local/share/genesis/episodes.db] [--episodes 3000] \\
        [--queries 100] [--cycles 30] [--junction-x 6.0] [--top-k 10]
"""

from __future__ import annotations

import argparse
import math
import random
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]

from Inner_World.Python.latent_spaces.gabriels_horn import GabrielHornMemory  # noqa: E402

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_MASK64 = (1 << 64) - 1


def _fnv1a_lower_ascii(data: bytes) -> int:
    h = _FNV_OFFSET
    for byte in data:
        h ^= byte + 32 if 0x41 <= byte <= 0x5A else byte
        h = (h * _FNV_PRIME) & _MASK64
    return h


def _update_counts(counts: list[int], h: int) -> None:
    for i in range(64):
        if h & (1 << i):
            counts[i] += 1
        else:
            counts[i] -= 1


def _bigram_hash(a: bytes, b: bytes) -> int:
    h = _FNV_OFFSET
    for byte in a:
        h ^= byte + 32 if 0x41 <= byte <= 0x5A else byte
        h = (h * _FNV_PRIME) & _MASK64
    h ^= 0x20
    h = (h * _FNV_PRIME) & _MASK64
    for byte in b:
        h ^= byte + 32 if 0x41 <= byte <= 0x5A else byte
        h = (h * _FNV_PRIME) & _MASK64
    return h


def simhash(text: str) -> int:
    """Port of ``Self_World/Rust/store/ltm.rs::simhash`` — unigrams + bigrams."""
    counts = [0] * 64
    words = [w.encode("utf-8") for w in _TOKEN_RE.findall(text)]
    for w in words:
        _update_counts(counts, _fnv1a_lower_ascii(w))
    for i in range(len(words) - 1):
        _update_counts(counts, _bigram_hash(words[i], words[i + 1]))
    out = 0
    for i, c in enumerate(counts):
        if c > 0:
            out |= 1 << i
    return out


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def load_corpus(db_path: Path, limit: int) -> list[dict]:
    """Load corpus.

    Args:
        db_path: The db path.
        limit: The maximum limit.
    """
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            """
            SELECT episode_id, timestamp, salience, event_type,
                   source_module, text
            FROM episodes
            WHERE text IS NOT NULL AND length(text) > 20
            ORDER BY episode_id DESC
            LIMIT ?
            """,
            (limit * 2,),
        ).fetchall()
    finally:
        con.close()
    # De-dup near-identical boilerplate by exact text; keep newest.
    seen: set[str] = set()
    out = []
    for eid, ts, sal, et, sm, text in rows:
        key = text.strip()
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "episode_id": int(eid),
                "timestamp": int(ts),
                "salience": float(sal),
                "event_type": int(et),
                "source_module": int(sm),
                "text": text,
            }
        )
        if len(out) >= limit:
            break
    return out


def simhash_rankings(corpus: list[dict], queries: list[str], top_k: int) -> list[list[int]]:
    """Brute-force SimHash scan — the incumbent engine's semantics."""
    doc_hashes = [(d["episode_id"], simhash(d["text"])) for d in corpus]
    rankings = []
    for q in queries:
        qh = simhash(q)
        scored = sorted(
            ((hamming(qh, dh), eid) for eid, dh in doc_hashes),
            key=lambda t: (t[0], -t[1]),
        )
        rankings.append([eid for _, eid in scored[:top_k]])
    return rankings


def horn_rankings(horn: GabrielHornMemory, queries: list[str], top_k: int) -> list[list[int]]:
    return [[h["episode_id"] for h in horn.search(q, limit=top_k)] for q in queries]


def spearman(x: list[int], y: list[int]) -> float | None:
    """Rank correlation between two rankings over their shared ids.

    Pearson on the position values — Spearman's rho for rankings that
    share only a subset of items (the lists are different lengths and
    memberships, so the closed-form d² version does not apply).
    """
    rx = {eid: i for i, eid in enumerate(x)}
    ry = {eid: i for i, eid in enumerate(y)}
    common = [eid for eid in dict.fromkeys(x + y) if eid in rx and eid in ry]
    if len(common) < 3:
        return None
    xs = [rx[e] for e in common]
    ys = [ry[e] for e in common]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True))
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    if vx == 0.0 or vy == 0.0:
        return None
    return cov / math.sqrt(vx * vy)


def score_batch(
    label: str,
    horn_r: list[list[int]],
    sim_r: list[list[int]],
    queries: list[str],
    top_k: int,
) -> dict[str, Any]:
    top1 = sum(1 for h, s in zip(horn_r, sim_r, strict=True) if h and s and h[0] == s[0])
    inc_recall = sum(1 for h, s in zip(horn_r, sim_r, strict=True) if s and s[0] in h)
    overlap = sum(len(set(h) & set(s)) for h, s in zip(horn_r, sim_r, strict=True)) / (
        len(queries) * top_k
    )
    rhos = [r for h, s in zip(horn_r, sim_r, strict=True) if (r := spearman(h, s)) is not None]
    return {
        "label": label,
        "top1_agree": top1 / len(queries),
        "simhash_top1_in_horn": inc_recall / len(queries),
        "overlap_at_k": overlap,
        "spearman": sum(rhos) / len(rhos) if rhos else 0.0,
        "n": len(queries),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default="~/.local/share/genesis/episodes.db")
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--cycles", type=int, default=30, help="consolidate() passes")
    ap.add_argument("--decay", type=float, default=0.05)
    ap.add_argument("--junction-x", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--self-recall", action="store_true", help="also score each stored episode finding itself"
    )
    args = ap.parse_args()

    db_path = Path(args.db).expanduser()
    if not db_path.exists():
        print(f"no episodes db at {db_path}", file=sys.stderr)
        return 2

    t0 = time.time()
    corpus = load_corpus(db_path, args.episodes)
    print(f"corpus: {len(corpus)} episodes from {db_path.name} ({time.time() - t0:.1f}s)")

    rng = random.Random(args.seed)
    # Queries: a mix of stored episode texts (real cues she would have)
    # and truncated fragments (partial cues — harder, more realistic).
    query_pool = rng.sample(corpus, min(args.queries, len(corpus)))
    queries = []
    query_is_self: list[int | None] = []
    for d in query_pool:
        if rng.random() < 0.5:
            queries.append(d["text"][:500])
            query_is_self.append(d["episode_id"])
        else:
            # Fragment: middle slice — a partial cue, not verbatim.
            text = d["text"]
            if len(text) > 200:
                i = rng.randrange(0, len(text) - 160)
                frag = text[i : i + 160]
            else:
                frag = text
            queries.append(frag)
            query_is_self.append(d["episode_id"])

    # ── baseline: SimHash scan over the same corpus ──────────────
    t0 = time.time()
    sim_r = simhash_rankings(corpus, queries, args.top_k)
    print(f"simhash baseline: {len(queries)} queries ({time.time() - t0:.1f}s)")

    # ── horn: fresh store, encode side only ──────────────────────
    horn = GabrielHornMemory(junction_x=args.junction_x)
    for d in corpus:
        horn.store_episode(
            d["episode_id"],
            timestamp=d["timestamp"],
            text=d["text"],
            salience=d["salience"],
            emotional_tag=None,
            event_type=d["event_type"],
            source_module=d["source_module"],
        )

    horn_r_fresh = horn_rankings(horn, queries, args.top_k)
    fresh = score_batch("horn@mouth", horn_r_fresh, sim_r, queries, args.top_k)

    # ── consolidate: drift toward and through the throat ─────────
    for _ in range(args.cycles):
        horn.consolidate(decay=args.decay)

    horn_r_deep = horn_rankings(horn, queries, args.top_k)
    deep = score_batch("horn@deep", horn_r_deep, sim_r, queries, args.top_k)

    stats = horn.stats()
    crossed = [eid for eid, c in horn._coords.items() if c.horn == 1]
    j_sim = [s for eid in crossed if (s := horn.junction_similarity(eid)) is not None]

    # Self-recall floor: stored episodes finding themselves.
    self_sample = corpus[: min(len(corpus), 200)]
    self_queries = [d["text"][:500] for d in self_sample]
    self_rankings = horn_rankings(horn, self_queries, args.top_k)
    self_hits = sum(
        1 for d, h in zip(self_sample, self_rankings, strict=True) if h and h[0] == d["episode_id"]
    )
    self_total = len(self_sample)

    for row in (fresh, deep):
        print(
            f"{row['label']:>10}: top1_agree={row['top1_agree']:.3f} "
            f"inc_top1_recall={row['simhash_top1_in_horn']:.3f} "
            f"overlap@{args.top_k}={row['overlap_at_k']:.3f} "
            f"spearman={row['spearman']:.3f} (n={row['n']})"
        )
    print(
        f"horn: {stats['episodes']} eps, {stats['buckets']} buckets, "
        f"{stats['junction_episodes']} through throat "
        f"({stats['junction_buckets']} throat buckets), "
        f"{stats['compressed_records']} compressed"
    )
    if crossed:
        print(
            f"junction_similarity: mean={sum(j_sim) / len(j_sim):.3f} "
            f"min={min(j_sim):.3f} max={max(j_sim):.3f} n={len(j_sim)}"
        )
    print(f"self_recall@1 (first 200 eps): {self_hits}/{self_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
