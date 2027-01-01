#!/usr/bin/env python3
"""Import every episode on the system into the Gabriel's horn.

Sources scanned (read-only — nothing here writes to them):

- ``episodes.db`` SQLite archives (id, timestamp, salience, tags, text)
- ``ltm_store.{meta,dat}`` pairs — the daemon's append-only store.
  ``.meta`` holds 64-byte index entries (see
  ``Self_World/Python/genesis_client/ltm_index.py``); ``.dat`` holds
  ``[u32 len][zlib payload]`` records whose payload is
  ``[event_type][source_module][pad:2][f32 tag x12][text]``
  (see ``Self_World/Rust/store/ltm.rs``).
- ``cognitive_journal.jsonl`` and ``notebooks/*_and_genesis.jsonl``
  journals — ``{"ts", "kind", "text"}`` rows (seconds→ms for notebooks).

Deduplication: an episode is identified by ``(text, timestamp)`` — the
same memory migrated between stores collapses to one horn entry.
Long texts (>200 chars) additionally dedup on text alone, since two
sources carrying the identical long passage are the same episode even
if timestamps were rounded differently. Legitimate short repeats
("ok", "yes") survive.

IDs: the first source to claim an original ``episode_id`` keeps it;
collisions and journal rows get fresh ids from ``ALLOC_BASE`` — far
above anything the daemon's counter will reach.

Provenance: each source maps to a ``source_module`` code; a manifest
(``horn_import_manifest.jsonl`` next to the horn save) records
``horn_id -> (source, original_id)`` for every imported episode.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO)]

from Inner_World.Python.latent_spaces.gabriels_horn import (  # noqa: E402
    ID_FLOOR,
    GabrielHornMemory,
)

HOME = Path.home()
DATA_DIR = Path.home() / ".local" / "share" / "genesis"
# Remapped/journal ids allocate from the store's own floor — one
# source of truth, so the namespaces can never drift apart.
ALLOC_BASE = ID_FLOOR

# ── LTM binary formats (mirrors Self_World/Rust/store/ltm.rs + ltm_index.py) ────
_LTM_ENTRY = struct.Struct("<QQQQII f 4f BB2x".replace(" ", ""))
_LTM_HEADER = 64
_LTM_ENTRY_SIZE = 64
_LTM_FLAG_DELETED = 0x01
_LTM_MAX_PAYLOAD = 256 * 1024


def iter_episodes_db(path: Path):
    """Yield episode dicts from an episodes.db archive."""
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error:
        return
    try:
        rows = con.execute(
            "SELECT episode_id, timestamp, salience, compact_tag,"
            " event_type, source_module, text FROM episodes"
        )
        for eid, ts, sal, tag, etype, smod, text in rows:
            if not text or not str(text).strip():
                continue
            emo: list[float] = []
            try:
                emo = [float(v) for v in json.loads(tag)][:12]
            except (ValueError, TypeError):
                pass
            yield {
                "orig_id": int(eid),
                "ts": int(ts),
                "text": str(text),
                "salience": float(sal),
                "event_type": int(etype),
                "source_module": int(smod),
                "emotional_tag": emo,
            }
    except sqlite3.Error:
        return
    finally:
        con.close()


def iter_ltm_store(directory: Path):
    """Yield episode dicts from an ltm_store.{meta,dat} pair."""
    meta_path = directory / "ltm_store.meta"
    dat_path = directory / "ltm_store.dat"
    if not meta_path.exists() or not dat_path.exists():
        return
    try:
        meta = meta_path.read_bytes()
        dat = dat_path.read_bytes()
    except OSError:
        return
    if len(meta) < _LTM_HEADER or meta[:4] != b"LTMM":
        return
    if len(dat) < 16:
        return
    available = (len(meta) - _LTM_HEADER) // _LTM_ENTRY_SIZE
    for i in range(available):
        off = _LTM_HEADER + i * _LTM_ENTRY_SIZE
        f = _LTM_ENTRY.unpack_from(meta, off)
        eid, data_offset, ts = f[0], f[1], f[2]
        comp_len, uncomp_len = f[4], f[5]
        salience = f[6]
        flags, smod = f[11], f[12]
        if flags & _LTM_FLAG_DELETED:
            continue
        if data_offset < 16 or data_offset + 4 > len(dat):
            continue
        if comp_len > _LTM_MAX_PAYLOAD * 2 or uncomp_len > _LTM_MAX_PAYLOAD:
            continue
        pos = int(data_offset)
        clen = struct.unpack_from("<I", dat, pos)[0]
        pos += 4
        if clen == 0 or clen > _LTM_MAX_PAYLOAD * 2 or pos + clen > len(dat):
            continue
        try:
            payload = zlib.decompress(dat[pos : pos + clen])
        except zlib.error:
            continue
        if len(payload) < 52:
            continue
        text = payload[52:].decode("utf-8", errors="replace")
        if not text.strip():
            continue
        emo = list(struct.unpack_from("<12f", payload, 4))
        yield {
            "orig_id": int(eid),
            "ts": int(ts),
            "text": text,
            "salience": float(salience),
            "event_type": int(payload[0]),
            "source_module": int(payload[1] or smod),
            "emotional_tag": emo,
        }


def iter_jsonl(path: Path, ts_is_seconds: bool = False):
    """Yield episode dicts from journal/notebook JSONL files."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        ts = row.get("ts", 0)
        try:
            ts_ms = int(float(ts) * (1000.0 if ts_is_seconds else 1.0))
        except (TypeError, ValueError):
            ts_ms = 0
        yield {
            # Negative synthetic id — always remapped; the manifest
            # records (source, line) for traceability.
            "orig_id": -(i + 1),
            "ts": ts_ms,
            "text": text[:4096],
            "salience": 0.5,
            "event_type": 0,
            "source_module": 0,
            "emotional_tag": [],
            "_line": i,
        }


def discover_sources() -> list[tuple[str, Path, str]]:
    """Find every episode-bearing file/dir, canonical stores first."""
    sources: list[tuple[str, Path, str]] = []

    def add(kind: str, path: Path, tag: str) -> None:
        """Add.

        Args:
            kind: The kind.
            path: The path to read from or write to.
            tag: The tag.
        """
        sources.append((kind, path, tag))

    # Live instance first — it owns the canonical id space.
    add("ltm", DATA_DIR, "live:ltm")
    add("db", DATA_DIR / "episodes.db", "live:episodes_db")
    add("ltm", HOME / ".local/share/genesis-spore", "spore:ltm")
    add("db", HOME / ".local/share/genesis-spore/episodes.db", "spore:episodes_db")
    add("ltm", HOME / "genesis-ltm-backup-20261224", "backup:ltm")
    add("ltm", HOME / "genesis-data-archive/unified", "unified:ltm")
    add("ltm", HOME / "genesis-data-archive/merged", "merged:ltm")
    for sub in ("genesis", "genesis-newborn", "genesis-october", "genesis-restored"):
        add("ltm", HOME / f"genesis-data-archive/runtime/{sub}", f"runtime:{sub}:ltm")
        extracted = (
            HOME / "genesis-data-archive/everything-downloads/ge.git/archives/"
            f"data-dirs/extracted/{sub}"
        )
        add("ltm", extracted, f"extracted:{sub}:ltm")
    add("ltm", HOME / "Desktop/genesis-october", "october:ltm")

    # Journals and notebooks — inner-life records, imported last.
    journal_paths = sorted(HOME.rglob("cognitive_journal.jsonl"))
    notebook_paths = sorted(HOME.rglob("mindy_and_genesis.jsonl"))
    for i, p in enumerate(journal_paths):
        if ".cache" in p.parts:
            continue
        rel = p.relative_to(HOME)
        add("jsonl", p, f"journal:{rel.parent.name}:{i}")
    for i, p in enumerate(notebook_paths):
        if ".cache" in p.parts:
            continue
        rel = p.relative_to(HOME)
        add("jsonl_seconds", p, f"notebook:{rel.parent.name}:{i}")
    return sources


def main() -> None:
    horn = GabrielHornMemory()
    horn_path = DATA_DIR / "horn_memory.sqlite"
    legacy_path = DATA_DIR / "horn_memory.npz"
    if horn_path.exists():
        horn.load(horn_path)
        print(f"loaded existing horn: {len(horn._coords)} episodes")
    elif legacy_path.exists():
        horn.load(legacy_path)
        print(f"loaded legacy npz horn: {len(horn._coords)} episodes")

    # Every id the store already knows — records AND coords. The two
    # sets differ (coord-less records exist, and coord-only rows would
    # ghost if re-placed), and store_episode guards on _records while
    # _place guards on _coords — a kept orig id must miss both.
    used_ids: set[int] = set(horn._records) | set(horn._coords)
    seen: set[bytes] = set()
    seen_long_text: set[bytes] = set()
    alloc = ALLOC_BASE
    manifest_path = DATA_DIR / "horn_import_manifest.jsonl"
    stats: dict[str, Any] = {
        "kept_id": 0,
        "remapped": 0,
        "dupes": 0,
        "imported": 0,
        "sources": {},
    }
    manifest = manifest_path.open("a")

    sources = discover_sources()
    for kind, path, tag in sources:
        stats["sources"][tag] = {"scanned": 0, "kept": 0}
        if kind == "db":
            it = iter_episodes_db(path)
        elif kind == "ltm":
            it = iter_ltm_store(path)
        elif kind == "jsonl":
            it = iter_jsonl(path)
        else:
            it = iter_jsonl(path, ts_is_seconds=True)

        for ep in it:
            stats["sources"][tag]["scanned"] += 1
            text = ep["text"].strip()
            if not text:
                continue
            tkey = hashlib.blake2b(f"{ep['ts']}|{text}".encode(), digest_size=16).digest()
            long_key = (
                hashlib.blake2b(text.encode(), digest_size=16).digest() if len(text) > 200 else None
            )
            if tkey in seen or (long_key is not None and long_key in seen_long_text):
                stats["dupes"] += 1
                continue
            seen.add(tkey)
            if long_key is not None:
                seen_long_text.add(long_key)

            orig = ep["orig_id"]
            if orig > 0 and orig not in used_ids:
                hid = orig
                stats["kept_id"] += 1
            else:
                # ALLOC_BASE ids can already be taken (fresh_episode_id
                # allocates from the same floor) — skip forward rather
                # than collide mid-import.
                while alloc in used_ids:
                    alloc += 1
                hid = alloc
                alloc += 1
                stats["remapped"] += 1
            used_ids.add(hid)

            horn.store_episode(
                hid,
                timestamp=ep["ts"],
                text=ep["text"][:4096],
                salience=ep["salience"],
                emotional_tag=ep["emotional_tag"],
                event_type=ep["event_type"],
                source_module=ep["source_module"],
            )
            manifest.write(
                json.dumps({"horn_id": hid, "source": tag, "orig_id": ep["orig_id"]}) + "\n"
            )
            stats["imported"] += 1
            stats["sources"][tag]["kept"] += 1

            # Bound RAM: the vector/key caches are pure memoization —
            # dropping them periodically costs recompute, not data.
            if stats["imported"] % 4000 == 0:
                horn._vec_cache.clear()
                horn._key_cache.clear()
                print(
                    f"  … {stats['imported']} imported ({stats['dupes']} dupes skipped)",
                    flush=True,
                )
        print(
            f"{tag}: scanned={stats['sources'][tag]['scanned']} "
            f"kept={stats['sources'][tag]['kept']} "
            f"(total imported={stats['imported']})",
            flush=True,
        )

    manifest.close()
    horn._vec_cache.clear()
    horn._key_cache.clear()
    print("saving horn…", flush=True)
    horn.save(horn_path)
    print(json.dumps({k: v for k, v in stats.items() if k != "sources"}, indent=2))
    print("per-source:")
    for tag, s in stats["sources"].items():
        print(f"  {tag}: {s}")
    print("horn stats:", json.dumps(horn.stats(), indent=2))


if __name__ == "__main__":
    main()
