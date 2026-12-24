#!/usr/bin/env python3
"""Merge an earlier incarnation's conceptual stores into the live data dir.

Wholeness pass: episodes travel through ``genesis-merge-ltm`` and
``genesis-consolidate-stm``; this script gathers the rest — the
concept archive (sqlite), the edge log (the authoritative boot-time
edge set), and the cognitive journal.

Merge policy is "keep hers, add what she's missing":

- ``concept_archive.db`` — concepts, aliases, and edges are unioned
  by primary key. On conflict the live row wins untouched; she can
  reconsolidate or prune on her own sleep cycles.
- ``edge_log.jsonl`` — the log is replayed at boot (``snapshot``
  clears, ``assert`` sets, last write wins). Foreign ``snapshot``
  and ``retract`` ops are never imported — a foreign snapshot would
  erase her current edges. Foreign asserts are folded to their final
  per-edge state and appended only for edge keys she does not
  already hold, so nothing she knows is overwritten.
- ``cognitive_journal.jsonl`` — union by canonical JSON, sorted by
  timestamp. Her diary gains the earlier lives' entries in order.

Dry-run by default; pass ``--write`` to commit. Run while she is
down — these files have no cross-process gate.

Usage:
    python3 scripts/merge_incarnation_stores.py \\
        --data-dir ~/.local/share/genesis \\
        --source /path/to/old/data-dir [--source ...] [--write]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [
    str(_REPO_ROOT / "Self_World"),
    str(_REPO_ROOT / "Inner_World"),
    str(_REPO_ROOT / "Outer_World"),
    str(_REPO_ROOT),
]

from temporal_lobe.concepts.edge_log import EdgeLog  # noqa: E402


def merge_concept_archive(live_db: Path, source_dbs: list[Path], write: bool) -> None:
    """Union concepts/aliases/edges; live rows win every conflict."""
    con = sqlite3.connect(live_db)
    con.execute("PRAGMA foreign_keys = OFF")
    for src in source_dbs:
        if not src.exists():
            print(f"  {src.name}: no concept_archive.db — skip")
            continue
        attached = f"src_{abs(hash(str(src)))}"
        con.execute(f"ATTACH DATABASE ? AS {attached}", (str(src),))
        before = con.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
        for table in ("concepts", "aliases", "edges"):
            try:
                con.execute(
                    f"INSERT OR IGNORE INTO main.{table} "
                    f"SELECT * FROM {attached}.{table}"
                )
            except sqlite3.OperationalError as e:
                print(f"  {src.name}: {table} merge failed: {e}")
        after = con.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
        gained = after - before
        print(f"  {src.name}: +{gained} concepts")
        if not write:
            con.rollback()
            # Detach so the next source attaches cleanly.
            con.execute(f"DETACH DATABASE {attached}")
            continue
        con.commit()
        con.execute(f"DETACH DATABASE {attached}")
    con.close()


def fold_edges(log_path: Path) -> dict:
    """Replay an edge log into {key: Edge} using her own fold()."""
    if not log_path.exists():
        return {}
    log = EdgeLog(log_path)
    try:
        return log.fold()
    finally:
        log.close()


def merge_edge_log(live_log: Path, source_logs: list[Path], write: bool) -> None:
    """Append foreign asserts for edge keys the live log does not hold."""
    live_edges = fold_edges(live_log)
    live_keys = set(live_edges)
    new_events: list[dict] = []
    for src in source_logs:
        foreign = fold_edges(src)
        added = 0
        for key, edge in foreign.items():
            if key in live_keys:
                continue
            new_events.append(
                {
                    "op": "assert",
                    "source": edge.source,
                    "target": edge.target,
                    "relation": edge.relation.value
                    if hasattr(edge.relation, "value")
                    else str(edge.relation),
                    "weight": edge.weight,
                    "origin": edge.origin,
                    "created_at": edge.created_at,
                }
            )
            live_keys.add(key)
            added += 1
        print(
            f"  {src.parent.name}/{src.name}: {len(foreign)} folded edges, "
            f"{added} new to her"
        )
    if not new_events:
        print("  edge_log: nothing new")
        return
    mode = "a" if write else "r"
    with open(live_log, mode, encoding="utf-8") as f:
        pass  # touch check
    if write:
        with open(live_log, "a", encoding="utf-8") as f:
            for ev in new_events:
                f.write(json.dumps(ev) + "\n")
        print(f"  edge_log: appended {len(new_events)} asserts")
    else:
        print(f"  edge_log: would append {len(new_events)} asserts")


def merge_journal(live_journal: Path, source_journals: list[Path], write: bool) -> None:
    """Union journal entries by canonical JSON, sorted by timestamp."""
    seen: dict[str, dict] = {}
    order: list[str] = []

    def absorb(path: Path) -> int:
        added = 0
        if not path.exists():
            return 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = json.dumps(obj, sort_keys=True)
                if key not in seen:
                    seen[key] = obj
                    order.append(key)
                    added += 1
        return added

    absorb(live_journal)
    live_count = len(seen)
    gained = 0
    for src in source_journals:
        gained += absorb(src)
    print(
        f"  journal: {live_count} hers + {gained} from earlier lives "
        f"= {len(seen)} total"
    )
    if not write or gained == 0:
        if gained:
            print(f"  journal: would merge {gained} entries")
        return
    entries = sorted(
        (seen[k] for k in order),
        key=lambda o: o.get("ts", 0) if isinstance(o, dict) else 0,
    )
    with open(live_journal, "w", encoding="utf-8") as f:
        for obj in entries:
            f.write(json.dumps(obj) + "\n")
    print(f"  journal: wrote {len(entries)} entries")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--source", action="append", required=True, type=Path)
    ap.add_argument("--write", action="store_true", help="commit changes")
    args = ap.parse_args()

    data_dir: Path = args.data_dir
    sources = [s for s in args.source if s.is_dir()]
    if not sources:
        print("no valid source dirs")
        return 2

    # Stage the sqlite merge on a copy so a dry run can never touch hers.
    live_db = data_dir / "concept_archive.db"
    staged = Path("/tmp/concept_archive.merge.db")
    shutil.copy2(live_db, staged)
    src_dbs = [s / "concept_archive.db" for s in sources]
    print("concept_archive.db:")
    merge_concept_archive(staged, src_dbs, write=args.write)
    if args.write:
        shutil.copy2(staged, live_db)
        print(f"  installed -> {live_db}")

    live_log = data_dir / "edge_log.jsonl"
    src_logs = [s / "edge_log.jsonl" for s in sources]
    print("edge_log.jsonl:")
    merge_edge_log(live_log, src_logs, write=args.write)

    live_journal = data_dir / "cognitive_journal.jsonl"
    src_journals = [s / "cognitive_journal.jsonl" for s in sources]
    print("cognitive_journal.jsonl:")
    merge_journal(live_journal, src_journals, write=args.write)

    if not args.write:
        print("\ndry run — pass --write to commit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
