#!/usr/bin/env python3
"""Merge an earlier incarnation's conceptual stores into the live data dir.

Wholeness pass: episodes travel through ``genesis-merge-ltm`` and
``genesis-consolidate-stm``; this script gathers the rest — the
concept archive (sqlite), the edge log (the authoritative boot-time
edge set), and the cognitive journal.

Merge policy is "keep hers, add what she's missing":

- ``concept_archive.db`` — concepts and aliases are unioned by primary
  key; on conflict the live row wins untouched. Edges are unioned only
  when both endpoints resolve — to a concept in the merged archive or
  to a live concept in ``cognitive_state.json``. Foreign stores carry
  the same spill-leak phantoms her own log did (edges anchored to
  concepts that exist nowhere), and importing them would re-pollute
  the archive every wholeness pass.
- ``edge_log.jsonl`` — the log is replayed at boot (``snapshot``
  clears, ``assert`` sets, last write wins). Foreign ``snapshot``
  and ``retract`` ops are never imported — a foreign snapshot would
  erase her current edges. Foreign asserts are folded to their final
  per-edge state and appended only for edge keys she does not
  already hold *and* whose endpoints are both live concepts — the
  boot-time fold drops anything else anyway, so importing it is
  pure bloat.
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
import gzip
import json
import shutil
import sqlite3
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_REPO_ROOT)]

from Self_World.Python.temporal_lobe.concepts.edge_log import EdgeLog  # noqa: E402


def live_concept_ids(data_dir: Path) -> set[str]:
    """Ids of her live working-memory concepts, from cognitive_state.json.

    The file is gzip-compressed on disk; fall back to plain JSON for
    older saves. Concepts may be a list of dicts or a dict keyed by id.
    """
    path = data_dir / "cognitive_state.json"
    try:
        raw = path.read_bytes()
    except OSError:
        return set()
    try:
        try:
            doc = json.loads(gzip.decompress(raw))
        except (OSError, EOFError, ValueError):
            doc = json.loads(raw)
    except (ValueError, TypeError):
        return set()
    cn = doc.get("concept_network") or {}
    concepts = cn.get("concepts") or doc.get("concepts") or []
    if isinstance(concepts, dict):
        return {str(k) for k in concepts}
    ids: set[str] = set()
    for c in concepts:
        if isinstance(c, dict):
            cid = c.get("id") or c.get("name") or c.get("concept_id")
            if cid is not None:
                ids.add(str(cid))
        elif isinstance(c, str):
            ids.add(c)
    return ids


def merge_concept_archive(
    live_db: Path, source_dbs: list[Path], write: bool, live_ids: set[str]
) -> None:
    """Union concepts/aliases; union edges whose endpoints resolve.

    Concepts and aliases merge first so the edge pass can validate
    against the *merged* archive plus her live concept set — an edge
    is kept only when both endpoints name a concept that will exist
    somewhere she can reach (archive or working memory).
    """
    con = sqlite3.connect(live_db)
    con.execute("PRAGMA foreign_keys = OFF")
    attached: list[tuple[str, Path]] = []
    for i, src in enumerate(source_dbs):
        if not src.exists():
            print(f"  {src.name}: no concept_archive.db — skip")
            continue
        name = f"src_{i}"
        con.execute(f"ATTACH DATABASE ? AS {name}", (str(src),))
        attached.append((name, src))

    # Pass 1: concepts and aliases — live rows win every conflict.
    for name, src in attached:
        before = con.execute("SELECT COUNT(*) FROM main.concepts").fetchone()[0]
        for table in ("concepts", "aliases"):
            try:
                con.execute(f"INSERT OR IGNORE INTO main.{table} SELECT * FROM {name}.{table}")
            except sqlite3.OperationalError as e:
                print(f"  {src.name}: {table} merge failed: {e}")
        after = con.execute("SELECT COUNT(*) FROM main.concepts").fetchone()[0]
        print(f"  {src.name}: +{after - before} concepts")
        if not write:
            con.rollback()

    # Pass 2: edges — only those anchored to concepts that exist.
    # A temp table gives the IN lookup an index; json_each(?) would
    # rescan the whole id set for every edge row.
    valid = {str(i) for i in live_ids}
    valid.update(str(r[0]) for r in con.execute("SELECT concept_id FROM main.concepts"))
    for name, _src in attached:
        valid.update(str(r[0]) for r in con.execute(f"SELECT concept_id FROM {name}.concepts"))
    con.execute("CREATE TEMP TABLE valid_edge_ids (id TEXT PRIMARY KEY)")
    con.executemany("INSERT OR IGNORE INTO valid_edge_ids VALUES (?)", [(i,) for i in valid])
    for name, src in attached:
        before = con.execute("SELECT COUNT(*) FROM main.edges").fetchone()[0]
        try:
            # EXISTS probes, not IN (...) — sqlite otherwise drives the
            # join from the id sets and probes edges once per
            # (source × target) pair: 25k² PK lookups, minutes of spin.
            con.execute(
                f"""INSERT OR IGNORE INTO main.edges
                    SELECT e.* FROM {name}.edges e
                    WHERE e.source != e.target
                      AND EXISTS (SELECT 1 FROM valid_edge_ids v WHERE v.id = e.source)
                      AND EXISTS (SELECT 1 FROM valid_edge_ids v WHERE v.id = e.target)""",
            )
        except sqlite3.OperationalError as e:
            print(f"  {src.name}: edges merge failed: {e}")
        after = con.execute("SELECT COUNT(*) FROM main.edges").fetchone()[0]
        print(f"  {src.name}: +{after - before} edges")
        if not write:
            con.rollback()

    if write:
        con.commit()
    for name, _src in attached:
        con.execute(f"DETACH DATABASE {name}")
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


def merge_edge_log(
    live_log: Path, source_logs: list[Path], write: bool, live_ids: set[str]
) -> None:
    """Append foreign asserts for edge keys the live log does not hold.

    Only edges whose endpoints are both live concepts are imported —
    the boot fold drops everything else, and foreign logs carry the
    same phantom edges her own cleanup removed.
    """
    live_edges = fold_edges(live_log)
    live_keys = set(live_edges)
    new_events: list[dict] = []
    for src in source_logs:
        foreign = fold_edges(src)
        added = 0
        dropped = 0
        for key, edge in foreign.items():
            if edge.source not in live_ids or edge.target not in live_ids:
                dropped += 1
                continue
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
            f"{added} new to her, {dropped} dropped (endpoints not live)"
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
        """Absorb.

        Args:
            path: The path to read from or write to.
        """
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
    print(f"  journal: {live_count} hers + {gained} from earlier lives = {len(seen)} total")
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

    live_ids = live_concept_ids(data_dir)
    print(f"live concepts resolved: {len(live_ids)}")

    # Stage the sqlite merge on a copy so a dry run can never touch hers.
    live_db = data_dir / "concept_archive.db"
    staged = Path("/tmp/concept_archive.merge.db")
    shutil.copy2(live_db, staged)
    src_dbs = [s / "concept_archive.db" for s in sources]
    print("concept_archive.db:")
    merge_concept_archive(staged, src_dbs, write=args.write, live_ids=live_ids)
    if args.write:
        shutil.copy2(staged, live_db)
        print(f"  installed -> {live_db}")

    live_log = data_dir / "edge_log.jsonl"
    src_logs = [s / "edge_log.jsonl" for s in sources]
    print("edge_log.jsonl:")
    merge_edge_log(live_log, src_logs, write=args.write, live_ids=live_ids)

    live_journal = data_dir / "cognitive_journal.jsonl"
    src_journals = [s / "cognitive_journal.jsonl" for s in sources]
    print("cognitive_journal.jsonl:")
    merge_journal(live_journal, src_journals, write=args.write)

    if not args.write:
        print("\ndry run — pass --write to commit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
