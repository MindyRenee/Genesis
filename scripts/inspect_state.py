#!/usr/bin/env python3
"""Inspect Genesis's data directory — a read-only survey of every store.

Prints a per-store summary: row counts and schemas for the SQLite
databases, keys/shapes for the numpy archives, line counts and
first/last records for the JSONL logs, top-level keys for the JSON
state files, and sizes for the custom binary stores (which only the
daemon's own code can decode — see docs/man/genesis-memory.7).

Nothing here writes: SQLite files are opened read-only via URI mode,
and every other file is only stat'ed or streamed.

Usage:
    python3 scripts/inspect_state.py [--data-dir DIR] [--json] [--verbose]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sqlite3
import sys
import zipfile
from pathlib import Path
from typing import Any

SQLITE_STORES = ("episodes.db", "concept_archive.db", "horn_memory.sqlite")
NPZ_STORES = (
    "concept_vectors.npz",
    "embeddings.npz",
    "holographic_graph.npz",
    "horn_memory.npz",
    "vq_codebook.npz",
)
JSONL_STORES = (
    "edge_log.jsonl",
    "cognitive_journal.jsonl",
    "horn_import_manifest.jsonl",
    "ltm_export.jsonl",
)
JSON_STORES = (
    "cognitive_state.json",
    "user_profile.json",
    "identity.json",
    "pattern_weights.json",
    "method_library.json",
    "system_baseline.json",
    "continuity.json",
    "dyadic_persons.json",
    "gameplay.json",
    "face_clusters.json",
    "task_competence.checkpoint.json",
)
BINARY_STORES = (
    "core_state.bin",
    "stm_ring.bin",
    "ltm_store.bundles",
    "ltm_store.dat",
    "ltm_store.meta",
    "ltm_store.traces",
    "inference_model.bin",
)


def default_data_dir() -> Path:
    """Mirror the daemon's resolution: GENESIS_DATA_DIR, else ~/.local/share/genesis."""
    env = os.environ.get("GENESIS_DATA_DIR")
    if env:
        return Path(env)
    return Path.home() / ".local" / "share" / "genesis"


def human(n: int | float) -> str:
    """Compact byte/count formatting."""
    n = float(n)
    for unit in ("", "K", "M", "G", "T"):
        if abs(n) < 1024.0 or unit == "T":
            return f"{n:.1f}{unit}" if unit else str(int(n))
        n /= 1024.0
    return str(n)


def inspect_sqlite(path: Path, verbose: bool) -> dict[str, Any]:
    """Open read-only; report tables, row counts, and (verbose) columns."""
    out: dict[str, Any] = {"tables": {}}
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error as e:
        out["error"] = str(e)
        return out
    try:
        names = [
            r[0]
            for r in con.execute("select name from sqlite_master where type='table' order by name")
        ]
        for name in names:
            entry: dict[str, Any] = {}
            try:
                entry["rows"] = con.execute(f'select count(*) from "{name}"').fetchone()[0]
            except sqlite3.Error as e:
                entry["rows"] = f"error: {e}"
            if verbose:
                try:
                    entry["columns"] = [r[1] for r in con.execute(f'pragma table_info("{name}")')]
                except sqlite3.Error:
                    pass
            out["tables"][name] = entry
    finally:
        con.close()
    return out


def inspect_npz(path: Path) -> dict[str, Any]:
    """List archive members with shape/dtype; numpy is optional."""
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        return {"note": "numpy not installed — member list unavailable"}
    try:
        with np.load(path) as z:
            return {
                "members": {
                    k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)} for k in z.files
                }
            }
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as e:
        return {"error": str(e)}


def inspect_jsonl(path: Path, verbose: bool) -> dict[str, Any]:
    """Count lines and sample the first and last records."""
    out: dict[str, Any] = {"lines": 0}
    first = last = None
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                out["lines"] += 1
                stripped = line.strip()
                if not stripped:
                    continue
                if first is None:
                    first = stripped
                last = stripped
    except OSError as e:
        out["error"] = str(e)
        return out
    for key, raw in (("first", first), ("last", last)):
        if raw is None:
            continue
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            out[key] = raw[:200]
    return out


def inspect_json(path: Path, verbose: bool) -> dict[str, Any]:
    """Top-level keys (and values when small and verbose).

    Two stores wear the .json extension without being JSON:
    cognitive_state.json is gzip-compressed, and dyadic_persons.json
    is a commented pipe-delimited text format.
    """
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        try:
            raw = gzip.decompress(raw)
        except OSError as e:
            return {"error": f"gzip: {e}"}
    text = raw.decode("utf-8", errors="replace")
    if text.lstrip().startswith("#"):
        lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
        return {"format": "commented pipe-delimited", "records": len(lines)}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return {"error": str(e)}
    if isinstance(data, dict):
        out: dict[str, Any] = {"keys": sorted(data.keys())}
        if verbose:
            out["preview"] = {k: data[k] for k in sorted(data)[:20]}
        return out
    if isinstance(data, list):
        return {"type": "list", "len": len(data)}
    return {"type": type(data).__name__}


def inspect_store(kind: str, path: Path, verbose: bool) -> dict[str, Any]:
    """Dispatch on store kind; missing files are skipped by the caller."""
    if kind == "sqlite":
        return inspect_sqlite(path, verbose)
    if kind == "npz":
        return inspect_npz(path)
    if kind == "jsonl":
        return inspect_jsonl(path, verbose)
    if kind == "json":
        return inspect_json(path, verbose)
    return {"size": path.stat().st_size}


def collect(data_dir: Path, verbose: bool) -> dict[str, Any]:
    """Survey every known store under the data dir."""
    report: dict[str, Any] = {"data_dir": str(data_dir), "stores": {}}
    groups = {
        "sqlite": SQLITE_STORES,
        "npz": NPZ_STORES,
        "jsonl": JSONL_STORES,
        "json": JSON_STORES,
        "binary": BINARY_STORES,
    }
    for kind, names in groups.items():
        for name in names:
            path = data_dir / name
            if not path.exists():
                continue
            entry = inspect_store(kind, path, verbose)
            entry["size"] = path.stat().st_size
            entry["kind"] = kind
            report["stores"][name] = entry
    # Anything else at top level, so new stores aren't invisible.
    known = {n for names in groups.values() for n in names}
    extras = sorted(
        p.name
        for p in data_dir.iterdir()
        if p.is_file() and p.name not in known and not p.name.startswith(".")
    )
    if extras:
        report["unlisted_files"] = extras
    return report


def print_text(report: dict[str, Any]) -> None:
    """Human-readable rendering of the report."""
    print(f"data dir: {report['data_dir']}")
    for name, entry in report["stores"].items():
        size = human(entry.get("size", 0))
        kind = entry.get("kind", "?")
        print(f"\n== {name}  [{kind}]  {size}")
        if "error" in entry:
            print(f"   error: {entry['error']}")
            continue
        if kind == "sqlite":
            for table, t in entry.get("tables", {}).items():
                rows = t.get("rows")
                rows_s = human(rows) if isinstance(rows, int) else rows
                print(f"   {table}: {rows_s} rows")
                if "columns" in t:
                    print(f"      cols: {', '.join(t['columns'])}")
        elif kind == "npz":
            for member, meta in entry.get("members", {}).items():
                print(f"   {member}: shape={meta['shape']} dtype={meta['dtype']}")
            if "note" in entry:
                print(f"   note: {entry['note']}")
        elif kind == "jsonl":
            print(f"   {entry.get('lines', 0)} lines")
            for key in ("first", "last"):
                if key in entry:
                    sample = json.dumps(entry[key])[:160]
                    print(f"   {key}: {sample}")
        elif kind == "json":
            if "format" in entry:
                print(f"   {entry['format']}: {entry.get('records', 0)} records")
            else:
                keys = entry.get("keys")
                if keys is not None:
                    print(f"   keys: {', '.join(keys[:24])}" + (" ..." if len(keys) > 24 else ""))
                elif "len" in entry:
                    print(f"   list of {entry['len']} items")
        else:
            print("   (custom binary — decode via the daemon/its tools)")
    extras = report.get("unlisted_files")
    if extras:
        print(f"\nunlisted files: {', '.join(extras)}")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="data directory (default: $GENESIS_DATA_DIR or ~/.local/share/genesis)",
    )
    parser.add_argument("--json", action="store_true", help="emit the report as JSON")
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="columns, previews, first/last records"
    )
    args = parser.parse_args(argv)

    data_dir = args.data_dir or default_data_dir()
    if not data_dir.is_dir():
        print(f"data dir not found: {data_dir}", file=sys.stderr)
        return 1
    report = collect(data_dir, args.verbose)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print_text(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
