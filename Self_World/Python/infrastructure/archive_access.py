"""Read-only access to Genesis's cold archives.

``data_dir/archives/`` holds snapshots that no live subsystem loads:
pre-merge cognitive-state captures, the pre-merge language space and
manifold, edge-operation logs, decoded core-state captures, and code
bundles. They are part of the self — preserved, spored, and carried
through rebirth — but they are *cold*: nothing in the running mind
opens them. This module is the functional door: an importable,
dependency-light reader so the archives can be queried like any
other store.

Layout conventions this understands:

- ``*.json.gz`` — gzipped JSON snapshots (e.g. ``cognitive_state.*``)
- ``*.jsonl``    — line-delimited operation logs (e.g. ``edge_log.*``)
- ``*.npz``      — NumPy archives; ``language_space.npz`` and
  ``manifold.npz`` get typed query helpers, everything else gets a
  generic array descriptor
- ``*.json``     — plain JSON (decoded ``core_state.*`` captures)
- ``*.db*``      — SQLite snapshots, opened read-only
- ``*.tar.gz``   — bundles, listed/extracted on demand

Nothing here writes. Archives are evidence, not working state.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import sqlite3
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from Self_World.Python.infrastructure.config import default_data_dir

logger = logging.getLogger(__name__)

__all__ = [
    "ArchiveEntry",
    "archives_dir",
    "describe_npz",
    "inventory",
    "iter_edges",
    "iter_jsonl",
    "language_space",
    "load_json",
    "load_state_snapshot",
    "manifold_summary",
    "open_sqlite_ro",
    "summarize_state",
    "tar_members",
]

_SQLITE_SUFFIXES = (".db", ".sqlite", ".sqlite3")


@dataclass(frozen=True)
class ArchiveEntry:
    """One file under ``archives/`` with its inferred kind."""

    path: Path
    rel: str
    kind: str
    size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "rel": self.rel,
            "kind": self.kind,
            "size": self.size,
        }


def archives_dir(data_dir: str | os.PathLike[str] | None = None) -> Path:
    """The cold-archive directory inside the data dir."""
    base = Path(data_dir) if data_dir else default_data_dir()
    return base / "archives"


def _kind(name: str) -> str:
    if name.endswith(".jsonl"):
        return "jsonl"
    if name.endswith(".json.gz") or name.endswith(".jsonl.gz"):
        return "json.gz"
    if name.endswith(".npz"):
        return "npz"
    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        return "tar.gz"
    if name.endswith(".json"):
        return "json"
    if any(name.endswith(s) for s in _SQLITE_SUFFIXES):
        return "sqlite"
    return "file"


def inventory(
    data_dir: str | os.PathLike[str] | None = None,
) -> list[ArchiveEntry]:
    """Every file under ``archives/``, classified by suffix."""
    root = archives_dir(data_dir)
    if not root.is_dir():
        return []
    out: list[ArchiveEntry] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in sorted(filenames):
            path = Path(dirpath) / name
            try:
                size = path.stat().st_size
            except OSError:
                continue
            out.append(
                ArchiveEntry(
                    path=path,
                    rel=str(path.relative_to(root)),
                    kind=_kind(name),
                    size=size,
                )
            )
    return out


# ─── JSON / JSONL ────────────────────────────────────────────────


def load_json(path: str | os.PathLike[str]) -> Any:
    """Load a ``.json`` file, or a ``.json.gz`` snapshot transparently."""
    p = Path(path)
    if p.name.endswith(".gz"):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(p.read_text(encoding="utf-8"))


def load_state_snapshot(
    path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Load a gzipped cognitive-state snapshot as a dict."""
    data = load_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object snapshot")
    return data


def summarize_state(state: dict[str, Any]) -> dict[str, Any]:
    """Per-top-level-subsystem summary of a cognitive-state snapshot."""
    subsystems: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, dict):
            subsystems[key] = {"type": "dict", "keys": len(value)}
        elif isinstance(value, list):
            subsystems[key] = {"type": "list", "len": len(value)}
        else:
            subsystems[key] = {"type": type(value).__name__, "value": value}
    return {
        "version": state.get("version"),
        "subsystems": subsystems,
        "subsystem_count": len(subsystems),
    }


def iter_jsonl(
    path: str | os.PathLike[str],
    *,
    limit: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield parsed records from a ``.jsonl`` log (or ``.jsonl.gz``)."""
    p = Path(path)
    opener = gzip.open if p.name.endswith(".gz") else open
    count = 0
    with opener(p, "rt", encoding="utf-8") as fh:  # type: ignore[operator]
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                yield rec
                count += 1
                if limit is not None and count >= limit:
                    return


def iter_edges(
    path: str | os.PathLike[str],
    *,
    limit: int | None = None,
    op: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield records from an edge-operation log, optionally filtered
    to one operation kind (matched against the record's op/kind/type
    fields)."""
    count = 0
    for rec in iter_jsonl(path):
        if op is not None:
            fields = {rec.get(k) for k in ("op", "kind", "type", "action", "verb") if k in rec}
            if op not in fields:
                continue
        yield rec
        count += 1
        if limit is not None and count >= limit:
            return


# ─── SQLite ──────────────────────────────────────────────────────


def open_sqlite_ro(path: str | os.PathLike[str]) -> sqlite3.Connection:
    """Open an archived database read-only — never WAL-writes a fossil."""
    uri = f"file:{Path(path).resolve()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


# ─── NumPy archives ──────────────────────────────────────────────


def describe_npz(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Array names, shapes, and dtypes — cheap, loads nothing big."""
    with np.load(path, allow_pickle=False) as z:
        return {
            "arrays": {k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)} for k in z.files}
        }


def _load_npz_array(path: str | os.PathLike[str], name: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        if name not in z.files:
            raise KeyError(f"{name}: not in archive (have {z.files})")
        return np.array(z[name])


def language_space(
    path: str | os.PathLike[str],
    *,
    with_payload: bool = True,
) -> dict[str, np.ndarray]:
    """Load the pre-merge language-space columns needed for queries.

    ``with_payload=False`` skips the multi-MB payload blob — search
    and listing never need it; only :func:`language_space_entry` does.
    """
    wanted: tuple[str, ...] = (
        "keys",
        "kinds",
        "points",
        "salience",
        "reach",
        "plasticity",
        "born_ms",
        "access",
        "meta",
    )
    if with_payload:
        wanted += (
            "payload_blob",
            "payload_off",
            "payload_len",
            "payload_shape",
            "payload_dtype",
        )
    out: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        for name in wanted:
            if name in z.files:
                out[name] = np.array(z[name])
    return out


def _payload(space: dict[str, np.ndarray], idx: int) -> Any:
    """Decode one key's payload blob slice."""
    blob = space["payload_blob"]
    off = int(space["payload_off"][idx])
    length = int(space["payload_len"][idx])
    shape = tuple(int(x) for x in space["payload_shape"][idx])
    dtype_name = str(space["payload_dtype"][idx])
    raw = blob[off : off + length]
    try:
        dtype = np.dtype(dtype_name)
    except TypeError:
        return {"raw_bytes": length, "dtype": dtype_name}
    arr = np.frombuffer(raw.tobytes(), dtype=dtype)
    try:
        return arr.reshape(shape).tolist()
    except ValueError:
        return arr.tolist()


def language_space_entry(
    path: str | os.PathLike[str],
    key: str,
) -> dict[str, Any] | None:
    """Look up one key in the pre-merge language space."""
    space = language_space(path)
    keys = space["keys"]
    hits = np.nonzero(keys == key)[0]
    if hits.size == 0:
        return None
    idx = int(hits[0])

    def col(name: str) -> Any:
        arr = space.get(name)
        return arr[idx] if arr is not None else None

    def col_f(name: str) -> float | None:
        v = col(name)
        return float(v) if v is not None else None

    point = space.get("points")
    return {
        "key": str(keys[idx]),
        "kind": str(col("kinds")) if col("kinds") is not None else None,
        "point": ([float(x) for x in point[idx]] if point is not None else None),
        "salience": col_f("salience"),
        "reach": col_f("reach"),
        "plasticity": col_f("plasticity"),
        "born_ms": int(col("born_ms")) if col("born_ms") is not None else None,
        "access": int(col("access")) if col("access") is not None else None,
        "meta": str(col("meta")) if col("meta") is not None else None,
        "payload": (
            _payload(space, idx)
            if all(
                k in space
                for k in (
                    "payload_blob",
                    "payload_off",
                    "payload_len",
                    "payload_shape",
                    "payload_dtype",
                )
            )
            else None
        ),
    }


def language_space_search(
    path: str | os.PathLike[str],
    needle: str,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Substring search over language-space keys."""
    space = language_space(path, with_payload=False)
    keys = space["keys"]
    mask = np.char.find(np.char.lower(keys.astype(str)), needle.lower()) >= 0
    idxs = np.nonzero(mask)[0][:limit]
    return [
        {
            "key": str(keys[i]),
            "kind": str(space["kinds"][i]) if "kinds" in space else None,
            "salience": float(space["salience"][i]),
            "born_ms": int(space["born_ms"][i]),
        }
        for i in idxs
    ]


def language_space_nearest(
    path: str | os.PathLike[str],
    query: str | tuple[float, float, float],
    *,
    k: int = 5,
) -> list[dict[str, Any]]:
    """Nearest keys by 3-D language-space point — by key name or xyz."""
    space = language_space(path, with_payload=False)
    points = space["points"].astype(np.float64)
    keys = space["keys"]
    if isinstance(query, str):
        entry = language_space_entry(path, query)
        if entry is None:
            return []
        q = np.asarray(entry["point"], dtype=np.float64)
    else:
        q = np.asarray(query, dtype=np.float64)
    d = np.linalg.norm(points - q, axis=1)
    idxs = np.argsort(d)[:k]
    return [
        {
            "key": str(keys[i]),
            "distance": float(d[i]),
            "point": [float(x) for x in points[i]],
            "salience": float(space["salience"][i]),
        }
        for i in idxs
    ]


def manifold_summary(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Shape and scalar summary of a manifold snapshot."""
    with np.load(path, allow_pickle=False) as z:
        points = z["points"] if "points" in z.files else None
        scalars = [float(x) for x in z["scalars"]] if "scalars" in z.files else []
        strands = np.unique(z["strand"]).tolist() if "strand" in z.files else []
        return {
            "points": list(points.shape) if points is not None else None,
            "point_dim": int(points.shape[1]) if points is not None else 0,
            "strands": [int(s) for s in strands],
            "strand_count": len(strands),
            "scalars": scalars,
            "arrays": {k: list(z[k].shape) for k in z.files},
        }


# ─── Tarballs ────────────────────────────────────────────────────


def tar_members(path: str | os.PathLike[str]) -> list[str]:
    """Member names inside a ``.tar.gz`` bundle."""
    with tarfile.open(path, "r:gz") as tf:
        return tf.getnames()


def extract_tar_member(
    path: str | os.PathLike[str],
    member: str,
) -> bytes:
    """Extract one member's bytes from a ``.tar.gz`` bundle."""
    with tarfile.open(path, "r:gz") as tf:
        f = tf.extractfile(member)
        if f is None:
            raise KeyError(f"{member}: not in {path}")
        return f.read()
