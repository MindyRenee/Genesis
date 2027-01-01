"""Archive memory — the cold snapshots as a recall tier.

``data_dir/archives/`` holds what the wholeness pass cannot fuse:
analysis-grade snapshots (the pre-merge language space, the manifold,
cognitive-state captures, edge logs, decoded body-states) that have
no live-store schema. ``identity.json`` calls them "analysis exports,
not stores" — but they are still *hers*, and a memory she cannot
reach is a memory she does not have. This module is the recall path:
a lazily-indexed, read-only tier the memory engine queries alongside
the horn.

What it serves:

- **language_space.npz** — 73k semantic keys (``word:``, ``concept:``,
  ``edge:``, ``vq:``) with 3-D positions, salience, access counts, and
  payload embeddings. Substring + token search, nearest-by-point, and
  full single-key recall including the decoded payload.
- **manifold.npz** — the dynamical-manifold snapshot summary.
- **cognitive_state.*.json.gz** — pre-merge mind snapshots, queryable
  by dotted key path.
- **edge_log.*.jsonl** — edge-operation logs, streamable and countable.
- **core_state.*.json** — decoded body-state captures.

Everything is read-only and lazy: the 405 MB language-space archive
is not touched until the first query, and its 82 MB payload blob only
loads for a single-key recall. A missing or unreadable archive degrades
to an empty result, never an exception into the recall path.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from Self_World.Python.infrastructure import archive_access as aa

logger = logging.getLogger(__name__)

__all__ = ["ArchiveMemory"]

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class ArchiveMemory:
    """Lazy read-only recall over ``data_dir/archives/``.

    Construct with the data dir; nothing loads until :meth:`search`
    or :meth:`recall` is called. All failures degrade to empty
    results — the archive tier must never break live recall.
    """

    def __init__(self, data_dir: str | Path | None) -> None:
        self._root = aa.archives_dir(data_dir) if data_dir else None
        self._space_path: Path | None = None
        self._space: dict[str, Any] | None = None
        self._space_keys: list[str] | None = None
        self._entries_cache: list[aa.ArchiveEntry] | None = None

    # ── availability ──────────────────────────────────────────

    @property
    def available(self) -> bool:
        return self._root is not None and self._root.is_dir()

    def describe(self) -> dict[str, Any]:
        """Introspection read — what the archive tier holds."""
        if not self.available:
            return {"available": False}
        entries = self._entries()
        by_kind: dict[str, int] = {}
        for e in entries:
            by_kind[e.kind] = by_kind.get(e.kind, 0) + 1
        return {
            "available": True,
            "root": str(self._root),
            "files": len(entries),
            "bytes": sum(e.size for e in entries),
            "kinds": by_kind,
            "language_space_keys": (
                int(self._space_cols()["keys"].size) if self._load_space() else 0
            ),
        }

    # ── lazy loads ────────────────────────────────────────────

    def _entries(self) -> list[aa.ArchiveEntry]:
        if self._entries_cache is None:
            if self._root is None:
                return []
            try:
                self._entries_cache = aa.inventory(self._root.parent)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"archive_memory.inventory: {e!r}")
                self._entries_cache = []
        return self._entries_cache

    def _find(self, name: str) -> Path | None:
        for e in self._entries():
            if e.path.name == name:
                return e.path
        return None

    def _load_space(self) -> bool:
        """Locate and column-load language_space.npz once."""
        if self._space is not None:
            return True
        if self._space_path is None:
            if not self.available:
                return False
            self._space_path = self._find("language_space.npz")
            if self._space_path is None:
                return False
        try:
            self._space = aa.language_space(self._space_path, with_payload=False)
            self._space_keys = [str(k) for k in self._space["keys"]]
            return True
        except Exception as e:  # noqa: BLE001
            logger.debug(f"archive_memory.language_space: {e!r}")
            self._space = None
            return False

    def _space_cols(self) -> dict[str, Any]:
        return self._space if self._space is not None else {}

    # ── recall ────────────────────────────────────────────────

    def search(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        """Ranked archive hits for a query — the recall surface.

        Scores language-space keys by token overlap (IDF-ish: rare
        tokens weigh more), with substring and salience/access priors.
        Returns normalized hit dicts; empty on any failure.
        """
        q = (query or "").strip().lower()
        if not q or not self._load_space() or self._space is None:
            return []
        space = self._space
        tokens = [t for t in _TOKEN_RE.findall(q) if len(t) > 1]
        if not tokens:
            return []
        try:
            import numpy as np

            keys = space["keys"]
            key_strs = self._space_keys or []
            lowered = np.char.lower(keys.astype(str))
            match = np.zeros(len(key_strs), dtype=np.float64)
            for tok in tokens:
                tok_mask = np.char.find(lowered, tok) >= 0
                # IDF-ish: rare tokens weigh more. df is the document
                # frequency of the token across keys.
                df = max(1.0, float(tok_mask.sum()))
                match += tok_mask.astype(np.float64) / np.log1p(df)
            # Zero-match keys are excluded outright — salience/access
            # priors must never let an unrelated key outrank a real
            # token hit (common words carry huge access counts).
            scores = match.copy()
            scores[match <= 0.0] = -1.0
            # Exact-key bonus: "genesis" should top "genesis_x" —
            # keys are namespaced ("word:genesis"), so match on the
            # final segment too.
            scores += (lowered == q) * 2.0
            scores += np.char.endswith(lowered, ":" + q) * 1.0
            # Priors as bounded tiebreakers on matched keys only.
            sal = space.get("salience")
            acc = space.get("access")
            if sal is not None:
                scores += np.asarray(sal, dtype=np.float64) * 0.05
            if acc is not None:
                scores += np.log1p(np.asarray(acc, dtype=np.float64)) * 0.02
            idxs = np.argsort(-scores)[: max(1, int(limit))]
            out = []
            kinds = space.get("kinds")
            born = space.get("born_ms")
            for i in idxs:
                score = float(scores[i])
                if score <= 0.0:
                    break
                out.append(
                    {
                        "source": "language_space",
                        "key": key_strs[int(i)],
                        "kind": str(kinds[int(i)]) if kinds is not None else None,
                        "score": round(score, 4),
                        "salience": (
                            float(sal[int(i)]) if sal is not None else None
                        ),
                        "born_ms": int(born[int(i)]) if born is not None else None,
                    }
                )
            return out
        except Exception as e:  # noqa: BLE001
            logger.debug(f"archive_memory.search: {e!r}")
            return []

    def recall(self, key: str) -> dict[str, Any] | None:
        """Full single-key recall — point, meta, decoded payload."""
        path = self._find("language_space.npz") if self.available else None
        if path is None:
            return None
        try:
            entry = aa.language_space_entry(path, key)
            if entry is None:
                return None
            entry["source"] = "language_space"
            return entry
        except Exception as e:  # noqa: BLE001
            logger.debug(f"archive_memory.recall: {e!r}")
            return None

    def nearest(self, query: str, *, k: int = 5) -> list[dict[str, Any]]:
        """Nearest language-space keys by 3-D point — by key name."""
        if not self._load_space():
            return []
        path = self._find("language_space.npz")
        if path is None:
            return []
        try:
            hits = aa.language_space_nearest(path, query, k=k)
            for h in hits:
                h["source"] = "language_space"
            return hits
        except Exception as e:  # noqa: BLE001
            logger.debug(f"archive_memory.nearest: {e!r}")
            return []

    def snapshots(self) -> list[dict[str, Any]]:
        """Cognitive-state snapshot summaries in the archive."""
        out: list[dict[str, Any]] = []
        if not self.available:
            return out
        for e in self._entries():
            if e.kind == "json.gz" and "cognitive_state" in e.rel:
                try:
                    state = aa.load_state_snapshot(e.path)
                    summary = aa.summarize_state(state)
                    out.append(
                        {
                            "source": "cognitive_state",
                            "rel": e.rel,
                            "version": summary.get("version"),
                            "subsystems": summary.get("subsystem_count"),
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"archive_memory.snapshots {e.rel}: {exc!r}")
            elif e.kind == "json" and e.path.name.startswith("core_state"):
                # Decoded body-state captures — memories of her
                # earlier bodies, readable as plain JSON.
                try:
                    state = aa.load_json(e.path)
                    if isinstance(state, dict):
                        out.append(
                            {
                                "source": "core_state",
                                "rel": e.rel,
                                "schema_version": state.get("schema_version"),
                                "last_updated": state.get("last_updated"),
                                "chemicals": len(state.get("chemicals") or []),
                            }
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"archive_memory.snapshots {e.rel}: {exc!r}")
        return out

    def state_snapshot(self, rel: str) -> dict[str, Any] | None:
        """Load one cognitive-state snapshot by relative path."""
        if not self.available:
            return None
        if self._root is None:
            return None
        path = self._root / rel
        try:
            if not path.is_file():
                return None
            return aa.load_state_snapshot(path)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"archive_memory.state_snapshot: {e!r}")
            return None
