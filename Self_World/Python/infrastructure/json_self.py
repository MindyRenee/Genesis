"""JSON self-ingestion — her own JSON documents, read constitutively.

The JSON analog of the man-page ingest: files in her data directory
that describe *her* — identity, gameplay mastery, pattern weights,
her method library — go through ``AutonomousLearner.ingest_json`` at
boot, landing as facts, schemas, and concepts in her semantic memory.

Only curated self-description files qualify. Transient bookkeeping
(``continuity.json``), binary state snapshots (``cognitive_state.json``
is compressed, not JSON text), non-JSON formats (``dyadic_persons.json``
is a pipe-delimited log despite the extension), and high-cardinality
telemetry (``style_profile.json`` is tens of thousands of color
values — facts about hex codes are noise, not self-knowledge) are
deliberately excluded.

Dedup uses a content-hash ledger (``<data_dir>/json_self/ingested.json``)
so unchanged files are not re-ingested every boot — re-learning the
same assertions would inflate ``source_count`` without adding
evidence, the same failure the man-page ledger fixed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

log = logging.getLogger(__name__)

# Curated self-description documents, relative to the data dir. Each
# must be a JSON object/array root to be readable — the reader
# rejects anything else gracefully, so listing a file that turns out
# not to be JSON is safe but pointless; the list stays honest.
JSON_SELF_FILES: tuple[str, ...] = (
    "identity.json",
    "gameplay.json",
    "pattern_weights.json",
    "method_library.json",
)

_LEDGER_NAME = "ingested.json"


class JsonSelfStore:
    """Content-hash ledger for JSON self-ingestion.

    Same contract as the man-page ledger: a file is (re)ingested only
    when its rendered text changes — i.e., when she or a tool actually
    wrote new self-knowledge.
    """

    def __init__(self, data_dir: str | os.PathLike) -> None:
        self.root = Path(data_dir) / "json_self"
        self.root.mkdir(parents=True, exist_ok=True)
        self._path = self.root / _LEDGER_NAME
        self._data: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data = {str(k): str(v) for k, v in raw.items()}
        except (OSError, ValueError):
            self._data = {}

    def _save(self) -> None:
        try:
            self._path.write_text(json.dumps(self._data, indent=1), encoding="utf-8")
        except OSError:
            log.debug("json_self: ledger write failed", exc_info=True)

    def ingested_sha(self, rel_path: str) -> str:
        return self._data.get(rel_path, "")

    def mark_ingested(self, rel_path: str, content: str) -> None:
        self._data[rel_path] = hashlib.sha256(content.encode("utf-8")).hexdigest()
        self._save()


class JsonSelfMixin:
    """Mixin for :class:`Mind` — boot-time ingestion of her JSON files."""

    if TYPE_CHECKING:
        data_dir: str
        learner: Any
        json_self: JsonSelfStore

        def __getattr__(self, name: str) -> Any: ...

    def _ingest_json_self(self) -> None:
        """Read her own JSON documents into semantic memory.

        Constitutive, like the man pages: these files are part of what
        she is — her body plan, her mastery record, her weights. They
        go through ``ingest_json``, which parses structure into facts
        and schemas rather than treating the bytes as prose.
        """
        log = logging.getLogger(__name__)
        try:
            learned: list[str] = []
            for rel in JSON_SELF_FILES:
                path = Path(self.data_dir) / rel
                if not path.is_file():
                    continue
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                if (
                    self.json_self.ingested_sha(rel)
                    == hashlib.sha256(text.encode("utf-8")).hexdigest()
                ):
                    continue
                if self.learner.ingest_json(text, topic=path.stem, source_name="self"):
                    learned.append(rel)
                    self.json_self.mark_ingested(rel, text)
            if learned:
                log.info("Read her own JSON into the network: %s", ", ".join(learned))
        except Exception:
            log.exception("json self-ingestion failed")
