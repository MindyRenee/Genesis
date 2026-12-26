#!/usr/bin/env python3
"""One-time migration of legacy ``episodes.db`` rows into live LTM.

Reads episodes from ``<data-dir>/episodes.db`` in ascending ``episode_id``
order and stores them through the running daemon's ``store_episode`` IPC
method into ``ltm_store.bundles``.

Progress is checkpointed to ``<data-dir>/episodes_migration_cursor.txt``
so the script can be interrupted and resumed without re-importing rows.

Usage:
    python3 scripts/migrate_episodes_db.py --dry-run
    python3 scripts/migrate_episodes_db.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Self_World"))

from genesis_client.client import GenesisClient  # noqa: E402
from genesis_client.protocol import EMOTIONAL_TAG_SIZE  # noqa: E402
from infrastructure.config import default_data_dir  # noqa: E402

_MAX_TEXT_BYTES = 65535


def _parse_tag(raw: str) -> list[float] | None:
    try:
        vals = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(vals, list) or not all(isinstance(v, (int, float)) for v in vals):
        return None
    floats = [float(v) for v in vals]
    if len(floats) < EMOTIONAL_TAG_SIZE:
        floats.extend([0.0] * (EMOTIONAL_TAG_SIZE - len(floats)))
    return floats[:EMOTIONAL_TAG_SIZE]


def _truncate_utf8(text: str, limit: int = _MAX_TEXT_BYTES) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    return encoded[:limit].decode("utf-8", errors="ignore")


def _load_cursor(path: Path) -> int:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate episodes.db into live daemon LTM")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--dry-run", action="store_true", help="Count rows without writing")
    parser.add_argument("--limit", type=int, default=0, help="Max rows to migrate (0 = all)")
    args = parser.parse_args()

    data_dir: Path = args.data_dir
    db_path = data_dir / "episodes.db"
    cursor_path = data_dir / "episodes_migration_cursor.txt"
    sock_path = data_dir / "genesis.sock"

    if not db_path.exists():
        print(f"No episodes.db found at {db_path}")
        return 1

    last_id = _load_cursor(cursor_path)
    conn = sqlite3.connect(db_path)
    try:
        total = conn.execute(
            "SELECT COUNT(*) FROM episodes WHERE episode_id > ?",
            (last_id,),
        ).fetchone()[0]
        print(f"Pending episodes in {db_path}: {total} (after episode_id={last_id})")
        if args.dry_run or total == 0:
            return 0

        query = (
            "SELECT episode_id, timestamp, event_type, source_module, "
            "salience, full_tag, text FROM episodes "
            "WHERE episode_id > ? ORDER BY episode_id ASC"
        )
        params: tuple[int, ...] = (last_id,)
        if args.limit > 0:
            query += " LIMIT ?"
            params = (last_id, args.limit)

        migrated = 0
        with GenesisClient(str(sock_path)) as client:
            for row in conn.execute(query, params):
                ep_id, ts, event_type, source_module, salience, full_tag, text = row
                client.store_episode(
                    timestamp=int(ts),
                    event_type=int(event_type),
                    source_module=int(source_module),
                    salience=float(salience),
                    emotional_tag=_parse_tag(full_tag),
                    text=_truncate_utf8(str(text)),
                )
                last_id = int(ep_id)
                migrated += 1
                if migrated % 500 == 0:
                    cursor_path.write_text(f"{last_id}\n")
                    print(f"  migrated {migrated} (last episode_id={last_id})", flush=True)
            cursor_path.write_text(f"{last_id}\n")
        print(f"Done: migrated {migrated} episode(s) (last episode_id={last_id})")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
