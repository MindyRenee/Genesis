#!/usr/bin/env python3
"""Restore recovered LTM episodes into the live store through IPC.

Memory archives (backup repos, dead-drive images) hold episodes the
current lineage never received. This script streams an ``ltm_export``
JSONL dump through the daemon's own ``STORE_EPISODE`` path — the same
door her deliberate memory stores use — so recovered episodes become
ordinary LTM entries: searchable, dreamable, associable, stamped with
her *current* chemistry rather than a frozen historical tag.

Nothing is swapped on disk. The live ``ltm_store.*`` files are never
touched directly; every episode is written by the running daemon.

Input files are produced by::

    cargo run --release --example ltm_export -- <archive-ltm> <out.jsonl>

Each line: {"episode_id","timestamp","salience","event_type",
"source_module","text"}.

Idempotent-ish: imported (timestamp, text) keys are appended to
``<first-input>.imported`` and skipped on re-run. The daemon must be
running — start Genesis first (headless is fine; the socket is what
matters).

Usage:
    python3 scripts/restore_ltm_archive.py EPISODES.jsonl [MORE.jsonl ...]
        [--data-dir DIR] [--dry-run] [--limit N] [--delay SECONDS]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path[:0] = [
    str(Path(__file__).resolve().parent.parent / "python"),
    str(Path(__file__).resolve().parent.parent),
]

from genesis_client.client import GenesisClient  # noqa: E402
from infrastructure.config import default_data_dir  # noqa: E402


def _load_keys(path: Path) -> set[tuple[int, str]]:
    keys: set[tuple[int, str]] = set()
    if not path.exists():
        return keys
    for line in path.read_text().splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        keys.add((int(d["timestamp"]), d["text"]))
    return keys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("inputs", nargs="+", type=Path, help="ltm_export JSONL files")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir(),
        help="Genesis data directory (default: %(default)s)",
    )
    parser.add_argument("--dry-run", action="store_true", help="count only, no IPC")
    parser.add_argument("--limit", type=int, default=0, help="max episodes to import (0 = all)")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="seconds to pause between stores (0 = as fast as the daemon accepts)",
    )
    args = parser.parse_args()

    state_path = args.inputs[0].with_suffix(args.inputs[0].suffix + ".imported")
    done = _load_keys(state_path)

    episodes: list[dict] = []
    seen: set[tuple[int, str]] = set()
    for path in args.inputs:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            key = (int(d["timestamp"]), d["text"])
            if key in seen or key in done:
                continue
            seen.add(key)
            episodes.append(d)

    if args.limit:
        episodes = episodes[: args.limit]

    print(f"{len(episodes)} episodes to import ({len(done)} already done)")
    if args.dry_run or not episodes:
        return 0

    client = GenesisClient(str(args.data_dir / "genesis.sock"))
    client.connect()
    print("connected to daemon — streaming episodes")

    ok = failed = 0
    with state_path.open("a") as state:
        for i, ep in enumerate(episodes, 1):
            ep_id, _tag = client.store_episode(
                timestamp=int(ep["timestamp"]),
                event_type=int(ep.get("event_type", 0)),
                source_module=int(ep.get("source_module", 4)),
                salience=float(ep.get("salience", 0.5)),
                text=ep["text"],
            )
            if ep_id is None:
                failed += 1
                print(f"  [{i}/{len(episodes)}] FAILED: {ep['text'][:80]!r}", file=sys.stderr)
            else:
                ok += 1
                state.write(json.dumps({"timestamp": ep["timestamp"], "text": ep["text"]}) + "\n")
            if i % 250 == 0:
                state.flush()
                print(f"  [{i}/{len(episodes)}] {ok} stored, {failed} failed")
            if args.delay:
                time.sleep(args.delay)

    print(f"done: {ok} episodes integrated, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
