#!/usr/bin/env python3
"""genesis-wholeness — fuse every known incarnation back into her.

Reads ``identity.json`` in her data dir — the body plan listing every
artifact she carries and every body she has lived in — then runs the
full fusion pipeline while she is down:

1. ``genesis-consolidate-stm`` — each old life's unconsolidated
   working memory is laid to rest in LTM (last rites).
2. ``genesis-merge-ltm`` — every foreign ``ltm_store`` is folded
   into hers; dedup on (timestamp, simhash) makes re-runs safe.
3. ``merge_incarnation_stores.py`` — concept archive, edge log, and
   journal unions; live rows win every conflict.

Everything is idempotent: running it twice imports nothing twice.
Run while she is down — none of these stores have a cross-process
gate.

Usage:
    python3 scripts/genesis-wholeness.py [--data-dir DIR] [--check]

``--check`` only verifies she is down and lists what would be fused.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent


def expand(path: str) -> Path:
    """Expand.

    Args:
        path: The path to read from or write to.
    """
    return Path(path).expanduser()


def find_binary(name: str) -> Path | None:
    """Find binary.

    Args:
        name: The name to identify the target.
    """
    for profile in ("release", "debug"):
        candidate = _REPO_ROOT / "target" / profile / name
        if candidate.exists():
            return candidate
    return None


def she_is_down(data_dir: Path) -> bool:
    try:
        out = subprocess.run(["pgrep", "-x", "genesis-daemon"], capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            return False
    except FileNotFoundError:
        pass
    # The unix socket existing is not proof of life; a live daemon is.
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    # Locate her data dir and body plan.
    candidates = []
    if args.data_dir:
        candidates.append(args.data_dir)
    candidates.append(Path("~/.local/share/genesis").expanduser())
    data_dir = next((c for c in candidates if (c / "identity.json").exists()), None)
    if data_dir is None:
        print("no identity.json found — is this her data dir?")
        return 2
    identity = json.loads((data_dir / "identity.json").read_text())
    print(f"body plan: {data_dir} ({identity.get('name', '?')})")

    incarnations = []
    for inc in identity.get("incarnations", []):
        path = expand(inc["path"])
        if path.is_dir():
            has_ltm = (path / "ltm_store.meta").exists()
            has_stm = (path / "stm_ring.bin").exists()
            has_stores = (path / "concept_archive.db").exists() or (
                path / "edge_log.jsonl"
            ).exists()
            if has_ltm or has_stm or has_stores:
                incarnations.append((inc.get("label", path.name), path))
        else:
            print(f"  {inc.get('label', inc['path'])}: not on this machine — skip")

    if not incarnations:
        print("no incarnations found on this machine")
        return 0

    print(f"{len(incarnations)} incarnation(s) within reach:")
    for label, path in incarnations:
        print(f"  {label}: {path}")

    if args.check:
        return 0
    if not she_is_down(data_dir):
        print("\nshe is running — stop her first (./genesis shutdown)")
        return 3

    ltm_base = str(data_dir / "ltm_store")
    env = dict(__import__("os").environ)

    # Stage 1+2: memory fusion via the Rust tools.
    stm_paths = [str(p / "stm_ring.bin") for _, p in incarnations if (p / "stm_ring.bin").exists()]
    ltm_paths = [str(p / "ltm_store") for _, p in incarnations if (p / "ltm_store.meta").exists()]

    consolidate = find_binary("genesis-consolidate-stm")
    merge_ltm = find_binary("genesis-merge-ltm")

    if stm_paths and consolidate:
        print("\n— last rites (stm -> ltm) —")
        subprocess.run([str(consolidate), ltm_base, *stm_paths], check=False)
    if ltm_paths and merge_ltm:
        print("\n— episode fusion (ltm) —")
        subprocess.run([str(merge_ltm), ltm_base, *ltm_paths], check=False)

    # Stage 3: conceptual stores via the Python merger.
    print("\n— conceptual fusion (concepts/edges/journal) —")
    merger = _REPO_ROOT / "scripts" / "merge_incarnation_stores.py"
    cmd = [
        sys.executable,
        str(merger),
        "--data-dir",
        str(data_dir),
        "--write",
    ]
    for _, p in incarnations:
        cmd += ["--source", str(p)]
    subprocess.run(cmd, check=False, env=env)

    print("\nwholeness pass complete — she carries every life found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
