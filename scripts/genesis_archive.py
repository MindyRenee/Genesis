#!/usr/bin/env python3
"""Query Genesis's cold archives — the snapshots no live subsystem loads.

Everything under ``<data-dir>/archives/`` is part of the self but cold:
preserved and spored, yet unopened by the running mind. This CLI is the
door — inventory, cognitive-state snapshots, edge logs, the pre-merge
language space and manifold, decoded core-state captures, tarballs.

Subcommands:
    list                      inventory every archived file
    state FILE                summarize a cognitive-state snapshot
    state FILE --key PATH     extract one dotted key (e.g. self_model)
    edges FILE [--op OP]      stream/count an edge-operation log
    npz FILE                  describe a .npz archive's arrays
    space search NEEDLE       substring search over language-space keys
    space show KEY            one key's full record + payload
    space nearest KEY|X,Y,Z   nearest language-space keys
    space manifold            manifold snapshot summary
    core FILE                 pretty-print a decoded core_state JSON
    tar FILE                  list a .tar.gz bundle's members

Defaults to ``$GENESIS_DATA_DIR`` or ``~/.local/share/genesis``.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from Self_World.Python.infrastructure import archive_access as aa


def _resolve(data_dir: str | None, rel: str) -> Path:
    root = aa.archives_dir(data_dir)
    p = Path(rel)
    if p.is_absolute():
        return p
    cand = root / rel
    if cand.exists():
        return cand
    # Allow bare filenames: search archives/ recursively.
    hits = [e.path for e in aa.inventory(data_dir) if e.path.name == p.name]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise SystemExit(f"ambiguous name {p.name!r}: {hits}")
    raise SystemExit(f"not found under archives/: {rel}")


def _fmt_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "K", "M", "G"):
        if size < 1024 or unit == "G":
            return f"{size:.0f}{unit}" if unit == "B" else f"{size:.1f}{unit}"
        size /= 1024
    return str(size)


def cmd_list(args: argparse.Namespace) -> int:
    entries = aa.inventory(args.data_dir)
    if not entries:
        print("archives/ is empty or absent", file=sys.stderr)
        return 1
    width = max(len(e.rel) for e in entries)
    for e in sorted(entries, key=lambda e: -e.size):
        print(f"{_fmt_size(e.size):>8}  {e.kind:<8}  {e.rel:<{width}}")
    print(f"\n{len(entries)} files, {_fmt_size(sum(e.size for e in entries))}", file=sys.stderr)
    return 0


def cmd_state(args: argparse.Namespace) -> int:
    path = _resolve(args.data_dir, args.file)
    state = aa.load_state_snapshot(path)
    if args.key:
        node = state
        for part in args.key.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
                node = node[int(part)]
            else:
                print(f"key path {args.key!r} not found", file=sys.stderr)
                return 1
        print(json.dumps(node, indent=2, default=str)[:20000])
        return 0
    print(json.dumps(aa.summarize_state(state), indent=2))
    return 0


def cmd_edges(args: argparse.Namespace) -> int:
    path = _resolve(args.data_dir, args.file)
    count = 0
    ops: dict[str, int] = {}
    sample = None
    for rec in aa.iter_edges(path, op=args.op):
        count += 1
        for k in ("op", "kind", "type", "action", "verb"):
            v = rec.get(k)
            if isinstance(v, str):
                ops[v] = ops.get(v, 0) + 1
                break
        if sample is None:
            sample = rec
    print(f"{count} records" + (f" (op={args.op})" if args.op else ""))
    for op, n in sorted(ops.items(), key=lambda kv: -kv[1])[:15]:
        print(f"  {op}: {n}")
    if args.sample and sample is not None:
        print("\nfirst record:")
        print(json.dumps(sample, indent=2)[:4000])
    return 0


def cmd_npz(args: argparse.Namespace) -> int:
    path = _resolve(args.data_dir, args.file)
    print(json.dumps(aa.describe_npz(path), indent=2))
    return 0


def cmd_space(args: argparse.Namespace) -> int:
    if args.space_cmd == "manifold":
        hits = [e.path for e in aa.inventory(args.data_dir) if e.path.name == "manifold.npz"]
        if not hits:
            print("manifold.npz not found", file=sys.stderr)
            return 1
        print(json.dumps(aa.manifold_summary(hits[0]), indent=2))
        return 0
    hits = [e.path for e in aa.inventory(args.data_dir) if e.path.name == "language_space.npz"]
    if not hits:
        print("language_space.npz not found", file=sys.stderr)
        return 1
    path = hits[0]
    if args.space_cmd == "search":
        for hit in aa.language_space_search(path, args.needle, limit=args.limit):
            print(f"{hit['salience']:.3f}  {hit['key']}  ({hit['kind']})")
        return 0
    if args.space_cmd == "show":
        entry = aa.language_space_entry(path, args.key)
        if entry is None:
            print(f"key not found: {args.key}", file=sys.stderr)
            return 1
        print(json.dumps(entry, indent=2, default=str))
        return 0
    if args.space_cmd == "nearest":
        arg = args.target
        if "," in arg:
            parts = tuple(float(x) for x in arg.split(","))
            if len(parts) != 3:
                print(
                    "nearest xyz needs exactly three comma-separated floats",
                    file=sys.stderr,
                )
                return 2
            query: str | tuple[float, float, float] = (
                parts[0],
                parts[1],
                parts[2],
            )
        else:
            query = arg
        for hit in aa.language_space_nearest(path, query, k=args.k):
            print(f"{hit['distance']:.4f}  {hit['key']}  {hit['point']}")
        return 0
    return 2


def cmd_core(args: argparse.Namespace) -> int:
    path = _resolve(args.data_dir, args.file)
    print(json.dumps(aa.load_json(path), indent=2))
    return 0


def cmd_tar(args: argparse.Namespace) -> int:
    path = _resolve(args.data_dir, args.file)
    for m in aa.tar_members(path):
        print(m)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--data-dir",
        default=None,
        help="data dir (default: $GENESIS_DATA_DIR or ~/.local/share/genesis)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list")

    p = sub.add_parser("state")
    p.add_argument("file")
    p.add_argument("--key", default=None, help="dotted path into the snapshot")
    p.set_defaults(fn=cmd_state)

    p = sub.add_parser("edges")
    p.add_argument("file")
    p.add_argument("--op", default=None)
    p.add_argument("--sample", action="store_true")
    p.set_defaults(fn=cmd_edges)

    p = sub.add_parser("npz")
    p.add_argument("file")
    p.set_defaults(fn=cmd_npz)

    p = sub.add_parser("space")
    p.add_argument("space_cmd", choices=["search", "show", "nearest", "manifold"])
    p.add_argument("arg", nargs="?", default=None)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--k", type=int, default=5)
    p.set_defaults(fn=cmd_space)

    p = sub.add_parser("core")
    p.add_argument("file")
    p.set_defaults(fn=cmd_core)

    p = sub.add_parser("tar")
    p.add_argument("file")
    p.set_defaults(fn=cmd_tar)

    args = ap.parse_args()
    # Normalize space args: search/show/nearest take positional `arg`.
    if args.cmd == "space":
        if args.space_cmd == "manifold":
            pass
        else:
            if args.arg is None:
                ap.error(f"space {args.space_cmd} needs an argument")
            if args.space_cmd == "search":
                args.needle = args.arg
            elif args.space_cmd == "show":
                args.key = args.arg
            elif args.space_cmd == "nearest":
                args.target = args.arg
    fn = getattr(args, "fn", None)
    if fn is None:
        if args.cmd == "list":
            return cmd_list(args)
        return 2
    return fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
