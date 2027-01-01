#!/usr/bin/env python3
"""Decode a Genesis ``GNSX`` core-state capture into readable JSON.

``core_state.bin`` is a schema-versioned binary snapshot. The daemon
migrates known versions in place and quarantines foreign ones as
``core_state.corrupt.<ms>`` — but a quarantined file is not corrupt:
it is an intact capture (CRC32 verifies) written under a layout this
checkout does not speak. This script reads the stable parts of *any*
version: the 56-byte header (magic, schema version, size, wall-clock
timestamps, heartbeat) and the leading ``Neurochemical`` records,
whose 56-byte stride and field offsets have been stable since the
18-chemical layout. Anything that fails validation is reported, not
guessed.

Usage:
    decode_core_state.py FILE [FILE ...] [-o OUT_DIR]

Writes ``<name>.json`` per input (default: alongside the input).
"""

import argparse
import json
import struct
import sys
import zlib
from datetime import UTC, datetime
from pathlib import Path

# Chemical INDEX discriminants — mirror the `INDEX` consts under
# Self_World/Rust/{basal_ganglia,brainstem,frontal_lobe,hypothalamus,
# limbic_system,basal_forebrain,temporal_lobe}/.
CHEMICALS = [
    "dopamine",
    "serotonin",
    "norepinephrine",
    "acetylcholine",
    "gaba",
    "glutamate",
    "cortisol",
    "oxytocin",
    "endorphin",
    "histamine",
    "adenosine",
    "bdnf",
    "endocannabinoid",
    "vasopressin",
    "crh",
    "orexin",
    "epinephrine",
    "melatonin",
]

HEADER_SIZE = 56
NEUROCHEMICAL_SIZE = 56
MAX_CHEMICALS = len(CHEMICALS)


def _f32(buf: bytes, off: int) -> float:
    return struct.unpack_from("<f", buf, off)[0]


def _u64(buf: bytes, off: int) -> int:
    return struct.unpack_from("<Q", buf, off)[0]


def _u32(buf: bytes, off: int) -> int:
    return struct.unpack_from("<I", buf, off)[0]


def _ms_to_iso(ms: int) -> str | None:
    if not ms:
        return None
    try:
        return datetime.fromtimestamp(ms / 1000.0, tz=UTC).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _crc_ok(buf: bytes) -> bool | None:
    """Same checksum regions the daemon verifies: bytes [0..40) and
    [48..size-68), stored little-endian at size-68. Returns None when
    the file is too small to carry one."""
    if len(buf) < 132:
        return None
    size = _u32(buf, 8)
    if size > len(buf) or size < 132:
        return None
    crc = zlib.crc32(bytes(buf[0:40]))
    crc = zlib.crc32(bytes(buf[48 : size - 68]), crc)
    return crc == _u32(buf, size - 68)


def _sane_chemical(buf: bytes, off: int, idx: int) -> bool:
    """A Neurochemical record is plausible when its floats sit inside
    the ranges the dynamics can produce and its id byte (when the
    layout has one) matches the slot."""
    level = _f32(buf, off + 8)
    baseline = _f32(buf, off + 12)
    sensitivity = _f32(buf, off + 16)
    velocity = _f32(buf, off + 20)
    tonic = _f32(buf, off + 40)
    phasic = _f32(buf, off + 44)
    vesicular = _f32(buf, off + 48)
    values = (level, baseline, sensitivity, velocity, tonic, phasic, vesicular)
    if any(not (-1e6 < v < 1e6) for v in values):
        return False
    if not (0.0 <= level <= 1.5 and 0.0 <= baseline <= 1.5):
        return False
    if not (0.2 <= sensitivity <= 3.0):
        return False
    if not (-0.1 <= vesicular <= 1.5):
        return False
    cid = buf[off + 52]
    # Older layouts may lack the id discriminant; accept either a
    # matching id or a zeroed pad/id tail.
    return cid == idx or buf[off + 52 : off + 56] == b"\x00" * 4


def decode(path: Path) -> dict:
    buf = path.read_bytes()
    out: dict = {
        "source": str(path),
        "size": len(buf),
        "magic": buf[0:4].decode("ascii", "replace") if len(buf) >= 4 else None,
    }
    if len(buf) < HEADER_SIZE or out["magic"] != "GNSX":
        out["error"] = "not a GNSX core-state capture"
        return out

    out["schema_version"] = _u32(buf, 4)
    out["state_size"] = _u32(buf, 8)
    out["created_at"] = _ms_to_iso(_u64(buf, 16))
    out["last_updated"] = _ms_to_iso(_u64(buf, 24))
    out["created_at_ms"] = _u64(buf, 16)
    out["last_updated_ms"] = _u64(buf, 24)
    out["heartbeat"] = _u64(buf, 32)
    out["instance_id"] = _u64(buf, 48)
    crc = _crc_ok(buf)
    out["crc32_ok"] = crc

    chemicals = []
    for i in range(MAX_CHEMICALS):
        off = HEADER_SIZE + i * NEUROCHEMICAL_SIZE
        if off + NEUROCHEMICAL_SIZE > len(buf):
            break
        if not _sane_chemical(buf, off, i):
            break
        chemicals.append(
            {
                "name": CHEMICALS[i],
                "level": round(_f32(buf, off + 8), 6),
                "baseline": round(_f32(buf, off + 12), 6),
                "receptor_sensitivity": round(_f32(buf, off + 16), 6),
                "velocity": round(_f32(buf, off + 20), 6),
                "receptor_subtypes": [
                    round(_f32(buf, off + 24), 6),
                    round(_f32(buf, off + 28), 6),
                ],
                "desensitization_factor": round(_f32(buf, off + 32), 6),
                "internalization_factor": round(_f32(buf, off + 36), 6),
                "tonic_level": round(_f32(buf, off + 40), 6),
                "phasic_level": round(_f32(buf, off + 44), 6),
                "vesicular_pool": round(_f32(buf, off + 48), 6),
                "id": buf[off + 52],
            }
        )
    if chemicals:
        verified = all(c["id"] == i for i, c in enumerate(chemicals))
        out["chemicals"] = chemicals
        out["chemicals_layout"] = "id-verified" if verified else "numeric-only"
        if not verified:
            out["chemicals_note"] = (
                "records decoded on numeric plausibility alone — "
                "the id discriminant did not match, so treat names "
                "as positional guesses"
            )
    else:
        out["chemicals"] = []
        out["chemicals_note"] = (
            "no plausible Neurochemical records at offset 56 — "
            "this schema predates or postdates the stable stride"
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=None,
        help="directory for <name>.json outputs (default: beside each input)",
    )
    args = ap.parse_args()

    rc = 0
    for path in args.files:
        if not path.is_file():
            print(f"decode_core_state: {path}: not a file", file=sys.stderr)
            rc = 1
            continue
        result = decode(path)
        out_dir = args.out_dir or path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / (path.name + ".json")
        out_path.write_text(json.dumps(result, indent=2) + "\n")
        n = len(result.get("chemicals") or [])
        print(
            f"{path.name}: schema v{result.get('schema_version')} "
            f"({result.get('state_size')}B), crc={result.get('crc32_ok')}, "
            f"{n} chemicals -> {out_path}"
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
