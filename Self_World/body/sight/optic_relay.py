#!/usr/bin/env python3
"""Optic relay — a second afferent path into /genesis_optic_nerve.

The body's own capture limb (``src/daemon/optic_nerve.rs``) negotiates
the camera's real modes itself — including MJPEG, which it decodes to
the same RGB3 wire bytes this relay writes. This relay remains for
afferents the limb does not own:

  - an HTTP MJPEG stream (e.g. a surveillance daemon's localhost feed),
  - an X11/screen region published as a second named nerve, or
  - a V4L2 device held by another capture process.

ffmpeg decodes to packed RGB24 frames; the relay writes them into the
/genesis_optic_nerve segment using the same 28-byte header + frame
counter the capture limb publishes, so the body's subcortical read and
the mind's optics layer see an ordinary eye.

Usage:
    optic_relay.py [source] [shm_name]

  source defaults to /dev/video2. Sources ending in :// are treated as
  HTTP MJPEG streams; ``x11`` captures the whole display, ``x11:WxH+X+Y``
  captures a region of it, and ``x11win:ID:WxH`` captures a window's own
  pixels by id, cropped to WxH (the screen as an eye); anything else is
  a V4L2 device.

  shm_name defaults to genesis_optic_nerve; pass a different name to
  publish a second eye (e.g. a screen-capture nerve) without
  displacing the physical camera's segment.
"""

import mmap
import os
import re
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

# The nerve frame. 1280x720 keeps a widescreen desktop's aspect
# exactly, so nothing is letterboxed away — a game window (ARC's
# grids live in one) keeps real pixels per cell instead of shrinking
# into a 640x480 postage stamp. GENESIS_SCREEN_W/H override both.
WIDTH = int(os.environ.get("GENESIS_SCREEN_W", "1280"))
HEIGHT = int(os.environ.get("GENESIS_SCREEN_H", "720"))
# Capture rate for the display grabs. She looks once per volition
# cooldown — seconds apart — so tens of frames per second are pure
# cost: x11grab reads the whole framebuffer through the X protocol
# every frame, and at 30 fps that alone saturates multiple cores.
# Ten fps keeps the nerve fresh for any look while cutting the grab
# cost roughly two thirds. GENESIS_SCREEN_FPS overrides.
FPS = int(os.environ.get("GENESIS_SCREEN_FPS", "10"))
BPP = 3
STRIDE = WIDTH * BPP
FRAME_SIZE = STRIDE * HEIGHT
HEADER_SIZE = 28
SEG_SIZE = HEADER_SIZE + FRAME_SIZE

HEADER_FMT = "<QII4sII"  # seq, width, height, fourcc, size, stride

# ffmpeg's rgb24 writes R,G,B bytes in memory — that is V4L2's RGB3:
# the fourcc names the memory order, and BGR3 would mean B,G,R bytes.
# Tag honestly or every downstream channel is swapped.
_WIRE_FOURCC = b"RGB3"


def _screen_size() -> str:
    """The root window's WxH — the full desktop across every monitor.

    ``xdpyinfo`` reports the screen's bounding box directly; ``xrandr``
    is the fallback (its first line carries the same span). Failing
    both — a headless Xvfb with no tools — 1920x1080 is the last resort;
    x11grab crops or pads the nerve frame either way.
    """
    for cmd in (["xdpyinfo"], ["xrandr"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        m = re.search(r"dimensions:\s*(\d+)x(\d+)", out) or re.search(
            r"current\s+(\d+)\s*x\s*(\d+)", out
        )
        if m:
            return f"{m.group(1)}x{m.group(2)}"
    return "1920x1080"


def _ffmpeg_cmd(source: str) -> list[str]:
    """Build the ffmpeg pipeline for the given source.

    ``x11:WxH+X+Y`` is a screen region captured like a camera
    pointed at the monitor, scaled to fit the nerve frame with padding;
    ``://`` sources are HTTP MJPEG streams; anything else is a V4L2
    device opened in MJPEG mode.
    """
    base = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if source.startswith("x11win:"):
        # x11win:ID:WxH — a window's own pixels by id, cropped to WxH
        # from its top-left. No screen geometry: the grab follows the
        # window wherever the WM puts it and never picks up a stray
        # titlebar or an occluding neighbor's pixels.
        spec = source[7:]
        wid, _, size = spec.partition(":")
        w, _, h = size.partition("x")
        display = os.environ.get("DISPLAY", ":0.0")
        return [
            *base,
            "-f",
            "x11grab",
            "-framerate",
            str(FPS),
            "-window_id",
            wid,
            "-i",
            display,
            "-vf",
            f"crop={w}:{h}:0:0,"
            f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:flags=neighbor,"
            f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=black",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    if source == "x11" or source.startswith("x11:"):
        # x11 or x11:WxH+X+Y — the display (or a rect of it), captured
        # like a camera pointed at the monitor. Aspect is preserved
        # into the nerve frame with black padding so readers can map
        # the region back deterministically. Bare ``x11`` takes the
        # whole root window.
        if source == "x11":
            spec = "+".join((_screen_size(), "0+0"))
        else:
            spec = source[4:]
        size, _, offset = spec.partition("+")
        w, _, h = size.partition("x")
        # The offset is X+Y (per the usage above); a comma-separated
        # X,Y form slips through to the same place.
        x, sep, y = offset.partition("+")
        if not sep:
            x, _, y = offset.partition(",")
        display = os.environ.get("DISPLAY", ":0.0")
        return [
            *base,
            "-f",
            "x11grab",
            "-framerate",
            str(FPS),
            "-video_size",
            f"{w}x{h}",
            "-i",
            f"{display}+{x},{y}",
            "-vf",
            f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:flags=neighbor,"
            f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=black",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    if "://" in source:
        return [
            *base,
            "-f",
            "mjpeg",
            "-reconnect",
            "1",
            "-reconnect_streamed",
            "1",
            "-i",
            source,
            *_out(),
        ]
    return [
        *base,
        "-f",
        "v4l2",
        "-input_format",
        "mjpeg",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-i",
        source,
        *_out(),
    ]


def _out() -> list[str]:
    """The shared output tail: scale to the nerve frame, emit packed RGB24."""
    return [
        "-vf",
        f"scale={WIDTH}:{HEIGHT}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]


def main() -> int:
    """Own the nerve segment and pump frames until stopped.

    Parses ``source`` and ``shm_name`` from argv, creates the POSIX
    shared memory with the capture limb's header layout, and loops:
    read one RGB24 frame from ffmpeg's stdout, publish it.
    """
    source = sys.argv[1] if len(sys.argv) > 1 else "/dev/video2"
    shm_name = sys.argv[2] if len(sys.argv) > 2 else "genesis_optic_nerve"
    shm_path = f"/dev/shm/{shm_name}"

    # One writer per segment — sensed through the nerve itself, not
    # a sidecar lock or pidfile. A live nerve pulses: its frame
    # counter advances at capture rate. Attach and listen; if the
    # counter moves, another relay already owns the eye and there is
    # no reason for us to exist — exit rather than unlink a live
    # segment out from under its writer. A silent counter (dead
    # writer, stale segment) is ours to re-open. The watch spans
    # ~0.6 s so even a slow capture rate shows several frames.
    if Path(shm_path).exists():
        try:
            fd0 = os.open(shm_path, os.O_RDONLY)
            seg0 = mmap.mmap(fd0, HEADER_SIZE, mmap.MAP_SHARED, prot=mmap.PROT_READ)
            os.close(fd0)
            seq_a = struct.unpack_from("<Q", seg0, 0)[0]
            live = False
            for _ in range(12):
                time.sleep(0.05)
                if struct.unpack_from("<Q", seg0, 0)[0] != seq_a:
                    live = True
                    break
            seg0.close()
            if live:
                print(f"optic-relay: {shm_path} is live, exiting", file=sys.stderr)
                return 0
        except (OSError, ValueError):
            pass  # unreadable or undersized — stale, we take it over

    # Own the segment like the capture limb does: drop any stale
    # object, create fresh, keep it alive for readers while we run.
    Path(shm_path).unlink(missing_ok=True)
    fd = os.open(shm_path, os.O_CREAT | os.O_RDWR, 0o600)
    os.ftruncate(fd, SEG_SIZE)
    our_ino = os.fstat(fd).st_ino
    seg = mmap.mmap(fd, SEG_SIZE, mmap.MAP_SHARED)
    os.close(fd)

    # Header is written once; the seq counter is rewritten per frame.
    struct.pack_into(HEADER_FMT, seg, 0, 0, WIDTH, HEIGHT, _WIRE_FOURCC, FRAME_SIZE, STRIDE)

    proc = subprocess.Popen(_ffmpeg_cmd(source), stdout=subprocess.PIPE, bufsize=FRAME_SIZE)
    assert proc.stdout is not None

    def _stop(*_args: object) -> None:
        """Signal handler: stop ffmpeg, close the segment, unlink it.

        The unlink is conditional on still owning the name — if a
        successor already took the segment over, removing the path
        would blind its readers, the same harm the startup probe
        exists to avoid.
        """
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
        seg.close()
        try:
            if os.stat(shm_path).st_ino == our_ino:
                Path(shm_path).unlink(missing_ok=True)
        except OSError:
            pass
        sys.exit(0)

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    print(f"optic-relay: {source} -> {shm_path} ({WIDTH}x{HEIGHT} rgb24)")
    seq = 0
    name_check_at = time.monotonic() + 2.0
    while True:
        # The mapping survives an unlink, but new readers attach by
        # name — so a segment unlinked out from under its publisher
        # blinds every fresh reader while we keep grabbing the
        # screen for nobody. Same contract the capture limb keeps:
        # lose the name, end the life.
        if time.monotonic() >= name_check_at:
            name_check_at = time.monotonic() + 2.0
            try:
                if os.stat(shm_path).st_ino != our_ino:
                    print(
                        f"optic-relay: {shm_path} was taken over, exiting",
                        file=sys.stderr,
                    )
                    _stop()
            except OSError:
                print(
                    f"optic-relay: {shm_path} unreachable, exiting",
                    file=sys.stderr,
                )
                _stop()
        frame = proc.stdout.read(FRAME_SIZE)
        if len(frame) < FRAME_SIZE:
            if proc.poll() is not None:
                print("optic-relay: source ended, exiting", file=sys.stderr)
                _stop()
            time.sleep(0.05)
            continue
        # Publish: frame bytes first, then bump the frame counter.
        seg[HEADER_SIZE : HEADER_SIZE + FRAME_SIZE] = frame
        seq += 1
        struct.pack_into("<Q", seg, 0, seq)


if __name__ == "__main__":
    sys.exit(main())
