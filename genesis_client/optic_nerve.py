"""Optic nerve — the mind's end of the afferent path.

The body's optic nerve (``src/daemon/optic_nerve.rs`` — the daemon owns
the camera now, a capture thread inside the body rather than a separate
process) writes raw frames into the POSIX shared-memory segment
``/genesis_optic_nerve``. This module attaches to that segment and wraps
the live frame directly into a NumPy array without any serialization,
JSON, or socket round-trips.

The frame counter uses a seqlock protocol: the writer increments it to an
odd value before writing the frame, then to an even value when the write
is complete. The reader retries if it sees an odd counter or if the
counter changes between the two reads surrounding the frame copy.

This is the afferent wire only — it delivers pixels. What the pixels
*mean* lives in the visual cortex (``occipital_lobe/perception/vision.py``),
which is the words side.
"""

from __future__ import annotations

import struct
from multiprocessing import resource_tracker, shared_memory

import numpy as np

NAME = "genesis_optic_nerve"
HEADER = 28

# Layout, same as src/daemon/optic_nerve.rs:
#   u64 counter (seqlock: even = frame complete, odd = write in progress)
#   u32 width
#   u32 height
#   [u8; 4] fourcc
#   u32 size   (total image bytes, may include row padding)
#   u32 stride (bytes per line, may be > width * bytes_per_pixel)
_HEADER_FMT = "<QII4sII"
# Maximum retries before giving up on a consistent read.
_MAX_RETRIES = 64


class OpticNerve:
    """Attach to the live optic-nerve segment and expose frames as numpy arrays."""

    def __init__(self, name: str = NAME) -> None:
        """Attach to the named optic-nerve shared-memory segment without creating it."""
        self._shmem = shared_memory.SharedMemory(name=name, create=False)
        # Prevent the multiprocessing resource tracker from unlinking the
        # persistent shared memory when this Python process exits. The
        # tracker was registered with the POSIX name (leading slash);
        # the public `.name` property strips it on some versions, so
        # try both spellings and tolerate lookup failures — leaking the
        # registration is safe (segment survives), unlinking it is not.
        for candidate in (
            getattr(self._shmem, "_name", None),
            getattr(self._shmem, "name", None),
        ):
            if not candidate:
                continue
            try:
                resource_tracker.unregister(candidate, "shared_memory")
                break
            except (KeyError, AttributeError):
                continue
        self._buf: memoryview | None = self._shmem.buf

    def close(self) -> None:
        """Detach from the shared memory. The underlying segment survives."""
        # Release our own memoryview first: any slice or np.frombuffer
        # view still alive holds an exported pointer on the segment and
        # SharedMemory.close() raises BufferError while exports exist.
        if self._buf is not None:
            self._buf.release()
            self._buf = None
        self._shmem.close()

    def read_header(self) -> tuple[int, int, int, bytes, int, int]:
        """Return counter, width, height, fourcc, size, stride."""
        assert self._buf is not None
        raw = self._buf[:HEADER]
        return struct.unpack(_HEADER_FMT, raw)

    def _read_counter(self) -> int:
        """Read just the frame counter (first 8 bytes)."""
        assert self._buf is not None
        return struct.unpack_from("<Q", self._buf, 0)[0]

    def latest(self, copy: bool = False) -> np.ndarray | None:
        """Return the latest frame as an HWC uint8 numpy array.

        Uses the seqlock protocol to guarantee a consistent read: the
        counter must be even and stable across two reads surrounding the
        frame copy. Returns ``None`` if no consistent frame could be
        read after ``_MAX_RETRIES`` attempts (e.g. the writer is
        producing frames faster than we can read them).

        The array is a zero-copy view of the shared memory for the RGB
        formats unless ``copy=True``; YUYV is always decoded (a packed
        wire form is not a view) and unknown fourccs return the raw
        1-D payload. RGB3/BGR3 frames are always delivered as
        (H, W, 3) RGB — the channel order is normalized here so no
        consumer ever handles wire byte order.
        """
        assert self._buf is not None
        offset = HEADER

        for _ in range(_MAX_RETRIES):
            # Seqlock read: read counter, check even, read frame, re-read counter.
            c1 = self._read_counter()
            if c1 & 1:
                # Write in progress — retry.
                continue
            if c1 == 0:
                # The segment exists but no frame has ever been
                # published — the header may still be mid-write, so
                # there is nothing consistent to read yet.
                return None

            # Read the full header (width, height, fourcc, size, stride).
            _counter, width, height, fourcc, size, stride = self.read_header()

            # Snapshot the frame data.
            frame = np.frombuffer(self._buf, dtype=np.uint8, offset=offset, count=size)

            # Re-read the counter. If it changed, the frame was overwritten
            # during our read — retry.
            c2 = self._read_counter()
            if c1 != c2:
                continue

            # Consistent read — shape and convert the frame.
            # Handle row padding: if stride > width * bytes_per_pixel,
            # the driver added padding bytes at the end of each row.
            # We reshape to (height, stride) then slice the valid pixels.
            if fourcc in (b"RGB3", b"BGR3"):
                bpp = 3
                row_bytes = width * bpp
                if stride == row_bytes:
                    frame = frame[: row_bytes * height].reshape((height, width, bpp))
                else:
                    frame = frame[: stride * height].reshape((height, stride))
                    frame = frame[:, :row_bytes].reshape((height, width, bpp))
                if fourcc == b"BGR3":
                    # V4L2's 24-bit fourccs name the byte order in
                    # memory (unlike the 32-bit word-order formats):
                    # RGB3 is already R,G,B; BGR3 stores B,G,R and is
                    # the one that needs flipping so downstream sees
                    # RGB.
                    frame = frame[..., ::-1]
            elif fourcc == b"YUYV":
                # YUYV is 2 bytes per pixel, uncompressed. Decode the
                # packed pairs to RGB here — the wire format is the
                # nerve's business; every consumer downstream (LGN,
                # visual pathway, cortex) receives canonical pixels.
                bpp = 2
                row_bytes = width * bpp
                if stride == row_bytes:
                    frame = frame[: row_bytes * height].reshape((height, width, bpp))
                else:
                    frame = frame[: stride * height].reshape((height, stride))
                    frame = frame[:, :row_bytes].reshape((height, width, bpp))
                frame = yuyv_to_rgb(frame)
            else:
                # For other uncompressed formats, return the raw 1D buffer as-is.
                frame = frame[:size]
            if copy:
                result = np.copy(frame)
                del frame
                return result
            return frame

        return None


def yuyv_to_rgb(yuyv: np.ndarray) -> np.ndarray:
    """Decode packed YUYV (H, W, 2) wire pairs to RGB (H, W, 3).

    YUYV stores two bytes per pixel — luma plus shared chroma in
    [Y0 U Y1 V] quads — which is a wire packing, not a pixel. This is
    the canonical decode: BT.601 limited-range, even pixels take U,
    odd take V, interleaved back to HxWx3. Every consumer of the
    nerve shares it so no pathway ever sees the packed form.
    """
    flat = yuyv.reshape(-1).astype(np.int32)
    y0 = flat[0::4] - 16
    u = flat[1::4] - 128
    y1 = flat[2::4] - 16
    v = flat[3::4] - 128

    def yuv_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
        r = (298 * y + 409 * cr + 128) >> 8
        g = (298 * y - 100 * cb - 208 * cr + 128) >> 8
        b = (298 * y + 516 * cb + 128) >> 8
        return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)

    h, w = yuyv.shape[:2]
    rgb0 = yuv_to_rgb(y0, u, v).reshape(h, w // 2, 3)
    rgb1 = yuv_to_rgb(y1, u, v).reshape(h, w // 2, 3)

    rgb = np.empty((h, w, 3), dtype=np.uint8)
    rgb[:, 0::2, :] = rgb0
    rgb[:, 1::2, :] = rgb1
    return rgb


def latest_frame(copy: bool = True) -> np.ndarray | None:
    """One-shot: return the latest frame.

    Always returns a copy. The ``copy`` parameter is accepted for
    backward compatibility but a zero-copy view is unsafe in this
    one-shot helper: the ``OpticNerve`` object is local and goes out of
    scope when the function returns, which unmaps the shared memory
    backing the view and leaves the caller with a dangling pointer
    (use-after-unmap). Callers that need a zero-copy view should
    construct an ``OpticNerve`` directly and keep it alive for the
    lifetime of the view.

    Returns ``None`` if no consistent frame could be read (e.g. the
    writer is producing frames faster than we can read them).
    """
    try:
        nerve = OpticNerve()
    except FileNotFoundError:
        # No nerve segment — the body's eye is dark (camera absent or
        # the capture limb between re-open attempts). That is the
        # documented text-only degradation: no frame, not a fault.
        return None
    try:
        return nerve.latest(copy=True)
    finally:
        nerve.close()
