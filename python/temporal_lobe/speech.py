"""Voice for Genesis — text-to-speech (Piper) and speech-to-text (Vosk/Google).

This module provides two classes:

  ``Voice`` — text-to-speech (TTS). Uses Android system TTS through
  Termux:API on Termux, otherwise Piper neural TTS when available,
  falling back to espeak-ng.

  ``VoiceInput`` — speech-to-text (STT). Uses Vosk (offline) when
  a model is installed, falling back to Google Web Speech API.

Usage::

    from temporal_lobe.speech import Voice, VoiceInput

    voice = Voice()                    # TTS
    voice.speak("Hello there")         # speaks aloud

    mic = VoiceInput()                 # STT
    text = mic.listen()                # blocks until you speak
"""

from __future__ import annotations

import collections
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

from genesis_client.threads import call_on_named_thread, named_thread
from infrastructure.config import VOSK_MODEL_NAME, vosk_model_dir
from infrastructure.text import is_blank
from infrastructure.text import sentences as _sentences

logger = logging.getLogger(__name__)


# ─── Paths ────────────────────────────────────────────────────────
def _find_voices_dir() -> Path:
    """Locate the voice-model directory.

    This used to be ``Path(__file__).parent.parent / "voices"``, which
    was correct only while this module sat at the package root. Moving
    it into ``temporal_lobe/`` silently repointed the lookup at
    ``python/voices``, which does not exist — so the voice
    reported itself unavailable even with Piper installed and models
    present. Depth-counting ``__file__`` is exactly the kind of path
    that breaks again on the next reorganization.

    So resolve it by content instead: walk up from this file and take
    the first ``voices/`` that actually holds voice models. An explicit
    ``GENESIS_VOICES_DIR`` overrides the search for unusual layouts.
    """
    override = os.environ.get("GENESIS_VOICES_DIR")
    if override:
        return Path(override).expanduser()
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "voices"
        if candidate.is_dir() and any(candidate.glob("*.onnx")):
            return candidate
    # No models anywhere up the tree: return the historical location so
    # the error message names the path the user is expected to fill.
    return Path(__file__).resolve().parents[2] / "voices"


_VOICES_DIR = _find_voices_dir()
_PIPER_BIN = _VOICES_DIR / "piper"
_PIPER_MODEL = _VOICES_DIR / "amy-medium.onnx"
_PIPER_MODEL_FALLBACK = _VOICES_DIR / "amy-low.onnx"

VOSK_MODEL_DIR = vosk_model_dir()

# Maximum character length per TTS chunk. Piper synthesizes audio
# in real-time — on slow CPUs, long text can exceed the 30-second
# reap timeout. ~150 chars keeps each invocation well under timeout.
_MAX_TTS_CHUNK_CHARS = 150


def _thermal_strain(temp_c: float | None) -> float:
    """Fever intensity [0, 1] for the voice.

    The same ramp the daemon's heat-stress impulse uses
    (src/daemon/interoception.rs): 0 at 65°C, saturating at 85°C.
    ``None`` (no thermal reading) is 0 — an absent sensor is never a
    fever, matching the body's own presence discipline.
    """
    if temp_c is None:
        return 0.0
    return max(0.0, min(1.0, (temp_c - 65.0) / 20.0))


def _chunk_text_for_tts(text: str) -> list[str]:
    """Split text into sentence-sized chunks for TTS.

    Piper generates audio in real-time. On a slow CPU, a long
    utterance can take longer than the 30-second reap timeout,
    causing "TTS child timed out, killing" and no audio. Splitting
    into sentence-sized chunks keeps each Piper invocation short.

    Splits on sentence boundaries (. ! ?) first, then on commas
    for very long sentences. Returns the original text as a
    single-element list if it's already short enough.
    """
    text = text.strip()
    if len(text) <= _MAX_TTS_CHUNK_CHARS:
        return [text] if text else []

    import re

    # Split on sentence boundaries, keeping the delimiter
    sentences = _sentences(text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        # If a single sentence is too long, split on commas
        if len(sentence) > _MAX_TTS_CHUNK_CHARS:
            if current:
                chunks.append(current.strip())
                current = ""
            comma_parts = re.split(r"(?<=[,;:])\s+", sentence)
            for part in comma_parts:
                if len(current) + len(part) + 1 <= _MAX_TTS_CHUNK_CHARS:
                    current = (current + " " + part).strip() if current else part
                else:
                    if current:
                        chunks.append(current.strip())
                    current = part
            continue

        if len(current) + len(sentence) + 1 <= _MAX_TTS_CHUNK_CHARS:
            current = (current + " " + sentence).strip() if current else sentence
        else:
            if current:
                chunks.append(current.strip())
            current = sentence

    if current:
        chunks.append(current.strip())

    return [c for c in chunks if c]


# ═══════════════════════════════════════════════════════════════════
#  Text-to-Speech (Piper)
# ═══════════════════════════════════════════════════════════════════


class Voice:
    """Text-to-speech with Termux, Piper, and espeak-ng backends.

    On Termux, Android system TTS is preferred when the Termux:API
    command is installed. Elsewhere, Piper runs offline using ONNX
    models, with espeak-ng as a fallback.
    """

    def __init__(self) -> None:
        """Detect available TTS backends and load the Piper voice model."""
        # Termux uses Android's speech service instead of desktop audio playback.
        self._termux_available = shutil.which("termux-tts-speak") is not None
        self._piper_available = self._check_piper()
        self._espeak_available = self._check_espeak()
        # Which player the liveness probe verified: "aplay" or "paplay".
        # _speak_piper uses it to pick the playback command.
        self._player: str | None = None
        self._playback_available = self._check_playback()
        self._model = (
            _PIPER_MODEL
            if _PIPER_MODEL.exists()
            else _PIPER_MODEL_FALLBACK
            if _PIPER_MODEL_FALLBACK.exists()
            else None
        )
        self._sample_rate = 22050
        if self._model is not None:
            config_path = self._model.with_name(self._model.name + ".json")
            try:
                with config_path.open() as f:
                    self._sample_rate = json.load(f)["audio"]["sample_rate"]
            except (OSError, KeyError, json.JSONDecodeError) as e:
                logger.debug(f"__init__ failed: {e}")
        self._piper_proc: subprocess.Popen | None = None
        self._play_proc: subprocess.Popen | None = None
        self._all_procs: list[subprocess.Popen] = []  # track all spawned procs
        self._procs_lock = threading.Lock()
        self._speaking_count = 0
        self._speaking_lock = threading.Lock()
        self._last_spoke_time = 0.0
        self._speech_tail = 0.3  # keep mic muted for 300ms after TTS ends
        # Speech queue: when speech is in progress, new utterances are
        # queued instead of cutting off the current speech. This prevents
        # her words from being truncated mid-sentence when multiple
        # thoughts or responses arrive in quick succession.
        self._speech_queue: collections.deque[
            tuple[str, float, float, float, float, float | None]
        ] = collections.deque(maxlen=3)
        self._queue_lock = threading.Lock()

    def _check_piper(self) -> bool:
        """Check if Piper binary exists and is executable."""
        return _PIPER_BIN.exists() and os.access(_PIPER_BIN, os.X_OK)

    def _check_espeak(self) -> bool:
        """Check if espeak-ng is available."""
        try:
            subprocess.run(
                ["espeak-ng", "--version"],
                capture_output=True,
                timeout=2,
            )
            return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False

    def _check_playback(self) -> bool:
        """Check whether a working audio output exists for local TTS.

        Binary presence is not playback: aplay/paplay can be installed
        while the device or audio server is dead (a proot with no
        /dev/snd, a PulseAudio bridge that stopped). Every utterance
        then spawns a Piper/player pair that hangs until the reaper
        kills it — each speech waiting out the full timeout. Probe
        once at boot; on failure the voice degrades to text-only,
        the same rule as a missing microphone.
        """
        if shutil.which("aplay") is not None:
            # /dev/snd access was the old test, but it misses the
            # ALSA→Pulse plugin: a proot on Android has no usable
            # /dev/snd yet aplay still reaches sound through Pulse.
            # Probe the real output path with 40 ms of silence — a dead
            # ALSA or a refused Pulse connection fails fast instead of
            # hanging once per utterance.
            try:
                if (
                    subprocess.run(
                        ["aplay", "-t", "raw", "-f", "u8", "-r", "8000", "-c", "1", "-q"],
                        input=b"\x80" * 320,
                        capture_output=True,
                        timeout=5,
                    ).returncode
                    == 0
                ):
                    self._player = "aplay"
                    return True
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass
            # aplay exists but can't reach sound — Pulse may still
            # serve paplay; fall through to that probe.
        if shutil.which("paplay") is None:
            return False
        # PulseAudio/PipeWire: ask the server rather than trusting the
        # client binary — a refused daemon answers instantly. The
        # canonical probe lives in brainstem.platform (the same check
        # the proot audio bridge publishes).
        if shutil.which("pactl") is not None:
            from brainstem.platform import pulse_audio_available

            if pulse_audio_available():
                self._player = "paplay"
                return True
            return False
        # No pactl: play 40 ms of silence through the same raw path
        # Piper uses — a cheap end-to-end liveness probe.
        try:
            if (
                subprocess.run(
                    ["paplay", "--raw", "--rate=8000", "--format=u8", "--channels=1"],
                    input=b"\x80" * 320,
                    capture_output=True,
                    timeout=5,
                ).returncode
                == 0
            ):
                self._player = "paplay"
                return True
            return False
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False

    def is_available(self) -> bool:
        """True if any TTS backend is available."""
        return bool(
            self._termux_available
            or (self._playback_available and (self._piper_available or self._espeak_available))
        )

    def describe(self) -> str:
        """Human-readable description of the current TTS setup."""
        if self._termux_available:
            return "Android system TTS via Termux:API"
        if not self._playback_available:
            return "unavailable"
        if self._piper_available and self._model:
            return f"Voice: Piper neural TTS ({self._model.name})"
        if self._espeak_available:
            return "espeak-ng (fallback)"
        return "unavailable"

    def speak(
        self,
        text: str,
        blocking: bool = False,
        alertness: float = 0.5,
        valence: float = 0.0,
        caution: float = 0.0,
        creativity: float = 0.0,
        temp_c: float | None = None,
    ) -> None:
        """Speak text aloud.

        Args:
            text: The text to speak.
            blocking: If True, wait for speech to finish before
                returning. If False, return immediately while
                speech plays in the background.
            alertness: 0-1, affects speech rate (higher = faster).
            valence: -1 to 1, affects pitch (positive = higher).
            caution: 0-1, slows speech slightly (careful delivery).
            creativity: 0-1, adds slight pitch variation.
            temp_c: body temperature in °C (None = no thermal voice).
                A fever slows and unsteadies her speech over the same
                65–85°C ramp the body calls warm→critical.
        """
        if is_blank(text):
            return

        # Chunk long text to keep each Piper invocation short on slow
        # CPUs — Piper generates audio slower than real-time (on the
        # A8-6410, a 200-character utterance can take 20+ seconds to
        # synthesize). Splitting into sentence-sized chunks (max ~150
        # chars each) keeps per-invocation latency low; the reap
        # timeout in _speak_piper scales with chunk length.
        chunks = _chunk_text_for_tts(text)
        if len(chunks) <= 1:
            self._speak_single(text, blocking, alertness, valence, caution, creativity, temp_c)
            return
        # Speak each chunk sequentially. Non-blocking mode queues
        # the remaining chunks so they play in order without cutting
        # off the current speech.
        for i, chunk in enumerate(chunks):
            if i == 0:
                self._speak_single(chunk, blocking, alertness, valence, caution, creativity, temp_c)
            else:
                with self._queue_lock:
                    max_q = self._speech_queue.maxlen or 3
                    if len(self._speech_queue) < max_q:
                        self._speech_queue.append(
                            (chunk, alertness, valence, caution, creativity, temp_c)
                        )

    def _speak_single(
        self,
        text: str,
        blocking: bool,
        alertness: float,
        valence: float,
        caution: float,
        creativity: float,
        temp_c: float | None,
    ) -> None:
        """Speak a single chunk of text (internal helper)."""

        # If already speaking, queue the new utterance instead of
        # cutting off the current speech mid-sentence. This prevents
        # her words from being truncated when multiple thoughts or
        # responses arrive in quick succession. Blocking speech
        # always interrupts — the caller is waiting for it.
        if not blocking and self.is_speaking:
            with self._queue_lock:
                max_q = self._speech_queue.maxlen or 3
                if len(self._speech_queue) < max_q:
                    self._speech_queue.append(
                        (text, alertness, valence, caution, creativity, temp_c)
                    )
            return

        self.stop()
        self._start_speaking()

        # Adjust speech rate based on emotional state
        # Base 1.25 gives a conversational pace a touch slower than the
        # previous 1.45. Higher alertness → faster speech; higher caution
        # → slower speech.
        rate_factor = 1.25 + (alertness - 0.5) * 0.4 - caution * 0.15
        # A fever makes speech slower and effortful — same 65–85°C ramp
        # the daemon's heat-stress impulse uses
        # (src/daemon/interoception.rs).
        heat = _thermal_strain(temp_c)
        rate_factor -= heat * 0.35
        rate_factor = max(0.9, min(1.8, rate_factor))

        try:
            if self._termux_available:
                pitch = max(0.7, min(1.3, 1.0 + valence * 0.15 + creativity * 0.05))
                self._speak_termux(text, blocking, rate_factor, pitch)
            elif not self._playback_available:
                # No working output — degrade to text-only rather than
                # spawning a child that waits out the reap timeout.
                with self._queue_lock:
                    self._speech_queue.clear()
                if not blocking:
                    self._done_speaking()
            elif self._piper_available and self._model:
                self._speak_piper(text, blocking, rate_factor, heat)
            elif self._espeak_available:
                self._speak_espeak(text, blocking, rate_factor)
        finally:
            if blocking:
                self._done_speaking()

    def _reap_children(self, procs: tuple[subprocess.Popen, ...], timeout: float = 30.0) -> None:
        """Reap finished TTS child processes so they don't become zombies.

        Includes a timeout so a hung Piper/aplay process (e.g. audio
        device busy, pipe full) doesn't block forever and leak. If the
        timeout expires, the process is killed. Callers pass a timeout
        scaled to the utterance length because Piper synthesis time is
        proportional to text length (RTF > 1 on slow CPUs).
        """
        try:
            for proc in procs:
                if proc is None:
                    continue
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    logger.warning("TTS child timed out, killing")
                    try:
                        proc.kill()
                        proc.wait(timeout=5)
                    except Exception as e:  # noqa: BLE001
                        logger.debug(f"failed to kill TTS child: {e}")
                    # A hung player usually means the audio server died
                    # mid-session — re-probe once so later utterances
                    # degrade instead of each waiting out the timeout.
                    if not self._termux_available:
                        self._playback_available = self._check_playback()
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"reap child failed: {e}")
        finally:
            self._done_speaking()
            self._play_next_queued()

    def _play_next_queued(self) -> None:
        """Play the next queued utterance if any.

        Called after the current speech finishes (in _reap_children).
        Dequeues one utterance and plays it non-blocking. This is the
        drain side of the speech queue — speak() enqueues when busy,
        and this method dequeues when idle.
        """
        with self._queue_lock:
            if not self._speech_queue:
                return
            text, alertness, _valence, caution, _creativity, temp_c = self._speech_queue.popleft()
        # Play the queued utterance. We call the internal playback
        # directly (not speak()) to avoid re-checking is_speaking,
        # which would re-queue and never play.
        self._start_speaking()
        heat = _thermal_strain(temp_c)
        rate_factor = 1.25 + (alertness - 0.5) * 0.4 - caution * 0.15 - heat * 0.35
        rate_factor = max(0.9, min(1.8, rate_factor))
        try:
            if self._termux_available:
                self._speak_termux(text, False, rate_factor, 1.0)
            elif not self._playback_available:
                with self._queue_lock:
                    self._speech_queue.clear()
                self._done_speaking()
            elif self._piper_available and self._model:
                self._speak_piper(text, False, rate_factor, heat)
            elif self._espeak_available:
                self._speak_espeak(text, False, rate_factor)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"queued speak failed: {e}")
            self._done_speaking()

    def _start_speaking(self) -> None:
        """Increment the speaking counter under lock to mark speech as active."""
        with self._speaking_lock:
            self._speaking_count += 1

    def _done_speaking(self) -> None:
        """Decrement the speaking counter, recording the time when it reaches zero."""
        with self._speaking_lock:
            self._speaking_count = max(0, self._speaking_count - 1)
            if self._speaking_count == 0:
                self._last_spoke_time = time.time()

    @property
    def is_speaking(self) -> bool:
        """True while any TTS child is still speaking, plus a short tail."""
        with self._speaking_lock:
            if self._speaking_count > 0:
                return True
        return time.time() - self._last_spoke_time < self._speech_tail

    def _speak_termux(
        self, text: str, blocking: bool, rate_factor: float, pitch: float = 1.0
    ) -> None:
        """Speak through Android TTS on Termux, with bounded process lifetime."""
        cmd = [
            "termux-tts-speak",
            "-s",
            "MUSIC",
            "-r",
            f"{rate_factor:.2f}",
            "-p",
            f"{pitch:.2f}",
            text,
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._play_proc = proc
            with self._procs_lock:
                self._all_procs.append(proc)
            timeout = max(15.0, min(60.0, len(text) * 0.25 + 10.0))
            if blocking:
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    logger.warning("Termux TTS timed out; stopping speech process")
                    proc.kill()
                    proc.wait(timeout=2)
            else:
                named_thread(
                    "tts-reaper",
                    self._reap_children,
                    args=((proc,), timeout),
                    comm="g-tts-reap",
                ).start()
        except (OSError, subprocess.SubprocessError) as e:
            logger.warning("Termux TTS failed: %s", e)

    def _speak_piper(
        self, text: str, blocking: bool, rate_factor: float = 1.0, heat: float = 0.0
    ) -> None:
        """Speak using Piper neural TTS."""
        try:
            # Piper reads text from stdin and writes raw audio to stdout.
            # We pipe that to aplay for playback.
            # Piper supports --length-scale to adjust speech rate
            # (lower = faster, higher = slower; default ~1.0)
            length_scale = 1.0 / rate_factor
            cmd = [
                str(_PIPER_BIN),
                "--model",
                str(self._model),
                "--output-raw",
                "--length-scale",
                str(length_scale),
            ]
            if heat > 0.0:
                # Fever voice: duration-noise scales with heat (unsteady
                # rhythm — the phoneme-identical noise of --noise-scale
                # would read as slurred, not strained) and the pause
                # between sentences lengthens (labored breath pacing).
                cmd += [
                    "--noise-w-scale",
                    str(0.8 + 0.5 * heat),
                    "--sentence-silence",
                    str(0.2 + 0.5 * heat),
                ]
            # Set LD_LIBRARY_PATH so piper finds its shared libs
            env = os.environ.copy()
            env["LD_LIBRARY_PATH"] = str(_VOICES_DIR) + ":" + env.get("LD_LIBRARY_PATH", "")

            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
            )
            # Send text to Piper
            assert proc.stdin is not None
            proc.stdin.write(text.encode("utf-8"))
            proc.stdin.close()

            # Play the raw audio.
            #
            # Buffer configuration: Piper generates audio in real-time
            # and pipes it to aplay. With the PipeWire ALSA plugin
            # (this system's audio backend), the default buffer sizes
            # are too small — scheduling jitter causes buffer underruns
            # that produce crackling/popping in the output.
            #
            # --buffer-time=200000 (200ms): the ALSA ring buffer holds
            #   200ms of audio. This gives PipeWire enough headroom to
            #   absorb scheduling delays without underrunning.
            # --period-time=50000 (50ms): PipeWire wakes every 50ms to
            #   pull data. Smaller periods = lower latency but more CPU;
            #   50ms is a good balance for TTS (latency is irrelevant
            #   for one-way speech output).
            #
            # The crackling was specifically caused by the default
            # ~50ms buffer with the PipeWire backend — any scheduling
            # hiccup would underrun it. 200ms is 4x that, stable.
            # Player selection: whichever transport the liveness probe
            # verified. aplay reaches sound through hardware or the
            # ALSA→Pulse plugin (a proot on Android has no /dev/snd but
            # aplay still plays through Pulse); paplay speaks Pulse
            # natively and takes the same raw S16_LE stream Piper emits.
            player = getattr(self, "_player", None)
            if player is None:
                player = "aplay" if shutil.which("aplay") is not None else "paplay"
            if player == "aplay":
                play_cmd = [
                    "aplay",
                    "-r",
                    str(self._sample_rate),
                    "-f",
                    "S16_LE",
                    "-c",
                    "1",
                    "-q",
                    "--buffer-time=200000",
                    "--period-time=50000",
                ]
            else:
                play_cmd = [
                    "paplay",
                    "--raw",
                    f"--rate={self._sample_rate}",
                    "--format=s16le",
                    "--channels=1",
                ]
            self._piper_proc = proc
            try:
                self._play_proc = subprocess.Popen(
                    play_cmd,
                    stdin=proc.stdout,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                # aplay failed to start — terminate the already-running
                # Piper process before falling back to espeak, otherwise
                # it becomes an orphan (not in _all_procs, never reaped).
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except Exception:  # noqa: BLE001
                    proc.kill()
                self._piper_proc = None
                raise
            with self._procs_lock:
                self._all_procs.extend([proc, self._play_proc])

            if blocking:
                self._play_proc.wait()
                proc.wait()
            else:
                # Piper synthesis time scales with text length (~3.5 s
                # model load + RTF ≈ 2-3× the spoken duration on slow
                # CPUs, worse under system load). A fixed 30 s timeout
                # killed mid-length utterances, so scale it: ~0.6 s per
                # character with a 60 s floor covers RTF ≈ 4.
                tts_timeout = max(60.0, 15.0 + 0.6 * len(text))
                named_thread(
                    "tts-reaper",
                    self._reap_children,
                    args=((proc, self._play_proc), tts_timeout),
                    comm="g-tts-reap",
                ).start()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Piper TTS failed: {e}")
            if self._espeak_available:
                self._speak_espeak(text, blocking, rate_factor)

    def _speak_espeak(self, text: str, blocking: bool, rate_factor: float = 1.0) -> None:
        """Speak using espeak-ng (fallback)."""
        try:
            # espeak rate: words per minute (default 175)
            rate = int(175 * rate_factor)
            cmd = ["espeak-ng", text, "-s", str(rate)]
            self._play_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with self._procs_lock:
                self._all_procs.append(self._play_proc)
            if blocking:
                self._play_proc.wait()
            else:
                named_thread(
                    "tts-reaper",
                    self._reap_children,
                    args=((self._play_proc,),),
                    comm="g-tts-reap",
                ).start()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"espeak-ng failed: {e}")

    def stop(self) -> None:
        """Stop any currently playing speech."""
        # Clear any queued utterances — they're stale once we stop.
        with self._queue_lock:
            self._speech_queue.clear()
        # Kill the latest procs (fast path)
        for proc in (self._piper_proc, self._play_proc):
            if proc:
                try:
                    proc.terminate()
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                except Exception as e:  # noqa: BLE001
                    logger.debug(repr(e))
        # Also kill any orphaned procs from previous non-blocking calls
        # whose _reap_children thread is still blocked on wait().
        with self._procs_lock:
            orphans = [p for p in self._all_procs if p.poll() is None]
            self._all_procs.clear()
        for proc in orphans:
            try:
                proc.terminate()
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"failed to stop TTS proc: {e}")
        self._piper_proc = None
        self._play_proc = None


# ═══════════════════════════════════════════════════════════════════
#  Speech-to-Text (Vosk / Google)
# ═══════════════════════════════════════════════════════════════════


def _can_use_termux_speech() -> bool:
    """Check for the Android system speech command without invoking it."""
    return bool(
        (os.environ.get("ANDROID_ROOT") or os.environ.get("ANDROID_DATA"))
        and shutil.which("termux-speech-to-text")
    )


class VoiceInput:
    """Speech-to-text from the microphone.

    Automatically selects the best available backend:
    - Vosk if a model is installed (offline, no latency)
    - Google Web Speech API as fallback (online, high accuracy)

    Audio capture uses ``sounddevice`` which ships pre-built wheels.
    """

    def __init__(self, backend: str = "auto", sample_rate: int = 16000, lazy: bool = False) -> None:
        """Initialize speech-to-text with optional lazy model loading."""
        self.sample_rate = sample_rate
        self._backend: str | None = None
        self._vosk_model: Any = None
        self._vosk_module: Any = None
        self._sr_recognizer: Any = None
        self._lock = threading.Lock()

        if lazy:
            # Defer model loading until the user actually uses /voice.
            # This saves several seconds of startup time in normal typing mode.
            if backend in ("auto", "vosk") and self._can_use_vosk():
                self._backend = "vosk"
                return
            if backend in ("auto", "google") and self._can_use_google():
                self._backend = "google"
                return
        else:
            if backend in ("auto", "vosk"):
                if self._init_vosk():
                    self._backend = "vosk"
                    logger.info("Voice input: using Vosk (offline)")
                    return

            if backend in ("auto", "google"):
                if self._init_google():
                    self._backend = "google"
                    logger.info("Voice input: using Google Web Speech API (online)")
                    return

        if _can_use_termux_speech():
            self._backend = "termux-api"
            logger.info("Voice input: using Android system speech recognition through Termux:API")
            return

        logger.warning(
            "Voice input: no backend available. Install a Vosk model or configure an audio backend."
        )

    def _vosk_binding(self) -> Any:
        """Import the Vosk binding this platform actually has.

        ``vosk_termux`` is the Android/Termux wheel; everywhere else —
        desktop Linux and Android-proot distros alike — the canonical
        ``vosk`` package is the binding. Mirrors the selection in
        ``occipital_lobe.perception.ambient`` so both listeners load
        the same module the model was built with.
        """
        if self._vosk_module is not None:
            return self._vosk_module
        import importlib

        from brainstem.platform import TERMUX, platform_name

        names = ("vosk_termux", "vosk") if platform_name() == TERMUX else ("vosk",)
        for name in names:
            try:
                return importlib.import_module(name)
            except (ImportError, OSError):
                continue
        return None

    def _can_use_vosk(self) -> bool:
        """Check whether Vosk *could* be used, without loading the model."""
        model_path = VOSK_MODEL_DIR / VOSK_MODEL_NAME
        if not model_path.exists():
            return False
        import importlib.util

        from brainstem.platform import TERMUX, platform_name

        names = ("vosk_termux", "vosk") if platform_name() == TERMUX else ("vosk",)
        return any(importlib.util.find_spec(name) is not None for name in names)

    def _can_use_google(self) -> bool:
        """Check whether the Google SR module is available."""
        import importlib.util

        return importlib.util.find_spec("speech_recognition") is not None

    def _ensure_loaded(self) -> bool:
        """If lazy-loaded, actually initialize the backend now."""
        if self._backend == "vosk" and self._vosk_model is None:
            return self._init_vosk()
        if self._backend == "google" and self._sr_recognizer is None:
            return self._init_google()
        return self._backend is not None

    def _init_vosk(self) -> bool:
        """Try to load the Vosk model."""
        model_path = VOSK_MODEL_DIR / VOSK_MODEL_NAME
        if not model_path.exists():
            logger.debug(f"Vosk model not found at {model_path}")
            return False
        module = self._vosk_binding()
        if module is None:
            logger.debug("Vosk binding not importable on this platform")
            return False
        self._vosk_module = module
        try:
            self._vosk_model = module.Model(str(model_path))
            logger.debug("Vosk model loaded")
            return True
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Vosk init failed: {e}")
            return False

    def _init_google(self) -> bool:
        """Try to initialize Google Web Speech API."""
        try:
            import speech_recognition as sr

            self._sr_recognizer = sr.Recognizer()
            self._sr_recognizer.energy_threshold = 300
            self._sr_recognizer.dynamic_energy_threshold = True
            return True
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Google init failed: {e}")
            return False

    @property
    def available(self) -> bool:
        """True if a speech recognition backend is ready."""
        return self._backend is not None

    @property
    def backend_name(self) -> str:
        """Name of the active backend."""
        return self._backend or "none"

    def listen(self, timeout: float | None = None, phrase_limit: float = 10) -> str | None:
        """Listen for a single utterance and return the transcribed text.

        Args:
            timeout: How long to wait for speech to start (seconds).
                None = wait indefinitely.
            phrase_limit: Maximum recording time for a single phrase.

        Returns:
            Transcribed text, or None if no speech was detected.
        """
        if not self._backend:
            return None
        if self._backend == "termux-api":
            return self._listen_termux_speech(timeout, phrase_limit)
        if not self._ensure_loaded():
            return None

        with self._lock:
            if self._backend == "vosk":
                return self._listen_vosk(timeout, phrase_limit)
            if self._backend == "google":
                return self._listen_google(timeout, phrase_limit)
        return None

    @staticmethod
    def _listen_termux_speech(
        timeout: float | None,
        phrase_limit: float,
    ) -> str | None:
        """Use Android system speech recognition when local audio capture is unavailable."""
        if not _can_use_termux_speech():
            return None
        command_timeout = max(15.0, phrase_limit + (timeout or 0.0) + 5.0)
        try:
            result = subprocess.run(
                ["termux-speech-to-text"],
                capture_output=True,
                text=True,
                timeout=command_timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        transcript = result.stdout.strip()
        if not transcript or transcript.casefold() in {"null", "none"}:
            return None
        return transcript

    def _listen_vosk(self, timeout: float | None, phrase_limit: float) -> str | None:
        """Listen using Vosk (offline)."""
        # sounddevice can be installed without its PortAudio shared
        # library, in which case the import raises OSError rather than
        # ImportError. A missing backend must return no transcript, not
        # propagate out of the conversation loop.
        try:
            import sounddevice as sd
        except (ImportError, OSError) as e:
            logger.debug(f"audio input unavailable: {e}")
            return None
        module = self._vosk_binding()
        if module is None:
            logger.debug("Vosk binding not importable on this platform")
            return None
        KaldiRecognizer = module.KaldiRecognizer

        recognizer = KaldiRecognizer(self._vosk_model, self.sample_rate)
        recognizer.SetWords(True)

        chunks: list[bytes] = []
        silence_count = 0
        speech_started = False
        import time as _time

        def callback(indata: Any, frames: int, time_info: object, status: object) -> None:
            """Append incoming audio bytes to the chunk list for later recognition."""
            chunks.append(indata.tobytes())

        # Open AND start inside the named helper — the PortAudio
        # callback worker inherits the comm of whichever thread runs
        # OpenStream/StartStream first for the backend.
        def _open_vosk_stream() -> Any:
            s = sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=1024,
                dtype="int16",
                channels=1,
                callback=callback,
            )
            s.start()
            return s

        stream = call_on_named_thread("mic-io", _open_vosk_stream, comm="g-mic-io")
        consumed = 0
        try:
            start = _time.time()
            while True:
                _time.sleep(0.05)
                elapsed = _time.time() - start

                # Feed newly captured chunks to the recognizer so
                # PartialResult reflects what has actually been heard —
                # it only advances when AcceptWaveform is called.
                # AcceptWaveform returning True means Vosk detected an
                # utterance boundary on its own, which counts as speech.
                while consumed < len(chunks):
                    if recognizer.AcceptWaveform(chunks[consumed]):
                        speech_started = True
                        silence_count = 0
                    consumed += 1

                # Check Vosk partial results for speech detection
                partial = json.loads(recognizer.PartialResult())
                partial_text = partial.get("partial", "")
                if partial_text:
                    speech_started = True
                    silence_count = 0
                elif speech_started:
                    silence_count += 1

                # Timeout: no speech detected
                if timeout and elapsed > timeout and not speech_started:
                    return None

                # Phrase limit
                if elapsed > phrase_limit:
                    break

                # Speech ended (1.5s of silence after speech)
                if speech_started and silence_count > 30:
                    break
        finally:
            stream.close()

        # Get final result — reprocess all chunks in a fresh recognizer
        final_recognizer = KaldiRecognizer(self._vosk_model, self.sample_rate)
        for chunk in chunks:
            final_recognizer.AcceptWaveform(chunk)
        final = json.loads(final_recognizer.FinalResult())
        text = final.get("text", "").strip()
        return text if text else None

    def _listen_google(self, timeout: float | None, phrase_limit: float) -> str | None:
        """Listen using Google Web Speech API (online).

        Captures audio with sounddevice, saves to a temp WAV,
        then transcribes with speech_recognition.
        """
        import numpy as np
        import sounddevice as sd
        import speech_recognition as sr

        audio_chunks: list[np.ndarray] = []
        silence_frames = 0
        speech_started = False
        chunk_duration = 0.1
        chunk_samples = int(self.sample_rate * chunk_duration)
        silence_threshold = 500
        max_silence = int(1.5 / chunk_duration)
        import time as _time

        def callback(indata: Any, frames: int, time_info: object, status: object) -> None:
            """Capture audio chunks and track speech/silence via RMS energy."""
            nonlocal silence_frames, speech_started
            audio_chunks.append(indata.copy())
            rms = np.sqrt(np.mean(indata.astype(np.float32) ** 2))
            if rms > silence_threshold:
                speech_started = True
                silence_frames = 0
            elif speech_started:
                silence_frames += 1

        def _open_google_stream() -> Any:
            s = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=chunk_samples,
                dtype="int16",
                channels=1,
                callback=callback,
            )
            s.start()
            return s

        stream = call_on_named_thread("mic-io", _open_google_stream, comm="g-mic-io")
        try:
            start = _time.time()
            while True:
                _time.sleep(0.05)
                elapsed = _time.time() - start
                if timeout and elapsed > timeout and not speech_started:
                    return None
                if elapsed > phrase_limit:
                    break
                if speech_started and silence_frames > max_silence:
                    break
        finally:
            stream.close()

        if not audio_chunks or not speech_started:
            return None

        audio = np.concatenate(audio_chunks, axis=0).astype(np.int16)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
            with wave.open(tmp_path, "w") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(self.sample_rate)
                w.writeframes(audio.tobytes())

        try:
            with sr.AudioFile(tmp_path) as source:
                audio_data = self._sr_recognizer.record(source)
            text = self._sr_recognizer.recognize_google(audio_data)
            return text.strip() if text else None
        except sr.UnknownValueError:
            return None
        except sr.RequestError as e:
            logger.warning(f"Google Speech API error: {e}")
            return None
        finally:
            try:
                os.unlink(tmp_path)
            except OSError as e:
                logger.debug(repr(e))

    def listen_interactive(self, prompt: str = "Listening...") -> str | None:
        """Listen with a prompt printed to stdout.

        Prints the prompt, listens for speech, and returns the text.
        Returns None if no speech is detected within 5 seconds.
        """
        sys.stderr.write(f"  [mic] {prompt}")
        sys.stderr.flush()
        text = self.listen(timeout=5.0, phrase_limit=15.0)
        if text:
            logger.info(f' -> "{text}"')
        else:
            logger.info(" (no speech detected)")
        return text
