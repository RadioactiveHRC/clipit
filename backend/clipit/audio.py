"""Read a game film's sound with the bundled ffmpeg, for the "crowd got loud" signal.

We never keep the whole soundtrack in memory: ffmpeg streams it to us as numbers and we only keep
one loudness value per 0.1 s (a 2-hour game is 72,000 small numbers instead of 460 MB of samples).
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .media import ffmpeg_exe
from .play_scores import window_loudness, window_size

SAMPLE_RATE = 16000  # plenty for loudness (phone calls use 8000), and 3x less work than 48000
CHUNK_WINDOWS = 100  # read 10 s of sound at a time
# A line like "  Stream #0:1[0x2](und): Audio: aac (LC), 44100 Hz, stereo" in ffmpeg's file report.
_AUDIO_STREAM = re.compile(r"^\s*Stream #\d+:\d+.*: Audio:", re.MULTILINE)


def has_audio_stream(path: Path | str) -> bool:
    """True if the file has a sound track. (ffmpeg describes the file when given no output.)"""
    command = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(path)]
    report = subprocess.run(command, capture_output=True, timeout=60).stderr.decode(errors="replace")
    return bool(_AUDIO_STREAM.search(report))


def read_loudness(
    path: Path | str, duration: float, progress: Callable[[float], None] | None = None
) -> np.ndarray | None:
    """Loudness (dBFS) of every 0.1 s of the film's sound, or None if the film has no sound.

    ffmpeg decodes the first sound track as mono 16 kHz 32-bit floats and writes them to a pipe.
    """
    if not has_audio_stream(path):
        return None
    command = [
        ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path),
        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-",
    ]  # fmt: skip
    # Errors go to a temporary file, not a pipe: a damaged file can print thousands of error lines,
    # and a full pipe would make ffmpeg (and us, waiting for its sound) wait forever.
    errors = tempfile.TemporaryFile()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
    assert process.stdout is not None
    chunk_bytes = window_size(SAMPLE_RATE) * CHUNK_WINDOWS * 4  # 4 bytes per float32
    pieces, read = [], 0
    try:
        while data := process.stdout.read(chunk_bytes):
            # A full chunk is a whole number of 0.1 s slices, so slices never straddle two chunks.
            samples = np.frombuffer(data[: len(data) // 4 * 4], dtype="<f4")
            pieces.append(window_loudness(np.clip(samples, -1.0, 1.0), SAMPLE_RATE))
            read += samples.size
            if progress and duration > 0:
                progress(min(read / (duration * SAMPLE_RATE), 1.0))
        if process.wait() != 0:
            errors.seek(0)
            reason = errors.read()[-2000:].decode(errors="replace").strip()
            raise RuntimeError(f"ffmpeg could not read the sound: {reason}")
    finally:
        if process.poll() is None:  # stopped early (say, the server shuts down): don't leave ffmpeg running
            process.kill()
            process.wait()
        process.stdout.close()
        errors.close()
    return np.concatenate(pieces) if pieces else np.zeros(0)
