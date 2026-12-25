"""Cut the approved plays out of the game film and stitch them into one highlight reel, with ffmpeg.

A reel is: a 3 s title card, then each clip with the small "Verified by ClipIt" badge on it.

How it's made:
1. Every part (the title card and each clip) is encoded on its own into a small mp4 with EXACTLY
   the same settings: same size, frame rate, H.264 options, and uncompressed 48 kHz stereo sound.
2. ffmpeg's "concat demuxer" then glues the parts together WITHOUT re-encoding the picture
   (-c:v copy), so it's fast and every pixel stays as it was. Only the sound is encoded once, at the
   end, into AAC. (Parts keep their sound uncompressed on purpose: AAC adds a tiny silent lead-in to
   every piece, which would leave clicks and shift the timeline by 21 ms at each join.)
3. We count the frames of every part afterwards, so reel.json says exactly when each clip starts
   in the reel and exactly which seconds of the original film it shows.

Frame-exact cutting: ffmpeg is told to start half a frame BEFORE the clip's first frame, so that
frame is never lost to rounding, and then to keep exactly N frames. Frame numbers count from the
film's first picture (like OpenCV and Milestone 3), so if the picture starts a moment after the
sound (some phones do this), every cut adds that moment (see video_start).

SECURITY: only numbers and file paths we chose go into these ffmpeg commands. Anything the athlete
typed is already drawn into the PNG pictures (see overlays.py).
"""

from __future__ import annotations

import math
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2

from .media import ffmpeg_exe, frame_index_at, probe_video

MAX_HEIGHT = 720  # recruiters watch on laptops and phones: 720p is sharp and keeps files small
MAX_FPS = 30
TITLE_SECONDS = 3.0
AUDIO_RATE = 48000

# Identical for every part, or the parts can't be glued together without re-encoding.
VIDEO_SETTINGS = [
    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
    "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
]  # fmt: skip
PART_AUDIO = ["-c:a", "pcm_s16le", "-ar", str(AUDIO_RATE), "-ac", "2"]
FINAL_AUDIO = ["-c:a", "aac", "-b:a", "128k", "-ar", str(AUDIO_RATE), "-ac", "2"]

Progress = Callable[[float, str], None]


@dataclass
class ClipPlan:
    """One clip of the reel: which frames of the original film, and how many frames in the reel."""

    play_id: str | None
    first_frame: int  # index of the clip's first frame in the original film
    out_frames: int  # how many frames the clip has in the reel
    source_start: float  # seconds into the original film (exactly on a frame boundary)
    source_end: float


def even(value: float) -> int:
    """H.264 needs even widths and heights."""
    return max(2, round(value / 2) * 2)


def output_size(width: int, height: int) -> tuple[int, int]:
    """Same shape as the film, at most 720 px tall."""
    out_h = even(min(MAX_HEIGHT, height))
    return even(width * out_h / height), out_h


def exact_rate(fps: float) -> Fraction:
    """A frame rate as an exact fraction: phones record "29.97" fps, which is really 30000/1001."""
    return Fraction(fps).limit_denominator(1001)


def read_rate(path: Path | str) -> tuple[Fraction, int]:
    """The film's exact frame rate and frame count. (meta.json's fps is rounded to 3 decimals.)"""
    cap = cv2.VideoCapture(str(path))
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if fps <= 0 or count <= 0:
        raise ValueError("Could not read the film's frame rate.")
    return exact_rate(fps), count


def output_rate(source_rate: Fraction) -> Fraction:
    """The film's frame rate, but at most 30 fps (60 fps game film doubles the work for little gain).

    Faster film keeps every 2nd (or 3rd, ...) frame: 60 -> 30, 59.94 -> 29.97, 50 -> 25. So every
    reel frame is exactly one frame of the film, and reel.json's times stay exact.
    """
    every = math.ceil(source_rate / (MAX_FPS * Fraction(101, 100)))  # a phone's "30.1 fps" is just 30
    return source_rate / max(1, every)


_PTS_TIME = re.compile(r"pts_time:\s*(-?[0-9.]+)")  # from ffmpeg's showinfo: "... pts_time:0.2 ..."


def video_start(path: Path | str) -> float:
    """When the film's first picture appears, in seconds from the start of the file (usually 0).

    Some phones start the sound a moment before the picture. Frame numbers count from the first
    picture, but ffmpeg's -ss counts from the start of the file, so every cut adds this.
    """
    command = [
        ffmpeg_exe(), "-nostdin", "-hide_banner", "-i", str(path),
        "-map", "0:v:0", "-frames:v", "1", "-vf", "showinfo", "-f", "null", "-",
    ]  # fmt: skip
    report = subprocess.run(command, capture_output=True, timeout=60).stderr.decode(errors="replace")
    found = _PTS_TIME.search(report)
    return max(0.0, float(found.group(1))) if found else 0.0


def plan_clip(
    play_id: str | None, start: float, end: float, source_rate: Fraction, out_rate: Fraction, frame_count: int
) -> ClipPlan:
    """Snap a play's start and end to whole frames of the original film (media.frame_index_at)."""
    fps = float(source_rate)
    first = min(frame_index_at(start, fps), max(frame_count - 1, 0))
    stop = min(max(frame_index_at(end, fps), first + 1), max(frame_count, first + 1))  # exclusive
    out_frames = max(1, round(Fraction(stop - first) / source_rate * out_rate))
    start_t = Fraction(first) / source_rate
    return ClipPlan(play_id, first, out_frames, float(start_t), float(start_t + out_frames / out_rate))


def _run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0:
        reason = result.stderr.decode(errors="replace").strip()[-800:]
        raise RuntimeError(f"ffmpeg could not make the reel: {reason}")


def _seconds(frames: int, rate: Fraction) -> str:
    return f"{float(Fraction(frames) / rate):.6f}"


def render_title(png: Path, out: Path, rate: Fraction, frames: int) -> None:
    """The title card: one still picture shown for `frames` frames, with silence."""
    graph = (
        f"[0:v]trim=end_frame={frames},scale=w=iw:h=ih:out_color_matrix=bt709:out_range=tv,"
        f"format=yuv420p,setsar=1[v];[1:a]atrim=duration={_seconds(frames, rate)}[a]"
    )
    _run([
        ffmpeg_exe(), "-nostdin", "-y", "-v", "error",
        "-loop", "1", "-framerate", str(rate), "-i", str(png),
        "-f", "lavfi", "-i", f"anullsrc=r={AUDIO_RATE}:cl=stereo",
        "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
        *VIDEO_SETTINGS, "-r", str(rate), *PART_AUDIO, str(out),
    ])  # fmt: skip


def render_clip(
    source: Path,
    clip: ClipPlan,
    source_rate: Fraction,
    size: tuple[int, int],
    rate: Fraction,
    badge_png: Path | None,
    badge_xy: tuple[int, int] | None,
    has_audio: bool,
    out: Path,
    start: float = 0.0,
) -> None:
    """One clip: exactly clip.out_frames frames from clip.first_frame on, resized, badge on top.

    `start` is when the film's first picture appears in the file (see video_start).
    badge_png=None makes the same frames WITHOUT the badge: the public "original footage" segment
    shown next to each clip on the verify page (Milestone 5).
    """
    # When our first frame appears in the file. Seek to half a frame before it: ffmpeg drops
    # everything before the seek point, so the frame before ours is dropped and ours is kept,
    # however the decimals round.
    frame_time = start + float(Fraction(clip.first_frame) / source_rate)
    seek = max(0.0, frame_time - float(Fraction(1, 2) / source_rate))
    skip_audio = frame_time - seek  # the sound starts with our first frame too
    length = _seconds(clip.out_frames, rate)
    width, height = size
    video = (
        f"[0:v]setpts=PTS-STARTPTS,fps={rate},trim=end_frame={clip.out_frames},"
        f"scale={width}:{height},setsar=1"
    )
    inputs = ["-ss", f"{seek:.6f}", "-i", str(source)]
    if badge_png is not None and badge_xy is not None:
        inputs += ["-i", str(badge_png)]
        video += f"[clip];[clip][1:v]overlay={badge_xy[0]}:{badge_xy[1]}:format=auto,format=yuv420p[v]"
    else:
        video += ",format=yuv420p[v]"
    if has_audio:
        silence = []
        sound = (
            f"[0:a:0]atrim=start={skip_audio:.6f},asetpts=PTS-STARTPTS,aresample={AUDIO_RATE},"
            f"apad=whole_dur={length},atrim=duration={length}[a]"  # exactly as long as the picture
        )
    else:
        silence = ["-f", "lavfi", "-i", f"anullsrc=r={AUDIO_RATE}:cl=stereo"]
        silent_input = inputs.count("-i")  # inputs are numbered from 0: silence comes after the others
        sound = f"[{silent_input}:a]atrim=duration={length}[a]"
    _run([
        ffmpeg_exe(), "-nostdin", "-y", "-v", "error", *inputs, *silence,
        "-filter_complex", f"{video};{sound}", "-map", "[v]", "-map", "[a]",
        *VIDEO_SETTINGS, "-r", str(rate), *PART_AUDIO, "-t", length, str(out),
    ])  # fmt: skip


def concat(parts: list[Path], out: Path) -> None:
    """Glue the parts together: the picture is copied as is, the sound is encoded once to AAC."""
    listing = parts[0].parent / "parts.txt"
    # Plain names of files we made, in the same folder as the list (no user text, no odd characters).
    listing.write_text("".join(f"file '{part.name}'\n" for part in parts))
    _run([
        ffmpeg_exe(), "-nostdin", "-y", "-v", "error", "-f", "concat", "-i", str(listing),
        "-map", "0:v", "-map", "0:a", "-c:v", "copy", *FINAL_AUDIO, "-movflags", "+faststart", str(out),
    ])  # fmt: skip


def part_seconds(path: Path, rate: Fraction) -> float:
    """How long a finished part really is: its frame count (read back from the file) / frame rate."""
    return float(Fraction(probe_video(path)["frame_count"]) / rate)


def render_reel(
    source: Path,
    source_rate: Fraction,
    clips: list[ClipPlan],
    *,
    size: tuple[int, int],
    rate: Fraction,
    title_png: Path,
    badge_png: Path,
    badge_xy: tuple[int, int],
    has_audio: bool,
    folder: Path,
    out: Path,
    progress: Progress | None = None,
    start: float = 0.0,
) -> list[float]:
    """Make the whole reel at `out`. Returns how long each part really is: the title card, then each clip.

    `folder` is a scratch folder for the parts (the caller deletes it). `start` is when the film's
    first picture appears in the file (see video_start).
    """
    total = len(clips) + 2  # title, clips, gluing

    def step(done: int, message: str) -> None:
        if progress:
            progress(done / total, message)

    step(0, "Drawing the title card...")
    title_frames = max(1, round(TITLE_SECONDS * rate))
    parts = [folder / "part-000.mp4"]
    render_title(title_png, parts[0], rate, title_frames)
    for n, clip in enumerate(clips, start=1):
        step(n, f"Cutting clip {n} of {len(clips)}...")
        parts.append(folder / f"part-{n:03d}.mp4")
        render_clip(source, clip, source_rate, size, rate, badge_png, badge_xy, has_audio, parts[-1], start)
    step(total - 1, "Putting the reel together...")
    seconds = [part_seconds(part, rate) for part in parts]
    concat(parts, out)
    for part in parts:
        part.unlink(missing_ok=True)  # the parts are big; don't wait for the folder to be cleaned up
    step(total, "Reel ready.")
    return seconds
