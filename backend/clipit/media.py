"""Small video helpers: OpenCV for reading frames, ffmpeg for cutting clips (later milestones)."""

import math
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

NEAR_THE_END = 0.95  # where we look to see whether a film is all there
ROUNDING_SECONDS = 0.0001  # times are saved with 4 decimals, so `t` can be a hair before the frame it means


def ffmpeg_exe() -> str:
    """Path to an ffmpeg program: the system one if installed, else the copy bundled with imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg  # imported here because it is only needed when there is no system ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def file_report(path: Path | str) -> str:
    """What ffmpeg says about a file when it's given nothing to do: its length, and what is in it."""
    command = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(path)]
    return subprocess.run(command, capture_output=True, timeout=60).stderr.decode(errors="replace")


def probe_video(path: Path | str) -> dict:
    """Read a video's basic facts: duration (s), fps, width, height, frame_count.

    Raises ValueError with a plain-English reason if OpenCV cannot play the file.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("It may be damaged, incomplete, or not a video.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        raise ValueError("The video has no frames we can decode.")
    if fps <= 0 or frame_count <= 0:
        raise ValueError("The video does not say how long it is or how many frames per second it has.")
    # Take the size from a decoded frame: it already includes phone rotation, matching what the
    # browser shows, so box coordinates line up on screen.
    height, width = frame.shape[:2]
    return {
        "duration": round(frame_count / fps, 3),
        "fps": round(fps, 3),
        "width": int(width),
        "height": int(height),
        "frame_count": frame_count,
    }


def stops_early(path: Path | str) -> float | None:
    """The second where a film that was cut off stops, or None if its end is there.

    After a download that stopped halfway, the start of the file still claims the full length. We jump close
    to the end: a whole film goes on from there, but in a cut one we land on the last picture there is.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        frame_count, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_count * NEAR_THE_END))
        landed = last = None
        while cap.grab():
            last = frame_time(cap)
            landed = last if landed is None else landed
            if last > landed + 1:
                return None  # it goes on for another second
    finally:
        cap.release()
    # No picture at all means we can't tell. And close to the real end, no film goes on for a second.
    return last if last is not None and frame_count / fps - last > 1 else None


def frame_index_at(t: float, fps: float) -> int:
    """Which frame is on screen at `t` seconds.

    Frame i is shown from i/fps until (i+1)/fps, so we round DOWN. (OpenCV's own seek-by-time rounds
    to the NEAREST frame, so at 29.97 fps it would often hand back the next frame instead.) The tiny
    1e-6 stops a value like 2.0 * 10 = 19.9999999 from rounding down one frame too far.
    """
    return max(0, math.floor(t * fps + 1e-6))


def frame_time(cap: cv2.VideoCapture) -> float:
    """When the frame `cap` read last was taken, in seconds after the film's first picture.

    This is the timestamp stored with the frame. Don't use "frame number / frames per second" instead:
    phones record fewer frames when it gets dark, and on such a film that can be seconds off.
    """
    return cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0


def _read_until(cap: cv2.VideoCapture, start: float, t: float) -> np.ndarray | None:
    """Read forward from about `start` seconds and return the last frame taken at or before `t`."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index_at(start, cap.get(cv2.CAP_PROP_FPS)))
    shown = None
    while True:
        ok, frame = cap.read()
        if not ok or frame_time(cap) > t + ROUNDING_SECONDS:
            return shown  # None if we already started too late
        shown = frame


def read_frame_at(path: Path | str, t: float) -> np.ndarray:
    """The frame on screen at `t` seconds, as a BGR image (OpenCV's color order). Raises ValueError.

    OpenCV can only jump to a frame NUMBER, which lands early or late when a film's frames aren't evenly
    spaced. So we jump to a bit before `t` and read forward, watching the timestamps. If the jump landed
    too late, we try again from further back.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        for seconds_before in (0.5, 2, 8, 30, t):  # (the last one is the start of the film)
            frame = _read_until(cap, max(0.0, t - seconds_before), t)
            if frame is not None:
                return frame
    finally:
        cap.release()
    raise ValueError(f"Could not read a frame at {t:.2f} s.")


def picture_times(path: Path | str, start: float, seconds: float) -> list[float]:
    """When each of the film's pictures was taken: from the first one at or after `start`, for `seconds`.

    Like read_frame_at, it jumps to a bit before `start` and reads forward. Raises ValueError.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        for seconds_before in (0.5, 2, 8, 30, start):
            first = frame_index_at(start - seconds_before, cap.get(cv2.CAP_PROP_FPS))
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            started_early, times = first == 0, []
            while cap.grab():
                t = frame_time(cap)
                if t < start:
                    started_early = True
                elif times and t > times[0] + seconds:
                    break
                else:
                    times.append(t)
            if started_early and times:
                return times
    finally:
        cap.release()
    raise ValueError(f"Could not read the pictures after {start:.2f} s.")


def encode_jpeg(frame: np.ndarray, quality: int = 90) -> bytes:
    """Compress a BGR frame into JPEG bytes."""
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not encode the frame as a JPEG.")
    return buffer.tobytes()


def save_jpeg(frame: np.ndarray, path: Path | str, quality: int = 90) -> Path:
    """Save a BGR frame as a JPEG file (creating its folder if needed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_jpeg(frame, quality))
    return path
