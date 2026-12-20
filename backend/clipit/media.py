"""Small video helpers: OpenCV for reading frames, ffmpeg for cutting clips (later milestones)."""

import math
import shutil
from pathlib import Path

import cv2
import numpy as np


def ffmpeg_exe() -> str:
    """Path to an ffmpeg program: the system one if installed, else the copy bundled with imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg  # imported here because it is only needed when there is no system ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_video(path: Path | str) -> dict:
    """Read a video's basic facts: duration (s), fps, width, height, frame_count.

    Raises ValueError with a plain-English reason if OpenCV cannot play the file.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("OpenCV could not open the file as a video.")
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


def frame_index_at(t: float, fps: float) -> int:
    """Which frame is on screen at `t` seconds.

    Frame i is shown from i/fps until (i+1)/fps, so we round DOWN. (OpenCV's own seek-by-time rounds
    to the NEAREST frame, so at 29.97 fps it would often hand back the next frame instead.) The tiny
    1e-6 stops a value like 2.0 * 10 = 19.9999999 from rounding down one frame too far.
    """
    return max(0, math.floor(t * fps + 1e-6))


def _seek_and_read(path: Path | str, t: float, by_frame_number: bool) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS)
        if by_frame_number and fps > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index_at(t, fps))
        else:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def read_frame_at(path: Path | str, t: float) -> np.ndarray:
    """The frame shown at `t` seconds, as a BGR image (OpenCV's color order). Raises ValueError."""
    frame = _seek_and_read(path, t, by_frame_number=True)
    if frame is None:
        # Backup for files that don't count their frames well: seek by time instead. This can
        # land one frame late (see frame_index_at), but a nearby frame beats no frame at all.
        frame = _seek_and_read(path, t, by_frame_number=False)
    if frame is None:
        raise ValueError(f"Could not read a frame at {t:.2f} s.")
    return frame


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
