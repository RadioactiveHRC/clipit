"""Render a "debug video": the game film with the followed athlete boxed, so you can SEE the tracking.

Green "YOU" box: the tracker is following you. Orange: we just found you again by jersey color.
Thin gray boxes: everyone else YOLO saw. A small clock in the corner shows the game time.

The video is 640 px wide at the sampled frame rate (about 10 fps), saved as H.264 with the
"faststart" flag so a browser can start playing it before it has fully downloaded.
"""

from __future__ import annotations

import logging
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from .detection_pass import ProgressFn
from .errors import FriendlyError
from .media import ffmpeg_exe

logger = logging.getLogger(__name__)

DEBUG_WIDTH = 640
YOU_COLOR = (60, 220, 60)  # green (OpenCV colors are Blue, Green, Red)
REACQUIRED_COLOR = (0, 140, 255)  # orange
OTHER_COLOR = (160, 160, 160)  # gray
LOST_COLOR = (60, 60, 255)  # red
FONT = cv2.FONT_HERSHEY_SIMPLEX


def output_size(width: int, height: int) -> tuple[int, int]:
    """640 px wide (never wider than the original), both sides even: H.264 needs even sizes."""
    out_w = min(DEBUG_WIDTH, width) // 2 * 2
    out_h = max(2, round(height * out_w / width) // 2 * 2)
    return out_w, out_h


def format_time(t: float) -> str:
    """75.3 -> "1:15.3"."""
    minutes, seconds = divmod(max(t, 0.0), 60)
    return f"{int(minutes)}:{seconds:04.1f}"


def _label(image: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int], scale: float) -> None:
    """Text with a dark outline, readable on grass, crowd or court."""
    cv2.putText(image, text, (x, y), FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), FONT, scale, color, 1, cv2.LINE_AA)


def draw_overlay(image: np.ndarray, scale: float, frame: dict, point: dict) -> None:
    """Draw one sampled frame's boxes onto `image` (already resized; `scale` = new width / old width)."""

    def corners(box):
        x1, y1, x2, y2 = (int(round(v * scale)) for v in box)
        return (x1, y1), (x2, y2)

    for person in frame["people"]:
        cv2.rectangle(image, *corners(person["box"]), OTHER_COLOR, 1)
    if point["box"] is not None:
        color = REACQUIRED_COLOR if point["source"] == "reacquired" else YOU_COLOR
        top_left, bottom_right = corners(point["box"])
        cv2.rectangle(image, top_left, bottom_right, color, 3)
        (text_w, text_h), _ = cv2.getTextSize("YOU", FONT, 0.5, 1)
        label_y = max(top_left[1] - 4, text_h + 4)  # keep the tag on screen at the top edge
        tag_x = top_left[0]
        cv2.rectangle(image, (tag_x - 1, label_y - text_h - 4), (tag_x + text_w + 5, label_y + 3), color, -1)
        cv2.putText(image, "YOU", (tag_x + 2, label_y), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    height = image.shape[0]
    _label(image, format_time(frame["t"]), 8, height - 10, (255, 255, 255), 0.5)
    if point["box"] is None:
        _label(image, "LOST", 80, height - 10, LOST_COLOR, 0.5)


def render_debug_video(
    video_path: Path | str,
    detections: dict,
    track: dict,
    out_path: Path | str,
    progress: ProgressFn | None = None,
) -> int:
    """Write the debug video to out_path. Returns how many frames it has."""
    frames, points, step = detections["frames"], track["points"], detections["frame_step"]
    width, height = detections["width"], detections["height"]
    out_w, out_h = output_size(width, height)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FriendlyError("We couldn't open this film. The file may be damaged.")
    # ffmpeg wants the exact rate as a fraction: 29.97 fps is really 30000/1001, so every 3rd frame
    # of it is 10000/1001 fps.
    rate = Fraction(cap.get(cv2.CAP_PROP_FPS)).limit_denominator(1001) / step
    command = [
        ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", str(rate), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
    ]  # fmt: skip
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    total = min(len(frames), len(points))
    written = index = 0
    try:
        # Walk the video in order, exactly like the detection pass did, so sampled frame k is
        # video frame k * step and lines up with frames[k] and points[k].
        while written < total:
            if index % step:
                if not cap.grab():
                    break
            else:
                ok, image = cap.read()
                if not ok:
                    break
                image = cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_AREA)
                draw_overlay(image, out_w / width, frames[written], points[written])
                process.stdin.write(image.tobytes())
                written += 1
                if progress:
                    progress(written / total, f"Drawing frame {written} of {total}")
            index += 1
    except BrokenPipeError:
        pass  # ffmpeg stopped early; its own error message is reported below
    except BaseException:
        process.kill()  # don't leave ffmpeg running, waiting for frames that will never come
        process.wait()
        raise
    finally:
        cap.release()
    _, errors = process.communicate()  # closes ffmpeg's input and waits for it to finish
    if process.returncode != 0 or written == 0:
        reason = errors.decode(errors="replace").strip()
        logger.error("ffmpeg could not make the debug video: %s", reason)  # names server files: log only
        raise FriendlyError("We couldn't draw the debug video. Please try again.")
    return written
