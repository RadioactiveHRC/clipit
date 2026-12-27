"""Make the blurred copies that a public verify page shows (blur_plan.py decides what stays sharp).

For a reel with "blur_others" we save these next to the normal files:
    reels/<id>/blurred-source-<n>.mp4  clip n's stretch of the film: soft, except the athlete
    reels/<id>/blurred-reel.mp4        the finished reel, with its clips softened the same way
    reels/<id>/blurred-thumb.jpg       a still from it

The signed manifest and "Check a reel" don't use these: they stay with the unblurred film.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from . import media, overlays
from .blur_plan import MIN_SOFT_DOTS, SOFT_ROWS, FramePlan, Look, head_of, make_looks, plan_frame, shown_times
from .fingerprint import WORK_SIZE, shrink
from .geometry import Box
from .reel_files import public_name
from .reel_render import VIDEO_SETTINGS, Progress
from .reels_api import reel_key
from .scratch import scratch_dir
from .storage import Storage
from .track_api import cached_detections

OVAL = 0.55  # the sharp oval reaches this far from the middle of the athlete's box (0.5 = just to its sides)
SMEAR_AT = 4  # smear a copy with 4x as many dots as the soft picture will have
BROAD_SHAPES = 8  # a fingerprint compares the 8 x 8 broadest light and dark patterns of a picture


# --- One frame ---


def draw_soft(frame: np.ndarray, plan: FramePlan) -> np.ndarray:
    """The frame with everything soft except the athlete."""
    height, width = frame.shape[:2]
    dots = _to_dots(frame, SOFT_ROWS)
    if plan.close:
        dots = _soften_more(dots, _to_dots(frame, plan.close_rows), plan.close)
    dots = _keep_broad_shapes(dots, frame)
    picture = cv2.resize(dots, (width, height), interpolation=cv2.INTER_LINEAR)
    if plan.you:
        cv2.copyTo(frame, _sharp_area(plan, width, height), picture)
    return picture


def _to_dots(frame: np.ndarray, rows: int) -> np.ndarray:
    """A tiny copy of the frame: only `rows` rows of dots. Stretched back to full size, it looks soft.

    Smear, THEN shrink. Only shrinking looks just as soft, but each frame of a moving camera keeps a
    different bit of fine detail, and 70 frames together made jersey numbers readable again. (Smearing a
    copy that is already smaller gives the same picture and is much faster.)

    The dots are square, unless a tall phone film would get too few side by side (see MIN_SOFT_DOTS).
    """
    height, width = frame.shape[:2]
    rows = min(max(rows, MIN_SOFT_DOTS), height)
    columns = min(max(round(width * rows / height), MIN_SOFT_DOTS), width)
    small = cv2.resize(frame, (columns * SMEAR_AT, rows * SMEAR_AT), interpolation=cv2.INTER_AREA)
    smeared = cv2.GaussianBlur(small, (0, 0), SMEAR_AT)  # by one dot
    return cv2.resize(smeared, (columns, rows), interpolation=cv2.INTER_AREA)


def _soften_more(dots: np.ndarray, fewer_dots: np.ndarray, areas: list[Box]) -> np.ndarray:
    """Use the softer picture in these areas. It fades in over a few dots, so you see no edge."""
    rows, columns = dots.shape[:2]
    share = np.zeros((rows, columns), np.float32)  # how much of the softer picture each dot gets
    for area in areas:
        cv2.rectangle(share, *_corners(area, columns, rows), 1, -1)
    share = cv2.GaussianBlur(share, (0, 0), 1)[:, :, None]
    softer = cv2.resize(fewer_dots, (columns, rows), interpolation=cv2.INTER_LINEAR)
    return np.rint(softer * share + dots * (1 - share)).astype(np.uint8)


def _keep_broad_shapes(dots: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """Give the soft picture back the few patterns that "Check a reel" compares (see fingerprint.py).

    The blur makes them a bit weaker too. That alone changed a few bits of the fingerprint, and with the
    compression of a chat app on top, honest copies of a tall phone film came out "altered". The patterns
    are so broad (at most 3.5 waves across the whole picture) that they can't show a face or a number.
    """
    stretched = cv2.resize(dots, (4 * WORK_SIZE, 4 * WORK_SIZE), interpolation=cv2.INTER_LINEAR)
    lost = cv2.dct(shrink(frame).astype(np.float32) - shrink(stretched))  # a sum of patterns, broadest first
    lost[BROAD_SHAPES:] = 0
    lost[:, BROAD_SHAPES:] = 0
    back = cv2.resize(cv2.idct(lost), (dots.shape[1], dots.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(np.rint(dots + back[:, :, None]), 0, 255).astype(np.uint8)


def _corners(box: Box, width: int, height: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """A box's top left and bottom right corner in pixels, inside the picture."""
    x1, x2 = (min(max(round(x * width), 0), width) for x in (box[0], box[2]))
    y1, y2 = (min(max(round(y * height), 0), height) for y in (box[1], box[3]))
    return (x1, y1), (x2, y2)


def _sharp_area(plan: FramePlan, width: int, height: int) -> np.ndarray:
    """A black picture with white where the athlete stays sharp."""
    x1, y1, x2, y2 = plan.you
    oval = np.zeros((height, width), np.uint8)
    middle = (round((x1 + x2) / 2 * width), round((y1 + y2) / 2 * height))
    reach = (round(OVAL * (x2 - x1) * width), round(OVAL * (y2 - y1) * height))
    cv2.ellipse(oval, middle, reach, 0, 0, 360, 255, -1)
    sharp = oval.copy()
    for head in plan.heads:
        cv2.rectangle(sharp, *_corners(head, width, height), 0, -1)
    # Two heads can overlap (a defender right behind you). Then yours wins, or you would have no face.
    (x1, y1), (x2, y2) = _corners(head_of(plan.you), width, height)
    sharp[y1:y2, x1:x2] = oval[y1:y2, x1:x2]
    return sharp


def _stamp(frame: np.ndarray, badge: np.ndarray, x: int, y: int) -> None:
    """Draw the badge (blue, green, red, how solid) onto the frame: softening the reel smeared it too."""
    height, width = badge.shape[:2]
    corner = frame[y : y + height, x : x + width]
    solid = badge[:, :, 3:] / 255
    corner[:] = np.rint(badge[:, :, :3] * solid + corner * (1 - solid))


# --- One video ---


def _blur_video(
    source: Path,
    plans: list[FramePlan | None],
    rate: Fraction,
    out: Path,
    each_frame: Callable[[], None],
    badge: tuple[np.ndarray, int, int] | None = None,
) -> None:
    """Copy a video: frame k drawn the way plans[k] says (None = leave it alone), the sound as it is."""
    cap = cv2.VideoCapture(str(source))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    command = [
        media.ffmpeg_exe(), "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(rate), "-i", "-",
        "-i", str(source), "-map", "0:v", "-map", "1:a",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", *VIDEO_SETTINGS,
        "-c:a", "copy", "-movflags", "+faststart", str(out),
    ]  # fmt: skip
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for plan in plans:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("The video has fewer frames than planned.")
            if plan is not None:
                frame = draw_soft(frame, plan)
                if badge is not None:
                    _stamp(frame, *badge)
            process.stdin.write(frame.tobytes())
            each_frame()
        if cap.grab():  # then the plans may be for other frames: don't guess, don't publish it
            raise ValueError("The video has more frames than planned.")
    except BrokenPipeError:
        pass  # ffmpeg stopped early; its own error message is reported below
    except BaseException:
        process.kill()  # don't leave ffmpeg running, waiting for frames that will never come
        process.wait()
        raise
    finally:
        cap.release()
    _, errors = process.communicate()  # closes ffmpeg's input and waits for it to finish
    if process.returncode != 0:
        raise RuntimeError(
            f"ffmpeg could not blur the video: {errors.decode(errors='replace').strip()[-800:]}"
        )


# --- One reel ---


def _clip_plans(film: Path, reel: dict, clip: dict, looks: list[Look], times: list[float]) -> list[FramePlan]:
    """How to draw every frame of one clip."""
    half_a_picture = 0.5 / float(Fraction(reel["source_rate"]))  # (where render_clip starts cutting, too)
    seconds = float(clip["out_frames"] / Fraction(reel["rate"]))
    pictures = media.picture_times(film, clip["source_start"] - half_a_picture, seconds)
    shown = shown_times(pictures, clip["out_frames"], Fraction(reel["rate"]))
    return [plan_frame(looks, times, t) for t in shown]


def make_blurred_copies(store: Storage, reel: dict, film: Path, progress: Progress) -> list[float]:
    """Save the blurred files. Returns the share of each clip in which the athlete is sharp."""
    reel_id, rate = reel["reel_id"], Fraction(reel["rate"])
    track = store.read_json(reel_key(reel_id, "track.json"))  # the reel's own copy: see create_reel
    # From memory if possible: the detections of a full game fill a gigabyte, so don't load them twice.
    facts, frames, _ = cached_detections(store, reel["video_id"])
    looks = make_looks(facts, frames, track["points"])
    times = [look.t for look in looks]
    clips = [_clip_plans(film, reel, clip, looks, times) for clip in reel["plan"]]
    title = [None] * round(reel["title_card_seconds"] * rate)
    whole_reel = [*title, *(plan for clip in clips for plan in clip)]
    total, drawn = len(whole_reel) + sum(len(clip) for clip in clips), 0

    def each_frame() -> None:
        nonlocal drawn
        drawn += 1
        if drawn % 30 == 0 or drawn == total:
            progress(drawn / total, "Blurring everyone else for the public page...")

    with scratch_dir(store, "clipit-blur-") as folder:

        def blur(name: str, plans: list[FramePlan | None], badge=None) -> Path:
            out = folder / name
            _blur_video(store.local_path(reel_key(reel_id, name)), plans, rate, out, each_frame, badge)
            with out.open("rb") as src, store.open_write(reel_key(reel_id, public_name(reel, name))) as dst:
                shutil.copyfileobj(src, dst)
            return out

        for index, plans in enumerate(clips):
            blur(f"source-{index}.mp4", plans).unlink()
        badge = overlays.badge((reel["width"], reel["height"]), reel["short_url"])
        pixels = cv2.cvtColor(np.array(badge), cv2.COLOR_RGBA2BGRA)
        out = blur("reel.mp4", whole_reel, (pixels, reel["badge"]["x"], reel["badge"]["y"]))
        middle = (reel["clips"][0]["reel_start"] + reel["clips"][0]["reel_end"]) / 2
        with store.open_write(reel_key(reel_id, public_name(reel, "thumb.jpg"))) as f:
            f.write(media.encode_jpeg(media.read_frame_at(out, middle), quality=85))
    return [round(sum(plan.you is not None for plan in clip) / len(clip), 3) for clip in clips]
