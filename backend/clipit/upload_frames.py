"""Reading an uploaded copy of a reel: when each frame is shown, and its perceptual hash.

The file is decoded ONCE. Every frame (at most 30 a second) is shrunk to 64 x 64 gray squares and
hashed once per badge corner (each signed reel says where its badge is, see fingerprint.py). We also
keep the little picture of frames that look like a reel's title card (title_card.py checks those),
and notice black bars around the picture, for a second try when nothing matched (see find_bars).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .fingerprint import MATCH_THRESHOLD, WORK_SIZE, Mask, mask_box, shrink, small_phash
from .hashing import sha256_file

MAX_SECONDS = 600.0  # 10 minutes: a highlight reel, not a whole game
MAX_PER_SECOND = 30  # a 60 fps copy only needs every 2nd frame
MAX_PIXELS = 4096 * 2304  # bigger than 4K is not a reel someone was sent
BAR_EVERY = 15  # look for black bars in every 15th kept frame (about 2 a second)
BAR_DARK, BAR_FLAT = 40, 6  # a bar row/column is darker than 40 (of 255) and nearly flat (std < 6)...
BAR_SHARE = 0.95  # ...in at least 95% of those frames (a dark title card can't fool it)
MAX_PICTURES = 1800  # keep at most a minute of title-card lookalikes (4 KB each); a reel's card is 3 s

Box = tuple[int, int, int, int]
Bars = tuple[int, int, int, int]  # black bars around the picture in pixels: (top, bottom, left, right)


class UnreadableVideo(ValueError):
    """OpenCV couldn't decode the file as a video."""


class VideoTooLong(ValueError):
    """The file is longer than MAX_SECONDS."""


def box_of(mask: Mask) -> Box:
    """Masks that paint the same squares of the 64 x 64 picture give the same hashes: hash once."""
    return mask_box((WORK_SIZE, WORK_SIZE), mask)


@dataclass
class Upload:
    """What we saw in an uploaded file."""

    times: np.ndarray  # seconds into the file, one per kept frame
    hashes: dict[Box, np.ndarray]  # masked area -> uint64 hash per kept frame
    duration: float
    width: int
    height: int
    sha256: str
    gap: float  # the usual time between two kept frames
    pictures: dict[int, np.ndarray] = field(default_factory=dict)  # frame -> 64 x 64, title-card lookalikes
    bars: Bars = (0, 0, 0, 0)  # black bars seen around the picture (not cut off unless asked)

    def hashes_for(self, mask: Mask) -> np.ndarray:
        return self.hashes[box_of(mask)]


def find_bars(dark_rows: np.ndarray, dark_columns: np.ndarray, samples: int) -> Bars:
    """Black bars from how often each row/column looked like a bar (black and flat) in `samples` frames.

    A copy squeezed into a square or tall (9:16) video gets black bars that hide nothing but move
    everything, so its hashes stop matching. A bar is a run of rows (or columns) from the edge that
    look like a bar in almost every frame. Bars covering most of the picture are just a dark video.
    """
    if samples == 0:
        return (0, 0, 0, 0)

    def run(flags: np.ndarray) -> int:
        """How many rows (or columns) from this edge are a bar. Under 1% is encoder padding: none."""
        bar = flags >= BAR_SHARE * samples
        edge = int(np.argmin(bar)) if not bar.all() else len(bar)
        return edge if edge >= 0.01 * len(flags) else 0

    top, bottom = run(dark_rows), run(dark_rows[::-1])
    left, right = run(dark_columns), run(dark_columns[::-1])
    if top + bottom > 0.7 * len(dark_rows) or left + right > 0.7 * len(dark_columns):
        return (0, 0, 0, 0)
    return (top, bottom, left, right)


def _bar_flags(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which rows and which columns of one gray frame are black and flat."""
    rows = (gray.mean(axis=1) < BAR_DARK) & (gray.std(axis=1) < BAR_FLAT)
    columns = (gray.mean(axis=0) < BAR_DARK) & (gray.std(axis=0) < BAR_FLAT)
    return rows, columns


def hash_upload(
    path: Path | str,
    masks: list[Mask],
    sha256: str | None = None,
    titles: Sequence[tuple[Mask, int]] = (),
    crop: Bars | None = None,
) -> Upload:
    """Decode the file once and hash every frame (at most 30 a second) for each mask.

    titles: (mask, title card phash) of the signed reels; frames within MATCH_THRESHOLD of one keep
    their little picture. crop: bars to cut off every frame first. Pass sha256 if you know it.
    Raises UnreadableVideo or VideoTooLong.
    """
    boxes = {box_of(mask): mask for mask in masks}
    looks = [(box_of(mask), phash) for mask, phash in titles]
    rows: dict[Box, list[int]] = {box: [] for box in boxes}
    times: list[float] = []
    pictures: dict[int, np.ndarray] = {}
    dark_rows = dark_columns = None
    samples = width = height = 0
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise UnreadableVideo("OpenCV could not open the file.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if fps > 0 and cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps > MAX_SECONDS + 1:
            raise VideoTooLong()
        previous = -1.0
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not math.isfinite(t) or t <= previous:  # a file with broken times: count frames instead
                t = previous + 1.0 / (fps if fps > 0 else MAX_PER_SECOND)
            previous = t
            if t > MAX_SECONDS + 1:  # the file's header lied about its length
                raise VideoTooLong()
            if times and t < times[-1] + 1.0 / MAX_PER_SECOND - 0.002:
                continue  # more than 30 frames a second: skip this one without decoding its colors
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            if not times:
                height, width = frame.shape[:2]
                if width * height > MAX_PIXELS:
                    raise UnreadableVideo("The picture is bigger than 4K.")
            if crop is not None:
                top, bottom, left, right = crop
                frame = frame[top : frame.shape[0] - bottom, left : frame.shape[1] - right]
            elif len(times) % BAR_EVERY == 0:  # watch for black bars, on a half-size copy (faster)
                half = cv2.resize(
                    frame, (frame.shape[1] // 2, frame.shape[0] // 2), interpolation=cv2.INTER_AREA
                )
                flags = _bar_flags(cv2.cvtColor(half, cv2.COLOR_BGR2GRAY))
                dark_rows = flags[0].astype(int) if dark_rows is None else dark_rows + flags[0]
                dark_columns = flags[1].astype(int) if dark_columns is None else dark_columns + flags[1]
                samples += 1
            small = shrink(frame)  # once per frame; each mask only repaints a corner of a copy of it
            hashed = {box: small_phash(small, mask) for box, mask in boxes.items()}
            for box, value in hashed.items():
                rows[box].append(value)
            like_a_card = any((hashed[box] ^ phash).bit_count() <= MATCH_THRESHOLD for box, phash in looks)
            if like_a_card and len(pictures) < MAX_PICTURES:
                pictures[len(times)] = small
            times.append(t)
    finally:
        cap.release()
    if not times:
        raise UnreadableVideo("No frames could be decoded.")
    stamps = np.array(times)
    gap = float(np.median(np.diff(stamps))) if len(stamps) > 1 else 1.0 / MAX_PER_SECOND
    bars: Bars = (0, 0, 0, 0)
    if dark_rows is not None and dark_columns is not None:
        top, bottom, left, right = find_bars(dark_rows, dark_columns, samples)
        bars = (2 * top, 2 * bottom, 2 * left, 2 * right)  # found on half-size frames
    return Upload(
        times=stamps,
        hashes={box: np.array(values, dtype=np.uint64) for box, values in rows.items()},
        duration=float(stamps[-1] + gap),
        width=width,
        height=height,
        sha256=sha256 or sha256_file(path),
        gap=gap,
        pictures=pictures,
        bars=bars,
    )
