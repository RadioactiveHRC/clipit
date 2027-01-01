"""Reading an uploaded copy of a reel: when each frame is shown, and its perceptual hash.

The file is decoded ONCE, and EVERY frame is looked at. (Skipping some would be faster for a 60 frames
a second copy, but then a fake scoreboard drawn on just the skipped frames would never be noticed.)
Each frame is shrunk to 64 x 64 gray squares and hashed once per badge corner (each signed reel says
where its badge is, see fingerprint.py). We also keep a small picture of the frames that look like a
reel's title card (title_card.py checks those), mark blank frames, and notice black bars around the
picture, for a second try when nothing matched (see find_bars).

The checker has to see what a person sees. So blank frames are blank in color too, we know how long the
last picture stays on screen, and a file with two videos in it is refused (a player may show the other one).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .fingerprint import MATCH_THRESHOLD, WORK_SIZE, Mask, mask_box, shrink, small_phash
from .hashing import sha256_file
from .media import file_report
from .moments import tiny_picture
from .title_card import seen_picture

MAX_SECONDS = 600.0  # 10 minutes: a highlight reel, not a whole game
MAX_FRAMES = 40_000  # 10 minutes at 60 frames a second, and a bit: keeps one check under a minute or so
MAX_PIXELS = 4096 * 2304  # bigger than 4K is not a reel someone was sent
USUAL_FPS = 30  # only used when a file doesn't say how fast it plays
BAR_EVERY = 15  # look for black bars in every 15th frame (about 2 a second)
BAR_DARK, BAR_FLAT = 40, 6  # a bar row/column is darker than 40 (of 255) and nearly flat (std < 6)...
BAR_SHARE = 0.95  # ...in at least 95% of those frames (a dark title card can't fool it)
BLANK_RANGE = 12  # a picture whose brightest and darkest squares are this close shows nothing at all
# Lines like "  Duration: 00:00:21.03, start: 0.0" and "  Stream #0:0(und): Video: h264" in ffmpeg's report.
LENGTH = re.compile(r"^\s*Duration: (\d+):(\d+):(\d+\.\d+)", re.MULTILINE)
# (An "attached pic" is a cover picture, like on a song. Players don't play it.)
VIDEO_INSIDE = re.compile(r"^\s*Stream #\d+:\d+.*: Video:(?!.*\(attached pic\))", re.MULTILINE)
MAX_PICTURES = 300  # keep at most this many different pictures of title cards (64 KB each, slow to compare)
SAME_PICTURE = 8  # a picture less than this (of 255) off the last one is the same still: keep it only once

Box = tuple[int, int, int, int]
Bars = tuple[int, int, int, int]  # black bars around the picture in pixels: (top, bottom, left, right)
NO_BARS: Bars = (0, 0, 0, 0)


class UnreadableVideo(ValueError):
    """OpenCV couldn't decode the file as a video."""


class SeveralVideos(ValueError):
    """There is more than one video in the file, and we can't know which one a player shows."""


class VideoTooLong(ValueError):
    """The file is longer than MAX_SECONDS, or has more than MAX_FRAMES frames."""


def box_of(mask: Mask) -> Box:
    """Masks that paint the same squares of the 64 x 64 picture give the same hashes: hash once."""
    return mask_box((WORK_SIZE, WORK_SIZE), mask)


@dataclass
class Upload:
    """What we saw in an uploaded file."""

    times: np.ndarray  # seconds into the file, one per frame
    hashes: dict[Box, np.ndarray]  # masked area -> uint64 hash per frame
    duration: float
    width: int
    height: int
    sha256: str
    gap: float  # the usual time between two frames
    pictures: dict[int, np.ndarray] = field(default_factory=dict)  # frame -> seen_picture (title cards only)
    bars: Bars = NO_BARS  # black bars seen around the picture (not cut off unless asked)
    blank: np.ndarray | None = None  # per frame: is it one flat color (black, usually)?
    held: float = 0.0  # how much longer than `gap` the last picture stays (until the sound ends, say)
    tiny: np.ndarray | None = None  # per frame: 16 x 16 gray squares (moments.py)

    def hashes_for(self, mask: Mask) -> np.ndarray:
        return self.hashes[box_of(mask)]


# --- Black bars ---


def find_bars(dark_rows: np.ndarray, dark_columns: np.ndarray, samples: int) -> Bars:
    """Black bars from how often each row/column looked like a bar (black and flat) in `samples` frames.

    A copy squeezed into a square or tall (9:16) video gets black bars that hide nothing but move
    everything, so its hashes stop matching. A bar is a run of rows (or columns) from the edge that
    look like a bar in almost every frame. Bars covering most of the picture are just a dark video.
    """
    if samples == 0:
        return NO_BARS

    def run(flags: np.ndarray) -> int:
        """How many rows (or columns) from this edge are a bar. Under 1% is encoder padding: none."""
        bar = flags >= BAR_SHARE * samples
        edge = int(np.argmin(bar)) if not bar.all() else len(bar)
        return edge if edge >= 0.01 * len(flags) else 0

    top, bottom = run(dark_rows), run(dark_rows[::-1])
    left, right = run(dark_columns), run(dark_columns[::-1])
    if top + bottom > 0.7 * len(dark_rows) or left + right > 0.7 * len(dark_columns):
        return NO_BARS
    return (top, bottom, left, right)


class BarWatcher:
    """Counts how often each row and column looks like a black bar, on half-size frames (faster)."""

    def __init__(self) -> None:
        self.samples = 0
        self.rows = self.columns = np.zeros(0, dtype=int)

    def look(self, frame: np.ndarray) -> None:
        half = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)
        dark_rows = (gray.mean(axis=1) < BAR_DARK) & (gray.std(axis=1) < BAR_FLAT)
        dark_columns = (gray.mean(axis=0) < BAR_DARK) & (gray.std(axis=0) < BAR_FLAT)
        first = self.samples == 0
        self.rows = dark_rows.astype(int) if first else self.rows + dark_rows
        self.columns = dark_columns.astype(int) if first else self.columns + dark_columns
        self.samples += 1

    def bars(self) -> Bars:
        top, bottom, left, right = find_bars(self.rows, self.columns, self.samples)
        return (2 * top, 2 * bottom, 2 * left, 2 * right)


# --- What a person sees ---


def length_of(path: Path | str) -> float:
    """How long a player plays this file, in seconds (0 if it doesn't say). Raises SeveralVideos."""
    report = file_report(path)
    if len(VIDEO_INSIDE.findall(report)) > 1:
        raise SeveralVideos()
    length = LENGTH.search(report)
    if length is None:
        return 0.0
    hours, minutes, seconds = length.groups()
    return min(int(hours) * 3600 + int(minutes) * 60 + float(seconds), MAX_SECONDS)


def is_blank(frame: np.ndarray, small: np.ndarray) -> bool:
    """Is this frame one flat color? small: the frame as gray squares (see shrink).

    Gray alone isn't enough: bright blue words on a dark blue card are exactly as bright as the card. So a
    frame that is flat in gray must be flat in blue, green and red too.
    """
    if int(small.max()) - int(small.min()) > BLANK_RANGE:
        return False
    colors = cv2.resize(frame, (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_AREA).astype(int)
    return bool(np.ptp(colors, axis=(0, 1)).max() <= BLANK_RANGE)


# --- Decoding ---


def frames_of(path: Path | str) -> Iterator[tuple[float, np.ndarray]]:
    """(seconds into the file, picture) of every frame. Raises UnreadableVideo or VideoTooLong."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise UnreadableVideo("OpenCV could not open the file.")
        fps, frames = cap.get(cv2.CAP_PROP_FPS) or 0.0, cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if frames > MAX_FRAMES or (fps > 0 and frames / fps > MAX_SECONDS + 1):
            raise VideoTooLong()
        previous, count = -1.0, 0
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not math.isfinite(t) or t <= previous:  # a file with broken times: count frames instead
                t = previous + 1.0 / (fps if fps > 0 else USUAL_FPS)
            previous, count = t, count + 1
            if t > MAX_SECONDS + 1 or count > MAX_FRAMES:  # the file's header lied about its length
                raise VideoTooLong()
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            if frame.shape[0] * frame.shape[1] > MAX_PIXELS:
                raise UnreadableVideo("The picture is bigger than 4K.")
            yield t, frame
    finally:
        cap.release()


def hash_upload(
    path: Path | str,
    masks: list[Mask],
    sha256: str | None = None,
    titles: Sequence[tuple[Mask, int]] = (),
    crop: Bars | None = None,
) -> Upload:
    """Decode the file once and hash every frame for each mask.

    titles: (mask, title card phash) of the signed reels; frames within MATCH_THRESHOLD of one keep
    a small picture (the same one as the frame before, if nothing changed). crop: bars to cut off every
    frame first. Pass sha256 if you know it.
    Raises UnreadableVideo, VideoTooLong or SeveralVideos.
    """
    length = length_of(path)
    boxes = {box_of(mask): mask for mask in masks}
    looks = [(box_of(mask), phash) for mask, phash in titles]
    rows: dict[Box, list[int]] = {box: [] for box in boxes}
    times: list[float] = []
    blank: list[bool] = []
    tiny: list[np.ndarray] = []
    pictures: dict[int, np.ndarray] = {}
    kept: list[np.ndarray] = []  # the different ones among them
    watcher = BarWatcher()
    width = height = 0
    for t, frame in frames_of(path):
        if not times:
            height, width = frame.shape[:2]
        if crop is not None:
            top, bottom, left, right = crop
            frame = frame[top : frame.shape[0] - bottom, left : frame.shape[1] - right]
        elif len(times) % BAR_EVERY == 0:
            watcher.look(frame)
        small = shrink(frame)  # once per frame; each mask only repaints a corner of a copy of it
        hashed = {box: small_phash(small, mask) for box, mask in boxes.items()}
        for box, value in hashed.items():
            rows[box].append(value)
        like_a_card = any((hashed[box] ^ phash).bit_count() <= MATCH_THRESHOLD for box, phash in looks)
        if like_a_card:
            seen = seen_picture(frame)
            if not kept or cv2.absdiff(seen, kept[-1]).max() >= SAME_PICTURE:
                kept.append(seen)
            if len(kept) <= MAX_PICTURES:  # (a frame without a picture counts as "can't tell")
                pictures[len(times)] = kept[-1]
        blank.append(is_blank(frame, small))
        tiny.append(tiny_picture(small))
        times.append(t)
    if not times:
        raise UnreadableVideo("No frames could be decoded.")
    stamps = np.array(times)
    gap = float(np.median(np.diff(stamps))) if len(stamps) > 1 else 1.0 / USUAL_FPS
    return Upload(
        times=stamps,
        hashes={box: np.array(values, dtype=np.uint64) for box, values in rows.items()},
        duration=float(stamps[-1] + gap),
        width=width,
        height=height,
        sha256=sha256 or sha256_file(path),
        gap=gap,
        held=max(0.0, length - float(stamps[-1] + gap)),
        pictures=pictures,
        bars=watcher.bars(),
        blank=np.array(blank),
        tiny=np.stack(tiny),
    )
