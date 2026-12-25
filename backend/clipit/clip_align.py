"""Finding one signed clip in an uploaded file, frame by frame (the math behind reel_check.py).

Both videos are first put on ONE clock: the reel's own frame rate. Step i of the file is the file's
frame on screen i / fps seconds in, so a 25 fps copy of a 30 fps reel just repeats a frame now and
then. "Clip 2 starts 1.5 s later in this file than in the reel" is then a shift of 45 steps.

For every possible shift we compare EVERY frame of the clip (the manifest stores a hash of each one)
with the file's frame at that step. Each frame scores MATCH_THRESHOLD minus its distance in bits,
kept between -8 and +8: the very same picture earns 8, a frame right at the threshold 0, a different
picture -8. The shift with the most points wins. Points (not just "how many frames pass") matter on
real game film: a fixed camera makes moments a second apart look alike, so a wrong shift can pass
many frames by a whisker (4 to 8 bits), while the right shift passes them by 0 to 2 bits.

An edit inside a clip breaks it into two pieces: before the edit the clip sits at one shift, after
it at another (2 s of other footage pushed in: the rest comes 60 steps later; 2 s cut out: 60 steps
earlier). So we also try "the clip's first part at one shift, its last part at another" (the best
shift of each second of the clip is a candidate), and keep that only when it explains the clip
clearly better. Then we know exactly where the edit is.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .fingerprint import MATCH_THRESHOLD

CHUNK_SECONDS = 1.0  # the best shift of each second of a clip is a candidate for one of its pieces
CANDIDATES = 10  # at most this many candidate shifts are paired up
SPLIT_SECONDS = 0.5  # two pieces must explain at least this much more footage than one


@dataclass
class Piece:
    """Clip frames [start, end) are shown at file steps [start + shift, end + shift)."""

    start: int
    end: int
    shift: int


@dataclass
class Found:
    """Where one clip is in the file (no pieces: it isn't) and how close each of its frames came."""

    pieces: list[Piece]
    distance: np.ndarray  # per clip frame: bits from the file's frame there; -1 = not compared


def on_grid(
    times: np.ndarray, hashes: np.ndarray, duration: float, fps: float
) -> tuple[np.ndarray, np.ndarray]:
    """The file's hashes at every step of the reel's clock: (hash per step, file frame index per step)."""
    steps = max(1, int(np.floor(duration * fps + 1e-6)))
    targets = np.arange(steps) / fps
    right = np.clip(np.searchsorted(times, targets), 0, len(times) - 1)
    left = np.clip(right - 1, 0, len(times) - 1)
    nearest = np.where(np.abs(times[left] - targets) <= np.abs(times[right] - targets), left, right)
    return hashes[nearest], nearest


def piece_spans(pieces: list[Piece], steps: int) -> list[tuple[int, int]]:
    """The stretches [start, end) of the file (in steps) that these pieces of a clip cover."""
    spans = [(max(0, piece.start + piece.shift), min(steps, piece.end + piece.shift)) for piece in pieces]
    return [(start, end) for start, end in spans if end > start]


def runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of each run of True values."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(np.int8), [0]))))
    return [(int(start), int(end - start)) for start, end in zip(edges[::2], edges[1::2], strict=True)]


def points(distance: np.ndarray) -> np.ndarray:
    """Each compared frame's points: MATCH_THRESHOLD - distance, kept between -8 and +8."""
    return np.clip(MATCH_THRESHOLD - distance.astype(np.int32), -MATCH_THRESHOLD, MATCH_THRESHOLD)


def _columns(grid: np.ndarray, stored: np.ndarray, every: int = 1) -> Iterator[tuple[int, np.ndarray]]:
    """For clip frame k (every `every`-th one): the bits to every file step, or to k-1 or k+1 if closer.

    A copy can show the clip a frame early or late (frame rates that don't divide evenly). The slack is
    on the CLIP's side: each frame of the file must still look like one of three neighboring frames of
    the real clip, so a foreign frame can't hide between real ones.
    """
    known: dict[int, np.ndarray] = {}

    def bits(k: int) -> np.ndarray:
        if k not in known:
            known[k] = np.bitwise_count(grid ^ stored[k]).astype(np.int16)
        return known[k]

    for k in range(0, len(stored), every):
        for old in [key for key in known if key < k - 1]:
            del known[old]  # only the neighbors are needed again (keeps memory small)
        best = bits(k)
        for neighbor in (k - 1, k + 1):
            if 0 <= neighbor < len(stored):
                best = np.minimum(best, bits(neighbor))
        yield k, best


def shift_scores(grid: np.ndarray, stored: np.ndarray, chunk: int, every: int = 1) -> np.ndarray:
    """Points of every shift, for each `chunk` frames of the clip: scores[c, s + frames - 1].

    Shift s puts clip frame k at file step k + s. Shifts from -(frames - 1) to (file steps - 1) are
    all scored, including ones where the clip only partly overlaps the file: a copy may be trimmed.
    every > 1 compares only every so many frames of the clip (a quick first look).
    """
    count, steps = len(stored), len(grid)
    scores = np.zeros(((count + chunk - 1) // chunk, steps + count - 1), dtype=np.int32)
    for k, distance in _columns(grid, stored, every):
        # File step i shows clip frame k at shift i - k, which is kept at index i - k + count - 1.
        scores[k // chunk, count - 1 - k : count - 1 - k + steps] += points(distance)
    return scores


def distances_at(grid: np.ndarray, stored: np.ndarray, shift: int) -> np.ndarray:
    """Per clip frame: bits (with the one-frame slack) from the file's step at this shift; -1 if outside."""
    count = len(stored)
    steps_at = np.arange(count) + shift
    inside = np.flatnonzero((steps_at >= 0) & (steps_at < len(grid)))
    out = np.full(count, -1, dtype=np.int16)
    if inside.size:
        seen = grid[steps_at[inside]]
        best = np.full(inside.size, 64, dtype=np.int16)
        for delta in (-1, 0, 1):
            other = np.clip(inside + delta, 0, count - 1)
            best = np.minimum(best, np.bitwise_count(seen ^ stored[other]).astype(np.int16))
        out[inside] = best
    return out


def candidate_shifts(scores: np.ndarray, count: int, first: int, previous: int) -> list[int]:
    """The best shift for the whole clip, then the best shift of each chunk of it (strongest first).

    The best whole-clip shift comes first; on a tie, the one closest to the previous clip's offset
    (clips usually follow each other). first = the reel step of the clip's first frame, and an
    offset is shift - first (file step - reel step).
    """
    total = scores.sum(axis=0)
    shifts = np.arange(total.size) - (count - 1)
    best = int(np.lexsort((np.abs(shifts - first - previous), -total))[0])
    # Each second of the clip that matches somewhere: an edit in the middle of a clip can leave no
    # single shift with more matching than different frames, but each part still matches somewhere.
    chunk_best = {int(np.argmax(row)) for row in scores if row.max() > 0}
    if total[best] <= 0 and not chunk_best:
        return []
    others = sorted(chunk_best - {best}, key=lambda index: -total[index])
    picked = [best]
    for index in others:  # near-duplicates of a picked shift add nothing...
        if len(picked) < CANDIDATES and all(abs(index - other) > 2 for other in picked):
            picked.append(index)
    # ...except its neighbors: with one frame of slack, shifts s and s + 1 score almost the same, and
    # only the frames at a piece's edge tell them apart.
    near = [index + delta for index in picked for delta in (-1, 1) if 0 <= index + delta < total.size]
    return [int(shifts[index]) for index in dict.fromkeys(picked + near)]


def two_pieces(first: np.ndarray, second: np.ndarray, shift_gap: int) -> tuple[int, int, int]:
    """The best (points, k1, k2) for "frames [0, k1) at shift one, frames [k2, n) at shift two".

    first/second: each frame's points at shift one/two. Frames k1..k2 are in neither piece (cut out of
    the file). The second piece can't start in the file before the first one ends:
    k1 + one <= k2 + two, i.e. k1 <= k2 + shift_gap where shift_gap = two - one.
    """
    count = len(first)
    prefix = np.concatenate(([0], np.cumsum(first)))  # prefix[k]: points of frames [0, k) at shift one
    suffix = np.concatenate((np.cumsum(second[::-1])[::-1], [0]))  # suffix[k]: frames [k, n) at shift two
    best_upto = np.maximum.accumulate(prefix)
    # Where the best prefix up to k ends (its earliest end, so a cut is placed where it starts).
    new_best = np.concatenate(([True], prefix[1:] > best_upto[:-1]))
    best_end = np.maximum.accumulate(np.where(new_best, np.arange(count + 1), 0))
    k2 = np.arange(count + 1)
    limit = np.minimum(k2, k2 + shift_gap)
    totals = np.where(limit >= 0, best_upto[np.clip(limit, 0, count)] + suffix, np.iinfo(np.int64).min)
    pick = int(np.argmax(totals))
    return int(totals[pick]), int(best_end[max(0, min(int(limit[pick]), count))]), pick


def find_clip(grid: np.ndarray, stored: np.ndarray, first: int, previous: int, fps: float) -> Found:
    """Where the clip with these frame hashes (shown from reel step `first`) is in the file, if anywhere.

    previous = the offset of the clip found before (file step - reel step), to break ties.
    """
    count = len(stored)
    chunk = max(1, round(CHUNK_SECONDS * fps))
    shifts = candidate_shifts(shift_scores(grid, stored, chunk), count, first, previous)
    if not shifts:
        return Found([], np.full(count, -1, dtype=np.int16))
    distance = {shift: distances_at(grid, stored, shift) for shift in shifts}
    gained = {shift: np.where(distance[shift] >= 0, points(distance[shift]), 0) for shift in shifts}
    pieces, total = [Piece(0, count, shifts[0])], int(gained[shifts[0]].sum())
    split: tuple[int, list[Piece]] | None = None
    for one in shifts:
        for two in shifts:
            value, k1, k2 = two_pieces(gained[one], gained[two], two - one)
            if (one != two or k2 > k1) and (split is None or value > split[0]):
                split = (value, [Piece(0, k1, one), Piece(k2, count, two)])
    # Two pieces only if they explain clearly more: SPLIT_SECONDS of frames, each going from a
    # different picture (-8) to the same picture (+8).
    margin = 2 * MATCH_THRESHOLD * max(1, round(SPLIT_SECONDS * fps))
    if split is not None and split[0] >= total + margin:
        pieces = [piece for piece in split[1] if piece.end > piece.start]
    out = np.full(count, -1, dtype=np.int16)
    for piece in pieces:
        out[piece.start : piece.end] = distance[piece.shift][piece.start : piece.end]
    return Found(pieces, out)
