"""Walking through an uploaded copy and the signed reel side by side, to see where they part ways.

Think of two flip books. One is the signed reel: its pages are the title card, then every frame of
every clip, in order. The other is the copy somebody uploaded. If the copy is honest, we can turn both
books one page at a time and always see the same picture twice: the walk goes STRAIGHT. An edit breaks
that. To see matching pictures again we have to JUMP to another page of the signed book (something was
cut out or moved), or say "this picture is not in the signed book" (something was put in).

Many walks are possible, so each one gets a score and the best one wins:
- a picture that matches its page perfectly earns +8 points, one right at MATCH_THRESHOLD bits earns 0,
  and a different picture costs 8. (Points, not just pass or fail: a fixed camera makes a moment one
  second later look nearly the same, but the right moment still looks MORE the same.)
- "not in the book" earns nothing and costs nothing.
- starting a new straight stretch costs as much as JUMP_SECONDS of perfect pictures earn. So we only
  believe in an edit if it explains the copy clearly better than no edit.

Trying every walk one by one would take forever. But the best walk that is on page 40 now is either the
best walk that was on page 39 one step ago (straight on), or the best walk of all one step ago plus a
jump. So we go through the copy once and only remember the best walk for each page. Spell checkers and
DNA comparisons work the same way. (It is called dynamic programming.)
"""

from __future__ import annotations

import numpy as np

from .fingerprint import MATCH_THRESHOLD

JUMP_SECONDS = 0.5
NOT_IN_REEL = -1
NEVER = -(10**9)  # the score of a walk that isn't possible
QUICK_EVERY = 5


def on_screen(times: np.ndarray, duration: float, gap: float, fps: float) -> np.ndarray:
    """Which of the copy's frames is on screen at each step of the reel's clock (1 / fps seconds).

    A frame stays on screen until the next one appears. But a copy with fewer frames a second shows some
    of them a moment late, so the next frame already counts when it is closer in time, as long as it
    appears within half the usual gap between frames (`gap`). During a long still picture (a copy may
    drop repeated frames, like those of the title card) the next frame is not used early.
    """
    steps = max(1, int(np.floor(duration * fps + 1e-6)))
    now = np.arange(steps) / fps
    current = np.clip(np.searchsorted(times, now + 1e-6, side="right") - 1, 0, None)
    following = np.minimum(current + 1, len(times) - 1)
    wait = times[following] - now
    early = (wait < now - times[current]) & (wait <= gap / 2 + 1e-6)
    return np.where(early, following, current)


def step_points(picture: np.uint64, pages: np.ndarray) -> np.ndarray:
    """The points this picture would earn on every page of the signed reel.

    It may also match the page before or after (a copy with another frame rate can be a frame early or
    late), but that counts as one bit worse, so the exact page wins when both match.
    """
    bits = np.bitwise_count(pages ^ picture).astype(np.int16)
    best = bits.copy()
    best[1:] = np.minimum(best[1:], bits[:-1] + 1)
    best[:-1] = np.minimum(best[:-1], bits[1:] + 1)
    return np.maximum(MATCH_THRESHOLD - best, -MATCH_THRESHOLD)


def best_walk(copy: np.ndarray, pages: np.ndarray, fps: float) -> tuple[np.ndarray, int]:
    """(for each step of the copy, the page of the signed reel it shows or NOT_IN_REEL; the walk's score).

    copy: the hash of the picture on screen at each step. pages: the signed reel's hashes in order.
    """
    jump = max(1, round(MATCH_THRESHOLD * JUMP_SECONDS * fps))
    score = np.full(len(pages), NEVER)  # the best walk that is on each page now
    began = np.zeros(len(pages), dtype=np.int64)  # ...and the step where its straight stretch began
    best_before = 0  # the best walk of all, one step ago
    # To walk back from the end we remember, for each step: the best page, where its stretch began, and
    # whether "not in the reel" beats it.
    best_page, best_began, outside = [], [], []
    for step, picture in enumerate(copy):
        straight, came_from = np.roll(score, 1), np.roll(began, 1)
        straight[0] = NEVER  # nothing comes before the first page
        jumps = best_before - jump > straight
        score = np.where(jumps, best_before - jump, straight) + step_points(picture, pages)
        began = np.where(jumps, step, came_from)
        page = int(np.argmax(score))
        best_page.append(page)
        best_began.append(int(began[page]))
        outside.append(best_before > score[page])
        best_before = max(best_before, int(score[page]))
    shown = np.full(len(copy), NOT_IN_REEL)
    step = len(copy) - 1
    while step >= 0:
        if outside[step]:
            step -= 1
            continue
        start = best_began[step]
        shown[start : step + 1] = np.arange(best_page[step] - (step - start), best_page[step] + 1)
        step = start - 1
    return shown, best_before


def quick_look(copy: np.ndarray, pages: np.ndarray, fps: float) -> int:
    """About how much of this reel is in the copy (0 = nothing), on every 5th picture and page only."""
    return best_walk(copy[::QUICK_EVERY], pages[::QUICK_EVERY], fps / QUICK_EVERY)[1]


def runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of each run of True values; end is one past the last."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(np.int8), [0]))))
    return [(int(start), int(end)) for start, end in zip(edges[::2], edges[1::2], strict=True)]
