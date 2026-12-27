"""Nudging a copy's title card until it lines up with the signed one, like tracing paper on a drawing.

Phones and apps crop a video a little, or move its picture by a few pixels. Then every letter lands beside
where it should be, and a square-by-square comparison thinks the words are different. So before we call a
card changed, we slide, zoom and turn the copy's picture a bit, and look if it fits after that.

A crop can be undone this way. Another name can't: no amount of sliding turns José into Ava.
"""

from __future__ import annotations

import cv2
import numpy as np

SQUARES = 64  # the signed picture is 64 x 64 squares (fingerprint.WORK_SIZE)
SEEN_SIZE = 256  # the copy's picture is kept 4 times finer, so it can move by a part of a square
FARTHEST = 5.0  # an edge moves at most 5 of the 64 squares (8%): more isn't "a little" any more
MOST_TRIES = 500  # and we stop after this many tries (usually about 100)

# How far the left, right, top and bottom edge are moved in (in squares), and the turn (in radians).
Nudge = tuple[float, float, float, float, float]
NO_NUDGE: Nudge = (0.0, 0.0, 0.0, 0.0, 0.0)
MOVES: tuple[Nudge, ...] = (
    (1, 1, 0, 0, 0),  # slide sideways
    (0, 0, 1, 1, 0),  # slide up or down
    (1, -1, 1, -1, 0),  # zoom evenly, like a crop on all sides
    (1, -1, 0, 0, 0),  # wider or narrower
    (0, 0, 1, -1, 0),  # taller or flatter
    (1, 0, 0, 0, 0),  # one edge alone, like a crop on one side
    (0, 1, 0, 0, 0),
    (0, 0, 1, 0, 0),
    (0, 0, 0, 1, 0),
    (0, 0, 0, 0, 0.008),  # turn by half a degree
)


def nudged(seen: np.ndarray, nudge: Nudge) -> np.ndarray:
    """The copy's 256 x 256 picture after a nudge, shrunk to 64 x 64 squares."""
    left, right, top, bottom, turn = nudge
    fine = SEEN_SIZE / SQUARES  # small pixels per square
    zoom_x = (SQUARES - 1 + right - left) / (SQUARES - 1)
    zoom_y = (SQUARES - 1 + bottom - top) / (SQUARES - 1)
    # Where each pixel of the new picture comes from. A pixel's center is half a pixel in, hence the 0.5s.
    from_x = (left + 0.5 - 0.5 * zoom_x) * fine + 0.5 * zoom_x - 0.5
    from_y = (top + 0.5 - 0.5 * zoom_y) * fine + 0.5 * zoom_y - 0.5
    middle = (SEEN_SIZE - 1) / 2  # turn around the middle of the picture
    where = np.array(
        [[zoom_x, turn, from_x - turn * middle], [-turn, zoom_y, from_y + turn * middle]], dtype=np.float32
    )
    how = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    picture = cv2.warpAffine(seen, where, (SEEN_SIZE, SEEN_SIZE), flags=how, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(picture, (SQUARES, SQUARES), interpolation=cv2.INTER_AREA)


def misfit(seen: np.ndarray, signed: np.ndarray) -> float:
    """0 = the same shapes, 1 = nothing alike. Brighter or more contrast makes no difference (it is one
    minus the squared correlation)."""
    x = seen.astype(np.float64).ravel()
    y = signed.astype(np.float64).ravel()
    x, y = x - x.mean(), y - y.mean()
    together, alone = float(x @ y), float(x @ x) * float(y @ y)
    return 1.0 - together**2 / alone if together > 0 and alone > 0 else 1.0


def best_nudge(seen: np.ndarray, signed: np.ndarray, rows: slice, start: Nudge = NO_NUDGE) -> Nudge:
    """The nudge that makes these rows fit best: keep any small move that helps, until none does.

    First moves of a whole square, then half and quarter squares.
    """
    best, tries = start, 1
    fit = misfit(nudged(seen, best)[rows], signed[rows])
    for step in (1.0, 0.5, 0.25):
        helped = True
        while helped and tries < MOST_TRIES:
            helped = False
            for move in MOVES:
                for size in (step, -step):
                    nudge = tuple(old + size * change for old, change in zip(best, move, strict=True))
                    if max(abs(edge) for edge in nudge[:4]) > FARTHEST:
                        continue
                    tries += 1
                    new_fit = misfit(nudged(seen, nudge)[rows], signed[rows])
                    if new_fit < fit - 1e-6:
                        best, fit, helped = nudge, new_fit, True
    return best
