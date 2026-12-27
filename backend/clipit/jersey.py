"""Jersey colors: how we tell players apart when the tracker loses one of them.

Each detected person gets a tiny "color recipe" of their torso (24 numbers that add up to 1).
Two recipes are compared with color_similarity(): 1 means the same colors, 0 means nothing in common.
tracking.py uses this to find the athlete again after they were hidden or left the picture.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

# The torso is the part of the box most likely to be jersey (not head, legs, grass or the crowd).
TORSO_TOP = 0.20  # from 20% down the box...
TORSO_BOTTOM = 0.55  # ...to 55% down
TORSO_SIDE_MARGIN = 0.20  # skip 20% on each side, keeping the middle 60% of the width
HUE_BINS = 12  # 12 color families of 30 degrees each (red, orange, yellow, ...)
GRAY_BINS = 12  # white, gray and black have no real hue, so we sort them by brightness instead
MIN_SATURATION = 60  # (0-255) below this a pixel counts as gray-ish
MIN_BRIGHTNESS = 50  # (0-255) below this a pixel is too dark for its hue to mean anything
MAX_HIST_PIXELS = 4096  # big close-up boxes are thinned out to about this many pixels (speed)
MIN_COLOR_SIMILARITY = 0.6  # jerseys at least this alike could be the same one (1.0 = identical)


def torso_histogram(frame_bgr: np.ndarray, box: tuple[float, float, float, float]) -> list[float]:
    """The jersey's color recipe: 24 numbers that add up to 1 (all 0 if the torso is empty).

    The first 12 count colorful pixels by hue (red, orange, ...). The last 12 count gray-ish pixels
    (white, gray, black) by brightness, because a white home jersey and a black away jersey both
    have "no hue" and would otherwise look the same.
    """
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    frame_h, frame_w = frame_bgr.shape[:2]
    left = max(0, int(round(x1 + TORSO_SIDE_MARGIN * width)))
    right = min(frame_w, int(round(x2 - TORSO_SIDE_MARGIN * width)))
    top = max(0, int(round(y1 + TORSO_TOP * height)))
    bottom = min(frame_h, int(round(y1 + TORSO_BOTTOM * height)))
    if right <= left or bottom <= top:
        return [0.0] * (HUE_BINS + GRAY_BINS)
    crop = frame_bgr[top:bottom, left:right]
    step = max(1, int(math.sqrt(crop.shape[0] * crop.shape[1] / MAX_HIST_PIXELS)))
    hsv = cv2.cvtColor(np.ascontiguousarray(crop[::step, ::step]), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hue, sat, val = hsv[:, 0].astype(int), hsv[:, 1], hsv[:, 2].astype(int)
    colorful = (sat >= MIN_SATURATION) & (val >= MIN_BRIGHTNESS)
    hue_counts = _count_hues(hue[colorful])
    gray_counts = np.bincount(val[~colorful] * GRAY_BINS // 256, minlength=GRAY_BINS)
    counts = np.concatenate([hue_counts, gray_counts]).astype(float)
    return (counts / counts.sum()).tolist()


def _count_hues(hue: np.ndarray) -> np.ndarray:
    """How many pixels each color family gets. A pixel between two families counts partly for both.

    With hard edges, a shirt whose color sits right on an edge falls into one family or the other when the
    light changes a little, and stops looking like itself. Red sits on such an edge: it is where the circle
    of hues starts and ends. On a real soccer game, sharing made one tap last longer: in the 10 seconds
    after it the box was right 31% of the time instead of 28% (24 runs).
    """
    # OpenCV hue runs 0-179 (half degrees), so a family is 15 wide and the first one's middle is at 7.5.
    place = hue / (180 / HUE_BINS) - 0.5
    family = np.floor(place).astype(int)
    next_share = place - family  # 0 = right in the middle of its family, 0.5 = on the edge to the next
    own = np.bincount(family % HUE_BINS, 1 - next_share, HUE_BINS)
    return own + np.bincount((family + 1) % HUE_BINS, next_share, HUE_BINS)


def color_similarity(h1: list[float] | None, h2: list[float] | None) -> float:
    """How alike two jersey color recipes are: 1 = identical, 0 = nothing in common (or one is missing).

    This is "histogram intersection": for each color bin take the smaller share, then add them up.
    """
    if not h1 or not h2 or len(h1) != len(h2):
        return 0.0
    total1, total2 = sum(h1), sum(h2)
    if total1 <= 0 or total2 <= 0:
        return 0.0
    return min(1.0, sum(min(a / total1, b / total2) for a, b in zip(h1, h2, strict=True)))
