"""Draw the blurred copies that a public verify page shows (blur_plan.py decides what stays sharp)."""

from __future__ import annotations

import cv2
import numpy as np

from .blur_plan import FramePlan, head_of
from .geometry import Box

OVAL = 0.55  # the sharp oval reaches this far from the middle of the athlete's box (0.5 = just to its sides)
SMEAR_AT = 4  # smear a copy with 4x as many dots as the soft picture will have


def draw_soft(frame: np.ndarray, plan: FramePlan) -> np.ndarray:
    """The frame with everything soft except the athlete."""
    height, width = frame.shape[:2]
    rows = min(plan.rows, height)
    columns = max(1, round(width * rows / height))
    # Smear, THEN shrink to a few dots. Only shrinking looks just as soft, but each frame of a moving
    # camera keeps a different bit of fine detail, and 70 frames together made jersey numbers readable.
    # (Smearing a copy that is already smaller gives the same picture and is much faster.)
    small = cv2.resize(frame, (columns * SMEAR_AT, rows * SMEAR_AT), interpolation=cv2.INTER_AREA)
    smeared = cv2.GaussianBlur(small, (0, 0), SMEAR_AT)  # by one dot of the soft picture
    dots = cv2.resize(smeared, (columns, rows), interpolation=cv2.INTER_AREA)
    soft = cv2.resize(dots, (width, height), interpolation=cv2.INTER_LINEAR)
    if plan.you is None:
        return soft
    return cv2.copyTo(frame, _sharp_area(plan, width, height), soft)


def _sharp_area(plan: FramePlan, width: int, height: int) -> np.ndarray:
    """A black picture with white where the athlete stays sharp."""

    def corners(box: Box) -> tuple[tuple[int, int], tuple[int, int]]:
        x1, y1, x2, y2 = box
        return (round(x1 * width), round(y1 * height)), (round(x2 * width), round(y2 * height))

    (x1, y1), (x2, y2) = corners(plan.you)
    oval = np.zeros((height, width), np.uint8)
    middle = ((x1 + x2) // 2, (y1 + y2) // 2)
    cv2.ellipse(oval, middle, (round(OVAL * (x2 - x1)), round(OVAL * (y2 - y1))), 0, 0, 360, 255, -1)
    sharp = oval.copy()
    for head in plan.heads:
        cv2.rectangle(sharp, *corners(head), 0, -1)
    # Two heads can overlap (a defender right behind you). Then yours wins, or you would have no face.
    (x1, y1), (x2, y2) = corners(head_of(plan.you))
    x1, y1 = max(x1, 0), max(y1, 0)  # (a negative index would count from the other side)
    sharp[y1:y2, x1:x2] = oval[y1:y2, x1:x2]
    return sharp
