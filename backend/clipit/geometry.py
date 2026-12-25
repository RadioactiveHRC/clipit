"""Small helpers for boxes and times, shared by the tracker (bytetrack.py) and the follower (tracking.py)."""

from __future__ import annotations

from bisect import bisect_left

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in original video pixels


def iou(a: Box, b: Box) -> float:
    """Intersection over union: how much two boxes overlap, from 0 (not at all) to 1 (identical)."""
    overlap_w = min(a[2], b[2]) - max(a[0], b[0])
    overlap_h = min(a[3], b[3]) - max(a[1], b[1])
    if overlap_w <= 0 or overlap_h <= 0:
        return 0.0
    overlap = overlap_w * overlap_h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def center(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def shift(box: Box, dx: float, dy: float) -> Box:
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def nearest_frame_index(times: list[float], t: float) -> int:
    """Index of the sampled frame closest to t (times must be sorted). Ties go to the earlier frame."""
    i = bisect_left(times, t)
    if i == 0:
        return 0
    if i == len(times):
        return len(times) - 1
    return i if times[i] - t < t - times[i - 1] else i - 1


def blend(old: list[float], new: list[float], rate: float) -> list[float]:
    """Move `old` a little toward `new` (rate 0.1 = 10% of the way). For things we learn slowly."""
    return [(1 - rate) * a + rate * b for a, b in zip(old, new, strict=True)]
