"""Fake players and fake games for the Milestone 3 tracking tests (no video, no YOLO).

Every "player" is a hand-made box plus a hand-made 24-bin jersey-color histogram, so a test can
say exactly who is where in every sampled frame.
"""

from clipit.tracking import Person, SampledFrame

BINS = 24  # 12 hues x 2 saturation levels
SAMPLE_FPS = 10  # these fake games have one sampled frame every 0.1 s
W, H = 40, 100  # every fake player is 40 px wide and 100 px tall


def jersey(bins: dict[int, float]) -> list[float]:
    """A hand-made color histogram: jersey({0: 1.0}) is a jersey that is all one color."""
    values = [0.0] * BINS
    for index, share in bins.items():
        values[index] = share
    return values


RED = jersey({0: 1.0})
GREEN = jersey({4: 1.0})
BLUE = jersey({8: 1.0})
MOSTLY_RED = jersey({0: 0.9, 1: 0.1})  # red with a bit of orange: close to RED, not identical
RED_AND_WHITE = jersey({0: 0.5, 12: 0.5})  # a two-color (striped) jersey


def box_at(x: float, y: float = 100.0, w: float = W, h: float = H) -> tuple[float, float, float, float]:
    """A box whose top-left corner is at (x, y)."""
    return (float(x), float(y), float(x + w), float(y + h))


def centered_box(cx: float, cy: float, w: float = W, h: float = H) -> tuple[float, float, float, float]:
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def player(box, track_id, hist, conf: float = 0.9) -> Person:
    return Person(box=box, conf=conf, track_id=track_id, hist=list(hist))


def close_box(actual, expected, tol: float = 1.0) -> bool:
    """True if `actual` is a box within `tol` pixels of `expected` on every side."""
    if actual is None or len(actual) != 4:
        return False
    return all(abs(a - e) <= tol for a, e in zip(actual, expected, strict=True))


def make_frames(count: int, people_in_frame) -> list[SampledFrame]:
    """`count` sampled frames 0.1 s apart. people_in_frame(i) lists who YOLO "saw" in frame i."""
    return [SampledFrame(t=i / SAMPLE_FPS, people=people_in_frame(i), balls=[]) for i in range(count)]
