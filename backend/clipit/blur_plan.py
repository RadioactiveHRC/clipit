"""What stays sharp on a blurred verify page, and how soft everything else gets.

This file is pure logic: no files, no video. blur_render.py does the drawing.

The obvious way is to find every other person and blur them. But then everybody YOLO misses is perfectly
visible, and on real film it missed 1 player in 12 and half of the crowd. So we turn it around: the WHOLE
picture is soft, and only the athlete is sharp. Somebody we miss is soft like everything else, and when
the tracker loses the athlete, nobody is sharp. Our mistakes hide too much instead of too little.

Boxes in here are fractions of the picture (0 to 1), so they fit the film and the smaller reel alike.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from fractions import Fraction

from .geometry import Box, blend, iou, nearest_frame_index

SOFT_ROWS = 72  # the soft picture has only this many rows of dots: a player's head is 2 or 3 dots tall
# Somebody close to the camera is bigger, so then the picture gets softer still. A head is about 1/7 of
# a standing person, so 28 dots for the person is 4 for the head.
MAX_PERSON_ROWS = 28
# ...but never softer than this: at 20 rows "Check a reel" still recognizes a copy of the blurred reel (at
# most 4 of a frame's 64 fingerprint bits changed on real film), at 10 rows it didn't (up to 18).
MIN_SOFT_ROWS = 20
STANDING_SHAPE = 2.5  # a standing person is about this many times as tall as they are wide
NEARBY_SECONDS = 0.5  # how far around a moment we look for people close to the camera (YOLO blinks)
SAME_PERSON_MIN_IOU = 0.5  # the detection that overlaps the athlete's box this much IS the athlete
MAX_LOOK_AWAY_SECONDS = 0.2  # no look at the film this close: we don't know where the athlete is


@dataclass
class Look:
    """One of the ~10 moments a second at which the detection pass looked at the film."""

    t: float
    you: Box | None  # None when the tracker lost the athlete
    others: list[Box]
    biggest: float  # how tall the biggest of the others is (or would be, standing): 1 = the whole picture


@dataclass
class FramePlan:
    """How to draw one frame."""

    rows: int  # shrink the picture to this many rows, then stretch it back
    you: Box | None  # the sharp part is an oval around this box
    heads: list[Box] = field(default_factory=list)  # other people's heads: soft even inside the oval


def make_looks(detections: dict, points: list[dict]) -> list[Look]:
    """Put detections.json.gz (everybody) and track.json (the athlete) together, look by look."""
    width, height = detections["width"], detections["height"]
    looks = []
    for frame, point in zip(detections["frames"], points, strict=True):
        you = tuple(point["box"]) if point["box"] else None
        others = _without(you, [tuple(person["box"]) for person in frame["people"]])
        biggest = max((_standing_height(box) for box in others), default=0.0) / height
        fractions = [(x1 / width, y1 / height, x2 / width, y2 / height) for x1, y1, x2, y2 in others]
        if you:
            you = (you[0] / width, you[1] / height, you[2] / width, you[3] / height)
        looks.append(Look(frame["t"], you, fractions, biggest))
    return looks


def _without(you: Box | None, people: list[Box]) -> list[Box]:
    """Everybody except the athlete."""
    if you is None or not people:
        return people
    closest = max(range(len(people)), key=lambda n: iou(people[n], you))
    if iou(people[closest], you) < SAME_PERSON_MIN_IOU:
        return people
    return [box for n, box in enumerate(people) if n != closest]


def _standing_height(box: Box) -> float:
    """How tall this person is in the picture, in pixels, even if we only see their head and shoulders.

    Somebody in the front row is cut off by the edge of the picture: their box is short, but it is wide.
    """
    x1, y1, x2, y2 = box
    return max(y2 - y1, STANDING_SHAPE * (x2 - x1))


def head_of(box: Box, padding: float = 0.0) -> Box:
    """Where a standing person's head is: the top fifth of their box, in the middle."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    side = (0.2 - padding) * width
    return (x1 + side, y1 - padding * height, x2 - side, y1 + (0.2 + padding) * height)


def soft_rows(looks: list[Look], times: list[float], t: float) -> int:
    """How soft the picture is at t: soft enough for the biggest person near that moment."""
    nearby = looks[bisect_left(times, t - NEARBY_SECONDS) : bisect_right(times, t + NEARBY_SECONDS)]
    biggest = max((look.biggest for look in nearby), default=0.0)
    if biggest * SOFT_ROWS <= MAX_PERSON_ROWS:
        return SOFT_ROWS
    return max(MIN_SOFT_ROWS, int(MAX_PERSON_ROWS / biggest))


def where_you_are(looks: list[Look], times: list[float], t: float) -> Box | None:
    """The athlete's box at t. Film frames between two looks get a box in between, so it moves smoothly."""
    if not looks:
        return None
    nearest = nearest_frame_index(times, t)
    you = looks[nearest].you
    if you is None or abs(times[nearest] - t) > MAX_LOOK_AWAY_SECONDS:
        return None
    other = nearest + (1 if t > times[nearest] else -1)
    if not 0 <= other < len(looks):
        return you
    next_box = looks[other].you
    if next_box is None or iou(you, next_box) == 0:  # lost, or a jump: don't slide across other people
        return you
    share = (t - times[nearest]) / (times[other] - times[nearest])
    return tuple(blend(list(you), list(next_box), share))


def plan_frame(looks: list[Look], times: list[float], t: float) -> FramePlan:
    """How to draw the picture the film shows at t. `times` are the looks' times."""
    rows = soft_rows(looks, times, t)
    you = where_you_are(looks, times, t)
    if you is None:
        return FramePlan(rows, None)
    others = looks[nearest_frame_index(times, t)].others
    return FramePlan(rows, you, [head_of(box, padding=0.05) for box in others])


def shown_times(pictures: list[float], frames: int, rate: Fraction) -> list[float]:
    """When the picture in each of a clip's frames was taken.

    `pictures` are the times of the film's pictures, from the clip's first one on. A clip's frames are
    evenly spaced, a phone film's pictures often aren't. ffmpeg starts the clip's clock at the first
    picture and gives each picture to the nearest frame. A frame that gets none repeats the one before.
    """
    half_a_frame = 0.499  # (just under: a picture exactly halfway goes to the later frame)
    clock = [pictures[0] + (k + half_a_frame) / float(rate) for k in range(frames)]
    return [pictures[bisect_right(pictures, t) - 1] for t in clock]
