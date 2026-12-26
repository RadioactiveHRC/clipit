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
# That is enough for somebody up to 28 dots tall (a head is 1/7 of a standing person, so 4 dots). People
# closer to the camera get an extra strong blur on top, which brings them down to 28 dots too...
MAX_PERSON_ROWS = 28
# ...but never fewer rows than this: with 20, "Check a reel" still recognizes a copy of the blurred reel (at
# most 4 of a frame's 64 fingerprint bits changed on real film), with 10 it didn't (up to 18).
MIN_SOFT_ROWS = 20
CLOSE_PADDING = 0.15  # the extra blur reaches this much further than the person's box, on every side
STANDING_SHAPE = 2.5  # a standing person is about this many times as tall as they are wide
HEAD_PADDING = 0.2  # the same for the heads we hide next to the athlete
NEARBY_SECONDS = 0.5  # how far around a moment we look for people close to the camera (YOLO blinks)
SAME_PERSON_MIN_IOU = 0.5  # the detection that overlaps the athlete's box this much IS the athlete
MAX_LOOK_AWAY_SECONDS = 0.2  # no look at the film this close: we don't know where the athlete is


@dataclass
class Look:
    """One of the ~10 moments a second at which the detection pass looked at the film."""

    t: float
    you: Box | None  # None when the tracker lost the athlete
    others: list[Box]  # everybody else
    close: list[Box]  # those of them who are so close to the camera that they need the extra blur
    biggest: float  # how tall the biggest of the others is (or would be, standing): 1 = the whole picture
    your_id: int | None = None  # the tracker's number for the athlete


@dataclass
class FramePlan:
    """How to draw one frame."""

    you: Box | None  # the sharp part is an oval around this box
    heads: list[Box] = field(default_factory=list)  # other people's heads: soft even inside the oval
    close: list[Box] = field(default_factory=list)  # the areas that get the extra strong blur...
    close_rows: int = SOFT_ROWS  # ...and how strong it is


def make_looks(detections: dict, points: list[dict]) -> list[Look]:
    """Put detections.json.gz (everybody) and track.json (the athlete) together, look by look."""
    width, height = detections["width"], detections["height"]

    def fraction(box: Box) -> Box:
        return (box[0] / width, box[1] / height, box[2] / width, box[3] / height)

    looks = []
    for frame, point in zip(detections["frames"], points, strict=True):
        you = tuple(point["box"]) if point["box"] else None
        others = _without(you, [tuple(person["box"]) for person in frame["people"]])
        tall = [_standing_height(box) / height for box in others]
        close = [
            pad(fraction(box), CLOSE_PADDING)
            for box, size in zip(others, tall, strict=True)
            if size * SOFT_ROWS > MAX_PERSON_ROWS
        ]
        looks.append(
            Look(
                frame["t"],
                you and fraction(you),
                [fraction(box) for box in others],
                close,
                max(tall, default=0),
                point.get("track_id"),
            )
        )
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


def pad(box: Box, share: float) -> Box:
    """The box, made bigger on every side by a share of its size."""
    x1, y1, x2, y2 = box
    dx, dy = share * (x2 - x1), share * (y2 - y1)
    return (x1 - dx, y1 - dy, x2 + dx, y2 + dy)


def head_of(box: Box) -> Box:
    """Where a standing person's head is: the top fifth of their box, in the middle."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    return (x1 + 0.2 * width, y1, x2 - 0.2 * width, y1 + 0.2 * height)


def close_people(looks: list[Look], times: list[float], t: float) -> tuple[list[Box], int]:
    """Where the picture needs the extra strong blur at t, and how many rows of dots that blur has.

    We use every look within half a second, because YOLO sometimes misses somebody for a moment.
    """
    nearby = looks[bisect_left(times, t - NEARBY_SECONDS) : bisect_right(times, t + NEARBY_SECONDS)]
    close = [box for look in nearby for box in look.close]
    if not close:
        return [], SOFT_ROWS
    biggest = max(look.biggest for look in nearby)
    return close, max(MIN_SOFT_ROWS, int(MAX_PERSON_ROWS / biggest))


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
    if next_box is None:
        return you
    # A jump to a new number means lost and found again: then don't slide across the people in between.
    same_id = looks[nearest].your_id is not None and looks[nearest].your_id == looks[other].your_id
    if not same_id and iou(you, next_box) == 0:
        return you
    share = (t - times[nearest]) / (times[other] - times[nearest])
    return tuple(blend(list(you), list(next_box), share))


def plan_frame(looks: list[Look], times: list[float], t: float) -> FramePlan:
    """How to draw the picture the film shows at t. `times` are the looks' times."""
    close, close_rows = close_people(looks, times, t)
    you = where_you_are(looks, times, t)
    others = looks[nearest_frame_index(times, t)].others if you else []
    return FramePlan(you, [pad(head_of(box), HEAD_PADDING) for box in others], close, close_rows)


def shown_times(pictures: list[float], frames: int, rate: Fraction) -> list[float]:
    """When the picture in each of a clip's frames was taken.

    `pictures` are the times of the film's pictures, from the clip's first one on. A clip's frames are
    evenly spaced, a phone film's pictures often aren't. ffmpeg starts the clip's clock at the first
    picture and gives each picture to the nearest frame. A frame that gets none repeats the one before.
    """
    half_a_frame = 0.499  # (just under: a picture exactly halfway goes to the later frame)
    clock = [pictures[0] + (k + half_a_frame) / float(rate) for k in range(frames)]
    return [pictures[bisect_right(pictures, t) - 1] for t in clock]
