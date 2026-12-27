"""How did the camera move between two looks at the film? We ask the background, not the players.

A phone in somebody's hand shakes, and a filmed game pans and zooms. Then everybody jumps across the picture
without having run a step. That fools two things: the tracker (bytetrack.py) looks for a player where they
"should" be and finds nobody, and a pan looks like a burst of speed (play_scores.py).

How it works, in plain words:
1. Pick up to 300 spots that are easy to recognize (corners of lines, signs, seats), but none on a person.
2. Find the same spots in the next look ("optical flow"). To be sure, go back again: a spot that doesn't
   return to where it started was mixed up, so we drop it.
3. Find the one slide + zoom + turn that most spots agree on (RANSAC: spots that disagree get no vote).

If too few spots agree (a cut to another camera, a blurry or empty picture), we say None: "don't know".
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Box, center

SMALL_SIZE = 480  # measure on a small copy, this many pixels on its longest side: fast and still exact
MOST_SPOTS = 300
FEWEST_SPOTS = 10  # fewer than this prove nothing
FEWEST_AGREE = 0.3  # at least this share of the spots must tell the same story
SPOT_SLACK = 1.5  # a spot may be off by this many (small) pixels
PERSON_EDGE = 3  # also leave out this many (small) pixels around each person


@dataclass(frozen=True)
class CameraMove:
    """Where things that stand still went: x, y -> a*x - b*y + dx, b*x + a*y + dy (slide, zoom and turn)."""

    a: float  # zoom and turn together: a = zoom * cos(turn)...
    b: float  # ...and b = zoom * sin(turn)
    dx: float
    dy: float

    def point(self, x: float, y: float) -> tuple[float, float]:
        return self.a * x - self.b * y + self.dx, self.b * x + self.a * y + self.dy

    def box(self, box: Box) -> Box:
        """The box, carried along with the picture (it grows when the camera zooms in)."""
        zoom = float(np.hypot(self.a, self.b))
        x, y = self.point(*center(box))
        half_width, half_height = zoom * (box[2] - box[0]) / 2, zoom * (box[3] - box[1]) / 2
        return (x - half_width, y - half_height, x + half_width, y + half_height)

    def to_save(self) -> list[float]:
        return [round(self.a, 5), round(self.b, 5), round(self.dx, 2), round(self.dy, 2)]

    @staticmethod
    def from_saved(numbers: list[float] | None) -> CameraMove | None:
        return CameraMove(*numbers) if numbers else None


class CameraWatcher:
    """Show it every look in order. It says how the camera moved since the look before."""

    def __init__(self) -> None:
        self._last: np.ndarray | None = None  # the look before: small and gray
        self._last_spots: np.ndarray | None = None

    def look(self, frame_bgr: np.ndarray, people: list[Box]) -> CameraMove | None:
        scale = SMALL_SIZE / max(frame_bgr.shape[:2])
        small = cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        move = None
        if self._last_spots is not None and self._last.shape == gray.shape:
            move = _movement(self._last, gray, self._last_spots, scale)
        self._last, self._last_spots = gray, _spots(gray, people, scale)
        return move


def _spots(gray: np.ndarray, people: list[Box], scale: float) -> np.ndarray | None:
    """Places that are easy to find again, none of them on a person: people run, the background doesn't."""
    allowed = np.full(gray.shape, 255, np.uint8)
    for x1, y1, x2, y2 in people:
        left, top = max(0, int(x1 * scale) - PERSON_EDGE), max(0, int(y1 * scale) - PERSON_EDGE)
        allowed[top : int(y2 * scale) + PERSON_EDGE, left : int(x2 * scale) + PERSON_EDGE] = 0
    return cv2.goodFeaturesToTrack(gray, MOST_SPOTS, qualityLevel=0.005, minDistance=6, mask=allowed)


def _movement(before: np.ndarray, after: np.ndarray, spots: np.ndarray, scale: float) -> CameraMove | None:
    if len(spots) < FEWEST_SPOTS:
        return None
    flow = {"winSize": (21, 21), "maxLevel": 4}  # 4 half-size steps, so a big swing is found too
    there, found, _ = cv2.calcOpticalFlowPyrLK(before, after, spots, None, **flow)
    back, found_back, _ = cv2.calcOpticalFlowPyrLK(after, before, there, None, **flow)
    returned = np.abs(back - spots).reshape(-1, 2).max(axis=1) < SPOT_SLACK
    sure = (found.ravel() == 1) & (found_back.ravel() == 1) & returned
    if sure.sum() < FEWEST_SPOTS:
        return None
    how, agree = cv2.estimateAffinePartial2D(spots[sure], there[sure], ransacReprojThreshold=SPOT_SLACK)
    if how is None or agree.sum() < FEWEST_SPOTS or agree.mean() < FEWEST_AGREE:
        return None
    # The slide was measured on the small copy, so make it as big as the film again.
    return CameraMove(float(how[0, 0]), float(how[1, 0]), float(how[0, 2]) / scale, float(how[1, 2]) / scale)
