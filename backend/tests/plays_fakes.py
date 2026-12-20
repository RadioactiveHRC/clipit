"""Fake tracks, fake detections and fake audio for the Milestone 4 play-finding tests.

No video, no YOLO, no ffmpeg: every test builds exactly the game it needs by hand, so we know the
right answer before we ask clipit.plays for it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from clipit.tracking import Person, SampledFrame, TrackPoint

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in video pixels

SAMPLES_PER_SECOND = 10  # the real track has one point every 0.1 s
SAMPLE_RATE = 16000  # audio samples per second, the same rate the ffmpeg extraction uses
PLAYER_ID = 1  # the tracker id of "our" player in these fake games


def sample_time(i: int) -> float:
    """Time of sample i. Samples sit in the MIDDLE of each 0.1 s slot (0.05, 0.15, 0.25, ...) so no
    sample lands exactly on a whole second and there is no doubt which second it belongs to."""
    return (i + 0.5) / SAMPLES_PER_SECOND


def during(i: int, first_second: int, last_second: int) -> bool:
    """True if sample i falls inside seconds first_second..last_second (both included)."""
    return first_second * SAMPLES_PER_SECOND <= i < (last_second + 1) * SAMPLES_PER_SECOND


def box_around(cx: float, cy: float, height: float = 100.0, width: float | None = None) -> Box:
    """A box centered on (cx, cy). People are 0.4 times as wide as they are tall unless told otherwise."""
    w = height * 0.4 if width is None else width
    return (cx - w / 2, cy - height / 2, cx + w / 2, cy + height / 2)


def someone(box: Box, track_id: int | None) -> Person:
    return Person(box=box, conf=0.9, track_id=track_id, hist=None)


def ball_at(cx: float, cy: float) -> Person:
    """A 20 x 20 px ball centered on (cx, cy). Balls have no tracker id and no jersey colors."""
    return Person(box=box_around(cx, cy, height=20.0, width=20.0), conf=0.8, track_id=None, hist=None)


def walk(count: int, start_x: float, step: Callable[[int], float]) -> list[float]:
    """x positions for samples 0..count-1. step(i) is how many pixels we move from sample i-1 to i."""
    xs = [start_x]
    for i in range(1, count):
        xs.append(xs[-1] + step(i))
    return xs


def make_game(
    seconds: float,
    player_box: Callable[[int], Box | None],
    others: Callable[[int], list[Person]] | None = None,
    balls: Callable[[int], list[Person]] | None = None,
) -> tuple[list[TrackPoint], list[SampledFrame]]:
    """A fake game: one track point and one sampled frame every 0.1 s, at the same times.

    player_box(i) is where our player is in sample i (None = the tracker lost them).
    others(i) lists everyone else YOLO saw; balls(i) lists the balls. Like real detections, our
    player is also one of the people in each frame where they were found.
    """
    points: list[TrackPoint] = []
    frames: list[SampledFrame] = []
    for i in range(round(seconds * SAMPLES_PER_SECOND)):
        t = sample_time(i)
        box = player_box(i)
        people: list[Person] = []
        if box is None:
            points.append(TrackPoint(t=t, box=None, conf=0.0, track_id=None, source="lost"))
        else:
            points.append(TrackPoint(t=t, box=box, conf=0.9, track_id=PLAYER_ID, source="tracker"))
            people.append(someone(box, PLAYER_ID))
        people += others(i) if others else []
        frames.append(SampledFrame(t=t, people=people, balls=balls(i) if balls else []))
    return points, frames


def hot_totals(seconds: int, hot: dict[int, float], base: float = 0.0) -> list[float]:
    """A per-second totals list that is `base` everywhere except the seconds listed in `hot`."""
    totals = [base] * seconds
    for second, value in hot.items():
        totals[second] = value
    return totals


def noise(seconds: float, amplitude: float, seed: int = 0) -> np.ndarray:
    """Steady crowd-like hiss: random samples whose loudness (RMS) is about `amplitude`."""
    rng = np.random.default_rng(seed)
    samples = rng.standard_normal(round(seconds * SAMPLE_RATE)) * amplitude
    return np.clip(samples, -1.0, 1.0).astype(np.float32)


def with_burst(samples: np.ndarray, start: float, end: float, amplitude: float, seed: int = 99) -> np.ndarray:
    """A copy of `samples` where the time from `start` to `end` seconds is replaced by louder noise."""
    out = samples.copy()
    a, b = round(start * SAMPLE_RATE), round(end * SAMPLE_RATE)
    out[a:b] = noise((b - a) / SAMPLE_RATE, amplitude, seed)
    return out
