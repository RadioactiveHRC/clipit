"""Milestone 4: how exciting is each second of the game? Pure functions: no files, no video, no YOLO.

Every signal is a list with one number per second of the game: entry i covers the time [i, i+1),
so a 20.0 s video has 20 entries and a 20.4 s video has 21. Each number is between 0 and 1.

    speed    a burst of speed: you moved much faster than you usually do in this game
    ball     the ball was close to you
    audio    the crowd got loud (a spike above the usual noise around that moment)
    visible  how much of that second we could see you (from the Milestone 3 track)

combine_scores() mixes them into one "total" per second. plays.py turns the hottest seconds into plays.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Callable, Sequence

import numpy as np

from .geometry import Box, center, iou, nearest_frame_index
from .tracking import SampledFrame, TrackPoint

DEFAULT_WEIGHTS = {"speed": 0.45, "ball": 0.30, "audio": 0.25}
MIN_VISIBLE = 0.5  # seconds where we see you less than half the time count proportionally less

SPEED_BASELINE_SECONDS = 0.5  # speed = how far you got in half a second (see raw_speeds)
MAX_STEP_SECONDS = 1.0  # two sightings further apart than this say nothing about your speed
MAX_HUMAN_SPEED = 8.0  # body heights/s. A sprinter covers about 5; faster means the track jumped
SAME_PERSON_IOU = 0.9  # a detection overlapping your box this much is you, not "someone else"
SPEED_TOP_PERCENTILE = 95  # your fastest 5% of seconds in this game count as a full burst
BALL_REACH_BODY_HEIGHTS = 1.0  # the ball counts as "near you" within one body height of your center

WINDOW_SECONDS = 0.1  # loudness is measured in 0.1 s slices...
FLOOR_DB = -80.0  # ...in dBFS (0 = the loudest sound a file can hold), never below -80
SILENCE_DB = -70.0  # this quiet or quieter is silence, not crowd noise
BASELINE_SECONDS = 10  # "the usual noise" = the median loudness within 10 s either side
FULL_SPIKE_DB = 12.0  # 12 dB above the usual noise (about 4x as loud to our ears) scores 1.0


# --- Seconds ---


def seconds_count(duration: float) -> int:
    """How many per-second entries a video gets: 20.0 s -> 20, 20.4 s -> 21, nothing for 0 s."""
    if not duration > 0:  # also catches NaN
        return 0
    return math.ceil(round(duration, 6))  # round first, so 20.0000000001 still counts as 20


def second_of(t: float, count: int) -> int | None:
    """Which entry time t falls in, or None if it's outside the video. (1e-6 absorbs 2.9999999.)"""
    index = math.floor(t + 1e-6)
    return index if 0 <= index < count else None


def _nearest_frame(frames: Sequence[SampledFrame]) -> Callable[[float], SampledFrame | None]:
    """A lookup: t -> the sampled frame closest in time (None if there are no frames)."""
    ordered = sorted(frames, key=lambda frame: frame.t)
    times = [frame.t for frame in ordered]
    return lambda t: ordered[nearest_frame_index(times, t)] if ordered else None


# --- Visibility ---


def visibility(points: list[TrackPoint], duration: float) -> list[float]:
    """The share of sampled moments in each second where we know where you are (0 if none)."""
    count = seconds_count(duration)
    seen, total = [0] * count, [0] * count
    for point in points:
        index = second_of(point.t, count)
        if index is not None:
            total[index] += 1
            seen[index] += point.box is not None
    return [s / t if t else 0.0 for s, t in zip(seen, total, strict=True)]


# --- Speed ---


def _box_height(box: Box) -> float:
    return box[3] - box[1]


def carried_by_camera(
    spot: tuple[float, float], frames: Sequence[SampledFrame]
) -> tuple[float, float] | None:
    """Where a spot on the ground ends up in the picture after these frames (None if we can't tell).

    camera.py measured every step on the background, so this works with nobody else in the picture.
    """
    for frame in frames:
        if frame.camera is None:
            return None
        spot = frame.camera.point(*spot)
    return spot


def camera_shift(before: SampledFrame, after: SampledFrame, skip_ids: set[int]) -> tuple[float, float]:
    """Plan B, when the background couldn't be measured: the median movement of everyone else.

    When the camera turns, everybody slides across the picture together. Taking the MEDIAN of the
    other players' movement ignores the one or two who really ran. Only people with the same tracker
    id in both frames count, and we need at least 2 of them; otherwise we assume no pan.
    """
    was_at = {p.track_id: center(p.box) for p in before.people if p.track_id is not None}
    moves = []
    for person in after.people:
        if person.track_id in was_at and person.track_id not in skip_ids:
            (x0, y0), (x1, y1) = was_at[person.track_id], center(person.box)
            moves.append((x1 - x0, y1 - y0))
    if len(moves) < 2:
        return 0.0, 0.0
    return float(np.median([m[0] for m in moves])), float(np.median([m[1] for m in moves]))


def _own_ids(first: TrackPoint, second: TrackPoint, frame: SampledFrame) -> set[int]:
    """Your tracker ids, so you are never counted as "someone else" when measuring the pan."""
    ids = {p.track_id for p in (first, second) if p.track_id is not None}
    for person in frame.people:
        if person.track_id is not None and first.box and iou(person.box, first.box) >= SAME_PERSON_IOU:
            ids.add(person.track_id)
    return ids


def _same_person_throughout(run: Sequence[TrackPoint]) -> bool:
    """True if the tracker simply followed you from the first point of `run` to the last.

    A lost point, a "found again" (reacquired) point or a later anchor can mean the track switched
    from someone else to you (or back), and the jump between two people is not running. The first
    point may be an anchor: that's where you marked yourself, and the tracker followed on from there.
    """
    first, rest = run[0], run[1:]
    return (
        all(point.box is not None for point in run)
        and first.source != "reacquired"
        and all(point.source == "tracker" for point in rest)
    )


def _half_second_pairs(points: list[TrackPoint], count: int):
    """(second, a point, the point about half a second later) for every pair we can trust.

    The pair belongs to the second it starts in: "how far did you get in the next half second?"
    """
    ordered = sorted(points, key=lambda p: p.t)
    times = [p.t for p in ordered]
    for i, first in enumerate(ordered):
        later = bisect_left(times, first.t + SPEED_BASELINE_SECONDS - 1e-6)
        index = second_of(first.t, count)
        if index is not None and later < len(ordered) and _same_person_throughout(ordered[i : later + 1]):
            yield index, first, ordered[later]


def raw_speeds(points: list[TrackPoint], frames: list[SampledFrame], duration: float) -> list[float | None]:
    """Your top speed in each second, in body heights per second (None if we never saw you move).

    Measuring in body heights (not pixels) makes a wide shot and a close-up comparable: running
    3 body heights a second is fast whether you are 50 or 300 pixels tall.

    We compare where you are with where you are HALF A SECOND later, not 0.1 s later. YOLO's boxes
    wobble: one frame cuts off your legs, the next doesn't, and the box's center jumps. A wobble
    never adds up, but running does, so over half a second the wobble is 5 times smaller next to
    real running.
    """
    count = seconds_count(duration)
    speeds: list[float | None] = [None] * count
    ordered = sorted(frames, key=lambda frame: frame.t)
    times = [frame.t for frame in ordered]
    for index, first, second in _half_second_pairs(points, count):
        step = second.t - first.t
        height = (_box_height(first.box) + _box_height(second.box)) / 2
        if step > MAX_STEP_SECONDS + 1e-6 or height <= 0:
            continue  # a long gap: we don't know how you got from there to here
        start, end = center(first.box), center(second.box)
        if ordered:
            i, j = nearest_frame_index(times, first.t), nearest_frame_index(times, second.t)
            standing_still = carried_by_camera(start, ordered[i + 1 : j + 1])
            if standing_still is None:
                pan_x, pan_y = camera_shift(ordered[i], ordered[j], _own_ids(first, second, ordered[i]))
                standing_still = start[0] + pan_x, start[1] + pan_y
            start = standing_still
        speed = math.dist(start, end) / height / step
        if speed > MAX_HUMAN_SPEED:
            continue  # faster than anyone can run: the track jumped to someone else
        speeds[index] = speed if speeds[index] is None else max(speeds[index], speed)
    return speeds


def normalize_per_game(values: list[float | None], top: float = SPEED_TOP_PERCENTILE) -> list[float]:
    """Score each value against this game: your median second -> 0, your top 5% -> 1. None -> 0.

    Every player and every camera is different, so "fast" means fast FOR YOU IN THIS GAME.
    """
    known = [v for v in values if v is not None]
    if not known:
        return [0.0] * len(values)
    middle, high = float(np.median(known)), float(np.percentile(known, top))
    if high <= middle:  # you moved the same the whole game: nothing stands out
        return [0.0] * len(values)
    return [0.0 if v is None else float(np.clip((v - middle) / (high - middle), 0.0, 1.0)) for v in values]


def speed_scores(points: list[TrackPoint], frames: list[SampledFrame], duration: float) -> list[float]:
    """0..1 per second: how much faster than usual you moved (camera pans are subtracted)."""
    return normalize_per_game(raw_speeds(points, frames, duration))


# --- Ball ---


def ball_scores(points: list[TrackPoint], frames: list[SampledFrame], duration: float) -> list[float]:
    """0..1 per second: the share of moments we saw you where a ball was within a body height of you."""
    count = seconds_count(duration)
    near, seen = [0] * count, [0] * count
    frame_at = _nearest_frame(frames)
    for point in points:
        index = None if point.box is None else second_of(point.t, count)
        if index is None:
            continue
        seen[index] += 1
        frame = frame_at(point.t)
        reach = BALL_REACH_BODY_HEIGHTS * _box_height(point.box)
        you = center(point.box)
        if frame is not None and any(math.dist(center(b.box), you) <= reach for b in frame.balls):
            near[index] += 1
    return [n / s if s else 0.0 for n, s in zip(near, seen, strict=True)]


# --- Crowd noise ---


def window_size(sample_rate: int) -> int:
    """How many audio samples make one 0.1 s slice."""
    return max(1, round(WINDOW_SECONDS * sample_rate))


def window_loudness(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Loudness of each 0.1 s slice in dBFS (RMS, never below -80). The last slice may be shorter."""
    x = np.nan_to_num(np.asarray(samples, dtype=np.float64).ravel())
    if x.size == 0 or sample_rate <= 0:
        return np.zeros(0)
    starts = np.arange(0, x.size, window_size(sample_rate))
    counts = np.diff(np.append(starts, x.size))
    rms = np.sqrt(np.add.reduceat(x * x, starts) / counts)
    with np.errstate(divide="ignore"):  # log10(0) is -infinity, which the floor turns into -80
        return np.maximum(20 * np.log10(rms), FLOOR_DB)


def loudness_from_windows(window_db: np.ndarray, sample_rate: int, duration: float) -> list[float]:
    """Turn 0.1 s loudness slices into 0..1 "the crowd got loud" scores, one per second."""
    count = seconds_count(duration)
    if count == 0 or len(window_db) == 0 or sample_rate <= 0:
        return [0.0] * count
    # Each second's loudness is its loudest 0.1 s slice: a short roar still counts.
    loudest = np.full(count, FLOOR_DB)
    second = np.arange(len(window_db)) * window_size(sample_rate) // sample_rate
    inside = second < count
    np.maximum.at(loudest, second[inside], np.asarray(window_db)[inside])
    scores = []
    for i in range(count):
        nearby = loudest[max(0, i - BASELINE_SECONDS) : i + BASELINE_SECONDS + 1]
        nearby = nearby[nearby > SILENCE_DB]  # silent stretches would drag "the usual noise" down
        if loudest[i] <= SILENCE_DB or nearby.size == 0:
            scores.append(0.0)
            continue
        spike = loudest[i] - float(np.median(nearby))  # how much louder than usual, in dB
        scores.append(float(np.clip(spike / FULL_SPIKE_DB, 0.0, 1.0)))
    return scores


def loudness_scores(samples: np.ndarray, sample_rate: int, duration: float) -> list[float]:
    """0..1 per second from mono float samples in [-1, 1]. Empty or silent audio -> all zeros."""
    return loudness_from_windows(window_loudness(samples, sample_rate), sample_rate, duration)


# --- Mixing ---


def effective_weights(weights: dict | None = None, has_audio: bool = True) -> dict[str, float]:
    """The weights actually used, adding up to 1. Without sound, speed and ball share all of it."""
    chosen = DEFAULT_WEIGHTS if weights is None else weights
    raw = {name: max(0.0, float(chosen.get(name, 0.0))) for name in DEFAULT_WEIGHTS}
    if not has_audio:
        raw["audio"] = 0.0
    total = sum(raw.values())
    return {name: (value / total if total > 0 else 0.0) for name, value in raw.items()}


def combine_scores(
    speed: list[float],
    ball: list[float],
    audio: list[float],
    visible: list[float],
    weights: dict | None = None,
    has_audio: bool = True,
) -> list[float]:
    """One 0..1 "total" per second: the weighted average of the signals, times how visible you were.

    A play you're not in is not your highlight, so a second where we saw you only 25% of the time
    keeps half its score (25% / MIN_VISIBLE), and one where we never saw you scores 0.
    """
    w = effective_weights(weights, has_audio)
    count = max(len(speed), len(ball), len(visible), len(audio) if has_audio else 0)

    def at(values: list[float], i: int) -> float:
        return float(values[i]) if i < len(values) else 0.0

    totals = []
    for i in range(count):
        mix = w["speed"] * at(speed, i) + w["ball"] * at(ball, i)
        if has_audio:
            mix += w["audio"] * at(audio, i)
        seen = min(1.0, max(0.0, at(visible, i)) / MIN_VISIBLE)
        totals.append(float(np.clip(mix * seen, 0.0, 1.0)))
    return totals
