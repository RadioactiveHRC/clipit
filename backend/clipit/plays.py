"""Milestone 4: turn the per-second scores into plays (highlight clips). Pure functions.

The scoring itself (speed, ball, crowd noise, visibility) lives in play_scores.py; every name is
re-exported here so the rest of the code (and the tests) can simply `from clipit.plays import ...`.

How the hottest seconds become plays, in plain words:
1. A second is HOT if its total score is high for this game (top 15%, and at least 0.3).
2. Hot seconds close together (at most 1 quiet second between them) are one moment.
3. Each moment gets 2 s of lead-up before it and 1.5 s after it, so the play makes sense.
4. Plays are 4 to 10 s long: short ones grow, long ones keep their best 10 s.
5. Plays that overlap are joined (if the result is still 10 s or less) or pushed apart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .play_scores import (
    BALL_REACH_BODY_HEIGHTS,
    DEFAULT_WEIGHTS,
    MIN_VISIBLE,
    ball_scores,
    combine_scores,
    effective_weights,
    loudness_from_windows,
    loudness_scores,
    normalize_per_game,
    raw_speeds,
    seconds_count,
    speed_scores,
    visibility,
    window_loudness,
)

__all__ = [
    "BALL_REACH_BODY_HEIGHTS", "DEFAULT_WEIGHTS", "HOT_PERCENTILE", "MAX_PLAYS", "MAX_PLAYS_LONG",
    "MAX_PLAY_SECONDS", "MERGE_GAP_SECONDS", "MIN_HOT_SCORE", "MIN_PLAY_SECONDS", "MIN_VISIBLE",
    "PAD_AFTER_SECONDS", "PAD_BEFORE_SECONDS", "PlayWindow", "ball_scores", "carry_over", "combine_scores",
    "effective_weights", "find_plays", "hot_threshold", "loudness_from_windows", "loudness_scores",
    "most_plays", "normalize_per_game", "raw_speeds", "reasons_for", "seconds_count", "speed_scores",
    "visibility", "window_loudness",
]  # fmt: skip

MIN_PLAY_SECONDS = 4.0  # shorter than this and a recruiter can't tell what happened
MAX_PLAY_SECONDS = 10.0  # longer than this and it stops being a highlight
PAD_BEFORE_SECONDS = 2.0  # lead-up before the action starts...
PAD_AFTER_SECONDS = 1.5  # ...and a moment after it, so the play makes sense
MERGE_GAP_SECONDS = 1.0  # hot seconds with at most 1 quiet second between them are one moment
MAX_PLAYS = 12  # a dozen plays to choose from is enough for a short film...
SECONDS_PER_PLAY = 180  # ...a longer one gets a play for every 3 minutes...
MAX_PLAYS_LONG = 30  # ...but nobody wants to go through more than this
MIN_HOT_SCORE = 0.3  # a second must score at least this to be hot, even in a dull game...
HOT_PERCENTILE = 85  # ...and be in this game's top 15%

REASON_TEXT = {"speed": "Burst of speed", "ball": "Ball near you", "audio": "Crowd got loud"}
REASON_MIN = 0.5  # a signal this strong at the peak second is worth telling the athlete about
SAME_PLAY_OVERLAP = 0.5  # a new play sharing half of an old one is the same moment (keeps your decision)


@dataclass
class PlayWindow:
    start: float  # seconds into the game film
    end: float
    peak_t: float  # the start of the play's best second
    score: float  # that second's total score, 0..1


def hot_threshold(totals: list[float]) -> float:
    """The score a second needs to be hot: this game's top 15%, but never below MIN_HOT_SCORE."""
    if len(totals) == 0:
        return MIN_HOT_SCORE
    return max(MIN_HOT_SCORE, float(np.percentile(np.asarray(totals, dtype=float), HOT_PERCENTILE)))


def _groups(hot: list[int]) -> list[tuple[int, int]]:
    """Rule 2: (first, last) hot second of each moment. A gap of 1 quiet second still joins them."""
    groups: list[list[int]] = []
    for second in hot:
        if groups and second - groups[-1][1] - 1 <= MERGE_GAP_SECONDS:
            groups[-1][1] = second
        else:
            groups.append([second, second])
    return [(first, last) for first, last in groups]


def _grow(start: float, end: float, min_len: float, duration: float) -> tuple[float, float]:
    """Rule 4: stretch a short window equally on both sides; a side that hits the edge of the video
    gives its share to the other side. A video shorter than min_len becomes one whole window."""
    if duration <= min_len:
        return 0.0, duration
    missing = min_len - (end - start)
    if missing <= 0:
        return start, end
    start, end = start - missing / 2, end + missing / 2
    if start < 0:
        start, end = 0.0, end - start
    if end > duration:
        start, end = start - (end - duration), duration
    return max(0.0, start), end


def _covered(start: float, end: float, count: int) -> range:
    """The seconds a window touches (second i covers [i, i+1)), inside the video."""
    return range(max(0, math.floor(start + 1e-6)), min(count, math.ceil(end - 1e-6)))


def _best_part(start: float, end: float, max_len: float, totals: list[float]) -> tuple[float, float]:
    """Rule 5: the max_len-long piece (starting on a whole second) with the highest total score.
    Ties go to the earliest piece."""
    first, last = math.ceil(start - 1e-6), math.floor(end - max_len + 1e-6)
    if first > last:  # no whole-second start fits: keep the beginning
        return start, start + max_len
    best, best_sum = first, -1.0
    for s in range(first, last + 1):
        piece = sum(totals[i] for i in _covered(s, s + max_len, len(totals)))
        if piece > best_sum + 1e-9:
            best, best_sum = s, piece
    return float(best), float(best + max_len)


def _separate(windows: list[list[float]], min_len: float, max_len: float) -> list[list[float]]:
    """Rule 6: join overlapping windows if the result is at most max_len long; otherwise the later
    one starts where the earlier one ends, and is dropped if that leaves it shorter than min_len."""
    result: list[list[float]] = []
    for start, end in sorted(windows):
        if result and start < result[-1][1] - 1e-9:
            previous = result[-1]
            if max(end, previous[1]) - previous[0] <= max_len + 1e-9:
                previous[1] = max(end, previous[1])
                continue
            start = previous[1]
            if end - start < min_len - 1e-9:
                continue
        result.append([start, end])
    return result


def most_plays(duration: float) -> int:
    """How many plays to suggest for a film this long: 12 up to 36 minutes, 30 from 90 minutes on."""
    return min(max(MAX_PLAYS, int(duration // SECONDS_PER_PLAY)), MAX_PLAYS_LONG)


def find_plays(
    totals: list[float],
    duration: float,
    *,
    threshold: float | None = None,
    min_len: float = MIN_PLAY_SECONDS,
    max_len: float = MAX_PLAY_SECONDS,
    pad_before: float = PAD_BEFORE_SECONDS,
    pad_after: float = PAD_AFTER_SECONDS,
    max_plays: int | None = None,
) -> list[PlayWindow]:
    """The best plays, best first. See the rules in this file's docstring (numbered in the helpers)."""
    count = min(len(totals), seconds_count(duration))
    if count == 0:
        return []
    totals = [float(v) for v in totals[:count]]
    # Rule 8 rounds times to 0.1 s, so here the film ends at its last 0.1 s mark (a 30.06 s film
    # ends at 30.0). Otherwise a play at the very end could end at 30.1 s, after the film.
    film_end = math.floor(duration * 10 + 1e-6) / 10
    # Rule 1: hot seconds.
    limit = hot_threshold(totals) if threshold is None else threshold
    hot = [i for i, total in enumerate(totals) if total >= limit]
    windows = []
    for first, last in _groups(hot):
        # Rule 3: lead-up before, a moment after, never past the start or end of the film.
        start = max(0.0, first - pad_before)
        end = min(film_end, last + 1 + pad_after)
        start, end = _grow(start, end, min_len, film_end)
        if end - start > max_len + 1e-9:
            start, end = _best_part(start, end, max_len, totals)
        windows.append([start, end])
    plays = []
    for start, end in _separate(windows, min_len, max_len):
        # Rule 7: a play is as good as its best second (the earliest one if several tie).
        seconds = list(_covered(start, end, count))
        if not any(totals[i] >= limit for i in seconds):
            continue  # only the film's last sliver (after its last 0.1 s mark) was hot: no play
        peak = max(seconds, key=lambda i: (totals[i], -i))
        plays.append(PlayWindow(round(start, 1), round(end, 1), float(peak), totals[peak]))
    # Rule 8: best first (earlier first on a tie), and not more than somebody wants to go through.
    plays.sort(key=lambda p: (-p.score, p.start))
    return plays[: most_plays(duration) if max_plays is None else max_plays]


# --- Turning windows into the plays the athlete reviews ---


def reasons_for(breakdown: dict[str, float]) -> list[str]:
    """Plain-English reasons, from the signals at the peak second (only the strong ones)."""
    return [text for name, text in REASON_TEXT.items() if breakdown.get(name, 0.0) >= REASON_MIN]


def _overlap_share(a: dict, b: dict) -> float:
    """How much two {start, end} spans overlap, as a share of the shorter one."""
    shared = min(a["end"], b["end"]) - max(a["start"], b["start"])
    shorter = min(a["end"] - a["start"], b["end"] - b["start"])
    return shared / shorter if shared > 0 and shorter > 0 else 0.0


def _decided(play: dict) -> bool:
    """True if the athlete approved, rejected or trimmed this play."""
    trimmed = (play["start"], play["end"]) != (play["original"]["start"], play["original"]["end"])
    return play["status"] != "pending" or trimmed


def carry_over(new_plays: list[dict], old_plays: list[dict]) -> list[dict]:
    """Finding plays again keeps your decisions: a new play that covers the same moment as an old
    play you approved, rejected or trimmed (sharing at least half of it) gets that status and trim.
    Each old play is used once; new plays are matched best first."""
    unused = [play for play in old_plays if _decided(play)]
    for play in new_plays:
        if not unused:
            break
        match = max(unused, key=lambda old: _overlap_share(play["original"], old["original"]))
        if _overlap_share(play["original"], match["original"]) < SAME_PLAY_OVERLAP:
            continue
        unused.remove(match)
        play["status"] = match["status"]
        if (match["start"], match["end"]) != (match["original"]["start"], match["original"]["end"]):
            play["start"], play["end"] = match["start"], match["end"]
    return new_plays
