"""When the athlete fixes the track, how far BACK should the fix reach?

The problem: people notice the box is on the wrong player a second or two AFTER it jumped, so they
pause and tap themselves a little late. Following forward from that tap fixes everything after it,
but the few seconds between "the box jumped" and "I tapped" would stay wrong.

So follow() also walks BACKWARD from every fix (who was the tapped player a moment earlier?) and
lets repair_before_fix() decide which of those earlier frames should take that answer.

The idea: if the old track and the backward walk agree (or at least touch) somewhere before the tap,
the old track went wrong somewhere after that. We join the old track to the tap's answer at the
moment where that join is SMOOTHEST, because a real athlete never teleports.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

from .geometry import center, iou

if TYPE_CHECKING:  # only for type hints; tracking.py imports this file, so no import at runtime
    from .tracking import TrackPoint

MAX_REPAIR_SECONDS = 5.0  # a tap means "that's me HERE", so it reaches back at most this far
SAME_PERSON_IOU = 0.5  # both walks pick boxes from the same detections, so "same person" = big overlap


def repair_before_fix(
    points: list[TrackPoint | None],
    back: list[TrackPoint | None],
    previous: int,
    fix: int,
) -> None:
    """Copy the backward answer into `points` for the frames just before a fix that it should repair.

    points[previous + 1 : fix]  the track as followed FORWARD from the previous anchor (maybe wrong)
    back[previous + 1 : fix]    the track followed BACKWARD from the fix (who the tapped player was)
    Both lists hold one TrackPoint per sampled frame (about 10 per second). A point's .box is None
    when the athlete was lost in that frame, and .t is its time in seconds.
    Change `points` in place; frames left alone keep the forward answer.
    back[previous : fix + 1] is always filled in (the walk goes all the way to the previous anchor).
    """
    # The walk back from the tap is only trusted while it keeps seeing the athlete, near the tap.
    # (Once it loses them, e.g. at a camera cut, anything it finds further back is a guess.)
    fix_t = back[fix].t
    trusted = []
    for i in range(fix - 1, previous - 1, -1):
        if back[i].box is None or fix_t - back[i].t > MAX_REPAIR_SECONDS:
            break
        trusted.append(i)
    if not trusted:
        return

    # Did the two answers ever agree (same box), or at least touch (two lookalikes side by side)?
    agreed = next((i for i in trusted if _overlap(points[i], back[i]) >= SAME_PERSON_IOU), None)
    touched = any(_overlap(points[i], back[i]) > 0 for i in trusted)

    if agreed is None and not touched:
        # 1. Never even close: the athlete tapped a different player, so nothing shows the old track
        #    was wrong. Keep its answers, and only fill frames where it had lost the athlete.
        for i in trusted:
            if not _has_box(points[i]):
                points[i] = back[i]
    else:
        # 2. The old track went wrong after the last frame they agreed (or anywhere in the stretch,
        #    if two lookalikes only touched). Keep the old answers up to frame `join` and the tap's
        #    answers after it, picking the join with the smallest jump. min() keeps the join nearest
        #    the tap on a tie, so we never change more than we need to.
        lowest = max(agreed if agreed is not None else trusted[-1] - 1, previous)
        joins = [c for c in range(fix - 1, lowest - 1, -1) if _has_box(points[c])]
        if not joins:
            return
        join = min(joins, key=lambda c: math.dist(center(points[c].box), center(back[c + 1].box)))
        points[join + 1 : fix] = back[join + 1 : fix]
    _mark_switches(points, trusted[-1], fix)


def _overlap(a: TrackPoint | None, b: TrackPoint | None) -> float:
    """How much the two answers' boxes overlap (0 when either answer is "lost")."""
    if not _has_box(a) or not _has_box(b):
        return 0.0
    return iou(a.box, b.box)


def _has_box(point: TrackPoint | None) -> bool:
    return point is not None and point.box is not None


def _mark_switches(points: list[TrackPoint | None], start: int, stop: int) -> None:
    """Where old and new answers meet, the box may switch between two people. Mark those frames
    "reacquired" (found again), so play scoring never measures that jump as running."""
    for i in range(max(start, 1), stop):
        before, here = points[i - 1], points[i]
        switched = _has_box(before) and _has_box(here) and here.track_id != before.track_id
        if switched and here.source == "tracker":
            points[i] = replace(here, source="reacquired")
