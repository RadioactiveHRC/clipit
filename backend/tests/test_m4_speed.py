"""Milestone 4: the speed signal on the messy tracks real games give (found in the integration run).

1. YOLO's box wobbles: one frame it cuts off your legs, the next it doesn't, so the box's center
   jumps. Measured every 0.1 s, plain walking looked faster than a real sprint. Speed is now
   measured over half a second: a wobble never adds up, running does.
2. When the track switches people (an anchor fix, or "found again" on someone else), the jump
   between two people is not running and must not become a "Burst of speed".
"""

import math

import pytest

from clipit.plays import raw_speeds, speed_scores
from clipit.tracking import Anchor, TrackPoint, follow
from tests.plays_fakes import box_around, during, make_game
from tests.tracking_fakes import BLUE, RED, centered_box, make_frames, player

TOP = 190.0  # the top of your box (your head) never moves in the flicker test
FULL, CUT = 220.0, 162.0  # box height with your legs, and when YOLO cuts them off


def test_box_flicker_while_walking_is_not_a_burst_of_speed():
    # 40 s of walking at 0.4 body heights/s. In seconds 2-7 YOLO cuts your legs off every other
    # frame (the center jumps 29 px). In seconds 20-22 you really run, at 1.2 body heights/s.
    def x_step(i: int) -> float:
        return 26.4 if during(i, 20, 22) else 8.8  # px per 0.1 s (you are 220 px tall)

    xs = [100.0]
    for i in range(1, 400):
        xs.append(xs[-1] + x_step(i))

    def you(i: int):
        height = CUT if during(i, 2, 7) and i % 2 else FULL
        return (xs[i] - 44, TOP, xs[i] + 44, TOP + height)

    points, frames = make_game(40.0, you)
    scores = speed_scores(points, frames, 40.0)
    assert scores[20:23] == pytest.approx([1.0] * 3, abs=0.01)  # the real sprint is the top speed
    assert max(scores[2:8]) < 0.5  # the flicker is not a "Burst of speed" (it used to score 1.0)


def jogger(i: int, x: float, track_id: int, hist) -> object:
    """Someone jogging back and forth around x (at most 0.8 body heights/s): nobody sprints."""
    return player(centered_box(x + 50 * math.sin(2 * math.pi * i / 40), 300), track_id, hist)


def test_an_anchor_fix_is_not_a_burst_of_speed():
    # The track starts on red A (picked at 2 s). At 30 s the athlete says "no, THAT's me" on blue B,
    # 5 body heights away. The jump from A to B at 30 s must not count as running.
    frames = make_frames(400, lambda i: [jogger(i, 100, 1, RED), jogger(i, 600, 2, BLUE)])
    anchors = [Anchor(2.0, frames[20].people[0].box), Anchor(30.0, frames[300].people[1].box)]
    points = follow(frames, anchors)
    assert points[300].source == "anchor" and points[300].track_id == 2  # the fix really jumped
    raw = raw_speeds(points, frames, 40.0)
    assert max(v for v in raw if v is not None) < 1.0  # it used to read 32 body heights/s
    assert raw[30] is not None  # B's own jogging from the anchor on still counts


def still_points(jump_source: str) -> list[TrackPoint]:
    """Standing still at x=100 for 5 s, then at 5.0 s the track lands 300 px (3 body heights) away."""
    points = []
    for i in range(100):
        t, x = i / 10, (100.0 if i < 50 else 400.0)
        source = jump_source if i == 50 else "tracker"
        points.append(TrackPoint(t, box_around(x, 300), 0.9, 1 if i < 50 else 2, source))
    return points


@pytest.mark.parametrize("source", ["reacquired", "anchor"])
def test_a_track_that_lands_on_someone_else_is_not_speed(source):
    raw = raw_speeds(still_points(source), [], 10.0)
    assert max(v for v in raw if v is not None) == pytest.approx(0.0)  # 6 body heights/s if counted


def test_faster_than_any_human_is_ignored():
    # The tracker itself (no anchor, no reacquisition) moves 1000 px in 0.1 s: 20 body heights/s.
    points = [
        TrackPoint(i / 10, box_around(100.0 if i < 50 else 1100.0, 300), 0.9, 1, "tracker")
        for i in range(100)
    ]
    raw = raw_speeds(points, [], 10.0)
    assert max(v for v in raw if v is not None) == pytest.approx(0.0)


def test_a_lost_moment_in_between_breaks_the_measurement():
    # Lost for one frame at 5.0 s, then seen again 300 px away: we don't know how you got there.
    points = still_points("tracker")
    points[50] = TrackPoint(5.0, None, 0.0, None, "lost")
    raw = raw_speeds(points, [], 10.0)
    assert max(v for v in raw if v is not None) == pytest.approx(0.0)
