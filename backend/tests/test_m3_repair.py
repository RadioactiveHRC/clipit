"""Tracking fixes that also repair the few seconds BEFORE the tap (people tap a little late).

The first tests call repair_before_fix() directly with hand-made answers, one per sampled frame,
so each rule is easy to see. The last ones run the whole follow() on fake games where two players
in the same jersey get swapped by the tracker.
"""

import math

import pytest

from clipit.track_repair import MAX_REPAIR_SECONDS, repair_before_fix
from clipit.tracking import Anchor, TrackPoint, follow
from tests.tracking_fakes import RED, SAMPLE_FPS, box_at, close_box, make_frames, player

YOU, LOOKALIKE = 100, 400  # where "you" and another player stand: far apart, so never mixed up


def seen(i: int, x: float, track_id: int = 1, source: str = "tracker") -> TrackPoint:
    return TrackPoint(i / SAMPLE_FPS, box_at(x), 0.9, track_id, source)


def lost(i: int) -> TrackPoint:
    return TrackPoint(i / SAMPLE_FPS, None, 0.0, None, "lost")


def unchanged(after: list, before: list, frames) -> bool:
    return all(after[i] is before[i] for i in frames)


def boxes(points: list) -> list:
    return [p.box for p in points]


def test_a_late_tap_repairs_back_to_where_the_box_jumped():
    # The old track was on you until frame 9, lost you in frame 10, then grabbed a lookalike.
    # The athlete noticed and tapped themselves at frame 20 (one second late).
    points = [seen(i, YOU) for i in range(10)] + [lost(10)] + [seen(i, LOOKALIKE, 2) for i in range(11, 20)]
    points.append(seen(20, YOU, source="anchor"))
    back = [seen(i, YOU) for i in range(21)]  # walking back from the tap stays on you
    before = list(points)

    repair_before_fix(points, back, 0, 20)

    assert unchanged(points, before, range(10))  # up to the last frame where both agreed: untouched
    assert points[10:20] == back[10:20]  # from the jump to the tap: repaired
    assert points[20] is before[20]  # the tap itself is still the anchor


def test_tapping_someone_the_old_track_never_met_leaves_the_past_alone():
    # Not a late fix: the athlete tapped a player far from the one the track followed all along.
    points = [seen(i, YOU) for i in range(20)] + [seen(20, LOOKALIKE, 2, "anchor")]
    back = [seen(i, LOOKALIKE, 2) for i in range(21)]
    before = list(points)
    repair_before_fix(points, back, 0, 20)
    assert points == before


def test_with_no_proof_it_only_fills_frames_where_the_old_track_had_lost_you():
    points = [seen(i, YOU) for i in range(15)] + [lost(i) for i in range(15, 20)]
    points.append(seen(20, LOOKALIKE, 2, "anchor"))
    back = [seen(i, LOOKALIKE, 2) for i in range(21)]
    before = list(points)
    repair_before_fix(points, back, 0, 20)
    assert unchanged(points, before, range(15))  # boxes are never replaced without proof...
    assert boxes(points[15:20]) == boxes(back[15:20])  # ...but holes are filled
    # The box switches person at frame 15, so it is marked "found again": play scoring must not
    # measure that jump as a sprint.
    assert [p.source for p in points[15:20]] == ["reacquired"] + ["tracker"] * 4


def test_the_walk_back_is_only_trusted_until_it_loses_you():
    # A camera cut at frame 18: the old track loses you there; the tap is at frame 20. Walking
    # back from the tap also loses you at the cut (you "jump" across the screen), then finds you
    # again further back, where it agrees with the old track. That agreement is too far to trust.
    points = [seen(i, YOU) for i in range(18)] + [lost(18), lost(19), seen(20, 300, 8, "anchor")]
    back = [seen(i, YOU) for i in range(10)] + [lost(i) for i in range(10, 18)]
    back += [seen(18, 300, 8), seen(19, 300, 8), seen(20, 300, 8, "anchor")]
    before = list(points)
    repair_before_fix(points, back, 0, 20)
    assert unchanged(points, before, range(18))  # frames 10-17 keep their boxes: lost = no evidence
    assert boxes(points[18:20]) == boxes(back[18:20])  # the two frames after the cut get filled
    assert points[18].source == "reacquired"  # the cut is a jump, not running


def test_a_tap_reaches_back_at_most_a_few_seconds():
    # The box jumped 7 seconds before the tap. A tap means "that's me HERE", not "7 s ago", so
    # nothing before the tap changes (tapping closer to the jump repairs it).
    fix = 80
    assert (fix - 10) / SAMPLE_FPS > MAX_REPAIR_SECONDS
    points = [seen(i, YOU) for i in range(10)] + [seen(i, LOOKALIKE, 2) for i in range(10, fix)]
    points.append(seen(fix, YOU, source="anchor"))
    back = [seen(i, YOU) for i in range(fix + 1)]
    before = list(points)
    repair_before_fix(points, back, 0, fix)
    assert points == before


def test_a_tap_never_changes_anything_before_the_previous_fix():
    # Fix 1 at frame 10 (on you), fix 2 at frame 20. Frames 0-9 belong to an earlier part.
    points = [seen(i, LOOKALIKE, 2) for i in range(10)] + [seen(10, YOU, source="anchor")]
    points += [seen(i, LOOKALIKE, 2) for i in range(11, 20)] + [seen(20, YOU, source="anchor")]
    back = [None] * 10 + [seen(i, YOU) for i in range(10, 21)]  # follow() only walks back to frame 10
    before = list(points)
    repair_before_fix(points, back, 10, 20)
    assert unchanged(points, before, range(11))  # the earlier fix itself and everything before it
    assert points[11:20] == back[11:20]  # agreed at the earlier fix, so frames 11-19 are repaired


def test_follow_repairs_a_swap_between_two_lookalikes_who_crossed():
    # Two players in the same red jersey run past each other; one is a step further back (y=160),
    # so their boxes overlap without lining up. As they cross at frame 15 the detector swaps their
    # ids: from frame 16 on, you are id 2 and the other player is id 1.
    def you_x(i: int) -> float:
        return 100 + 6 * i

    def other_x(i: int) -> float:
        return 280 - 6 * i

    def game(i: int):
        you_id, other_id = (1, 2) if i <= 15 else (2, 1)
        return [player(box_at(you_x(i)), you_id, RED), player(box_at(other_x(i), y=160), other_id, RED)]

    frames = make_frames(30, game)
    pick = Anchor(t=0.0, box=box_at(you_x(0)))
    only_pick = follow(frames, [pick])
    assert not close_box(only_pick[25].box, box_at(you_x(25)))  # the swap fooled the tracker

    # At frame 25 the athlete taps themselves. Walking back from there also swaps at the crossing,
    # so the two answers never agree, but they overlap most at the crossing: repair from there.
    points = follow(frames, [pick, Anchor(t=2.5, box=box_at(you_x(25)))])
    for i in range(30):
        assert close_box(points[i].box, box_at(you_x(i))), f"frame {i} is not on you"


@pytest.mark.parametrize("tap", [44, 47, 54])  # right at the jump, 0.3 s late, 1 s late
def test_follow_repairs_a_swap_that_happens_as_two_lookalikes_split(tap):
    # A teammate in the same jersey jogs right beside you for 4 seconds (boxes overlapping, most of
    # all around frame 12), then peels away. The detector swaps your ids as you split, at frame 44:
    # long AFTER the moment you overlapped most. The repair must join the two answers at the swap
    # itself, where the box would otherwise jump, and not at the biggest overlap.
    split = 44

    def you(i: int):
        return box_at(100 + 4 * i, y=100)

    def mate(i: int):
        gap = 22 + 6 * math.sin(i / 4) if i < 40 else 22 + 4 * (i - 40) ** 1.3
        return box_at(100 + 4 * i + gap, y=130)

    def game(i: int):
        you_id, mate_id = (1, 2) if i < split else (2, 1)
        return [player(you(i), you_id, RED), player(mate(i), mate_id, RED)]

    frames = make_frames(70, game)
    pick = Anchor(t=0.0, box=you(0))
    assert not close_box(follow(frames, [pick])[split].box, you(split))  # the swap fooled the tracker

    points = follow(frames, [pick, Anchor(t=tap / SAMPLE_FPS, box=you(tap))])
    for i in range(70):
        assert close_box(points[i].box, you(i)), f"frame {i} is not on you"
