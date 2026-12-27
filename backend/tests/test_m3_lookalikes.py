"""Following a player whose teammates wear the same jersey.

Found on real game film: jersey colors say which TEAM somebody is on, not who they are. After losing the
athlete, the tracker used to pick anybody nearby in the same colors, and on a school basketball game that
was the wrong person most of the time. A visible gap the athlete can fix beats a box on a teammate.

"You" are red, id 1, and vanish at frame 10. Everybody's box is 40 px wide.
"""

import pytest

from clipit.tracking import Anchor, follow
from tests.tracking_fakes import BLUE, RED, W, box_at, close_box, make_frames, player

LOST_AT = 10
START = [Anchor(t=0.0, box=box_at(100))]


def you(track_id=1, x=100.0):
    return player(box_at(x), track_id, RED)


def test_a_teammate_standing_next_to_you_is_never_you():
    # The teammate was on screen WITH you, so they can't be you, even an hour later.
    teammate = player(box_at(130), 2, RED)
    frames = make_frames(60, lambda i: [teammate] if i >= LOST_AT else [you(), teammate])
    assert all(p.box is None for p in follow(frames, START)[LOST_AT:])


def test_a_teammate_with_a_new_id_who_shows_up_later_is_not_you():
    # Ids don't last on real film. This teammate (first id 2) walks up 2 seconds later as id 3.
    def people(i):
        if i < LOST_AT:
            return [you(), player(box_at(400), 2, RED)]
        return [player(box_at(110), 3, RED)] if i >= LOST_AT + 20 else []

    assert all(p.box is None for p in follow(make_frames(60, people), START)[LOST_AT:])


@pytest.mark.parametrize("widths_away, found", [(0.8, True), (1.4, False)])
def test_with_teammates_around_you_must_turn_up_where_you_should_be(widths_away, found):
    def people(i):
        teammate = player(box_at(400), 2, RED)
        if i < LOST_AT:
            return [you(), teammate]
        return [teammate, you(3, 100 + widths_away * W)] if i >= LOST_AT + 5 else [teammate]

    points = follow(make_frames(30, people), START)
    assert (points[-1].track_id == 3) is found
    assert (points[-1].box is not None) is found


@pytest.mark.parametrize("teammate_at, found", [(300, False), (400, True)])
def test_somebody_new_is_only_you_if_it_cant_be_the_teammate_who_vanished_too(teammate_at, found):
    # You and a teammate both vanish. 0.6 seconds later one of you is back where you were. From 5 body
    # widths away the teammate could have run there; from 7.5 widths nobody is that fast.
    def people(i):
        if i < LOST_AT:
            return [you(), player(box_at(teammate_at), 2, RED)]
        return [you(3, 100)] if i >= LOST_AT + 5 else []

    assert (follow(make_frames(30, people), START)[-1].box is not None) is found


def test_somebody_who_was_on_screen_with_you_is_never_you_even_if_they_looked_different_then():
    # Player 3 stood in the shade (their red looked brown), so they didn't count as a lookalike.
    teammate = player(box_at(400), 2, RED)

    def people(i):
        if i < LOST_AT:
            return [you(), teammate, player(box_at(150), 3, BLUE)]
        return [teammate, player(box_at(110), 3, RED)]

    assert all(p.box is None for p in follow(make_frames(30, people), START)[LOST_AT:])


def test_an_opponent_next_to_you_changes_nothing():
    # Nobody else wears red here, so red is proof: you are found again, late and further away.
    def people(i):
        opponent = player(box_at(130), 2, BLUE)
        if i < LOST_AT:
            return [you(), opponent]
        return [opponent, you(3, 180)] if i >= LOST_AT + 20 else [opponent]

    points = follow(make_frames(60, people), START)
    assert close_box(points[-1].box, box_at(180)) and points[-1].track_id == 3


def test_two_boxes_on_you_are_not_a_teammate():
    # YOLO sometimes draws two boxes around one person. The second one must not count as a lookalike.
    def people(i):
        if i < LOST_AT:
            return [you(), player(box_at(104), 2, RED)]
        return [you(3, 180)] if i >= LOST_AT + 20 else []

    assert follow(make_frames(60, people), START)[-1].track_id == 3


def test_going_backward_teammates_are_not_you_either():
    # You walk into the picture at frame 20 (picked at frame 25). Before that only a teammate is there.
    teammate = player(box_at(130), 2, RED)
    frames = make_frames(30, lambda i: [teammate, you()] if i >= 20 else [teammate])
    assert all(p.box is None for p in follow(frames, [Anchor(t=2.5, box=box_at(100))])[:20])
