"""The demo game's story: numbers only, so these tests don't draw a film."""

from dataclasses import replace

import numpy as np
import pytest

from clipit.demo import figure, story


def test_curve_goes_through_every_key_point_and_never_past_one():
    times = np.linspace(0, 10, 501)
    curve = story.smooth_curve([0, 2, 5, 10], [100, 300, 300, 50], times)
    assert [round(curve[i]) for i in (0, 100, 250, 500)] == [100, 300, 300, 50]
    assert curve.max() < 300.001 and curve.min() > 49.999


def test_teammates_keep_their_distance_from_you():
    """Two people in the same jersey who cross can swap places for the tracker (a known limit)."""
    staged = story.stage(story.GAME)
    you = staged.actors[story.YOU]
    for name in ("red 7", "red 4"):
        mate = staged.actors[name]
        body_width = (you.height + mate.height) * 0.2
        assert (np.abs(mate.x - you.x) > 2 * body_width).all(), name


@pytest.mark.parametrize("game", [story.GAME, story.ADDED_PLAY])
def test_the_camera_always_shows_you(game):
    staged = story.stage(game)
    place = staged.actors[story.YOU].x - staged.camera
    assert place.min() > 40 and place.max() < story.WIDTH - 40


def test_a_number_reads_the_right_way_round_when_running_left():
    kit = replace(story.KITS[story.YOU], number="7")
    right, left = figure.picture(kit, 3, 2), figure.picture(kit, 3, 2, facing_left=True)
    assert right.shape == left.shape
    assert not np.array_equal(left, right[:, ::-1])  # flipped, except for the number
