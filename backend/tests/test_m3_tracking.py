"""Milestone 3: tests for the pure tracking building blocks in clipit/tracking.py.

These were written from the design spec alone (not from the code), so they check WHAT the tracker
must do, not HOW it does it. Nothing here opens a video or runs YOLO: every "player" is a
hand-made box plus a hand-made 24-bin jersey-color histogram. The whole-game follow() tests
are in test_m3_follow.py; the fake players both files use are in tracking_fakes.py.
"""

import json
import math

import cv2
import numpy as np
import pytest

from clipit.tracking import (
    MAX_LOST_SECONDS,
    MIN_COLOR_SIMILARITY,
    RADIUS_GROWTH_PER_SECOND,
    SEARCH_RADIUS_BOX_WIDTHS,
    Person,
    TrackPoint,
    color_similarity,
    iou,
    reacquire,
    summarize,
    torso_histogram,
)
from tests.tracking_fakes import (
    BINS,
    BLUE,
    GREEN,
    MOSTLY_RED,
    RED,
    RED_AND_WHITE,
    SAMPLE_FPS,
    H,
    W,
    box_at,
    centered_box,
    player,
)


def test_tuning_constants_are_sensible():
    assert SEARCH_RADIUS_BOX_WIDTHS > 0 and RADIUS_GROWTH_PER_SECOND > 0
    assert 0 < MIN_COLOR_SIMILARITY < 1
    assert MAX_LOST_SECONDS > 0


# --- iou: how much two boxes overlap (shared area / total area) ---


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ((0, 0, 10, 10), (0, 0, 10, 10), 1.0),  # identical
        ((0, 0, 10, 10), (20, 20, 30, 30), 0.0),  # far apart
        ((0, 0, 10, 10), (5, 0, 15, 10), 50 / 150),  # half overlap: shares 50 of 150 px²
        ((0, 0, 10, 10), (2, 2, 4, 4), 4 / 100),  # a small box inside a big one
        ((0, 0, 10, 10), (10, 0, 20, 10), 0.0),  # touching edges share no area
        ((0, 0, 10, 10), (10, 10, 20, 20), 0.0),  # touching corners
    ],
)
def test_iou_known_values(a, b, expected):
    assert iou(a, b) == pytest.approx(expected)
    assert iou(b, a) == pytest.approx(expected)  # order doesn't matter


@pytest.mark.parametrize("flat", [(5, 5, 5, 5), (0, 0, 10, 0), (3, 0, 3, 10)])
def test_iou_zero_area_boxes_give_zero_without_crashing(flat):
    # A box with no area can't overlap anything, and must not cause a divide-by-zero.
    assert iou(flat, (0, 0, 10, 10)) == 0.0
    assert iou(flat, flat) == 0.0


# --- color_similarity: 1 = same jersey colors, 0 = nothing in common ---


@pytest.mark.parametrize("hist", [RED, BLUE, MOSTLY_RED, RED_AND_WHITE])
def test_color_similarity_identical_jerseys_score_one(hist):
    assert color_similarity(hist, list(hist)) == pytest.approx(1.0, abs=0.01)


def test_color_similarity_jerseys_with_no_shared_colors_score_zero():
    assert color_similarity(RED, BLUE) == pytest.approx(0.0, abs=0.01)
    assert color_similarity(GREEN, RED_AND_WHITE) == pytest.approx(0.0, abs=0.01)


def test_color_similarity_partial_matches_are_in_between_and_symmetric():
    for h1, h2 in [(RED, MOSTLY_RED), (RED, RED_AND_WHITE), (MOSTLY_RED, RED_AND_WHITE)]:
        score = color_similarity(h1, h2)
        assert 0.0 < score < 1.0
        assert color_similarity(h2, h1) == pytest.approx(score)
    # Mostly-red is a better match for red than half-red, which beats blue.
    assert (
        color_similarity(RED, MOSTLY_RED) > color_similarity(RED, RED_AND_WHITE) > color_similarity(RED, BLUE)
    )


def test_color_similarity_missing_histogram_scores_zero():
    assert color_similarity(None, RED) == 0.0
    assert color_similarity(RED, None) == 0.0
    assert color_similarity(None, None) == 0.0


def test_color_similarity_empty_histogram_never_counts_as_a_match():
    # torso_histogram gives all zeros when there are no pixels. That means "no color info",
    # so it must never pass the color check (and must not produce NaN).
    empty = [0.0] * BINS
    for other in (RED, empty):
        score = color_similarity(empty, other)
        assert math.isfinite(score) and 0.0 <= score < MIN_COLOR_SIMILARITY


# --- torso_histogram: the jersey color of one detected person ---

SHIRT_BOX = (60.0, 20.0, 160.0, 220.0)  # a player 100 px wide and 200 px tall
BGR = {
    "red": (0, 0, 255),
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
    "yellow": (0, 255, 255),
    "magenta": (255, 0, 255),
    "cyan": (255, 255, 0),
}


def player_picture(shirt: str, head: str = "yellow", legs: str = "green", sides: str = "cyan") -> np.ndarray:
    """A 240x240 picture of one player standing in SHIRT_BOX, painted in flat colors.

    Top 10% of the box is the head, 10%-70% the shirt, 70%-100% the legs, and the outer 10% on
    each side is arms/background. The spec's torso area (20%-55% down, middle 60% across) sits
    well inside the shirt, so a good histogram only "sees" the shirt color.
    """
    image = np.zeros((240, 240, 3), dtype=np.uint8)
    image[20:220, 60:160] = BGR[sides]
    image[20:40, 70:150] = BGR[head]
    image[40:160, 70:150] = BGR[shirt]
    image[160:220, 70:150] = BGR[legs]
    return image


def test_torso_histogram_has_24_bins_that_add_up_to_one():
    hist = torso_histogram(player_picture("red"), SHIRT_BOX)
    assert len(hist) == BINS
    assert all(v >= 0 for v in hist)
    assert sum(hist) == pytest.approx(1.0, abs=0.02)  # L1-normalized (allowing for rounding)


def test_torso_histogram_same_shirt_matches_even_with_different_head_and_legs():
    a = torso_histogram(player_picture("red", head="yellow", legs="green", sides="cyan"), SHIRT_BOX)
    b = torso_histogram(player_picture("red", head="blue", legs="magenta", sides="green"), SHIRT_BOX)
    assert color_similarity(a, b) > 0.9


@pytest.mark.parametrize("hue", range(0, 180, 5))
def test_torso_histogram_any_shirt_still_looks_like_itself_in_other_light(hue):
    """A little more sun moves the hue by a few steps. That must not matter more for red than for blue."""

    def shirt(hue):
        plain = np.full((100, 40, 3), (hue % 180, 200, 200), np.uint8)
        return torso_histogram(cv2.cvtColor(plain, cv2.COLOR_HSV2BGR), (0, 0, 40, 100))

    for change in (-4, 4):
        assert color_similarity(shirt(hue), shirt(hue + change)) > 0.65
    assert color_similarity(shirt(hue), shirt(hue + 25)) < 0.4  # but red is not orange


def test_torso_histogram_different_shirts_do_not_match():
    # Same head, legs and sides: only the shirt differs, and the shirt is what counts.
    red = torso_histogram(player_picture("red"), SHIRT_BOX)
    blue = torso_histogram(player_picture("blue"), SHIRT_BOX)
    assert color_similarity(red, blue) < 0.3


@pytest.mark.parametrize(
    "box",
    [
        (200.0, 100.0, 300.0, 300.0),  # hangs off the right and bottom edges
        (-50.0, -80.0, 40.0, 120.0),  # hangs off the left and top edges
        (100.0, 100.0, 103.0, 103.0),  # tiny: 3x3 pixels
        (100.0, 100.0, 101.0, 101.0),  # tinier: 1x1 pixel
        (60.4, 20.7, 159.6, 219.2),  # fractional pixel coordinates
    ],
)
def test_torso_histogram_awkward_boxes_do_not_crash(box):
    hist = torso_histogram(player_picture("red"), box)
    assert len(hist) == BINS
    assert all(math.isfinite(v) and v >= 0 for v in hist)
    total = sum(hist)
    assert total == pytest.approx(1.0, abs=0.02) or total == 0.0  # normalized, or empty


@pytest.mark.parametrize(
    "box",
    [
        (300.0, 300.0, 400.0, 400.0),  # completely outside the picture
        (-100.0, 0.0, -10.0, 100.0),  # completely off the left edge
        (100.0, 50.0, 100.0, 150.0),  # zero width
        (100.0, 50.0, 140.0, 50.0),  # zero height
    ],
)
def test_torso_histogram_with_no_pixels_is_all_zeros(box):
    hist = torso_histogram(player_picture("red"), box)
    assert len(hist) == BINS and all(v == 0 for v in hist)


# --- reacquire: pick who (if anyone) is our lost player ---

LAST_BOX = centered_box(220.0, 150.0)  # where our player was last seen
LAST_CX, LAST_CY = 220.0, 150.0


def candidate_at(dx: float, track_id: int, hist, height: float = H) -> Person:
    """A detected person whose center is `dx` pixels right of the last known center."""
    return player(centered_box(LAST_CX + dx, LAST_CY, W, height), track_id, hist)


def search_radius(seconds_lost: float) -> float:
    """The spec's search radius in pixels for our 40 px wide player (before any cap)."""
    return (SEARCH_RADIUS_BOX_WIDTHS + RADIUS_GROWTH_PER_SECOND * seconds_lost) * W


def test_reacquire_with_no_candidates_returns_none():
    assert reacquire(LAST_BOX, RED, [], seconds_lost=0.5) is None


def test_reacquire_picks_the_nearest_candidate_in_the_same_jersey():
    near = candidate_at(0.3 * W, 11, RED)
    far = candidate_at(-1.0 * W, 12, RED)
    found = reacquire(LAST_BOX, RED, [far, near], seconds_lost=0.5)  # list order must not matter
    assert found is not None and found.track_id == 11


def test_reacquire_rejects_a_closer_player_in_a_different_jersey():
    wrong_jersey = candidate_at(0.1 * W, 11, BLUE)
    right_jersey = candidate_at(1.0 * W, 12, RED)
    found = reacquire(LAST_BOX, RED, [wrong_jersey, right_jersey], seconds_lost=0.5)
    assert found is not None and found.track_id == 12
    # With only the wrong jersey around, nobody is picked.
    assert reacquire(LAST_BOX, RED, [wrong_jersey], seconds_lost=0.5) is None


def test_reacquire_prefers_the_better_color_match_at_equal_distance():
    exact = candidate_at(-0.5 * W, 11, RED)
    close = candidate_at(0.5 * W, 12, MOSTLY_RED)
    found = reacquire(LAST_BOX, RED, [close, exact], seconds_lost=0.5)
    assert found is not None and found.track_id == 11


def test_reacquire_does_not_trust_a_candidate_with_no_color():
    no_color = Person(box=LAST_BOX, conf=0.9, track_id=11, hist=None)
    assert reacquire(LAST_BOX, RED, [no_color], seconds_lost=0.5) is None


def test_reacquire_search_radius_grows_the_longer_the_player_is_lost():
    soon = 0.1  # lost for one sampled frame
    later = min(soon + 1.0, MAX_LOST_SECONDS)  # a second later (not past the give-up time)
    # Halfway between the small and the grown radius: too far at first, close enough later.
    same_jersey = candidate_at((search_radius(soon) + search_radius(later)) / 2, 11, RED)
    assert reacquire(LAST_BOX, RED, [same_jersey], seconds_lost=soon) is None
    found = reacquire(LAST_BOX, RED, [same_jersey], seconds_lost=later)
    assert found is not None and found.track_id == 11


@pytest.mark.parametrize("height_ratio, accepted", [(4.0, False), (0.25, False), (1.25, True), (0.8, True)])
def test_reacquire_rejects_wildly_different_box_sizes(height_ratio, accepted):
    # Same spot, same jersey, but a box 4x taller (or 4x shorter) is not our player.
    candidate = player(centered_box(LAST_CX, LAST_CY, W, H * height_ratio), 11, RED)
    found = reacquire(LAST_BOX, RED, [candidate], seconds_lost=0.5)
    assert (found is not None) == accepted


def test_reacquire_skips_excluded_track_ids():
    # Id 11 already belongs to someone else, so the next best match (id 12) wins.
    near = candidate_at(0.3 * W, 11, RED)
    far = candidate_at(1.0 * W, 12, RED)
    found = reacquire(LAST_BOX, RED, [near, far], seconds_lost=0.5, exclude_track_ids={11})
    assert found is not None and found.track_id == 12
    assert reacquire(LAST_BOX, RED, [near, far], seconds_lost=0.5, exclude_track_ids={11, 12}) is None


# --- summarize: the numbers shown under the track ---

CODES = {"A": "anchor", "T": "tracker", "R": "reacquired", ".": "lost"}


def track_from(code: str) -> list[TrackPoint]:
    """Build a track from a short code, one letter per 0.1 s:
    A = anchor, T = tracker, R = reacquired, . = lost (no box)."""
    points = []
    for i, letter in enumerate(code):
        lost = letter == "."
        points.append(
            TrackPoint(
                t=i / SAMPLE_FPS,
                box=None if lost else box_at(100),
                conf=0.0 if lost else 0.9,
                track_id=None if lost else 1,
                source=CODES[letter],
            )
        )
    return points


def test_summarize_coverage_is_the_fraction_of_points_with_a_box():
    assert summarize(track_from("ATTT..TTTT"))["coverage"] == pytest.approx(0.8)
    assert summarize(track_from("ATRT"))["coverage"] == pytest.approx(1.0)
    assert summarize(track_from("...."))["coverage"] == pytest.approx(0.0)


def test_summarize_counts_each_separate_reacquisition():
    assert summarize(track_from("AT.RT..RT"))["reacquisitions"] == 2
    assert summarize(track_from("ATTT"))["reacquisitions"] == 0


def test_summarize_counts_a_run_of_reacquired_points_once():
    # Our reading of the spec: "reacquisitions" counts how many TIMES the player was found again,
    # so a run of back-to-back "reacquired" points (RRR) is one re-acquisition, not three.
    assert summarize(track_from("AT.RRRT..RRT"))["reacquisitions"] == 2


def test_summarize_lost_segments_merge_back_to_back_lost_points():
    segments = summarize(track_from("AT...TT..T"))["lost_segments"]
    assert len(segments) == 2
    (start1, end1), (start2, end2) = segments
    # A segment starts at its first lost point. It ends at its last lost point, or at the moment
    # the player is seen again (0.1 s later): either reading is fine.
    assert start1 == pytest.approx(0.2) and 0.4 - 1e-6 <= end1 <= 0.5 + 1e-6
    assert start2 == pytest.approx(0.7) and 0.8 - 1e-6 <= end2 <= 0.9 + 1e-6


def test_summarize_single_frame_and_end_of_game_lost_segments():
    segments = summarize(track_from("A.TT..."))["lost_segments"]
    assert [round(start, 6) for start, _ in segments] == [0.1, 0.4]
    assert all(start <= end for start, end in segments)
    assert len(summarize(track_from("ATTRT"))["lost_segments"]) == 0


def test_summarize_empty_track_and_plain_json():
    empty = summarize([])  # no frames at all: no divide-by-zero
    assert empty["coverage"] == 0.0 and empty["reacquisitions"] == 0 and len(empty["lost_segments"]) == 0
    json.dumps(summarize(track_from("AT.RT..")))  # it goes straight into track.json
