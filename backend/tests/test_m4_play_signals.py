"""Milestone 4: tests for the per-second signals that say how exciting each second of the game is.

Written from the design spec alone (not from the code). Every list has one entry per second
(entry i covers [i, i+1)), so a 20.0 s video gives 20 entries and a 20.4 s video gives 21.

- visibility: how often we could see our player in that second.
- speed: a burst of running, measured in body heights per second (so near and far players compare),
  with camera pans removed.
- ball: how often the ball was close to our player.
- audio: how much louder that second is than the seconds around it (the crowd got loud).
- combine: the weighted mix of all of the above.
"""

import math

import numpy as np
import pytest

from clipit.plays import (
    ball_scores,
    combine_scores,
    loudness_scores,
    speed_scores,
    visibility,
)
from clipit.tracking import SampledFrame, TrackPoint
from tests.plays_fakes import (
    SAMPLE_RATE,
    SAMPLES_PER_SECOND,
    ball_at,
    box_around,
    during,
    make_game,
    noise,
    sample_time,
    someone,
    walk,
    with_burst,
)

STILL = box_around(300, 300)  # a player standing still, 100 px tall, centered at (300, 300)


def in_range(scores: list[float]) -> bool:
    return all(0.0 <= s <= 1.0 for s in scores)


# --- visibility ---


def test_visibility_is_the_fraction_of_found_points_each_second():
    def player(i: int):
        second = i // SAMPLES_PER_SECOND
        if second == 0:
            return STILL  # always found
        if second == 1:
            return STILL if i % 2 == 0 else None  # found half the time
        return None  # second 2: lost the whole time

    points, _ = make_game(3.0, player)  # no points at all in second 3
    assert visibility(points, 4.0) == pytest.approx([1.0, 0.5, 0.0, 0.0])


def test_visibility_has_one_entry_per_started_second():
    points, _ = make_game(20.0, lambda i: STILL)
    assert len(visibility(points, 20.0)) == 20
    assert len(visibility(points, 20.4)) == 21
    assert visibility([], 5.0) == [0.0] * 5


# --- speed_scores ---


def player_at(xs: list[float], height: float | list[float] = 100.0):
    """player_box(i) for make_game: centered at xs[i], 300 px down, `height` tall (or height[i])."""

    def box(i: int):
        h = height[i] if isinstance(height, list) else height
        return box_around(xs[i], 300.0, height=h)

    return box


def test_a_sprint_scores_highest_and_standing_still_scores_zero():
    # Still for seconds 0-11, sprinting 30 px per 0.1 s (3 body heights/s) in seconds 12-15, then still.
    xs = walk(200, 100.0, lambda i: 30.0 if during(i, 12, 15) else 0.0)
    points, frames = make_game(20.0, player_at(xs))
    scores = speed_scores(points, frames, 20.0)
    assert len(scores) == 20
    assert in_range(scores)
    assert max(scores[12:16]) == max(scores)  # no second scores higher than the sprint
    assert scores[12:16] == pytest.approx([1.0] * 4, abs=0.01)
    # Second 11 holds the first step of the sprint for some ways of counting, so it is not checked.
    # (Speed is measured over half a second, so the half-second starting at 11.6 s already sprints.)
    assert scores[0:11] == pytest.approx([0.0] * 11, abs=0.01)
    assert scores[16:20] == pytest.approx([0.0] * 4, abs=0.01)


def test_speed_is_measured_in_body_heights_so_near_and_far_sprints_match():
    # One game, one player: far from the camera (50 px tall) for the first sprint, close up (200 px
    # tall) for the second. Both sprints are 3 body heights per second: 15 px vs 60 px per 0.1 s.
    # In raw pixels the close-up sprint would look 4 times faster.
    def step(i: int) -> float:
        if during(i, 5, 6):
            return 15.0
        if during(i, 13, 14):
            return 60.0
        return 0.0

    xs = walk(200, 300.0, step)
    heights = [50.0 if i < 100 else 200.0 for i in range(200)]  # the box grows (centered) at 10 s
    points, frames = make_game(20.0, player_at(xs, heights))
    scores = speed_scores(points, frames, 20.0)
    assert scores[5] == pytest.approx(1.0, abs=0.01)
    assert scores[13] == pytest.approx(1.0, abs=0.01)
    assert scores[5] == pytest.approx(scores[13], abs=0.01)
    assert scores[6] == pytest.approx(scores[14], abs=0.01)


def pan_game(others_per_frame) -> list[float]:
    """Seconds 4-7: the CAMERA pans, so everyone on screen shifts 30 px per 0.1 s (nobody really runs).
    Seconds 14-15: our player really sprints 30 px per 0.1 s while everyone else stands still.
    others_per_frame(i, pan_x) lists the other people in sample i, given how far the pan has moved."""

    def pan_step(i: int) -> float:
        return 30.0 if during(i, 4, 7) else 0.0

    pan = walk(200, 0.0, pan_step)  # how far the camera has panned at each sample
    xs = walk(200, 100.0, lambda i: pan_step(i) + (30.0 if during(i, 14, 15) else 0.0))
    points, frames = make_game(20.0, player_at(xs), others=lambda i: others_per_frame(i, pan[i]))
    return speed_scores(points, frames, 20.0)


def test_a_camera_pan_is_not_speed():
    def two_others(i: int, pan_x: float):
        return [someone(box_around(600 + pan_x, 300), 2), someone(box_around(900 + pan_x, 300), 3)]

    scores = pan_game(two_others)
    assert in_range(scores)
    assert scores[4:8] == pytest.approx([0.0] * 4, abs=0.05)  # the pan is subtracted away
    assert scores[14] == pytest.approx(1.0, abs=0.01)  # the real sprint still counts
    assert scores[15] == pytest.approx(1.0, abs=0.01)


def test_no_pan_correction_with_only_one_other_person():
    # One other person is not enough to tell a pan from that person running, so nothing is subtracted.
    def one_other(i: int, pan_x: float):
        return [someone(box_around(600 + pan_x, 300), 2)]

    scores = pan_game(one_other)
    assert scores[5] == pytest.approx(1.0, abs=0.01)
    assert scores[6] == pytest.approx(1.0, abs=0.01)
    assert scores[14] == pytest.approx(1.0, abs=0.01)


def test_pan_correction_only_uses_people_with_the_same_tracker_id_in_both_frames():
    # Two others shift with the pan, but their tracker ids change every frame, so we can't tell it's
    # the same person in both frames: no correction, the pan counts as speed.
    def renamed_others(i: int, pan_x: float):
        return [
            someone(box_around(600 + pan_x, 300), 100 + i),
            someone(box_around(900 + pan_x, 300), 1000 + i),
        ]

    scores = pan_game(renamed_others)
    assert scores[5] == pytest.approx(1.0, abs=0.01)


def test_losing_the_player_does_not_create_a_fake_jump():
    # Still, a real sprint in seconds 4-5, still again, LOST in seconds 10-11, then found 200 px away
    # (2 body heights) and still. The re-found spot must not look like a huge burst of speed.
    xs = walk(200, 100.0, lambda i: 30.0 if during(i, 4, 5) else (200.0 if i == 120 else 0.0))

    def player(i: int):
        return None if during(i, 10, 11) else box_around(xs[i], 300.0)

    points, frames = make_game(20.0, player)
    scores = speed_scores(points, frames, 20.0)
    assert len(scores) == 20
    assert in_range(scores)
    assert scores[4] == pytest.approx(1.0, abs=0.01)  # the real sprint is still the best
    assert scores[5] == pytest.approx(1.0, abs=0.01)
    assert scores[10] == 0.0 and scores[11] == 0.0  # unknown seconds score 0
    assert scores[9] < 0.5 and scores[12] < 0.5  # no fake burst around the gap


def test_standing_still_all_game_scores_zero_everywhere():
    def others(i: int):
        return [someone(box_around(600, 300), 2), someone(box_around(900, 300), 3)]

    points, frames = make_game(10.0, lambda i: STILL, others=others)
    assert speed_scores(points, frames, 10.0) == pytest.approx([0.0] * 10)


def test_speed_with_no_track_is_all_zero():
    assert speed_scores([], [], 5.0) == pytest.approx([0.0] * 5)


# --- ball_scores ---

NEAR_BALL = (330.0, 320.0)  # about 36 px from the player's center: well within one body height (100 px)
FAR_BALL = (900.0, 300.0)  # 600 px away


def test_ball_near_the_player():
    def player(i: int):
        return None if i // SAMPLES_PER_SECOND == 3 else STILL  # lost for all of second 3

    def balls(i: int):
        second = i // SAMPLES_PER_SECOND
        if second == 0:
            return [ball_at(*NEAR_BALL)]  # right next to the player the whole second
        if second == 1:
            return [ball_at(*FAR_BALL)]  # far away
        if second == 2:
            return [ball_at(*NEAR_BALL)] if i % 2 == 0 else []  # close in half the frames
        if second == 3:
            return [ball_at(*NEAR_BALL)]  # close to where they were, but we can't see the player
        if second == 4:
            return []  # no ball at all
        return [ball_at(*FAR_BALL), ball_at(*NEAR_BALL)]  # one far ball and one near ball

    points, frames = make_game(6.0, player, balls=balls)
    scores = ball_scores(points, frames, 6.0)
    assert scores == pytest.approx([1.0, 0.0, 0.5, 0.0, 0.0, 1.0])


def test_ball_fraction_counts_only_frames_where_the_player_was_found():
    # Found in half of the frames; the ball is beside them in every one of those -> 1.0, not 0.5.
    points, frames = make_game(
        1.0, lambda i: STILL if i % 2 == 0 else None, balls=lambda i: [ball_at(*NEAR_BALL)]
    )
    assert ball_scores(points, frames, 1.0) == pytest.approx([1.0])


def test_near_means_within_one_body_height():
    # The ball is 200 px from the player's center both seconds. Second 0: a 300 px tall close-up
    # player, so that is near. Second 1: a 50 px tall far-away player, so that is far.
    heights = [300.0] * 10 + [50.0] * 10
    points, frames = make_game(
        2.0, lambda i: box_around(300, 300, height=heights[i]), balls=lambda i: [ball_at(500, 300)]
    )
    assert ball_scores(points, frames, 2.0) == pytest.approx([1.0, 0.0])


def test_balls_are_matched_to_track_points_by_nearest_time():
    # Twice as many frames as track points: the frame at each point's exact time has the ball beside
    # the player; the in-between frames (0.05 s later) have it far away. Only the nearest counts.
    points = [
        TrackPoint(t=sample_time(i), box=STILL, conf=0.9, track_id=1, source="tracker") for i in range(20)
    ]
    frames: list[SampledFrame] = []
    for i in range(20):
        frames.append(SampledFrame(t=sample_time(i), people=[someone(STILL, 1)], balls=[ball_at(*NEAR_BALL)]))
        frames.append(
            SampledFrame(t=sample_time(i) + 0.05, people=[someone(STILL, 1)], balls=[ball_at(*FAR_BALL)])
        )
    assert ball_scores(points, frames, 2.0) == pytest.approx([1.0, 1.0])
    # Frames that are a little off the points' times (0.02 s) still match.
    shifted = [SampledFrame(t=f.t + 0.02, people=f.people, balls=f.balls) for f in frames[::2]]
    assert ball_scores(points, shifted, 2.0) == pytest.approx([1.0, 1.0])


def test_ball_scores_length_and_range():
    points, frames = make_game(3.0, lambda i: STILL, balls=lambda i: [ball_at(*NEAR_BALL)])
    scores = ball_scores(points, frames, 4.2)
    assert len(scores) == 5
    assert in_range(scores)
    assert scores[3:] == pytest.approx([0.0, 0.0])  # no track there


# --- loudness_scores ---


def test_steady_noise_has_no_spikes():
    scores = loudness_scores(noise(20.0, 0.1), SAMPLE_RATE, 20.0)
    assert len(scores) == 20
    assert all(s <= 0.1 for s in scores), scores


def test_a_loud_burst_scores_highest_in_its_second():
    # Quiet hiss (about -34 dBFS) with a roar (about -6 dBFS) during second 12: a ~28 dB spike.
    samples = with_burst(noise(25.0, 0.02), 12.05, 12.95, amplitude=0.5)
    scores = loudness_scores(samples, SAMPLE_RATE, 25.0)
    assert int(np.argmax(scores)) == 12
    assert scores[12] >= 0.5
    assert scores[12] == pytest.approx(1.0, abs=0.01)  # 28 dB / 12 dB is far past 1, so clipped to 1
    others = scores[:12] + scores[13:]
    assert all(s <= 0.1 for s in others), others


def test_loudness_score_is_the_spike_in_db_divided_by_twelve():
    # Doubling the loudness (RMS 0.05 -> 0.1) is a 6 dB spike: 6 / 12 = 0.5.
    samples = with_burst(noise(25.0, 0.05), 12.0, 13.0, amplitude=0.1)
    scores = loudness_scores(samples, SAMPLE_RATE, 25.0)
    assert 0.4 < scores[12] < 0.6, scores[12]


def test_a_steady_change_in_crowd_level_is_not_a_spike():
    # First 20 s quiet (about -40 dBFS), last 20 s steadily louder (about -20 dBFS). The comparison
    # is with the seconds within 10 s, so once both sides of a second are equally loud, nothing
    # stands out. (A median over the whole game would make every loud second look like a spike.)
    samples = np.concatenate([noise(20.0, 0.01, seed=1), noise(20.0, 0.1, seed=2)])
    scores = loudness_scores(samples, SAMPLE_RATE, 40.0)
    assert all(s < 0.2 for s in scores[:15]), scores
    assert all(s < 0.2 for s in scores[25:]), scores


def test_silence_and_empty_audio_give_zeros():
    assert loudness_scores(np.zeros(10 * SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE, 10.0) == [0.0] * 10
    assert loudness_scores(np.zeros(0, dtype=np.float32), SAMPLE_RATE, 5.0) == [0.0] * 5


def test_loudness_has_one_entry_per_started_second():
    assert len(loudness_scores(noise(7.3, 0.1), SAMPLE_RATE, 7.3)) == 8


def test_seconds_after_the_audio_ends_score_zero():
    scores = loudness_scores(noise(5.0, 0.1), SAMPLE_RATE, 8.0)
    assert len(scores) == 8
    assert scores[5:] == pytest.approx([0.0, 0.0, 0.0])


def test_loudness_scores_stay_between_zero_and_one():
    # Every second a different, random loudness, from -60 dBFS (near silence) to -10 dBFS (loud).
    rng = np.random.default_rng(7)
    amplitudes = 10 ** rng.uniform(-3.0, -0.5, size=30)
    parts = [noise(1.0, float(amp), seed=k) for k, amp in enumerate(amplitudes)]
    scores = loudness_scores(np.concatenate(parts), SAMPLE_RATE, 30.0)
    assert len(scores) == 30
    assert in_range(scores)
    assert max(scores) > 0.5  # with loudness jumping around this much, some second must stand out


# --- combine_scores ---


def test_each_signal_counts_with_its_default_weight():
    ones, zeros = [1.0], [0.0]
    assert combine_scores(ones, zeros, zeros, ones) == pytest.approx([0.45])
    assert combine_scores(zeros, ones, zeros, ones) == pytest.approx([0.30])
    assert combine_scores(zeros, zeros, ones, ones) == pytest.approx([0.25])
    assert combine_scores(ones, ones, ones, ones) == pytest.approx([1.0])
    assert combine_scores([0.5], [0.5], [0.5], ones) == pytest.approx([0.5])


def test_without_audio_the_other_two_weights_are_rescaled():
    ones, zeros = [1.0], [0.0]
    # speed 0.45 and ball 0.30 out of 0.75 become 0.6 and 0.4; audio is ignored even if it is not 0.
    assert combine_scores(ones, zeros, ones, ones, has_audio=False) == pytest.approx([0.6])
    assert combine_scores(zeros, ones, zeros, ones, has_audio=False) == pytest.approx([0.4])
    assert combine_scores(zeros, zeros, ones, ones, has_audio=False) == pytest.approx([0.0])
    assert combine_scores(ones, ones, zeros, ones, has_audio=False) == pytest.approx([1.0])


def test_seconds_where_we_cant_see_the_player_count_less():
    full = [1.0] * 5
    visible = [0.0, 0.25, 0.5, 0.75, 1.0]
    # Multiplied by min(1, visible / 0.5): 0 -> 0, 0.25 -> half, 0.5 and up -> unchanged.
    assert combine_scores(full, full, full, visible) == pytest.approx([0.0, 0.5, 1.0, 1.0, 1.0])
    assert combine_scores([1.0], [0.0], [0.0], [0.25]) == pytest.approx([0.225])


def test_custom_weights():
    ones, zeros = [1.0], [0.0]
    weights = {"speed": 0.2, "ball": 0.2, "audio": 0.6}
    assert combine_scores(zeros, zeros, ones, ones, weights=weights) == pytest.approx([0.6])
    assert combine_scores(ones, zeros, zeros, ones, weights=weights) == pytest.approx([0.2])
    # A weighted AVERAGE: weights that don't add up to 1 are divided by their sum (2 / 4 = 0.5).
    doubled = {"speed": 2.0, "ball": 1.0, "audio": 1.0}
    assert combine_scores(ones, zeros, zeros, ones, weights=doubled) == pytest.approx([0.5])
    # Without audio, custom weights are rescaled too: 0.5 / (0.5 + 0.25).
    no_audio = {"speed": 0.5, "ball": 0.25, "audio": 0.25}
    assert combine_scores(ones, zeros, ones, ones, weights=no_audio, has_audio=False) == pytest.approx(
        [2 / 3]
    )


def test_combined_scores_stay_between_zero_and_one():
    rng = np.random.default_rng(3)
    n = 200
    speed, ball, audio, visible = (rng.random(n).tolist() for _ in range(4))
    for has_audio in (True, False):
        totals = combine_scores(speed, ball, audio, visible, has_audio=has_audio)
        assert len(totals) == n
        assert in_range(totals)
        # Never more than the plain weighted average (seeing the player can only lower a score).
        plain = combine_scores(speed, ball, audio, [1.0] * n, has_audio=has_audio)
        assert all(t <= p + 1e-9 for t, p in zip(totals, plain, strict=True))
        assert all(math.isfinite(t) for t in totals)
