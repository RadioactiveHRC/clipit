"""Milestone 4: tests for find_plays() and hot_threshold(), which turn per-second scores into plays.

Written from the design spec alone (not from the code). Each test hand-builds a "totals" list: one
number per second saying how highlight-worthy that second is. Then we check the play windows.

The rules, in short: a second is HOT if its total reaches the threshold; hot seconds at most 1 cold
second apart form a group; each group gets 2 s of padding before and 1.5 s after; windows are grown
to at least 4 s and cut to at most 10 s; overlapping windows are merged or pushed apart.
"""

import math

import numpy as np
import pytest

from clipit.plays import (
    DEFAULT_WEIGHTS,
    HOT_PERCENTILE,
    MAX_PLAY_SECONDS,
    MAX_PLAYS,
    MAX_PLAYS_LONG,
    MERGE_GAP_SECONDS,
    MIN_HOT_SCORE,
    MIN_PLAY_SECONDS,
    MIN_VISIBLE,
    PAD_AFTER_SECONDS,
    PAD_BEFORE_SECONDS,
    PlayWindow,
    find_plays,
    hot_threshold,
    most_plays,
)
from tests.plays_fakes import hot_totals


def windows(plays: list[PlayWindow]) -> list[tuple[float, float]]:
    return [(p.start, p.end) for p in plays]


def assert_windows(plays: list[PlayWindow], expected: list[tuple[float, float]]) -> None:
    """Check each play's (start, end), in the order find_plays returned them, allowing tiny float error."""
    got = windows(plays)
    assert len(got) == len(expected), got
    for (start, end), (want_start, want_end) in zip(got, expected, strict=True):
        assert start == pytest.approx(want_start, abs=1e-6), got
        assert end == pytest.approx(want_end, abs=1e-6), got


def test_constants_match_the_design():
    assert MIN_PLAY_SECONDS == 4.0
    assert MAX_PLAY_SECONDS == 10.0
    assert PAD_BEFORE_SECONDS == 2.0
    assert PAD_AFTER_SECONDS == 1.5
    assert MERGE_GAP_SECONDS == 1.0
    assert MAX_PLAYS == 12
    assert MIN_HOT_SCORE == 0.3
    assert HOT_PERCENTILE == 85
    assert MIN_VISIBLE == 0.5
    assert DEFAULT_WEIGHTS == {"speed": 0.45, "ball": 0.30, "audio": 0.25}


# --- hot_threshold ---


def test_threshold_never_drops_below_the_floor():
    # A dull game (everything 0.1) must not turn every second into a "highlight".
    assert hot_threshold([0.1] * 20) == pytest.approx(MIN_HOT_SCORE)
    assert hot_threshold([0.0] * 50) == pytest.approx(MIN_HOT_SCORE)


def test_threshold_is_the_85th_percentile_when_that_is_higher():
    # 0.00, 0.05, ..., 1.00: the 85th percentile (linear) sits exactly on 0.85.
    totals = np.linspace(0.0, 1.0, 21).tolist()
    assert hot_threshold(totals) == pytest.approx(0.85)
    # 17 seconds of 0.5 and 3 of 0.9: position 0.85 * 19 = 16.15 -> 0.5 + 0.15 * 0.4 = 0.56.
    assert hot_threshold([0.5] * 17 + [0.9] * 3) == pytest.approx(0.56)


def test_threshold_of_an_empty_game_is_the_floor():
    assert hot_threshold([]) == pytest.approx(MIN_HOT_SCORE)


# --- find_plays: one hot second, padding, and growing short windows ---


def test_single_hot_second_gets_padding_on_both_sides():
    totals = hot_totals(30, {10: 0.9})
    plays = find_plays(totals, 30.0)  # default threshold: max(0.3, 85th percentile = 0) = 0.3
    # [10 - 2, 10 + 1 + 1.5] = [8, 12.5]: already 4.5 s long, so no growing is needed.
    assert_windows(plays, [(8.0, 12.5)])
    assert isinstance(plays[0], PlayWindow)
    assert plays[0].peak_t == pytest.approx(10.0)
    assert plays[0].score == pytest.approx(0.9)


def test_a_total_equal_to_the_threshold_counts_as_hot():
    plays = find_plays(hot_totals(30, {10: 0.5}), 30.0, threshold=0.5)
    assert_windows(plays, [(8.0, 12.5)])


def test_short_window_grows_equally_on_both_sides():
    # With no padding the window is [10, 11] (1 s), so it grows 1.5 s on each side to reach 4 s.
    plays = find_plays(hot_totals(30, {10: 0.9}), 30.0, pad_before=0.0, pad_after=0.0)
    assert_windows(plays, [(8.5, 12.5)])


def test_padding_is_clamped_at_the_start_of_the_video():
    # [1 - 2, 1 + 1 + 1.5] = [-1, 3.5] -> clamped to [0, 3.5], only 3.5 s, so it grows to 4 s.
    # The start can't go below 0, so all of the extra 0.5 s goes to the end.
    plays = find_plays(hot_totals(30, {1: 0.9}), 30.0)
    assert_windows(plays, [(0.0, 4.0)])


def test_padding_is_clamped_at_the_start_without_needing_growth():
    # [2 - 2, 2 + 2.5] = [0, 4.5]: exactly reaches 0 and is long enough already.
    plays = find_plays(hot_totals(30, {2: 0.9}), 30.0)
    assert_windows(plays, [(0.0, 4.5)])


def test_padding_is_clamped_at_the_end_of_the_video():
    # [18 - 2, 18 + 2.5] = [16, 20.5] -> clamped to [16, 20], which is exactly 4 s.
    plays = find_plays(hot_totals(20, {18: 0.9}), 20.0)
    assert_windows(plays, [(16.0, 20.0)])


def test_growth_at_the_very_start_gives_the_leftover_to_the_end():
    # Hot second 0: [-2, 2.5] -> [0, 2.5] (2.5 s). It needs 1.5 s more and the start is stuck at 0.
    plays = find_plays(hot_totals(30, {0: 0.9}), 30.0)
    assert_windows(plays, [(0.0, 4.0)])


def test_growth_at_the_very_end_gives_the_leftover_to_the_start():
    # Hot second 29 of 30: [27, 31.5] -> [27, 30] (3 s). The end is stuck at 30, so the start moves 1 s.
    plays = find_plays(hot_totals(30, {29: 0.9}), 30.0)
    assert_windows(plays, [(26.0, 30.0)])


def test_growth_that_only_partly_fits_on_one_side():
    # No padding, hot second 1: [1, 2]. It needs 3 s more, 1.5 s per side, but only 1 s fits before
    # it, so the end gets 1.5 + 0.5 = 2 s: [0, 4].
    plays = find_plays(hot_totals(30, {1: 0.9}), 30.0, pad_before=0.0, pad_after=0.0)
    assert_windows(plays, [(0.0, 4.0)])


def test_fractional_video_length():
    # A 20.4 s video has 21 seconds of totals. Hot second 20: [18, 22.5] -> [18, 20.4] (2.4 s).
    # It needs 1.6 s more and the end is stuck, so the start moves back to 16.4.
    totals = hot_totals(21, {20: 0.9})
    plays = find_plays(totals, 20.4)
    assert_windows(plays, [(16.4, 20.4)])


# --- find_plays: grouping hot seconds ---


def test_hot_seconds_with_one_cold_second_between_form_one_group():
    # No padding and a 1 s minimum, so each window is exactly its group of hot seconds.
    totals = hot_totals(20, {5: 0.9, 7: 0.9})
    plays = find_plays(totals, 20.0, pad_before=0.0, pad_after=0.0, min_len=1.0)
    assert_windows(plays, [(5.0, 8.0)])


def test_hot_seconds_with_two_cold_seconds_between_are_separate():
    totals = hot_totals(20, {5: 0.9, 8: 0.9})
    plays = find_plays(totals, 20.0, pad_before=0.0, pad_after=0.0, min_len=1.0)
    # Same score, so the earlier one comes first.
    assert_windows(plays, [(5.0, 6.0), (8.0, 9.0)])


def test_back_to_back_hot_seconds_form_one_group():
    totals = hot_totals(20, {5: 0.9, 6: 0.8, 7: 0.7})
    plays = find_plays(totals, 20.0, pad_before=0.0, pad_after=0.0, min_len=1.0)
    assert_windows(plays, [(5.0, 8.0)])


# --- find_plays: cutting long runs down to 10 s ---


def test_long_hot_run_keeps_the_best_ten_seconds():
    # Hot from second 5 to 24 (0.5), with the last five seconds even better (1.0).
    totals = hot_totals(40, {s: 0.5 for s in range(5, 20)} | {s: 1.0 for s in range(20, 25)})
    plays = find_plays(totals, 40.0, threshold=0.4)
    # The padded window is [3, 26.5]. Of the 10 s windows starting on whole seconds, [15, 25] holds
    # five 0.5s and five 1.0s (sum 7.5); every other start has a smaller sum.
    assert_windows(plays, [(15.0, 25.0)])
    assert plays[0].score == pytest.approx(1.0)
    assert plays[0].peak_t == pytest.approx(20.0)


def test_long_flat_run_ties_go_to_the_earliest_ten_seconds():
    totals = hot_totals(40, {s: 0.6 for s in range(5, 25)})
    plays = find_plays(totals, 40.0, threshold=0.4)
    # Every start from 5 to 15 covers ten hot seconds (a tie), so the earliest, [5, 15], wins.
    assert_windows(plays, [(5.0, 15.0)])
    assert plays[0].peak_t == pytest.approx(5.0)  # all equal: the earliest second is the peak


def test_custom_max_length():
    totals = hot_totals(40, {s: 0.6 for s in range(5, 25)})
    plays = find_plays(totals, 40.0, threshold=0.4, max_len=6.0)
    assert_windows(plays, [(5.0, 11.0)])


# --- find_plays: overlapping windows ---


def test_overlapping_windows_merge_when_the_union_is_short_enough():
    # Hot 5 and hot 9 are separate groups (3 cold seconds between): [3, 7.5] and [7, 11.5] overlap.
    # Together they are [3, 11.5] = 8.5 s, which fits in 10 s, so they become one play.
    totals = hot_totals(30, {5: 0.6, 9: 0.8})
    plays = find_plays(totals, 30.0, threshold=0.5)
    assert_windows(plays, [(3.0, 11.5)])
    assert plays[0].score == pytest.approx(0.8)
    assert plays[0].peak_t == pytest.approx(9.0)


def test_overlap_too_long_pushes_the_later_window_and_drops_it_if_too_short():
    # Group A = hot 5..8 -> [3, 10.5]. Group B = hot 11 -> [9, 13.5]. Their union [3, 13.5] is 10.5 s,
    # too long, so B is moved to start where A ends: [10.5, 13.5] = 3 s, shorter than 4 s -> dropped.
    totals = hot_totals(30, {5: 0.8, 6: 0.8, 7: 0.8, 8: 0.8, 11: 0.7})
    plays = find_plays(totals, 30.0, threshold=0.5)
    assert_windows(plays, [(3.0, 10.5)])
    assert plays[0].score == pytest.approx(0.8)


def test_overlap_too_long_pushes_the_later_window_and_keeps_it_if_long_enough():
    # Group A = hot 5..8 -> [3, 10.5]. Group B = hot 11..13 -> [9, 15.5]. Union is 12.5 s (too long),
    # so B starts where A ends: [10.5, 15.5] = 5 s, long enough to keep.
    totals = hot_totals(30, {5: 0.8, 6: 0.8, 7: 0.8, 8: 0.8, 11: 0.6, 12: 0.7, 13: 0.7})
    plays = find_plays(totals, 30.0, threshold=0.5)
    assert_windows(plays, [(3.0, 10.5), (10.5, 15.5)])
    assert plays[1].score == pytest.approx(0.7)
    assert plays[1].peak_t == pytest.approx(12.0)


# --- find_plays: score, peak, ranking and the cap ---


def test_score_is_the_best_second_and_peak_is_the_earliest_best_second():
    totals = hot_totals(30, {10: 0.5, 11: 0.9, 12: 0.9})
    plays = find_plays(totals, 30.0, threshold=0.4)
    assert_windows(plays, [(8.0, 14.5)])  # [10 - 2, 12 + 1 + 1.5]
    assert plays[0].score == pytest.approx(0.9)
    assert plays[0].peak_t == pytest.approx(11.0)


def test_plays_are_ranked_best_first():
    totals = hot_totals(45, {5: 0.5, 20: 0.9, 35: 0.7})
    plays = find_plays(totals, 45.0, threshold=0.4)
    assert [p.peak_t for p in plays] == pytest.approx([20.0, 35.0, 5.0])
    assert [p.score for p in plays] == pytest.approx([0.9, 0.7, 0.5])


def test_equal_scores_keep_the_earlier_play_first():
    totals = hot_totals(45, {5: 0.8, 20: 0.9, 35: 0.8})
    plays = find_plays(totals, 45.0, threshold=0.4)
    assert [p.peak_t for p in plays] == pytest.approx([20.0, 5.0, 35.0])


def test_max_plays_keeps_only_the_best():
    scores = {5: 0.5, 15: 0.9, 25: 0.6, 35: 0.8, 45: 0.7, 55: 0.95}
    plays = find_plays(hot_totals(60, scores), 60.0, threshold=0.4, max_plays=3)
    assert [p.peak_t for p in plays] == pytest.approx([55.0, 15.0, 35.0])


def test_default_cap_is_twelve_plays():
    # 15 separate hot seconds, 6 s apart, with rising scores 0.40, 0.44, ..., 0.96.
    hot = {3 + 6 * k: 0.4 + 0.04 * k for k in range(15)}
    plays = find_plays(hot_totals(92, hot), 92.0, threshold=0.3)
    assert len(plays) == MAX_PLAYS
    # The three weakest (seconds 3, 9 and 15) are the ones left out.
    assert [p.peak_t for p in plays] == pytest.approx([3.0 + 6 * k for k in range(14, 2, -1)])


def test_a_whole_game_gets_more_plays_than_a_short_film():
    """With 12 for everybody, a 90-minute game lost 43 of its 55 plays, and number 13 was as good as 12."""
    assert [most_plays(60 * minutes) for minutes in (0, 10, 36, 60, 90, 200)] == [12, 12, 12, 20, 30, 30]
    hot = {10 + 60 * k: 0.4 + 0.005 * k for k in range(88)}  # one moment a minute
    plays = find_plays(hot_totals(90 * 60, hot), 90 * 60.0, threshold=0.3)
    assert len(plays) == MAX_PLAYS_LONG
    assert plays[0].peak_t == 10 + 60 * 87  # still the best first


# --- find_plays: the threshold ---


def test_default_threshold_keeps_only_the_standouts_in_a_busy_game():
    # A game full of 0.5s: the default threshold is the 85th percentile (0.56), so only 17..19 are hot.
    totals = [0.5] * 17 + [0.9] * 3
    plays = find_plays(totals, 20.0)
    assert_windows(plays, [(15.0, 20.0)])  # [17 - 2, 19 + 1 + 1.5] = [15, 21.5], clamped to the 20 s video
    assert plays[0].peak_t == pytest.approx(17.0)
    # With a low explicit threshold every second is hot: one 20 s group, cut to the best 10 s.
    plays = find_plays(totals, 20.0, threshold=0.4)
    assert_windows(plays, [(10.0, 20.0)])


def test_explicit_threshold_overrides_the_default():
    totals = hot_totals(40, {10: 0.5, 30: 0.9}, base=0.2)
    # Default threshold = max(0.3, 85th percentile = 0.2) = 0.3: both standouts are plays.
    assert_windows(find_plays(totals, 40.0), [(28.0, 32.5), (8.0, 12.5)])
    # A higher threshold keeps only second 30.
    assert_windows(find_plays(totals, 40.0, threshold=0.6), [(28.0, 32.5)])
    # A tiny threshold makes the whole game one hot group, cut to the best 10 s: every window
    # holding second 30 ties (sum 2.7), so the earliest of them, [21, 31], wins.
    plays = find_plays(totals, 40.0, threshold=0.1)
    assert_windows(plays, [(21.0, 31.0)])
    assert plays[0].peak_t == pytest.approx(30.0)


# --- find_plays: nothing to find, and tiny videos ---


def test_nothing_to_find_gives_no_plays():
    assert find_plays([], 10.0) == []
    assert find_plays([0.0] * 20, 20.0) == []  # all zero: nothing reaches the 0.3 floor
    assert find_plays([0.2] * 20, 20.0, threshold=0.5) == []  # nothing reaches the threshold
    assert find_plays([1.0] * 5, 0.0) == []  # a zero-length video
    assert find_plays([1.0] * 5, -3.0) == []


def test_video_shorter_than_four_seconds_gives_the_whole_video():
    plays = find_plays([0.2, 0.9, 0.2], 3.0, threshold=0.5)
    assert_windows(plays, [(0.0, 3.0)])
    assert plays[0].score == pytest.approx(0.9)
    assert plays[0].peak_t == pytest.approx(1.0)
    assert_windows(find_plays([0.0, 0.0, 0.9], 2.5, threshold=0.5), [(0.0, 2.5)])


def test_a_play_at_the_end_of_the_film_never_ends_after_it():
    # A 30.06 s film (most real durations are not whole tenths). Rounding to 0.1 s must not push
    # the end to 30.1 s, or the play could never be kept, skipped or reset (the API checks times).
    plays = find_plays([0.0] * 29 + [0.9, 0.9], 30.06)
    assert_windows(plays, [(26.0, 30.0)])  # [27, 30.06] grown to 4 s, on whole tenths, inside the film
    assert plays[0].peak_t == pytest.approx(29.0)
    assert_windows(find_plays([0.9, 0.9, 0.9], 2.56, threshold=0.5), [(0.0, 2.5)])


# --- find_plays: rules every play must follow, checked on many random games ---


def check_rules(plays: list[PlayWindow], totals: list[float], duration: float) -> None:
    assert len(plays) <= MAX_PLAYS
    for p in plays:
        assert isinstance(p, PlayWindow)
        assert 0.0 <= p.start < p.end <= duration + 1e-9
        assert MIN_PLAY_SECONDS - 0.05 <= p.end - p.start <= MAX_PLAY_SECONDS + 0.05, (p.start, p.end)
        for t in (p.start, p.end, p.peak_t):
            assert t * 10 == pytest.approx(round(t * 10), abs=1e-6)  # rounded to 0.1 s
        # The peak is a whole second inside the window, and the score is that second's total.
        assert p.peak_t == int(p.peak_t)
        assert math.floor(p.start) <= p.peak_t < p.end
        assert p.score == pytest.approx(totals[int(p.peak_t)], abs=1e-3)
        # ...and it is the best second in the window (seconds cut in half by an edge may count or not).
        fully_inside = [
            totals[s] for s in range(len(totals)) if s >= p.start - 1e-9 and s + 1 <= p.end + 1e-9
        ]
        touching = [totals[s] for s in range(len(totals)) if s + 1 > p.start + 1e-9 and s < p.end - 1e-9]
        assert max(fully_inside, default=0.0) <= p.score + 1e-3
        assert p.score <= max(touching) + 1e-3
    # No two plays overlap (touching end-to-start is fine).
    by_start = sorted(plays, key=lambda p: p.start)
    for a, b in zip(by_start, by_start[1:], strict=False):
        assert a.end <= b.start + 1e-6, (a, b)
    # Best score first; equal scores keep the earlier start first.
    for a, b in zip(plays, plays[1:], strict=False):
        assert a.score >= b.score - 1e-9
        if abs(a.score - b.score) < 1e-9:
            assert a.start < b.start


# Real films are rarely whole tenths of a second long (30.06 s), so some of these aren't either.
DURATIONS = [30.0, 30.06, 61.7, 61.75, 120.0, 300.0]


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("threshold", [None, 0.5, 0.2])
def test_every_play_follows_the_rules_on_random_games(seed, threshold):
    rng = np.random.default_rng(seed)
    duration = DURATIONS[seed % len(DURATIONS)]
    n = math.ceil(duration)
    # Mostly quiet seconds plus a few bursts of action of random lengths, like a real game.
    totals = rng.random(n) ** 3
    for _ in range(int(rng.integers(3, 12))):
        start, length = int(rng.integers(0, n)), int(rng.integers(1, 16))
        burst = totals[start : start + length]
        burst[:] = rng.uniform(0.5, 1.0, size=len(burst))
    if seed >= len(DURATIONS):  # the second half of the games ends with a buzzer beater
        totals[-3:] = rng.uniform(0.5, 1.0, size=3)
    totals = np.round(totals, 2).tolist()  # 2 decimals so equal scores are truly equal
    plays = find_plays(totals, duration, threshold=threshold)
    check_rules(plays, totals, duration)
    if threshold is None or threshold <= 0.5:
        assert plays  # there were bursts of 0.5+, so something must be found
