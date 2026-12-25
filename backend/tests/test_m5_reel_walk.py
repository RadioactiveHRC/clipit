"""Milestone 5 (builder's tests): the checker's pieces, and finding which reel a file is a copy of."""

import numpy as np
import pytest

from clipit import reel_check, reel_judge, reel_walk, signed_reel
from clipit.title_card import picture_text
from tests.m5_timelines import (
    CARD,
    FILM,
    FOREIGN,
    FPS,
    PLAYER,
    TITLE,
    check,
    make_manifest,
    reel_frames,
    upload_of,
)

# --- The pieces ---


def test_ties_go_to_the_shift_closest_to_the_previous_clip():
    """Clip 1 shows the very same film as clip 0 (a replay): it is found in its own place."""
    replay = make_manifest(clips=[(50, 50), (50, 50)])
    frames = [CARD] * TITLE + FILM[50:100] + FILM[50:100]
    result = check(frames, replay)
    assert [c["found_start"] for c in result["clips"]] == [3.0, 8.0] and result["verdict"] == "verified"


def test_the_walk_goes_straight_through_an_honest_copy():
    pages = np.array(FILM[:60], dtype=np.uint64)
    shown, _ = reel_walk.best_walk(pages, pages, FPS)
    assert shown.tolist() == list(range(60))


def test_the_walk_jumps_where_something_was_cut_or_added():
    pages = np.array(FILM[:60], dtype=np.uint64)
    cut = np.concatenate([pages[:20], pages[35:]])
    assert reel_walk.best_walk(cut, pages, FPS)[0].tolist() == [*range(20), *range(35, 60)]
    added = np.concatenate([pages[:20], np.array(FOREIGN[:8], dtype=np.uint64), pages[20:]])
    assert reel_walk.best_walk(added, pages, FPS)[0].tolist() == [*range(20), *[-1] * 8, *range(20, 60)]


def test_the_walk_finds_nothing_in_another_video():
    shown, score = reel_walk.best_walk(
        np.array(FOREIGN, dtype=np.uint64), np.array(FILM, dtype=np.uint64), FPS
    )
    assert (shown == reel_walk.NOT_IN_REEL).all() and score == 0


def test_which_frame_is_on_screen():
    even = np.arange(10) / 10
    assert reel_walk.on_screen(even, 1.0, 0.1, 10).tolist() == list(range(10))
    # One still picture for a second, then moving again: the next frame isn't shown early.
    held = np.array([0.0, 1.0, 1.1, 1.2])
    assert reel_walk.on_screen(held, 1.3, 0.1, 10).tolist() == [0] * 10 + [1, 2, 3]


def test_glitches_are_counted_together_only_when_they_are_close():
    wrong = np.zeros(600, dtype=bool)
    wrong[[10, 11, 12, 13]] = True  # 4 frames at 30 a second: 0.13 s
    assert not reel_judge.without_glitches(wrong, 30).any()
    wrong[40] = True  # a fifth one a second later: too many
    assert reel_judge.without_glitches(wrong, 30).sum() == 5
    wrong[40], wrong[300] = False, True  # ...or 10 seconds later: two separate glitches
    assert not reel_judge.without_glitches(wrong, 30).any()


@pytest.mark.parametrize(
    "found, unexplained, title, verdict",
    [
        (["match", "match"], [], "match", "verified"),
        (["match", "missing"], [], "cut", "partial"),
        (["match", "trimmed"], [], "match", "partial"),
        (["match", "missing"], [[0, 1]], "match", "altered"),
        (["altered", "match"], [], "match", "altered"),
        (["match", "match"], [], "changed", "altered"),
        (["match", "match"], [], "unclear", "partial"),
        (["missing", "missing"], [[0, 9]], "cut", "not_found"),
    ],
)
def test_verdicts(found, unexplained, title, verdict):
    assert reel_judge.decide(found, unexplained, title) == verdict


@pytest.mark.parametrize(
    "damage",
    [
        lambda m: m.pop("clips"),
        lambda m: m["reel"]["frame_phashes"][0].__setitem__(0, "not hex"),
        lambda m: m["reel"]["frame_phashes"][1].pop(),  # fewer hashes than the clip has frames
        lambda m: m["reel"]["frame_phashes"].pop(),
        lambda m: m["reel"].pop("badge"),
        lambda m: m["reel"].pop("title_card"),
        lambda m: m["reel"]["title_card"].update(picture="bm9wZQ=="),
        lambda m: m["reel"].update(fps=0),
        lambda m: m["reel"].update(fps="nan"),
        lambda m: m["clips"][0].update(frames=[]),
        lambda m: m.update(clips="nope"),
    ],
)
def test_a_damaged_manifest_is_refused(damage):
    manifest = make_manifest()
    damage(manifest)
    with pytest.raises(signed_reel.BadManifest):
        signed_reel.read_manifest(manifest)


# --- Which reel is it? ---


def best(frames, *manifests, valid=None, **kwargs) -> dict:
    """The check result when nobody told us which reel it is."""
    candidates = [(manifest, valid) for manifest in manifests]
    return reel_check.best_match(upload_of(frames, **kwargs), candidates)[1]


def test_best_match():
    a = make_manifest(reel_sha="sha-a", reel_id="aaaaaaaaaa")
    b = make_manifest(clips=[(200, 40)], reel_sha="sha-b", reel_id="bbbbbbbbbb")  # B = clip 1 of A only
    assert best(reel_frames(), b, a)["reel_id"] == "aaaaaaaaaa"
    assert best([CARD] * TITLE + FILM[200:240], a, b)["reel_id"] == "bbbbbbbbbb"  # B explains it all
    assert best(FOREIGN[:50], a, b)["verdict"] == "not_found"
    assert best(FOREIGN[:50], a, b)["reel_id"] is None
    assert best(FOREIGN[:50], a, b, sha="sha-b")["reel_id"] == "bbbbbbbbbb"  # byte for byte that file


def test_best_match_prefers_the_reel_with_more_whole_clips():
    """Two athletes' reels share plays; a copy of A cut short still matches A, not B."""
    a = make_manifest(clips=[(50, 50), (200, 40), (300, 40)], reel_id="aaaaaaaaaa")
    b = make_manifest(clips=[(300, 40), (50, 50)], reel_id="bbbbbbbbbb")
    frames = [CARD] * TITLE + FILM[50:100] + FILM[200:240] + FILM[300:320]  # A, cut 2 s into clip 2
    assert best(frames, b, a)["reel_id"] == "aaaaaaaaaa"


def test_a_play_two_athletes_share_is_not_pinned_on_either():
    """Clip 0 is in both reels and the title card was cut off: whose reel is it? We can't know."""
    jose = make_manifest(reel_id="aaaaaaaaaa")
    ava = make_manifest(clips=[(50, 50), (300, 40), (120, 40)], reel_id="bbbbbbbbbb")
    ava["player"] = {"name": "Ava Chen", "number": "7", "position": "Forward", "grad_year": 2027}
    for order in ((jose, ava), (ava, jose)):
        result = best(FILM[50:100], *order)
        assert result["verdict"] == "unclear" and result["reel_id"] is None and result["player"] is None
        assert "more than one signed reel" in result["summary"] and "Ava" not in str(result)
    assert best(FILM[50:100] + FILM[200:240], ava, jose)["reel_id"] == "aaaaaaaaaa"  # both of José's plays


def test_many_remakes_of_one_reel_dont_hide_the_right_one():
    """An athlete who fixed a typo ten times: ten reels with the same plays, only the card differs."""
    remakes = []
    for number in range(10):
        remake = make_manifest(reel_id=f"remake{number:04d}")
        picture = np.random.default_rng(100 + number).integers(0, 256, size=(64, 64)).astype(np.uint8)
        remake["reel"]["title_card"]["picture"] = picture_text(picture)
        remake["player"] = dict(PLAYER, number=str(number))
        remakes.append(remake)
    right = make_manifest(reel_id="therealone")
    result = best(reel_frames(), *remakes, right)
    assert result["reel_id"] == "therealone" and result["verdict"] == "verified"


def test_a_validly_signed_reel_wins_over_a_changed_record():
    forged = make_manifest(reel_id="aaaaaaaaaa", reel_sha="sha-a")
    real = make_manifest(reel_id="bbbbbbbbbb", reel_sha="sha-a")
    for sha in ("sha-a", "a re-encoded copy"):
        _, result = reel_check.best_match(upload_of(reel_frames(), sha=sha), [(forged, False), (real, True)])
        assert result["reel_id"] == "bbbbbbbbbb" and result["signature_valid"] is True


def test_a_damaged_record_doesnt_break_the_search():
    good = (make_manifest(), True)
    broken = [
        ({"broken": True}, True),
        ([], True),
        (None, True),
        ({"reel": []}, True),
        ({"reel": None}, True),
    ]
    assert reel_check.readable([*broken, good]) == [good]
