"""Milestone 5 (builder's tests): what the checker says about good and bad copies, on made-up timelines."""

from dataclasses import replace

import numpy as np
import pytest

from clipit import reel_judge
from clipit.fingerprint import MATCH_THRESHOLD
from tests.m5_timelines import (
    CARD,
    CARD_PICTURE,
    FILM,
    FOREIGN,
    FPS,
    PLAYER,
    RENAMED,
    TITLE,
    Card,
    at_30_fps,
    check,
    make_manifest,
    nudge,
    reel_frames,
    statuses,
    upload_of,
)

# --- Copies that check out ---


def test_the_reel_itself():
    result = check(reel_frames(), sha="reel-sha")
    assert result["verdict"] == "verified" and result["exact_copy"] is True and result["unexplained"] == []
    assert [(c["found_start"], c["found_end"]) for c in result["clips"]] == [(3.0, 8.0), (8.0, 12.0)]
    assert [(c["checked"], c["passed"]) for c in result["clips"]] == [(11, 11), (9, 9)]
    assert result["threshold"] == MATCH_THRESHOLD and result["reel_id"] == "abcdefghij"
    assert result["upload"] == {"duration": 12.0, "width": 640, "height": 360}
    assert result["player"] == PLAYER  # whose reel this is, from the signed manifest
    assert result["title_card"] == {"status": "match", "start": 0.0, "end": 3.0}


@pytest.mark.parametrize("bits", [2, 4, 6, MATCH_THRESHOLD - 1])
def test_a_copy_a_few_bits_off_everywhere_still_matches(bits):
    """Up to 6 bits off everywhere is what a copy with lost color tags looks like: still honest."""
    result = check([nudge(frame, bits) for frame in reel_frames()])
    assert result["verdict"] == "verified" and statuses(result) == ["match", "match"]


def test_a_few_blurred_frames_still_match():
    frames = reel_frames()
    for k in (40, 70, 95):  # single frames, far apart: re-encoding blur, not an edit
        frames[k] = nudge(frames[k], MATCH_THRESHOLD + 6)
    assert check(frames)["verdict"] == "verified"


def test_clips_in_another_order_may_start_a_page_early():
    """A slow or blurry copy can look a page early, and in the signed reel the page before clip 2 is the end
    of clip 1. That one page is a glitch, not a piece of clip 1."""
    frames = [CARD] * TITLE + [FILM[99]] + FILM[200:239] + FILM[50:100]
    result = check(frames)
    assert result["verdict"] == "verified" and statuses(result) == ["match", "match"]


def test_clips_in_another_order_may_end_a_page_late():
    """The same at the other end: the page after clip 1 is the start of clip 2."""
    frames = [CARD] * TITLE + FILM[200:240] + FILM[51:100] + [FILM[200]]
    assert statuses(check(frames)) == ["match", "match"]


@pytest.mark.parametrize("before, after", [(1, 1), (1, 0), (0, 1)])
def test_one_clip_cut_out_a_bit_loosely_is_not_altered(before, after):
    """Somebody cuts the middle clip out of their reel, a frame too early and a frame too late. So the copy
    also has the last frame of clip 1 and the first one of clip 3. That's loose, not edited."""
    manifest = make_manifest(clips=[(50, 50), (200, 40), (300, 40)])
    frames = FILM[100 - before : 100] + FILM[200:240] + FILM[300 : 300 + after]
    result = check(frames, manifest)
    assert result["verdict"] == "partial" and statuses(result)[1] == "match"


def test_a_perfect_title_card_doesnt_hide_that_the_whole_picture_was_changed():
    """The long card fits, but every clip frame is 5 bits off. Then a bad stretch can be the copy's fault."""
    clip = [nudge(frame, 5) for frame in FILM[50:80]]
    clip[25:28] = [nudge(frame, 12) for frame in FILM[75:78]]
    result = check([CARD] * TITLE + clip, make_manifest(clips=[(50, 30)]))
    assert result["verdict"] == "unclear"


def test_the_last_picture_of_a_slow_copy_may_stay_past_the_end():
    """This copy has every third frame, so each picture stays for 0.3 s: the last one 0.2 s longer than in the
    reel. That is the same picture, not new footage."""
    reel = [CARD] * TITLE + FILM[50:100] + FILM[200:241]
    manifest = make_manifest(clips=[(50, 50), (200, 41)])
    result = check(reel[::3], manifest, fps=FPS / 3)
    assert result["verdict"] == "verified" and result["unexplained"] == []
    added = check([*reel[::3][:-1], FOREIGN[0]], manifest, fps=FPS / 3)  # another picture there does count
    assert added["verdict"] == "altered"


@pytest.mark.parametrize("instead_of", [1, 2, 3])
def test_a_made_up_last_picture_that_stays_is_never_hidden(instead_of):
    """Another card takes the place of the last frames, and then stays on screen for 8 seconds."""
    frames = reel_frames()[:-instead_of] + [FOREIGN[0]] * instead_of
    copy = replace(upload_of(frames), held=8.0)
    assert reel_judge.check_upload(copy, make_manifest())["verdict"] == "altered"


def test_a_copy_one_frame_late_still_matches():
    frames = reel_frames()
    late = frames[:40] + [frames[39]] + frames[40:]  # a repeated frame: everything after is 0.1 s later
    result = check(late)
    assert result["verdict"] == "verified", result


def test_a_re_encoded_title_card_still_matches():
    duller = (CARD_PICTURE * 0.8 + 20).astype(np.uint8)  # less contrast, a bit brighter
    frames = [Card(nudge(CARD.hash, 4), duller)] * TITLE + reel_frames()[TITLE:]
    result = check(frames)
    assert result["verdict"] == "verified" and result["title_card"]["status"] == "match"


def test_without_the_title_card():
    result = check(reel_frames()[TITLE:])
    assert result["verdict"] == "verified" and result["unexplained"] == []
    assert [c["found_start"] for c in result["clips"]] == [0.0, 5.0]
    assert result["title_card"] == {"status": "cut", "start": None, "end": None}


def test_one_clip_on_its_own_is_partial():
    result = check(FILM[200:240])
    assert statuses(result) == ["missing", "match"] and result["verdict"] == "partial"
    assert result["clips"][0]["found_start"] is None and result["unexplained"] == []
    assert "1 of the 2 clips" in result["summary"]


def test_clips_in_another_order_are_each_still_found():
    frames = [CARD] * TITLE + FILM[200:240] + FILM[50:100]
    result = check(frames)
    assert result["verdict"] == "verified"
    assert [c["found_start"] for c in result["clips"]] == [7.0, 3.0]


@pytest.mark.parametrize("cut", [1, 2, 3, 4, 5, 6])
def test_a_few_frames_trimmed_off_either_end(cut):
    """A clip cut short by the file's start or end is never "altered": its frames are real. Up to
    0.3 s (3 frames at 10 fps) is rounding (a re-encoder often drops a last frame); more is "trimmed"."""
    expected = "match" if cut <= 3 else "trimmed"
    end = check(reel_frames()[:-cut])
    assert statuses(end) == ["match", expected] and end["unexplained"] == []
    assert end["verdict"] == ("verified" if cut <= 3 else "partial")
    start = check(FILM[50 + cut : 100])  # clip 0 on its own, its first frames cut off
    first = start["clips"][0]
    # (4 frames can also read as 3 at the start and 1 at the end: there is one frame of slack.)
    assert first["status"] == expected or (cut == 4 and first["status"] == "match")
    assert first["found_start"] == 0.0 and first["altered_at"] == [] and start["unexplained"] == []
    assert start["verdict"] == "partial"  # clip 1 is missing


def test_an_excerpt_that_starts_a_moment_before_its_clip():
    """Cut a little early, an excerpt of clip 1 starts with the last 0.4 s of clip 0: still real."""
    for frames in (FILM[96:100] + FILM[200:240], FILM[50:100] + FILM[200:204]):
        result = check(frames)
        assert result["verdict"] == "partial" and result["unexplained"] == [], result
        assert sorted(statuses(result)) == ["match", "trimmed"]


# --- Copies that don't ---


def test_a_segment_pushed_into_a_clip_is_found_where_it_is():
    frames = reel_frames()
    spliced = frames[:57] + FOREIGN[40:55] + frames[57:]  # 1.5 s of other video at 5.7 s (clip 0, 2.7 s in)
    result = check(spliced)
    assert result["verdict"] == "altered"
    first, second = result["clips"]
    assert first["status"] == "altered" and first["found_start"] == 3.0 and first["altered_at"] == [5.7]
    assert second["status"] == "match" and second["found_start"] == 9.5  # pushed 1.5 s later
    assert result["unexplained"] == [[5.7, 7.2]]  # exactly the footage that was pushed in


def test_a_cut_inside_a_clip_is_found_where_it_is():
    frames = reel_frames()
    result = check(frames[:50] + frames[60:])  # 1 s of clip 0 (2-3 s into it) cut out
    first, second = result["clips"]
    assert first["status"] == "altered" and first["altered_at"] == [5.0]
    assert second["status"] == "match" and second["found_start"] == 7.0
    assert result["verdict"] == "altered" and result["unexplained"] == []


def test_a_foreign_segment_between_clips_is_unexplained():
    frames = reel_frames()
    result = check(frames[:80] + FOREIGN[60:80] + frames[80:])
    assert statuses(result) == ["match", "match"] and result["verdict"] == "altered"
    assert result["unexplained"] == [[8.0, 10.0]]
    assert "aren't part of the signed reel" in result["summary"]


@pytest.mark.parametrize("seconds", [0.2, 0.3, 0.45])
@pytest.mark.parametrize("where", [TITLE, 80, 120])  # after the title card, between clips, at the end
def test_short_inserts_are_caught(where, seconds):
    """At 30 frames a second, 0.15 s of other footage is already too much to be rounding."""
    count = round(seconds * 30)
    frames = at_30_fps(reel_frames())
    result = check(frames[: where * 3] + FOREIGN[:count] + frames[where * 3 :], fps=30)
    assert result["verdict"] == "altered", result
    assert statuses(result) == ["match", "match"] and len(result["unexplained"]) == 1
    start, end = result["unexplained"][0]
    assert start == pytest.approx(where / FPS, abs=0.1) and end - start == pytest.approx(seconds, abs=0.1)


def test_one_glitched_frame_is_rounding():
    frames = at_30_fps(reel_frames())
    assert check(frames[:240] + FOREIGN[:1] + frames[240:], fps=30)["verdict"] == "verified"


@pytest.mark.parametrize("spread", [1, 3, 5])
def test_glitches_cant_be_saved_up(spread):
    """The allowance is for all glitches together: single foreign frames, over and over, are an edit."""
    frames = reel_frames()
    for k in range(TITLE + 5, TITLE + 45, spread + 1):
        frames[k] = FOREIGN[k]
    assert check(frames)["verdict"] in ("altered", "not_found")


def test_foreign_footage_where_two_clips_meet_is_caught():
    """The end of one clip and the start of the next replaced: 0.2 s each, neither one a lot on its own."""
    frames = reel_frames()
    frames[78:82] = FOREIGN[:4]
    result = check(frames)
    assert result["verdict"] == "altered" and statuses(result) == ["altered", "altered"]
    assert [clip["altered_at"] for clip in result["clips"]] == [[7.8], [8.0]]


def test_footage_hidden_between_the_frames_of_a_fast_copy_is_caught():
    """A 20 frames a second copy where every second frame is something else."""
    frames = [frame for k, real in enumerate(reel_frames()) for frame in (real, FOREIGN[k % 90])]
    assert check(frames, fps=20)["verdict"] in ("altered", "not_found")
    honest = [frame for frame in reel_frames() for _ in range(2)]
    assert check(honest, fps=20)["verdict"] == "verified"


def test_foreign_footage_flickering_with_the_title_card_is_caught():
    flicker = [CARD if k % 5 == 4 else FOREIGN[k] for k in range(95)]
    result = check(flicker + reel_frames()[TITLE:])
    assert result["verdict"] == "altered" and result["unexplained"][0][0] == 0.0


def test_the_moments_before_a_clip_are_not_the_title_card():
    """A fixed camera: the 3 s of film before clip 0 look almost like clip 0's first frame."""
    before = [nudge(FILM[50], 5)] * 30
    result = check([CARD] * TITLE + before + FILM[80:100] + FILM[200:240])
    assert result["verdict"] == "altered" and result["unexplained"], result


def test_the_frame_before_a_clip_is_not_a_title_card():
    """The game film itself has no title card, but the frame before clip 0 looks like clip 0's first one."""
    before = [nudge(FILM[50], 2)]
    result = check(FOREIGN[:20] + before + FILM[50:100] + FILM[200:240])
    assert result["title_card"] == {"status": "cut", "start": None, "end": None}


def test_a_clip_shown_twice_is_not_the_signed_reel():
    result = check(reel_frames() + FILM[50:100])
    assert statuses(result) == ["match", "match"] and result["verdict"] == "altered"
    assert result["unexplained"] == [[12.0, 17.0]]


def test_clips_cut_a_little_long_or_short_are_trimmed_not_altered():
    """Someone took clip 0 out of their reel by hand and left 0.4 s of it, or cut into clip 1."""
    left = check([CARD] * TITLE + FILM[50:54] + FILM[200:240])
    assert statuses(left) == ["trimmed", "match"] and left["verdict"] == "partial"
    late = check([CARD] * TITLE + FILM[205:240])
    assert statuses(late) == ["missing", "trimmed"] and late["verdict"] == "partial"


def test_black_at_the_ends_shows_nothing_so_it_hides_nothing():
    frames = [FOREIGN[0]] * 10 + reel_frames() + [FOREIGN[0]] * 10
    upload = upload_of(frames)
    upload.blank = np.array([k < 10 or k >= len(frames) - 10 for k in range(len(frames))])
    assert reel_judge.check_upload(upload, make_manifest())["verdict"] == "verified"
    upload.blank[5] = False  # one frame of something in the black is a glitch, half of them isn't
    assert reel_judge.check_upload(upload, make_manifest())["verdict"] == "verified"
    upload.blank[:5] = False
    assert reel_judge.check_upload(upload, make_manifest())["verdict"] == "altered"


def test_when_the_whole_picture_was_changed_we_dont_accuse_anyone():
    """A cropped or filtered copy: what matches is 5 bits off, and some frames are off too far."""
    frames = [nudge(frame, 5) for frame in reel_frames()]
    for k in range(50, 56):
        frames[k] = nudge(reel_frames()[k], MATCH_THRESHOLD + 3)
    result = check(frames)
    assert result["verdict"] == "unclear" and "doesn't mean it was edited" in result["summary"]


def test_a_copy_that_drops_repeated_frames():
    """Some apps save a still picture as one long frame: the title card is then a single frame."""
    frames = reel_frames()
    upload = upload_of(frames[:1] + frames[TITLE:])
    upload.times = np.array([0.0] + [k / FPS for k in range(TITLE, len(frames))])
    upload.duration = len(frames) / FPS
    result = reel_judge.check_upload(upload, make_manifest())
    assert result["verdict"] == "verified" and result["unexplained"] == []


def test_one_bad_moment_is_caught_at_its_time():
    frames = reel_frames()
    for k in (64, 65, 66):  # 6.4-6.6 s: the stored point at 6.5 s and both its neighbors
        frames[k] = FOREIGN[k]
    result = check(frames)
    assert result["verdict"] == "altered" and result["clips"][0]["altered_at"] == [6.4]
    assert result["clips"][0]["passed"] == result["clips"][0]["checked"] - 1


def test_frames_replaced_between_checkpoints_are_caught():
    """Every frame counts, not just the half-second points published in the manifest."""
    frames = reel_frames()
    for k in range(TITLE, TITLE + 50):
        if (k - TITLE) % 5 in (2, 3):  # keep each checkpoint and its neighbors, replace the rest
            frames[k] = FOREIGN[k]
    result = check(frames)
    first = result["clips"][0]
    assert first["passed"] == first["checked"]  # every published checkpoint still matches...
    assert first["status"] == "altered" and result["verdict"] == "altered"  # ...but the clip doesn't


def test_extra_footage_at_the_end_is_unexplained():
    result = check(reel_frames() + FOREIGN[:20])
    assert result["verdict"] == "altered" and result["unexplained"] == [[12.0, 14.0]]


def held(frames: list, seconds: float = 10) -> dict:
    """The answer for a copy whose last picture stays on screen (a song that lasts longer, say)."""
    return reel_judge.check_upload(replace(upload_of(frames), held=seconds), make_manifest())


@pytest.mark.parametrize("again", [0, 1])
def test_holding_the_reels_own_last_picture_hides_nothing(again):
    """again: a slower copy can show the last picture once more, after the signed reel is over."""
    assert held(reel_frames() + reel_frames()[-1:] * again)["verdict"] == "verified"
    assert held(FILM[210:230] + [FILM[229]] * again)["verdict"] == "partial"  # a piece of the reel


def test_holding_any_other_last_picture_counts_for_as_long_as_it_is_seen():
    result = held([*reel_frames(), FOREIGN[0]])
    assert result["verdict"] == "altered" and result["unexplained"] == [[12.0, 22.1]]
    result = held([*reel_frames(), Card(CARD.hash, RENAMED)])  # ClipIt's card, with another name on it
    assert result["verdict"] == "altered" and result["title_card"]["status"] == "changed"
    assert held([*reel_frames(), CARD])["verdict"] == "verified"  # its own card, held


def test_a_title_card_from_another_reel_is_not_verified():
    """Another athlete's card looks alike to a phash (same layout), but its picture differs."""
    frames = [Card(nudge(CARD.hash, 3), RENAMED)] * TITLE + reel_frames()[TITLE:]
    result = check(frames)
    assert statuses(result) == ["match", "match"] and result["verdict"] == "altered"
    assert result["title_card"] == {"status": "changed", "start": 0.0, "end": 3.0}
    assert "title card" in result["summary"] and result["unexplained"] == []


def test_one_lookalike_frame_does_not_make_another_card_match():
    """Of another athlete's card, often only a frame or two are close enough to be compared. A glitch is a
    wrong frame among right ones, so without a right one this must not say "the title card matches"."""
    frames = [Card(nudge(CARD.hash, 3), RENAMED)] + FOREIGN[: TITLE - 1] + reel_frames()[TITLE:]
    result = check(frames)
    assert result["verdict"] == "altered" and result["title_card"]["status"] == "changed"


def test_footage_in_place_of_the_title_card_is_unexplained():
    result = check(FOREIGN[:TITLE] + reel_frames()[TITLE:])
    assert statuses(result) == ["match", "match"] and result["verdict"] == "altered"
    assert result["title_card"]["status"] == "cut" and result["unexplained"] == [[0.0, 3.0]]


def test_a_different_video_is_not_found():
    result = check(FOREIGN[:99])
    assert result["verdict"] == "not_found" and statuses(result) == ["missing", "missing"]
    assert all(c["found_start"] is None and c["altered_at"] == [] for c in result["clips"])


def test_a_bad_signature_is_said_first():
    result = reel_judge.check_upload(upload_of(reel_frames()), make_manifest(), signature_valid=False)
    assert result["verdict"] == "verified" and result["signature_valid"] is False
    assert "signature" in result["summary"] and "can't be trusted" in result["summary"]


def test_added_footage_that_looks_like_the_next_clip_is_found_in_the_right_place():
    """The same pitch a moment later looks a lot like clip 1 (4 bits off), but the real clip 1 looks more
    like it. The real one counts, even though the look-alike comes first."""
    look_alike = [nudge(frame, 4) for frame in FILM[215:235]]
    added = FOREIGN[:7] + look_alike + FOREIGN[7:12]
    result = check([CARD] * TITLE + FILM[50:100] + added + FILM[200:240])
    assert result["verdict"] == "altered"
    assert statuses(result) == ["match", "match"]
    assert result["unexplained"] == [[8.0, 11.2]]
