"""Milestone 5 (builder's tests): reading an uploaded copy (upload_frames.py) and title cards
(title_card.py), on real video files.

Copies squeezed into a square or tall video get black bars; those are found and cut off for a second
look. Title cards are compared square by square, so another athlete's card never passes.
"""

import base64

import numpy as np
import pytest

from clipit import fingerprint as fp
from clipit import reel_check, title_card, upload_frames
from clipit.hashing import sha256_file
from tests import m5_spec_helpers as m5
from tests.videos import make_test_video

MASK = (0.8, 0.9, 0.15, 0.08)


@pytest.fixture(scope="module")
def game(tmp_path_factory):
    """Reel A of the Milestone 5 spec game (title card, then 2 clips), with its signed manifest."""
    return m5.signed_game(tmp_path_factory)


# --- Decoding ---


def test_hash_upload_keeps_at_most_30_frames_a_second(tmp_path):
    path = make_test_video(tmp_path / "fast.mp4", seconds=2, fps=60, use_ffmpeg=True)
    upload = upload_frames.hash_upload(path, [MASK, (0.8, 0.9, 0.1501, 0.08)])
    assert len(upload.hashes) == 1  # two masks that paint the same squares are hashed once
    assert 58 <= upload.times.size <= 61 and upload.gap == pytest.approx(1 / 30, abs=1e-3)
    assert upload.duration == pytest.approx(2.0, abs=0.05)
    assert (upload.width, upload.height) == (640, 360) and upload.sha256 == sha256_file(path)
    assert upload.bars == (0, 0, 0, 0) and upload.pictures == {}


def test_files_that_are_not_videos_or_too_long_are_refused(tmp_path, monkeypatch):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"this is not a video" * 100)
    with pytest.raises(reel_check.UnreadableVideo):
        upload_frames.hash_upload(junk, [MASK])
    monkeypatch.setattr(upload_frames, "MAX_SECONDS", 1.0)
    with pytest.raises(reel_check.VideoTooLong):
        upload_frames.hash_upload(make_test_video(tmp_path / "long.mp4", seconds=4), [MASK])


# --- Black bars ---


@pytest.mark.parametrize(
    "rows, columns, expected",
    [
        ([0] * 360, [0] * 640, (0, 0, 0, 0)),  # no bars
        ([20] * 60 + [0] * 240 + [20] * 60, [0] * 640, (60, 60, 0, 0)),  # letterboxed (bars top and bottom)
        ([0] * 360, [20] * 100 + [0] * 440 + [20] * 100, (0, 0, 100, 100)),  # pillarboxed
        ([20] * 2 + [0] * 358, [0] * 640, (0, 0, 0, 0)),  # 2 rows: encoder padding, not a bar
        ([18] * 60 + [0] * 300, [0] * 640, (0, 0, 0, 0)),  # dark in 18 of 20 frames only: a dark scene
        ([20] * 300 + [0] * 60, [0] * 640, (0, 0, 0, 0)),  # "bars" over most of it: just a dark video
    ],
)
def test_find_bars(rows, columns, expected):
    assert upload_frames.find_bars(np.array(rows), np.array(columns), samples=20) == expected


@pytest.mark.parametrize(
    "pad, bars",
    [
        ("pad=640:480:0:60:black", (60, 60, 0, 0)),  # 4:3, letterboxed
        ("pad=640:1138:0:389:black", (389, 389, 0, 0)),  # 9:16, a phone's tall video
        ("pad=854:360:107:0:black", (0, 0, 107, 107)),  # pillarboxed
    ],
)
def test_a_copy_with_black_bars_still_checks_out(game, tmp_path, pad, bars):
    copy = m5.transform(game.paths["a"], tmp_path / "barred.mp4", "-vf", pad, "-c:a", "copy")
    upload = upload_frames.hash_upload(copy, [MASK])
    assert all(abs(seen - want) <= 2 for seen, want in zip(upload.bars, bars, strict=True)), upload.bars
    result = reel_check.check_video(copy, game.verify["a"]["manifest"])
    assert result["verdict"] == "verified", result
    assert result["title_card"]["status"] == "match"


# --- Title cards ---


def test_a_title_card_picture_round_trips_as_text():
    small = np.random.default_rng(1).integers(0, 256, size=(64, 64)).astype(np.uint8)
    assert np.array_equal(title_card.picture_from_text(title_card.picture_text(small)), small)


@pytest.mark.parametrize("bad", ["", "not base64!", base64.b64encode(b"short").decode(), 12, None])
def test_a_title_card_picture_must_be_64_by_64_base64(bad):
    with pytest.raises(ValueError):
        title_card.picture_from_text(bad)


def test_the_signed_title_card_is_the_reels_own_card(game):
    reel = game.verify["a"]["manifest"]["reel"]
    signed = title_card.picture_from_text(reel["title_card"]["picture"])
    frames = m5.read_frames(game.paths["a"])
    title = round(reel["title_card_seconds"] * m5.FPS)
    for frame in frames[:title]:
        small = fp.shrink(frame)
        assert title_card.same_card(small, signed)
        washed_out = (small * 0.85 + 25).astype(np.uint8)  # less contrast, brighter blacks
        assert title_card.same_card(washed_out, signed)
    assert not title_card.same_card(fp.shrink(frames[title + 1]), signed)  # the first clip


def test_another_athletes_card_is_not_the_same_card(tmp_path, game):
    """A reel for someone else: the same layout and colors, other words on it."""
    other = dict(m5.PLAYER, name="Ava Chen", number="7")
    store = game.store
    with m5.client_for(store) as client:
        reel = client.post(
            f"/api/videos/{game.video_id}/reels", json={"player": other, "play_ids": ["p1"]}
        ).json()
        path = tmp_path / "other.mp4"
        path.write_bytes(client.get(f"/api/reels/{reel['reel_id']}/reel.mp4").content)
    theirs = fp.shrink(m5.read_frames(path)[5])
    ours = title_card.picture_from_text(game.verify["a"]["manifest"]["reel"]["title_card"]["picture"])
    assert title_card.picture_difference(theirs, ours) > title_card.SQUARE_LIMIT
