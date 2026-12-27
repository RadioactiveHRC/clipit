"""Milestone 5 (builder's tests): reading an uploaded copy (upload_frames.py), on real video files.

Copies squeezed into a square or tall video get black bars; those are found and cut off for a second look.
"""

import numpy as np
import pytest

from clipit import reel_check, upload_frames
from clipit.hashing import sha256_file
from tests import m5_spec_helpers as m5
from tests.videos import make_test_video

MASK = (0.8, 0.9, 0.15, 0.08)


@pytest.fixture(scope="module")
def game(tmp_path_factory):
    """Reel A of the Milestone 5 spec game (title card, then 2 clips), with its signed manifest."""
    return m5.signed_game(tmp_path_factory)


# --- Decoding ---


def test_every_frame_of_a_fast_copy_is_looked_at(tmp_path):
    """Skipping frames would be quicker, but then something could be hidden on the skipped ones."""
    path = make_test_video(tmp_path / "fast.mp4", seconds=2, fps=60, use_ffmpeg=True)
    upload = upload_frames.hash_upload(path, [MASK, (0.8, 0.9, 0.1501, 0.08)])
    assert len(upload.hashes) == 1  # two masks that paint the same squares are hashed once
    assert 118 <= upload.times.size <= 121 and upload.gap == pytest.approx(1 / 60, abs=1e-3)
    assert upload.duration == pytest.approx(2.0, abs=0.05)
    assert (upload.width, upload.height) == (640, 360) and upload.sha256 == sha256_file(path)
    assert upload.bars == (0, 0, 0, 0) and upload.pictures == {} and not upload.blank.any()


def test_black_frames_are_marked_blank(game, tmp_path):
    fade = "tpad=start_duration=1:start_mode=add:color=black"
    copy = m5.transform(game.paths["a"], tmp_path / "black.mp4", "-vf", fade)
    upload = upload_frames.hash_upload(copy, [MASK])
    assert upload.blank[:9].all() and not upload.blank[12:].any()
    assert reel_check.check_video(copy, game.verify["a"]["manifest"])["verdict"] == "verified"


def test_files_that_are_not_videos_or_too_long_are_refused(tmp_path, monkeypatch):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"this is not a video" * 100)
    with pytest.raises(reel_check.UnreadableVideo):
        upload_frames.hash_upload(junk, [MASK])
    monkeypatch.setattr(upload_frames, "MAX_SECONDS", 1.0)
    with pytest.raises(reel_check.VideoTooLong):
        upload_frames.hash_upload(make_test_video(tmp_path / "long.mp4", seconds=4), [MASK])
    monkeypatch.setattr(upload_frames, "MAX_SECONDS", 600.0)
    monkeypatch.setattr(upload_frames, "MAX_FRAMES", 20)  # short, but with too many frames to go through
    with pytest.raises(reel_check.VideoTooLong):
        upload_frames.hash_upload(make_test_video(tmp_path / "dense.mp4", seconds=4), [MASK])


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
