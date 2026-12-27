"""Milestone 5 (builder's tests): reading an uploaded copy (upload_frames.py) and title cards
(title_card.py), on real video files.

Copies squeezed into a square or tall video get black bars; those are found and cut off for a second
look. Title cards are compared square by square, so another athlete's card never passes.
"""

import base64
from fractions import Fraction

import numpy as np
import pytest

from clipit import fingerprint as fp
from clipit import overlays, reel_check, reel_render, title_card, upload_frames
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
        assert title_card.compare_cards(small, signed) == title_card.MATCH
        washed_out = (small * 0.85 + 25).astype(np.uint8)  # less contrast, brighter blacks
        assert title_card.compare_cards(washed_out, signed) == title_card.MATCH
    first_clip = fp.shrink(frames[title + 1])
    assert title_card.compare_cards(first_clip, signed) != title_card.MATCH


def card_picture(tmp_path, player: dict, *filters: str) -> np.ndarray:
    """A title card as a copy shows it: drawn, saved as video with these ffmpeg options, read back."""
    png, clean, copy = tmp_path / "card.png", tmp_path / "clean.mp4", tmp_path / "copy.mp4"
    overlays.title_card((1280, 720), player, "localhost:3000/v/k3j9x2m4qa").save(png)
    reel_render.render_title(png, clean, Fraction(30), 15)
    m5.transform(clean, copy, *filters)
    return fp.shrink(m5.read_frames(copy)[5])


GOOD, TERRIBLE = ("-crf", "28"), ("-vf", "scale=320:180", "-crf", "46")
CROPPED = ("-vf", "crop=iw*0.96:ih*0.96,scale=1280:720", "-crf", "20")


@pytest.mark.parametrize(
    "change, copy, expected",
    [
        ({}, GOOD, "match"),
        ({"name": "Juan Martínez"}, GOOD, "changed"),
        ({"number": "7"}, GOOD, "changed"),
        ({}, TERRIBLE, "unclear"),  # the right card, but too smeared to read: not an accusation
        ({"number": "7"}, TERRIBLE, "unclear"),
        ({"name": "Juan Martínez"}, TERRIBLE, "changed"),  # so different that it shows anyway
        ({}, CROPPED, "unclear"),
    ],
)
def test_comparing_title_cards(tmp_path, change, copy, expected):
    player = {"name": "José Martínez", "number": "10", "position": "Midfielder", "grad_year": 2028}
    signed = card_picture(tmp_path, player, "-crf", "16")
    seen = card_picture(tmp_path, {**player, **change}, *copy)
    assert title_card.compare_cards(seen, signed) == expected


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
    assert title_card.compare_cards(theirs, ours) == title_card.CHANGED


SHAPES = [(1280, 720), (640, 360), (960, 720), (406, 720), (720, 1280)]
ADDRESSES = ["k3j9x2m4qa", "iiiiiiiiii", "mwmwmwmwmw"]  # any address, the narrowest and the widest


def drawn_card(size: tuple[int, int], reel_id: str, **change) -> np.ndarray:
    player = {"name": "José Martínez", "number": "10", "position": "Midfielder", "grad_year": 2028, **change}
    card = overlays.title_card(size, player, f"localhost:3000/v/{reel_id}").convert("RGB")
    return fp.shrink(np.asarray(card)[:, :, ::-1])


@pytest.mark.parametrize("address", ADDRESSES)
@pytest.mark.parametrize("size", SHAPES)
@pytest.mark.parametrize(
    "change",
    [
        {"name": "Ava Chen", "number": "7"},
        {"name": "Juan Martínez"},
        {"number": "7"},
        {"number": "", "position": "", "grad_year": None},
    ],
)
def test_a_card_from_another_reel_is_changed_whatever_its_address_is(size, address, change):
    """Every reel has its own random address on the card. It must not decide what we say about the name."""
    signed, seen = drawn_card(size, ADDRESSES[0]), drawn_card(size, address, **change)
    assert title_card.compare_cards(seen, signed) == title_card.CHANGED


@pytest.mark.parametrize("size", SHAPES)
def test_the_fixed_words_look_the_same_on_every_card(size):
    """compare_cards uses them to find out how bad a copy is, so nothing may push them around."""
    cards = [drawn_card(size, address) for address in ADDRESSES]
    cards.append(drawn_card(size, "a", name="Bo", position=""))
    words = [card[title_card.WORDS_ROWS].astype(int) for card in cards]
    assert all(np.abs(other - words[0]).max() <= 1 for other in words[1:])
    assert np.ptp(words[0]) > 60  # and they really are in these rows
