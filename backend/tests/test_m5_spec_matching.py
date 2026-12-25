"""Milestone 5 spec tests, part 2: perceptual hashes, and checking a copy of a reel against its manifest.

Written from the Milestone 5 design only. The reels are real ones, rendered and signed through the
API from a panning fake game (see m5_spec_helpers.py), then copied in the ways people really copy
videos: re-encoded, shrunk, trimmed, cut down to one clip... and tampered with: mirrored, a few
seconds of another video spliced in, a clip swapped for a different moment of the same game.

Reel A (10 fps, 640x360): title card 0-3 s, clip 0 = game 2-7 s at reel 3-8 s,
clip 1 = game 10-14 s at reel 8-12 s. Reel B: title card, then game 15.5-18.5 s.
"""

from __future__ import annotations

import time

import cv2
import imagehash
import numpy as np
import pytest
from PIL import Image

from clipit import fingerprint, reel_check
from tests import m5_spec_helpers as m5

VERDICTS = {"verified", "partial", "altered", "not_found"}
RESULT_KEYS = {"verdict", "reel_id", "exact_copy", "signature_valid", "threshold", "upload", "clips"}
RESULT_KEYS |= {"unexplained", "summary"}
# Where a clip is found may be off by a frame or two: with a +-1 frame window, neighbouring offsets
# can match every point too, and ties go to the offset closest to the previous clip's (spec step 3).
FOUND_SLACK = 0.25


@pytest.fixture(scope="session")
def game(tmp_path_factory):
    return m5.signed_game(tmp_path_factory)


@pytest.fixture(scope="session")
def copies(tmp_path_factory):
    return tmp_path_factory.mktemp("m5-copies")


def manifest(game, name: str = "a") -> dict:
    return game.verify[name]["manifest"]


def check(path, game, name: str = "a", **kwargs) -> dict:
    result = reel_check.check_video(path, manifest(game, name), **kwargs)
    assert RESULT_KEYS <= set(result), set(result)
    assert result["verdict"] in VERDICTS and isinstance(result["summary"], str) and result["summary"]
    assert result["threshold"] == fingerprint.MATCH_THRESHOLD
    return result


def problems(result: dict) -> list[float]:
    """Every upload time the checker flagged: altered frames, and the start of unexplained stretches."""
    times = [t for clip in result["clips"] for t in clip["altered_at"]]
    return sorted(times + [start for start, _ in result["unexplained"]])


# --- fingerprint.py on its own ---


def textured(width: int = 640, height: int = 360, seed: int = 3) -> np.ndarray:
    return m5.noise_field(seed, width, height)


def imagehash_int(image_bgr: np.ndarray) -> int:
    return int(str(imagehash.phash(Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)))), 16)


def test_the_settings_are_sensible():
    assert fingerprint.HASH_EVERY_SECONDS == 0.5
    # Re-encoded/shrunk copies of the same frame are 0-4 bits apart (badge hidden); mirrored frames
    # 24+ and other moments 18+ (see m5_spec_helpers.py). The threshold must sit between them.
    assert isinstance(fingerprint.MATCH_THRESHOLD, int) and 4 <= fingerprint.MATCH_THRESHOLD <= 16


def test_hamming_and_hex():
    assert fingerprint.hamming(0, 0) == 0
    assert fingerprint.hamming(0, 2**64 - 1) == 64
    assert fingerprint.hamming(0b1011, 0b0001) == fingerprint.hamming(0b0001, 0b1011) == 2
    assert fingerprint.phash_hex(0) == "0" * 16
    assert fingerprint.phash_hex(2**64 - 1) == "f" * 16
    assert fingerprint.phash_hex(0xABC) == "0000000000000abc"
    for value in (0, 1, 0xDEADBEEF, 2**63, 2**64 - 1, 0x0123456789ABCDEF):
        text = fingerprint.phash_hex(value)
        assert len(text) == 16 and text == text.lower()
        assert fingerprint.phash_from_hex(text) == value


def test_frame_phash_is_imagehashs_phash():
    image = textured()
    h = fingerprint.frame_phash(image)
    assert isinstance(h, int) and 0 <= h < 2**64
    assert fingerprint.hamming(h, imagehash_int(image)) <= 4
    assert fingerprint.frame_phash(image) == h  # the same picture always gives the same hash
    assert fingerprint.hamming(h, fingerprint.frame_phash(textured(seed=4))) > 16  # another picture


@pytest.mark.parametrize("size", [(17, 31), (1920, 1080), (1080, 1920), (321, 179)])
def test_frame_phash_works_for_any_frame_size(size):
    image = textured(*size)
    h = fingerprint.frame_phash(image, mask=(0.8, 0.85, 0.2, 0.15))
    assert 0 <= h < 2**64


def test_the_mask_hides_its_corner_completely():
    mask = (0.5, 0.5, 0.5, 0.5)  # the bottom-right quarter, as fractions of the frame
    image = textured()
    changed = image.copy()
    # Paint well inside the masked area (2 px in from its edges, so rounding can't matter).
    changed[182:358, 322:638] = 255
    before = image.copy()
    assert fingerprint.frame_phash(image, mask) == fingerprint.frame_phash(changed, mask)
    assert np.array_equal(image, before)  # the caller's frame is not painted on
    assert fingerprint.hamming(fingerprint.frame_phash(image), fingerprint.frame_phash(changed)) > 4


def test_the_mask_is_in_fractions_so_it_fits_any_size():
    mask = (0.8, 0.85, 0.2, 0.15)
    big = textured(1280, 720)
    small = cv2.resize(big, (320, 180), interpolation=cv2.INTER_AREA)
    assert fingerprint.hamming(fingerprint.frame_phash(big, mask), fingerprint.frame_phash(small, mask)) <= 4
    # A badge-like dark pill in the masked corner of the small copy changes nothing.
    small[160:176, 262:316] //= 3
    assert fingerprint.hamming(fingerprint.frame_phash(big, mask), fingerprint.frame_phash(small, mask)) <= 4


# --- check_video: copies that should pass ---


def assert_all_found(result: dict, game, shift: float = 0.0, name: str = "a") -> None:
    """Every clip of the signed reel is in the file, `shift` seconds earlier than in the reel."""
    for clip, signed in zip(result["clips"], manifest(game, name)["clips"], strict=True):
        assert clip["index"] == signed["index"]
        assert clip["status"] == "match", clip
        assert clip["checked"] == len(signed["frames"]) and clip["passed"] == clip["checked"], clip
        assert clip["altered_at"] == []
        assert clip["source_start"] == pytest.approx(signed["source_start"], abs=0.01)
        assert clip["source_end"] == pytest.approx(signed["source_end"], abs=0.01)
        assert clip["found_start"] == pytest.approx(signed["reel_start"] - shift, abs=FOUND_SLACK)
        assert clip["found_end"] == pytest.approx(signed["reel_end"] - shift, abs=FOUND_SLACK)


def test_the_exact_reel_is_verified(game):
    started = time.monotonic()
    result = check(game.paths["a"], game, signature_valid=True)
    assert time.monotonic() - started < 10  # a 12 s reel: well under the "few seconds a minute" budget
    assert result["verdict"] == "verified" and result["exact_copy"] is True
    assert result["signature_valid"] is True and result["reel_id"] == game.reels["a"]["reel_id"]
    assert result["unexplained"] == []
    assert result["upload"]["width"] == 640 and result["upload"]["height"] == 360
    assert result["upload"]["duration"] == pytest.approx(game.reels["a"]["duration"], abs=0.15)
    assert_all_found(result, game)
    assert check(game.paths["a"], game)["signature_valid"] is None  # not told: not claimed


@pytest.mark.parametrize(
    "name, how",
    [
        # low quality AND shrunk
        ("crf35-320x180", ["-vf", "scale=320:180", "-c:v", "libx264", "-crf", "35"]),
        ("25fps", ["-r", "25", "-c:v", "libx264", "-crf", "30"]),  # another frame rate (frames repeated)
        ("1280x720", ["-vf", "scale=1280:720", "-c:v", "libx264", "-crf", "28"]),  # blown up
    ],
)
def test_reencoded_and_resized_copies_are_verified(game, copies, name, how):
    path = m5.transform(game.paths["a"], copies / f"reencoded-{name}.mp4", *how)
    result = check(path, game, signature_valid=True)
    assert result["verdict"] == "verified", result
    assert result["exact_copy"] is False
    assert result["unexplained"] == []
    assert_all_found(result, game)
    if name == "crf35-320x180":
        assert (result["upload"]["width"], result["upload"]["height"]) == (320, 180)


def test_a_copy_without_the_title_card_still_checks_out(game, copies):
    title = manifest(game)["reel"]["title_card_seconds"]
    path = m5.transform(
        game.paths["a"], copies / "no-title.mp4", "-c:v", "libx264", "-crf", "23", before_input=["-ss", title]
    )
    result = check(path, game)
    assert result["verdict"] in ("verified", "partial"), result
    assert result["exact_copy"] is False and result["unexplained"] == []
    assert_all_found(result, game, shift=title)


def test_one_clip_on_its_own_is_partial(game, copies):
    """A recruiter was sent just clip 1: everything in the file checks out, clip 0 simply isn't there."""
    clip = manifest(game)["clips"][1]
    length = clip["reel_end"] - clip["reel_start"]
    path = m5.transform(
        game.paths["a"], copies / "clip-1.mp4", "-t", f"{length:.3f}", "-c:v", "libx264", "-crf", "23",
        before_input=["-ss", f"{clip['reel_start']:.3f}"],
    )  # fmt: skip
    result = check(path, game)
    assert result["verdict"] == "partial", result
    first, second = result["clips"]
    assert first["status"] == "missing" and first["found_start"] is None and first["found_end"] is None
    assert second["status"] == "match" and second["found_start"] == pytest.approx(0.0, abs=FOUND_SLACK)
    assert result["unexplained"] == []


# --- check_video: copies that must NOT pass ---


def test_a_different_video_is_not_found(game):
    result = check(game.other, game)
    assert result["verdict"] == "not_found", result
    assert result["exact_copy"] is False
    assert all(clip["status"] == "missing" for clip in result["clips"])


def test_a_mirrored_copy_is_not_verified(game, copies):
    path = m5.transform(game.paths["a"], copies / "mirrored.mp4", "-vf", "hflip", "-c:v", "libx264")
    result = check(path, game)
    assert result["verdict"] in ("not_found", "altered"), result
    assert all(clip["status"] != "match" for clip in result["clips"])


def test_a_spliced_in_foreign_segment_is_caught_where_it_starts(game, copies):
    """1.5 s of another video pushed into the middle of clip 0 (at 6.7 s, 3.7 s into the clip)."""
    reel = m5.read_frames(game.paths["a"])
    foreign = m5.read_frames(game.other)[50:65]
    insert_at = 67  # frame number = 6.7 s at 10 fps
    path = m5.write_frames(copies / "spliced.mp4", reel[:insert_at] + foreign + reel[insert_at:], m5.FPS)
    result = check(path, game)
    assert result["verdict"] == "altered", result
    flagged = problems(result)
    assert flagged, result
    assert flagged[0] == pytest.approx(6.7, abs=0.6)  # the first problem is where the insert starts...
    assert flagged[0] >= 6.7 - 0.15  # ...and nothing before it is blamed
    assert result["clips"][0]["status"] == "altered"
    # Clip 1 is untouched, just 1.5 s later in the file: it is found there on its own.
    assert result["clips"][1]["status"] == "match"
    assert result["clips"][1]["found_start"] == pytest.approx(8.0 + 1.5, abs=FOUND_SLACK)


def test_a_clip_swapped_for_another_moment_of_the_same_game_is_caught(game, copies):
    """Clip 1 (game 10-14 s) replaced by game 15-19 s: same field, same camera, wrong moment."""
    reel = m5.read_frames(game.paths["a"])
    other_moment = m5.read_frames(game.game)[150:190]
    path = m5.write_frames(copies / "swapped.mp4", reel[:80] + other_moment + reel[120:], m5.FPS)
    result = check(path, game)
    assert result["verdict"] == "altered", result
    assert result["clips"][0]["status"] == "match"
    assert result["clips"][1]["status"] in ("missing", "altered")
    # Somewhere in 8-12 s of the file is reported as not from the signed reel.
    assert any(8.0 - 0.15 <= t < 12.0 for t in problems(result)), result


# --- match_manifest: which signed reel is this? ---


def test_match_manifest_picks_the_right_reel(game, copies):
    a, b = manifest(game, "a"), manifest(game, "b")
    assert reel_check.match_manifest(game.paths["a"], [b, a])["reel_id"] == a["reel_id"]
    assert reel_check.match_manifest(game.paths["b"], [a, b])["reel_id"] == b["reel_id"]
    small = m5.transform(game.paths["b"], copies / "b-small.mp4", "-vf", "scale=320:180", "-crf", "35")
    assert reel_check.match_manifest(small, [a, b])["reel_id"] == b["reel_id"]
    assert reel_check.match_manifest(game.other, [a, b]) is None
    assert reel_check.match_manifest(game.paths["a"], []) is None
    # Reel B's check: clips of reel A are not reel B (different moments of the same game).
    assert check(game.paths["a"], game, "b")["verdict"] in ("not_found", "altered")
