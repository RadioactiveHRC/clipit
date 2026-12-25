"""Milestone 5 (builder's tests): perceptual hashes, and the manifest's small pure helpers.

The API-level behaviour (signing on render, verify pages, tampering) is covered by test_m5_spec_*.py;
these pin down the details those tests can't see: rounding, which frames get hashed, and when a
manifest is (and is never) rebuilt.
"""

from fractions import Fraction

import cv2
import numpy as np
import pytest

from clipit import fingerprint as fp
from clipit import manifest, reel_check, storage
from clipit.hashing import sha256_file
from clipit.videos import source_key
from tests import m5_spec_helpers as m5
from tests.test_m4_reels import make_reel
from tests.videos import make_test_video, textured_background


def frame(seed: int = 0, size=(640, 360)) -> np.ndarray:
    image = textured_background(*size, seed=seed)
    cv2.rectangle(image, (200, 100), (300, 250), (0, 0, 255), -1)  # something off-center, so mirroring shows
    return image


# --- fingerprint.py ---


def test_mask_box_rounds_outward_and_stays_inside():
    assert fp.mask_box((64, 64), (0.5, 0.5, 0.25, 0.25)) == (32, 32, 48, 48)
    # 0.51 * 64 = 32.6 -> 32 (down), 0.71 * 64 = 45.4 -> 46 (up); past the edge is cut at the edge.
    assert fp.mask_box((64, 64), (0.51, 0.9, 0.2, 0.2)) == (32, 57, 46, 64)
    assert fp.mask_box((180, 320), (0.0, 0.0, 1.0, 1.0)) == (0, 0, 320, 180)


@pytest.mark.parametrize("size", [(17, 31), (320, 180), (1280, 720), (1080, 1920), (3840, 2160)])
def test_every_frame_size_shrinks_to_the_same_grid(size):
    small = fp.shrink(frame(size=size))
    assert small.shape == (fp.WORK_SIZE, fp.WORK_SIZE) and small.dtype == np.uint8


def test_hashing_never_paints_on_the_callers_frame():
    image = frame()
    small = fp.shrink(image)
    before_image, before_small = image.copy(), small.copy()
    fp.frame_phash(image, (0.5, 0.5, 0.5, 0.5))
    fp.small_phash(small, (0.5, 0.5, 0.5, 0.5))
    assert np.array_equal(image, before_image) and np.array_equal(small, before_small)


def test_the_threshold_separates_copies_from_mirrors_and_other_pictures():
    image = frame(seed=1, size=(1280, 720))
    original = fp.frame_phash(image)
    # An honest copy: shrunk to 320x180 and squeezed through a poor JPEG.
    small = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 25])
    assert ok
    copy = cv2.imdecode(data, cv2.IMREAD_COLOR)
    assert fp.hamming(original, fp.frame_phash(copy)) <= fp.MATCH_THRESHOLD // 2
    assert fp.hamming(original, fp.frame_phash(image[:, ::-1])) > 2 * fp.MATCH_THRESHOLD  # mirrored
    blobs = np.random.default_rng(9).integers(0, 256, size=(12, 20, 3)).astype(np.uint8)
    another = cv2.resize(blobs, (1280, 720), interpolation=cv2.INTER_CUBIC)  # a different picture
    assert fp.hamming(original, fp.frame_phash(another)) > 2 * fp.MATCH_THRESHOLD


@pytest.mark.parametrize("bad", ["ABCDEF0123456789", "abc", "0123456789abcdefa", "0123456789abcdeg", "", 12])
def test_phash_from_hex_only_takes_16_lowercase_hex_characters(bad):
    with pytest.raises(ValueError):
        fp.phash_from_hex(bad)


@pytest.mark.parametrize("bad", [-1, 2**64])
def test_phash_hex_refuses_numbers_that_are_not_64_bit(bad):
    with pytest.raises(ValueError):
        fp.phash_hex(bad)


# --- manifest.py: which frames, which numbers ---


@pytest.mark.parametrize(
    "out_frames, rate, expected",
    [
        (50, Fraction(10), [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 49]),  # plus the last frame
        (46, Fraction(10), [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]),  # the last frame is already a half second
        (1, Fraction(30), [0]),
        (90, Fraction(30000, 1001), [0, 15, 30, 45, 60, 75, 89]),  # 29.97 fps: nearest whole frame
        (13, Fraction(25), [0, 12]),  # 12.5 frames rounds to 13, which is past the end: just the last
    ],
)
def test_sample_frames(out_frames, rate, expected):
    assert manifest.sample_frames(out_frames, rate) == expected


def test_clip_points_are_the_same_moment_on_both_clocks():
    plan = {"out_frames": 31, "source_start": 1.0}
    points = manifest.clip_points(plan, reel_start=3.0, rate=Fraction(30))
    assert points == [(0, 1.0, 3.0), (15, 1.5, 3.5), (30, 2.0, 4.0)]  # (frame of the clip, film t, reel t)


def test_clip_points_at_2997_fps_are_exact_frame_times():
    plan = {"out_frames": 16, "source_start": 10.01}
    (first, second) = manifest.clip_points(plan, reel_start=3.003, rate=Fraction(30000, 1001))
    assert first == (0, 10.01, 3.003)
    assert second[0] == 15  # half a second is 14.985 frames: the nearest whole frame is 15
    assert second[1:] == pytest.approx((10.01 + 15 * 1001 / 30000, 3.003 + 15 * 1001 / 30000), abs=1e-3)


def test_badge_fractions():
    reel = {"width": 1280, "height": 720, "badge": {"x": 1035, "y": 659, "width": 229, "height": 45}}
    assert manifest.badge_fractions(reel) == {"x": 0.809, "y": 0.915, "w": 0.179, "h": 0.062}


def test_every_frame_of_a_clip_is_hashed_in_order(tmp_path):
    clip = make_test_video(tmp_path / "clip.mp4", seconds=3, fps=10, use_ffmpeg=True)
    cap, every = cv2.VideoCapture(str(clip)), []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        every.append(image)
    cap.release()
    mask = (0.8, 0.9, 0.15, 0.08)
    assert manifest.hash_every_frame(clip, mask) == [fp.frame_phash(image, mask) for image in every]
    with pytest.raises(ValueError):
        manifest.hash_every_frame(tmp_path / "missing.mp4", mask)


# --- manifest.py: when a manifest is built ---


@pytest.fixture
def signed(client, store, found) -> dict:
    """A one-clip reel of the Milestone 4 fake game, rendered (and so signed)."""
    video_id, _ = found
    reel = make_reel(client, video_id, ["p1"]).json()
    assert reel["status"] == "done", reel
    return store.read_json(f"reels/{reel['reel_id']}/reel.json")


def test_a_signed_manifest_is_read_back_never_rebuilt(store, signed):
    reel_id = signed["reel_id"]
    first = manifest.ensure_signed(store, reel_id)
    edited = {**first[0], "player": {**first[0]["player"], "name": "Someone Else"}}
    store.write_json(manifest.manifest_key(reel_id), edited)
    assert manifest.ensure_signed(store, reel_id) == (edited, first[1])  # NOT quietly re-signed
    # Only if the signature file is missing (say, the server stopped between the two writes) is it
    # built again, from the film itself, so the edit is gone.
    store.delete(manifest.signature_key(reel_id))
    rebuilt, signature = manifest.ensure_signed(store, reel_id)
    assert rebuilt["player"]["name"] == first[0]["player"]["name"] and signature


def test_a_film_that_changed_on_disk_is_never_signed(store, signed):
    reel_id = signed["reel_id"]
    for name in ("manifest.json", "manifest.sig"):
        store.delete(f"reels/{reel_id}/{name}")
    film = store.local_path(source_key(store.read_json(f"videos/{signed['video_id']}/meta.json")))
    with open(film, "ab") as f:
        f.write(b"one extra byte")
    assert sha256_file(film) != signed["source_sha256"]
    with pytest.raises(manifest.NotSignable):
        manifest.ensure_signed(store, reel_id)
    assert not store.exists(manifest.manifest_key(reel_id))


def test_unfinished_or_unknown_reels_are_not_signable(store, signed):
    with pytest.raises(manifest.NotSignable):
        manifest.ensure_signed(store, "../../etc")
    with pytest.raises(manifest.NotSignable):
        manifest.ensure_signed(store, "zzzzzzzzzz")
    broken = {**signed, "reel_id": "broken0000", "status": "error"}
    store.write_json("reels/broken0000/reel.json", broken)
    with pytest.raises(manifest.NotSignable):
        manifest.ensure_signed(store, "broken0000")
    assert manifest.load_signed(store, "broken0000") is None


def test_a_reel_cut_from_a_film_with_a_wobbly_frame_rate_checks_out(tmp_path):
    """Phones film at a variable frame rate. The manifest hashes the cut source segments, which pick
    their frames by time exactly like the reel does, so the reel's own copy always verifies."""
    steady = m5.make_game(tmp_path / "steady.mp4", seed=3, seconds=20, fps=30, size=(320, 180))
    wobbly = "select='lt(n,300)+not(eq(mod(n,5),4))'"  # 30 fps for 10 s, then every 5th frame dropped
    film = m5.transform(
        steady, tmp_path / "phone.mp4", "-vf", wobbly, "-fps_mode", "passthrough", "-c:a", "copy"
    )
    store = storage.LocalStorage(tmp_path / "storage")
    with m5.client_for(store) as client:
        video_id = m5.upload(client, film)
        m5.write_plays(store, video_id, {"p1": (2.0, 6.0), "p2": (12.0, 16.0)})
        reel_id = m5.make_reel(client, store, video_id, ["p1", "p2"])["reel_id"]
        signed = client.get(f"/api/verify/{reel_id}").json()["manifest"]
        copy = tmp_path / "reel.mp4"
        copy.write_bytes(client.get(f"/api/reels/{reel_id}/reel.mp4").content)
    result = reel_check.check_video(copy, signed)
    assert result["verdict"] == "verified" and [c["status"] for c in result["clips"]] == ["match", "match"]
    assert result["exact_copy"] is True
