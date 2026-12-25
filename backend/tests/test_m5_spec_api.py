"""Milestone 5 spec tests, part 3: the verify endpoints, from a recruiter's side.

Written from the Milestone 5 design only. Uses reels rendered through the real API from the panning
fake game in m5_spec_helpers.py (reel A = game 2-7 s and 10-14 s, reel B = game 15.5-18.5 s).

- GET /api/verify/<id>: the signed manifest, re-checked on every visit, with links to the reel and
  to each clip's matching stretch of the original film (and ONLY those stretches: never the game).
- The manifest holds exactly what the design lists, and its frame hashes really are of the film at
  the moments it claims.
- GET /api/verify/<id>/manifest.json: everything needed to check the signature offline.
- Bad ids, unfinished reels and unknown clips are 404s; the private key never leaves the server.
"""

from __future__ import annotations

import base64
import copy
import json
import re

import numpy as np
import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization

from clipit import fingerprint, media, signing
from clipit import manifest as manifest_mod
from clipit.hashing import sha256_file
from tests import m5_spec_helpers as m5

TOP_KEYS = {"version", "kind", "reel_id", "created_at", "signed_at", "player", "source", "reel", "hashing"}
TOP_KEYS |= {"clips"}


@pytest.fixture(scope="session")
def game(tmp_path_factory):
    return m5.signed_game(tmp_path_factory)


@pytest.fixture
def api(game):
    """An API client on the shared game's storage."""
    with m5.client_for(game.store) as client:
        yield client


def canonical(manifest: dict) -> bytes:
    """What the design says is signed, written out by hand (no ClipIt code), as an outsider would."""
    return json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def raw_public(key) -> bytes:
    return key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def badge_mask(manifest: dict) -> tuple[float, float, float, float]:
    badge = manifest["reel"]["badge"]
    return badge["x"], badge["y"], badge["w"], badge["h"]


def expected_reel_times(clip: dict, fps: float) -> list[float]:
    """Every 0.5 s from the clip's first frame, plus its last frame (reel_end - one frame)."""
    last = clip["reel_end"] - 1 / fps
    times = [clip["reel_start"] + 0.5 * k for k in range(1000) if 0.5 * k <= last - clip["reel_start"] + 1e-6]
    if abs(times[-1] - last) > 1e-3:
        times.append(last)
    return times


# --- GET /api/verify/<id> ---


def test_the_verify_page_data(game):
    for name in ("a", "b"):
        reel, verify = game.reels[name], game.verify[name]
        reel_id = reel["reel_id"]
        assert verify["reel_id"] == reel_id and verify["signature_valid"] is True
        assert verify["key_fingerprint"] == game.public["fingerprint"]
        assert verify["reel_video_url"] == f"/api/reels/{reel_id}/reel.mp4"
        # The signature really is the server key's signature of this manifest (checked by hand).
        key = m5.public_key_from(game.public)
        key.verify(base64.b64decode(verify["signature"]), canonical(verify["manifest"]))
        assert len(verify["clips"]) == len(reel["clips"]) == len(verify["manifest"]["clips"])
        for row, signed in zip(verify["clips"], verify["manifest"]["clips"], strict=True):
            for field in ("index", "source_start", "source_end", "reel_start", "reel_end"):
                assert row[field] == pytest.approx(signed[field], abs=1e-3)
            assert row["source_video_url"] == f"/api/verify/{reel_id}/source/{row['index']}.mp4"
        # Privacy: nothing here leads to the full game film (its id would unlock /api/videos/<id>/source).
        assert game.video_id not in json.dumps(verify)


def test_the_signed_manifest_holds_what_the_design_says(game):
    for name in ("a", "b"):
        reel, manifest = game.reels[name], game.verify[name]["manifest"]
        assert set(manifest) == TOP_KEYS
        assert (manifest["version"], manifest["kind"]) == (1, "clipit-reel-manifest")
        assert manifest["reel_id"] == reel["reel_id"] and manifest["created_at"] == reel["created_at"]
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z", manifest["signed_at"])
        assert manifest["player"] == m5.PLAYER  # signed, so nobody can swap the name on the title card
        source = manifest["source"]
        assert source["sha256"] == game.meta["sha256"] == sha256_file(game.game)
        assert source["duration"] == pytest.approx(game.meta["duration"], abs=1e-3)
        assert (source["width"], source["height"]) == (m5.W, m5.H)
        assert source["fps"] == pytest.approx(m5.FPS, abs=1e-3)
        signed_reel = manifest["reel"]
        assert signed_reel["sha256"] == sha256_file(game.paths[name])
        assert signed_reel["duration"] == pytest.approx(reel["duration"], abs=1e-3)
        assert (signed_reel["width"], signed_reel["height"]) == (reel["width"], reel["height"])
        assert signed_reel["title_card_seconds"] == pytest.approx(reel["title_card_seconds"], abs=1e-3)
        badge, size = reel["badge"], (reel["width"], reel["height"])
        x, y, w, h = badge_mask(manifest)
        assert x == pytest.approx(badge["x"] / size[0], abs=1.1e-3)
        assert y == pytest.approx(badge["y"] / size[1], abs=1.1e-3)
        assert w == pytest.approx(badge["width"] / size[0], abs=1.1e-3)
        assert h == pytest.approx(badge["height"] / size[1], abs=1.1e-3)
        assert x > 0.5 and y > 0.5 and x + w <= 1.001 and y + h <= 1.001 and w * h < 0.04
        assert manifest["hashing"] == {
            "algorithm": "phash-64",
            "every_seconds": 0.5,
            "masked": "badge",
            "match_threshold": fingerprint.MATCH_THRESHOLD,
        }
        assert [clip["index"] for clip in manifest["clips"]] == list(range(len(reel["clips"])))
        for clip, saved in zip(manifest["clips"], reel["clips"], strict=True):
            assert set(clip) == {"index", "source_start", "source_end", "reel_start", "reel_end", "frames"}
            for field in ("source_start", "source_end", "reel_start", "reel_end"):
                assert clip[field] == pytest.approx(saved[field], abs=1e-3)
            reel_times = [point["reel_t"] for point in clip["frames"]]
            assert reel_times == pytest.approx(expected_reel_times(clip, reel["fps"]), abs=1e-3)
            for point in clip["frames"]:
                assert set(point) == {"source_t", "reel_t", "phash"}
                assert re.fullmatch(r"[0-9a-f]{16}", point["phash"])
                # The same moment on both clocks: seconds into the clip are the same in film and reel.
                into_reel = point["reel_t"] - clip["reel_start"]
                assert point["source_t"] - clip["source_start"] == pytest.approx(into_reel, abs=2e-3)


def test_the_frame_hashes_are_of_the_film_at_the_claimed_moments(game):
    manifest = game.verify["a"]["manifest"]
    mask = badge_mask(manifest)
    film, reel = m5.read_frames(game.game), m5.read_frames(game.paths["a"])
    threshold = fingerprint.MATCH_THRESHOLD
    for clip in manifest["clips"]:
        for point in clip["frames"]:
            stored = fingerprint.phash_from_hex(point["phash"])
            at = round(point["source_t"] * m5.FPS)
            assert fingerprint.hamming(stored, fingerprint.frame_phash(film[at], mask)) <= 4, point
            reel_frame = reel[round(point["reel_t"] * m5.FPS)]
            assert fingerprint.hamming(stored, fingerprint.frame_phash(reel_frame, mask)) <= threshold, point
            # One second earlier (or later) in the film is clearly NOT this moment.
            other = at - 10 if at >= 10 else at + 10
            assert fingerprint.hamming(stored, fingerprint.frame_phash(film[other], mask)) > threshold


def test_build_manifest_is_repeatable(api, game):
    """Hash the same film again: the same manifest (only signed_at may differ)."""
    reel_id = game.reels["a"]["reel_id"]
    rebuilt = manifest_mod.build_manifest(game.store, game.store.read_json(f"reels/{reel_id}/reel.json"))
    saved = copy.deepcopy(game.verify["a"]["manifest"])
    rebuilt.pop("signed_at", None)
    saved.pop("signed_at")
    assert rebuilt == saved


# --- The manifest download: check it yourself, offline ---


def test_anyone_can_check_the_signature_offline(api, game):
    reel_id = game.reels["a"]["reel_id"]
    response = api.get(f"/api/verify/{reel_id}/manifest.json")
    assert response.status_code == 200
    assert "attachment" in response.headers.get("content-disposition", "")
    bundle = json.loads(response.content)
    assert {"manifest", "signature", "public_key"} <= set(bundle)
    assert bundle["manifest"] == game.verify["a"]["manifest"]
    assert bundle["signature"] == game.verify["a"]["signature"]
    key = m5.public_key_from(bundle["public_key"])
    assert raw_public(key) == base64.b64decode(game.public["public_key"])
    signature = base64.b64decode(bundle["signature"])
    key.verify(signature, canonical(bundle["manifest"]))  # raises InvalidSignature if it doesn't match
    edited = copy.deepcopy(bundle["manifest"])
    edited["clips"][0]["source_start"] += 1.0
    with pytest.raises(InvalidSignature):
        key.verify(signature, canonical(edited))
    assert game.video_id not in response.text


# --- The public source segments ---


def test_each_clip_has_its_own_stretch_of_film_without_the_badge(api, game, tmp_path):
    reel = game.reels["a"]
    badge = reel["badge"]
    corner = (slice(badge["y"], badge["y"] + badge["height"]), slice(badge["x"], badge["x"] + badge["width"]))
    film, reel_frames = m5.read_frames(game.game), m5.read_frames(game.paths["a"])
    for clip in game.verify["a"]["clips"]:
        response = api.get(clip["source_video_url"])
        assert response.status_code == 200 and response.headers["content-type"] == "video/mp4"
        assert response.content.find(b"moov") < response.content.find(b"mdat")  # +faststart
        ranged = api.get(clip["source_video_url"], headers={"Range": "bytes=0-99"})
        assert ranged.status_code == 206 and len(ranged.content) == 100
        path = tmp_path / f"source-{clip['index']}.mp4"
        path.write_bytes(response.content)
        info = media.probe_video(path)
        assert (info["width"], info["height"]) == (reel["width"], reel["height"])
        frames_in_reel = round((clip["reel_end"] - clip["reel_start"]) * reel["fps"])
        assert abs(info["frame_count"] - frames_in_reel) <= 1
        described = "\n".join(m5.streams(path))
        assert "Video: h264" in described and "Audio: aac" in described  # the game's sound is kept
        segment = m5.read_frames(path)
        first_film, first_reel = round(clip["source_start"] * m5.FPS), round(clip["reel_start"] * m5.FPS)
        for k in range(0, len(segment), 7):
            original = film[first_film + k].astype(int)
            assert np.abs(segment[k] - original).mean() < 4, (clip["index"], k)  # the same frame
            assert np.abs(segment[k][corner] - original[corner]).mean() < 6  # ...with NO badge on it
            in_reel = reel_frames[first_reel + k][corner]
            assert np.abs(in_reel - original[corner]).mean() > 8  # (the reel has one)


def test_only_the_clips_footage_is_public(api, game):
    reel_id, count = game.reels["a"]["reel_id"], len(game.reels["a"]["clips"])
    for index in (str(count), "99", "-1"):
        assert api.get(f"/api/verify/{reel_id}/source/{index}.mp4").status_code == 404, index
    assert api.get(f"/api/verify/{reel_id}/source/abc.mp4").status_code in (404, 422)
    assert api.get(f"/api/verify/{reel_id}/source/../../videos").status_code == 404
    # The verify pages are unlisted: there is no index of reels.
    for listing in ("/api/verify", "/api/verify/"):
        assert api.get(listing).status_code in (404, 405), listing


def test_bad_reel_ids_are_404_and_never_touch_the_disk(api, game, monkeypatch):
    touched = []
    for name in ("exists", "local_path", "read_bytes", "read_json"):
        original = getattr(game.store, name)
        monkeypatch.setattr(game.store, name, lambda key, _o=original: (touched.append(key), _o(key))[1])
    for bad in ("ABCDEFGHIJ", "abc", "abcdefghijk", "abcde.fghi", "abcde%00ghi"):
        response = api.get(f"/api/verify/{bad}")
        assert response.status_code == 404 and response.json()["detail"] == "Reel not found.", bad
        assert api.get(f"/api/verify/{bad}/manifest.json").status_code == 404, bad
        assert api.get(f"/api/verify/{bad}/source/0.mp4").status_code == 404, bad
    assert touched == []
    unknown = api.get("/api/verify/zzzzzzzzzz")
    assert unknown.status_code == 404 and unknown.json()["detail"] == "Reel not found."


def test_the_private_key_never_leaves_the_server(api, game):
    pem = game.store.local_path("keys/signing_key.pem").read_text()
    private = serialization.load_pem_private_key(pem.encode(), password=None)
    secret = private.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
    )
    reel_id = game.reels["a"]["reel_id"]
    with open(game.paths["a"], "rb") as f:
        checked = api.post("/api/check", data={"reel_id": reel_id}, files={"file": ("r.mp4", f, "video/mp4")})
    responses = [
        api.get("/api/public-key"),
        api.get(f"/api/verify/{reel_id}"),
        api.get(f"/api/verify/{reel_id}/manifest.json"),
        checked,
    ]
    for response in responses:
        assert response.status_code == 200, response.text
        text = response.text
        assert "PRIVATE" not in text and pem.splitlines()[1] not in text
        assert base64.b64encode(secret).decode() not in text and secret.hex() not in text
    assert raw_public(private.public_key()) == base64.b64decode(game.public["public_key"])
    assert signing.public_key_info(game.store) == game.public
