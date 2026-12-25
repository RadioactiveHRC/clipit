"""Milestone 5 spec tests, part 4: when a reel gets signed, and what happens when things go wrong.

Written from the Milestone 5 design only. Each test renders its own short reel (game 2-4 s) through
the real API, because these tests change files on disk.

- A new reel is signed (manifest.json, manifest.sig, source-<n>.mp4) BEFORE it says "done".
- A reel made before Milestone 5 is signed the first time its verify page is opened, only once,
  even if two visitors arrive at the same moment.
- A manifest or signature edited on disk shows as "signature doesn't match" (checked on every visit).
- Unfinished reels have no verify page; if signing fails, the reel fails with a friendly message.
- A 60 fps film (reel at 30 fps: every 2nd frame) is hashed at the right frames of the film.
"""

from __future__ import annotations

import base64
import copy
import threading

import pytest

from clipit import fingerprint, reel_check, reels_api, signing
from clipit import manifest as manifest_mod
from tests import m5_spec_helpers as m5

SIGNED_FILES = ("manifest.json", "manifest.sig", "source-0.mp4")


@pytest.fixture
def fresh(client, store, inline_jobs, tmp_path_factory) -> dict:
    """A one-clip reel (game 2-4 s), rendered and signed. Returns its reel.json."""
    video_id = m5.upload(client, m5.plain_game(tmp_path_factory))
    m5.write_plays(store, video_id, {"p1": (2.0, 4.0)})
    return m5.make_reel(client, store, video_id, ["p1"])


def saved_signature(store, reel_id: str) -> str:
    """manifest.sig as base64 text (whether it was saved as text or as the raw 64 bytes)."""
    raw = store.read_bytes(f"reels/{reel_id}/manifest.sig")
    if len(raw) == 64:
        return base64.b64encode(raw).decode()
    return raw.decode().strip()


def write_signature(store, reel_id: str, signature_b64: str) -> None:
    """Replace manifest.sig, keeping whichever format it was saved in."""
    raw = store.read_bytes(f"reels/{reel_id}/manifest.sig")
    data = base64.b64decode(signature_b64) if len(raw) == 64 else signature_b64.encode()
    with store.open_write(f"reels/{reel_id}/manifest.sig") as f:
        f.write(data)


def forget_signing(store, reel_id: str) -> None:
    """Make the reel look like one made before Milestone 5."""
    for name in SIGNED_FILES:
        store.delete(f"reels/{reel_id}/{name}")


def test_a_new_reel_is_signed_before_it_says_done(client, store, inline_jobs, tmp_path_factory, monkeypatch):
    video_id = m5.upload(client, m5.plain_game(tmp_path_factory))
    m5.write_plays(store, video_id, {"p1": (2.0, 4.0)})
    seen = []
    real_write = store.write_json

    def spy(key, obj):
        if key.startswith("reels/") and key.endswith("/reel.json") and obj.get("status") == "done":
            folder = key.rsplit("/", 1)[0]
            seen.append([store.exists(f"{folder}/{name}") for name in SIGNED_FILES])
        real_write(key, obj)

    monkeypatch.setattr(store, "write_json", spy)
    reel = m5.make_reel(client, store, video_id, ["p1"])
    assert seen and all(all(files) for files in seen), seen  # never "done" without its signed files
    verify = client.get(f"/api/verify/{reel['reel_id']}").json()
    assert verify["signature_valid"] is True
    assert saved_signature(store, reel["reel_id"]) == verify["signature"]
    assert store.read_json(f"reels/{reel['reel_id']}/manifest.json") == verify["manifest"]
    leftovers = [p for p in store.local_path("tmp").rglob("*") if p.is_file()]
    assert leftovers == []  # no half-made files left in storage/tmp


def test_an_older_reel_is_signed_on_its_first_visit(client, store, fresh):
    reel_id = fresh["reel_id"]
    forget_signing(store, reel_id)
    first = client.get(f"/api/verify/{reel_id}")
    assert first.status_code == 200 and first.json()["signature_valid"] is True
    assert all(store.exists(f"reels/{reel_id}/{name}") for name in SIGNED_FILES)
    assert client.get(f"/api/verify/{reel_id}/source/0.mp4").status_code == 200
    # Later visits get the SAME signed manifest back (it isn't re-signed with a new time each visit).
    second = client.get(f"/api/verify/{reel_id}").json()
    assert second["signature"] == first.json()["signature"]
    assert second["manifest"] == first.json()["manifest"]


def test_two_visitors_at_once_get_one_signature(store, fresh):
    reel_id = fresh["reel_id"]
    forget_signing(store, reel_id)
    start = threading.Barrier(4)
    results, errors = [], []

    def visit():
        start.wait()
        try:
            results.append(manifest_mod.ensure_signed(store, reel_id))
        except Exception as exc:  # collected, so a crash fails the test instead of vanishing
            errors.append(exc)

    threads = [threading.Thread(target=visit) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert errors == [] and len(results) == 4
    manifest, signature = results[0]
    assert all(result == (manifest, signature) for result in results)
    assert store.read_json(f"reels/{reel_id}/manifest.json") == manifest
    assert saved_signature(store, reel_id) == signature
    key = signing.load_or_create_key(store).public_key()
    assert signing.verify_manifest(manifest, signature, key) is True


def test_a_manifest_edited_on_disk_shows_as_invalid(client, store, fresh, tmp_path):
    reel_id = fresh["reel_id"]
    good = client.get(f"/api/verify/{reel_id}").json()
    assert good["signature_valid"] is True
    copy_of_reel = tmp_path / "reel.mp4"
    copy_of_reel.write_bytes(client.get(f"/api/reels/{reel_id}/reel.mp4").content)

    edited = copy.deepcopy(good["manifest"])
    edited["player"]["name"] = "Someone Else"  # someone with disk access swaps the athlete
    store.write_json(f"reels/{reel_id}/manifest.json", edited)
    bad = client.get(f"/api/verify/{reel_id}").json()
    assert bad["signature_valid"] is False
    with open(copy_of_reel, "rb") as f:
        upload = {"file": ("r.mp4", f, "video/mp4")}
        checked = client.post("/api/check", data={"reel_id": reel_id}, files=upload)
    assert checked.status_code == 200 and checked.json()["signature_valid"] is False

    store.write_json(f"reels/{reel_id}/manifest.json", good["manifest"])  # put back: valid again
    assert client.get(f"/api/verify/{reel_id}").json()["signature_valid"] is True
    write_signature(store, reel_id, base64.b64encode(b"\x07" * 64).decode())  # a forged signature
    assert client.get(f"/api/verify/{reel_id}").json()["signature_valid"] is False


def test_unfinished_reels_have_no_verify_page(client, store, fresh):
    for reel_id, status in (("errorreel1", "error"), ("rendering1", "rendering")):
        store.write_json(f"reels/{reel_id}/reel.json", {**fresh, "reel_id": reel_id, "status": status})
        response = client.get(f"/api/verify/{reel_id}")
        assert response.status_code == 404 and response.json()["detail"] == "Reel not found.", status
        assert client.get(f"/api/verify/{reel_id}/manifest.json").status_code == 404
        assert client.get(f"/api/verify/{reel_id}/source/0.mp4").status_code == 404
        assert not store.exists(f"reels/{reel_id}/manifest.json")  # and nothing was signed for it


def test_an_older_reel_whose_film_was_deleted_has_no_verify_page(client, store, fresh):
    forget_signing(store, fresh["reel_id"])
    store.delete(f"videos/{fresh['video_id']}")
    assert client.get(f"/api/verify/{fresh['reel_id']}").status_code == 404


def test_if_signing_fails_the_reel_fails_politely(client, store, inline_jobs, tmp_path_factory, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("could not sign /Users/someone/clipit/storage/keys/signing_key.pem")

    for module in (manifest_mod, reels_api, signing):
        for name in ("ensure_signed", "sign_manifest"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, broken)
    video_id = m5.upload(client, m5.plain_game(tmp_path_factory))
    m5.write_plays(store, video_id, {"p1": (2.0, 4.0)})
    response = client.post(f"/api/videos/{video_id}/reels", json={"player": m5.PLAYER, "play_ids": ["p1"]})
    assert response.status_code == 202
    reel = response.json()
    assert reel["status"] == "error" and isinstance(reel["error"], str) and reel["error"]
    for url in (f"/api/reels/{reel['reel_id']}", f"/api/videos/{video_id}/jobs/reel"):
        text = client.get(url).text
        assert "/Users" not in text and "signing_key" not in text, url  # no server paths, ever
    assert client.get(f"/api/verify/{reel['reel_id']}").status_code == 404
    assert client.get(f"/api/reels/{reel['reel_id']}/reel.mp4").status_code == 404


def test_a_60fps_film_is_hashed_at_the_claimed_frames(client, store, inline_jobs, tmp_path):
    """The reel keeps every 2nd frame (30 fps), so reel frame k is film frame first + 2k."""
    film = m5.make_game(tmp_path / "film60.mp4", seed=5, seconds=6, fps=60, size=(320, 180))
    video_id = m5.upload(client, film)
    m5.write_plays(store, video_id, {"p1": (1.0, 4.0)})
    reel = m5.make_reel(client, store, video_id, ["p1"])
    assert reel["fps"] == pytest.approx(30.0)
    verify = client.get(f"/api/verify/{reel['reel_id']}").json()
    assert verify["signature_valid"] is True
    manifest = verify["manifest"]
    badge = manifest["reel"]["badge"]
    mask = (badge["x"], badge["y"], badge["w"], badge["h"])
    film_frames = m5.read_frames(film)
    reel_path = tmp_path / "reel.mp4"
    reel_path.write_bytes(client.get(f"/api/reels/{reel['reel_id']}/reel.mp4").content)
    reel_frames = m5.read_frames(reel_path)
    (clip,) = manifest["clips"]
    assert len(clip["frames"]) == 7  # 0, 0.5, ... 2.5 s into the 3 s clip, plus its last frame
    for point in clip["frames"]:
        into = point["reel_t"] - clip["reel_start"]
        assert point["source_t"] - clip["source_start"] == pytest.approx(into, abs=2e-3)
        stored = fingerprint.phash_from_hex(point["phash"])
        at = round(point["source_t"] * 60)
        assert fingerprint.hamming(stored, fingerprint.frame_phash(film_frames[at], mask)) <= 4, point
        half_a_second_off = fingerprint.frame_phash(film_frames[at - 30], mask)
        assert fingerprint.hamming(stored, half_a_second_off) > 4
        reel_frame = reel_frames[round(point["reel_t"] * 30)]
        in_reel = fingerprint.frame_phash(reel_frame, mask)
        assert fingerprint.hamming(stored, in_reel) <= fingerprint.MATCH_THRESHOLD
    assert reel_check.check_video(reel_path, manifest)["verdict"] == "verified"
