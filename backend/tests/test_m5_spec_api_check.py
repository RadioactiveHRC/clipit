"""Milestone 5 spec tests, part 5: POST /api/check, the "Check a reel" upload.

Written from the Milestone 5 design only. A recruiter uploads a copy of a reel, with or without the
reel's id, and gets a CheckResult back. The upload is streamed into storage/tmp and deleted after.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests import m5_spec_helpers as m5

UNREADABLE = "We couldn't read that video."


@pytest.fixture(scope="session")
def game(tmp_path_factory):
    return m5.signed_game(tmp_path_factory)


@pytest.fixture
def api(game):
    with m5.client_for(game.store) as client:
        yield client


def post_check(client, path: Path, reel_id: str | None = None, name: str | None = None):
    data = {} if reel_id is None else {"reel_id": reel_id}
    with open(path, "rb") as f:
        return client.post("/api/check", data=data, files={"file": (name or path.name, f, "video/mp4")})


def leftovers(store) -> list[Path]:
    """Files still in storage/tmp (uploads must be deleted once they are checked)."""
    folder = store.local_path("tmp")
    return [p for p in folder.rglob("*") if p.is_file()] if folder.exists() else []


def test_check_a_copy_of_a_named_reel(api, game):
    reel_id = game.reels["a"]["reel_id"]
    response = post_check(api, game.paths["a"], reel_id)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["verdict"] == "verified" and result["reel_id"] == reel_id
    assert result["exact_copy"] is True and result["signature_valid"] is True
    assert [clip["status"] for clip in result["clips"]] == ["match", "match"]
    assert result["unexplained"] == [] and isinstance(result["summary"], str) and result["summary"]
    assert leftovers(game.store) == []


@pytest.mark.parametrize("name", ["copy.mov", "copy.m4v", "IMG_0001.MOV"])  # phones use capitals
def test_other_video_file_names_are_accepted(api, game, name):
    response = post_check(api, game.paths["a"], game.reels["a"]["reel_id"], name=name)
    assert response.status_code == 200, response.text
    assert response.json()["verdict"] == "verified" and response.json()["exact_copy"] is True


def test_check_works_out_which_reel_it_is(api, game, tmp_path):
    small = m5.transform(game.paths["a"], tmp_path / "small.mp4", "-vf", "scale=320:180", "-crf", "35")
    result = post_check(api, small).json()
    assert result["reel_id"] == game.reels["a"]["reel_id"]
    assert result["verdict"] == "verified" and result["exact_copy"] is False
    assert result["signature_valid"] is True
    result = post_check(api, game.paths["b"]).json()
    assert result["reel_id"] == game.reels["b"]["reel_id"] and result["verdict"] == "verified"
    assert leftovers(game.store) == []


def test_a_video_that_matches_no_reel(api, game):
    response = post_check(api, game.other)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["verdict"] == "not_found" and result["reel_id"] is None
    assert leftovers(game.store) == []


def test_a_named_reel_that_the_video_is_not(api, game):
    result = post_check(api, game.other, game.reels["a"]["reel_id"]).json()
    assert result["verdict"] == "not_found"
    assert all(clip["status"] == "missing" for clip in result["clips"])


def test_check_refuses_what_it_cant_use(api, game, tmp_path):
    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(np.random.default_rng(0).integers(0, 256, 50_000, dtype=np.uint8).tobytes())
    response = post_check(api, garbage, game.reels["a"]["reel_id"])
    assert response.status_code == 400 and response.json()["detail"] == UNREADABLE
    response = post_check(api, garbage)
    assert response.status_code == 400 and response.json()["detail"] == UNREADABLE

    notes = tmp_path / "notes.txt"
    notes.write_text("not a video")
    assert 400 <= post_check(api, notes).status_code < 500  # only .mp4/.mov/.m4v/.webm

    assert 400 <= api.post("/api/check", data={"reel_id": game.reels["a"]["reel_id"]}).status_code < 500
    unknown = post_check(api, game.paths["a"], "zzzzzzzzzz")
    assert unknown.status_code == 404
    assert post_check(api, game.paths["a"], "../../keys").status_code in (400, 404)
    assert leftovers(game.store) == []


def test_videos_over_10_minutes_are_refused(api, game, tmp_path):
    frames = [np.full((36, 64, 3), (k * 37) % 256, np.uint8) for k in range(660)]
    long = m5.write_frames(tmp_path / "long.mp4", frames, 1)  # 11 minutes at 1 frame a second
    response = post_check(api, long, game.reels["a"]["reel_id"])
    assert 400 <= response.status_code < 500, response.text
    detail = response.json()["detail"]
    assert isinstance(detail, str) and detail.strip() and "/Users" not in detail and "Traceback" not in detail
    assert leftovers(game.store) == []


# --- With reels this test makes (so it can change files on disk) ---


def test_check_without_an_id_only_looks_at_signed_reels(
    client, store, inline_jobs, tmp_path_factory, tmp_path
):
    """Older reels are signed on their verify page's first visit, not by a stranger's upload."""
    video_id = m5.upload(client, m5.plain_game(tmp_path_factory))
    m5.write_plays(store, video_id, {"p1": (2.0, 4.0)})
    reel_id = m5.make_reel(client, store, video_id, ["p1"])["reel_id"]
    copy = tmp_path / "copy.mp4"
    copy.write_bytes(client.get(f"/api/reels/{reel_id}/reel.mp4").content)
    assert post_check(client, copy).json()["reel_id"] == reel_id  # signed: found
    for name in ("manifest.json", "manifest.sig"):
        store.delete(f"reels/{reel_id}/{name}")  # now it looks like a reel from before Milestone 5
    result = post_check(client, copy).json()
    assert result["verdict"] == "not_found" and result["reel_id"] is None
    assert not store.exists(f"reels/{reel_id}/manifest.json")
