"""Milestone 4: make a highlight reel from the plays (title card, badge, frame-exact clips), end to end.

Uses the fake game from tests/m4_game.py (see conftest.py's `found` fixture): play p1 is the ball +
crowd roar at 17.0-22.5 s, p2 is the sprint at 5.0-10.5 s.
"""

import re
import subprocess
from fractions import Fraction

import cv2
import imagehash
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from clipit import jobs, media, overlays, reel_files, reel_render, reels_api
from clipit.app import app
from clipit.media import ffmpeg_exe

PLAYER = {"name": "Zelda O'Quinn-Marsh", "number": "23", "position": "Wing/Forward", "grad_year": 2027}
# The phash (64-bit perceptual hash) distance between a frame of the original film and the same
# frame in the reel, badge and re-encoding included. Measured on this fake game: 0 to 10 bits.
# Milestone 5 matches frames this way; with the badge area blanked out in both frames it's 0-2.
PHASH_BOUND = 12
PHASH_BOUND_BADGE_HIDDEN = 4


@pytest.fixture(autouse=True)
def public_url(monkeypatch):
    monkeypatch.setattr(reels_api.config, "PUBLIC_BASE_URL", "http://localhost:3000")


def make_reel(client, video_id: str, play_ids: list[str], player: dict = PLAYER):
    return client.post(f"/api/videos/{video_id}/reels", json={"player": player, "play_ids": play_ids})


def streams(path) -> list[str]:
    """The "Stream #0:0: Video: h264 ..." lines ffmpeg prints about a file."""
    report = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True
    ).stderr.decode()
    return [line.strip() for line in report.splitlines() if line.strip().startswith("Stream #")]


def all_frames(path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def phash(frame: np.ndarray, hide=None) -> imagehash.ImageHash:
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if hide:  # blank out the badge's corner, as Milestone 5 can do with reel.json's "badge"
        image.paste(
            (128, 128, 128), (hide["x"], hide["y"], hide["x"] + hide["width"], hide["y"] + hide["height"])
        )
    return imagehash.phash(image)


def test_make_a_reel(client, store, found, game_video, tmp_path):
    video_id, result = found
    client.patch(f"/api/videos/{video_id}/plays/p2", json={"start": 6.0, "end": 11.0, "status": "approved"})
    # Reel order is the order asked for: the trimmed sprint first, then the ball play.
    response = make_reel(client, video_id, ["p2", "p1"])
    assert response.status_code == 202, response.text
    reel = response.json()
    reel_id = reel["reel_id"]
    assert re.fullmatch(r"[a-z0-9]{10}", reel_id)
    assert (reel["status"], reel["progress"], reel["error"]) == ("done", 1.0, None)
    assert reel["short_url"] == f"localhost:3000/v/{reel_id}"
    assert reel["player"] == PLAYER and client.get(f"/api/videos/{video_id}/player").json() == PLAYER
    assert (reel["width"], reel["height"], reel["fps"]) == (640, 360, 10.0)
    assert reel["title_card_seconds"] == 3.0
    assert reel["clips"] == [
        {
            "index": 0,
            "play_id": "p2",
            "source_start": 6.0,
            "source_end": 11.0,
            "reel_start": 3.0,
            "reel_end": 8.0,
        },
        {
            "index": 1,
            "play_id": "p1",
            "source_start": 17.0,
            "source_end": 22.5,
            "reel_start": 8.0,
            "reel_end": 13.5,
        },
    ]
    assert reel["duration"] == pytest.approx(3.0 + 5.0 + 5.5)
    public = {key: value for key, value in reel.items() if key != "video_id"}  # never the film's id
    assert client.get(f"/api/reels/{reel_id}").json() == public
    assert client.get(f"/api/videos/{video_id}/reels").json() == [reel]
    saved = store.read_json(f"reels/{reel_id}/reel.json")
    assert saved["source_sha256"] == client.get(f"/api/videos/{video_id}").json()["sha256"]
    badge = saved["badge"]
    assert overlays.badge_fraction((640, 360), (badge["width"], badge["height"])) < overlays.BADGE_MAX_AREA
    assert badge["x"] > 320 and badge["y"] > 180  # bottom-right, away from the middle of the picture

    # The video: browser-friendly H.264 + AAC, the right size, frame rate and length.
    video = client.get(f"/api/reels/{reel_id}/reel.mp4")
    assert video.status_code == 200 and video.headers["content-type"] == "video/mp4"
    path = tmp_path / "reel.mp4"
    path.write_bytes(video.content)
    info = media.probe_video(path)
    assert (info["width"], info["height"], info["fps"]) == (640, 360, 10.0)
    assert info["duration"] == pytest.approx(reel["title_card_seconds"] + 5.0 + 5.5, abs=0.15)
    video_stream, audio_stream = streams(path)
    assert "Video: h264" in video_stream and "yuv420p" in video_stream
    assert "Audio: aac" in audio_stream and "48000 Hz" in audio_stream and "stereo" in audio_stream
    assert video.content.find(b"moov") < video.content.find(b"mdat")  # +faststart: plays while downloading
    ranged = client.get(f"/api/reels/{reel_id}/reel.mp4", headers={"Range": "bytes=0-99"})
    assert ranged.status_code == 206 and len(ranged.content) == 100
    # Plays in the page by default; ?download=1 makes the browser save it under a friendly name.
    assert video.headers["content-disposition"].startswith("inline;")
    saved_as = client.get(f"/api/reels/{reel_id}/reel.mp4?download=1").headers["content-disposition"]
    assert saved_as == f'attachment; filename="clipit-reel-{reel_id}.mp4"'

    assert not list(store.local_path("tmp").iterdir())  # the scratch folder for the parts is gone

    thumb = client.get(f"/api/reels/{reel_id}/thumb.jpg")
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(thumb.content, np.uint8), cv2.IMREAD_COLOR).shape == (360, 640, 3)

    # The title card: dark slate, nothing like the game film.
    reel_frames, source_frames = all_frames(path), all_frames(game_video)
    assert len(reel_frames) == 135
    title = reel_frames[15]
    assert np.abs(title.mean(axis=(0, 1)) - (42 + 4, 23 + 4, 15 + 4)).max() < 15  # BGR slate-900, roughly

    # Every clip is frame-exact: reel frame k of a clip IS source frame (source_start * fps) + k.
    distances, hidden = [], []
    for clip in reel["clips"]:
        first_reel, first_source = round(clip["reel_start"] * 10), round(clip["source_start"] * 10)
        for k in range(0, round((clip["reel_end"] - clip["reel_start"]) * 10), 7):
            frame = reel_frames[first_reel + k]
            outside_badge = slice(0, badge["y"])  # compare above the badge
            errors = [
                np.abs(
                    frame[outside_badge].astype(int) - source_frames[first_source + k + d][outside_badge]
                ).mean()
                for d in (-1, 0, 1)
            ]
            assert int(np.argmin(errors)) == 1 and errors[1] < 3, (clip["index"], k, errors)
            distances.append(phash(source_frames[first_source + k]) - phash(frame))
            hidden.append(phash(source_frames[first_source + k], badge) - phash(frame, badge))
    print(f"phash distance source vs reel (badge on): {sorted(distances)}; badge hidden: {sorted(hidden)}")
    assert max(distances) <= PHASH_BOUND
    assert max(hidden) <= PHASH_BOUND_BADGE_HIDDEN
    # The badge is really there: the bottom-right corner is darker in the reel than in the film.
    corner = (slice(badge["y"], badge["y"] + badge["height"]), slice(badge["x"], badge["x"] + badge["width"]))
    assert reel_frames[40][corner].mean() < source_frames[60][corner].mean() - 10


def test_a_film_without_sound_still_makes_a_reel(client, store, post_video, tmp_path, inline_jobs):
    from tests import m4_game

    video_id = post_video(m4_game.make_game(tmp_path / "quiet.mp4", with_audio=False)).json()["id"]
    m4_game.prepare(store, video_id)
    client.post(f"/api/videos/{video_id}/track")
    client.post(f"/api/videos/{video_id}/plays")
    reel = make_reel(client, video_id, ["p1"]).json()
    assert reel["status"] == "done", reel["error"]
    path = tmp_path / "reel.mp4"
    path.write_bytes(client.get(f"/api/reels/{reel['reel_id']}/reel.mp4").content)
    video_stream, audio_stream = streams(path)
    assert "Audio: aac" in audio_stream and "stereo" in audio_stream  # silence, so every reel plays the same
    clip = reel["clips"][0]
    assert media.probe_video(path)["duration"] == pytest.approx(clip["reel_end"], abs=0.15)


@pytest.mark.parametrize(
    "play_ids, player_change",
    [
        (["p9"], {}),  # no such play
        (["p1", "p1"], {}),  # twice
        ([], {}),  # nothing picked
        ([f"p{n}" for n in range(1, 22)], {}),  # 21 plays
        ("p1", {}),  # not a list
        ([1], {}),
        (["p1"], {"grad_year": 2045}),
        (["p1"], {"grad_year": "2027"}),
        (["p1"], {"name": "O'Neil: 10; rm -rf"}),
        (["p1"], {"name": ""}),
        (["p1"], {"number": "1234"}),
    ],
)
def test_bad_reel_requests_are_refused(client, found, play_ids, player_change):
    video_id, _ = found
    response = make_reel(client, video_id, play_ids, {**PLAYER, **player_change})
    assert response.status_code == 400, response.text
    assert isinstance(response.json()["detail"], str)
    assert client.get(f"/api/videos/{video_id}/reels").json() == []
    assert client.get(f"/api/videos/{video_id}/player").status_code == 404  # not saved either


def test_a_reel_from_an_out_of_date_page_is_refused(client, found):
    """Plays found again (say, in another tab) renumber p1, p2, ...: an old page must reload first."""
    video_id, before = found
    url = f"/api/videos/{video_id}/reels"
    assert client.post(f"/api/videos/{video_id}/plays").json()["status"] == "done"  # found again
    found_at = client.get(f"/api/videos/{video_id}/plays").json()["created_at"]
    assert found_at != before["created_at"]
    old_page = {"player": PLAYER, "play_ids": ["p1"], "plays_created_at": before["created_at"]}
    response = client.post(url, json=old_page)
    assert response.status_code == 400 and response.json()["detail"] == reels_api.PLAYS_CHANGED
    fresh_page = {**old_page, "plays_created_at": found_at}
    assert client.post(url, json=fresh_page).status_code == 202


def test_reels_have_limits(client, found, monkeypatch):
    video_id, _ = found
    monkeypatch.setattr(reels_api, "MAX_REEL_SECONDS", 10.0)  # p1 + p2 = 11 s of clips
    response = make_reel(client, video_id, ["p1", "p2"])
    assert response.status_code == 400 and "11 s" in response.json()["detail"]
    assert client.post(f"/api/videos/{video_id}/reels", json=["p1"]).status_code == 400
    assert client.post(f"/api/videos/{video_id}/reels", json={"player": PLAYER}).status_code == 400


def test_a_reel_needs_plays_first(client, tracked):
    response = make_reel(client, tracked, ["p1"])
    assert response.status_code == 400 and "Find plays first" in response.json()["detail"]


def test_only_one_reel_at_a_time(client, found, monkeypatch):
    video_id, _ = found
    render = reel_render.render_reel
    seen = {}

    def render_while_someone_clicks_again(*args, **kwargs):
        # A second "Make my reel" while this one is still rendering.
        with pytest.raises(HTTPException) as refused:
            reels_api.create_reel(video_id, {"player": PLAYER, "play_ids": ["p2"]})
        seen["status"] = refused.value.status_code
        reel_id = next(iter(reels_api._rendering))
        seen["while"] = reels_api.get_reel(reel_id)
        with pytest.raises(HTTPException) as not_ready:
            reel_files.get_reel_video(reel_id)
        seen["video"] = not_ready.value.status_code
        return render(*args, **kwargs)

    monkeypatch.setattr(reel_render, "render_reel", render_while_someone_clicks_again)
    first = make_reel(client, video_id, ["p1"]).json()
    assert seen["status"] == 409
    assert seen["while"]["status"] == "rendering" and seen["while"]["duration"] is None
    assert seen["video"] == 404  # not ready yet
    assert first["status"] == "done"
    second = make_reel(client, video_id, ["p2"])  # once it's done, the next one is fine
    assert second.status_code == 202 and second.json()["status"] == "done"
    listed = client.get(f"/api/videos/{video_id}/reels").json()
    assert [r["reel_id"] for r in listed] == [second.json()["reel_id"], first["reel_id"]]  # newest first


def test_a_reel_says_when_it_is_waiting_for_another_job(client, found, monkeypatch):
    """Behind a whole game being read "Making your reel... 0%" stood still for 20 minutes, with no reason."""
    video_id, _ = found
    waiting = {}  # the job, until the computer is free
    monkeypatch.setattr(jobs, "start_job", lambda video, name, work, store: waiting.update(work=work))
    reel_id = make_reel(client, video_id, ["p1"]).json()["reel_id"]
    reel = client.get(f"/api/reels/{reel_id}").json()
    assert (reel["status"], reel["waiting"]) == ("rendering", True)

    seen = []
    render = reel_render.render_reel

    def look_first(*args, **kwargs):
        seen.append(client.get(f"/api/reels/{reel_id}").json())
        return render(*args, **kwargs)

    monkeypatch.setattr(reel_render, "render_reel", look_first)
    waiting["work"](lambda progress, message: None)
    assert (seen[0]["status"], seen[0]["waiting"]) == ("rendering", False)
    assert client.get(f"/api/reels/{reel_id}").json()["status"] == "done"


def test_reel_parts_left_by_a_stopped_server_are_deleted_at_startup(store):
    # The server was stopped (Ctrl+C) in the middle of a render: its parts are still on disk.
    leftover = store.local_path("tmp/clipit-reel-x1y2z3")
    leftover.mkdir(parents=True)
    (leftover / "part-001.mp4").write_bytes(b"half a clip")
    half_debug = store.local_path("tmp/clipit-debug-a1b2c3")  # same for a half-drawn debug video
    half_debug.mkdir(parents=True)
    (half_debug / "debug.mp4").write_bytes(b"half a video")
    with TestClient(app):  # starting the server cleans up
        assert not leftover.exists() and not half_debug.exists()


def test_a_failed_or_interrupted_reel_says_so(client, store, found, monkeypatch):
    video_id, _ = found

    def broken(*args, **kwargs):
        raise RuntimeError("ffmpeg could not make the reel: /Users/someone/storage/x.mp4: disk full")

    monkeypatch.setattr(reel_render, "render_reel", broken)
    reel = make_reel(client, video_id, ["p1"]).json()
    # A friendly message only: ffmpeg's error names files on the server, and reels will be public.
    assert reel["status"] == "error" and reel["error"] == reels_api.RENDER_FAILED
    assert "/Users" not in client.get(f"/api/reels/{reel['reel_id']}").text
    assert "/Users" not in client.get(f"/api/videos/{video_id}/jobs/reel").text
    assert client.get(f"/api/reels/{reel['reel_id']}/reel.mp4").status_code == 404

    # A reel that was "rendering" when the server stopped.
    stuck = {**reel, "reel_id": "stuck00000", "status": "rendering", "error": None}
    store.write_json("reels/stuck00000/reel.json", stuck)
    assert client.get("/api/reels/stuck00000").json()["error"] == reels_api.INTERRUPTED


def test_bad_reel_ids_never_touch_the_disk(client, store, monkeypatch):
    touched = []
    for name in ("exists", "local_path", "read_bytes", "read_json"):
        original = getattr(store, name)
        monkeypatch.setattr(store, name, lambda key, _o=original: (touched.append(key), _o(key))[1])
    for bad in ("ABCDEFGHIJ", "abc", "abcdefghijk", "abcde.fghi", "..%2F..%2Fetc", "abcde%00ghi"):
        for suffix in ("", "/reel.mp4", "/thumb.jpg"):
            assert client.get(f"/api/reels/{bad}{suffix}").status_code == 404, bad + suffix
    assert touched == []
    assert client.get("/api/reels/zzzzzzzzzz").status_code == 404  # well-formed, but no such reel
    assert set(touched) == {"reels/zzzzzzzzzz/reel.json"}  # (exists() uses local_path() inside)


def test_the_athletes_words_never_reach_ffmpeg(client, found, monkeypatch):
    """The name, number and position are drawn by Pillow; ffmpeg only ever sees our numbers and paths."""
    video_id, _ = found
    commands = []
    real_run, real_popen = subprocess.run, subprocess.Popen

    def record(command):
        commands.append(" ".join(map(str, command)))
        listing = next((arg for arg in command if str(arg).endswith(".txt")), None)
        if listing:  # the concat list ffmpeg reads
            commands.append(open(listing).read())

    def spy_run(command, *args, **kwargs):
        record(command)
        return real_run(command, *args, **kwargs)

    def spy_popen(command, *args, **kwargs):
        record(command)
        return real_popen(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy_run)
    monkeypatch.setattr(subprocess, "Popen", spy_popen)
    reel = make_reel(client, video_id, ["p1", "p2"]).json()
    assert reel["status"] == "done"
    everything = "\n".join(commands)
    assert len(commands) >= 4  # title card, two clips, gluing
    for typed in ("Zelda", "Quinn", "Marsh", "Wing", "Forward"):
        assert typed not in everything


# --- The renderer on its own: odd frame rates ---


@pytest.mark.parametrize("fps, out_fps", [(30000 / 1001, 30000 / 1001), (60, 30)])
def test_frame_rates_are_kept_exact(tmp_path, fps, out_fps):
    from tests.videos import make_test_video

    source = make_test_video(tmp_path / "film.mp4", seconds=6, fps=fps, size=(320, 180), use_ffmpeg=True)
    source_rate, count = reel_render.read_rate(source)
    rate = reel_render.output_rate(source_rate)
    assert float(rate) == pytest.approx(out_fps, abs=1e-9)  # 29.97 stays 30000/1001, not 29.97
    clips = [
        reel_render.plan_clip("a", 1.0, 3.0, source_rate, rate, count),
        reel_render.plan_clip("b", 4.2, 5.9, source_rate, rate, count),
    ]
    assert clips[0].first_frame == media.frame_index_at(1.0, fps)
    size = reel_render.output_size(320, 180)
    badge = overlays.badge(size, "localhost:3000/v/abcdefghij")
    badge.save(tmp_path / "badge.png")
    overlays.title_card(size, PLAYER, "localhost:3000/v/abcdefghij").save(tmp_path / "title.png")
    seconds = reel_render.render_reel(
        source, source_rate, clips, size=size, rate=rate, title_png=tmp_path / "title.png",
        badge_png=tmp_path / "badge.png", badge_xy=overlays.badge_position(size, badge.size),
        has_audio=False, folder=tmp_path, out=tmp_path / "reel.mp4",
    )  # fmt: skip
    expected = [round(3 * float(rate)), clips[0].out_frames, clips[1].out_frames]
    assert seconds == pytest.approx([frames / float(rate) for frames in expected])
    info = media.probe_video(tmp_path / "reel.mp4")
    assert info["frame_count"] == sum(expected) and info["fps"] == pytest.approx(out_fps, abs=0.01)
    assert not list(tmp_path.glob("part-*.mp4"))  # the parts were cleaned up


def test_output_size_and_clip_plans():
    assert reel_render.output_size(1920, 1080) == (1280, 720)
    assert reel_render.output_size(640, 360) == (640, 360)
    assert reel_render.output_size(1080, 1920) == (404, 720)  # a phone held upright: still even numbers
    assert reel_render.exact_rate(29.97002997) == Fraction(30000, 1001) and reel_render.exact_rate(25.0) == 25
    plan = reel_render.plan_clip(
        "p1", 12.34, 20.0, reel_render.exact_rate(30.0), reel_render.exact_rate(30.0), 9000
    )
    assert (plan.first_frame, plan.out_frames) == (370, 230)
    assert (plan.source_start, plan.source_end) == (pytest.approx(370 / 30), pytest.approx(600 / 30))
