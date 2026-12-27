"""Blurred verify pages, end to end: what everybody with the link sees, and what only the owner gets.

Uses the fake game from tests/m4_game.py, but everybody wears fine stripes: you can only see those where
the picture is sharp. Play p1 is the ball + crowd roar at 17.0-22.5 s, p2 is the sprint at 5.0-10.5 s.
"""

import json
import re
import subprocess

import cv2
import numpy as np
import pytest

from clipit import blur_render, jobs, manifest, media, reels_api, verify_api
from clipit.detection_pass import detections_key, save_detections
from clipit.fingerprint import phash_hex
from clipit.hashing import sha256_file
from tests import m4_game

PLAYER = {"name": "Sam Lee", "number": "23", "position": "Wing", "grad_year": 2027}
SHARP = 40  # how strong the stripes look (see stripes_in): in the film more than this...
SOFT = 8  # ...and in a soft picture less than this


def draw_striped(frame: np.ndarray, index: int, t: float) -> None:
    m4_game.draw(frame, index, t)
    for box in m4_game.boxes_at(t).values():
        x1, y1, x2, y2 = (round(v) for v in box)
        for x in range(max(x1, 0), min(x2, m4_game.SIZE[0]), 6):
            frame[y1:y2, x : x + 3] = (255, 255, 255)
            frame[y1:y2, x + 3 : min(x + 6, x2)] = (0, 0, 0)


@pytest.fixture(scope="module")
def game_video(tmp_path_factory):  # (takes the place of the plain game in conftest.py)
    return m4_game.make_game(tmp_path_factory.mktemp("striped") / "game.mp4", draw=draw_striped)


def make_reel(client, video_id: str, play_ids=("p1",), **options):
    body = {"player": PLAYER, "play_ids": list(play_ids), **options}
    return client.post(f"/api/videos/{video_id}/reels", json=body)


@pytest.fixture
def blurred(client, found) -> dict:
    """A finished reel of p1 with the blur on, as its owner sees it."""
    response = make_reel(client, found[0], blur_others=True)
    assert response.status_code == 202 and response.json()["status"] == "done", response.text
    return response.json()


def frames_of(client, tmp_path, url: str) -> list[np.ndarray]:
    response = client.get(url)
    assert response.status_code == 200, url
    path = tmp_path / "download.mp4"
    path.write_bytes(response.content)
    cap, frames = cv2.VideoCapture(str(path)), []
    while (read := cap.read())[0]:
        frames.append(read[1])
    cap.release()
    return frames


def stripes_in(frame: np.ndarray, box) -> float:
    """How strong the stripes on a player's shirt are (the lower half of the box, away from the edges)."""
    x1, y1, x2, y2 = (round(v) for v in box)
    shirt = frame[y1 + 48 : y2 - 25, max(x1 + 8, 0) : x2 - 8].astype(float)
    return float(shirt.mean(axis=(0, 2)).std())


def check_only_you_are_sharp(frame: np.ndarray, t: float) -> None:
    for track_id, box in m4_game.boxes_at(t).items():
        if track_id == m4_game.YOU_ID:
            assert stripes_in(frame, box) > SHARP, f"you, at {t} s"
        else:
            assert stripes_in(frame, box) < SOFT, f"player {track_id}, at {t} s"


# --- What everybody with the link sees ---


def test_every_public_picture_shows_only_the_athlete_sharp(client, store, blurred, tmp_path):
    reel_id, clip = blurred["reel_id"], blurred["clips"][0]
    reel = frames_of(client, tmp_path, f"/api/reels/{reel_id}/reel.mp4")
    film = frames_of(client, tmp_path, f"/api/verify/{reel_id}/source/0.mp4")
    assert len(reel) == 30 + 55 and len(film) == 55  # 3 s title card + 5.5 s, at 10 fps: nothing lost
    for k in range(55):
        t = clip["source_start"] + k / 10
        check_only_you_are_sharp(reel[30 + k], t)
        check_only_you_are_sharp(film[k], t)
    thumb = client.get(f"/api/reels/{reel_id}/thumb.jpg")
    picture = cv2.imdecode(np.frombuffer(thumb.content, np.uint8), cv2.IMREAD_COLOR)
    check_only_you_are_sharp(picture, (clip["source_start"] + clip["source_end"]) / 2)
    # The test itself is only worth something if the film's stripes are there to be seen.
    original = frames_of(client, tmp_path, blurred["original_url"])
    assert all(stripes_in(original[40], box) > SHARP for box in m4_game.boxes_at(18.0).values())
    # The title card and the badge are not blurred.
    assert max(np.abs(a.astype(int) - b).mean() for a, b in zip(reel[:30], original[:30], strict=True)) < 3
    saved = store.read_json(f"reels/{reel_id}/reel.json")["badge"]
    corner = (slice(saved["y"], saved["y"] + saved["height"]), slice(saved["x"], saved["x"] + saved["width"]))
    letters, expected = (frame[corner].astype(float).ravel() for frame in (reel[50], original[50]))
    assert np.corrcoef(letters, expected)[0, 1] > 0.9


def test_the_blur_doesnt_read_the_whole_game_into_memory_a_second_time(client, store, found, monkeypatch):
    """The page you make a reel on has just used the game's detections. 90 minutes of them fill a gigabyte."""
    reads, read_bytes = [], type(store).read_bytes
    monkeypatch.setattr(type(store), "read_bytes", lambda s, key: reads.append(key) or read_bytes(s, key))
    assert make_reel(client, found[0], blur_others=True).json()["status"] == "done"
    assert reads and detections_key(found[0]) not in reads


def test_every_clip_gets_its_own_plan_at_the_right_moment(client, found, tmp_path):
    """Two clips, not in the film's order, and a sprint: with another clip's plan, or a plan that is a tenth
    of a second late, the oval would leave a part of the athlete soft, or show somebody else."""
    reel = make_reel(client, found[0], ["p2", "p1"], blur_others=True).json()
    whole = frames_of(client, tmp_path, f"/api/reels/{reel['reel_id']}/reel.mp4")
    for n, clip in enumerate(reel["clips"]):
        film = frames_of(client, tmp_path, f"/api/verify/{reel['reel_id']}/source/{n}.mp4")
        first = round(clip["reel_start"] * 10)
        assert len(film) == 55
        for k, frame in enumerate(film):
            t = clip["source_start"] + k / 10
            x1, y1, x2, y2 = m4_game.boxes_at(t)[m4_game.YOU_ID]
            for picture in (frame, whole[first + k]):
                check_only_you_are_sharp(picture, t)
                left, right = (x1, y1, x1 + 28, y2), (x2 - 28, y1, x2, y2)
                assert min(stripes_in(picture, left), stripes_in(picture, right)) > SHARP, f"clip {n}, {t} s"


def test_the_blurred_copies_keep_the_sound(client, blurred, tmp_path):
    def sound(url: str) -> np.ndarray:
        path = tmp_path / "sound.mp4"
        path.write_bytes(client.get(url).content)
        command = [media.ffmpeg_exe(), "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-"]
        return np.frombuffer(subprocess.run(command, capture_output=True, check=True).stdout, np.int16)

    public, original = sound(f"/api/reels/{blurred['reel_id']}/reel.mp4"), sound(blurred["original_url"])
    assert len(public) == len(original) > 0 and np.array_equal(public, original)


def test_nothing_public_leads_to_the_unblurred_reel(client, found, store, blurred):
    reel_id = blurred["reel_id"]
    saved = store.read_json(f"reels/{reel_id}/reel.json")
    assert len(saved["original_key"]) >= 20
    for url in (f"/api/reels/{reel_id}", f"/api/verify/{reel_id}", f"/api/verify/{reel_id}/manifest.json"):
        text = client.get(url).text
        assert saved["original_key"] not in text and "original" not in text and found[0] not in text
    assert client.get(f"/api/reels/{reel_id}").json()["blur_others"] is True
    assert client.get(f"/api/verify/{reel_id}").json()["blur_others"] is True
    disposition = client.get(f"/api/reels/{reel_id}/reel.mp4?download=1").headers["content-disposition"]
    assert disposition == f'attachment; filename="clipit-reel-{reel_id}-blurred.mp4"'


@pytest.mark.parametrize("name", ["blurred-reel.mp4", "blurred-source-0.mp4", "blurred-thumb.jpg"])
def test_a_missing_blurred_file_is_a_404_and_never_the_unblurred_one(client, store, blurred, name):
    reel_id = blurred["reel_id"]
    store.delete(f"reels/{reel_id}/{name}")
    url = {
        "blurred-reel.mp4": f"/api/reels/{reel_id}/reel.mp4",
        "blurred-source-0.mp4": f"/api/verify/{reel_id}/source/0.mp4",
        "blurred-thumb.jpg": f"/api/reels/{reel_id}/thumb.jpg",
    }[name]
    assert client.get(url).status_code == 404


# --- What only the owner gets ---


def test_the_owner_still_gets_the_unblurred_reel(client, found, store, blurred):
    reel_id, url = blurred["reel_id"], blurred["original_url"]
    assert re.fullmatch(rf"/api/reels/{reel_id}/original/[A-Za-z0-9_-]{{22}}\.mp4", url)
    assert found[0] not in url  # people copy download links: this one must not open the whole game
    original = client.get(url)
    assert original.content == store.read_bytes(f"reels/{reel_id}/reel.mp4")
    saved = client.get(f"{url}?download=1").headers["content-disposition"]
    assert saved == f'attachment; filename="clipit-reel-{reel_id}.mp4"'
    assert client.get(f"/api/videos/{found[0]}/reels").json()[0]["original_url"] == url


@pytest.mark.parametrize("key", ["x", "A" * 22, "%C3%A9", "None", "null"])
def test_a_wrong_secret_is_a_plain_404(client, blurred, key):
    response = client.get(f"/api/reels/{blurred['reel_id']}/original/{key}.mp4")
    assert (response.status_code, response.json()["detail"]) == (404, "Reel not found.")


def test_the_owner_hears_where_the_athlete_is_blurred_too(client, store, tracked):
    """Where the tracker lost you, you are soft like everybody else. The recruiter would see that first."""
    game = m4_game.detections()
    for frame in game["frames"]:
        if 18.0 <= frame["t"] < 20.0:
            frame["people"] = [person for person in frame["people"] if person["track_id"] != m4_game.YOU_ID]
    save_detections(store, tracked, game)
    client.post(f"/api/videos/{tracked}/track")
    client.post(f"/api/videos/{tracked}/plays")
    plays = client.get(f"/api/videos/{tracked}/plays").json()["plays"]
    reel = make_reel(client, tracked, [plays[0]["id"]], blur_others=True).json()
    clip = reel["clips"][0]
    points = store.read_json(f"videos/{tracked}/track.json")["points"]
    known = [p["box"] is not None for p in points if clip["source_start"] <= p["t"] < clip["source_end"]]
    assert 0 < sum(known) < len(known)  # really lost for a part of this clip
    assert reel["sharp_shares"] == [pytest.approx(sum(known) / len(known), abs=0.03)]
    public = client.get(f"/api/reels/{reel['reel_id']}").json()  # what the reel page reads
    assert public["sharp_shares"] == reel["sharp_shares"]  # (you can see it in the public video anyway)


# --- The choice ---


def test_without_the_blur_nothing_changes(client, store, found):
    reel = make_reel(client, found[0]).json()
    reel_id = reel["reel_id"]
    assert reel["blur_others"] is False and "original_url" not in reel and "sharp_shares" not in reel
    names = {path.name for path in store.local_path(f"reels/{reel_id}").iterdir()}
    assert names == {"reel.json", "reel.mp4", "thumb.jpg", "source-0.mp4", "manifest.json", "manifest.sig"}
    assert client.get(f"/api/reels/{reel_id}/reel.mp4").content == store.read_bytes(
        f"reels/{reel_id}/reel.mp4"
    )
    assert client.get(f"/api/verify/{reel_id}").json()["blur_others"] is False
    assert client.get(f"/api/reels/{reel_id}/original/{'A' * 22}.mp4").status_code == 404


def test_a_reel_from_before_there_was_a_blur(client, store, found):
    reel_id = make_reel(client, found[0]).json()["reel_id"]
    saved = store.read_json(f"reels/{reel_id}/reel.json")
    del saved["blur_others"]
    store.write_json(f"reels/{reel_id}/reel.json", saved)
    assert client.get(f"/api/reels/{reel_id}").json()["blur_others"] is False
    assert client.get(f"/api/verify/{reel_id}").json()["blur_others"] is False
    assert client.get(f"/api/videos/{found[0]}/reels").json()[0]["blur_others"] is False
    for url in (f"/api/reels/{reel_id}/reel.mp4", f"/api/verify/{reel_id}/source/0.mp4"):
        assert client.get(url).status_code == 200
    assert client.get(f"/api/reels/{reel_id}/original/{'A' * 22}.mp4").status_code == 404


@pytest.mark.parametrize("value", ["yes", 1, None, []])
def test_the_choice_is_true_or_false(client, found, value):
    response = make_reel(client, found[0], blur_others=value)
    assert (response.status_code, response.json()["detail"]) == (400, "blur_others must be true or false.")


# --- The right person ---


def move_the_track(store, video_id: str) -> None:
    """Somebody picked another player meanwhile: the track now follows player 4."""
    key = f"videos/{video_id}/track.json"
    track = store.read_json(key)
    for point in track["points"]:
        point["box"] = list(m4_game.boxes_at(point["t"])[4])
    store.write_json(key, track)


def test_plays_of_one_player_and_the_track_of_another_dont_go_together(client, store, found):
    """Two kids, one film: the plays are the first kid's, but then somebody tapped on the second one."""
    move_the_track(store, found[0])
    refused = make_reel(client, found[0], blur_others=True)
    assert refused.status_code == 400 and "Find plays again" in refused.json()["detail"]
    assert client.get(f"/api/videos/{found[0]}/reels").json() == []
    assert make_reel(client, found[0]).status_code == 202  # without a blur the track doesn't matter


def test_changing_the_track_while_the_reel_waits_doesnt_change_who_is_sharp(
    client, store, found, monkeypatch, tmp_path
):
    waiting, start = [], jobs.start_job
    monkeypatch.setattr(jobs, "start_job", lambda *job: waiting.append(job))  # another job runs first
    reel_id = make_reel(client, found[0], blur_others=True).json()["reel_id"]
    move_the_track(store, found[0])
    start(*waiting[0])
    frames = frames_of(client, tmp_path, f"/api/verify/{reel_id}/source/0.mp4")
    check_only_you_are_sharp(frames[20], 19.0)


# --- When something goes wrong ---


def test_if_the_blur_fails_nothing_is_published(client, store, found, monkeypatch):
    def break_down(*args):
        raise ValueError("/secret/path/reel.mp4: no such codec")

    monkeypatch.setattr(blur_render, "draw_soft", break_down)
    reel = make_reel(client, found[0], blur_others=True).json()
    reel_id = reel["reel_id"]
    assert (reel["status"], reel["error"]) == ("error", reels_api.BLUR_FAILED)
    job = jobs.read_job(found[0], "reel", store)
    assert job["status"] == "error" and job["error"] == reels_api.BLUR_FAILED
    urls = ("reels/{}/reel.mp4", "reels/{}/thumb.jpg", "verify/{}", "verify/{}/source/0.mp4")
    assert [client.get(f"/api/{url.format(reel_id)}").status_code for url in urls] == [404] * 4
    assert client.get(reel["original_url"]).status_code == 404
    assert not store.exists(f"reels/{reel_id}/manifest.sig")


def test_stopping_the_server_stops_the_blur(client, store, found, monkeypatch):
    drawn, draw = [], blur_render.draw_soft

    def draw_and_stop(frame, plan):
        drawn.append(plan)
        if len(drawn) == 5:
            jobs.stop_all()
        return draw(frame, plan)

    monkeypatch.setattr(blur_render, "draw_soft", draw_and_stop)
    reel = make_reel(client, found[0], blur_others=True).json()
    assert (reel["status"], reel["error"]) == ("error", reels_api.INTERRUPTED)
    assert len(drawn) <= 30  # it noticed after one second of a 30 fps film, not at the end


def test_the_progress_bar_keeps_moving_during_the_blur(client, store, found, monkeypatch):
    seen, write = [], store.write_json

    def watch(key, value):
        if key.startswith("reels/") and key.endswith("/reel.json"):
            seen.append(value["progress"])
        write(key, value)

    monkeypatch.setattr(store, "write_json", watch)
    make_reel(client, found[0], blur_others=True)
    assert seen == sorted(seen) and seen[-1] == 1.0
    assert max(b - a for a, b in zip(seen, seen[1:], strict=False)) < 0.2


# --- The signed record ---


def test_the_signed_record_is_about_the_unblurred_film(client, store, found, blurred):
    signed = client.get(f"/api/verify/{blurred['reel_id']}").json()
    plain = client.get(f"/api/verify/{make_reel(client, found[0]).json()['reel_id']}").json()
    assert signed["signature_valid"] is True
    assert signed["manifest"].keys() == plain["manifest"].keys()  # nothing new in what we sign
    assert signed["manifest"]["reel"].keys() == plain["manifest"]["reel"].keys()
    folder = store.local_path(f"reels/{blurred['reel_id']}")
    assert signed["manifest"]["reel"]["sha256"] == sha256_file(folder / "reel.mp4")
    mask = manifest.mask_of(signed["manifest"]["reel"]["badge"])
    hashes = manifest.hash_every_frame(folder / "source-0.mp4", mask)
    assert signed["manifest"]["reel"]["frame_phashes"] == [[phash_hex(value) for value in hashes]]


def check_copy(client, content: bytes, reel_id: str = "") -> dict:
    files = {"file": ("copy.mp4", content, "video/mp4")}
    response = client.post("/api/check", files=files, data={"reel_id": reel_id})
    assert response.status_code == 200, response.text
    return response.json()


def test_a_blurred_copy_still_checks_out(client, blurred):
    """People will download the blurred reel and check it. It shows the signed clips, so it must pass."""
    reel_id = blurred["reel_id"]
    copy = client.get(f"/api/reels/{reel_id}/reel.mp4").content
    for result in (check_copy(client, copy, reel_id), check_copy(client, copy)):
        assert (result["verdict"], result["reel_id"], result["exact_copy"]) == ("verified", reel_id, False)


def test_checking_a_blurred_clip_doesnt_give_away_an_unblurred_reel_of_the_same_game(client, found, blurred):
    """The blur leaves the fingerprints alone, so a clip from the blurred page also fits every other reel
    with that play in it. If one of those isn't blurred, its link would undo the blur."""
    plain = make_reel(client, found[0], ["p1"]).json()["reel_id"]
    clip = client.get(f"/api/verify/{blurred['reel_id']}/source/0.mp4").content
    for copy in (clip, client.get(f"/api/reels/{plain}/reel.mp4").content):
        result = check_copy(client, copy)
        assert result["verdict"] in ("verified", "partial") and plain not in json.dumps(result)
    # Whoever already has the unblurred reel's link may use it, as before.
    assert check_copy(client, clip, plain)["reel_id"] == plain


def test_an_old_blurred_reel_is_protected_too(client, found, blurred, monkeypatch):
    """The checker only searches the newest reels. An older blurred one still has a public page."""
    plain = make_reel(client, found[0], ["p1"]).json()["reel_id"]
    monkeypatch.setattr(verify_api, "MAX_REELS_SEARCHED", 1)  # now it only finds the unblurred reel
    clip = client.get(f"/api/verify/{blurred['reel_id']}/source/0.mp4").content
    result = check_copy(client, clip)
    assert result["verdict"] == "verified" and plain not in json.dumps(result)


def test_an_unblurred_reel_is_still_found_when_nothing_of_that_game_is_blurred(client, found):
    plain = make_reel(client, found[0]).json()["reel_id"]
    copy = client.get(f"/api/verify/{plain}/source/0.mp4").content
    assert check_copy(client, copy)["reel_id"] == plain
