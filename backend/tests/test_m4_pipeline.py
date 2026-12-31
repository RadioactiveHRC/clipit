"""Milestone 4: find the plays in a whole (fake) game, end to end, and review them.

The game (tests/m4_game.py) has a sprint at 8 s, a crowd roar at 14 s with nothing happening, the
ball at your feet at 19-21 s while the crowd roars, and a camera pan at 25 s. YOLO never runs: the
detections file is written directly. Everything else is real: ffmpeg reading the sound, the
follower, the scoring, the job runner and the API.
"""

import pytest

from clipit import plays, plays_api, reels_api, track_api
from clipit.tracking import TrackPoint
from tests import m4_game


def covers(play: dict, t: float) -> bool:
    return play["start"] <= t < play["end"]


def test_plays_need_tracking_first(client, post_video, game_video, inline_jobs):
    video_id = post_video(game_video).json()["id"]
    response = client.post(f"/api/videos/{video_id}/plays")
    assert response.status_code == 400 and "tracking" in response.json()["detail"]
    assert client.get(f"/api/videos/{video_id}/plays").status_code == 404
    assert client.get(f"/api/videos/{video_id}/jobs/plays").status_code == 404
    assert client.post("/api/videos/nothex000000/plays").status_code == 404


def test_the_top_plays_are_the_real_highlights(client, found):
    video_id, result = found
    assert result["video_id"] == video_id and result["stale"] is False
    assert result["has_audio"] is True
    assert result["weights"] == pytest.approx(plays.DEFAULT_WEIGHTS)
    seconds = result["seconds"]
    assert [s["t"] for s in seconds] == list(range(30))  # one entry per second of a 30.0 s film

    # Each signal fires where the fake game says it should, and stays quiet elsewhere.
    assert seconds[m4_game.SPRINT]["speed"] == 1.0
    assert seconds[19]["ball"] == seconds[20]["ball"] == 1.0
    assert all(s["ball"] == 0 for s in seconds if not 19 <= s["t"] < 21)  # the far-away ball doesn't count
    assert all(seconds[t]["audio"] == 1.0 for t in (14, 20, 21))
    assert max(s["audio"] for s in seconds if s["t"] not in (14, 20, 21)) < 0.3
    assert all(s["visible"] == 1.0 for s in seconds)
    # The camera pan at 25 s moves you 150 px, but so does everyone else: it is not a sprint.
    assert seconds[25]["speed"] == 0.0

    # Two plays, best first: ball + roar (0.55), then the sprint (0.45). The roar at 14 s alone isn't one.
    top, sprint = result["plays"]
    assert [p["id"] for p in result["plays"]] == ["p1", "p2"] and [p["rank"] for p in result["plays"]] == [
        1,
        2,
    ]
    assert covers(top, 19.0) and covers(top, 20.9) and top["peak_t"] == 20.0
    assert top["score"] == pytest.approx(0.55, abs=0.02)
    assert top["reasons"] == ["Ball near you", "Crowd got loud"]
    assert top["breakdown"] == {"speed": 0.0, "ball": 1.0, "audio": 1.0}
    assert covers(sprint, 8.5) and sprint["peak_t"] in (7.0, 8.0)
    assert sprint["reasons"] == ["Burst of speed"] and sprint["breakdown"]["speed"] == 1.0
    for play in result["plays"]:
        assert play["status"] == "pending"
        assert play["original"] == {"start": play["start"], "end": play["end"]}
        assert plays.MIN_PLAY_SECONDS <= play["end"] - play["start"] <= plays.MAX_PLAY_SECONDS
        # 2 s of lead-up before the first hot second, 1.5 s after the last one.
    assert (top["start"], top["end"]) == (17.0, 22.5) and (sprint["start"], sprint["end"]) == (5.0, 10.5)
    assert not any(covers(p, 14.5) or covers(p, 25.5) for p in result["plays"])

    job = client.get(f"/api/videos/{video_id}/jobs/plays").json()
    assert job["status"] == "done" and job["message"] == "Found 2 plays."


def test_without_pan_compensation_the_pan_would_look_like_a_sprint(client, store, found):
    """The same track scored with no other players to compare against: the pan second lights up."""
    video_id, _ = found
    track = store.read_json(f"videos/{video_id}/track.json")
    points = [
        TrackPoint(p["t"], tuple(p["box"]), p["conf"], p["track_id"], p["source"]) for p in track["points"]
    ]
    _, frames, _ = track_api.cached_detections(store, video_id)
    assert plays.speed_scores(points, frames, 30.0)[25] == 0.0
    # Without the other players there's no way to tell: you jog 30 px left while the camera pans
    # 150 px right, so you seem to move 1.2 body heights a second, enough for "Burst of speed".
    assert plays.raw_speeds(points, [], 30.0)[25] == pytest.approx(1.2)
    assert plays.speed_scores(points, [], 30.0)[25] >= plays.REASON_MIN


def test_a_film_without_sound_still_finds_plays(
    client, store, post_video, tmp_path, inline_jobs, monkeypatch
):
    video_id = post_video(m4_game.make_game(tmp_path / "quiet.mp4", with_audio=False)).json()["id"]
    m4_game.prepare(store, video_id)
    client.post(f"/api/videos/{video_id}/track")
    saved, write_json = [], store.write_json
    monkeypatch.setattr(store, "write_json", lambda key, obj: (saved.append(dict(obj)), write_json(key, obj)))
    assert client.post(f"/api/videos/{video_id}/plays").json()["status"] == "done"
    running = [r for r in saved if r.get("name") == "plays" and r["status"] == "running"]
    assert running and running[-1]["message"] == "Scoring every second of the game..."
    result = client.get(f"/api/videos/{video_id}/plays").json()
    assert result["has_audio"] is False
    assert result["weights"] == {"speed": 0.6, "ball": 0.4, "audio": 0.0}  # exactly: no 0.39999999999999997
    assert all(s["audio"] == 0 for s in result["seconds"])
    # Without the roar, the ball (0.4) and the sprint (0.6) are still found; the sprint now wins.
    assert [covers(p, 8.5) for p in result["plays"]][:1] == [True]
    assert any(covers(p, 20.0) and p["reasons"] == ["Ball near you"] for p in result["plays"])


def test_a_damaged_sound_track_is_skipped_not_fatal(client, tracked, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("ffmpeg could not read the sound: Invalid data found when processing input")

    monkeypatch.setattr(plays_api.audio, "read_loudness", broken)
    assert client.post(f"/api/videos/{tracked}/plays").json()["status"] == "done"
    result = client.get(f"/api/videos/{tracked}/plays").json()
    assert result["has_audio"] is False and all(s["audio"] == 0 for s in result["seconds"])
    assert any(covers(p, 8.5) for p in result["plays"])  # the sprint is still found


def test_approve_reject_and_trim(client, found):
    video_id, result = found
    url = f"/api/videos/{video_id}/plays"
    approved = client.patch(f"{url}/p1", json={"status": "approved"})
    assert approved.status_code == 200 and approved.json()["status"] == "approved"
    trimmed = client.patch(f"{url}/p2", json={"start": 6.5, "end": 10.25})
    assert trimmed.status_code == 200, trimmed.text
    play = trimmed.json()
    assert (play["start"], play["end"], play["status"]) == (6.5, 10.25, "pending")
    assert play["original"] == {"start": 5.0, "end": 10.5}  # kept for "Reset"
    assert client.patch(f"{url}/p2", json={"status": "rejected"}).json()["start"] == 6.5
    saved = {p["id"]: p for p in client.get(url).json()["plays"]}
    assert saved["p1"]["status"] == "approved" and saved["p2"]["status"] == "rejected"
    assert (saved["p2"]["start"], saved["p2"]["end"]) == (6.5, 10.25)

    bad = [
        {"status": "maybe"},
        {"start": 9.0, "end": 9.0},  # ends before it starts
        {"start": -1.0, "end": 4.0},  # before the game
        {"start": 27.0, "end": 31.0},  # after the game (30 s)
        {"start": 6.0, "end": 7.5},  # shorter than 2 s
        {"start": 5.0, "end": 20.5},  # longer than 15 s
        {"end": 6.0},  # the current start (6.5) is after this end
    ]
    for change in bad:
        response = client.patch(f"{url}/p2", json=change)
        assert response.status_code == 400, change
        assert isinstance(response.json()["detail"], str)
    assert client.patch(f"{url}/p9", json={"status": "approved"}).status_code == 404
    assert client.patch(f"{url}/../p1", json={"status": "approved"}).status_code == 404
    assert (
        client.patch(f"{url}/p2", json={"start": 5.0, "end": 20.0}).status_code == 200
    )  # exactly 15 s is fine


def test_a_play_that_ends_with_the_film_can_be_kept_trimmed_and_reset(client, store, found):
    """A buzzer beater on a film that isn't a whole number of tenths long (29.96 s)."""
    video_id, result = found
    meta_key = f"videos/{video_id}/meta.json"
    store.write_json(meta_key, {**store.read_json(meta_key), "duration": 29.96})
    seconds = [{**s, "total": 0.9 if s["t"] >= 28 else 0.0} for s in result["seconds"]]
    (play,) = plays_api.build_plays(seconds, 29.96)
    assert (play["start"], play["end"]) == (25.9, 29.9)  # not 30.0, which is after the film
    saved = store.read_json(f"videos/{video_id}/plays.json")
    store.write_json(f"videos/{video_id}/plays.json", {**saved, "plays": [play]})
    url = f"/api/videos/{video_id}/plays/{play['id']}"
    reset = {"start": play["original"]["start"], "end": play["original"]["end"]}
    for change in ({"status": "approved"}, {"start": 26.0, "end": 29.96}, reset, {"status": "rejected"}):
        assert client.patch(url, json=change).status_code == 200, change


def test_fixing_the_track_makes_plays_stale_and_finding_again_keeps_decisions(client, found):
    video_id, before = found
    url = f"/api/videos/{video_id}/plays"
    client.patch(f"{url}/p1", json={"status": "approved"})
    client.patch(f"{url}/p2", json={"start": 6.0, "end": 11.0, "status": "rejected"})

    # Adding an anchor (Milestone 3) changes the track, so these plays are now out of date.
    fixed = client.post(f"/api/videos/{video_id}/anchors", json={"t": 12.0, "person_id": 0})
    assert fixed.status_code == 200
    assert client.get(url).json()["stale"] is True

    assert client.post(url).json()["status"] == "done"
    again = client.get(url).json()
    assert again["stale"] is False
    by_moment = {p["peak_t"]: p for p in again["plays"]}
    assert by_moment[20.0]["status"] == "approved"
    sprint = next(p for p in again["plays"] if covers(p, 8.5))
    assert (sprint["status"], sprint["start"], sprint["end"]) == ("rejected", 6.0, 11.0)
    assert sprint["original"] == {"start": 5.0, "end": 10.5}


def test_picking_another_player_also_makes_plays_stale(client, store, found):
    video_id, _ = found
    selection = m4_game.selection()
    selection["t"] = 2.1  # the athlete picked again (Milestone 2)
    store.write_json(f"videos/{video_id}/selection.json", selection)
    assert client.get(f"/api/videos/{video_id}/plays").json()["stale"] is True


def test_finding_plays_twice_without_changes_gives_the_same_plays(client, found):
    video_id, first = found
    assert client.post(f"/api/videos/{video_id}/plays").json()["status"] == "done"
    second = client.get(f"/api/videos/{video_id}/plays").json()
    assert second["plays"] == first["plays"] and second["seconds"] == first["seconds"]


# --- Player info (the title card) ---

PLAYER = {"name": "José Núñez", "number": "23", "position": "Point Guard", "grad_year": 2027}


def test_player_info_is_saved_and_tidied(client, tracked):
    url = f"/api/videos/{tracked}/player"
    assert client.get(url).status_code == 404
    messy = {
        "name": "  Ana\u0007  O\u2019Neil-Smith Jr. ",
        "number": 7,
        "position": " G/F ",
        "grad_year": 2028,
    }
    saved = client.put(url, json=messy)
    assert saved.status_code == 200, saved.text
    tidy = {"name": "Ana O'Neil-Smith Jr.", "number": "7", "position": "G/F", "grad_year": 2028}
    assert saved.json() == tidy and client.get(url).json() == tidy
    assert (
        client.put(url, json={**PLAYER, "number": "", "position": "", "grad_year": None}).status_code == 200
    )
    assert (
        client.put(
            url, json={"name": "Иван Петров", "number": "00", "position": "", "grad_year": None}
        ).json()["name"]
        == "Иван Петров"
    )  # not only English letters: whatever the title card can draw
    for typed in ("Jordan\tRivera", "Jordan\nRivera"):  # pasted from a spreadsheet: still two words
        assert client.put(url, json={**PLAYER, "name": typed}).json()["name"] == "Jordan Rivera"
    for name in ("Nguyễn Văn Ánh", "Γιάννης Παπαδόπουλος", "Łukasz Żółć"):
        assert client.put(url, json={**PLAYER, "name": name}).json()["name"] == name


@pytest.mark.parametrize(
    "change",
    [
        {"name": "O'Neil: 10; rm -rf"},
        {"name": "$(reboot)"},
        {"name": ""},
        {"name": "   "},
        {"name": "A" * 41},
        {"name": None},
        {"name": 42},
        {"name": "\u0301\u0301\u0301"},  # accent marks with no letter under them
        {"name": "李小龍"},  # the title card's font has no Chinese, Japanese or Korean letters
        {"name": "김민준"},
        {"name": "محمد صلاح"},  # Arabic and Hebrew would come out unjoined and backwards
        {"name": "דוד לוי"},
        {"position": "前锋"},
        {"number": "1234"},
        {"number": "12a"},
        {"number": "-1"},
        {"position": "QB; DROP"},
        {"position": "x" * 25},
        {"grad_year": 2019},
        {"grad_year": 2041},
        {"grad_year": "2027"},
        {"grad_year": True},
        {"grad_year": 2027.5},
    ],
)
def test_bad_player_info_is_refused(client, tracked, change):
    response = client.put(f"/api/videos/{tracked}/player", json={**PLAYER, **change})
    assert response.status_code == 400, change
    assert isinstance(response.json()["detail"], str)
    assert client.get(f"/api/videos/{tracked}/player").status_code == 404  # nothing was saved


def test_player_info_must_be_an_object(client, tracked):
    assert client.put(f"/api/videos/{tracked}/player", json=["José"]).status_code == 400
    assert client.put("/api/videos/0000000000zz/player", json=PLAYER).status_code == 404


def test_short_url_has_no_scheme(monkeypatch):
    monkeypatch.setattr(reels_api.config, "PUBLIC_BASE_URL", "https://clipit.example.com/")
    assert reels_api.short_url("k3j9x2m4qa") == "clipit.example.com/v/k3j9x2m4qa"
    monkeypatch.setattr(reels_api.config, "PUBLIC_BASE_URL", "http://localhost:3000")
    assert reels_api.short_url("k3j9x2m4qa") == "localhost:3000/v/k3j9x2m4qa"
