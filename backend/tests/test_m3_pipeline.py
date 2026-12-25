"""Milestone 3: follow the picked player through a whole (fake) game, end to end.

The game film is made up (tests/videos.py: four colored "players"), and YOLO is replaced by a fake
that reports exactly where the players were drawn. Everything else runs for real: reading the video,
the ByteTrack-style tracker, jersey colors, following, the API, the job runner and ffmpeg.
"""

import gzip
import json

import cv2
import numpy as np
import pytest

from clipit import detect, jobs, media, track_api, tracking
from tests.videos import CUT_AT, GAME_FPS, HIDDEN, ball_box, game_boxes, make_game_video

PICK_T = 2.0  # the moment the athlete picks themselves (Milestone 2)


def box_dicts(boxes: list[tuple], confs: list[float]) -> list[dict]:
    """Boxes the way detect.py returns them: sorted left to right and numbered."""
    rows = sorted(zip(boxes, confs, strict=True))
    return [dict(id=i, x1=b[0], y1=b[1], x2=b[2], y2=b[3], conf=c) for i, (b, c) in enumerate(rows)]


def covered(box, other) -> float:
    """How much of `box`'s width `other` hides."""
    return max(0.0, min(box[2], other[2]) - max(box[0], other[0])) / (box[2] - box[0])


class FakeYolo:
    """Stands in for detect.detect_people_and_balls and reports where the players really are.

    It can't see the clock, so it counts calls: the pass looks at every 2nd frame of the 20 fps
    video, so call n is the frame at n * 0.1 s. Like real YOLO, it misses "you" when the rival is
    right in front of them, and is unsure about them when they are half hidden.
    """

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, frame: np.ndarray) -> tuple[list[dict], list[dict]]:
        t = self.calls * 2 / GAME_FPS
        self.calls += 1
        boxes, confs = [], []
        for name, box in game_boxes(t).items():
            hidden = covered(box, game_boxes(t)["rival"]) if name == "you" else 0.0
            if hidden < 0.75:
                boxes.append(box)
                confs.append(0.35 if hidden >= 0.3 else 0.9)
        ball = ball_box(t)
        return box_dicts(boxes, confs), box_dicts([ball], [0.3]) if ball else []


def you_at(t: float):
    return game_boxes(t).get("you")


def iou(box, true_box) -> float:
    return 0.0 if box is None or true_box is None else tracking.iou(tuple(box), true_box)


@pytest.fixture
def fake_yolo(monkeypatch) -> FakeYolo:
    fake = FakeYolo()
    monkeypatch.setattr(detect, "detect_people_and_balls", fake)
    # The Milestone 2 player pick only ever looks at the frame at PICK_T.
    people = game_boxes(PICK_T)
    monkeypatch.setattr(detect, "detect_people", lambda frame: box_dicts(list(people.values()), [0.9] * 4))
    return fake


@pytest.fixture
def inline_jobs(monkeypatch):
    """Jobs finish inside the request, and every progress update is saved."""
    monkeypatch.setattr(jobs, "RUN_INLINE", True)
    monkeypatch.setattr(jobs, "MIN_SAVE_INTERVAL_S", 0.0)


def pick(client, video_id: str, name: str) -> None:
    frame = client.get(f"/api/videos/{video_id}/frame", params={"t": PICK_T}).json()
    target = game_boxes(PICK_T)[name]
    box_id = next(b["id"] for b in frame["boxes"] if iou((b["x1"], b["y1"], b["x2"], b["y2"]), target) > 0.99)
    response = client.post(f"/api/videos/{video_id}/selection", json={"t": PICK_T, "box_id": box_id})
    assert response.status_code == 200, response.text


@pytest.fixture
def game(client, post_video, tmp_path, fake_yolo, inline_jobs) -> str:
    """An uploaded fake game where the athlete has picked "you". Returns the video id."""
    video_id = post_video(make_game_video(tmp_path / "game.mp4")).json()["id"]
    pick(client, video_id, "you")
    return video_id


@pytest.fixture
def tracked(client, game) -> tuple[str, dict]:
    response = client.post(f"/api/videos/{game}/track")
    assert response.status_code == 202 and response.json()["status"] == "done", response.text
    return game, client.get(f"/api/videos/{game}/track").json()


def test_detect_people_and_balls_runs_yolo_once_and_splits_the_classes(monkeypatch):
    seen = []

    def fake_predict(image):
        seen.append(image.shape)
        # [x1, y1, x2, y2, conf, class] in the 960 px wide copy: two people, a ball, a weak person.
        return np.array([[300, 40, 340, 200, 0.8, 0], [10, 20, 60, 180, 0.9, 0],
                         [100, 150, 108, 158, 0.2, 32], [5, 5, 9, 9, 0.2, 0]])  # fmt: skip

    monkeypatch.setattr(detect, "_predict_people_and_balls", fake_predict)
    people, balls = detect.detect_people_and_balls(np.zeros((1080, 1920, 3), np.uint8))
    assert seen == [(540, 960, 3)]
    assert [(p["x1"], p["conf"]) for p in people] == [(20.0, 0.9), (600.0, 0.8)]  # weak person dropped
    assert balls == [{"id": 0, "x1": 200.0, "y1": 300.0, "x2": 216.0, "y2": 316.0, "conf": 0.2}]


def test_tracking_needs_a_player_pick(client, post_video, tmp_path, fake_yolo, inline_jobs):
    video_id = post_video(make_game_video(tmp_path / "game.mp4")).json()["id"]
    assert client.post(f"/api/videos/{video_id}/track").status_code == 400
    assert client.get(f"/api/videos/{video_id}/jobs/track").status_code == 404
    assert client.get(f"/api/videos/{video_id}/track").status_code == 404
    assert client.get(f"/api/videos/{video_id}/tracks-at", params={"t": 1}).status_code == 404
    assert client.post(f"/api/videos/{video_id}/debug-video").status_code == 400
    assert client.get(f"/api/videos/{video_id}/jobs/nonsense").status_code == 404
    assert fake_yolo.calls == 0


def test_detection_pass_saves_everyone_once(client, store, game, fake_yolo):
    assert client.post(f"/api/videos/{game}/track").json()["status"] == "done"
    data = json.loads(gzip.decompress(store.read_bytes(f"videos/{game}/detections.json.gz")))
    assert (data["fps"], data["frame_step"], data["sample_fps"]) == (20, 2, 10)
    assert (data["width"], data["height"]) == (640, 360)
    assert [f["t"] for f in data["frames"]] == pytest.approx([n / 10 for n in range(120)])
    assert fake_yolo.calls == 120  # every 2nd frame, read in one go

    replay = FakeYolo()  # sees the same thing again, frame by frame
    for frame in data["frames"]:
        detected, _ = replay(None)
        assert [p["box"] for p in frame["people"]] == [[d["x1"], d["y1"], d["x2"], d["y2"]] for d in detected]
        for person in frame["people"]:
            assert isinstance(person["track_id"], int)
            assert len(person["hist"]) == 24 and sum(person["hist"]) == pytest.approx(1, abs=0.02)
    early = data["frames"][20]  # t = 2.0: the ball is saved too, for Milestone 4
    assert early["balls"] == [{"box": list(ball_box(2.0)), "conf": 0.3}]

    # Jersey colors: "you" matches the teammate (same red shirt), not the blue rival.
    hists = {name: next(p["hist"] for p in early["people"] if iou(p["box"], box) > 0.99)
             for name, box in game_boxes(2.0).items()}  # fmt: skip
    assert tracking.color_similarity(hists["you"], hists["teammate"]) > 0.9
    assert tracking.color_similarity(hists["you"], hists["rival"]) < 0.3

    # Asking again re-uses the saved pass: no second trip through the video.
    again = client.post(f"/api/videos/{game}/track")
    assert again.status_code == 202 and again.json()["status"] == "done"
    assert fake_yolo.calls == 120


def test_track_follows_the_right_player(client, tracked):
    video_id, track = tracked
    points = track["points"]
    assert (track["sample_fps"], track["width"], track["height"]) == (10, 640, 360)
    assert track["anchors"] == [{"t": PICK_T, "box": list(you_at(PICK_T))}]
    assert len(points) == 120
    at = {round(p["t"], 1): p for p in points}
    assert at[PICK_T]["source"] == "anchor"

    # Never on the wrong person: every box we report is "you" (not the rival, not the red teammate).
    for p in points:
        if p["box"] is not None:
            assert iou(p["box"], you_at(p["t"])) > 0.9, f"followed someone else at t={p['t']}"
    # Followed before and after crossing paths with the rival (and backward to the start).
    assert all(at[t]["box"] is not None for t in (0.0, 1.0, 3.5, 4.8, 5.5))

    # Hidden for a second: lost the whole time, then found again by jersey color.
    assert all(p["source"] == "lost" for p in points if HIDDEN[0] <= p["t"] < HIDDEN[1])
    assert at[HIDDEN[1]]["source"] == "reacquired"
    segments = track["summary"]["lost_segments"]
    assert [HIDDEN[0], HIDDEN[1] - 0.1] in [pytest.approx(s) for s in segments]

    # The camera cut: everybody jumps two body widths, and a teammate wears the same red. Nothing can
    # tell the two apart now, so we leave a gap. (On real film, guessing here was wrong every time.)
    assert all(p["source"] == "lost" for p in points if p["t"] >= CUT_AT)

    summary = track["summary"]
    assert summary["coverage"] == pytest.approx(sum(p["box"] is not None for p in points) / 120, abs=1e-4)
    assert summary["coverage"] > 0.6
    # Found again twice: after crossing paths and after being hidden.
    starts = [
        p
        for n, p in enumerate(points)
        if p["source"] == "reacquired" and points[n - 1]["source"] != "reacquired"
    ]
    assert summary["reacquisitions"] == len(starts) == 2

    # One tap after the cut closes the gap: forward to the end and back to the cut.
    tap = {"t": 10.5, "person_id": person_id(client, video_id, 10.5, you_at(10.5))}
    fixed = client.post(f"/api/videos/{video_id}/anchors", json=tap).json()
    assert all(iou(p["box"], you_at(p["t"])) > 0.9 for p in fixed["points"] if p["t"] >= CUT_AT)


def test_job_reports_progress_until_done(client, store, game, monkeypatch):
    saved = []
    write_json = store.write_json

    def spy(key, obj):
        if key.endswith("jobs/track.json"):
            saved.append(dict(obj))
        write_json(key, obj)

    monkeypatch.setattr(store, "write_json", spy)
    client.post(f"/api/videos/{game}/track")

    assert saved[0]["status"] == "queued" and saved[1]["status"] == "running"
    middle = [r for r in saved if r["status"] == "running" and 0 < r["progress"] < 1]
    assert len(middle) > 50 and middle[-1]["eta_seconds"] is not None
    assert "Finding players" in middle[0]["message"]
    assert [r["progress"] for r in middle] == sorted(r["progress"] for r in middle)
    done = saved[-1]
    assert done["status"] == "done" and done["progress"] == 1 and done["error"] is None
    assert done["started_at"] and done["finished_at"] and done["eta_seconds"] is None
    assert "% of the game" in done["message"]
    assert client.get(f"/api/videos/{game}/jobs/track").json() == done


def test_a_job_left_running_by_a_stopped_server_says_interrupted(client, store, game):
    store.write_json(f"videos/{game}/jobs/track.json", {**jobs._record("track", "running", "Working")})
    job = client.get(f"/api/videos/{game}/jobs/track").json()
    assert job["status"] == "error" and job["error"] == jobs.INTERRUPTED


def person_id(client, video_id: str, t: float, true_box) -> int:
    frame = client.get(f"/api/videos/{video_id}/tracks-at", params={"t": t}).json()
    return next(p["id"] for p in frame["people"] if iou(p["box"], true_box) > 0.99)


def test_fix_the_track_with_anchors(client, tracked):
    video_id, before = tracked
    url = f"/api/videos/{video_id}/anchors"

    frame = client.get(f"/api/videos/{video_id}/tracks-at", params={"t": 9.23}).json()
    assert (frame["t"], frame["width"], frame["height"]) == (pytest.approx(9.2), 640, 360)
    assert [p["id"] for p in frame["people"]] == list(range(4))
    assert all(isinstance(p["track_id"], int) for p in frame["people"])

    # Just after the camera cut the tracker had lost "you". Saying "that's me" fixes it instantly.
    fixed = client.post(url, json={"t": 9.23, "person_id": person_id(client, video_id, 9.2, you_at(9.2))})
    assert fixed.status_code == 200, fixed.text
    track = fixed.json()
    assert [a["t"] for a in track["anchors"]] == [PICK_T, pytest.approx(9.2)]
    at = {round(p["t"], 1): p for p in track["points"]}
    assert at[9.2]["source"] == "anchor" and all(at[t]["box"] is not None for t in (9.3, 9.5, 9.7))
    assert track["summary"]["coverage"] > before["summary"]["coverage"]
    assert client.get(f"/api/videos/{video_id}/track").json() == track

    # A later anchor wins from its time on, even on another person...
    teammate = person_id(client, video_id, 11.0, game_boxes(11.0)["teammate"])
    track = client.post(url, json={"t": 11.0, "person_id": teammate}).json()
    assert all(iou(p["box"], game_boxes(p["t"])["teammate"]) > 0.9 for p in track["points"] if p["t"] >= 11.0)
    # ...and an anchor at the same moment replaces it.
    you = person_id(client, video_id, 11.0, you_at(11.0))
    track = client.post(url, json={"t": 11.04, "person_id": you}).json()
    assert len(track["anchors"]) == 3
    assert all(iou(p["box"], you_at(p["t"])) > 0.9 for p in track["points"] if p["t"] >= 11.0)

    assert client.post(url, json={"t": 11.0, "person_id": 99}).status_code == 400
    assert client.delete(url, params={"t": PICK_T}).status_code == 400  # the first one is the pick
    assert client.delete(url, params={"t": 5.0}).status_code == 404
    assert len(client.delete(url, params={"t": 11.0}).json()["anchors"]) == 2

    # Picking a different player starts over: the old fixes were for the old pick.
    pick(client, video_id, "rival")
    client.post(f"/api/videos/{video_id}/track")
    track = client.get(f"/api/videos/{video_id}/track").json()
    assert track["anchors"] == [{"t": PICK_T, "box": list(game_boxes(PICK_T)["rival"])}]
    assert iou(track["points"][20]["box"], game_boxes(PICK_T)["rival"]) > 0.99


def color_pixels(frame: np.ndarray, box, want: str) -> int:
    """Count strongly green (or orange) pixels on and just around a box's outline."""
    x1, y1, x2, y2 = (int(v) for v in box)
    patch = frame[max(0, y1 - 4) : y2 + 4, max(0, x1 - 4) : x2 + 4].astype(int)
    b, g, r = patch[..., 0], patch[..., 1], patch[..., 2]
    mask = (g - b > 100) & (g - r > 100) if want == "green" else (r > 200) & (g > 90) & (g < 190) & (b < 90)
    return int(mask.sum())


def test_debug_video(client, store, tracked, tmp_path):
    video_id, track = tracked
    job = client.post(f"/api/videos/{video_id}/debug-video")
    assert job.status_code == 202 and job.json()["status"] == "done", job.text
    assert client.get(f"/api/videos/{video_id}/jobs/debug").json()["status"] == "done"
    assert not list(store.local_path("tmp").iterdir())  # the half-made copy in storage/tmp is gone

    response = client.get(f"/api/videos/{video_id}/debug.mp4")
    assert response.status_code == 200 and response.headers["content-type"] == "video/mp4"
    path = tmp_path / "debug.mp4"
    path.write_bytes(response.content)
    info = media.probe_video(path)
    assert (info["width"], info["height"]) == (640, 360)
    assert info["fps"] == pytest.approx(10, abs=0.01)
    assert info["duration"] == pytest.approx(12.0, abs=0.15)
    # Browser-friendly: H.264, with the index ("moov") at the front so playback starts right away.
    cap = cv2.VideoCapture(str(path))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode()
    cap.release()
    assert fourcc.lower() in ("avc1", "h264")
    assert response.content.find(b"moov") < response.content.find(b"mdat")
    ranged = client.get(f"/api/videos/{video_id}/debug.mp4", headers={"Range": "bytes=0-99"})
    assert ranged.status_code == 206 and len(ranged.content) == 100

    # Green box on "you" while tracked; orange the moment they are found again.
    assert color_pixels(media.read_frame_at(path, PICK_T), you_at(PICK_T), "green") > 100
    t = HIDDEN[1]
    assert color_pixels(media.read_frame_at(path, t), you_at(t), "orange") > 100

    # Fixing the track makes the old debug video out of date, so it is removed.
    client.post(f"/api/videos/{video_id}/anchors", json={"t": 9.2, "person_id": 0})
    assert client.get(f"/api/videos/{video_id}/debug.mp4").status_code == 404
    assert client.get(f"/api/videos/{video_id}/jobs/debug").status_code == 404


def test_fixes_need_the_detection_pass_first(client, game):
    url = f"/api/videos/{game}/anchors"
    assert client.post(url, json={"t": 1.0, "person_id": 0}).status_code == 404
    assert client.delete(url, params={"t": 1.0}).status_code == 404


def test_the_track_and_its_job_message_stay_up_to_date(client, tracked):
    video_id, before = tracked

    def job_says(track: dict) -> bool:
        message = client.get(f"/api/videos/{video_id}/jobs/track").json()["message"]
        return message == f"Found you in {round(track['summary']['coverage'] * 100)}% of the game."

    assert job_says(before)
    you = person_id(client, video_id, 9.2, you_at(9.2))
    fixed = client.post(f"/api/videos/{video_id}/anchors", json={"t": 9.2, "person_id": you}).json()
    assert round(fixed["summary"]["coverage"], 2) > round(before["summary"]["coverage"], 2)
    assert job_says(fixed)  # the new coverage, not the one from before the fix

    # Picking another player (Milestone 2) and coming straight back to the track page: the track
    # already follows the new pick, without pressing "Start tracking" again.
    pick(client, video_id, "rival")
    track = client.get(f"/api/videos/{video_id}/track").json()
    assert track["anchors"] == [{"t": PICK_T, "box": list(game_boxes(PICK_T)["rival"])}]
    assert iou(track["points"][20]["box"], game_boxes(PICK_T)["rival"]) > 0.99


def test_a_debug_video_drawn_from_an_older_track_is_not_shown(client, tracked, monkeypatch):
    video_id, _ = tracked
    you = person_id(client, video_id, 9.2, you_at(9.2))
    draw = track_api.render_debug_video

    def draw_then_fix(*args, **kwargs):
        # The athlete fixes the track while the debug video is still being drawn.
        frames = draw(*args, **kwargs)
        track_api.add_anchor(video_id, track_api.AnchorRequest(t=9.2, person_id=you))
        return frames

    monkeypatch.setattr(track_api, "render_debug_video", draw_then_fix)
    job = client.post(f"/api/videos/{video_id}/debug-video").json()
    assert job["status"] == "error" and job["error"] == track_api.DEBUG_OUTDATED
    assert client.get(f"/api/videos/{video_id}/jobs/debug").json()["error"] == track_api.DEBUG_OUTDATED
    assert client.get(f"/api/videos/{video_id}/debug.mp4").status_code == 404

    monkeypatch.setattr(track_api, "render_debug_video", draw)  # rendering again fixes it
    assert client.post(f"/api/videos/{video_id}/debug-video").json()["status"] == "done"
    assert client.get(f"/api/videos/{video_id}/debug.mp4").status_code == 200
    # Re-running follow without changing anything keeps the (still correct) debug video.
    assert client.post(f"/api/videos/{video_id}/track").json()["status"] == "done"
    assert client.get(f"/api/videos/{video_id}/debug.mp4").status_code == 200
