"""Building the demo with the real pipeline. Only YOLO is replaced."""

from dataclasses import replace

import numpy as np
import pytest

from clipit import detect
from clipit.demo import build, film, samples, story
from clipit.errors import FriendlyError

SHORT_GAME = replace(story.GAME, seconds=20.0)  # long enough for your first sprint, quick enough for a test
SHORT_ADDED = replace(story.ADDED_PLAY, seconds=2.0)
SAMPLED_EVERY = 3  # the tracker looks at every 3rd frame of a 30 fps film


@pytest.fixture
def perfect_yolo(monkeypatch):
    """Instead of YOLO: a box right around each player as drawn. Like YOLO's, it gets wide in a sprint."""

    class Fake:
        looked_at = 0
        staged = story.stage(SHORT_GAME)

        def people(self, n: int) -> list[dict]:
            boxes, n = [], min(n, self.staged.frames - 1)
            for name, who in self.staged.actors.items():
                kit = self.staged.story.actors[name].kit
                picture, left, top = film.pose(kit, who, n, round(self.staged.camera[n]))
                rows, columns = np.nonzero(picture[:, :, 3])  # the parts that aren't see-through
                x1, x2 = float(left + columns.min()), float(left + columns.max() + 1)
                y1, y2 = float(top + rows.min()), float(top + rows.max() + 1)
                if x2 > 5 and x1 < story.WIDTH - 5:
                    x1, x2 = max(0.0, x1), min(float(story.WIDTH), x2)
                    boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": 0.9})
            return [{"id": n, **box} for n, box in enumerate(boxes)]

        def film_frame(self, _frame) -> tuple[list[dict], list[dict]]:
            self.looked_at += 1
            return self.people((self.looked_at - 1) * SAMPLED_EVERY), []

    fake = Fake()
    monkeypatch.setattr(detect, "detect_people", lambda frame: fake.people(round(build.PICK_AT * story.FPS)))
    monkeypatch.setattr(detect, "detect_people_and_balls", fake.film_frame)
    return fake


def test_build_demo_makes_a_signed_reel_and_copies_that_check_out(client, store, perfect_yolo):
    assert client.get("/api/demo").json()["ready"] is False

    demo = build.build_demo(store, lambda message: None, SHORT_GAME, SHORT_ADDED)

    assert client.get("/api/demo").json() == {"ready": True, **demo}
    page = client.get(f"/api/verify/{demo['reel_id']}").json()
    assert page["signature_valid"] is True
    assert page["blur_others"] is True  # the demo shows what the website does by default
    assert page["manifest"]["player"]["name"] == build.PLAYER["name"]
    # The very same files the website offers get the promised answers from the real endpoint.
    for name, expected in samples.EXPECTED.items():
        video = client.get(f"/api/demo/samples/{name}.mp4")
        assert video.status_code == 200
        answer = client.post("/api/check", files={"file": (f"{name}.mp4", video.content, "video/mp4")}).json()
        assert (name, answer["verdict"], answer["reel_id"]) == (name, expected, demo["reel_id"])
        assert all(clip["status"] == "match" for clip in answer["clips"])  # never blame a real clip
        added = [[pytest.approx(9.5, abs=0.1), pytest.approx(11.5, abs=0.1)]] if name == "added-play" else []
        assert answer["unexplained"] == added


def test_a_track_on_the_wrong_player_stops_the_build(client, store, perfect_yolo):
    """The demo must never quietly show somebody else's highlights."""
    meta = {"id": "abcdefabcdef"}
    staged = perfect_yolo.staged
    points = [
        {"t": n / 10, "box": list(staged.box("blue 5" if n > 100 else story.YOU, n * 3))} for n in range(200)
    ]
    store.write_json(f"videos/{meta['id']}/track.json", {"points": points})
    with pytest.raises(FriendlyError, match="lost number 10"):
        build._check_track(store, meta["id"], SHORT_GAME)


def test_a_demo_with_missing_files_counts_as_no_demo(client, store):
    demo = {"video_id": "abcdefabcdef", "reel_id": "a" * 10, "samples": ["smaller"]}
    store.write_json(build.DEMO_KEY, demo)
    assert client.get("/api/demo").json()["ready"] is False


@pytest.mark.parametrize("name", ["demo", "..%2Fdemo", "smaller", "nope"])
def test_only_our_own_sample_names_are_served(client, store, name):
    assert client.get(f"/api/demo/samples/{name}.mp4").status_code == 404
