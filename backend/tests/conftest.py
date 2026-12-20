"""Shared test setup: a throwaway storage folder, an API client, and fake game film."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from clipit import detect, jobs, storage
from clipit.app import app
from tests import m4_game
from tests.videos import make_test_video


@pytest.fixture(autouse=True)
def no_real_yolo(monkeypatch):
    """Tests never load the real YOLO model: it is slow and would download weights."""

    def refuse():
        raise RuntimeError("A test tried to load YOLO. Monkeypatch clipit.detect.detect_people instead.")

    monkeypatch.setattr(detect, "load_model", refuse)


@pytest.fixture
def store(tmp_path):
    """Point all storage at a temporary folder that pytest deletes afterwards."""
    local = storage.LocalStorage(tmp_path / "storage")
    storage.set_storage(local)
    yield local
    storage.set_storage(None)


@pytest.fixture
def client(store):
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_video(tmp_path) -> Path:
    """A 4 second, 10 fps, 640x360 MP4 with moving rectangles."""
    return make_test_video(tmp_path / "game.mp4")


FAKE_PEOPLE = [
    {"id": 0, "x1": 40.0, "y1": 60.0, "x2": 120.0, "y2": 300.0, "conf": 0.91},
    {"id": 1, "x1": 400.0, "y1": 80.0, "x2": 470.0, "y2": 320.0, "conf": 0.77},
]


@pytest.fixture
def fake_people(monkeypatch) -> SimpleNamespace:
    """Replace YOLO with two fixed people. `.calls` grows by one per detection; `.boxes` is what it finds."""
    fake = SimpleNamespace(calls=[], boxes=FAKE_PEOPLE)

    def fake_detect(frame):
        fake.calls.append(frame.shape)
        return [dict(box) for box in FAKE_PEOPLE]

    monkeypatch.setattr(detect, "detect_people", fake_detect)
    return fake


@pytest.fixture
def post_video(client):
    """A function that uploads a file the way the browser does (multipart field "file")."""

    def post(path: Path, name: str | None = None):
        with open(path, "rb") as f:
            return client.post("/api/videos", files={"file": (name or path.name, f, "video/mp4")})

    return post


# --- Milestone 4: a fake game with known highlights (tests/m4_game.py) ---


@pytest.fixture
def inline_jobs(monkeypatch):
    """Background jobs finish inside the request, and every progress update is saved."""
    monkeypatch.setattr(jobs, "RUN_INLINE", True)
    monkeypatch.setattr(jobs, "MIN_SAVE_INTERVAL_S", 0.0)


@pytest.fixture(scope="session")
def game_video(tmp_path_factory) -> Path:
    """The 30 s fake game film with crowd noise (made once for the whole test run)."""
    return m4_game.make_game(tmp_path_factory.mktemp("m4") / "game.mp4")


@pytest.fixture
def tracked(client, store, post_video, game_video, inline_jobs) -> str:
    """The game uploaded, stage A "done" (fake detections), you picked and followed. Returns the id."""
    video_id = post_video(game_video).json()["id"]
    m4_game.prepare(store, video_id)
    assert client.post(f"/api/videos/{video_id}/track").json()["status"] == "done"
    return video_id


@pytest.fixture
def found(client, tracked) -> tuple[str, dict]:
    """...and the plays found. Returns (video id, GET /plays)."""
    job = client.post(f"/api/videos/{tracked}/plays")
    assert job.status_code == 202 and job.json()["status"] == "done", job.text
    return tracked, client.get(f"/api/videos/{tracked}/plays").json()
