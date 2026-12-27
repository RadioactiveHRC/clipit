"""What only goes wrong on a full-length game: memory, waiting in line, and an upload that was cut off."""

import gzip
import weakref

import pytest

from clipit import track_api
from clipit.detection_pass import detections_key, save_detections
from clipit.storage import LocalStorage
from tests import m4_game

VIDEO = "0123456789ab"


@pytest.fixture
def disk(tmp_path) -> LocalStorage:
    return LocalStorage(tmp_path / "storage")


# --- Memory ---


def test_the_film_is_only_in_memory_once_when_the_following_starts(disk, monkeypatch):
    """90 minutes of detections fill a gigabyte. The pass must let go of them before they are read back."""

    class Detections(dict):
        """(a plain dict can't be watched with a weak reference)"""

    watched = []

    def detection_pass(path, report):
        found = Detections(m4_game.detections())
        watched.append(weakref.ref(found))
        return found

    def refollow(store, video_id):
        assert watched[0]() is None, "the detection pass's frames are still in memory"
        return {"summary": {"coverage": 1.0}}

    monkeypatch.setattr(track_api, "run_detection_pass", detection_pass)
    monkeypatch.setattr(track_api, "refollow", refollow)
    message = track_api._track_job(disk, {"id": VIDEO, "filename": "game.mp4"}, lambda p, m: None)
    assert message == "Found you in 100% of the game."


def test_the_detections_are_saved_quickly(disk):
    """Squeezing a full game as hard as possible took 30 s, with the bar standing still, to save 7%."""
    save_detections(disk, VIDEO, m4_game.detections())
    raw = disk.read_bytes(detections_key(VIDEO))
    assert gzip.decompress(raw)
    assert raw[8] != 2  # this byte of a .gz file is 2 if it was squeezed as hard as possible
