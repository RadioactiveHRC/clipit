"""What only goes wrong on a full-length game: memory, rounding, and an upload that was cut off."""

import gzip
import weakref

import pytest

from clipit import scratch, track_api
from clipit.detection_pass import detections_key, save_detections
from clipit.storage import LocalStorage
from tests import m4_game

VIDEO = "0123456789ab"


@pytest.fixture
def disk(tmp_path) -> LocalStorage:
    return LocalStorage(tmp_path / "storage")


# --- An upload that was cut off when the server was killed ---


def write(store: LocalStorage, key: str) -> str:
    with store.open_write(key) as f:
        f.write(b"film")
    return key


def cut_off(store: LocalStorage, key: str):
    """What stays on disk when the server is killed (not stopped) while it writes this file."""
    path = store.local_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    left = path.with_name(f".{path.name}.2a9ae2e8.part")
    left.write_bytes(b"half a film")
    return left


def test_a_half_uploaded_film_is_gone_after_a_restart(disk):
    left = cut_off(disk, f"videos/{VIDEO}/source.mp4")
    scratch.clean_unfinished(disk)
    assert not left.exists()
    assert not disk.exists(f"videos/{VIDEO}")  # nothing else was in its folder


def test_cleaning_up_never_touches_a_finished_film(disk):
    """An iPhone film is saved as source.mov: "no source.mp4" doesn't mean "unfinished"."""
    kept = [write(disk, f"videos/{VIDEO}/{name}") for name in ("source.mov", "meta.json", "notes.part")]
    kept.append(write(disk, "reels/k3j9x2m4qa/reel.mp4"))
    left = [cut_off(disk, f"videos/{VIDEO}/frames/2000.jpg"), cut_off(disk, "reels/k3j9x2m4qa/source-0.mp4")]
    scratch.clean_unfinished(disk)
    assert all(disk.exists(key) for key in kept)
    assert not any(path.exists() for path in left)


def test_cleaning_up_an_empty_storage_is_fine(disk):
    scratch.clean_unfinished(disk)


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


# --- What it says when it's done ---


@pytest.mark.parametrize(
    ("coverage", "share"),
    [(0.0, "0%"), (0.0047, "less than 1%"), (0.01, "1%"), (0.873, "87%"), (1.0, "100%")],
)
def test_a_short_find_in_a_long_game_is_not_called_nothing(coverage, share):
    """25.5 seconds of a 90-minute game are 0.47%. "Found you in 0%" sounds like half an hour for nothing."""
    message = track_api._done_message({"summary": {"coverage": coverage}})
    assert message == f"Found you in {share} of the game."
