"""Milestone 2: upload a game film, see who is in a frame, and pick your player."""

import hashlib
import math
import os
import re
from datetime import datetime
from urllib.parse import unquote

import cv2
import numpy as np
import pytest

from clipit import detect, media, videos
from clipit.hashing import RunningHash, sha256_file
from clipit.storage import LocalStorage
from tests.videos import make_test_video

MISSING_ID = "0123456789ab"  # the right shape for an id, but no such video


def stored_videos(store: LocalStorage) -> list[str]:
    folder = store.root / "videos"
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


# --- Fingerprints, storage, video reading ---


def test_sha256_streaming_matches_hashlib(tmp_path):
    data = os.urandom(2_500_000)  # bigger than one 1 MB chunk, and not a whole number of chunks
    path = tmp_path / "blob.bin"
    path.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()

    assert sha256_file(path) == expected
    assert sha256_file(path, chunk_size=4099) == expected

    running = RunningHash()
    for start in range(0, len(data), 333_333):
        running.update(data[start : start + 333_333])
    assert running.hexdigest() == expected
    assert running.size_bytes == len(data)


@pytest.mark.parametrize(
    "key", ["../secret", "videos/../../etc/passwd", "/etc/passwd", "", "a//b", "./a", "a\\..\\b", "videos/.."]
)
def test_storage_rejects_unsafe_keys(tmp_path, key):
    store = LocalStorage(tmp_path / "storage")
    with pytest.raises(ValueError):
        store.local_path(key)
    with pytest.raises(ValueError):
        store.write_json(key, {"x": 1})
    assert not (tmp_path / "secret").exists()


def test_storage_round_trip_and_failed_write_leaves_nothing(tmp_path):
    store = LocalStorage(tmp_path)
    store.write_json("videos/abc/meta.json", {"a": 1})
    assert store.read_json("videos/abc/meta.json") == {"a": 1}

    with pytest.raises(RuntimeError), store.open_write("videos/abc/half.bin") as f:
        f.write(b"partial")
        raise RuntimeError("the upload died halfway")
    assert not store.exists("videos/abc/half.bin")
    assert [p.name for p in (tmp_path / "videos" / "abc").iterdir()] == ["meta.json"]

    store.delete("videos/abc")
    assert not store.exists("videos/abc")


def test_probe_and_seek_land_on_the_right_frame(sample_video):
    info = media.probe_video(sample_video)
    assert info["frame_count"] == 40
    assert info["fps"] == pytest.approx(10)
    assert info["duration"] == pytest.approx(4.0)
    assert (info["width"], info["height"]) == (640, 360)

    # Seeking to 2.0 s must give frame 20, the same frame you get by reading from the start.
    cap = cv2.VideoCapture(str(sample_video))
    frames = [cap.read()[1] for _ in range(30)]
    cap.release()
    seeked = media.read_frame_at(sample_video, 2.0)
    diffs = [np.abs(seeked.astype(int) - f.astype(int)).mean() for f in frames]
    assert int(np.argmin(diffs)) == 20


NTSC = 30000 / 1001  # the "29.97 fps" that phones and camcorders record at


@pytest.mark.parametrize(
    "t, fps, expected",
    [(2.0, 10, 20), (0.0, NTSC, 0), (0.1, NTSC, 2), (0.7, NTSC, 20), (0.1, 25, 2), (1 / 3, 30, 10)],
)
def test_frame_index_at_rounds_down(t, fps, expected):
    # Frame i is on screen from i/fps until (i+1)/fps, so the frame showing at t is floor(t * fps).
    assert media.frame_index_at(t, fps) == expected


@pytest.mark.parametrize("fps", [10, NTSC])
def test_seek_returns_the_frame_on_screen(tmp_path, fps):
    # At 29.97 fps OpenCV's own seek-by-time hands back the NEXT frame, so this case catches an
    # off-by-one that a 10 fps video hides.
    path = make_test_video(tmp_path / "film.mp4", seconds=3, fps=fps, size=(320, 180), use_ffmpeg=True)
    cap = cv2.VideoCapture(str(path))
    frames = [cap.read()[1] for _ in range(round(3 * fps))]
    cap.release()
    for t in (0.7, 1.4, 2.1):
        seeked = media.read_frame_at(path, t)
        diffs = [np.abs(seeked.astype(int) - f.astype(int)).mean() for f in frames]
        assert int(np.argmin(diffs)) == math.floor(t * fps + 1e-6), f"wrong frame at t={t}"


def test_probe_rejects_garbage(tmp_path):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"definitely not a video " * 500)
    with pytest.raises(ValueError):
        media.probe_video(junk)


def test_test_video_is_not_mirror_symmetric(sample_video):
    # Later milestones check that a flipped clip is caught, which only works on a lopsided picture.
    frame = media.read_frame_at(sample_video, 0.0)
    assert np.abs(frame.astype(int) - frame[:, ::-1].astype(int)).mean() > 20


# --- Person detection (YOLO itself is faked; we test the maths around it) ---


def test_detect_people_scales_boxes_back_to_original_pixels(monkeypatch):
    seen = []

    def fake_predict(image):
        seen.append(image.shape)
        # Rows of [x1, y1, x2, y2, conf] in the 960 px wide copy. The last one is too unsure to keep.
        return np.array([[300, 40, 340, 200, 0.80], [10, 20, 60, 180, 0.90], [5, 5, 9, 9, 0.10]])

    monkeypatch.setattr(detect, "_predict", fake_predict)
    boxes = detect.detect_people(np.zeros((1080, 1920, 3), np.uint8))

    assert seen == [(540, 960, 3)]  # YOLO was shown a half-size copy...
    assert boxes == [  # ...but the boxes come back in full-size pixels, sorted left to right
        {"id": 0, "x1": 20.0, "y1": 40.0, "x2": 120.0, "y2": 360.0, "conf": 0.9},
        {"id": 1, "x1": 600.0, "y1": 80.0, "x2": 680.0, "y2": 400.0, "conf": 0.8},
    ]
    assert all(type(box[k]) is float for box in boxes for k in ("x1", "y1", "x2", "y2", "conf"))


def test_yolo_is_told_how_big_our_copy_is(monkeypatch):
    # YOLO shrinks every picture to 640 px by itself unless it is given a size, so making a bigger
    # copy is not enough. On a real school game, 640 px missed about 1 in 4 players.
    sizes = []

    class FakeModel:
        def predict(self, image, **options):
            sizes.append(options.get("imgsz"))
            raise LookupError("seen enough")  # we only care about what YOLO was asked

    monkeypatch.setattr(detect, "load_model", FakeModel)
    for detector in (detect.detect_people, detect.detect_people_and_balls):
        with pytest.raises(LookupError):
            detector(np.zeros((1080, 1920, 3), np.uint8))
    assert sizes == [960, 960]


def test_small_frames_are_not_upscaled_and_boxes_stay_inside_the_frame():
    frame = np.zeros((360, 640, 3), np.uint8)
    same, scale = detect.shrink_for_inference(frame)
    assert same is frame and scale == 1.0
    boxes = detect.to_boxes(np.array([[-20, -5, 700, 400, 0.5]]), 1.0, 640, 360)
    assert boxes == [{"id": 0, "x1": 0.0, "y1": 0.0, "x2": 640.0, "y2": 360.0, "conf": 0.5}]


@pytest.mark.parametrize(
    "t, duration, expected",
    [(2.0, 10, 2.0), (2.04, 10, 2.0), (2.06, 10, 2.1), (-1, 10, 0.0), (99, 4.0, 3.9), (float("inf"), 4, 3.9),
     (0.5, 0.03, 0.0)],
)  # fmt: skip
def test_snap_time(t, duration, expected):
    assert videos.snap_time(t, duration) == expected


# --- Upload endpoint ---


def test_config(client):
    expected = {"max_upload_mb": videos.MAX_UPLOAD_MB, "accepted": [".mp4", ".mov"]}
    assert client.get("/api/config").json() == expected


def test_upload_happy_path(client, store, post_video, sample_video):
    response = post_video(sample_video)
    assert response.status_code == 201, response.text
    meta = response.json()

    assert set(meta) == set(videos.VideoMeta.model_fields)  # exactly the contract's keys
    assert re.fullmatch(r"[0-9a-f]{12}", meta["id"])
    assert meta["filename"] == "game.mp4"
    assert meta["sha256"] == hashlib.sha256(sample_video.read_bytes()).hexdigest()
    assert meta["size_bytes"] == sample_video.stat().st_size
    assert meta["duration"] == pytest.approx(4.0, abs=0.11)
    assert meta["fps"] == pytest.approx(10)
    assert (meta["width"], meta["height"]) == (640, 360)
    assert meta["selection"] is None
    assert meta["uploaded_at"].endswith("Z") and datetime.fromisoformat(meta["uploaded_at"]).tzinfo

    # The saved copy is byte-for-byte the upload, and GET returns the same metadata.
    assert sha256_file(store.local_path(f"videos/{meta['id']}/source.mp4")) == meta["sha256"]
    assert client.get(f"/api/videos/{meta['id']}").json() == meta


def test_upload_accepts_mov_in_any_case(client, post_video, sample_video):
    response = post_video(sample_video, name="Game Film.MOV")
    assert response.status_code == 201, response.text
    video_id = response.json()["id"]
    assert response.json()["filename"] == "Game Film.MOV"
    assert client.get(f"/api/videos/{video_id}/source").headers["content-type"] == "video/quicktime"


def test_upload_wrong_extension_is_400(client, store, post_video, sample_video):
    response = post_video(sample_video, name="game.avi")
    assert response.status_code == 400
    assert ".mp4" in response.json()["detail"]
    assert stored_videos(store) == []


def test_upload_missing_file_field_is_400(client, store):
    assert client.post("/api/videos", data={"not_file": "x"}).status_code == 400
    assert client.post("/api/videos", files={"video": ("game.mp4", b"x" * 100)}).status_code == 400
    assert stored_videos(store) == []


def test_upload_with_a_very_long_name_is_still_an_mp4(client, post_video, sample_video):
    response = post_video(sample_video, name="g" * 210 + ".mp4")
    assert response.status_code == 201, response.text
    assert response.json()["filename"].endswith("ggg.mp4") and len(response.json()["filename"]) == 200


def test_upload_of_a_film_that_was_cut_off_says_where_it_stops(client, store, post_video, tmp_path):
    # Like a download that stopped halfway: the start plays, and the file still claims its full length.
    whole = make_test_video(tmp_path / "whole.mp4", seconds=30, use_ffmpeg=True).read_bytes()
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(whole[: len(whole) // 2])

    response = post_video(cut)
    assert response.status_code == 400
    assert re.search(r"stops at 0:1\d, but it should be 0:30 long", response.json()["detail"])
    assert stored_videos(store) == []


def test_upload_garbage_named_mp4_is_400_and_deleted(client, store, post_video, tmp_path):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(os.urandom(50_000))
    response = post_video(junk)
    assert response.status_code == 400
    assert "detail" in response.json()
    assert stored_videos(store) == []


def test_upload_over_limit_is_caught_while_streaming(client, store, post_video, sample_video, monkeypatch):
    monkeypatch.setattr(videos, "MAX_UPLOAD_BYTES", 1000)
    # Make the early size-header check pass, so the byte counting while saving has to catch it.
    monkeypatch.setattr(videos, "FORM_OVERHEAD_BYTES", 10**9)
    response = post_video(sample_video)
    assert response.status_code == 413
    assert "The limit is 12 GB" in response.json()["detail"]
    assert stored_videos(store) == []


def test_upload_over_limit_is_refused_from_the_size_header(client, store, post_video, tmp_path, monkeypatch):
    monkeypatch.setattr(videos, "MAX_UPLOAD_BYTES", 1000)
    monkeypatch.setattr(videos, "FORM_OVERHEAD_BYTES", 0)
    big = tmp_path / "big.mp4"
    big.write_bytes(b"\0" * 5000)
    assert post_video(big).status_code == 413
    assert stored_videos(store) == []


def test_a_phones_whole_game_fits():
    """90 minutes at 1080p are about 11,700 MB. The old limit of 2 GB shut out nearly every full game."""
    assert videos.MAX_UPLOAD_MB >= 90 * 130


def test_the_limit_is_said_in_a_way_people_understand(monkeypatch):
    assert "The limit is 12 GB. Upload each half" in videos.too_large_message()
    monkeypatch.setattr(videos, "MAX_UPLOAD_MB", 500)
    assert "The limit is 500 MB." in videos.too_large_message()


def test_a_film_that_doesnt_fit_on_the_disk_is_refused(client, store, post_video, tmp_path, monkeypatch):
    monkeypatch.setattr(type(store), "free_bytes", lambda self: 1000)
    big = tmp_path / "big.mp4"
    big.write_bytes(b"\0" * 5000)
    response = post_video(big)
    assert response.status_code == 507
    assert "free space" in response.json()["detail"]
    assert stored_videos(store) == []


# --- Frame + detections endpoint ---


def test_frame_boxes_are_in_original_pixels_and_cached(client, post_video, tmp_path, monkeypatch):
    calls = []

    def fake_predict(image):
        calls.append(image.shape)
        return np.array([[300.0, 40.0, 340.0, 200.0, 0.8], [10.0, 20.0, 60.0, 180.0, 0.9]])

    monkeypatch.setattr(detect, "_predict", fake_predict)
    video_id = post_video(make_test_video(tmp_path / "wide.mp4", size=(1920, 1080))).json()["id"]

    first = client.get(f"/api/videos/{video_id}/frame", params={"t": 2})
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["t"] == 2.0
    assert (body["width"], body["height"]) == (1920, 1080)
    assert calls == [(540, 960, 3)]
    assert [(b["id"], b["x1"], b["y1"], b["x2"], b["y2"]) for b in body["boxes"]] == [
        (0, 20.0, 40.0, 120.0, 360.0),
        (1, 600.0, 80.0, 680.0, 400.0),
    ]
    assert body["image_url"] == f"http://testserver/api/videos/{video_id}/frames/2000.jpg"

    image = client.get(body["image_url"])
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(image.content, np.uint8), cv2.IMREAD_COLOR).shape == (1080, 1920, 3)

    # Asking again, even for a time that rounds to the same 0.1 s, comes from the cache.
    again = client.get(f"/api/videos/{video_id}/frame", params={"t": 2.04})
    assert again.json() == body
    assert len(calls) == 1


def test_frame_time_is_clamped_and_defaults_to_2s(client, post_video, sample_video, fake_people):
    video_id = post_video(sample_video).json()["id"]
    url = f"/api/videos/{video_id}/frame"

    assert client.get(url).json()["t"] == 2.0
    assert client.get(url, params={"t": -5}).json()["t"] == 0.0
    late = client.get(url, params={"t": 999})
    assert late.status_code == 200, late.text
    assert 3.8 <= late.json()["t"] <= 4.0 - 0.05
    assert client.get(url, params={"t": "nan"}).status_code == 400
    assert len(fake_people.calls) == 3


# --- Picking your player ---


def test_selection_persists_and_shows_up_in_get(client, post_video, sample_video, fake_people):
    video_id = post_video(sample_video).json()["id"]
    frame = client.get(f"/api/videos/{video_id}/frame", params={"t": 1.5}).json()

    response = client.post(f"/api/videos/{video_id}/selection", json={"t": frame["t"], "box_id": 1})
    assert response.status_code == 200, response.text
    expected = {"t": 1.5, "box": fake_people.boxes[1]}
    assert response.json()["selection"] == expected
    assert client.get(f"/api/videos/{video_id}").json()["selection"] == expected


def test_selection_rejects_unknown_box_or_unloaded_frame(client, post_video, sample_video, fake_people):
    video_id = post_video(sample_video).json()["id"]
    client.get(f"/api/videos/{video_id}/frame", params={"t": 1.5})
    url = f"/api/videos/{video_id}/selection"

    assert client.post(url, json={"t": 1.5, "box_id": 99}).status_code == 400
    assert client.post(url, json={"t": 3.0, "box_id": 0}).status_code == 400  # that frame was never loaded
    assert client.get(f"/api/videos/{video_id}").json()["selection"] is None


# --- Unknown and malicious ids ---


def test_unknown_video_is_404(client):
    for suffix in ["", "/frame", "/source", "/frames/2000.jpg"]:
        assert client.get(f"/api/videos/{MISSING_ID}{suffix}").status_code == 404
    assert client.post(f"/api/videos/{MISSING_ID}/selection", json={"t": 2, "box_id": 0}).status_code == 404


# Each of these reaches our handler as a single path piece, so the test proves our own id check
# refuses it. (A plain "../.." never gets that far: the HTTP client and the router drop it first.)
BAD_IDS = ["%2E%2E", "..%5C..%5Cetc", "%2E%2E%5Cmeta", "0123456789ab%00", "ABCDEF123456", "0123456789abc"]


@pytest.fixture
def id_checks(monkeypatch) -> list[str]:
    """Blow up if storage is touched, and record every id that check_video_id was asked about."""

    def explode():
        raise AssertionError("storage was touched for a bad id or frame name")

    checked = []
    real_check = videos.check_video_id

    def spy(video_id):
        checked.append(video_id)
        real_check(video_id)

    monkeypatch.setattr(videos, "get_storage", explode)
    monkeypatch.setattr(videos, "check_video_id", spy)
    return checked


@pytest.mark.parametrize("bad_id", BAD_IDS)
def test_bad_video_id_never_touches_storage(client, id_checks, bad_id):
    for suffix in ["", "/frame", "/source", "/frames/2000.jpg"]:
        assert client.get(f"/api/videos/{bad_id}{suffix}").status_code == 404
    assert client.post(f"/api/videos/{bad_id}/selection", json={"t": 2, "box_id": 0}).status_code == 404
    # All 5 handlers really ran and asked about this id, so the 404 came from our check.
    assert id_checks == [unquote(bad_id)] * 5


@pytest.mark.parametrize("bad_name", ["%2E%2E", "%2E%2E%5Cmeta", "abc", "-1"])
def test_bad_frame_name_never_touches_storage(client, id_checks, bad_name):
    assert client.get(f"/api/videos/{MISSING_ID}/frames/{bad_name}.jpg").status_code == 404
    assert id_checks == [MISSING_ID]  # the handler ran; the name check stopped it before storage


# --- Serving the original video ---


def test_source_supports_range_requests(client, post_video, sample_video):
    video_id = post_video(sample_video).json()["id"]
    data = sample_video.read_bytes()
    url = f"/api/videos/{video_id}/source"

    partial = client.get(url, headers={"Range": "bytes=100-199"})
    assert partial.status_code == 206
    assert partial.headers["content-range"] == f"bytes 100-199/{len(data)}"
    assert partial.content == data[100:200]

    full = client.get(url)
    assert full.status_code == 200
    assert full.headers["accept-ranges"] == "bytes"
    assert full.headers["content-type"] == "video/mp4"
    assert full.content == data
