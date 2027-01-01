"""Milestone 5 (builder's tests): the verify endpoints and "Check a reel", through the API.

Uses the Milestone 4 fake game (conftest.py's `found` fixture). The spec tests (test_m5_spec_*.py)
cover tampering and the verify page's contents; these cover the upload form, the key, and the
offline check exactly as verify_api.download_manifest's docstring tells people to do it.
"""

import base64
import json
import logging
import os
import stat
import threading

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from fastapi.testclient import TestClient

from clipit import config, errors, signing, uploads, verify_api
from clipit.app import app
from clipit.videos import NO_FILE_MESSAGE
from tests import m5_spec_helpers as m5
from tests.test_m4_reels import make_reel


@pytest.fixture
def reel_id(client, found) -> str:
    """A two-clip reel of the fake game, rendered (and so signed)."""
    reel = make_reel(client, found[0], ["p1", "p2"]).json()
    assert reel["status"] == "done", reel
    return reel["reel_id"]


@pytest.fixture
def reel_file(client, reel_id, tmp_path):
    path = tmp_path / "copy.mp4"
    path.write_bytes(client.get(f"/api/reels/{reel_id}/reel.mp4").content)
    return path


def check(client, path, name="copy.mp4", **fields):
    with open(path, "rb") as f:
        return client.post("/api/check", files={"file": (name, f, "video/mp4")}, data=fields)


def tmp_is_empty(store) -> bool:
    folder = store.local_path("tmp")
    return not folder.exists() or not any(folder.iterdir())


# --- The key ---


def test_the_key_is_made_at_startup_and_only_the_public_half_is_shown(client, store):
    key_file = store.local_path(signing.KEY_KEY)
    assert key_file.is_file()  # made by app startup, before any reel
    assert stat.S_IMODE(os.stat(key_file).st_mode) == 0o600  # only this computer's user can read it
    info = client.get("/api/public-key").json()
    assert set(info) == {"algorithm", "public_key", "public_key_pem", "fingerprint"}
    assert info["algorithm"] == "Ed25519" and len(base64.b64decode(info["public_key"])) == 32
    assert "PRIVATE" not in json.dumps(info)
    assert client.get("/api/public-key").json() == info  # the same key every time


def test_a_lost_key_is_never_quietly_replaced(client, store, reel_id):
    """A new key would make every reel signed so far look tampered with: stop and say so instead."""
    store.delete(signing.KEY_KEY)
    with pytest.raises(signing.MissingKey):
        signing.load_or_create_key(store)
    with pytest.raises(signing.MissingKey), TestClient(app):
        pass  # the server refuses to start
    assert not store.exists(signing.KEY_KEY)


@pytest.mark.parametrize("damage", ["missing", "garbage"])
def test_a_key_lost_while_the_server_runs_is_explained(client, store, reel_id, reel_file, damage):
    if damage == "missing":
        store.delete(signing.KEY_KEY)
    else:
        store.local_path(signing.KEY_KEY).write_text("not a key")
    from_the_website = {"Origin": config.FRONTEND_ORIGIN}
    for response in (
        client.get(f"/api/verify/{reel_id}", headers=from_the_website),
        client.get(f"/api/verify/{reel_id}/manifest.json", headers=from_the_website),
        client.get("/api/public-key", headers=from_the_website),
        check(client, reel_file),
    ):
        assert response.status_code == 503 and response.json()["detail"] == verify_api.NO_KEY


def test_a_garbage_key_file_stops_the_server_with_a_clear_message(store):
    path = store.local_path(signing.KEY_KEY)
    path.parent.mkdir(parents=True)
    path.write_text("not a key")
    with pytest.raises(signing.DamagedKey, match="damaged"), TestClient(app):
        pass
    assert path.read_text() == "not a key"  # never replaced


def test_a_new_key_is_logged_by_its_fingerprint_only(store, caplog):
    with caplog.at_level(logging.INFO, logger="clipit.signing"):
        key = signing.load_or_create_key(store)
    assert signing.key_fingerprint(key.public_key()) in caplog.text and "PRIVATE" not in caplog.text


def test_numbers_json_cant_write_are_never_signed():
    with pytest.raises(ValueError):
        signing.canonical_json({"duration": float("nan")})


# --- Records that were copied or damaged ---


def test_another_reels_record_doesnt_count_as_signed(client, store, found, reel_id):
    """Its signature is real, but it promises something about ANOTHER reel."""
    other = make_reel(client, found[0], ["p2"]).json()["reel_id"]
    for name in ("manifest.json", "manifest.sig"):
        store.local_path(f"reels/{other}/{name}").write_bytes(
            store.local_path(f"reels/{reel_id}/{name}").read_bytes()
        )
    assert client.get(f"/api/verify/{reel_id}").json()["signature_valid"] is True
    assert client.get(f"/api/verify/{other}").json()["signature_valid"] is False
    copy = store.local_path(f"reels/{reel_id}/reel.mp4")
    told = check(client, copy, reel_id=other).json()
    assert told["signature_valid"] is False and "can't be trusted" in told["summary"]
    found_by_itself = check(client, copy).json()
    assert found_by_itself["signature_valid"] is True and found_by_itself["reel_id"] == reel_id


@pytest.mark.parametrize("damaged", [b"", b"[]", b"null", b'"text"', b'{"reel": []}', b'{"reel": NaN}', b"{"])
def test_one_damaged_record_doesnt_stop_everyone_elses_checks(client, store, found, reel_file, damaged):
    other = make_reel(client, found[0], ["p2"]).json()["reel_id"]
    store.local_path(f"reels/{other}/manifest.json").write_bytes(damaged)
    result = check(client, reel_file)
    assert result.status_code == 200 and result.json()["verdict"] == "verified"
    for response in (
        check(client, reel_file, reel_id=other),
        client.get(f"/api/verify/{other}"),
        client.get(f"/api/verify/{other}/manifest.json"),
    ):
        assert response.status_code == 409 and response.json()["detail"] == verify_api.DAMAGED


def test_a_record_without_its_film_doesnt_stop_everyone_elses_checks(client, store, found, reel_file):
    other = make_reel(client, found[0], ["p2"]).json()["reel_id"]
    manifest = store.read_json(f"reels/{other}/manifest.json")
    for source in (None, "gone", {}):
        store.write_json(f"reels/{other}/manifest.json", {**manifest, "source": source})
        assert check(client, reel_file).json()["verdict"] == "verified"


@pytest.mark.parametrize("damaged", [b"", b"[]", b'{"status": '])
def test_a_reel_file_cut_off_in_the_middle_is_explained(client, store, reel_id, damaged):
    store.local_path(f"reels/{reel_id}/reel.json").write_bytes(damaged)
    response = client.get(f"/api/verify/{reel_id}")
    assert response.status_code == 409 and response.json()["detail"] == verify_api.DAMAGED


def test_a_crash_reaches_the_website_as_a_plain_sentence(client, monkeypatch):
    """Without this the browser hides the answer (no CORS headers) and the page says ClipIt is down."""

    def crash(store):
        raise RuntimeError("secret path /Users/someone/clipit")

    monkeypatch.setattr(verify_api.signing, "public_key_info", crash)
    response = client.get("/api/public-key", headers={"Origin": config.FRONTEND_ORIGIN})
    assert response.status_code == 500 and response.json() == {"detail": errors.CRASHED}
    assert response.headers["access-control-allow-origin"] == config.FRONTEND_ORIGIN


# --- Verify pages ---


def test_the_verify_page_and_the_offline_check(client, store, reel_id):
    page = client.get(f"/api/verify/{reel_id}").json()
    assert page["signature_valid"] is True and page["reel_id"] == reel_id
    assert page["key_fingerprint"] == client.get("/api/public-key").json()["fingerprint"]
    assert [c["source_video_url"] for c in page["clips"]] == [
        f"/api/verify/{reel_id}/source/0.mp4",
        f"/api/verify/{reel_id}/source/1.mp4",
    ]
    download = client.get(f"/api/verify/{reel_id}/manifest.json")
    assert download.headers["content-disposition"] == f'attachment; filename="clipit-manifest-{reel_id}.json"'
    # Exactly the steps in download_manifest's docstring:
    bundle = json.loads(download.content)
    key = Ed25519PublicKey.from_public_bytes(base64.b64decode(bundle["public_key"]))
    signed = json.dumps(bundle["manifest"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    key.verify(base64.b64decode(bundle["signature"]), signed.encode("utf-8"))  # no error: genuine
    bundle["manifest"]["clips"][0]["source_start"] += 1.0  # "the play happened a second later"
    changed = json.dumps(bundle["manifest"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    with pytest.raises(InvalidSignature):
        key.verify(base64.b64decode(bundle["signature"]), changed.encode("utf-8"))
    # Any language: check the signature over the exact signed bytes, then read the manifest from them.
    signed_bytes = base64.b64decode(bundle["signed_bytes"])
    key.verify(base64.b64decode(bundle["signature"]), signed_bytes)
    assert json.loads(signed_bytes) == json.loads(download.content)["manifest"]


def test_no_public_page_names_the_game_film(client, store, found, reel_id, reel_file):
    """With the film's id, anyone could download the whole game and list every athlete's reels."""
    video_id = found[0]
    pages = [
        client.get(f"/api/reels/{reel_id}").text,
        client.get(f"/api/verify/{reel_id}").text,
        client.get(f"/api/verify/{reel_id}/manifest.json").text,
        check(client, reel_file).text,
        check(client, reel_file, reel_id=reel_id).text,
    ]
    assert all(video_id not in page for page in pages)
    assert client.get(f"/api/videos/{video_id}/reels").json()[0]["video_id"] == video_id  # the owner's view


@pytest.mark.parametrize("index", ["2", "0000", "00", "01", "1.5", "+1"])
def test_only_the_reels_own_clips_are_served(client, reel_id, index):
    assert client.get(f"/api/verify/{reel_id}/source/{index}.mp4").status_code in (404, 422)


# --- "Check a reel" ---


def test_a_copy_of_the_reel_is_found_without_being_told_which(client, store, reel_id, reel_file):
    result = check(client, reel_file).json()
    assert result["verdict"] == "verified" and result["exact_copy"] is True
    assert result["reel_id"] == reel_id and result["signature_valid"] is True
    assert [c["status"] for c in result["clips"]] == ["match", "match"]
    assert tmp_is_empty(store)  # the upload is deleted once it's checked


@pytest.mark.parametrize(
    "given",
    [
        "{id}", " {id} ", "{ID}", "http://localhost:3000/v/{id}", "localhost:3000/v/{id}/",
        "https://localhost:3015/v/{id}?from=email", "http://localhost:3000/v/{ID}#clips",
    ],
)  # fmt: skip
def test_the_reel_id_can_be_typed_or_pasted_as_a_link(client, reel_id, reel_file, given):
    result = check(client, reel_file, reel_id=given.format(id=reel_id, ID=reel_id.upper()))
    assert result.status_code == 200 and result.json()["reel_id"] == reel_id


def test_only_two_checks_run_at_once(client, store, reel_file, monkeypatch):
    busy = threading.BoundedSemaphore(1)
    busy.acquire()  # someone else's check is running
    monkeypatch.setattr(verify_api, "_checking", busy)
    response = check(client, reel_file)
    assert response.status_code == 503 and response.json()["detail"] == verify_api.BUSY
    assert tmp_is_empty(store)


def test_checking_against_an_unknown_reel_is_404(client, store, reel_id, reel_file):
    response = check(client, reel_file, reel_id="zzzzzzzzzz")
    assert response.status_code == 404 and response.json()["detail"] == "Reel not found."
    assert tmp_is_empty(store)


def test_another_video_is_not_found(client, store, reel_id, sample_video):
    result = check(client, sample_video).json()
    assert result["verdict"] == "not_found" and result["reel_id"] is None
    assert result["clips"] == [] and result["unexplained"] == [] and result["signature_valid"] is None
    assert result["upload"] == {"duration": 4.0, "width": 640, "height": 360}
    # Told which reel to compare with, every clip is reported missing.
    told = check(client, sample_video, reel_id=reel_id).json()
    assert told["verdict"] == "not_found" and told["reel_id"] == reel_id
    assert [c["status"] for c in told["clips"]] == ["missing", "missing"]


def test_the_untouched_game_film_is_recognized(client, store, found, reel_id):
    """To the checker, everything around the clips is "added footage". So the honest film was "altered"."""
    film = next(store.local_path(f"videos/{found[0]}").glob("source.*"))
    for fields in ({}, {"reel_id": reel_id}):
        response = check(client, film, **fields)
        assert response.status_code == 400
        assert "full game film" in response.json()["detail"]
        assert found[0] not in response.text
    assert tmp_is_empty(store)


def test_checking_needs_no_signed_reels_to_say_not_found(client, store, sample_video):
    result = check(client, sample_video)
    assert result.status_code == 200 and result.json()["verdict"] == "not_found"


def test_bad_uploads_are_refused_in_plain_words(client, store, tmp_path):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video at all " * 500)
    response = check(client, junk)
    assert response.status_code == 400 and response.json()["detail"] == "We couldn't read that video."
    response = check(client, junk, name="game.avi")
    assert response.status_code == 400 and ".mp4" in response.json()["detail"]
    response = client.post("/api/check", data={"reel_id": "abcdefghij"})
    assert response.status_code == 400 and response.json()["detail"] == NO_FILE_MESSAGE
    too_big = str(verify_api.MAX_CHECK_BYTES + 10_000_000)
    response = client.post("/api/check", content=b"x", headers={"content-length": too_big})
    assert response.status_code == 413 and "500 MB" in response.json()["detail"]
    assert tmp_is_empty(store)


def test_a_file_with_two_videos_in_it_is_refused_in_plain_words(client, store, reel_file, sample_video):
    tracks = ["-i", sample_video, "-map", "0:v", "-map", "1:v", "-c", "copy"]
    both = m5.transform(reel_file, reel_file.with_name("both.mp4"), *tracks)
    response = check(client, both)
    assert response.status_code == 400 and "more than one video" in response.json()["detail"]
    assert tmp_is_empty(store)


def test_a_file_over_the_limit_is_cut_off_while_it_streams(client, store, tmp_path, monkeypatch):
    monkeypatch.setattr(verify_api, "MAX_CHECK_BYTES", 1000)
    big = tmp_path / "big.mp4"
    big.write_bytes(b"0" * 5000)
    response = check(client, big)
    assert response.status_code == 413 and tmp_is_empty(store)


def test_only_the_newest_signed_reels_are_searched(client, store, found, caplog, monkeypatch):
    first = make_reel(client, found[0], ["p1"]).json()["reel_id"]
    second = make_reel(client, found[0], ["p2"]).json()["reel_id"]
    os.utime(store.local_path(f"reels/{first}/manifest.sig"), (1, 1))  # signed long ago
    store.local_path("reels/NOT-A-REEL").mkdir()  # folders that aren't reels are skipped
    monkeypatch.setattr(verify_api, "MAX_REELS_SEARCHED", 1)
    with caplog.at_level(logging.WARNING, logger="clipit.verify_api"):
        newest = verify_api._newest_signed(store)
    assert [manifest["reel_id"] for manifest, _ in newest] == [second]
    assert "2 signed reels" in caplog.text


# --- The upload form's text fields ---


def form(*parts: tuple[str, str | None, bytes]) -> tuple[str, bytes]:
    """A multipart body by hand: (field name, file name or None, bytes) per part."""
    body = b""
    for name, filename, data in parts:
        disposition = f'form-data; name="{name}"' + (f'; filename="{filename}"' if filename else "")
        body += f"--XyZ\r\nContent-Disposition: {disposition}\r\n\r\n".encode() + data + b"\r\n"
    return "multipart/form-data; boundary=XyZ", body + b"--XyZ--\r\n"


def test_text_fields_are_kept_short_and_never_mixed_with_the_file():
    content_type, body = form(
        ("file", "a.mp4", b"VIDEO BYTES"),
        ("reel_id", None, b"abcdefghij"),  # after the file is fine too
        ("note", None, b"x" * 5000),
    )
    reader = uploads.FileFieldReader(content_type)
    data = b"".join(reader.feed(body[i : i + 7]) for i in range(0, len(body), 7))  # in small pieces
    assert data == b"VIDEO BYTES" and reader.finished and reader.filename == "a.mp4"
    assert reader.fields["reel_id"] == "abcdefghij"
    assert len(reader.fields["note"]) == uploads.MAX_TEXT_BYTES
    many = [(f"f{i}", None, b"1") for i in range(uploads.MAX_TEXT_FIELDS + 5)]
    content_type, body = form(*many)
    reader = uploads.FileFieldReader(content_type)
    reader.feed(body)
    assert len(reader.fields) == uploads.MAX_TEXT_FIELDS and reader.filename is None
