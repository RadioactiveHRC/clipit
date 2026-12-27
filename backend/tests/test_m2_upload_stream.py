"""Milestone 2: uploads are read as they stream in, so a huge film is refused early and saved only once."""

import asyncio
import os
from collections.abc import Iterator

import httpx
import pytest

from clipit import videos
from clipit.app import app
from clipit.storage import LocalStorage
from clipit.uploads import FileFieldReader

BOUNDARY = "CLIPIT"


def nothing_stored(store: LocalStorage) -> bool:
    folder = store.root / "videos"
    return not folder.exists() or not any(folder.iterdir())


def film_upload(filename: str, megabytes: int, finish: bool = True) -> Iterator[bytes]:
    """A multipart upload made lazily, 1 MB at a time, so a test can "send" 64 MB without building it."""
    yield (
        f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: video/mp4\r\n\r\n"
    ).encode()
    for _ in range(megabytes):
        yield bytes(1024 * 1024)
    if finish:
        yield f"\r\n--{BOUNDARY}--\r\n".encode()


def post_streamed(pieces: Iterator[bytes]) -> tuple[httpx.Response, int]:
    """POST an upload piece by piece with no Content-Length header, like a chunked upload.

    Returns the response and how many pieces the server actually read before it answered.
    (TestClient would read the whole body up front, so this talks to the app directly.)
    """
    pulled = 0

    async def body():
        nonlocal pulled
        for piece in pieces:
            pulled += 1
            yield piece

    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            headers = {"content-type": f"multipart/form-data; boundary={BOUNDARY}"}
            return await http.post("/api/videos", content=body(), headers=headers)

    response = asyncio.run(send())
    return response, pulled


def test_upload_without_size_header_is_stopped_once_past_the_limit(store, monkeypatch):
    monkeypatch.setattr(videos, "MAX_UPLOAD_BYTES", 1024 * 1024)
    response, pulled = post_streamed(film_upload("game.mp4", megabytes=64))
    assert response.status_code == 413
    assert "The limit is 12 GB" in response.json()["detail"]
    assert pulled <= 3  # the form header and about 1 MB of video, not all 64 MB
    assert nothing_stored(store)


def test_wrong_extension_is_refused_before_the_video_arrives(store):
    response, pulled = post_streamed(film_upload("game.avi", megabytes=64))
    assert response.status_code == 400
    assert pulled == 1  # only the form header was read
    assert nothing_stored(store)


def test_upload_cut_off_before_the_end_is_400(store):
    response, _ = post_streamed(film_upload("game.mp4", megabytes=2, finish=False))
    assert response.status_code == 400
    assert "stopped" in response.json()["detail"]
    assert nothing_stored(store)


def test_file_field_reader_works_with_any_chunk_size():
    # The video contains bytes that look like the start of the boundary, which must not confuse it.
    video = os.urandom(5000) + f"\r\n--{BOUNDARY[:-1]}".encode() + os.urandom(100)
    head = (
        f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="note"\r\n\r\nhello\r\n'
        f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="file"; filename="game.mp4"\r\n\r\n'
    )
    body = head.encode() + video + f"\r\n--{BOUNDARY}--\r\n".encode()

    for size in (1, 7, 4096, len(body)):
        reader = FileFieldReader(f"multipart/form-data; boundary={BOUNDARY}")
        received = b"".join(reader.feed(body[i : i + size]) for i in range(0, len(body), size))
        assert received == video
        assert reader.filename == "game.mp4"
        assert reader.finished

    with pytest.raises(ValueError):
        FileFieldReader("application/json")
