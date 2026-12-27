"""Reading a browser upload as it streams in, so a 10 GB game film is never held in memory or copied twice.

The upload endpoints (game films in videos.py, "Check a reel" in verify_api.py) use these pieces:
    limited_body      hands over the request body in the pieces the network delivers, and stops
                      reading once the upload passes the size limit
    FileFieldReader   picks the video's bytes out of the upload form, piece by piece (and keeps
                      any short text fields sent along with it, like a reel id)
    save_piece        fingerprints each piece (SHA-256) and writes it to disk
"""

from collections.abc import AsyncIterator
from typing import BinaryIO

from fastapi import Request
from python_multipart import MultipartParser
from python_multipart.multipart import parse_options_header

from .hashing import RunningHash

MAX_TEXT_FIELDS = 8  # text fields kept from one form (the rest are skipped)
MAX_TEXT_BYTES = 1000  # each kept text field is cut off after this many bytes


class UploadTooLarge(Exception):
    """The upload went past the size limit."""


def save_piece(dst: BinaryIO, running: RunningHash, piece: bytes, max_bytes: int) -> None:
    """Fingerprint one piece of an upload, then write it. Raises UploadTooLarge past max_bytes."""
    running.update(piece)
    if running.size_bytes > max_bytes:
        raise UploadTooLarge()  # checked before writing, so nothing past the limit reaches the disk
    dst.write(piece)


class FileFieldReader:
    """Picks the file out of a browser upload (multipart/form-data) piece by piece, as it arrives.

    On the wire, a browser upload looks like this:
        --boundary
        Content-Disposition: form-data; name="file"; filename="game.mp4"

        <the video's bytes>
        --boundary--
    python-multipart finds those markers for us. We keep only the bytes of the field named "file".
    """

    def __init__(self, content_type: str, field_name: str = "file") -> None:
        kind, options = parse_options_header(content_type)
        boundary = options.get(b"boundary")
        if kind != b"multipart/form-data" or not boundary:
            raise ValueError("This request is not a file upload form.")
        self.field_name = field_name.encode()
        self.filename: str | None = None  # known once the file field's headers have arrived
        self.finished = False  # True once the file's last byte has arrived
        # Small text fields sent with the file (like the "Check a reel" form's reel_id), by name.
        self.fields: dict[str, str] = {}
        self._in_file = False
        self._text_name: str | None = None  # the text field being read right now
        self._text = bytearray()
        self._header_name = b""
        self._header_value = b""
        self._disposition = b""
        self._pieces: list[bytes] = []
        callbacks = {
            "on_header_field": self._on_header_field,
            "on_header_value": self._on_header_value,
            "on_header_end": self._on_header_end,
            "on_headers_finished": self._on_headers_finished,
            "on_part_data": self._on_part_data,
            "on_part_end": self._on_part_end,
        }
        self._parser = MultipartParser(boundary, callbacks)

    def feed(self, chunk: bytes) -> bytes:
        """Parse the next chunk of the request body. Returns the file bytes it held (maybe none)."""
        self._parser.write(chunk)
        found = b"".join(self._pieces)
        self._pieces.clear()
        return found

    # python-multipart calls these while it parses.
    def _on_header_field(self, data: bytes, start: int, end: int) -> None:
        self._header_name += data[start:end]

    def _on_header_value(self, data: bytes, start: int, end: int) -> None:
        self._header_value += data[start:end]

    def _on_header_end(self) -> None:
        if self._header_name.lower() == b"content-disposition":
            self._disposition = self._header_value
        self._header_name = self._header_value = b""

    def _on_headers_finished(self) -> None:
        _, options = parse_options_header(self._disposition)
        self._disposition = b""
        # Only the first part named "file" that really is a file counts; anything else is skipped.
        self._in_file = (
            self.filename is None and options.get(b"name") == self.field_name and b"filename" in options
        )
        if self._in_file:
            self.filename = options[b"filename"].decode("utf-8", errors="replace")
        elif b"filename" not in options and len(self.fields) < MAX_TEXT_FIELDS:
            self._text_name = options.get(b"name", b"").decode("utf-8", errors="replace")

    def _on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self._in_file:
            self._pieces.append(data[start:end])
        elif self._text_name is not None and len(self._text) < MAX_TEXT_BYTES:
            self._text += data[start:end][: MAX_TEXT_BYTES - len(self._text)]  # a short text, never a novel

    def _on_part_end(self) -> None:
        if self._in_file:
            self.finished = True
        elif self._text_name is not None:
            self.fields[self._text_name] = self._text.decode("utf-8", errors="replace")
        self._in_file = False
        self._text_name = None
        self._text = bytearray()


async def limited_body(request: Request, max_bytes: int) -> AsyncIterator[bytes]:
    """The request body in the pieces the network delivers. Raises UploadTooLarge past max_bytes."""
    received = 0
    # Counting here, not trusting the Content-Length header, also covers uploads sent without one.
    async for chunk in request.stream():
        received += len(chunk)
        if received > max_bytes:
            raise UploadTooLarge()
        yield chunk
