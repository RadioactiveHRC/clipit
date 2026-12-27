"""SHA-256 fingerprints of files.

A SHA-256 hash is a 64-character fingerprint of a file's exact bytes: change a single byte and
the fingerprint changes completely. ClipIt records the fingerprint of every uploaded game, so
later steps (and recruiters) can prove which original file a clip was cut from.
"""

import hashlib
from pathlib import Path

# Read 1 MB at a time, so even a 10 GB video never has to fit in memory.
CHUNK_SIZE = 1024 * 1024


class RunningHash:
    """Builds a SHA-256 fingerprint piece by piece while a file streams past, and counts its bytes.

    The upload endpoint feeds it each chunk as it saves the file, so we never have to read the
    video a second time just to fingerprint it.
    """

    def __init__(self) -> None:
        self._sha = hashlib.sha256()
        self.size_bytes = 0

    def update(self, chunk: bytes) -> None:
        self._sha.update(chunk)
        self.size_bytes += len(chunk)

    def hexdigest(self) -> str:
        return self._sha.hexdigest()


def sha256_file(path: Path | str, chunk_size: int = CHUNK_SIZE) -> str:
    """The SHA-256 fingerprint of a file on disk, read in chunks."""
    running = RunningHash()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            running.update(chunk)
    return running.hexdigest()
