"""Where ClipIt keeps its files: uploaded videos, frame snapshots and small JSON records.

Every file is named by a "key", a relative path such as "videos/ab12cd34ef56/source.mp4".
The rest of the backend only talks to the small Storage interface below and never builds
file paths by itself.

Why have an interface at all? Today everything lives in a local folder (LocalStorage). For a
hosted version we plan to move the files to Supabase Storage (cloud file storage). Because
nothing else touches the disk directly, that move means adding one SupabaseStorage class with
these same methods, instead of hunting down every file path in the code.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, BinaryIO

from . import config


def check_key(key: str) -> str:
    """Refuse keys that could escape the storage folder, like "../../etc/passwd" or "/etc/passwd"."""
    if not key or key.startswith("/") or "\\" in key or "\x00" in key:
        raise ValueError(f"Unsafe storage key: {key!r}")
    if any(part in ("", ".", "..") for part in key.split("/")):
        raise ValueError(f"Unsafe storage key: {key!r}")
    return key


class Storage(ABC):
    """The handful of file operations ClipIt needs from any storage backend."""

    @abstractmethod
    def local_path(self, key: str) -> Path:
        """A real file on this computer, for tools like OpenCV and ffmpeg that can only open paths.

        A cloud backend would download the file into a local cache folder and return that path.
        """

    @abstractmethod
    def open_write(self, key: str) -> AbstractContextManager[BinaryIO]:
        """Open a key for writing bytes. Use it in a `with` block.

        The file only appears once the block finishes without an error, so a crash or a
        rejected upload never leaves half a file behind.
        """

    @abstractmethod
    def read_bytes(self, key: str) -> bytes:
        """The whole contents of a (small) file. Raises FileNotFoundError if it is missing."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """True if a file or folder exists at this key."""

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete one file, or a whole folder of files. Deleting something missing is fine."""

    @abstractmethod
    def free_bytes(self) -> int:
        """How much more fits."""

    def write_json(self, key: str, obj: Any) -> None:
        with self.open_write(key) as f:
            f.write(json.dumps(obj, indent=2).encode("utf-8"))

    def read_json(self, key: str) -> Any:
        return json.loads(self.read_bytes(key))


class LocalStorage(Storage):
    """Stores everything in a folder on this computer (storage/ in dev, a temp folder in tests)."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).resolve()

    def local_path(self, key: str) -> Path:
        path = (self.root / check_key(key)).resolve()
        # A second safety net: even a sneaky symlink must not lead outside the storage folder.
        if not path.is_relative_to(self.root):
            raise ValueError(f"Unsafe storage key: {key!r}")
        return path

    @contextmanager
    def open_write(self, key: str) -> Iterator[BinaryIO]:
        path = self.local_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write under a temporary name, then rename. A rename is instant, so other requests
        # never read a half-written file, and if anything fails the temp file is removed.
        temp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.part")
        try:
            with open(temp, "wb") as f:
                yield f
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    def read_bytes(self, key: str) -> bytes:
        return self.local_path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self.local_path(key).exists()

    def delete(self, key: str) -> None:
        path = self.local_path(key)
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)

    def free_bytes(self) -> int:
        self.root.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(self.root).free


_current: Storage | None = None


def get_storage() -> Storage:
    """The storage backend every endpoint uses. Defaults to the local storage/ folder."""
    global _current
    if _current is None:
        _current = LocalStorage(config.STORAGE_DIR)
    return _current


def set_storage(storage: Storage | None) -> None:
    """Swap the backend (tests point it at a temporary folder). None goes back to the default."""
    global _current
    _current = storage
