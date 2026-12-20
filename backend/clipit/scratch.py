"""A scratch folder inside storage for half-made files (reel parts, debug videos being drawn).

Why not the computer's temp folder? If the server stops in the middle of a render, the half-made
files would stay there forever. Keeping them in storage/tmp means clean_scratch() can find and
delete them the next time the server starts.
"""

from __future__ import annotations

import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .storage import Storage, get_storage

SCRATCH = "tmp"


@contextmanager
def scratch_dir(store: Storage, prefix: str):
    """A fresh folder under storage/tmp that is deleted when the `with` block ends."""
    folder = store.local_path(SCRATCH)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=prefix, dir=folder) as path:
        yield Path(path)


def clean_scratch(store: Storage | None = None) -> None:
    """Delete everything left in storage/tmp by work the server never finished (called at startup)."""
    folder = (store or get_storage()).local_path(SCRATCH)
    if not folder.is_dir():
        return
    for leftover in folder.iterdir():
        if leftover.is_dir():
            shutil.rmtree(leftover, ignore_errors=True)
        else:
            leftover.unlink(missing_ok=True)
