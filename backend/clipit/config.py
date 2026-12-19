"""Settings, read from environment variables with sensible defaults for local dev."""

import os
from pathlib import Path

# The repo root is two folders up from this file (backend/clipit/config.py).
REPO_ROOT = Path(__file__).resolve().parents[2]

# Where uploaded videos, clips, manifests and the signing key live.
STORAGE_DIR = Path(os.environ.get("CLIPIT_STORAGE", REPO_ROOT / "storage"))

# The frontend's address, so the browser is allowed to call this API (CORS).
FRONTEND_ORIGIN = os.environ.get("CLIPIT_FRONTEND_ORIGIN", "http://localhost:3000")

# Used to build the short "Verified by ClipIt" link stamped on each clip.
PUBLIC_BASE_URL = os.environ.get("CLIPIT_PUBLIC_URL", FRONTEND_ORIGIN)
