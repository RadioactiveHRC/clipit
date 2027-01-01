"""Milestone 5 endpoints: public verify pages, the public key, and "Check a reel".

    GET  /api/public-key                         the server's PUBLIC signing key (never the private one)
    GET  /api/verify/<reel_id>                   the signed manifest, its signature re-checked on every visit
    GET  /api/verify/<reel_id>/source/<n>.mp4    clip n's stretch of the original film (and only that)
    GET  /api/verify/<reel_id>/manifest.json     manifest + signature + public key, to check offline
    POST /api/check                              upload a copy of a reel: is it honest?

Verify pages are unlisted: nothing here lists reels, and every reel id is checked (10 letters and
digits) before storage is touched. The game film's own id is never shown, because it would unlock the
whole game (/api/videos/<id>/source): only the clips' stretches of film are public. If the athlete asked
for it, those are blurred copies (blur_render.py), but the signed record is still about the real film.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import threading
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from python_multipart.exceptions import FormParserError

from . import manifest as manifests
from . import reel_check, signing
from .hashing import CHUNK_SIZE, RunningHash
from .reel_files import public_name
from .reels_api import REEL_ID, reel_key
from .scratch import scratch_dir
from .storage import Storage, get_storage
from .uploads import FileFieldReader, UploadTooLarge, limited_body, save_piece
from .videos import FORM_OVERHEAD_BYTES, NO_FILE_MESSAGE, clean_filename, extension_of

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)

NOT_FOUND = "Reel not found."
CLIP_INDEX = re.compile(r"0|[1-9][0-9]{0,2}")  # "2", never "02": one address per clip
CLIP_FIELDS = ("index", "source_start", "source_end", "reel_start", "reel_end")
CHECK_EXTENSIONS = (".mp4", ".mov", ".m4v", ".webm")
MAX_CHECK_MB = 500
MAX_CHECK_BYTES = MAX_CHECK_MB * 1024 * 1024
MAX_REELS_SEARCHED = 200  # "Check a reel" without a reel id compares against the newest 200 signed reels
UNREADABLE = "We couldn't read that video."
DAMAGED = "This reel's signed record is damaged, so it can't be checked."
NO_KEY = "ClipIt can't check signatures right now: its signing key is missing or damaged."
TOO_LONG = "That video is longer than 10 minutes. Check a highlight reel, not a whole game."
SEVERAL_VIDEOS = (
    "This file has more than one video in it, and we can't tell which one people see. Export it as a normal "
    "video and check that copy."
)
WHOLE_FILM = (
    "This is the full game film that this reel was cut from, byte for byte. To check a highlight reel, "
    "upload the reel instead."
)
BUSY = "ClipIt is busy checking other videos. Please try again in a minute."
# Checking decodes the whole upload (up to 30 s of CPU for a 10-minute file): at most 2 at once, so a
# few people checking can't slow down everyone's reels.
_checking = threading.BoundedSemaphore(2)


# --- Loading a signed reel ---


def _signed(store: Storage, reel_id: str) -> tuple[dict, str]:
    """A finished reel's (manifest, signature), signing it now if it was made before Milestone 5. Else 404."""
    if not REEL_ID.fullmatch(reel_id) or not store.exists(reel_key(reel_id)):
        raise HTTPException(404, NOT_FOUND)  # the id is checked BEFORE storage is touched
    try:
        if store.read_json(reel_key(reel_id))["status"] != "done":
            raise HTTPException(404, NOT_FOUND)  # still rendering, or failed: no verify page
        return manifests.ensure_signed(store, reel_id)
    except HTTPException:
        raise
    except manifests.NotSignable:
        raise HTTPException(404, NOT_FOUND) from None
    except (signing.MissingKey, signing.DamagedKey):
        raise HTTPException(503, NO_KEY) from None
    except (manifests.DamagedRecord, json.JSONDecodeError, KeyError, TypeError):
        logger.exception("The saved record of reel %s is damaged", reel_id)
        raise HTTPException(409, DAMAGED) from None
    except Exception:
        logger.exception("Could not sign reel %s", reel_id)
        raise HTTPException(500, "We couldn't prepare this verify page. Please try again.") from None


def _is_blurred(store: Storage, reel_id: str) -> bool:
    return bool(store.read_json(reel_key(reel_id)).get("blur_others"))


def _public_key(store: Storage) -> Ed25519PublicKey:
    try:
        return signing.load_or_create_key(store).public_key()
    except (signing.MissingKey, signing.DamagedKey):
        logger.exception("The signing key can't be used")
        raise HTTPException(503, NO_KEY) from None


def _signature_valid(reel_id: str, manifest: dict, signature: str, public: Ed25519PublicKey) -> bool:
    """Signed by ClipIt, and for THIS reel: another reel's record copied here has a real signature too."""
    return manifest.get("reel_id") == reel_id and signing.verify_manifest(manifest, signature, public)


def reel_id_from_text(text: str) -> str:
    """The reel id in what someone typed or pasted: "k3j9x2m4qa", or a link to its verify page like
    "https://localhost:3000/v/K3J9X2M4QA?from=email" (the same rules as the Check page's form)."""
    path = re.split(r"[?#]", text.strip(), maxsplit=1)[0]
    return path.rstrip("/").rsplit("/", 1)[-1].lower()


def _clip_rows(reel_id: str, manifest: dict) -> list[dict]:
    """Each signed clip, with the address of its stretch of the original film."""
    try:
        return [
            {
                **{key: clip[key] for key in CLIP_FIELDS},
                "source_video_url": f"/api/verify/{reel_id}/source/{int(clip['index'])}.mp4",
            }
            for clip in manifest["clips"]
        ]
    except (KeyError, TypeError, ValueError):  # a manifest someone broke by hand (its signature fails too)
        return []


# --- Endpoints ---


@router.get("/public-key")
def public_key() -> dict:
    """The server's public key, so anyone can check ClipIt's signatures themselves."""
    store = get_storage()
    _public_key(store)  # a plain sentence if the key is gone
    return signing.public_key_info(store)


@router.get("/verify/{reel_id}")
def verify_reel(reel_id: str) -> dict:
    """Everything the public verify page (/v/<reel_id>) shows."""
    store = get_storage()
    manifest, signature = _signed(store, reel_id)
    public = _public_key(store)
    return {
        "reel_id": reel_id,
        "signature_valid": _signature_valid(reel_id, manifest, signature, public),
        "signature": signature,
        "key_fingerprint": signing.key_fingerprint(public),
        "manifest": manifest,
        "reel_video_url": f"/api/reels/{reel_id}/reel.mp4",
        "clips": _clip_rows(reel_id, manifest),
        "blur_others": _is_blurred(store, reel_id),  # not signed: it's about this page, not about the film
    }


@router.get("/verify/{reel_id}/source/{index}.mp4")
def source_segment(reel_id: str, index: str) -> FileResponse:
    """Clip `index`'s stretch of the original film, without the badge. Supports Range (seeking)."""
    store = get_storage()
    if not REEL_ID.fullmatch(reel_id) or not CLIP_INDEX.fullmatch(index):
        raise HTTPException(404, "Clip not found.")
    _signed(store, reel_id)  # (cuts the segments too, for a reel made before Milestone 5)
    key = reel_key(reel_id, public_name(store.read_json(reel_key(reel_id)), f"source-{index}.mp4"))
    if not store.exists(key):
        raise HTTPException(404, "Clip not found.")
    return FileResponse(store.local_path(key), media_type="video/mp4")


@router.get("/verify/{reel_id}/manifest.json")
def download_manifest(reel_id: str) -> Response:
    """The signed manifest, its signature and the public key, as a file anyone can check OFFLINE.

    For example, in Python with the `cryptography` package:

        import base64, json
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        bundle = json.load(open("clipit-manifest-k3j9x2m4qa.json"))
        key = Ed25519PublicKey.from_public_bytes(base64.b64decode(bundle["public_key"]))
        signed = json.dumps(bundle["manifest"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        key.verify(base64.b64decode(bundle["signature"]), signed.encode("utf-8"))
        # No error = genuine and unchanged. Any edit raises cryptography's InvalidSignature.
        assert bundle["manifest"]["reel_id"] == "k3j9x2m4qa"  # ...and it is about THIS reel

    The signed bytes are what Python's json.dumps writes (sorted keys, no spaces; a number like 3.0
    stays "3.0", where JavaScript would write "3"). So that any language can check it, the bundle
    also has "signed_bytes": those exact bytes, base64. Check the signature over them, then read the
    manifest from them (JSON.parse in a browser).
    Also compare the key with GET /api/public-key (its "fingerprint"), so you know whose key it is.
    """
    store = get_storage()
    manifest, signature = _signed(store, reel_id)
    public = base64.b64encode(signing.raw_public_key(_public_key(store))).decode("ascii")
    signed_bytes = base64.b64encode(signing.canonical_json(manifest)).decode("ascii")
    bundle = {
        "manifest": manifest,
        "signature": signature,
        "public_key": public,
        "signed_bytes": signed_bytes,
    }
    return Response(
        json.dumps(bundle, indent=2, ensure_ascii=False).encode("utf-8"),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="clipit-manifest-{reel_id}.json"'},
    )


# --- "Check a reel" ---


async def _receive_check_upload(request: Request, folder: Path) -> tuple[Path, str, dict[str, str]]:
    """Stream the form's "file" into `folder` (and fingerprint it). Returns (path, sha256, text fields)."""
    try:
        reader = FileFieldReader(request.headers.get("content-type", ""))
    except ValueError:
        raise HTTPException(400, NO_FILE_MESSAGE) from None
    body = limited_body(request, MAX_CHECK_BYTES + FORM_OVERHEAD_BYTES)
    running = RunningHash()
    try:
        pending = bytearray()
        async for chunk in body:  # first just until the file's name arrives, so it's checked first
            pending += reader.feed(chunk)
            if reader.filename is not None:
                break
        if reader.filename is None:
            raise HTTPException(400, NO_FILE_MESSAGE)
        extension = extension_of(clean_filename(reader.filename))
        if extension not in CHECK_EXTENSIONS:
            raise HTTPException(400, "Only .mp4, .mov, .m4v and .webm videos can be checked.")
        path = folder / f"upload{extension}"  # our own name: what the browser sent is never a path
        with open(path, "wb") as dst:
            async for chunk in body:
                pending += reader.feed(chunk)
                if len(pending) >= CHUNK_SIZE:
                    await run_in_threadpool(save_piece, dst, running, pending, MAX_CHECK_BYTES)
                    pending.clear()
            await run_in_threadpool(save_piece, dst, running, pending, MAX_CHECK_BYTES)
        if not reader.finished:
            raise HTTPException(400, "The upload stopped before the end of the file. Please try again.")
    except FormParserError:
        raise HTTPException(400, "That upload was not a valid file form.") from None
    except UploadTooLarge:
        raise HTTPException(413, f"That video is too big to check. The limit is {MAX_CHECK_MB} MB.") from None
    return path, running.hexdigest(), reader.fields


def _newest_signed(store: Storage) -> list[tuple[dict, str]]:
    """The newest signed reels' (manifest, signature), at most MAX_REELS_SEARCHED. Signs nothing."""
    folder = store.local_path("reels")  # (like scratch.py: listing a folder needs the real path)
    if not folder.is_dir():
        return []
    signed = [
        path.parent
        for path in folder.glob("*/manifest.sig")
        if REEL_ID.fullmatch(path.parent.name) and (path.parent / "manifest.json").is_file()
    ]
    if len(signed) > MAX_REELS_SEARCHED:
        logger.warning("Check a reel: %d signed reels, searching the newest", len(signed))
    signed.sort(key=_signed_at, reverse=True)
    pairs = []
    for reel in signed[:MAX_REELS_SEARCHED]:
        try:
            saved = manifests.load_signed(store, reel.name)
        except (OSError, ValueError):  # deleted a moment ago, or a damaged file: skip it, check the rest
            logger.warning("Check a reel: skipped unreadable manifest of reel %s", reel.name)
            continue
        if saved is not None and saved[0].get("reel_id") == reel.name:  # (else: another reel's, copied)
            pairs.append(saved)
    return pairs


def _signed_at(reel: Path) -> float:
    """When a reel folder's signature was saved (0 if it vanished meanwhile)."""
    try:
        return (reel / "manifest.sig").stat().st_mtime
    except OSError:
        return 0.0


def _gives_away_a_blurred_reel(store: Storage, found: dict) -> bool:
    """Is this an UNBLURRED reel of a film that also has a blurred one?

    A blurred clip fits every reel with that play in it. So without this, checking a clip from a blurred
    page could answer with the link of another reel, where everybody is sharp. We look at every reel, not
    only the newest ones: an old blurred reel still has its public page.
    """
    if _is_blurred(store, found["reel_id"]):
        return False
    for path in store.local_path("reels").glob("*/reel.json"):
        try:
            reel = store.read_json(reel_key(path.parent.name))
        except (OSError, ValueError):  # deleted a moment ago, or a damaged file
            continue
        if reel.get("blur_others") and reel.get("source_sha256") == found["source"]["sha256"]:
            return True
    return False


def _check_file(store: Storage, path: Path, sha256: str, reel_id: str) -> dict:
    """The slow part of /api/check (decoding and comparing frames), run on a worker thread.

    Signatures are checked again on every request, so a manifest edited on disk shows up as not matching.
    """
    if not _checking.acquire(blocking=False):
        raise HTTPException(503, BUSY)
    try:
        public = _public_key(store)
        if reel_id:  # "check against THIS reel"
            manifest, signature = _signed(store, reel_id)
            named = [(manifest, _signature_valid(reel_id, manifest, signature, public))]
            return reel_check.check_file(path, named, sha256=sha256, chosen=True)[1]
        candidates = [(m, signing.verify_manifest(m, sig, public)) for m, sig in _newest_signed(store)]
        found, result = reel_check.check_file(path, candidates, sha256=sha256)
        if found and _gives_away_a_blurred_reel(store, found):
            result["reel_id"] = None  # the answer stays, the link goes
        return result
    except reel_check.UnreadableVideo:
        raise HTTPException(400, UNREADABLE) from None
    except reel_check.VideoTooLong:
        raise HTTPException(400, TOO_LONG) from None
    except reel_check.SeveralVideos:
        raise HTTPException(400, SEVERAL_VIDEOS) from None
    except reel_check.WholeGameFilm:
        raise HTTPException(400, WHOLE_FILM) from None
    except reel_check.BadManifest:
        raise HTTPException(409, DAMAGED) from None
    finally:
        _checking.release()


@router.post("/check")
async def check_reel(request: Request) -> dict:
    """Upload a copy of a reel (form field "file"; optional "reel_id"), get back a CheckResult.

    The upload is streamed into storage/tmp (never held in memory) and deleted when the check is done.
    The frame comparing runs on a worker thread, so the server keeps answering other requests.
    """
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_CHECK_BYTES + FORM_OVERHEAD_BYTES:
        raise HTTPException(413, f"That video is too big to check. The limit is {MAX_CHECK_MB} MB.")
    store = get_storage()
    with scratch_dir(store, "clipit-check-") as folder:  # deleted when the check is done, even on errors
        path, sha256, fields = await _receive_check_upload(request, folder)
        reel_id = reel_id_from_text(fields.get("reel_id", ""))
        return await run_in_threadpool(_check_file, store, path, sha256, reel_id)
