"""Ed25519 signatures: how a recruiter knows a reel's manifest really came from this ClipIt server.

A digital signature works with a pair of keys:
- the PRIVATE key stays secret on the server (storage/keys/signing_key.pem, never committed, never
  sent anywhere). Only it can make a signature.
- the PUBLIC key is shared with everyone (GET /api/public-key). Anyone can use it to check that a
  signature was made by the private key AND that the signed text hasn't changed by a single byte.

So if someone edits a manifest (a different player name, a different clip time), the old signature
no longer fits and the check fails. Ed25519 is a modern signature scheme: small 32-byte keys, fast,
and the `cryptography` package implements it for us. We never write our own crypto math.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import threading
from typing import Any

from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .storage import Storage

KEY_KEY = "keys/signing_key.pem"
# Two requests at server start must not both make a key (one would sign with a key that was replaced).
_key_lock = threading.Lock()
logger = logging.getLogger(__name__)


class MissingKey(RuntimeError):
    """Reels were signed, but the key that signed them is gone (it must be restored, not replaced)."""


class DamagedKey(ValueError):
    """The key file is there, but it isn't an Ed25519 key any more (it must be restored, not replaced)."""


def canonical_json(obj: Any) -> bytes:
    """The exact bytes we sign: JSON with sorted keys and no spaces, as UTF-8.

    A signature covers BYTES, and the same data can be written as JSON many ways (key order, spaces).
    Always writing it this one way means signer and checker hash the very same bytes. They are what
    Python's json.dumps writes: numbers stay as Python writes them (3.0 stays "3.0", where JavaScript
    would write "3"), so other languages should check the signature over the bytes the manifest
    download includes ("signed_bytes"). NaN and Infinity aren't JSON at all: never signed.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )


def _anything_signed(store: Storage) -> bool:
    return any(store.local_path("reels").glob("*/manifest.sig"))


def load_or_create_key(store: Storage) -> Ed25519PrivateKey:
    """The server's signing key, made the first time it is needed and the same every time after.

    Kept as an unencrypted PKCS8 PEM file that only this computer's user can read (mode 600).
    Never logged and never returned by any endpoint. If the file is missing after reels were signed,
    we refuse to make a new one (MissingKey): every reel signed so far would look tampered with.
    """
    with _key_lock:
        if not store.exists(KEY_KEY):
            if _anything_signed(store):
                raise MissingKey(
                    f"The signing key ({KEY_KEY} in storage) is missing, but reels were signed with it. "
                    "Put the key file back: a new key would make every signed reel look tampered with."
                )
            key = Ed25519PrivateKey.generate()
            pem = key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
            )
            with store.open_write(KEY_KEY) as f:
                if hasattr(f, "fileno"):
                    os.fchmod(f.fileno(), 0o600)  # owner-only BEFORE the secret is written into it
                f.write(pem)
            logger.info("Made a new signing key (fingerprint %s)", key_fingerprint(key.public_key()))
        pem = store.read_bytes(KEY_KEY)
    try:
        key = serialization.load_pem_private_key(pem, password=None)
    except (ValueError, TypeError, UnsupportedAlgorithm):
        key = None
    if not isinstance(key, Ed25519PrivateKey):
        raise DamagedKey(
            f"The signing key ({KEY_KEY} in storage) is damaged: it isn't an Ed25519 key. Put a good copy of "
            "it back. (If nothing was ever signed with it, delete it and ClipIt makes a new one.)"
        )
    return key


def sign_manifest(manifest: dict, key: Ed25519PrivateKey) -> str:
    """The signature of a manifest (of its canonical JSON bytes), as base64 text."""
    return base64.b64encode(key.sign(canonical_json(manifest))).decode("ascii")


def verify_manifest(manifest: dict, signature_b64: str, public_key: Ed25519PublicKey) -> bool:
    """True only if the signature was made by this key for exactly this manifest. Never raises."""
    try:
        signature = base64.b64decode(signature_b64, validate=True)
        public_key.verify(signature, canonical_json(manifest))
        return True
    except Exception:  # a bad signature, broken base64, or something that isn't JSON data at all
        return False


def raw_public_key(public_key: Ed25519PublicKey) -> bytes:
    """The 32 bytes of a public key."""
    return public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def key_fingerprint(public_key: Ed25519PublicKey) -> str:
    """A short name for a key: the first 16 hex characters of the SHA-256 of its 32 bytes."""
    return hashlib.sha256(raw_public_key(public_key)).hexdigest()[:16]


def public_key_info(store: Storage) -> dict:
    """Everything a recruiter needs to check signatures themselves. (Only the PUBLIC half, of course.)"""
    public_key = load_or_create_key(store).public_key()
    pem = public_key.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    return {
        "algorithm": "Ed25519",
        "public_key": base64.b64encode(raw_public_key(public_key)).decode("ascii"),
        "public_key_pem": pem.decode("ascii"),
        "fingerprint": key_fingerprint(public_key),
    }
