"""Milestone 5 spec tests, part 1: fingerprints of files, the signing key, and signed manifests.

Written from the Milestone 5 design only (not from the code), so they check what was promised:
- SHA-256 of a file is the standard one, read in chunks.
- canonical_json gives the same bytes whatever order the keys are in.
- A manifest signed with the server's Ed25519 key verifies; change ANY signed detail (a clip time,
  a frame hash, the athlete's name, the source fingerprint) and it doesn't. A wrong key or a garbage
  signature gives False, never an exception.
- The key is made once, kept in storage (never in the repo), readable only by its owner (0o600),
  and only its PUBLIC half is ever served.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import logging
import stat

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from clipit import config, signing, storage
from clipit.hashing import sha256_file

KEY = "keys/signing_key.pem"

# A manifest shaped like the Milestone 5 design's, with made-up values.
SAMPLE = {
    "version": 1,
    "kind": "clipit-reel-manifest",
    "reel_id": "k3j9x2m4qa",
    "created_at": "2026-12-20T10:00:00Z",
    "signed_at": "2026-12-20T10:00:05Z",
    "player": {"name": "Zoë O'Quinn-Marsh", "number": "23", "position": "Wing/Forward", "grad_year": 2027},
    "source": {"sha256": "ab" * 32, "duration": 1800.0, "width": 1920, "height": 1080, "fps": 29.97},
    "reel": {
        "sha256": "cd" * 32,
        "duration": 19.019,
        "width": 1280,
        "height": 720,
        "title_card_seconds": 3.003,
        "badge": {"x": 0.81, "y": 0.902, "w": 0.168, "h": 0.076},
    },
    "hashing": {"algorithm": "phash-64", "every_seconds": 0.5, "masked": "badge", "match_threshold": 10},
    "clips": [
        {
            "index": 0,
            "source_start": 221.054,
            "source_end": 229.062,
            "reel_start": 3.003,
            "reel_end": 11.011,
            "frames": [
                {"source_t": 221.054, "reel_t": 3.003, "phash": "c3a1f00d12345678"},
                {"source_t": 221.555, "reel_t": 3.504, "phash": "83a1f00d12345679"},
                {"source_t": 229.028, "reel_t": 10.978, "phash": "ffff0000aaaa5555"},
            ],
        },
        {
            "index": 1,
            "source_start": 1203.3,
            "source_end": 1211.308,
            "reel_start": 11.011,
            "reel_end": 19.019,
            "frames": [{"source_t": 1203.3, "reel_t": 11.011, "phash": "0123456789abcdef"}],
        },
    ],
}


def flip_hex(value: str) -> str:
    """The same hex string with its first character changed."""
    return ("1" if value[0] != "1" else "2") + value[1:]


TAMPERING = {
    "a clip starts a second later": lambda m: m["clips"][0].update(source_start=222.054),
    "a clip's reel time moved": lambda m: m["clips"][1].update(reel_end=20.0),
    "one frame hash changed": lambda m: m["clips"][0]["frames"][1].update(
        phash=flip_hex(m["clips"][0]["frames"][1]["phash"])
    ),
    "a frame hash removed": lambda m: m["clips"][0]["frames"].pop(),
    "the athlete's name swapped": lambda m: m["player"].update(name="Someone Else"),
    "the class year changed": lambda m: m["player"].update(grad_year=2026),
    "another source film": lambda m: m["source"].update(sha256="00" * 32),
    "another reel file": lambda m: m["reel"].update(sha256=flip_hex(m["reel"]["sha256"])),
    "another reel id": lambda m: m.update(reel_id="aaaaaaaaaa"),
    "a looser threshold": lambda m: m["hashing"].update(match_threshold=64),
    "a clip dropped": lambda m: m["clips"].pop(),
    "an extra field": lambda m: m.update(note="trust me"),
}


# --- SHA-256 of files ---


def test_sha256_of_known_files(tmp_path):
    empty, abc = tmp_path / "empty.bin", tmp_path / "abc.txt"
    empty.write_bytes(b"")
    abc.write_bytes(b"abc")
    assert sha256_file(empty) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert sha256_file(abc) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    # Read in many small chunks, a bigger file still gets the standard fingerprint.
    data = bytes(range(256)) * 4099
    big = tmp_path / "big.bin"
    big.write_bytes(data)
    assert sha256_file(big, chunk_size=1000) == hashlib.sha256(data).hexdigest()
    big.write_bytes(data[:-1] + b"\x00")  # one byte changed: a completely different fingerprint
    assert sha256_file(big) != hashlib.sha256(data).hexdigest()


# --- canonical_json ---


def test_canonical_json_is_the_same_whatever_the_key_order():
    one = {"b": 1, "a": {"y": [3, {"q": 1, "p": 2}], "x": "Zoë"}}
    two = {"a": {"x": "Zoë", "y": [3, {"p": 2, "q": 1}]}, "b": 1}
    assert signing.canonical_json(one) == signing.canonical_json(two)
    # Sorted keys, no spaces, and non-ASCII letters kept as UTF-8 (not \u escapes).
    assert signing.canonical_json(one) == '{"a":{"x":"Zoë","y":[3,{"p":2,"q":1}]},"b":1}'.encode()
    assert isinstance(signing.canonical_json(one), bytes)
    expected = json.dumps(SAMPLE, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    assert signing.canonical_json(SAMPLE) == expected


# --- Signing and verifying ---


@pytest.fixture
def key(store) -> Ed25519PrivateKey:
    return signing.load_or_create_key(store)


def test_a_signed_manifest_verifies(key):
    signature = signing.sign_manifest(SAMPLE, key)
    assert isinstance(signature, str) and len(base64.b64decode(signature, validate=True)) == 64
    assert signing.verify_manifest(SAMPLE, signature, key.public_key()) is True
    # Ed25519 signatures are deterministic, and key order / a trip through JSON change nothing.
    assert signing.sign_manifest(json.loads(json.dumps(SAMPLE)), key) == signature
    reordered = json.loads(json.dumps(SAMPLE, sort_keys=True))
    reordered = dict(reversed(list(reordered.items())))
    assert signing.verify_manifest(reordered, signature, key.public_key()) is True
    # And it is a standard Ed25519 signature of the canonical JSON: anyone can check it.
    key.public_key().verify(base64.b64decode(signature), signing.canonical_json(SAMPLE))


@pytest.mark.parametrize("change", TAMPERING.values(), ids=TAMPERING.keys())
def test_a_tampered_manifest_fails(key, change):
    signature = signing.sign_manifest(SAMPLE, key)
    tampered = copy.deepcopy(SAMPLE)
    change(tampered)
    assert tampered != SAMPLE
    assert signing.verify_manifest(tampered, signature, key.public_key()) is False
    assert signing.verify_manifest(SAMPLE, signature, key.public_key()) is True  # the original still does


def test_a_wrong_key_fails(key):
    signature = signing.sign_manifest(SAMPLE, key)
    stranger = Ed25519PrivateKey.generate()
    assert signing.verify_manifest(SAMPLE, signature, stranger.public_key()) is False
    assert signing.verify_manifest(SAMPLE, signing.sign_manifest(SAMPLE, stranger), key.public_key()) is False


@pytest.mark.parametrize(
    "garbage",
    ["", "not base64 at all!", "AAAA", base64.b64encode(b"\x00" * 64).decode(), "=" * 88, "😀" * 10],
)
def test_garbage_signatures_are_false_not_errors(key, garbage):
    assert signing.verify_manifest(SAMPLE, garbage, key.public_key()) is False


def test_a_signature_with_one_byte_changed_fails(key):
    raw = bytearray(base64.b64decode(signing.sign_manifest(SAMPLE, key)))
    raw[10] ^= 0x01
    assert signing.verify_manifest(SAMPLE, base64.b64encode(bytes(raw)).decode(), key.public_key()) is False


# --- The key: made once, kept in storage, private to its owner ---


def test_the_key_is_made_once_and_kept(store, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    assert not store.exists(KEY)
    first = signing.load_or_create_key(store)
    path = store.local_path(KEY)
    assert path.is_file() and path.is_relative_to(store.root)  # in storage (gitignored), not the repo
    assert stat.S_IMODE(path.stat().st_mode) == 0o600  # only the server's own user can read it
    pem = path.read_bytes()
    assert pem.startswith(b"-----BEGIN PRIVATE KEY-----")  # PKCS8, unencrypted
    loaded = serialization.load_pem_private_key(pem, password=None)
    assert isinstance(first, Ed25519PrivateKey) and isinstance(loaded, Ed25519PrivateKey)

    def raw(k: Ed25519PrivateKey) -> bytes:
        return k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)

    assert raw(loaded) == raw(first)
    assert raw(signing.load_or_create_key(store)) == raw(first)  # the same key every later call
    assert path.read_bytes() == pem  # ... and the file isn't rewritten
    # After a restart (a new storage object on the same folder) it is still the same key.
    assert raw(signing.load_or_create_key(storage.LocalStorage(store.root))) == raw(first)
    # A different server (different storage folder) has its own key.
    other = storage.LocalStorage(tmp_path / "another-server")
    assert raw(signing.load_or_create_key(other)) != raw(first)
    assert "PRIVATE KEY" not in caplog.text and pem.decode().splitlines()[1] not in caplog.text


def test_no_key_files_in_the_repo():
    root = config.REPO_ROOT
    backend = root / "backend"
    places = [root, backend, backend / "clipit", backend / "tests", root / "frontend"]
    found = [path for place in places if place.is_dir() for path in place.glob("*.pem")]
    assert found == []


def test_the_key_is_made_when_the_server_starts(client, store):
    assert store.exists(KEY)  # before any request: the lifespan made it


def test_public_key_info(store):
    key = signing.load_or_create_key(store)
    info = signing.public_key_info(store)
    raw = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    assert info["algorithm"] == "Ed25519"
    assert base64.b64decode(info["public_key"]) == raw and len(raw) == 32
    pem_key = serialization.load_pem_public_key(info["public_key_pem"].encode())
    assert isinstance(pem_key, Ed25519PublicKey)
    assert pem_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw) == raw
    assert info["fingerprint"] == hashlib.sha256(raw).hexdigest()[:16]
    assert "PRIVATE" not in json.dumps(info)


def test_the_public_key_endpoint_never_shows_the_private_key(client, store):
    response = client.get("/api/public-key")
    assert response.status_code == 200
    assert response.json() == signing.public_key_info(store)
    pem = store.local_path(KEY).read_text()
    private_raw = serialization.load_pem_private_key(pem.encode(), password=None).private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
    )
    assert "PRIVATE" not in response.text
    assert pem.splitlines()[1] not in response.text
    assert base64.b64encode(private_raw).decode() not in response.text
    assert private_raw.hex() not in response.text
    # A signature made with the server's key checks out against the served public key.
    signature = signing.sign_manifest(SAMPLE, signing.load_or_create_key(store))
    served = Ed25519PublicKey.from_public_bytes(base64.b64decode(response.json()["public_key"]))
    assert signing.verify_manifest(SAMPLE, signature, served) is True
