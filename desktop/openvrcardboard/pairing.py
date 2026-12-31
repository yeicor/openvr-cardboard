"""Phone pairing cryptography, trusted-peer storage and token validation.

Pairing uses a short confirmation code that must match on the phone and the
desktop.  The desktop encrypts its random bearer token with a key derived from
that code (PBKDF2-HMAC-SHA256) and proves knowledge of the key with HMACs.  A
six-digit code is not a substitute for TLS against a determined offline
attacker, but it stops casual LAN snooping and makes both users explicitly
confirm the same pairing attempt.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import socket
import threading
import time
from pathlib import Path
from typing import Iterable, Optional

from .fsutil import atomic_write_text
from .protocol import auth_tag

PAIR_PROTOCOL = 2
PAIR_ITERATIONS = 120_000
MAX_ID_LENGTH = 128
MAX_TOKEN_LENGTH = 256
# A 256-character token can occupy four UTF-8 bytes per character, and each
# byte is two hex digits. Reject oversized ciphertext before decoding or
# deriving the pairing key.
MAX_CIPHER_HEX_LENGTH = MAX_TOKEN_LENGTH * 4 * 2


def _mac(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def pairing_key(code: str, nonce: str) -> bytes:
    """Derive the one-time pairing key from the displayed code and nonce."""
    return hashlib.pbkdf2_hmac(
        "sha256",
        str(code).encode("utf-8"),
        bytes.fromhex(str(nonce)),
        PAIR_ITERATIONS,
        dklen=32,
    )


def _keystream(key: bytes, nonce: str, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        out.extend(_mac(key, f"ovrc-token|{nonce}|{counter}"))
        counter += 1
    return bytes(out[:length])


def response_proof(
    key: bytes,
    phone_id: str,
    desktop_id: str,
    nonce: str,
    nonce2: str,
    cipher_hex: str,
) -> str:
    return _mac(
        key,
        f"ovrc-pair-response|{phone_id}|{desktop_id}|{nonce}|{nonce2}|{cipher_hex}",
    ).hex()


def confirm_proof(
    key: bytes,
    phone_id: str,
    desktop_id: str,
    nonce: str,
    nonce2: str,
) -> str:
    return _mac(
        key,
        f"ovrc-pair-confirm|{phone_id}|{desktop_id}|{nonce}|{nonce2}",
    ).hex()


def auth_proof(token: str, phone_id: str, desktop_id: str, nonce: str) -> str:
    return _mac(
        str(token).encode("utf-8"),
        f"ovrc-auth|{phone_id}|{desktop_id}|{nonce}",
    ).hex()


def seal_token_with_key(
    key: bytes,
    token: str,
    nonce: str,
    nonce2: str,
    phone_id: str,
    desktop_id: str,
) -> tuple[str, str]:
    """Encrypt ``token`` using an already-derived pairing key."""
    raw = token.encode("utf-8")
    stream = _keystream(key, nonce2, len(raw))
    cipher_hex = bytes(a ^ b for a, b in zip(raw, stream)).hex()
    proof = response_proof(key, phone_id, desktop_id, nonce, nonce2, cipher_hex)
    return cipher_hex, proof


def seal_token(
    token: str,
    code: str,
    nonce: str,
    nonce2: str,
    phone_id: str,
    desktop_id: str,
) -> tuple[str, str]:
    """Encrypt ``token`` for the phone and return ``(cipher_hex, proof)``."""
    key = pairing_key(code, nonce)
    return seal_token_with_key(key, token, nonce, nonce2, phone_id, desktop_id)


def unseal_token(
    cipher_hex: str,
    proof: str,
    code: str,
    nonce: str,
    nonce2: str,
    phone_id: str,
    desktop_id: str,
) -> Optional[str]:
    """Verify and decrypt a pairing response; return None when invalid."""
    if (
        not isinstance(cipher_hex, str)
        or not 1 <= len(cipher_hex) <= MAX_CIPHER_HEX_LENGTH
        or len(cipher_hex) % 2
    ):
        return None
    try:
        cipher = bytes.fromhex(cipher_hex)
    except ValueError:
        return None
    # bytes.fromhex() tolerates ASCII whitespace; reject it explicitly so the
    # desktop and phone accept exactly the same ciphertext encoding.
    if len(cipher) * 2 != len(cipher_hex):
        return None
    try:
        key = pairing_key(code, nonce)
        expected = response_proof(
            key, phone_id, desktop_id, nonce, nonce2, cipher_hex
        )
        if not hmac.compare_digest(expected, str(proof)):
            return None
        stream = _keystream(key, nonce2, len(cipher))
        raw = bytes(a ^ b for a, b in zip(cipher, stream))
        token = raw.decode("utf-8")
    except (ValueError, TypeError, UnicodeDecodeError):
        return None
    if not token or len(token) > MAX_TOKEN_LENGTH:
        return None
    return token


def valid_hex(value: object, min_length: int, max_length: int) -> bool:
    if not isinstance(value, str):
        return False
    text = value
    if not min_length <= len(text) <= max_length or len(text) % 2:
        return False
    try:
        decoded = bytes.fromhex(text)
    except ValueError:
        return False
    # bytes.fromhex() tolerates ASCII whitespace; reject embedded or surrounding
    # whitespace so the validated length matches the decoded bytes exactly,
    # matching Android PairingProtocol.fromHex().
    return len(decoded) * 2 == len(text)


def desktop_name() -> str:
    """Human-readable name shown on the phone during discovery/pairing."""
    configured = os.environ.get("OVRC_DESKTOP_NAME", "").strip()
    if configured:
        return configured[:MAX_ID_LENGTH]
    try:
        hostname = socket.gethostname().strip()
    except OSError:
        hostname = ""
    return (hostname or "OpenVR Cardboard desktop")[:MAX_ID_LENGTH]


class TokenRegistry:
    """Set of bearer tokens accepted by the live phone services."""

    def __init__(self, tokens: Optional[Iterable[str]] = None):
        self._lock = threading.RLock()
        self._tokens: tuple[str, ...] = ()
        self._encoded_tokens: tuple[bytes, ...] = ()
        self._tags: tuple[bytes, ...] = ()
        if tokens:
            self.update(tokens)

    def update(self, tokens: Iterable[str]) -> None:
        cleaned = sorted(
            {
                str(token)
                for token in tokens
                if isinstance(token, str) and token and len(token) <= MAX_TOKEN_LENGTH
            }
        )
        with self._lock:
            self._tokens = tuple(cleaned)
            self._encoded_tokens = tuple(token.encode("utf-8") for token in cleaned)
            self._tags = tuple(auth_tag(token) for token in cleaned)

    @property
    def required(self) -> bool:
        with self._lock:
            return bool(self._tokens)

    def tokens(self) -> tuple[str, ...]:
        with self._lock:
            return self._tokens

    def verify_auth_tag(self, supplied: bytes) -> bool:
        # ``update`` replaces these immutable tuples atomically, so readers can
        # snapshot one without taking the lock on every 240 Hz packet.
        tags = self._tags
        if not tags:
            return True
        if not isinstance(supplied, (bytes, bytearray)):
            return False
        supplied_bytes = bytes(supplied)
        return any(hmac.compare_digest(supplied_bytes, tag) for tag in tags)

    def verify_token(self, supplied: str) -> bool:
        tokens = self._encoded_tokens
        if not tokens:
            return True
        candidate = str(supplied or "").encode("utf-8")
        return any(hmac.compare_digest(candidate, token) for token in tokens)


class PairingStore:
    """Trusted phone peers persisted next to the desktop configuration."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self.desktop_id = secrets.token_hex(16)
        self.desktop_name = desktop_name()
        self._peers: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        desktop_id = data.get("desktop_id")
        if isinstance(desktop_id, str) and 8 <= len(desktop_id) <= 128:
            self.desktop_id = desktop_id
        name = data.get("desktop_name")
        if isinstance(name, str) and name.strip():
            self.desktop_name = name.strip()[:MAX_ID_LENGTH]
        peers = data.get("peers")
        if not isinstance(peers, dict):
            return
        for phone_id, entry in peers.items():
            if not isinstance(phone_id, str) or not 1 <= len(phone_id) <= MAX_ID_LENGTH:
                continue
            if not isinstance(entry, dict):
                continue
            token = entry.get("token")
            if not isinstance(token, str) or not 1 <= len(token) <= MAX_TOKEN_LENGTH:
                continue
            name = entry.get("name")
            paired_at = entry.get("paired_at")
            try:
                timestamp = (
                    float(paired_at)
                    if isinstance(paired_at, (int, float))
                    and not isinstance(paired_at, bool)
                    else time.time()
                )
            except (OverflowError, TypeError, ValueError):
                timestamp = time.time()
            if not math.isfinite(timestamp):
                timestamp = time.time()
            self._peers[phone_id] = {
                "token": token,
                "name": str(name or "Phone")[:MAX_ID_LENGTH],
                "paired_at": timestamp,
            }

    def _save_locked(self) -> None:
        if self.path is None:
            return
        payload = {
            "version": 1,
            "desktop_id": self.desktop_id,
            "desktop_name": self.desktop_name,
            "peers": self._peers,
        }
        try:
            atomic_write_text(
                self.path,
                json.dumps(payload, indent=2, sort_keys=True),
                mode=0o600,
            )
        except OSError:
            pass

    def peer(self, phone_id: str) -> Optional[dict]:
        with self._lock:
            entry = self._peers.get(str(phone_id))
            return dict(entry) if entry is not None else None

    def is_paired(self, phone_id: str) -> bool:
        with self._lock:
            return str(phone_id) in self._peers

    def peers(self) -> dict[str, dict]:
        with self._lock:
            return {key: dict(value) for key, value in self._peers.items()}

    def count(self) -> int:
        with self._lock:
            return len(self._peers)

    def all_tokens(self) -> list[str]:
        with self._lock:
            return [str(entry["token"]) for entry in self._peers.values()]

    def add_peer(self, phone_id: str, name: str, token: str) -> None:
        if not 1 <= len(phone_id) <= MAX_ID_LENGTH:
            raise ValueError("invalid phone id")
        if not 1 <= len(token) <= MAX_TOKEN_LENGTH:
            raise ValueError("invalid pairing token")
        with self._lock:
            self._peers[phone_id] = {
                "token": token,
                "name": str(name or "Phone")[:MAX_ID_LENGTH],
                "paired_at": time.time(),
            }
            self._save_locked()

    def remove_peer(self, phone_id: str) -> bool:
        with self._lock:
            existed = self._peers.pop(str(phone_id), None) is not None
            if existed:
                self._save_locked()
            return existed

    def clear_peers(self) -> int:
        with self._lock:
            removed = len(self._peers)
            if removed:
                self._peers.clear()
                self._save_locked()
            return removed
