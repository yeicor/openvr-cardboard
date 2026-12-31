"""Pairing crypto, trusted-peer storage and bearer token registry tests."""

import json
import os

import pytest

from openvrcardboard.pairing import (
    MAX_CIPHER_HEX_LENGTH,
    PairingStore,
    TokenRegistry,
    auth_proof,
    confirm_proof,
    desktop_name,
    pairing_key,
    seal_token,
    unseal_token,
    valid_hex,
)
from openvrcardboard.protocol import auth_tag

CODE = "123456"
NONCE = "00112233445566778899aabbccddeeff"
NONCE2 = "ffeeddccbbaa99887766554433221100"
PHONE_ID = "phone-1234"
DESKTOP_ID = "desktop-abcd"
TOKEN = "secret-token-value"


def test_pairing_vectors_match_android_implementation():
    key = pairing_key(CODE, NONCE)
    assert key.hex() == (
        "99b17387ba3d03187c4246371f9763757d6d27c0587d564fcbe5a5e326a94ac5"
    )
    cipher, proof = seal_token(
        TOKEN, CODE, NONCE, NONCE2, PHONE_ID, DESKTOP_ID
    )
    assert cipher == "5a96d0f125f91eef8fca45318890450fa541"
    assert proof == (
        "00986bc712877dff25ae7f094d6a2836"
        "895a3dd3671fd295fd61fd1bebc338a7"
    )
    assert confirm_proof(key, PHONE_ID, DESKTOP_ID, NONCE, NONCE2) == (
        "3898087c3b32f3eabc33898a656c00f3"
        "0417aacf3e3bc0b0dc24b63fc270a501"
    )
    assert auth_proof(TOKEN, PHONE_ID, DESKTOP_ID, NONCE) == (
        "9f132f62bfcbf48b368373d9afbe9120"
        "5dbe604e3e67da0007009bee0e5aba21"
    )
    assert (
        unseal_token(
            cipher, proof, CODE, NONCE, NONCE2, PHONE_ID, DESKTOP_ID
        )
        == TOKEN
    )


@pytest.mark.parametrize(
    "cipher, proof, code, nonce2, phone_id, desktop_id",
    [
        (None, None, "000000", NONCE2, PHONE_ID, DESKTOP_ID),
        (None, None, CODE, NONCE2, "other-phone", DESKTOP_ID),
        (None, None, CODE, NONCE2, PHONE_ID, "other-desktop"),
        (None, None, CODE, "00" * 16, PHONE_ID, DESKTOP_ID),
        (None, "bad", CODE, NONCE2, PHONE_ID, DESKTOP_ID),
        ("zz", None, CODE, NONCE2, PHONE_ID, DESKTOP_ID),
    ],
)
def test_unseal_rejects_tampered_responses(
    cipher, proof, code, nonce2, phone_id, desktop_id
):
    expected_cipher, expected_proof = seal_token(
        TOKEN, CODE, NONCE, NONCE2, PHONE_ID, DESKTOP_ID
    )
    assert (
        unseal_token(
            expected_cipher if cipher is None else cipher,
            expected_proof if proof is None else proof,
            code,
            NONCE,
            nonce2,
            phone_id,
            desktop_id,
        )
        is None
    )


def test_valid_hex_checks_shape_and_content():
    assert valid_hex("00ff", 2, 8)
    assert not valid_hex("0", 1, 8)
    assert not valid_hex("zz", 1, 8)
    assert not valid_hex(None, 1, 8)
    assert not valid_hex("00", 3, 8)
    assert not valid_hex("00" * 9, 2, 16)
    # Embedded ASCII whitespace must not pass as extra hex digits.
    assert not valid_hex("00 " * 10 + "00" * 5, 16, 64)
    assert not valid_hex("00\t11", 2, 8)
    assert not valid_hex("00\n11", 2, 8)
    # Surrounding whitespace is rejected too, matching Android fromHex().
    assert not valid_hex(" 00ff", 2, 8)
    assert not valid_hex("00ff ", 2, 8)
    assert not valid_hex("\t00ff\n", 2, 8)


def test_token_registry_updates_and_verifies_tokens():
    registry = TokenRegistry()
    assert not registry.required
    assert registry.verify_token("anything")
    assert registry.verify_auth_tag(b"")
    assert registry.verify_auth_tag(b"anything")

    registry.update(["", "first-token", "paired-token", "paired-token"])
    assert registry.required
    assert registry.tokens() == ("first-token", "paired-token")
    assert registry.verify_token("first-token")
    assert registry.verify_token("paired-token")
    assert not registry.verify_token("wrong")
    assert registry.verify_auth_tag(auth_tag("first-token"))
    assert registry.verify_auth_tag(auth_tag("paired-token"))
    assert not registry.verify_auth_tag(auth_tag("wrong"))
    assert not registry.verify_auth_tag(b"")

    registry.update(["paired-token"])
    assert registry.tokens() == ("paired-token",)
    assert not registry.verify_token("first-token")
    assert registry.verify_auth_tag(auth_tag("paired-token"))

    registry.update([])
    assert not registry.required
    assert registry.verify_token("anything")


def test_pairing_store_persists_peers_and_identity(tmp_path):
    path = tmp_path / "phone_peers.json"
    store = PairingStore(path)
    assert len(store.desktop_id) == 32
    assert store.desktop_name
    assert store.count() == 0
    store.desktop_name = "Test Desk"
    store.add_peer(PHONE_ID, "Pixel", TOKEN)
    assert store.is_paired(PHONE_ID)
    assert store.peer(PHONE_ID)["name"] == "Pixel"
    assert store.peer(PHONE_ID)["token"] == TOKEN
    assert store.all_tokens() == [TOKEN]
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600
    assert not list(tmp_path.glob(".*.tmp"))

    reloaded = PairingStore(path)
    assert reloaded.desktop_id == store.desktop_id
    assert reloaded.desktop_name == "Test Desk"
    assert reloaded.is_paired(PHONE_ID)
    assert reloaded.peer(PHONE_ID)["token"] == TOKEN
    assert reloaded.count() == 1

    assert reloaded.remove_peer(PHONE_ID)
    assert not reloaded.remove_peer(PHONE_ID)
    assert reloaded.count() == 0

    reloaded.add_peer("phone-2", "Phone 2", "token-2")
    assert reloaded.clear_peers() == 1
    assert PairingStore(path).count() == 0


def test_pairing_store_ignores_corrupt_files(tmp_path):
    path = tmp_path / "phone_peers.json"
    path.write_text("{not json", encoding="utf-8")
    store = PairingStore(path)
    assert store.count() == 0
    assert len(store.desktop_id) == 32

    path.write_text(
        json.dumps(
            {
                "desktop_id": "gooddesktopid",
                "desktop_name": "Desk",
                "peers": {
                    "valid-phone": {"name": "Pixel", "token": "abc"},
                    "empty-token": {"name": "No", "token": ""},
                    "bad-entry": "nope",
                },
            }
        ),
        encoding="utf-8",
    )
    store = PairingStore(path)
    assert store.desktop_id == "gooddesktopid"
    assert store.desktop_name == "Desk"
    assert store.peers() == {
        "valid-phone": {
            "name": "Pixel",
            "token": "abc",
            "paired_at": store.peer("valid-phone")["paired_at"],
        }
    }


def test_pairing_store_tolerates_unrepresentable_paired_at(tmp_path):
    path = tmp_path / "phone_peers.json"
    path.write_text(
        json.dumps(
            {
                "desktop_id": "gooddesktopid",
                "desktop_name": "Desk",
                "peers": {
                    "phone-huge": {"name": "Huge", "token": "a", "paired_at": 10**400},
                    "phone-inf": {"name": "Inf", "token": "b", "paired_at": float("inf")},
                    "phone-ok": {"name": "Ok", "token": "c", "paired_at": 123.5},
                },
            }
        ),
        encoding="utf-8",
    )
    store = PairingStore(path)
    assert store.count() == 3
    assert store.peer("phone-ok")["paired_at"] == 123.5
    for phone_id in ("phone-huge", "phone-inf"):
        paired_at = store.peer(phone_id)["paired_at"]
        assert 0.0 < paired_at < float("inf")


def test_pairing_store_validates_peer_inputs(tmp_path):
    store = PairingStore(tmp_path / "peers.json")
    with pytest.raises(ValueError):
        store.add_peer("", "Pixel", "token")
    with pytest.raises(ValueError):
        store.add_peer("phone", "Pixel", "")
    with pytest.raises(ValueError):
        store.add_peer("phone", "Pixel", "x" * 257)


def test_desktop_name_honours_environment(monkeypatch):
    monkeypatch.setenv("OVRC_DESKTOP_NAME", "My Workstation")
    assert desktop_name() == "My Workstation"
    monkeypatch.setenv("OVRC_DESKTOP_NAME", "  ")
    assert desktop_name()


@pytest.mark.parametrize(
    "cipher",
    [
        "",
        "0",
        "zz",
        "00 " * 22,
        "00" * (MAX_CIPHER_HEX_LENGTH // 2 + 1),
    ],
)
def test_unseal_rejects_malformed_cipher_hex_before_key_derivation(
    monkeypatch, cipher
):
    def fail(*_args, **_kwargs):
        raise AssertionError("pairing key should not be derived")

    monkeypatch.setattr("openvrcardboard.pairing.pairing_key", fail)
    assert (
        unseal_token(
            cipher,
            "00" * 32,
            CODE,
            NONCE,
            NONCE2,
            PHONE_ID,
            DESKTOP_ID,
        )
        is None
    )
