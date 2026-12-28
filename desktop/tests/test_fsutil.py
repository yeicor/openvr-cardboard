"""Atomic text persistence helper tests."""

from __future__ import annotations

import os

import pytest

from openvrcardboard import fsutil


def test_atomic_write_text_creates_parents_and_replaces_content(tmp_path):
    target = tmp_path / "nested" / "state.json"
    result = fsutil.atomic_write_text(target, "first\n")
    assert result == target
    assert target.read_text(encoding="utf-8") == "first\n"
    fsutil.atomic_write_text(target, "second\n")
    assert target.read_text(encoding="utf-8") == "second\n"
    assert list(target.parent.iterdir()) == [target]


def test_atomic_write_text_applies_and_preserves_permissions(tmp_path):
    explicit = tmp_path / "private.json"
    fsutil.atomic_write_text(explicit, "{}", mode=0o600)
    assert explicit.read_text(encoding="utf-8") == "{}"
    existing = tmp_path / "existing.json"
    existing.write_text("old", encoding="utf-8")
    if os.name != "nt":
        assert explicit.stat().st_mode & 0o777 == 0o600
        existing.chmod(0o640)
    fsutil.atomic_write_text(existing, "new")
    assert existing.read_text(encoding="utf-8") == "new"
    if os.name != "nt":
        assert existing.stat().st_mode & 0o777 == 0o640


def test_atomic_write_text_cleans_temp_when_replace_fails(tmp_path, monkeypatch):
    target = tmp_path / "state.json"
    target.write_text("old", encoding="utf-8")

    def fail_replace(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr(fsutil.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        fsutil.atomic_write_text(target, "new")
    assert target.read_text(encoding="utf-8") == "old"
    assert list(tmp_path.glob(".*.tmp")) == []


def test_atomic_write_text_cleans_temp_when_write_fails(tmp_path):
    target = tmp_path / "state.json"
    with pytest.raises(UnicodeEncodeError):
        fsutil.atomic_write_text(target, "\ud800")
    assert not target.exists()
    assert list(tmp_path.glob(".*.tmp")) == []
