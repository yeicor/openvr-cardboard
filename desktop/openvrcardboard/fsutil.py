"""Atomic file-writing helpers shared by desktop persistence code."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    mode: int | None = None,
) -> Path:
    """Atomically replace *path* with *text* using a unique sibling temp file.

    Staging in a per-write temporary file keeps concurrent writers from
    truncating or unlinking each other's in-progress data.  A failed write or
    replace removes the temporary file and leaves any previous destination
    untouched.  When *mode* is omitted an existing destination keeps its
    permission bits; newly created files stay private to the current user.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if mode is None:
        try:
            mode = target.stat().st_mode & 0o777
        except OSError:
            mode = None
    fd, partial_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    partial = Path(partial_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            fd = -1
            handle.write(text)
        if mode is not None:
            try:
                os.chmod(partial, mode)
            except OSError:
                pass
        os.replace(partial, target)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target
