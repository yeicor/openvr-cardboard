"""Path limits for Monado's Unix-domain IPC socket.

Monado places its service socket at ``$XDG_RUNTIME_DIR/monado_comp_ipc``. On
Linux the path must fit in ``sockaddr_un.sun_path``, which is 108 bytes
including the terminating NUL. A deep checkout or home directory otherwise
makes ``monado-service`` exit during startup with ``Total IPC path too long``.
Both launchers use :func:`monado_socket_fits` to detect that case and fall back
to a short temporary runtime directory.
"""

from __future__ import annotations

import os
from pathlib import Path

MONADO_SOCKET_FILENAME = "monado_comp_ipc"

# sizeof(sockaddr_un.sun_path) on Linux: 108 including the trailing NUL.
UNIX_SOCKET_PATH_LIMIT = 108


def monado_socket_fits(runtime_dir: str | Path) -> bool:
    """Return whether Monado's IPC socket fits in ``sockaddr_un.sun_path``.

    Monado uses named pipes on Windows, where the limit does not apply.
    """
    if os.name == "nt":
        return True
    socket_path = Path(runtime_dir) / MONADO_SOCKET_FILENAME
    return len(os.fsencode(str(socket_path))) < UNIX_SOCKET_PATH_LIMIT


def runtime_directory_from_proc_unix(text: str) -> Path | None:
    """Parse ``/proc/net/unix`` content for a bound Monado IPC socket."""
    suffix = os.sep + MONADO_SOCKET_FILENAME
    for line in reversed(str(text or "").splitlines()[1:]):
        # The path is the final field and may itself contain spaces.  Split
        # only the fixed numeric columns so the directory stays intact.
        fields = line.split(maxsplit=7)
        if len(fields) < 8:
            continue
        path = fields[7]
        if not path.endswith(suffix):
            continue
        return Path(path[: -len(suffix)])
    return None


def discover_monado_runtime_directory() -> Path | None:
    """Find the runtime directory of an already running Monado service.

    A service may have fallen back to a short temporary directory because the
    desktop session's ``XDG_RUNTIME_DIR`` was too long for a Unix socket.
    Clients launched from a separate process still need to inherit that exact
    directory. Linux exposes the bound socket path in ``/proc/net/unix``; using
    it avoids guessing and works for services started by another launcher.
    """
    if os.name == "nt":
        return None
    try:
        text = Path("/proc/net/unix").read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        return None
    directory = runtime_directory_from_proc_unix(text)
    if directory is None:
        return None
    try:
        return directory if directory.is_dir() else None
    except OSError:
        return None
