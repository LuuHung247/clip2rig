"""Stored files are replaced whole, never written in place: a process that stops
half way leaves the old file, not a damaged one."""

import os
import tempfile
from pathlib import Path

from clip2rig import reading


def write_bytes(path, data):
    path = Path(path)
    reading.retried(lambda: _replace(path, data), path)


def _replace(path, data):
    handle, staged = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as out:
            os.fchmod(handle, 0o644)        # mkstemp's 0600 would hide it from the host user
            out.write(data)
            out.flush()
            os.fsync(handle)        # else a power cut may leave the new name on an empty file
        os.replace(staged, path)
    finally:
        Path(staged).unlink(missing_ok=True)


def write_text(path, text):
    write_bytes(path, text.encode("utf-8"))
