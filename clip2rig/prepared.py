"""One preparation per content.

A scene of five people uploads one video five times. The preview made for the
first job serves the others as a hard link. A preview is named by everything
that changes its bytes: the upload, the ffmpeg call, the ffmpeg build, the
NVIDIA driver when its encoder is used, and PREPARE_VERSION.

There is no store beside the jobs: each job notes the name of its own preview,
so deleting a job deletes its share and nothing else.
"""

from functools import lru_cache
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
from threading import Lock
import time

from clip2rig import pipeline

# Bump when a preview changes without the ffmpeg arguments changing.
PREPARE_VERSION = 4
# Beside preview.mp4: {key, size, mtime_ns} of the preview as it was made.
MARK = "prepared.json"
DRIVER = Path("/proc/driver/nvidia/version")
# A staged preview this old belongs to an encode that was killed.
ABANDONED = 6 * 3600

log = logging.getLogger(__name__)
_guard = Lock()
_locks = {}


@lru_cache(maxsize=1)
def ffmpeg_build():
    return subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True, text=True).stdout


def preparation_key(source, digest, film=False):
    """`digest` is the SHA-256 (bytes) of the upload at `source`."""
    _video, audio, fps = pipeline.inspect_video(source)
    command = pipeline.encode_command("IN", "OUT", audio, pipeline.standard_rate(fps))
    driver = ""
    if pipeline.hardware_encoder() and DRIVER.is_file():
        driver = DRIVER.read_text(encoding="utf-8").splitlines()[0]
    recipe = [PREPARE_VERSION, digest.hex(), command, ffmpeg_build(), driver, *(["film"] if film else [])]
    return hashlib.sha256(json.dumps(recipe).encode()).hexdigest()


def _mark(preview, key):
    found = preview.stat()
    return {"key": key, "size": found.st_size, "mtime_ns": found.st_mtime_ns}


def _donors(jobs, key):
    """Previews other jobs made under this key and have not changed since."""
    for mark in Path(jobs).glob(f"*/{MARK}"):
        preview = mark.with_name("preview.mp4")
        try:
            wanted = json.loads(mark.read_text(encoding="utf-8"))
            if wanted == _mark(preview, key):
                yield preview, wanted
        except (OSError, ValueError):
            continue    # deleted while we look, or unreadable


def _share(donor, wanted, output):
    """Put the donor's preview at `output`: a hard link, or a copy where the
    filesystem has none. False when the donor is gone or no longer the same."""
    staged = pipeline.staging(output)
    try:
        try:
            os.link(donor, staged)
        except FileNotFoundError:
            return False
        except OSError:    # no hard links here, or too many to one file
            shutil.copy2(donor, staged)
        if _mark(staged, wanted["key"]) != wanted:
            return False
        os.replace(staged, output)
        return True
    except OSError:
        log.warning("Could not reuse %s", donor, exc_info=True)
        return False
    finally:
        staged.unlink(missing_ok=True)


def _clear_abandoned(jobs):
    for staged in Path(jobs).glob("*/.preview-*.mp4"):
        try:
            if time.time() - staged.stat().st_mtime > ABANDONED:
                staged.unlink()
        except OSError:
            continue


def _note(output, key):
    """Offer this preview to later jobs. It only saves them time, so a failure
    to write the mark does not fail the job."""
    staged = pipeline.staging(output.with_name(MARK))
    try:
        staged.write_text(json.dumps(_mark(output, key)), encoding="utf-8")
        os.replace(staged, output.with_name(MARK))
    except OSError:
        log.warning("Could not note the preview of %s", output.parent, exc_info=True)
    finally:
        staged.unlink(missing_ok=True)


def prepare_shared(source, digest, output, jobs, progress=lambda _ratio: None, film=False):
    """`prepare_video`, once per content among the job folders in `jobs`.
    Returns (metadata, whether another job's preview was used).

    Callers with the same content wait for the one that encodes; if it fails or
    its job is deleted there is nothing to share and the next one encodes."""
    output = Path(output)
    key = preparation_key(source, digest, film)
    _clear_abandoned(jobs)
    with _guard:
        one = _locks.setdefault(key, Lock())
    with one:
        reused = any(_share(donor, wanted, output) for donor, wanted in _donors(jobs, key))
        metadata = pipeline.video_info(output) if reused else pipeline.prepare_video(source, output, progress, **({"film": True} if film else {}))
        _note(output, key)
    return metadata, reused
