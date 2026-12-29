"""Read an exported file back and compare it with the motion document.

verify() is what an export goes through before anyone receives it, and what the
tests use. See maths.py for why nothing here shares code with the exporters.
"""

import logging
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from clip2rig.interchange.readback import bvh, expected, glb, moho, report, scripts, spine, tables
from clip2rig.interchange.readback.report import ReadbackError, Report

log = logging.getLogger(__name__)

# format key -> (reader, whether the format can hold the camera)
READERS = {"json": (tables.motion_json, True), "moho": (moho.read, True), "gltf": (glb.read, True),
           "blender": (scripts.blender, True), "bvh": (bvh.read, False), "spine": (spine.read, False),
           "aftereffects": (scripts.aftereffects, True), "csv": (tables.table, True)}

# The downloads of the camera tab (clip2rig/camera/export).
CAMERA_READERS = {"json": tables.camera_json, "moho": moho.read, "gltf": glb.read, "blender": scripts.blender,
                  "aftereffects": scripts.aftereffects, "csv": tables.table, "nuke": tables.nuke}

__all__ = ["CAMERA_READERS", "READERS", "ReadbackError", "Report", "checked_cameras", "verify",
           "verify_camera", "write_checked"]


def _judged(readers, key, make_promise, path):
    started = time.perf_counter()
    if key not in readers:
        raise ReadbackError(f"there is no read-back for format {key} yet")
    reader, holds_camera = readers[key]
    try:
        promise = make_promise()
        found = report.judge(key, promise, reader(path, promise), holds_camera)
    except ReadbackError:
        raise
    except Exception as error:     # a file the reader cannot even parse must not pass
        raise ReadbackError(f"could not read the file back ({type(error).__name__}: {error})") from error
    return replace(found, seconds=time.perf_counter() - started)


def verify(doc, key, path):
    """The Report of the file at path, or ReadbackError naming what is wrong with it."""
    return _judged(READERS, key, lambda: expected.promise(doc), path)


def verify_camera(camera, key, path, shot=None):
    """The same for a download of camera.json."""
    readers = {name: (reader, True) for name, reader in CAMERA_READERS.items()}
    return _judged(readers, key, lambda: expected.camera_promise(camera, shot), path)


def write_checked(output, label, write, check):
    """(path, Report) of write(path) -> path, made aside and checked: only a file
    that passes gets the asked name, and an earlier one is left alone otherwise."""
    output = Path(output)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=output.parent) as aside:
        made = Path(write(Path(aside) / output.name))
        try:
            found = check(made)
        except ReadbackError as error:
            log.error("Export %s failed its read-back: %s", label, error)
            raise ReadbackError(f"Export failed: reading the {label} file back shows it is wrong ({error}).") from error
        log.info("%s %s", label, found.text())
        return made.replace(output.parent / made.name), found


def checked_cameras(formats):
    """The camera exporters' registry, every export of it read back."""
    def checked(key, item):
        def export(doc, output, shot=None, **options):
            return write_checked(output, item["label"], lambda path: item["export"](doc, path, shot, **options),
                                 lambda path: verify_camera(doc, key, path, shot))[0]
        return {**item, "export": export}
    return {key: checked(key, item) for key, item in formats.items()}
