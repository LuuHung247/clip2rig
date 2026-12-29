"""What a quality store (clip2rig/interchange/quality.py) throws away.

made.json of a folder names its group: scope, members and export options. A
finished film or report leaves each group (its member list aside) that one and
the one before. Folders
without a readable mark are never touched, and only files the app makes are
removed, by unlinking: they may be hard links. A folder being worked in is held
(hold): a lock that a child process inherits (held), also past its server.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import threading
from contextlib import contextmanager, suppress
from pathlib import Path

from clip2rig import atomic

MARK = "made.json"
DOCUMENT = re.compile(r"[0-9a-f]{64}")
# What tells that there is a film, or a report, and all the names of each.
FINISHED = {"film": "film.mp4", "qa": "qa/report.json"}
FILES = {"film": re.compile(r"film\.mp4(\.version)?|drawn\.json"),
         "qa": re.compile(r"report\.(json|md)|(sheet|strip)_\d{2,3}\.jpg")}
# Left by a drawing or a check that was interrupted.
LEFT_OVER = ("film.build.mp4", "qa.build*", "qa.old")

_holding = threading.local()


@contextmanager
def _locked(folder, how):
    handle = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(handle, how)
        yield handle
    finally:
        os.close(handle)


@contextmanager
def hold(folder):
    """Nothing in folder is removed while this lasts. FileNotFoundError without one."""
    with _locked(folder, fcntl.LOCK_SH) as handle:
        before = held()
        _holding.handles = (*before, handle)
        try:
            yield
        finally:
            _holding.handles = before


@contextmanager
def unused(folder):
    """For removing folder: BlockingIOError while anyone holds it."""
    with _locked(folder, fcntl.LOCK_EX | fcntl.LOCK_NB):
        yield


def held():
    """What this thread holds, for a child process to inherit (pass_fds)."""
    return getattr(_holding, "handles", ())


def groups(folder):
    """The groups a folder was prepared for; none when its mark cannot be read."""
    try:
        found = json.loads((Path(folder) / MARK).read_text(encoding="utf-8"))
        return [group for group in found if isinstance(group, dict)]
    except (OSError, ValueError, TypeError):
        return []


def mark(folder, group):
    """Add group to the mark. Two export options can give one document."""
    found = groups(folder)
    if group not in found:
        atomic.write_text(Path(folder) / MARK, json.dumps([*found, group]))


def sweep(done, group, kind, listed=None, current=None):
    """A film or a report (kind) of group was finished in the folder done.

    listed: the member ids the scene of this store has now. A run of that list
    retires, by the same rule, the groups of earlier lists with its options; one
    of an earlier list takes nothing of them. current: the name of the folder of
    the data as it is; nothing of it is taken, however old its files are."""
    done = Path(done)
    marked = {path: found for path in done.parent.iterdir()
              if DOCUMENT.fullmatch(path.name) and path.is_dir() and not path.is_symlink()
              and (found := groups(path))}
    def ours(one):
        return one == group or group.get("members") == listed is not None and _options(one) == _options(group)

    family = {path for path, found in marked.items() if any(map(ours, found))}
    before = next(iter(_newest(family - {done}, kind)), None)
    other = "qa" if kind == "film" else "film"
    asked = set(_newest(family, other)[:2])        # what a page can still ask for of the other kind
    for folder, found in marked.items():
        # One that somebody works in, or that has gone meanwhile, does not stop the others.
        with suppress(BlockingIOError, FileNotFoundError), _locked(folder, fcntl.LOCK_EX | fcntl.LOCK_NB):
            for left in [path for name in LEFT_OVER for path in folder.glob(name)]:
                shutil.rmtree(left) if left.is_dir() else left.unlink(missing_ok=True)
            if folder in (done, before) or folder.name == current or folder not in family:
                continue
            others = [one for one in found if not ours(one)]
            if others:      # another group still counts on it: only this one lets go
                if folder not in asked:
                    atomic.write_text(folder / MARK, json.dumps(others))
                continue
            for path in (folder / "qa" if kind == "qa" else folder).glob("*"):
                if FILES[kind].fullmatch(path.name):
                    path.unlink(missing_ok=True)
            if not any((folder / name).is_file() for name in FINISHED.values()):
                for name in ("motion.json", MARK):
                    (folder / name).unlink(missing_ok=True)
            for empty in (folder / "qa", folder):
                if empty.is_dir() and not any(empty.iterdir()):
                    empty.rmdir()


def _options(group):
    """A group without its member list."""
    return group.get("smooth"), group.get("bones")


def _newest(folders, kind):
    """Those that hold a finished film or report (kind), newest first."""
    ages = {folder: _age(folder / FINISHED[kind]) for folder in folders}
    return sorted((folder for folder, age in ages.items() if age is not None), key=ages.get, reverse=True)


def _age(path):
    """When the file was written; None when there is none."""
    try:
        return path.stat().st_mtime
    except OSError:
        return None
