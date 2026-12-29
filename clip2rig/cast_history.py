"""The answers given to "who is who", newest last, so that the last one can be
undone from any page, after a reload too."""

from __future__ import annotations

import json

from clip2rig import atomic, reading

KEPT = 100


def _path(folder):
    return folder / "answers.json"


def read(folder):
    return reading.answers(_path(folder), [])


def write(folder, entries):
    folder.mkdir(parents=True, exist_ok=True)
    atomic.write_text(_path(folder), json.dumps(entries[-KEPT:], ensure_ascii=False))


def add(folder, entry):
    write(folder, [*read(folder), entry])


def drop(folder, entry):
    """Without the entry, marked settled since it was read or not."""
    def said(one):
        return {key: value for key, value in one.items() if key != "settled"}
    write(folder, [kept for kept in read(folder) if said(kept) != said(entry)])


def last(folder, jobs):
    """The newest answer about one of these jobs, or None."""
    return next((entry for entry in reversed(read(folder)) if entry["job"] in jobs), None)
