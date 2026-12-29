"""Put the camera move of a shot into an existing Moho project.

Only the four camera channels change, and only from the given frame for the
length of the move: layers, artwork, bones and the camera keys before and after
stay as they are. The move starts from the camera the project already has there.
"""

import json
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, is_zipfile

import numpy as np

from demo.export_moho import PROJECT_ENTRY
from clip2rig.camera import geometry, reuse
from clip2rig.camera.export import common, moho
from clip2rig.export.moho_vector import add_markers

DEFAULTS = {"camera_track": dict(zip("xyz", moho.SETUP["track"])), "camera_zoom": moho.SETUP["zoom"],
            "camera_roll": 0., "camera_pan_tilt": {"x": 0., "y": 0.}}
KINDS = {"camera_track": "Vec3", "camera_zoom": "Val", "camera_roll": "Val", "camera_pan_tilt": "Vec2"}
SMOOTH = 1
# Refused before it is unpacked or parsed. Parsed JSON can take 30 times its size in memory.
MAX_PROJECT = 64 << 20       # twice the largest project seen
MAX_UNPACKED = 512 << 20     # with the other entries: what an upload may be


class ProjectError(ValueError):
    pass


def read(path):
    """(project dict, other archive entries [(name, bytes)], project entry name or None)."""
    path = Path(path)
    try:
        if not is_zipfile(path):
            _check_size(path.stat().st_size, MAX_PROJECT)
            return _project(path.read_text(encoding="utf-8")), [], None
        with ZipFile(path) as archive:
            entries = archive.infolist()
            project = next((e for e in entries if e.filename.lower() == PROJECT_ENTRY.lower()), None)
            if project is None:
                raise ProjectError("This file is not a Moho project.")
            _check_size(project.file_size, MAX_PROJECT)
            _check_size(sum(e.file_size for e in entries), MAX_UNPACKED)
            # by entry, not by name: entries of one name would each give the last one
            others = [(e.filename, archive.read(e)) for e in entries if e.filename != project.filename]
            return _project(archive.read(project)), others, project.filename
    except (OSError, BadZipFile, UnicodeDecodeError) as error:
        raise ProjectError(f"Could not read the Moho file: {error}") from error


def _check_size(size, limit):
    if size > limit:
        raise ProjectError(f"The Moho file is too large: {size >> 20} MB unpacked, the limit is {limit >> 20} MB.")


def _project(text):
    try:
        project = json.loads(text)
    except ValueError as error:
        raise ProjectError("This Moho file has the wrong format or is too old (Moho 12 or later is needed).") from error
    if not isinstance(project, dict) or "layers" not in project or "project_data" not in project:
        raise ProjectError("This file is not a Moho project.")
    return project


def _numbers(value):
    return np.array([value[k] for k in sorted(value)] if isinstance(value, dict) else [value], float)


def sample(channel, frame):
    """The channel's value at a frame, as Moho plays its linear, smooth and step keys.
    Other key types are read as smooth."""
    when = channel["when"]
    after = int(np.searchsorted(when, frame, side="right"))
    if after == 0 or after == len(when):
        return channel["val"][max(after - 1, 0)]
    before, mode = after - 1, channel["interp"][after - 1].get("im", SMOOTH)
    if mode == moho.INTERP_STEP:
        return channel["val"][before]
    share = (frame - when[before]) / (when[after] - when[before])
    share = share if mode == moho.INTERP_LINEAR else share * share * (3 - 2 * share)
    a, b = channel["val"][before], channel["val"][after]
    mixed = _numbers(a) * (1 - share) + _numbers(b) * share
    return dict(zip(sorted(a), map(float, mixed))) if isinstance(a, dict) else float(mixed[0])


def current(animated, frame):
    """The camera of the project at a frame: (position, quaternion, fovY)."""
    values = {name: sample(animated[name], frame) if animated.get(name, {}).get("when") else default
              for name, default in DEFAULTS.items()}
    track, angles = values["camera_track"], values["camera_pan_tilt"]
    position, matrix, fov = moho.camera_of([track[k] for k in "xyz"], values["camera_zoom"], values["camera_roll"],
                                           angles["x"], angles["y"])
    return position, geometry.quat_from_matrix(matrix), fov


def merge(old, new, start, count):
    """old with its keys inside [start, start + count) replaced by new ones."""
    keep = [i for i, frame in enumerate(old["when"]) if not start <= frame < start + count]
    before = [i for i in keep if old["when"][i] < start]
    after = [i for i in keep if old["when"][i] >= start + count]
    joined = {key: [*(old[key][i] for i in before), *new[key], *(old[key][i] for i in after)]
              for key in ("when", "val", "interp")}
    return {**old, **joined}


def _replace_marks(project, start, end, spells, last):
    """Our marks of unmeasured camera frames, rewritten for the Moho frames [start, end) just keyed
    (spells: the new unmeasured [from, to) in Moho frames). Stretches outside keep theirs: their
    camera keys are still there. last: the last frame of the project as it was. Nothing else on the
    timeline changes."""
    ours = (common.UNMEASURED_FROM, common.UNMEASURED_TO)
    keys = project.get("animated_values", {}).get("timeline_markers")
    old, since, rows = [], None, []
    for row in zip(*(keys[k] for k in ("when", "val", "interp"))) if keys else ():
        when, parts = row[0], row[1].split(" · ")
        for part in parts:
            if part == common.UNMEASURED_FROM and since is None:
                since = when
            elif part == common.UNMEASURED_TO and since is not None:
                old.append((since, when))
                since = None
        rest = " · ".join(p for p in parts if p not in ours)
        if rest or not any(p in ours for p in parts):       # a key that held only our mark goes
            rows.append((when, rest, row[2]))
    if since is not None:
        old.append((since, last + 1))
    if keys:
        project["animated_values"]["timeline_markers"] = {
            **keys, **{k: [row[i] for row in rows] for i, k in enumerate(("when", "val", "interp"))}}
    kept = [(a, b) for lo, hi in old for a, b in ((lo, min(hi, start)), (max(lo, end), hi)) if a < b]
    joined = []
    for a, b in sorted([*kept, *spells]):
        if joined and a <= joined[-1][1]:
            joined[-1][1] = max(joined[-1][1], b)
        else:
            joined.append([a, b])
    add_markers(project, [(frame - 1, text) for a, b in joined
                          for frame, text in ((a, common.UNMEASURED_FROM), (b, common.UNMEASURED_TO))])


def apply(doc, shot, project, at=1, frames=None, strength=1., mirror=False):
    """A new project dict; the given one is left alone. at: Moho frame of the first pose."""
    if at < 1:
        raise ProjectError("The start frame must be 1 or more (frame 0 is the setup frame).")
    fps = float(project["project_data"]["fps"])
    move = reuse.adapt(doc, shot, frames, fps, strength, mirror)
    animated = project.get("animated_values") or {}
    positions, quats, fov = reuse.onto(move, *current(animated, at))
    keys = [common.Key(tuple(p), tuple(q), float(f)) for p, q, f in zip(positions, quats, fov)]
    clip = common.Clip(0, 0, len(keys), "full3d", "", ())
    made = moho.camera_channels(moho.channel_values(keys, [clip]), [clip], range(len(keys)))
    changed = {}
    for name, channel in made.items():
        new = {"when": [at + n for n in range(len(keys))], "val": channel["val"][1:], "interp": channel["interp"][1:]}
        old = animated.get(name)
        if not old or not old.get("when"):
            old = {**moho.channel(KINDS[name], [0], [DEFAULTS[name]], [moho.INTERP_STEP])}
        changed[name] = merge(old, new, at, len(keys))
    result = deepcopy({k: v for k, v in project.items() if k != "animated_values"})
    data = result["project_data"]
    data["end_frame"] = max(data.get("end_frame", 1), at + len(keys) - 1)
    done = {**result, "animated_values": {**deepcopy(animated), **changed}}
    _replace_marks(done, at, at + len(keys), [(at + a, at + b) for a, b in common.unmeasured_spells(move)],
                   project["project_data"].get("end_frame", 1))
    return done


def unmeasured_words(doc, shot, project, at=1, frames=None, strength=1., mirror=False):
    """The sentence about the unmeasured frames of a move apply() put in the project, in the
    project's frame numbers; "" if every frame is measured."""
    move = reuse.adapt(doc, shot, frames, float(project["project_data"]["fps"]), strength, mirror)
    note = common.unmeasured_note(move, first=at, counted="frame numbers of the Moho project")
    lead = sum(bool(frame.get("held")) for frame in move["shots"][0]["frames"])
    if note and lead:
        kept = f"{at}" + (f"-{at + lead - 1}" if lead > 1 else "")
        note += (f" At frames {kept} the project's own camera is kept; "
                 f"the video's camera starts at frame {at + lead}.")
    return note


def apply_file(doc, shot, source, output, said=None, **options):
    """Write a copy of the .moho file with the move in it. The original is never changed."""
    source, output = Path(source), Path(output)
    if output.resolve() == source.resolve():
        raise ProjectError("The output file must differ from the original, so that yours stays untouched.")
    project, others, entry = read(source)
    text = json.dumps(apply(doc, shot, project, **options), separators=(",", ":"), allow_nan=False,
                      ensure_ascii=False)
    note = unmeasured_words(doc, shot, project, **options)
    if said is not None and note:
        said.append(note)
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(entry or PROJECT_ENTRY, text)
        for name, data in others:
            archive.writestr(name, data)
    return common.write_atomic(output, buffer.getvalue())
