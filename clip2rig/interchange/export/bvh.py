"""Biovision hierarchy, one character per file (several characters: a .zip).

BVH bone lengths are constant, so each bone takes its median on-screen length:
directions are exact, but a person who grows on screen does not grow here.
A foreshortened character is the exception: every joint also gets position
channels with the measured offset, or a limb pointing at the camera would be
drawn at full length.
BVH has no visibility: an absent character stays in place.
A child that does not share its parent's rotation hangs under an extra joint
of zero length named <child>_base, which turns it.
"""

import io
import zipfile
from pathlib import Path

import numpy as np

from clip2rig.camera.export import common as camera_common
from clip2rig.interchange import place
from clip2rig.interchange.export import figure
from clip2rig.motion import guess

FORMAT = {"key": "bvh", "label": "BVH (.bvh)", "extension": ".bvh",
          "description": "Bone motion; a bone that shortens when it points at the lens is written as a position channel "
                         "(software that ignores the channel draws it at a fixed length). One file per person (several people, or guessed bones: .zip).",
          "loses": "No camera and no head size. BVH cannot mark guessed bones: they are listed in guesses.txt next to the file. A person cannot be hidden while absent (the absent frames are listed in guesses.txt). With fixed bone lengths people do not grow or shrink with distance. A person who is briefly absent (held) is still drawn as usual (listed in guesses.txt).",
          "carries": ("characters",)}

# BVH tools expect centimetres; one screen unit (half the image height) becomes this many.
UNITS = 100.


def _vector(values):
    return " ".join(f"{v:.6f}" for v in values)


def _character(doc, person, units):
    fig = figure.on_screen(doc, person)
    names = figure.bone_names(person)
    taken = set(names)
    present = np.array(person["present"], bool)
    lengths = np.median(fig.lengths[present] if present.any() else fig.lengths, axis=0)
    if person.get("reviewed"):
        # What a reviewer could not see, guesses among it, sets no bone length.
        gone = np.stack([np.asarray(person["states"][j["name"]]) == "missing" for j in person["joints"]], 1)
        for j, parent in enumerate(fig.parents):
            rows = present & ~gone[:, j] & ~gone[:, j if parent is None else parent]
            if rows.any():
                lengths[j] = np.median(fig.lengths[rows, j])
    still = np.array([fig.rest[j] - fig.rest[p] if p is not None else (0, 0) for j, p in enumerate(fig.parents)])
    offsets = np.c_[still * (lengths / np.maximum(fig.rest_lengths, 1e-9))[:, None] * units, np.zeros(len(still))]
    turns = np.degrees(fig.turn())
    angles, lines, columns = np.degrees(fig.angles), ["HIERARCHY"], []
    rotation = "Zrotation Xrotation Yrotation"
    moving = person["boneLengths"] == "foreshortened"
    zero = np.zeros(doc["frameCount"])

    def rotate(track, depth, position=None):
        """position: (3, T) offset from the parent joint, in the parent's frame."""
        lines.append("  " * depth + (f"CHANNELS 3 {rotation}" if position is None else
                                     f"CHANNELS 6 Xposition Yposition Zposition {rotation}"))
        if position is not None:
            columns.extend(position)
        columns.extend((track, zero, zero))

    def offset_of(j, turn):
        """The measured bone to joint j, seen from a parent turned by `turn` degrees."""
        if not moving:
            return None
        bone = fig.points[:, j] - fig.points[:, fig.parents[j]]
        along = np.arctan2(bone[:, 1], bone[:, 0]) - np.radians(turn)
        reach = fig.lengths[:, j] * units
        return np.array([reach * np.cos(along), reach * np.sin(along), zero])

    def open_joint(keyword, name, offset, depth):
        lines.extend(("  " * depth + f"{keyword} {name}", "  " * depth + "{",
                      "  " * (depth + 1) + f"OFFSET {_vector(offset)}"))

    def write(j, turn, depth, position):
        """turn: world angle of the frame this joint hangs in; position: its channels, if any."""
        parent = fig.parents[j]
        open_joint("ROOT" if parent is None else "JOINT", names[j], offsets[j], depth)
        rotate(turns[:, j] - turn, depth + 1, position)
        children = [c for c, p in enumerate(fig.parents) if p == j]
        for child in children:
            if child == fig.primary[j]:
                write(child, turns[:, j], depth + 1, offset_of(child, turns[:, j]))
                continue
            open_joint("JOINT", figure.unique(f"{names[child]}_base", taken), (0, 0, 0), depth + 1)
            rotate(angles[:, child] - turns[:, j], depth + 2)
            write(child, angles[:, child], depth + 2, offset_of(child, angles[:, child]))
            lines.append("  " * (depth + 1) + "}")
        if not children:
            lines.extend(("  " * (depth + 1) + "End Site", "  " * (depth + 1) + "{",
                          "  " * (depth + 2) + f"OFFSET {_vector(offsets[j] * .3)}", "  " * (depth + 1) + "}"))
        lines.append("  " * depth + "}")

    write(0, 0., 0, fig.points[:, 0].T * units)
    lines += ["MOTION", f"Frames: {doc['frameCount']}", f"Frame Time: {1 / doc['fps']:.8f}"]
    lines += [_vector(row) for row in np.stack(columns, 1)]
    return "\n".join(lines) + "\n"


def export(doc, output, character=None, units=UNITS, **options):
    """Returns the written path: output, with .zip when it holds several characters."""
    figure.require_characters(doc)
    people = [p for p in doc["characters"] if character in (None, p["id"])]
    if not people:
        raise figure.schema.MotionError(f"No character {character}.")
    words = {(p["id"], j["name"]): j["bone"] or j["name"] for p in people for j in p["joints"]}
    # BVH has no place for a mark: the guessed bones travel in a text file beside the motion.
    guessed = [(f"{who} {words[who, joint]}", start, end)
               for who, joint, start, end in guess.spells({"characters": people})]
    # Nor can it hide anyone: absences are listed too, held (short, the pose is kept) or absent.
    away = [(f"{p['id']} {word}", a, b) for p in people
            for word, flags in (("held", place.held(doc, p)), ("absent", ~place.visible(doc, p)))
            for a, b in guess.ranges(flags)]
    guessed = away + guessed
    if len(people) == 1 and not guessed:
        return camera_common.write_atomic(output, _character(doc, people[0], units))
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        for person in people:
            archive.writestr(f"{person['id']}.bvh", _character(doc, person, units))
        if guessed:
            archive.writestr("guesses.txt", "Guessed bones, or a person held or absent: character, bone or word, frames from 1.\n"
                             + guess.listed(guessed).replace("; ", "\n") + "\n")
    return camera_common.write_atomic(Path(output).with_suffix(".zip"), packed.getvalue())
