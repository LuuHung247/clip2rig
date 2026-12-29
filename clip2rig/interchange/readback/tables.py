"""Read the CSV table and motion.json back."""

import csv
import io
import json
from pathlib import Path

import numpy as np

from clip2rig.interchange.readback import expected, maths
from clip2rig.interchange.readback.report import Found, Track, close, require

CAMERA = ("tx", "ty", "tz", "qw", "qx", "qy", "qz", "fov_y_deg")


def rows(path):
    return list(csv.DictReader(io.StringIO(Path(path).read_text(encoding="utf-8"))))


def _person(person, table, promise, found):
    at = {name: j for j, name in enumerate(person.names)}
    screen = np.full((promise.count, len(at), 2), np.nan)
    pixel = screen.copy()
    shown = np.zeros(promise.count, bool)
    guessed = np.zeros((promise.count, len(at)))
    kept = np.zeros(promise.count, bool)
    for row in table:
        t, name = int(row["frame"]), row["joint"].removeprefix("'")
        require(name in at and 0 <= t < promise.count and np.isnan(screen[t, at[name], 0]),
                f"{person.id}: extra or unknown row at frame {t}")
        j = at[name]
        screen[t, j] = float(row["screen_x"]), float(row["screen_y"])
        pixel[t, j] = float(row["pixel_x"]), float(row["pixel_y"])
        shown[t] = row["visible"] == "1"
        guessed[t, j] = int(row["guessed"])
        kept[t] = row["held"] == "1"
        require(row["state"] == person.states[j][t] and row["present"] == str(int(person.present[t])),
                f"{person.id} frame {t}, joint {name}: wrong state")
        close(float(row["time"]), t / promise.fps, f"time of frame {t}", 1e-5)
        require(int(row["shot"]) == sum(edge <= t for edge in promise.edges),
                f"{person.id} frame {t}: wrong shot column")
    require(not np.isnan(screen).any(), f"{person.id}: rows are missing for some frames or joints")
    half = promise.height / 2
    back = np.stack([(pixel[..., 0] - promise.width / 2) / half, (half - pixel[..., 1]) / half], -1)
    found.people[person.id] = Track(screen[promise.of], shown[promise.of], guessed=guessed, kept=kept)
    found.extra[f"pixel columns of {person.id}"] = (
        back[promise.of].reshape(len(promise.of), -1, 2), person.screen[promise.of], person.id)


def table(path, promise):
    found, data = Found(), rows(path)
    for person in promise.people:
        mine = [row for row in data if row.get("character") == person.id]
        if mine:
            _person(person, mine, promise, found)
    require(all(row.get("character", "") in {p.id for p in promise.people} | {""} for row in data), "the CSV has an unknown character")
    for label, (got, want, name) in list(found.extra.items()):
        # Largest of the joints at each moment: the two sets of columns must say the same.
        worst = np.argmax(np.linalg.norm(got - want, axis=-1), axis=1)
        q = np.arange(len(worst))
        found.extra[label] = (got[q, worst], want[q, worst], name)
    if promise.camera is not None and data and "fov_y_deg" in data[0]:
        values = {int(row["frame"]): [float(row[c]) for c in CAMERA] for row in data}
        require(sorted(values) == list(range(promise.count)), "the CSV lacks the camera on some frames")
        values = np.array([values[t] for t in range(promise.count)])[promise.of]
        found.cameras = {"CSV": (values[:, :3], maths.quat_matrix(values[:, 3:7]), values[:, 7])}
        for row in data:
            close(float(row["time"]), int(row["frame"]) / promise.fps, "time of a frame in the CSV", 1e-5)
    return found


def camera_json(path, promise):
    """camera.json itself, whole or cut down to one shot."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    close(doc["fps"], promise.fps, "fps")
    close(doc["frameCount"], promise.count, "frameCount")
    if promise.solved is not None:
        # One shot alone stays in its own space; its "world" link only says where the others are.
        close(sum(len(shot["frames"]) for shot in doc["shots"]), promise.solved, "measured frame count")
        if not promise.solved:
            return Found()
        doc = {**doc, "shots": [{**shot, "world": None} for shot in doc["shots"]]}
    return Found(cameras={"camera.json": expected.camera_track(doc)})


def nuke(path, promise):
    """.chan: frame tx ty tz rx ry rz vfov, degrees, R = Ry Rx Rz, frames from 1."""
    values = np.array([line.split() for line in Path(path).read_text(encoding="utf-8").splitlines()], float)
    close(values[:, 0], np.arange(1, promise.count + 1), "frame count in the .chan file")
    rx, ry, rz = np.radians(values[:, 4:7]).T
    rotation = maths.turn("y", ry) @ maths.turn("x", rx) @ maths.turn("z", rz)
    return Found(cameras={"Nuke": (values[:, 1:4], rotation, values[:, 7])})


def motion_json(path, promise):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    found = Found()
    for name, want in (("width", promise.width), ("height", promise.height), ("fps", promise.fps),
                       ("frameCount", promise.count)):
        close(doc[name], want, name)
    mine = expected.promise(doc)
    require(mine.edges == promise.edges, "motion.json: wrong cuts")
    for person in mine.people:
        known = next((p for p in promise.people if p.id == person.id), None)
        require(known is not None and person.names == known.names and person.parents == known.parents,
                f"motion.json: wrong joints of {person.id}")
        require(np.array_equal(person.guessed, known.guessed), f"motion.json: wrong guessed marks of {person.id}")
        for what, got, want in (("present", person.present, known.present),
                                *(("state", a, b) for a, b in zip(person.states, known.states))):
            wrong = [t for t, (a, b) in enumerate(zip(got, want)) if a != b]
            require(len(got) == len(want) and not wrong,
                    f"motion.json: {person.id} frame {(wrong or [len(got)])[0]}: wrong {what}")
        found.people[person.id] = Track(person.screen[promise.of], person.shown[promise.of])
        if known.head is not None:
            require(person.head is not None, f"motion.json: {person.id} lost headCenter")
            radius = np.zeros(len(promise.of)) if person.radius is None else person.radius[promise.of]
            require(known.radius is None or person.radius is not None, f"motion.json: {person.id} lost headRadius")
            found.head(known, promise, person.head[promise.of], radius)
    if mine.camera is not None:
        found.cameras = {"motion.json": tuple(part[promise.of] for part in mine.camera)}
    return found
