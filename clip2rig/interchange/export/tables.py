"""CSV: one row per frame, character and joint. With a camera, its columns from
the camera exporter are repeated on every row of the frame."""

import csv
import io
import tempfile
from pathlib import Path

from clip2rig.camera import geometry
from clip2rig.camera.export import common as camera_common, tables as camera_tables
from clip2rig.interchange import place, schema
from clip2rig.interchange.export import figure
from clip2rig.motion import guess

FORMAT = {"key": "csv", "label": "CSV table (.csv)", "extension": ".csv",
          "description": "One row per joint, person and frame: coordinates, state, camera.",
          "loses": "Only a table of numbers, it does not open as motion.",
          "carries": ("characters", "camera")}

COLUMNS = ("frame", "time", "shot", "character", "label", "joint", "bone", "screen_x", "screen_y",
           "pixel_x", "pixel_y", "state", "present",
           "visible", "scale")
# Added later: they stay at the end of a row, so readers by position keep working.
MARK_COLUMNS = ("guessed", "missing_reason", "held")
CAMERA_COLUMNS = camera_tables.COLUMNS[3:-1]
CAMERA_MARK = camera_tables.COLUMNS[-1:]


def _camera_rows(camera):
    with tempfile.TemporaryDirectory() as folder:
        path = camera_tables.export_csv(camera, Path(folder) / "camera.csv")
        return [[row[name] for name in CAMERA_COLUMNS + CAMERA_MARK]
                for row in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8")))]


def _text(value):
    """A spreadsheet must not read a name as a formula."""
    return "'" + value if value[:1] in ("=", "+", "-", "@") else value


def export(doc, output, **options):
    schema.validate(doc)
    camera = _camera_rows(doc["camera"]) if doc["camera"] else None
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS + (CAMERA_COLUMNS if camera else ()) + MARK_COLUMNS + (CAMERA_MARK if camera else ()))
    edges = figure.boundaries(doc)
    pixels = [{joint: geometry.screen_to_pixels(person["positions"][joint], doc["width"], doc["height"])
               for joint in person["positions"]} for person in doc["characters"]]
    shown = [place.visible(doc, person) for person in doc["characters"]]
    marked = [guess.column(person) for person in doc["characters"]]
    kept = [place.held(doc, person) for person in doc["characters"]]
    for shot, (start, end) in enumerate(zip(edges, edges[1:])):
        for t in range(start, end):
            head = [t, round(t / doc["fps"], 6), shot + 1]
            tail, state = (camera[t][:-1], camera[t][-1:]) if camera else ([], [])
            for person, at, visible, guessed, held in zip(doc["characters"], pixels, shown, marked, kept):
                for j, joint in enumerate(person["joints"]):
                    name = joint["name"]
                    writer.writerow(head + [
                        person["id"], _text(person["label"]), _text(name), joint["bone"] or "",
                        *person["positions"][name][t], *(round(float(v), 3) for v in at[name][t]),
                        person["states"][name][t], int(person["present"][t]), int(visible[t]),
                        person["scale"][t]] + tail + [
                            int(guessed[t, j]), person.get("missingReason", {}).get(name, {t: None})[t] or "", int(held[t])] + state)
            if not doc["characters"]:
                writer.writerow(head + [""] * (len(COLUMNS) - 3) + tail + [""] * len(MARK_COLUMNS) + state)
    return camera_common.write_atomic(output, buffer.getvalue())
