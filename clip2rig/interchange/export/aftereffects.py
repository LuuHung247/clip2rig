"""After Effects script: the camera script of the camera exporter, plus one 3D
null per joint and a shape layer per character whose lines follow the nulls
through the camera. Layers of a character share its ID prefix and label colour.
"""

import json
import unicodedata

import numpy as np

from clip2rig.camera import geometry
from clip2rig.camera.export import aftereffects as camera_ae, common as camera_common
from clip2rig.interchange import place
from clip2rig.interchange.export import figure
from clip2rig.motion import guess

FORMAT = {"key": "aftereffects", "label": "After Effects (.jsx)", "extension": ".jsx",
          "description": "A comp with a 3D null per joint, stick figures with head circles and the camera: File > Scripts > Run Script File.",
          "loses": "Only stick figures and head circles. Guessed bones only get a \"guessed\" marker on their last joint "
                   "and look no different. The script has not been run in After Effects.",
          "carries": ("characters", "camera")}

ANCHOR = "    comp.openInViewer();\n"
COLORS = ([.95, .45, .2], [.2, .6, .95], [.35, .8, .35], [.85, .35, .8], [.95, .8, .2])

SCRIPT = '''    var PEOPLE = __PEOPLE__;
    var CUTS = __CUTS__;
    for (var a = 0; a < PEOPLE.length; a++) {
        var person = PEOPLE[a];
        var marks = person.head ? person.joints.concat(person.head) : person.joints;
        for (var j = 0; j < marks.length; j++) {
            var joint = comp.layers.addNull();
            joint.name = marks[j].name;
            joint.label = a + 1;
            joint.threeDLayer = true;
            var guessed = marks[j].guessed || [];
            for (var g = 0; g < guessed.length; g++) {
                var note = new MarkerValue("guessed");
                note.duration = guessed[g][1];
                joint.property("Marker").setValueAtTime(guessed[g][0], note);
            }
            var move = joint.property("ADBE Transform Group").property("ADBE Position");
            move.setValuesAtTimes(DATA.times, marks[j].positions);
            for (var m = 1; m <= move.numKeys; m++) {
                move.setInterpolationTypeAtKey(m, KeyframeInterpolationType.LINEAR,
                                               KeyframeInterpolationType.LINEAR);
            }
            for (var h = 0; h < CUTS.length; h++) {
                move.setInterpolationTypeAtKey(CUTS[h], KeyframeInterpolationType.LINEAR,
                                               KeyframeInterpolationType.HOLD);
            }
        }
        var figure = comp.layers.addShape();
        figure.name = person.id + " figure";
        figure.label = a + 1;
        figure.property("ADBE Transform Group").property("ADBE Position").setValue([0, 0]);
        if (person.opacity.times.length) {
            var opacity = figure.property("ADBE Transform Group").property("ADBE Opacity");
            opacity.setValuesAtTimes(person.opacity.times, person.opacity.values);
            for (var v = 1; v <= opacity.numKeys; v++) {
                opacity.setInterpolationTypeAtKey(v, KeyframeInterpolationType.HOLD,
                                                  KeyframeInterpolationType.HOLD);
            }
        }
        var root = figure.property("ADBE Root Vectors Group");
        for (var b = 0; b < person.bones.length; b++) {
            var line = root.addProperty("ADBE Vector Shape - Group");
            var from = JSON_TEXT(person.joints[person.bones[b][0]].name);
            var to = JSON_TEXT(person.joints[person.bones[b][1]].name);
            line.property("ADBE Vector Shape").expression =
                "var a = thisComp.layer(" + from + ").toComp([0, 0, 0]);\\n" +
                "var b = thisComp.layer(" + to + ").toComp([0, 0, 0]);\\n" +
                "createPath([[a[0], a[1]], [b[0], b[1]]], [], [], false);";
        }
        if (person.head) {
            var at = "var c = thisComp.layer(" + JSON_TEXT(person.head[0].name) + ").toComp([0, 0, 0]);\\n";
            var ring = root.addProperty("ADBE Vector Shape - Ellipse");
            ring.property("ADBE Vector Ellipse Position").expression = at + "[c[0], c[1]];";
            ring.property("ADBE Vector Ellipse Size").expression = at +
                "var e = thisComp.layer(" + JSON_TEXT(person.head[1].name) + ").toComp([0, 0, 0]);\\n" +
                "var d = 2 * length([c[0], c[1]], [e[0], e[1]]);\\n[d, d];";
        }
        var stroke = root.addProperty("ADBE Vector Graphic - Stroke");
        stroke.property("ADBE Vector Stroke Color").setValue(person.color);
        stroke.property("ADBE Vector Stroke Width").setValue(Math.max(2, DATA.height / 180));
    }
'''

# ExtendScript has no JSON object; names are limited to safe characters.
QUOTE = '''    function JSON_TEXT(name) {
        return '"' + name + '"';
    }
'''


def _ascii(text):
    """One line of ASCII for a comment of the script: accented letters lose their marks."""
    plain = unicodedata.normalize("NFKD", " ".join(text.split()).replace("đ", "d").replace("Đ", "D"))
    return plain.encode("ascii", "ignore").decode("ascii")


def export(doc, output, **options):
    doc, keys, clips = figure.stage(doc)
    camera = camera_ae.payload(doc["camera"])
    half = doc["height"] / 2
    centre = np.array([doc["width"] / 2, half, 0.])
    people, taken = [], set()
    for number, person in enumerate(doc["characters"]):
        fig = figure.in_world(doc, keys, clips, person)
        positions = np.round(fig.points @ geometry.FLIP.T * half + centre, 4)
        names = figure.bone_names(person, taken, f"{person['id']}_")
        # 0 hidden, 55 held over a short gap (paler, never a normal figure), 100 present.
        level = np.where(~place.visible(doc, person), 0, np.where(place.held(doc, person), round(100 * guess.PALE), 100))
        flips = [] if (level == 100).all() else [0, *(np.flatnonzero(np.diff(level)) + 1)]
        opacity = {"times": [int(t) / doc["fps"] for t in flips], "values": [int(level[t]) for t in flips]}
        circle = figure.head_in_world(doc, keys, clips, person)
        head = None
        if circle is not None:
            # Two nulls: the middle of the head and a point of its circle along the camera's right.
            centre_at, radius = circle
            right = np.array([geometry.matrix_from_quat(k.rotation)[:, 0] for k in keys])
            head = [{"name": figure.unique(f"{person['id']}_head_{kind}", taken),
                     "positions": np.round(at @ geometry.FLIP.T * half + centre, 4).tolist()}
                    for kind, at in (("centre", centre_at), ("edge", centre_at + right * radius[:, None]))]
        marked = guess.column(person)
        # [seconds, duration] per spell: a layer marker on the joint at the end of the bone.
        spans = [[[a / doc["fps"], (b - a) / doc["fps"]] for a, b in guess.ranges(marked[:, j])]
                 for j in range(len(names))]
        people.append({"id": person["id"], "head": head, "color": COLORS[number % len(COLORS)], "opacity": opacity,
                       "joints": [{"name": name, "positions": positions[:, j].tolist(),
                                   **({"guessed": spans[j]} if spans[j] else {})} for j, name in enumerate(names)],
                       "bones": [[p, j] for j, p in enumerate(fig.parents) if p is not None]})
    block = SCRIPT.replace("__PEOPLE__", json.dumps(people, separators=(",", ":"), allow_nan=False))
    # A character can cut where the camera does not: no null may glide across either.
    block = block.replace("__CUTS__", json.dumps(figure.boundaries(doc)[1:]))
    data = json.dumps(camera, separators=(",", ":"), allow_nan=False)
    if ANCHOR not in camera_ae.SCRIPT:
        raise RuntimeError("Camera script changed: no place to add the characters.")
    text = camera_ae.SCRIPT.replace(ANCHOR, QUOTE + block + ANCHOR).replace("__PAYLOAD__", data)
    warning = figure.head_warning(doc)
    return camera_common.write_atomic(output, f"// {_ascii(warning)}\n{text}" if warning else text)
