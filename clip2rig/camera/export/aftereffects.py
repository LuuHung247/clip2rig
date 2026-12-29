"""After Effects script (File > Scripts > Run Script File): a comp with a
one-node 3D camera, a null per sparse point and a marker per shot.

AE is y down with z into the screen, in pixels, so with F = diag(1, -1, -1):
position = half height * F p + comp centre, rotation = F R F. Orientation is
applied as Rx @ Ry @ Rz in AE's axes (the order Blender's AE export add-on uses).
"""

import json
import math

import numpy as np

from clip2rig.camera import geometry
from clip2rig.camera.export import common

POINTS_CAP = 50

SCRIPT = '''// Camera exported by clip2rig. After Effects: File > Scripts > Run Script File.
(function () {
    var DATA = __PAYLOAD__;
    app.beginUndoGroup("clip2rig camera");
    var frame = 1 / DATA.fps;
    var comp = app.project.items.addComp("clip2rig Camera", DATA.width, DATA.height, 1,
                                         DATA.times.length * frame, DATA.fps);
    var camera = comp.layers.addCamera("Camera", [DATA.width / 2, DATA.height / 2]);
    camera.autoOrient = AutoOrientType.NO_AUTO_ORIENT;
    var transform = camera.property("ADBE Transform Group");
    var channels = [[transform.property("ADBE Position"), DATA.positions],
                    [transform.property("ADBE Orientation"), DATA.orientations],
                    [camera.property("ADBE Camera Options Group").property("ADBE Camera Zoom"), DATA.zooms]];
    for (var c = 0; c < channels.length; c++) {
        var property = channels[c][0];
        property.setValuesAtTimes(DATA.times, channels[c][1]);
        for (var k = 1; k <= property.numKeys; k++) {
            property.setInterpolationTypeAtKey(k, KeyframeInterpolationType.LINEAR,
                                               KeyframeInterpolationType.LINEAR);
        }
        // The last key of each shot holds, so a cut is a jump.
        for (var s = 0; s < DATA.shots.length; s++) {
            property.setInterpolationTypeAtKey(DATA.shots[s].end, KeyframeInterpolationType.LINEAR,
                                               KeyframeInterpolationType.HOLD);
        }
    }
    for (var i = 0; i < DATA.shots.length; i++) {
        var shot = DATA.shots[i];
        camera.property("ADBE Marker").setValueAtTime(shot.start * frame, new MarkerValue(shot.label));
        for (var p = 0; p < shot.points.length; p++) {
            var mark = comp.layers.addNull();
            mark.name = "shot " + shot.number + " point " + (p + 1);
            mark.threeDLayer = true;
            mark.property("ADBE Transform Group").property("ADBE Position").setValue(shot.points[p]);
            mark.inPoint = shot.start * frame;
            mark.outPoint = shot.end * frame;
        }
    }
    for (var m = 0; DATA.marks && m < DATA.marks.length; m++) {
        camera.property("ADBE Marker").setValueAtTime(DATA.marks[m][0] * frame, new MarkerValue(DATA.marks[m][1]));
    }
    comp.openInViewer();
    app.endUndoGroup();
}());
'''


def payload(doc, shot=None):
    keys, clips = common.timeline(doc, shot)
    flip = geometry.FLIP
    half = doc["height"] / 2
    centre = np.array([doc["width"] / 2, half, 0.])
    rotations = [geometry.quat_from_matrix(flip @ geometry.matrix_from_quat(k.rotation) @ flip) for k in keys]
    angles = common.euler_track(rotations, "xyz", {c.start for c in clips})

    def place(point):
        return (flip @ point * half + centre).tolist()

    # A second marker at the same time replaces the first: one on a shot's start joins its label.
    marks = dict(common.marks(doc, shot))
    labels = [" · ".join(filter(None, (c.label, marks.pop(c.start, "")))) for c in clips]
    return {
        **({"marks": sorted(marks.items())} if marks else {}),
        "width": doc["width"], "height": doc["height"], "fps": doc["fps"],
        "times": [n / doc["fps"] for n in range(len(keys))],
        "positions": [place(np.array(k.position)) for k in keys],
        "orientations": [[math.degrees(a) % 360 for a in row] for row in angles],
        "zooms": [half / math.tan(math.radians(k.fov_y) / 2) for k in keys],
        "shots": [{"number": c.index + 1, "start": c.start, "end": c.end, "label": label,
                   "points": [place(np.array(p)) for p in common.spread(c.points, POINTS_CAP)]}
                  for c, label in zip(clips, labels)]}


def export(doc, output, shot=None, **options):
    # ASCII keeps the file safe whatever encoding AE assumes.
    data = json.dumps(payload(doc, shot), separators=(",", ":"), allow_nan=False)
    return common.write_atomic(output, SCRIPT.replace("__PAYLOAD__", data))
