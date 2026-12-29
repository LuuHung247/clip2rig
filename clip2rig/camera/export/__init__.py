"""Camera exporters. Each takes (doc, output, shot=None, **options); shot None is
the whole video with cuts as hard steps.
"""

from clip2rig.camera.export import aftereffects, blender, gltf, moho, nuke, tables


def _format(key, label, extension, description, export):
    return {"key": key, "label": label, "extension": extension, "description": description, "export": export}


FORMATS = (
    _format("blender", "Blender (script .py)", ".py",
            "Run in Blender's Scripting tab: camera, a marker per shot, 3D points.", blender.export),
    _format("gltf", "glTF (.glb)", ".glb",
            "One animated camera and point cloud per shot, for other 3D tools.", gltf.export),
    _format("aftereffects", "After Effects (.jsx)", ".jsx",
            "Builds a comp with a 3D camera: File > Scripts > Run Script File.", aftereffects.export),
    _format("nuke", "Nuke / SynthEyes (.chan)", ".chan",
            "One line per frame: position, angles (ZXY order), vertical FOV.", nuke.export),
    _format("moho", "Moho (.moho)", ".moho",
            "Moho project with camera keys, a mark for each shot and a reference grid.", moho.export),
    _format("csv", "CSV table (.csv)", ".csv",
        "Numbers per frame, including 2D pan/zoom/roll.", tables.export_csv),
    _format("json", "Raw camera.json (.json)", ".json",
        "The camera solver's own data.", tables.export_json),
)
