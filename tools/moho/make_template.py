"""Empties a Moho project to the frame that every Moho export is filled into.

  python3 tools/moho/make_template.py ANY.moho clip2rig/export/moho_template.json

Needed only when Moho changes its file format: draw one bone on a bone layer, save, and run this on the file.
What stays is Moho's own list of settings: one bone layer, one bone, one key per channel, no name, art or date.
"""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from demo.export_moho import read_project  # noqa: E402

BLANK = {"comment": "", "doc_uuid": "", "created_date": "", "modified_date": "", "thumbnail": "",
         "styles": [], "layercomps": [], "action_refs": [], "actions_list": []}


def first_key(value):
    """Every channel with its first key only."""
    if isinstance(value, list):
        return [first_key(item) for item in value]
    if not isinstance(value, dict):
        return value
    if {"when", "val", "interp"} <= value.keys():
        return {**value, **{name: value[name][:1] for name in ("when", "val", "interp")}}
    return {name: first_key(item) for name, item in value.items()}


def emptied(project):
    layer = next(layer for layer in project["layers"] if layer["type"] == "BoneLayer")
    bone = {**layer["skeleton"]["bones"][0], "name": "Root", "parent": -1}
    layer = {**layer, "name": "Bones", "uuid": "", "layers": [], "actions": [], "layer_user_comments": "",
             "layer_user_tags": "", "skeleton": {**layer["skeleton"], "bones": [bone]}}
    return first_key({**project, **BLANK, "project_data": {**project["project_data"], "soundtrack": ""}, "layers": [layer]})


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    Path(sys.argv[2]).write_text(json.dumps(emptied(read_project(Path(sys.argv[1]))), indent=1) + "\n", encoding="utf-8")
