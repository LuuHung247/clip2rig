"""The document itself, for tools and scripts of your own."""

from clip2rig.camera.export import tables as camera_tables
from clip2rig.interchange import schema

FORMAT = {"key": "json", "label": "Common format (motion.json)", "extension": ".json",
          "description": "All characters and the camera, for writing an importer for another tool.",
          "carries": ("characters", "camera")}


def export(doc, output):
    if doc["camera"]:
        doc = {**doc, "camera": camera_tables.marked(doc["camera"])}
    return schema.save(doc, output)
