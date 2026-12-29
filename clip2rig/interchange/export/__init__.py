"""Adapters from the motion document to one tool each.

An adapter is a module with FORMAT = {"key", "label", "extension",
"description", "carries", "loses"} and export(doc, output, **options) -> path.
carries: which of "characters" and "camera" the format can hold.
loses: what the person should know before downloading, in plain words (absent:
nothing). A new adapter also needs a reader in interchange/readback.
"""

from clip2rig.interchange.export import aftereffects, blender, bvh, gltf, moho, motion_json, spine, tables

# Every list a person or an agent sees has this order: Blender is the main one.
ADAPTERS = (blender, gltf, bvh, motion_json, aftereffects, spine, moho, tables)


def registry():
    return {adapter.FORMAT["key"]: adapter for adapter in ADAPTERS}
