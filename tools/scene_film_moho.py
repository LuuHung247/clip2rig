"""The Moho panel: the exported .moho drawn by a mock Moho that is not in this repository,
loaded from the folder the caller names. Nothing here needs it to be installed."""

import sys
import tempfile
from pathlib import Path

from clip2rig.interchange.export import moho

MODULES = ("moho_doc.py", "moho_render.py")


class MockError(ValueError):
    pass


def mock_folder(path):
    """The mock/ folder of a mock Moho, given it or the folder above."""
    for folder in (Path(path), Path(path) / "mock"):
        if all((folder / name).is_file() for name in MODULES):
            return folder.resolve()
    raise MockError(f"No mock Moho ({', '.join(MODULES)}) found in {path}. "
                    "Point --moho-mock at the folder that holds them.")


def _paint(document, layer_id, colour):
    """Give the stick figure of one character its film colour (BGR)."""
    for child in document.layers[layer_id].children:
        for shape in (document.layers[child].raw.get("mesh", {}).get("shapes") or [])[:1]:
            value = shape["style"]["fill_color"]["val"]
            old = value[0]
            # the exporter's three tints: left teal, right lilac, centre light
            share = 1. if old["g"] > old["r"] + .1 else .62 if old["b"] > old["g"] + .12 and old["r"] < .75 else .85
            value[0] = dict(old, b=colour[0] / 255 * share, g=colour[1] / 255 * share, r=colour[2] / 255 * share)


def _fades(document, channel):
    """The mock does not read layer_effects.alpha, the opacity keys that draw a
    guessed bone paler (moho_vector.fade): put them on its layer opacity."""
    for layer in document.layers.values():
        alpha = (layer.raw or {}).get("layer_effects", {}).get("alpha")
        if alpha and len(alpha["when"]) > 1:
            layer.opacity = channel.from_moho(alpha)


class MohoPanel:
    """render(t, width, height) -> BGR picture of Moho frame t + 1 (video frame t)."""

    def __init__(self, doc, mock, colours, background):
        folder = str(mock_folder(mock))
        if folder not in sys.path:
            sys.path.insert(0, folder)
        from moho_doc import Channel, Document
        from moho_render import render
        self._render = render
        with tempfile.TemporaryDirectory() as temp:
            self.document = Document.open(str(moho.export(doc, Path(temp) / "film.moho")))
        self.document.background = tuple(background[::-1])
        _fades(self.document, Channel)
        people = [i for i in self.document.root if self.document.layers[i].type == "bone"]
        for i in self.document.root:
            self.document.layers[i].visible = i in people
        for number, layer_id in enumerate(people):
            _paint(self.document, layer_id, colours[number % len(colours)])

    def render(self, t, width, height):
        return self._render(self.document, t + 1, width, height)
