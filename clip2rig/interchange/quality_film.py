"""The film of a checked export: drawing it, and the record of the code it was drawn by."""

import hashlib
import json
import os
import shutil
import sys
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from clip2rig import atomic
from demo.export_moho import TEMPLATE
from clip2rig.camera.service import code_version
from clip2rig.interchange import quality_store, schema, service
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH
from tools import rig_qa_verdict, scene_film_moho
from clip2rig.interchange import quality_run, quality


def _drawn(target, smooth, fixed, folder):
    """The file the film is drawn from: the checked document with its display
    fields. A job that has moved on since gets no film: one drawn without them
    would be recorded as current."""
    doc = service.export_document(target["members"], target["camera_dir"], service.has_camera(target["camera_dir"]),
                                  smooth, fixed, None, target.get("motion", service.load_motion))
    if hashlib.sha256(quality.checked_text(doc).encode("utf-8")).hexdigest() != folder.name:
        raise quality.QualityError("The job changed while the film was being made. Run it again.")
    quality.write(folder / "drawn.json", schema.dumps(quality.bare(doc)))
    return folder / "drawn.json"


def film_record(mock=None, before=None):
    """What this process draws with: every module of the project it imported and the Moho
    template, by content, and the mock Moho of the panel, so no list has to be kept by hand.
    before: the record taken before drawing; what it holds is what was loaded, also when the
    file has changed since."""
    modules = {TEMPLATE.relative_to(quality.CODE).as_posix(): service.file_digest(TEMPLATE)}
    for module in list(sys.modules.values()):
        source = getattr(module, "__file__", None)
        if not source or not source.endswith(".py") or not Path(source).resolve().is_relative_to(quality.CODE):
            continue
        name = Path(source).resolve().relative_to(quality.CODE)
        if not any(part.startswith(".") or part == "site-packages" for part in name.parts):
            modules[name.as_posix()] = service.file_digest(source)
    if mock:
        folder = scene_film_moho.mock_folder(mock)
        mock = {"folder": str(folder), "version": code_version((folder,))}
    if before:
        return {"modules": {**modules, **before["modules"]}, "mock": before["mock"]}
    return {"modules": modules, "mock": mock or None}


def mark_of(film):
    return Path(f"{film}{quality.FILM_MARK}")


def write_mark(film, mock=None, before=None):
    record = film_record(mock, before)
    atomic.write_text(mark_of(film), json.dumps(record, sort_keys=True))


def _mock_current(drawn):
    """The mock the server is set up with, else the one the film was drawn with. One that neither
    can be read from here cannot be compared, and the film stands. A film without the Moho panel
    is out of date once the server has a mock to draw it with."""
    for candidate in (os.environ.get("RIG_MOHO_MOCK"), drawn and drawn["folder"]):
        if candidate:
            try:
                folder = scene_film_moho.mock_folder(candidate)
            except scene_film_moho.MockError:
                continue
            return drawn is not None and code_version((folder,)) == drawn["version"]
    return True


# The code that decides the picture of a film: what draws it, what places the camera, the figure and
# the Moho panel, and what makes the fields of the document that only say how to draw (they are not in
# the hash its folder is named by; any other change of the data is another folder). The mark lists
# every module the drawing process loaded; only these make a film out of date.
PICTURE_CODE = (
    "demo/", "tools/scene_film", "clip2rig/export/", "clip2rig/camera/geometry.py",
    "clip2rig/camera/world_place.py", "clip2rig/camera/schema.py", "clip2rig/camera/gravity.py",
    "clip2rig/camera/export/common.py", "clip2rig/camera/export/moho.py",
    "clip2rig/camera/export/moho_reference.py", "clip2rig/interchange/build.py", "clip2rig/interchange/names.py",
    "clip2rig/interchange/place.py", "clip2rig/interchange/schema.py",
    "clip2rig/interchange/export/__init__.py", "clip2rig/interchange/export/moho.py",
    "clip2rig/interchange/export/figure.py", "clip2rig/motion/guess.py",
    "clip2rig/motion/motion_export.py", "clip2rig/motion/motion_filter.py", "clip2rig/pose/head_point.py")


def decides_picture(name):
    """name: a path below the project, as in a film's mark."""
    return name.startswith(PICTURE_CODE)


def film_current(film):
    """Would the code on disk draw this film as it was drawn?"""
    try:
        record = json.loads(mark_of(film).read_text(encoding="utf-8"))
        modules = {name: digest for name, digest in record["modules"].items() if decides_picture(name)}
        return bool(modules) and Path(film).is_file() and _mock_current(record["mock"]) \
            and all(service.file_digest(quality.CODE / name) == digest for name, digest in modules.items())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def current_film(folder):
    """<store>/<sha>/film.mp4 when the code of this version drew it, else None."""
    path = Path(folder) / quality.FILM
    return path if film_current(path) else None


def film_of(target, smooth=DEFAULT_SMOOTH, fixed=True, version=""):
    """The film of the current document, or None: a film of older data is not it."""
    sha, _text = quality.current(target, smooth, fixed, version)
    return current_film(Path(target["store"]) / sha)


def run_film(target, smooth=DEFAULT_SMOOTH, fixed=True, version="", progress=lambda ratio, detail: None,
             low=False, stop=None):
    with quality_run._working(target, smooth, fixed, version) as folder:
        if current_film(folder):        # drawn since this was queued: asked or not, there is nothing to draw
            return
        mock = os.environ.get("RIG_MOHO_MOCK", "")
        args = [_drawn(target, smooth, fixed, folder), target["video"], folder / quality.FILM,
                *(["--moho-mock", mock] if mock and Path(mock).is_dir() else [])]
        polite = {"low": True, **({"stop": stop} if stop is not None else {})} if low else {}
        limit = quality_run.time_limit(target["video"], quality.FILM_SECONDS)
        try:
            if quality_run.run_child("tools.scene_film", args, progress, limit, **polite) or not (folder / quality.FILM).is_file():
                raise quality.QualityError(quality.FILM_FAILED)
        finally:        # a child that was killed has not removed what it was writing
            (folder / quality.HALF_FILM).unlink(missing_ok=True)
    quality_run._sweep(folder, target, smooth, fixed, version, "film")


def drop_left(store):
    """Remove the half films of drawings whose server was killed; one somebody still draws is held."""
    for left in Path(store).glob(f"*/{quality.HALF_FILM}"):
        with suppress(BlockingIOError, OSError), quality_store.unused(left.parent):
            left.unlink(missing_ok=True)


def adopt(target, motion=None, qa=None, film=None, version=""):
    """Store a report or a film made outside the app (tools/motion.py adopt).
    Each must belong to the motion.json the app exports now."""
    if motion is None:
        raise quality.QualityError("--motion is needed: the motion.json the report and film were made from.")
    with quality_run._working(target, DEFAULT_SMOOTH, True, version) as folder:
        same = hashlib.sha256(quality.checked_text(schema.load(motion)).encode("utf-8")).hexdigest() == folder.name
        taken = []
        if qa is not None and same:
            report = json.loads((Path(qa) / "report.json").read_text(encoding="utf-8"))
            made = report.get("motion_sha256"), report.get("qa_version")
            if made == (rig_qa_verdict.digest(motion), rig_qa_verdict.QA_VERSION):
                build = folder / f"qa.build.{uuid4().hex[:12]}"
                shutil.copytree(qa, build)
                (build / "report.json").write_text(
                    json.dumps({**report, "motion_sha256": folder.name}, ensure_ascii=False, indent=1), encoding="utf-8")
                quality.publish(build, folder)
                cast = Path(report["cast"]) if report.get("cast") else None
                if cast and cast.is_file():
                    atomic.write_bytes(Path(target["store"]) / "cast.json", cast.read_bytes())
                taken.append("qa")
        # A film without its mark, or of older code, is not taken: it may show another camera.
        if film is not None and same and film_current(film):
            mark_of(folder / quality.FILM).unlink(missing_ok=True)
            (folder / quality.FILM).unlink(missing_ok=True)
            try:
                os.link(film, folder / quality.FILM)
            except OSError:
                shutil.copy(film, folder / quality.FILM)
            atomic.write_bytes(mark_of(folder / quality.FILM), mark_of(film).read_bytes())
            taken.append("film")
    for kind in taken:
        quality_run._sweep(folder, target, DEFAULT_SMOOTH, True, version, kind)
    return taken
