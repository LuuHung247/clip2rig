"""Characters and camera of a video, converted for any animation tool.

  python -m tools.motion formats
  python -m tools.motion export JOB|SCENE|motion.json --format KEY [--no-camera] [--out FILE]
  python -m tools.motion adopt JOB|SCENE --motion motion.json [--qa DIR] [--film FILE]

A motion.json file needs no job and no server: edit the document, convert it.
--format json writes that document. JOB and SCENE are ids under .runtime.

An export of a job or scene prints the verdict of the app's quality check and
writes FILE.quality.json beside the file. adopt hands a report and a film made
outside the app to it; they are taken only when they
belong to the motion.json the app exports now.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from clip2rig import scenes as scene_store
from clip2rig.camera import service as camera_service
from clip2rig.interchange import quality, schema, service, quality_film
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH, parse_level
from clip2rig.pipeline import RUNTIME
from clip2rig.tracking import ownership, ownership_rules

JOBS, SCENES = RUNTIME / "jobs", RUNTIME / "scenes"


def resolve(target):
    """(members, camera folder, source name) of a scene or job id."""
    scene = scene_store.load_scene(SCENES, target)
    if scene:
        try:
            owned = ownership.member_folders(SCENES, JOBS, scene)
        except ownership_rules.OwnershipError as error:
            sys.exit(str(error))
        members = [(m["id"], m["label"], owned[m["id"]]) for m in scene["members"]]
        missing = [name for name, _l, folder in members if not (folder / "rig.json").is_file()]
        if missing:
            sys.exit(f"No rig yet for character {', '.join(missing)}.")
        # The exported file does not carry why frames are empty, so say it here.
        for reason in dict.fromkeys(frame["unavailableReason"] for _n, _l, folder in members
                                    for frame in json.loads((folder / "rig.json").read_text(encoding="utf-8"))["frames"]
                                    if frame.get("unavailableReason")):
            print(f"Note: {reason}", file=sys.stderr)
        first, source = scene["members"][0]["job"], scene["name"]
    elif target and (JOBS / target).is_dir() and Path(target).name == target:
        meta = JOBS / target / "meta.json"
        source = service.job_label(json.loads(meta.read_text(encoding="utf-8")).get("name") if meta.is_file() else None)
        members = [("P1", source, ownership.shown_folder(JOBS / target))] \
            if (JOBS / target / "rig.json").is_file() else []
        first = target
    else:
        sys.exit(f"No job, scene or motion.json file found: {target}")
    return members, JOBS / camera_service.camera_owner(JOBS, SCENES, first), source


def stored_folders():
    """[(folder with rig.json, its video)]: everything a motion.json may have been made from."""
    jobs = {p.parent: p.parent.name for p in JOBS.glob("*/rig.json")}
    for path in SCENES.glob("*.json"):
        try:
            scene = scene_store.load_scene(SCENES, path.stem)
            members = [(SCENES / f"{path.stem}.owned" / m["id"], m["job"]) for m in scene["members"]] if scene else []
        except (OSError, ValueError, KeyError, TypeError) as error:
            logging.warning("Skipping damaged scene %s (%s: %s)", path.name, type(error).__name__, error)
            continue
        jobs.update({folder: job for folder, job in members if (folder / "rig.json").is_file()})
    return [(folder, JOBS / camera_service.camera_owner(JOBS, SCENES, job) / service.VIDEO_FILE)
            for folder, job in sorted(jobs.items())]


def quality_target(target):
    """What the app's quality check of this job or scene looks at (clip2rig/web/motion_docs.py)."""
    members, camera_dir, name = resolve(target)
    scene = scene_store.load_scene(SCENES, target)
    first = scene["members"][0]["job"] if scene else target
    store = SCENES / f"{target}.quality" / "all" if scene else JOBS / target / "quality"
    return {"members": members, "camera_dir": camera_dir, "name": name, "store": store,
            "video": JOBS / first / "preview.mp4"}


def report_quality(target, output, smooth, fixed, scope):
    """Print the verdict and leave quality.json beside the exported file."""
    version = server_version()
    found = quality.state(quality_target(target), smooth, fixed, version, scope)
    Path(f"{output}.quality.json").write_text(json.dumps(quality.summary(found), ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    print(f"quality: {found['verdict']} ({found['label']})")
    if found.get("unchecked"):
        print(f"  {found['unchecked']}")


def server_version():
    """MOTION_VERSION of the app, without starting it."""
    text = (Path(__file__).resolve().parents[1] / "clip2rig" / "web" / "run_files.py").read_text(encoding="utf-8")
    return text.split('MOTION_VERSION = "', 1)[1].split('"', 1)[0]


def cmd_adopt(args):
    try:
        taken = quality_film.adopt(quality_target(args.target), args.motion, args.qa, args.film, server_version())
    except (OSError, ValueError, camera_service.NotSolved) as error:
        sys.exit(str(error))
    missed = [name for name, asked in (("qa", args.qa), ("film", args.film)) if asked and name not in taken]
    print(f"adopted: {', '.join(taken) or 'nothing'}")
    if missed:
        # a script must not count this as done: the app would show nothing
        sys.exit(f"not adopting {', '.join(missed)}: made from other data than the motion.json the app exports, "
                 "or by older code (run QA again or make the film again)")


def cmd_formats(_args):
    for key, adapter in service.registry().items():
        item = adapter.FORMAT
        print(f"{key:14s} {item['extension']:8s} {' + '.join(item['carries']):22s} {item['label']}")


def cmd_export(args):
    camera = False if args.no_camera else None
    try:
        extension = service.adapter_for(args.format).FORMAT["extension"]
        source = Path(args.target)
        if source.is_file():
            doc = service.measured_heads(schema.load(source), stored_folders())
            stem = source.name.removesuffix(".json").removesuffix(".motion")
            output = Path(args.out) if args.out else source.with_name(stem + extension)
            if output.resolve() == source.resolve():
                output = source.with_name(f"{stem}-export{extension}")
        else:
            members, camera_dir, name = resolve(args.target)
            include = service.wants_camera(service.adapter_for(args.format), camera,
                                           service.has_camera(camera_dir))
            doc = service.document(members, camera_dir, include, parse_level(args.smooth),
                                   args.bones or not args.stretch, name)
            output = Path(args.out) if args.out else Path(f"{args.target}-{args.format}{extension}")
        output.parent.mkdir(parents=True, exist_ok=True)
        made = service.convert(doc, args.format, output, camera,
                               on_report=lambda found: print(found.text()))
    except (OSError, ValueError, camera_service.NotSolved) as error:
        sys.exit(str(error))
    print(f"exported {made}")
    warning = service.export_notes(doc, args.format)
    if not source.is_file():
        warning = " ".join(filter(None, (warning, scene_store.damage_warning(SCENES))))
    if warning:
        print(f"WARNING: {warning}", file=sys.stderr)
    if source.is_file():
        print("quality: not checked (a loose motion.json file has no report)")
    else:
        report_quality(args.target, made, parse_level(args.smooth), args.bones or not args.stretch,
                       quality.content_scope(args.format, camera, doc["camera"] is not None))
    if doc["camera"] and camera is None:
        for shot in doc["camera"]["shots"]:
            if shot["kind"] in service.STILL_KINDS:
                why = "is a black screen or text" if shot["kind"] == "blank" else "has no solved camera"
                print(f"note: Shot {shot['index'] + 1} (frames {shot['start']}-{shot['end']}) "
                      f"{why}, the camera stands still.")


def main(argv=None):
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("formats").set_defaults(run=cmd_formats)
    export = sub.add_parser("export")
    export.add_argument("target", help="job id, scene id or motion.json file")
    export.add_argument("--format", required=True)
    export.add_argument("--no-camera", action="store_true")
    export.add_argument("--out")
    export.add_argument("--smooth", default=str(DEFAULT_SMOOTH), help="filter level, only for a job or scene")
    export.add_argument("--bones", choices=("foreshortened", "fixed", "measured"),
                        help="bone lengths (default: foreshortened; fixed: as on the picture; job or scene)")
    export.add_argument("--stretch", action="store_true", help="bones stretch with the video (job or scene)")
    export.set_defaults(run=cmd_export)
    adopt = sub.add_parser("adopt")
    adopt.add_argument("target", help="job id or scene id")
    adopt.add_argument("--qa", help="report folder of tools.rig_qa")
    adopt.add_argument("--motion", required=True, help="the motion.json the report and film were made from")
    adopt.add_argument("--film")
    adopt.set_defaults(run=cmd_adopt)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
