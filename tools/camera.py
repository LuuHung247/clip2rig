"""Camera of any video from a shell, no rig job and no server needed.

  python -m tools.camera solve VIDEO|JOB [--mode auto|planar|3d] [--out DIR] [--formats moho,glb]
  python -m tools.camera export camera.json --format moho [--shot N] [--out FILE]
  python -m tools.camera apply camera.json MINE.moho --shot N [--at FRAME] [--out FILE]
  python -m tools.camera check camera.json VIDEO out.mp4

apply puts the move of one shot into a copy of an animation you already have;
export --shot N writes it for any other tool. Both take --frames (new length),
--strength (.5 is half the move, 2 twice) and --mirror.

A bare video is first normalised to DIR/preview.mp4 (constant frame rate, the
same as an upload); frame numbers in camera.json count that file, so give it to
`check`. check draws the solved camera back onto the footage: a grid that
slides against the background is a wrong camera.
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from clip2rig.interchange import readback
from clip2rig.camera import geometry, reuse, schema, service
from clip2rig.camera.export import moho_apply
from clip2rig.camera.extract import MODES, extract_camera
from clip2rig.camera.gravity import trusted_up
from clip2rig.pipeline import RUNTIME, prepare_video, video_info

JOBS, SCENES = RUNTIME / "jobs", RUNTIME / "scenes"
GRID_COLOR, AXIS_COLOR, POINT_COLOR = (80, 230, 80), (60, 200, 255), (255, 120, 255)
LINE_SAMPLES = 80
GROUND_PERCENTILE = 5       # the floor is under nearly every static point


def shot_rows(doc):
    fps = doc["fps"]
    yield "shot  frames           seconds        kind      confidence err px   inlier  motion px     description"
    for shot in doc["shots"]:
        quality = shot["quality"]
        value = lambda key: "-" if quality.get(key) is None else f"{quality[key]:.2f}"  # noqa: E731
        labels = shot["description"] or {}
        words = ", ".join(str(v) for v in labels.values() if isinstance(v, str)) or "-"
        yield (f"{shot['index']:4d}  {shot['start']:6d}-{shot['end']:<8d}  "
               f"{shot['start'] / fps:6.2f}-{shot['end'] / fps:<6.2f}  {shot['kind']:8s}  {shot['confidence']:7s}  "
               f"{value('residualPx'):>9s}  {value('inliers'):>6s}  {value('motionPx'):>12s}  {words}")
        for warning in shot["warnings"]:
            yield f"      ! {warning}"


def locate(target, out):
    """(video, info, rigs, out folder) of a job id or a video file."""
    job = JOBS / target
    if not Path(target).is_file() and (job / "preview.mp4").is_file():
        mates = service.scene_mates(SCENES, target)
        return (job / "preview.mp4", video_info(job / "preview.mp4"),
                service.load_rigs(JOBS / mate for mate in mates), Path(out) if out else job)
    source = Path(target).expanduser()
    if not source.is_file():
        sys.exit(f"No video or job found: {target}")
    folder = Path(out) if out else Path(f"{source.stem}-camera")
    folder.mkdir(parents=True, exist_ok=True)
    preview = folder / "preview.mp4"
    if source.resolve() == preview.resolve():
        return preview, video_info(preview), [], folder
    print(f"preparing video -> {preview}", flush=True)
    return preview, prepare_video(source, preview), [], folder


def printer():
    shown = [None]

    def report(ratio, detail=None):
        if detail and detail != shown[0]:
            shown[0] = detail
            print(f"{ratio * 100:5.1f}%  {detail}", flush=True)
    return report


def write_export(doc, key, shot, output, formats):
    try:
        made = service.export_document(doc, key, output, shot, formats)
    except ValueError as error:
        sys.exit(str(error))
    print(f"exported {made}")


def cmd_solve(args):
    wanted = [key for key in (args.formats or "").split(",") if key]
    formats = readback.checked_cameras(service.registry()) if wanted else {}
    unknown = [key for key in wanted if key not in formats]
    if unknown:
        sys.exit(f"There is no format {', '.join(unknown)}. Choose one of: {', '.join(formats)}.")
    video, info, rigs, folder = locate(args.target, args.out)
    folder.mkdir(parents=True, exist_ok=True)
    doc = extract_camera(video, info, rigs=rigs, mode=args.mode, progress=printer())
    schema.save({**doc, "solvedFrom": service.solved_from(video, rigs, args.mode)},
                folder / service.CAMERA_FILE)
    (folder / service.STATE_FILE).unlink(missing_ok=True)
    print("\n".join(shot_rows(doc)))
    print(f"camera: {folder / service.CAMERA_FILE}\nvideo:  {video}")
    for key in wanted:
        write_export(doc, key, None, folder / service.export_name(key, None, formats), formats)


def load_camera(path):
    try:
        return schema.load(path)
    except (OSError, ValueError) as error:
        sys.exit(f"Could not read {path}: {error}")


def cmd_apply(args):
    doc, source = load_camera(args.camera), Path(args.project)
    output = Path(args.out) if args.out else source.with_name(f"{source.stem}-camera{args.shot}.moho")
    try:
        made = moho_apply.apply_file(doc, args.shot, source, output, at=args.at, frames=args.frames,
                                     strength=args.strength, mirror=args.mirror)
    except ValueError as error:
        sys.exit(str(error))
    print(f"attached shot {args.shot} to {made}\nthe original file is unchanged: {source}")


def cmd_export(args):
    doc = load_camera(args.camera)
    formats = readback.checked_cameras(service.registry())
    if args.format not in formats:
        sys.exit(f"There is no format '{args.format}'. Choose one of: {', '.join(formats)}.")
    output = Path(args.out) if args.out else \
        Path(args.camera).parent / service.export_name(args.format, args.shot, formats)
    if args.frames or args.fps or args.strength != 1 or args.mirror:
        if args.shot is None:
            sys.exit("To change length or strength or to mirror, choose one shot with --shot.")
        try:
            doc = reuse.adapt(doc, args.shot, args.frames, args.fps, args.strength, args.mirror)
        except ValueError as error:
            sys.exit(str(error))
        args.shot = 0
    write_export(doc, args.format, args.shot, output, formats)


# ---- proof video -----------------------------------------------------------

def ground_lines(shot):
    """World polylines (samples, 3) with a colour: the ground under a 3D shot,
    the reference plane itself for 2D ones (that is what their camera holds)."""
    if shot["kind"] in ("planar", "static"):
        first, second, origin = np.eye(3)[0], np.eye(3)[1], np.zeros(3)
    else:
        up = trusted_up(shot)
        up = np.array([0., 1., 0.]) if up is None else up
        forward = np.array([0., 0., 1.]) if abs(up[2]) < .9 else np.array([1., 0., 0.])
        first = np.cross(up, forward)
        first /= np.linalg.norm(first)
        second = np.cross(first, up)
        points = np.array(shot["points"], float).reshape(-1, 3)
        height = np.percentile(points @ up, GROUND_PERCENTILE) if len(points) else -1.
        height = min(height, np.dot(shot["frames"][0]["position"], up) - .2)
        origin = up * height
    steps = np.linspace(-4, 4, 17)
    along = np.linspace(-4, 4, LINE_SAMPLES)[:, None]
    for offset in steps:
        for a, b in ((first, second), (second, first)):
            yield origin + along * a + offset * b, AXIS_COLOR if offset == 0 else GRID_COLOR


def to_pixels(points, camera, width, height):
    screen = geometry.project(points, camera["position"], camera["rotation"], camera["fovY"])
    return geometry.screen_to_pixels(screen, width, height)


def draw_frame(image, shot, camera, lines):
    height, width = image.shape[:2]
    near = lambda p: np.isfinite(p).all() and -width < p[0] < 2 * width and -height < p[1] < 2 * height  # noqa: E731
    for points, color in lines:
        pixels = to_pixels(points, camera, width, height)
        for a, b in zip(pixels[:-1], pixels[1:]):
            if near(a) and near(b):
                cv2.line(image, tuple(a.astype(int)), tuple(b.astype(int)), color, 1, cv2.LINE_AA)
    if shot["points"]:
        for p in to_pixels(shot["points"], camera, width, height):
            if near(p):
                cv2.circle(image, tuple(p.astype(int)), 2, POINT_COLOR, -1, cv2.LINE_AA)


def label(image, shot, frame, camera):
    text = f"frame {frame}  shot {shot['index']}  {shot['kind']}  conf={shot['confidence']}"
    residual = shot["quality"].get("residualPx")
    if residual is not None:
        text += f"  res={residual}px"
    if camera is not None and not camera["valid"]:
        text += "  FRAME INVALID"
    scale = max(.4, image.shape[0] / 1000)
    origin = (10, int(30 * scale) + 6)
    # A shifted shadow of the same thickness: glyph widths change with thickness.
    for shift, color in ((2, (0, 0, 0)), (0, (255, 255, 255))):
        cv2.putText(image, text, (origin[0] + shift, origin[1] + shift), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    color, 1, cv2.LINE_AA)


def proof_frames(doc, video):
    width, height = doc["width"], doc["height"]
    capture = cv2.VideoCapture(str(video))
    try:
        for shot in doc["shots"]:
            lines = list(ground_lines(shot)) if shot["frames"] else []
            for frame in range(shot["start"], shot["end"]):
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f"The video ends at frame {frame}, camera.json needs {doc['frameCount']}.")
                if image.shape[1::-1] != (width, height):
                    image = cv2.resize(image, (width, height))
                camera = shot["frames"][frame - shot["start"]] if shot["frames"] else None
                if camera:
                    draw_frame(image, shot, camera, lines)
                label(image, shot, frame, camera)
                yield image
    finally:
        capture.release()


def check_video(doc, video, output):
    size = f"{doc['width']}x{doc['height']}"
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", size,
               "-r", str(doc["fps"]), "-i", "pipe:0", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for image in proof_frames(doc, video):
            process.stdin.write(image.tobytes())
        process.stdin.close()
    if process.returncode:
        raise ValueError(f"ffmpeg error {process.returncode}")


def cmd_check(args):
    try:
        doc = schema.load(args.camera)
        count = video_info(args.video)["frameCount"]
        if count != doc["frameCount"]:
            print(f"note: the video has {count} frames, camera.json has {doc['frameCount']}; "
                  "use the preview.mp4 that was solved.")
        check_video(doc, args.video, args.output)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Could not make the check video: {error}")
    print(f"check video: {args.output}")


def main(argv=None):
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    solve = sub.add_parser("solve")
    solve.add_argument("target", help="video file or job id")
    solve.add_argument("--mode", default="auto", choices=MODES)
    solve.add_argument("--out")
    solve.add_argument("--formats", help="export right away, for example moho,glb")
    solve.set_defaults(run=cmd_solve)
    export = sub.add_parser("export")
    export.add_argument("camera")
    export.add_argument("--format", required=True)
    export.add_argument("--shot", type=int)
    export.add_argument("--out")
    export.add_argument("--fps", type=float, help="frames per second of the animation that will use it")
    export.set_defaults(run=cmd_export)
    put = sub.add_parser("apply")
    put.add_argument("camera")
    put.add_argument("project", help="an existing .moho file; the original is not changed")
    put.add_argument("--shot", type=int, required=True)
    put.add_argument("--at", type=int, default=1, help="Moho frame where the camera move starts")
    put.add_argument("--out")
    put.set_defaults(run=cmd_apply)
    for command in (export, put):
        command.add_argument("--frames", type=int, help="new length; by default the same number of seconds")
        command.add_argument("--strength", type=float, default=1.)
        command.add_argument("--mirror", action="store_true", help="flip left and right")
    check = sub.add_parser("check")
    check.add_argument("camera")
    check.add_argument("video")
    check.add_argument("output")
    check.set_defaults(run=cmd_check)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
