"""Comparison film of one video: footage with the rig, the Moho file, the set
seen from outside and the camera numbers.

  python -m tools.scene_film SCENE|JOB|motion.json VIDEO OUT.mp4 [--from N --to N]
      [--camera camera.json] [--moho-mock FOLDER] [--no-audio]

The film reads motion.json and camera.json only. A scene or job id is first
turned into that document, the same one tools.motion exports. --from and --to
are video frame numbers, both included. Frames are streamed one at a time.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from clip2rig.camera import schema as camera_schema
from clip2rig.interchange import schema, service, quality_film
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH
from tools.scene_film_draw import COLOURS, BACKGROUND, HEIGHT, WIDTH, Film
from tools.scene_film_moho import MohoPanel, MockError
from tools.scene_film_world import Scene

ASPECT_TOLERANCE = .01


class FilmError(ValueError):
    pass


def document_of(target, camera=None):
    """The motion document of a motion.json file, scene or job; `camera` replaces its camera."""
    if Path(target).is_file():
        doc = schema.load(target)
    else:
        from tools.motion import resolve
        members, camera_dir, name = resolve(target)
        doc = service.document(members, camera_dir, service.has_camera(camera_dir), DEFAULT_SMOOTH, True, name)
    if camera:
        solved = camera_schema.validate(json.loads(Path(camera).read_text(encoding="utf-8")))
        doc = schema.validate({**doc, "camera": solved})
    return doc


def span_of(doc, first=None, last=None):
    """range of video frames for --from/--to (both included)."""
    first = 0 if first is None else first
    last = doc["frameCount"] - 1 if last is None else last
    if not 0 <= first <= last < doc["frameCount"]:
        raise FilmError(f"--from/--to must be within 0..{doc['frameCount'] - 1}.")
    return range(first, last + 1)


def footage(video, doc, span):
    """(frame number, picture) for every frame of the span, read in order: seeking
    by number is not exact in every container, reading is."""
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise FilmError(f"Could not open the video: {video}")
        for t in range(span.stop):
            if t < span.start:
                ok, picture = capture.grab(), None
            else:
                ok, picture = capture.read()
            if not ok:
                raise FilmError(f"The video has only {t} frames, the document has {doc['frameCount']}.")
            if picture is None:
                continue
            ratio = picture.shape[1] / picture.shape[0] / (doc["width"] / doc["height"])
            if abs(ratio - 1) > ASPECT_TOLERANCE:
                raise FilmError("The video's aspect differs from motion.json: is this the right video?")
            yield t, picture
    finally:
        capture.release()


def frames(film, pictures):
    for t, picture in pictures:
        yield film.compose(t, picture)


def _encoder(video, output, fps, span, audio):
    command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}",
               "-r", f"{fps:.6f}", "-i", "-"]
    if audio:
        command += ["-ss", f"{span.start / fps:.6f}", "-t", f"{len(span) / fps:.6f}", "-i", str(video),
                    "-map", "0:v", "-map", "1:a?", "-c:a", "aac"]
    command += ["-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(output)]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def write(film, video, output, span, audio=True, progress=None):
    doc = film.scene.doc
    output = Path(output)
    if output.resolve() == Path(video).resolve():
        raise FilmError("The output file is the same as the original video.")
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = output.with_name(f"{output.stem}.build.mp4")
    encoder = _encoder(video, staged, film.scene.fps, span, audio)
    try:
        for number, frame in enumerate(frames(film, footage(video, doc, span))):
            encoder.stdin.write(np.ascontiguousarray(frame).data)
            if progress and number % 25 == 0:
                progress(number / len(span), "Making the film")
        encoder.stdin.close()
        if encoder.wait():
            raise FilmError("ffmpeg could not write the video.")
        staged.replace(output)
    finally:
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        staged.unlink(missing_ok=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", help="motion.json file, scene id or job id")
    parser.add_argument("video")
    parser.add_argument("output")
    parser.add_argument("--from", dest="first", type=int, help="first frame (included)")
    parser.add_argument("--to", dest="last", type=int, help="last frame (included)")
    parser.add_argument("--camera", help="camera.json instead of the camera in the document")
    parser.add_argument("--moho-mock", help="folder of a mock Moho (moho_doc.py, moho_render.py), to draw the Moho panel")
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--progress", action="store_true", help="print PROGRESS lines for the app")
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    try:
        doc = document_of(args.target, args.camera)
        span = span_of(doc, args.first, args.last)
        moho = None
        # What is loaded now is what draws; the code on disk may change while it does.
        loaded = quality_film.film_record(args.moho_mock)
        if args.moho_mock:
            moho = MohoPanel(doc, args.moho_mock, COLOURS, BACKGROUND)
        report = (lambda ratio, detail: print(f"PROGRESS {ratio} {detail}", flush=True)) if args.progress else None
        made = write(Film(Scene(doc), moho), args.video, args.output, span, not args.no_audio, report)
        if args.first is None and args.last is None:
            # The app takes a film only with the version of the code that drew it (quality_film.adopt).
            quality_film.write_mark(made, args.moho_mock, loaded)
    except (OSError, ValueError, MockError, FilmError) as error:
        sys.exit(str(error))
    print(f"wrote {made}")


if __name__ == "__main__":
    main()
