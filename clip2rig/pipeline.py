"""Video preparation and two local paths to the same editable 2D Moho rig."""

from fractions import Fraction
from functools import lru_cache
import json
import logging
import math
import os
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
import sys
import tempfile
from time import perf_counter
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

from demo.compare_rig import EDGES, JOINTS, combine_tracks, make_joints
from demo.export_moho import (MIN_LENGTH, PROJECT_ENTRY, TEMPLATE, VERIFY_LIMIT, channel, hold_length, make_project,
                              read_project, verify)
from clip2rig import cadence, picture, stop, transitions, upload_input
from clip2rig.pose import head_point
from clip2rig.pose.joint_identity import consistent_sides
from clip2rig.interchange import place
from clip2rig.interchange.names import moho_bone_name
from clip2rig.motion import guess
from clip2rig.motion import reach
from clip2rig.motion.fixed_bones import fixed_rig
from clip2rig.motion.motion_cleanup import cleanup_human
from clip2rig.motion.motion_export import DEFAULT_ZOOM, moho_poses, setup_pose, video_framing
from clip2rig.motion.motion_filter import DEFAULT_SMOOTH
from clip2rig.export.moho_vector import (fade, mark_guesses, show_layer, size_head, steady_head, step_at,
                                           stick_figure)
from clip2rig.pose.pose_recovery import fill_torso, recover_poses
from clip2rig.tracking.memory import give_back
from clip2rig.tracking.pose_reading import decode_frames
from clip2rig.tracking.subject_tracking import track_subject

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / ".runtime"
MODELS = Path(os.environ.get("CLIP2RIG_MODELS", RUNTIME / "models"))
LOCOTRACK = Path(os.environ.get("CLIP2RIG_LOCOTRACK", RUNTIME / "locotrack"))

cv2.setNumThreads(2)
ENCODER_THREADS = 12
POSE_POINTS = {
    "nose": 0, "right_shoulder": 12, "left_shoulder": 11,
    "right_elbow": 14, "left_elbow": 13, "right_front_paw": 16, "left_front_paw": 15,
    "right_hip": 24, "left_hip": 23, "right_knee": 26, "left_knee": 25,
    "right_hind_paw": 28, "left_hind_paw": 27,
}
TRACKER = None
log = logging.getLogger(__name__)


def probe_media(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", *upload_input.OPTIONS, "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, check=True, text=True, timeout=upload_input.PROBE_SECONDS,
    )
    return json.loads(result.stdout)


def inspect_video(path, probe=None):
    probe = probe or probe_media(path)
    video = next((track for track in probe["streams"]
                  if track["codec_type"] == "video" and not track.get("disposition", {}).get("attached_pic")), None)
    if not video:
        raise ValueError("This file has no readable video stream.")
    audio = next((track for track in probe["streams"] if track["codec_type"] == "audio"), None)
    try:
        rate = Fraction(video["avg_frame_rate"])
        if rate <= 0:
            raise ValueError
    except (KeyError, ValueError, ZeroDivisionError):
        rate = Fraction(25)
    return video, audio, rate


def media_duration(video):
    try:
        return float(video.get("duration") or 0)
    except ValueError:
        return 0.


@lru_cache(maxsize=1)
def hardware_encoder():
    """NVENC when the container can reach an NVIDIA GPU's video engine."""
    if os.environ.get("CLIP2RIG_ENCODER", "auto") == "x264":
        return False
    probe = ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2",
             "-c:v", "h264_nvenc", "-f", "null", "-"]
    try:
        return subprocess.run(probe, capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def encoder_args():
    if hardware_encoder():
        # About 4x faster than x264 here and leaves the CPU free. Output is
        # reproducible on the same GPU and driver, not across machines. p3 is
        # 37% faster than p5 on a 1080p60 AV1 source (4.3 s vs 6.8 s per 30 s)
        # for a 3% larger file; below p3 the encoder is no longer the bottleneck.
        return ["-c:v", "h264_nvenc", "-preset", "p3", "-tune", "hq", "-rc", "vbr", "-cq", "19", "-b:v", "0"]
    return software_args()


def software_args():
    return ["-c:v", "libx264", "-threads", str(ENCODER_THREADS), "-preset", "veryfast", "-crf", "19"]


STANDARD_RATES = [Fraction(n, d) for n, d in (
    (12, 1), (15, 1), (24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1),
    (48, 1), (50, 1), (60000, 1001), (60, 1))]


def standard_rate(fps):
    """Cap at 60 and snap to the nearest broadcast rate within 0.2 %.
    Containers such as YouTube's VP9 report averages like 12763000/212929;
    resampling to that exact rate gives timestamps the MP4 muxer rejects
    ("pts/dts pair unsupported"), while 60000/1001 is the same 59.94 fps.
    Other rates are rounded to a thousandth."""
    fps = min(Fraction(fps), Fraction(60))
    nearest = min(STANDARD_RATES, key=lambda rate: abs(rate - fps))
    if abs(nearest - fps) / nearest < Fraction(2, 1000):
        return nearest
    return Fraction(round(fps * 1000), 1000)


KEYFRAME_SECONDS = .5
# TV, tape and old camcorder files hold two moments in every frame, which neither a
# joint nor a background point can follow. Only frames marked interlaced are touched.
DEINTERLACE = "bwdif=mode=send_frame:deint=interlaced"


def encode_command(source, output, audio, fps, hardware=None):
    """The ffmpeg call that makes a preview. `clip2rig.prepared` names a
    preview by it, so whatever changes the result belongs in it."""
    audio_codec = "copy" if audio and audio.get("codec_name") == "aac" else "aac"
    # x264 output depends on its thread count, so pin it: the same upload gives
    # the same preview on any machine. 12 threads is about 1.8x faster than the
    # old 2 and within 5% of automatic threading on 16 cores.
    # Tracking, review sheets and the agent queue read single frames out of
    # order. Each read decodes from the previous keyframe: with the encoders'
    # default 250-frame GOP a random 1080p read took 157 ms, with half-second
    # GOPs 60 ms, for a 2.4 % larger file.
    gop = max(1, round(fps * KEYFRAME_SECONDS))
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-progress", "pipe:1", "-nostats", *upload_input.OPTIONS,
        "-i", str(source),
        "-map", "0:V:0", "-map", "0:a:0?", "-vf", f"{DEINTERLACE},fps={fps},pad=ceil(iw/2)*2:ceil(ih/2)*2",
        *(software_args() if hardware is False else encoder_args()), "-g", str(gop), "-pix_fmt", "yuv420p",
        "-c:a", audio_codec,
        *upload_input.TIME_LIMIT, "-map_metadata", "-1", "-map_chapters", "-1",
        "-movflags", "+faststart", str(output),
    ]
    return command


def staging(output):
    """A new name beside `output`, with its suffix, so ffmpeg picks the same
    container and the finished file can be renamed over it."""
    output = Path(output)
    return output.with_name(f".{output.stem}-{uuid4().hex}{output.suffix}")


def film_cadence(source, video, fps):
    """(film rate, sections, frame of the file for each frame of the copy, what a
    person is told before deciding) when `source`, read at `fps`, repeats a slower
    film in a steady cadence, throughout, that a copy at the film's rate would
    keep in time; else None."""
    try:
        stored = Fraction(video.get("r_frame_rate") or 0)
        average = Fraction(video.get("avg_frame_rate") or 0)
    except (ValueError, ZeroDivisionError):
        return None
    # A variable rate or fields in one frame: repeats are not what they seem.
    if (fps < cadence.lowest_rate() or not average or abs(stored / average - 1) > Fraction(5, 1000)
            or video.get("field_order") not in (None, "unknown", "progressive")):
        return None
    wanted = cadence.looked_at(int(media_duration(video) * fps), fps)
    near, far, pictures = cadence.differences(source, f"{DEINTERLACE},fps={fps}", wanted)
    flags = cadence.classify(near, far)
    found = cadence.find(flags, fps)
    if not found:
        return None
    film, sections = found
    chosen = cadence.picks(flags, fps, film, sections)
    off = cadence.late(flags, fps, film, chosen)
    if off > cadence.LATE:      # a hard limit: not even asked
        log.info("A film rate of %s would put a picture %.0f ms off its time", float(film), off * 1000)
        return None
    asked = cadence.repeats(len(flags), fps, film, sections)
    new, moving = cadence.look(pictures, near, fps, asked)
    if 1 - new < cadence.MIXED:
        log.info("Not a film of %s throughout: %.0f%% of its repeats show something new", float(film), new * 100)
        return None
    told = {"fps": float(film), "repeated": round(float(asked.mean()) * (1 - new), 3),
            "moving": len(moving), "at": moving[:2]}
    return film, sections, chosen, told


def copy_command(source, output, probe, fps, note, hardware=None):
    """The encoder of a copy made from chosen frames, which arrive on stdin."""
    video, audio, _rate = inspect_video(source, probe)
    command = encode_command(source, output, audio, fps, hardware)
    # The sound keeps the offset it had against the picture.
    offset = float(video.get("start_time") or 0) - float(probe["format"].get("start_time") or 0)
    colour = []
    for option, key in (("-color_range", "color_range"), ("-colorspace", "color_space"),
                        ("-color_primaries", "color_primaries"), ("-color_trc", "color_transfer")):
        if video.get(key) not in (None, "unknown"):
            colour += [option, video[key]]
    return [
        "ffmpeg", "-nostdin", "-y", "-v", "error",
        *(["-itsoffset", f"{offset:.6f}"] if offset > .001 else []),
        "-f", "yuv4mpegpipe", "-i", "pipe:0", *upload_input.OPTIONS, "-i", str(source),
        "-map", "0:v:0", "-map", "1:a:0?",
        # From the codec to the end: as `encode_command` has it.
        *command[command.index("-c:v"):-1], *colour, "-metadata", f"comment={note}", str(output),
    ]


def write_at_film_rate(source, staged, probe, fps, found, progress, hardware=None):
    film, sections, chosen = found[:3]
    note = json.dumps({"cadence": {
        "originalFps": float(fps), "fps": float(film),
        "sections": [[int(first), round(phase, 3)] for first, phase in sections],
    }}, separators=(",", ":"))
    decode = ["ffmpeg", "-nostdin", "-v", "error", *upload_input.OPTIONS, "-i", str(source), "-map", "0:V:0", "-vf",
              f"{DEINTERLACE},fps={fps},pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p",
              "-f", "yuv4mpegpipe", "-"]
    encode = upload_input.within_disk(copy_command(source, staged, probe, film, note, hardware))
    cadence.rewrite(decode, encode, chosen, film, progress)


def add_note(video, note):
    """Put `note` into the file's comment; the streams are copied as they are."""
    noted = staging(video)
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video), "-map", "0", "-c", "copy",
                        "-metadata", f"comment={json.dumps(note, separators=(',', ':'))}",
                        "-movflags", "+faststart", str(noted)], check=True, capture_output=True)
        os.replace(noted, video)
    finally:
        noted.unlink(missing_ok=True)


def prepare_video(source, output, progress=lambda _ratio: None, film=False):
    """The working copy of `source`, at its own rate. Where it repeats a slower
    film, that rate is noted as a suggestion; only `film`, a person's choice,
    makes the copy at the film's rate."""
    probe = probe_media(source)
    video, audio, fps = inspect_video(source, probe)
    fps = standard_rate(fps)
    # The clock of a recorded or joined stream may jump, so its length is only known from the preview.
    clocked = probe["format"]["format_name"] in ("mpegts", "mpeg")
    seconds = 0 if clocked else media_duration(video) or media_duration(probe["format"])
    upload_input.check_size(seconds, video["width"], video["height"])
    # Never written in place: a preview can be hard linked into other jobs
    # (clip2rig.prepared), and writing into it would change theirs too.
    staged = staging(output)
    duration = media_duration(video)
    ticket = stop.current()

    def look():
        with stop.watching(ticket):
            return film_cadence(source, video, fps)

    def write(hardware=None):
        if film and found:
            write_at_film_rate(source, staged, probe, fps, found, progress, hardware)
        else:
            encode(upload_input.within_disk(encode_command(source, staged, audio, fps, hardware)), duration, progress)

    try:
        with ThreadPoolExecutor(max_workers=1) as beside:
            looking = beside.submit(look)
            # The copy at the file's rate does not wait for the look: they run side by side.
            found = looking.result() if film else None
            try:
                write()
            except subprocess.CalledProcessError:
                if not hardware_encoder():
                    raise
                # A card another program fills does not stop a video from being taken in.
                write(hardware=False)
            found = looking.result()
        upload_input.check_disk(staged.parent)
        upload_input.check_size(video_info(staged)["duration"])
        if found and not film:
            add_note(staged, {"filmRate": found[3]})
        os.replace(staged, output)
    finally:
        staged.unlink(missing_ok=True)
    return video_info(output)


def encode(command, duration, progress):
    # not a pipe: the errors of a damaged film fill it, and ffmpeg would wait for a reader
    with tempfile.TemporaryFile("w+", errors="replace") as errors, \
            subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, text=True) as process, \
            stop.child(process), upload_input.not_stalled(process) as moved:
        seen = {}
        for line in process.stdout:
            key, _, value = line.strip().partition("=")
            if key in ("frame", "out_time_us", "total_size") and seen.get(key) != value:
                seen[key] = value
                moved()
            if key == "out_time_us" and duration and value.isdigit():
                progress(min(.99, int(value) / 1e6 / duration))
        process.wait()
        stop.check()
        if process.returncode:
            errors.seek(0)
            raise subprocess.CalledProcessError(process.returncode, command, stderr=errors.read())


def video_info(path):
    probe = probe_media(path)
    video, audio, fps = inspect_video(path, probe)
    total = int(video.get("nb_frames") or 0)
    if not total:
        total = round(float(video.get("duration", 0)) * float(fps))
    if total <= 0:
        raise ValueError("The video has no valid frame.")
    try:    # written by prepare_video: "cadence" or "filmRate"
        note = json.loads(probe["format"].get("tags", {}).get("comment", "{}"))
        note = {key: note[key] for key in ("cadence", "filmRate") if key in note}
    except (ValueError, TypeError, AttributeError):
        note = {}
    return {
        "width": video["width"], "height": video["height"], "fps": float(fps),
        "frameCount": total, "duration": total / float(fps), "audio": audio is not None,
        **note,
    }


def human_pose(video, info, report):
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODELS / "pose_landmarker_full.task"),
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    joints = [*POSE_POINTS, "neck", "pelvis"]
    readings = []
    measured = []
    capture = cv2.VideoCapture(str(video))
    try:
        with vision.PoseLandmarker.create_from_options(options) as detector:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                idx = len(readings)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                    round(idx * 1000 / info["fps"]),
                )
                points = np.full((len(joints), 2), np.nan)
                valid = np.zeros(len(joints), dtype=bool)
                if result.pose_landmarks:
                    raw = result.pose_landmarks[0]
                    for j, label in enumerate(joints):
                        if label in POSE_POINTS:
                            point = raw[POSE_POINTS[label]]
                            points[j] = [point.x * info["width"], point.y * info["height"]]
                            valid[j] = point.visibility >= .45
                    for label, a, b in (("neck", "right_shoulder", "left_shoulder"),
                                        ("pelvis", "right_hip", "left_hip")):
                        j, first, second = [joints.index(k) for k in (label, a, b)]
                        points[j] = (points[first] + points[second]) / 2
                        valid[j] = valid[first] and valid[second]
                readings.append(points)
                measured.append(valid)
                if idx % 12 == 0:
                    report("pose", (idx + 1) / info["frameCount"], f"{idx + 1}/{info['frameCount']} frame")
    finally:
        capture.release()
    if len(readings) != info["frameCount"]:
        raise ValueError("Could not read all the video frames.")
    report("pose", 1., f"{len(readings)} frame")
    report("identity", 0.)
    points, visibility, changed = consistent_sides(np.array(readings), np.array(measured), joints)
    report("identity", 1., identity_detail(changed))
    indices = np.arange(len(points))
    if not np.any(visibility[:, joints.index("pelvis")]):
        raise ValueError("No whole person is visible in the video. For a character, choose LocoTrack and mark the joints.")
    for j in range(len(joints)):
        known = np.isfinite(points[:, j]).all(axis=1) & visibility[:, j]
        if not known.any():
            known = np.isfinite(points[:, j]).all(axis=1)
        if not known.any():
            raise ValueError("Some joints are missing to build the skeleton.")
        for axis in range(2):
            points[:, j, axis] = np.interp(indices, indices[known], points[known, j, axis])
    points[1:-1] = .16 * points[:-2] + .68 * points[1:-1] + .16 * points[2:]
    return [{
        joint: point_dict(points[i, j], "tracked" if visibility[i, j] else "inferred")
        for j, joint in enumerate(joints)
    } for i in range(len(points))]


def crop_for_marks(marks, info):
    points = np.array([point for row in marks.values() for point in row if point is not None])
    lower, upper = points.min(axis=0), points.max(axis=0)
    padding = np.maximum((upper - lower) * .32, 36)
    x1, y1 = np.maximum(np.floor(lower - padding), 0).astype(int)
    x2, y2 = np.minimum(np.ceil(upper + padding), [info["width"], info["height"]]).astype(int)
    return x1, y1, x2, y2


def read_window(capture, indices, crop):
    x1, y1, x2, y2 = crop
    capture.set(cv2.CAP_PROP_POS_FRAMES, indices[0])
    selected = set(indices)
    frames = []
    for i in range(indices[0], indices[-1] + 1):
        ok, frame = capture.read()
        if not ok:
            raise ValueError("Could not read the frames around the chosen mark.")
        if i in selected:
            resized = cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    return np.stack(frames)


def loco_model():
    global TRACKER
    import torch

    if TRACKER is None:
        sys.path.insert(0, str(LOCOTRACK / "locotrack_pytorch"))
        from models.locotrack_model import LocoTrack

        torch.set_num_threads(6)
        model = LocoTrack(model_size="small").eval()
        weights = torch.load(MODELS / "locotrack_small.ckpt", map_location="cpu", weights_only=True)
        model.load_state_dict({key.removeprefix("model."): value for key, value in weights["state_dict"].items()})
        TRACKER = model
    return TRACKER


def track_creature(video, info, anchors, report):
    import torch

    model = loco_model()
    count = info["frameCount"]
    crop = crop_for_marks(anchors, info)
    x1, y1, x2, y2 = crop
    ratios = np.array([(x2 - x1) / 256, (y2 - y1) / 256])
    origin = np.array([x1, y1])
    records = {}
    windows = list(range(0, count, 40))
    capture = cv2.VideoCapture(str(video))
    try:
        for n, start in enumerate(windows):
            end = min(start + 60, count - 1)
            queries = [(i, j, point) for i, row in anchors.items() if start <= i <= end
                       for j, point in enumerate(row) if point is not None]
            if not queries:
                continue
            frame_ids = sorted(set(range(start, end + 1, 2)) | {end} | {q[0] for q in queries})
            input_frames = (torch.from_numpy(read_window(capture, frame_ids, crop))[None].float() / 127.5) - 1
            local = [(frame_ids.index(i), *((np.array(point) - origin) / ratios)[::-1]) for i, _, point in queries]
            prompt = torch.tensor([local], dtype=torch.float32)
            with torch.inference_mode():
                output = model(input_frames, prompt, query_chunk_size=8)
            positions = output["tracks"][0].numpy() * ratios + origin
            visible = ((1 - output["occlusion"][0].sigmoid())
                       * (1 - output["expected_dist"][0].sigmoid()) > .5).numpy()
            for k, (seed, joint, _) in enumerate(queries):
                records.setdefault(f"{seed},{joint}", []).append({
                    "indices": frame_ids, "xy": positions[k], "visible": visible[k],
                })
            report("track", (n + 1) / len(windows), f"Window {n + 1}/{len(windows)}")
    finally:
        capture.release()

    tracked, visible = combine_tracks(records, anchors, count)
    return [{
        name: point_dict(
            value,
            ("tracked" if visible[i, JOINTS.index(name)] else "inferred") if name in JOINTS else "estimated",
        )
        for name, value in make_joints(pose).items()
    } for i, pose in enumerate(tracked)]


def point_dict(point, status):
    return {"x": round(float(point[0]), 3), "y": round(float(point[1]), 3), "status": status}


def identity_detail(changed):
    total = sum(changed.values())
    return f"Fixed {total} mislabelled arm or leg swaps" if total else "No mislabelled arms or legs"


def subject_pose(video, info, marks, report, reviewed_boxes=None, search_unmarked=True, opponent_marks=None, opponent_boxes=None,
                 held=None, closed=None):
    try:
        return _diagnosed_pose(video, info, marks, report, reviewed_boxes, search_unmarked, opponent_marks, opponent_boxes, held,
                               closed)
    finally:
        give_back()          # the server stays up: an idle one must not hold a job's memory


def _diagnosed_pose(video, info, marks, report, reviewed_boxes, search_unmarked, opponent_marks, opponent_boxes, held=None,
                    closed=None):
    from clip2rig.diagnostics import Diagnostics, enabled
    if not enabled():
        return _subject_pose(video, info, marks, report, reviewed_boxes, search_unmarked, opponent_marks, opponent_boxes, held,
                             closed)
    with Diagnostics(video, info["frameCount"]) as diag:
        result = _subject_pose(video, info, marks, report, reviewed_boxes, search_unmarked, opponent_marks, opponent_boxes, held,
                             closed)
        try:
            diag.write()
        except Exception:
            import logging
            logging.exception("Could not write diagnostics")
        return result


def _subject_pose(video, info, marks, report, reviewed_boxes=None, search_unmarked=True, opponent_marks=None, opponent_boxes=None,
                  held=None, closed=None):
    others = {}          # the other pose reader's reading where it saw the same body
    observations, sections, cuts, automatic, presence, boxes, disputed, yaws = track_subject(
        video, info, marks, MODELS, report, reviewed_boxes, search_unmarked, opponent_marks, opponent_boxes,
        others=others, held=held, closed=closed)
    head_point.save(Path(video).parent, observations)
    good = [reading is not None and reading["neck"][1] and reading["pelvis"][1]
            for reading in observations]
    if not any(first and second for first, second in zip(good, good[1:])):
        raise ValueError("No steady body found around the mark. Add a mark on a clearer frame.")

    # The exporter needs finite coordinates even on frames the preview hides.
    names = list(next(reading for reading in observations if reading is not None))
    last = next(reading for reading, reliable in zip(observations, good) if reliable)
    points = np.empty((len(observations), len(names), 2))
    valid = np.zeros((len(observations), len(names)), dtype=bool)
    inferred_reading = np.zeros_like(valid)
    for i, reading in enumerate(observations):
        if reading is not None:
            last = reading
        points[i] = [last[name][0] for name in names]
        valid[i] = [reading is not None and bool(reading[name][1]) for name in names]
        inferred_reading[i] = [reading is not None and reading[name][1] == "inferred" for name in names]
    breaks = [i == 0 or sections[i] != sections[i - 1] for i in range(len(observations))]
    report("identity", 0.)
    before = points.copy()
    # Frames FAB read (they carry a body yaw) are template skeletons: whole limbs only.
    template = [i in yaws for i in range(len(observations))]
    second = np.full(points.shape, np.nan)
    for i, reading in others.items():
        for j, name in enumerate(names):
            if name in reading and reading[name][1]:
                second[i, j] = reading[name][0]
    points, valid, changed = consistent_sides(points, valid, names, breaks, template, second)
    facing = side_aware_facing(yaws, before, points, names)
    started = perf_counter()
    capture = cv2.VideoCapture(str(video))
    try:
        recovered = recover_poses(lambda frames: decode_frames(capture, video, frames),
                                  points, valid, names, sections, info)
    finally:
        capture.release()
    filled = fill_torso(points, valid, recovered, names, sections, boxes, info["fps"])
    # A subject box without a reading means neither reader was on the subject:
    # optical flow and the box must not rebuild a skeleton there.
    for i in boxes:
        if observations[i] is None:
            valid[i] = recovered[i] = filled[i] = False
    report("identity", 1., f"{identity_detail(changed)} · followed joints again on {recovered.any(axis=1).sum()} frames, "
           f"inferred the body from the box on {filled.any(axis=1).sum()} frames ({perf_counter() - started:.2f}s)")
    # Neck and pelvis are midpoints, so they do not depend on side labels.
    # Frames where the two pose readers disagree keep their reading but are
    # marked: the clean-up trusts them little and labels them uncertain.
    poses = [{name: ({**point_dict(points[i, j], "inferred"),
                      "source": "optical_flow" if recovered[i, j] else "tracked_box"}
                     if recovered[i, j] or filled[i, j] else
                     {**point_dict(points[i, j], "inferred"), "source": "lying_torso"}
                     if inferred_reading[i, j] else
                     {**point_dict(points[i, j], "tracked" if valid[i, j] else "missing"),
                      **({"source": "disputed"} if i in disputed and valid[i, j] else {})})
              for j, name in enumerate(names)} for i in range(len(observations))]
    from clip2rig.diagnostics import current
    diag = current()
    if diag is not None:
        diag.finish(poses, sections, cuts, presence, boxes, disputed, getattr(diag, "sources", {}), observations)
    return poses, sections, cuts, automatic, presence, facing


def side_aware_facing(yaws, before, after, names):
    """Body yaw per frame, turned 180 degrees where the side relabelling swapped
    the shoulders: the 3D reading's left is then the exported right, so the
    body faces the other way relative to the exported skeleton."""
    left, right = names.index("left_shoulder"), names.index("right_shoulder")
    facing = []
    for i in range(len(before)):
        yaw = yaws.get(i)
        if yaw is not None and np.allclose(after[i, left], before[i, right]) \
                and not np.allclose(before[i, left], before[i, right]):
            yaw = (yaw + 360.) % 360. - 180.
        facing.append(None if yaw is None else round(float(yaw), 1))
    return facing


def _name_bones(layer, edges):
    """The words of motion.json, not the tracker's."""
    ends = [end for _start, end in edges]
    for bone, end in zip(layer["skeleton"]["bones"], ends):
        bone["name"] = moho_bone_name(end, ends)


def export_rig(folder, info, poses, method, sections=None, cuts=None, presence=None, facing=None, reviewed=None,
               ready=None, absent=None, cut_finder=None):
    """ready: called once the new files are built and checked, before they replace the old ones.
    absent: why nobody is rigged; no frame is then available and each says this.
    cut_finder: transitions.made_by() of the cuts; this process's if not given."""
    data = {
        "method": method, "fps": info["fps"], "width": info["width"], "height": info["height"],
        "bones": EDGES, **({"cuts": [int(c) for c in cuts]} if cuts else {}),
        "frames": [
            {"frame": i, "time_seconds": i / info["fps"], "joints": joints,
             **({"section": sections[i]} if sections is not None else {}),
             **({"subjectPresence": presence[i]} if presence is not None else {}),
             **({"facing": facing[i]} if facing is not None and facing[i] is not None else {}),
             **({"reviewed": reviewed[i]} if reviewed is not None and reviewed[i] else {}),
             **({"available": False, "unavailableReason": absent} if absent else {})}
            for i, joints in enumerate(poses)
        ],
    }
    if cut_finder is None and cuts is not None:
        cut_finder = transitions.made_by()
    if cut_finder:
        data["cutFinder"] = cut_finder
    area = picture.area(folder / "preview.mp4")        # black bars are not picture
    if area is not None and area != (0, 0, info["width"], info["height"]):
        data["picture"] = list(area)
    if any(not math.isfinite(p[axis]) for frame in data["frames"]
           for p in frame["joints"].values() for axis in ("x", "y")):
        raise ValueError("The skeleton holds invalid coordinates.")
    template = read_project(TEMPLATE)
    project, normalized, edges = make_project(data, template)
    project["comment"] = "2D motion exported by clip2rig"
    project["layers"][0]["name"] = "Video - Bones"
    _name_bones(project["layers"][0], edges)
    staged = folder / "skeleton.build"
    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(PROJECT_ENTRY, json.dumps(project, separators=(",", ":"), allow_nan=False))
    verify(staged, normalized, edges)
    json_staged = folder / "rig.build"
    json_staged.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    if ready:
        ready()
    staged.replace(folder / "skeleton.moho")
    json_staged.replace(folder / "rig.json")



def cleaned_motion(data, smooth=DEFAULT_SMOOTH, diag=None):
    """The stretch rig; of an answered clip, only as far as the answers reach."""
    made = _cleaned(data, smooth, diag)
    if not reach.answered(data):
        return made
    return reach.within_reach(made, _cleaned(reach.as_read(data), smooth, None), data)


def _cleaned(data, smooth, diag):
    if str(data.get("method", "")).startswith(("MediaPipe", "RTMPose")):
        return cleanup_human(data, smooth, diag=diag)
    return data


def served_motion(raw, smooth=DEFAULT_SMOOTH, diag=None):
    """The stretch rig for preview and export, carrying the fixed rig's doubted
    bones per frame so the web marks uncertain stretches in either view."""
    clean = _cleaned(raw, smooth, diag)
    if "quality" not in clean:
        return guess.mark(guess.place(head_point.attach(clean, raw)))
    hardened = fixed_rig(clean, smooth, raw=raw, within=False)     # its reach is taken below
    frames = [{**frame, "uncertain": fixed["uncertain"]} if fixed.get("uncertain") else frame
              for frame, fixed in zip(clean["frames"], hardened["frames"])]
    served = {**clean, "frames": frames, **({"hardening": hardened["hardening"]} if "hardening" in hardened else {})}
    served = guess.place(head_point.attach(served, raw))
    if reach.answered(raw):
        served = reach.within_reach(served, served_motion(reach.as_read(raw), smooth), raw)
    return guess.mark(served)


def _marked(data, edges):
    """(T, len(edges)): the bones of served motion drawn as a guess."""
    return np.array([[end in frame.get(guess.FIELD, ()) for _start, end in edges] for frame in data["frames"]], bool)


def _held(data):
    """place.held for the served motion of one job."""
    return place.visible_frames(data) & np.array([not f.get("available", True) for f in data["frames"]], bool)


def write_motion_project(data, output_path, fixed=False, vector=True, framing="video"):
    """framing applies to fixed bones: "video" puts the subject's distance into
    camera zoom keys so the render matches the video framing; "stage" keeps
    the character at one size with the camera still."""
    template = read_project(TEMPLATE)
    plain = head_point.with_bone(guess.unplaced(data))      # guesses set no proportion and no unit
    data = head_point.with_bone(data)
    zooms = None
    if fixed and framing == "video":
        normalized, zooms = video_framing(data)
        learnt = video_framing(plain)[0]
    else:
        normalized = moho_poses(data, fixed, plain)
        learnt = moho_poses(plain, fixed)
    setup = setup_pose(plain, learnt)
    normalized, head_sizes = steady_head(setup, normalized)
    project, poses, edges = make_project(data, template, setup, normalized)
    if zooms is not None:
        cameras = project.setdefault("animated_values", {})
        zoom = cameras.get("camera_zoom") or {"type": "Val", "interp": [{"im": 1, "v1": .1, "v2": .5, "in": 1, "h": 0, "s": False, "t": 0}]}
        # Key 0 is the setup frame; video frame k is key k + 1, like the bones.
        cameras["camera_zoom"] = channel(zoom, [DEFAULT_ZOOM, *[float(value) for value in zooms]])
    layer = project["layers"][0]
    _name_bones(layer, edges)
    if vector:
        # poses[0] is the setup pose the artwork is drawn in and bound to.
        layer["layers"] = stick_figure(layer, poses[0], edges)
        size_head(layer["layers"], head_sizes, {0, *data.get("cuts", ())})
        fade(layer["layers"], _marked(data, edges) | _held(data)[:, None])
    label = "Video - Bones (Fixed)" if fixed else "Video - Bones"
    layer["name"] = label
    show_layer(layer, place.visible_frames(data))
    project["comment"] = "2D motion exported by clip2rig"
    marked = _marked(data, edges)
    ends = [end for _start, end in edges]
    mark_guesses(project, [(layer, "", [(moho_bone_name(end, ends), a, b) for j, (_start, end) in enumerate(edges)
                                        for a, b in guess.ranges(marked[:, j])])], len(marked),
                 [("P1", a, b) for a, b in guess.ranges(_held(data))])
    if not vector:
        words = guess.summary([("P1", moho_bone_name(end, ends), a, b) for j, (_start, end) in enumerate(edges)
                               for a, b in guess.ranges(marked[:, j])], words=str)
        project["comment"] += f". {words}" if words else ""
    # Key k holds video frame k - 1: the last key before a cut is `cut`. Key 0 is the setup pose.
    held = {0, *data.get("cuts", ())}
    for bone in layer["skeleton"]["bones"]:
        for name in ("anim_pos", "anim_angle", "anim_scale"):
            step_at(bone[name], held)
    if zooms is not None:
        step_at(project["animated_values"]["camera_zoom"], held)
    if fixed and "lengthFactors" not in data["frames"][0]:
        for bone in layer["skeleton"]["bones"]:
            hold_length(bone, VERIFY_LIMIT / max(bone["length"], MIN_LENGTH))
    staged = Path(output_path).with_suffix(".build")
    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(PROJECT_ENTRY, json.dumps(project, separators=(",", ":"), allow_nan=False))
    verify(staged, poses, edges)
    staged.replace(output_path)
    return output_path


def export_fixed_moho(rig_path, output_path, smooth=DEFAULT_SMOOTH, framing="video"):
    raw = head_point.read_raw(rig_path)
    return write_motion_project(fixed_rig(cleaned_motion(raw, smooth), smooth, raw=raw), output_path,
                                fixed=True, framing=framing)
