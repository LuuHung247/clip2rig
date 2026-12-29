"""Write a video again with the masked pixels filled: same frames, size, rate and sound."""

import contextlib
import fcntl
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from clip2rig.pipeline import inspect_video, video_info
from clip2rig.tracking import frame_stream

from . import regions
from .inpaint import ROOT, Filler, load

GPU_LOCK = ROOT / ".runtime" / "gpu.lock"
CHUNK = 48                  # frames held, filled and written at a time
MARK_SHARE = .02            # of the masked pixels under a person before a frame is marked
CRF = "16"
THREADS = "2"
MATRICES = {"bt709": "bt709", "smpte170m": "smpte170m", "bt470bg": "bt470bg", "bt2020nc": "bt2020"}


@contextlib.contextmanager
def gpu_lock(wanted, times):
    """The lock every GPU job of this repository takes. The wait is counted
    apart from the work, and has no limit."""
    if not wanted:
        yield
        return
    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(GPU_LOCK, "a") as handle:
        started = perf_counter()
        fcntl.flock(handle, fcntl.LOCK_EX)
        times["lockWait"] += perf_counter() - started
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextlib.contextmanager
def timed(times, part):
    started = perf_counter()
    try:
        yield
    finally:
        times[part] += perf_counter() - started


def encoder_command(source, out, info, stream, rate, audio_codec="copy"):
    width, height = info["width"], info["height"]
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-framerate", str(rate), "-i", "-", "-i", str(source),
               "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1"]
    # The same matrix and tags back again, or colours shift.
    matrix = MATRICES.get(stream.get("color_space"))
    if matrix:
        command += ["-vf", f"scale=out_color_matrix={matrix}", "-colorspace", stream["color_space"]]
        for key, option in (("color_primaries", "-color_primaries"), ("color_transfer", "-color_trc")):
            if stream.get(key) not in (None, "unknown"):
                command += [option, stream[key]]
    pixels = "yuv420p" if width % 2 == 0 and height % 2 == 0 else "yuv444p"
    command += ["-c:v", "libx264", "-preset", "medium", "-crf", CRF, "-threads", THREADS,
                "-pix_fmt", pixels, "-c:a", audio_codec]
    return command + [str(out)]


def write(source, out, info, masks, spans, filler, times, progress=None):
    """Decode, fill, encode. Returns the number of frames written."""
    stream, audio, rate = inspect_video(source)
    keys = {frame: index for index in masks
            for frame in range(spans[index]["start"], spans[index]["end"])}
    codec = "copy"
    if audio and Path(out).suffix.lower() in (".mp4", ".m4v", ".mov") \
            and audio.get("codec_name") not in ("aac", "mp3", "ac3", "alac", "opus"):
        codec = "aac"
    command = encoder_command(source, out, info, stream, rate, codec)
    written = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as encoder:
        def flush(frames, numbers):
            nonlocal written
            with timed(times, "fill"):
                filler(frames, [keys.get(n) for n in numbers], masks)
            with timed(times, "encode"):
                for frame in frames:
                    encoder.stdin.write(frame.tobytes())
            written += len(frames)
            if progress:
                progress(min(1., written / max(1, info["frameCount"])))

        frames, numbers = [], []
        try:
            source_frames = frame_stream.frames(source, info["width"], info["height"], None)
            while True:
                with timed(times, "decode"):
                    number, frame = next(source_frames, (None, None))
                    if frame is None:
                        break
                    frames.append(np.array(frame))
                numbers.append(number)
                if len(frames) == CHUNK:
                    flush(frames, numbers)
                    frames, numbers = [], []
            if frames:
                flush(frames, numbers)
            with timed(times, "encode"):
                encoder.stdin.close()
                encoder.wait()
        except BrokenPipeError:
            pass
        except BaseException:
            encoder.kill()
            Path(out).unlink(missing_ok=True)
            raise
        error = encoder.stderr.read().decode(errors="replace")
    if encoder.returncode:
        Path(out).unlink(missing_ok=True)
        raise ValueError(f"ffmpeg could not write the video: {error.strip()[-500:]}")
    return written


def clean_video(source, out, mask_image=None, device=None, filler=None, detector=None,
                find=None, progress=None, lock=True, people=True, find_uses_gpu=True):
    """Returns a report: what was filled, how long each part took, and which
    frames had a person under it. find(video, info) -> (spans, {index: mask})
    is where the masks come from."""
    source, out = Path(source), Path(out)
    if source.resolve() == out.resolve():
        raise ValueError("The output video must differ from the original.")
    info = video_info(source)
    times = Counter()
    if mask_image is not None:
        find = lambda _video, info: regions.fixed(info, mask_image)    # noqa: E731
    with gpu_lock(lock and find_uses_gpu and mask_image is None, times), timed(times, "mask"):    # the cut finder
        spans, masks = (find or regions.find)(source, info)
    report = {"frames": info["frameCount"], "fps": info["fps"], "width": info["width"], "height": info["height"],
              "shots": len(spans), "maskedShots": len(masks), "changed": bool(masks)}
    out.parent.mkdir(parents=True, exist_ok=True)
    if not masks:
        shutil.copyfile(source, out)
        report["note"] = "No logo, text or health bar found: the original video is kept."
        report["times"] = dict(times)
        return report
    with timed(times, "people"):
        under = regions.under_people(source, info, spans, masks, detector) if people else {}
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # One lock over loading and filling: the model must not sit on the card while another job holds it.
    with gpu_lock(lock and filler is None and device == "cuda", times):
        if filler is None:
            with timed(times, "load"):
                filler = Filler(load(device), device)
        report["frames"] = write(source, out, info, masks, spans, filler, times, progress)
    marked = sorted(frame for frame, share in under.items() if share >= MARK_SHARE)
    report["times"] = {part: round(value, 2) for part, value in times.items()}
    report["masks"] = [{"start": spans[i]["start"], "end": spans[i]["end"],
                        "share": round(float(m.mean()), 4)} for i, m in sorted(masks.items())]
    report["underPeople"] = {
        "frames": marked, "frameCount": len(marked),
        "meanShare": round(float(np.mean([under[f] for f in marked])), 3) if marked else 0.,
        "note": "Counted over the person box: this area is painted over and may lose detail of the person.",
    }
    return report
