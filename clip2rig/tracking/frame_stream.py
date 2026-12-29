"""Fast sequential frame reading through an FFmpeg pipe.

OpenCV's FFmpeg backend took about 10 ms to deliver a 1080p frame here
(decode plus a full-size BGR conversion). An ffmpeg process piping raw
frames delivers the same frame in about 4.3 ms, runs in parallel with the
model that consumes it, and can shrink frames before the colour conversion
(0.9 ms per 48x27 thumbnail, against 9 ms through OpenCV).
"""

import shutil
import subprocess

import numpy as np

from clip2rig import stop


def available():
    return shutil.which("ffmpeg") is not None


def _ranges_filter(ranges):
    """FFmpeg select expression keeping frame numbers in sorted [start, end) ranges.
    A binary search: ffmpeg rejects a flat sum of about 100 terms."""
    if len(ranges) == 1:
        start, end = ranges[0]
        return f"between(n\\,{start}\\,{end - 1})"
    middle = len(ranges) // 2
    return (f"if(lt(n\\,{ranges[middle][0]})\\,{_ranges_filter(ranges[:middle])}"
            f"\\,{_ranges_filter(ranges[middle:])})")


def merge_ranges(indices, gap):
    """Contiguous ranges covering the indices, merging holes up to `gap` frames,
    since decoding a short hole is cheaper than starting a new range."""
    ranges = []
    for index in sorted(set(indices)):
        if ranges and index - ranges[-1][1] <= gap:
            ranges[-1][1] = index + 1
        else:
            ranges.append([index, index + 1])
    return [tuple(r) for r in ranges]


def frames(video, width, height, ranges, size=None, fps=None):
    """Yield (frame_index, BGR image) for every frame in the ranges, in order.
    size=(w, h) shrinks frames inside ffmpeg. fps lets ffmpeg jump to the first
    range instead of decoding up to it; only for constant frame rate videos."""
    out_w, out_h = size or (width, height)
    ranges = sorted(ranges) if ranges else None
    skipped = ranges[0][0] if ranges and fps else 0
    filters = []
    if ranges:
        shifted = [(start - skipped, end - skipped) for start, end in ranges]
        filters.append(f"select='{_ranges_filter(shifted)}'")
    if size:
        filters.append(f"scale={out_w}:{out_h}:flags=area")
    # Half a frame early, so rounding cannot drop the frame asked for.
    seek = ["-ss", f"{(skipped - .5) / fps:.6f}"] if skipped else []
    command = ["ffmpeg", "-nostdin", "-v", "error", *seek, "-i", str(video), "-map", "0:v:0"]
    if filters:
        command += ["-vf", ",".join(filters)]
    command += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    wanted = [index for start, end in ranges for index in range(start, end)] if ranges else None
    # Unlimited, FFmpeg holds the last picture back and decodes the video to its end to deliver it.  # same frames
    command[-1:-1] = ["-frames:v", str(len(wanted))] if wanted else []  # same frames
    bytes_per_frame = out_w * out_h * 3
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process, stop.child(process):
        try:
            position = 0
            while True:
                stop.check()
                data = process.stdout.read(bytes_per_frame)
                if len(data) < bytes_per_frame:
                    break
                index = wanted[position] if wanted is not None else position
                yield index, np.frombuffer(data, np.uint8).reshape(out_h, out_w, 3)
                position += 1
                if wanted is not None and position >= len(wanted):
                    break
        finally:
            process.kill()
    stop.check()     # a child killed to stop the run is no broken video
    if wanted is not None and position < len(wanted):
        raise ValueError("Could not read all the video frames.")
