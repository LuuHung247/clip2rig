"""Where one shot becomes the next: one list per video, made once and used by the
tracker, the camera, the checks, the film and the web. camera/cuts.py finds it.

It is kept beside the video of the job that made it, named by the video's content
and by the finder, and other jobs of the same video take it from there. A job run
again after the finder changed gets the new list; marks are frames of the video
and stay as they are."""

import contextlib
import fcntl
import hashlib
import inspect
import json
import logging
from pathlib import Path

from clip2rig import atomic, reading
from clip2rig.camera import continuity, cuts, travel, views
from clip2rig.job_cache import PREVIEW, video_key
from clip2rig.tracking import frame_stream

log = logging.getLogger(__name__)

def _reading(function):
    """The source of the frame reader, less its lines marked "# same frames": they change how long reading
    takes, not what is read, and a list stored without them stays good."""
    return "".join(line for line in inspect.getsource(function).splitlines(keepends=True)
                   if not line.rstrip().endswith("# same frames"))


# Taken at import: the file on disk can change under a running server, and the
# list it saves is still that of the code it loaded.
# The package's former name is hashed in place of today's: lists stored before the rename stay good.
CODE = hashlib.sha256("".join([*map(inspect.getsource, (cuts, views, travel, continuity)),
                               _reading(frame_stream.frames)]).replace("clip2rig", "rig_studio").encode()).hexdigest()


def made_by():
    """Which finder a list is made by here: "network", or "rules" when the cut
    network is missing, and dissolves and fast cuts may be missed."""
    try:
        cuts.network()
        return "network"
    except cuts.Unavailable:
        return "rules"


def finder(fps):
    """A name for everything besides the picture that decides the list."""
    from clip2rig.prepared import ffmpeg_build

    network = made_by() == "network"
    raw = json.dumps([CODE, fps, network, ffmpeg_build() if frame_stream.available() else None])
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def _stored(path, count):
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
        if kept["count"] != count:
            return None
        return [(int(a), int(b)) for a, b in kept["found"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None         # none yet, deleted while we look, or damaged


@contextlib.contextmanager
def _alone(folder):
    """The tracker and the camera of a new job ask at once: the second waits."""
    with open(folder / "transitions.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        yield


def _file_of(video, info):
    return f"transitions-d{finder(info['fps'])}-{video_key(video)}.json"


def _kept(video, name, count):
    """The stored list of a job's video, its own or that of a job of the same video."""
    found = _stored(video.parent / "cache" / name, count)
    if found is not None:
        return found
    beside = (_stored(path, count) for path in video.parent.parent.glob(f"*/cache/{name}"))
    return next((kept for kept in beside if kept is not None), None)


ADDED = "shot_changes"      # beside the jobs: shot changes somebody said the finder missed, one file per video


def _place(video):
    """The file of this video's changes, named by its content: every job of the video reads the same."""
    video = Path(video)
    return video.parent.parent.parent / ADDED / f"{video_key(video)}.json"


def _read_hand(path):
    """Raises reading.Unreadable or Damaged: a file that is there is never taken for empty, so it is never
    written over, and only its own video is stopped."""
    kept = reading.answers(path, {})
    try:
        return ([{"frame": int(c["frame"]), "by": str(c["by"]), "saw": str(c.get("saw", ""))}
                 for c in kept.get("added", [])], [int(frame) for frame in kept.get("removed", [])])
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise reading.Damaged(path) from error


def _hand(video):
    video = Path(video)
    if not (video.parent.parent.parent / ADDED).is_dir() or not video.is_file():
        return [], []       # nothing was ever said: no need to read the video's content
    return _read_hand(_place(video))


def said(video):
    """[{frame, by, saw}] of the shot changes said by hand for this job's video."""
    return _hand(video)[0]


def added(video):
    """[(frame, by)] of them."""
    return [(change["frame"], change["by"]) for change in said(video)]


def removed(video):
    """Frames where a change was added and taken back: a rig tracked in between still cuts there."""
    return set(_hand(video)[1])


@contextlib.contextmanager
def _changing(video):
    """(path, changes, removed) with nobody else reading to write meanwhile."""
    path = _place(video)
    path.parent.mkdir(exist_ok=True)
    with _alone(path.parent):
        yield (path, *_read_hand(path))


def _keep(path, changes, gone):
    atomic.write_text(path, json.dumps({"added": sorted(changes, key=lambda c: c["frame"]), "removed": sorted(gone)}))


def add_change(video, frame, by, saw=""):
    """The scene changes at `frame`, the first of the new one: kept with the video, whatever finder runs.
    A person's word over an agent's makes it a person's."""
    with _changing(video) as (path, changes, gone):
        old = next((c for c in changes if c["frame"] == frame), None)
        if old is None or by == "user" != old["by"]:
            changes = [c for c in changes if c["frame"] != frame] + [{"frame": int(frame), "by": by, "saw": saw}]
        _keep(path, changes, set(gone) - {frame})


def remove_change(video, frame):
    """Take an added change back. Who may is for the caller to say."""
    with _changing(video) as (path, changes, gone):
        _keep(path, [c for c in changes if c["frame"] != frame], {*gone, int(frame)})


def _with_added(video, found, count):
    hand = [(frame, frame) for frame, _by in added(video)
            if 0 < frame < count and not any(a <= frame <= b for a, b in found)]
    return sorted([*found, *hand]) if hand else found


def stored_starts(video, info):
    """shot_starts if the list is already made, else None. Reads only."""
    video, count = Path(video), info["frameCount"]
    found = _kept(video, _file_of(video, info), count)
    return None if found is None else _starts(_with_added(video, found, count), count)


def find(video, info, progress=None):
    """[(first mixed frame, first clean frame)] in order; equal numbers are a hard cut."""
    video, count = Path(video), info["frameCount"]
    if video.name != PREVIEW:           # not a job: nothing to share with
        return [(int(a), int(b)) for a, b in cuts.find_transitions(video, info, progress)]
    name = _file_of(video, info)
    folder = video.parent / "cache"
    folder.mkdir(exist_ok=True)
    with _alone(folder):
        found = _stored(folder / name, count)
        if found is None:
            found = _kept(video, name, count)
            if found is None:
                found = [(int(a), int(b)) for a, b in cuts.find_transitions(video, info, progress)]
            try:
                atomic.write_text(folder / name, json.dumps({"count": count, "found": found}))
            except OSError:     # it only saves later readers the time
                log.warning("Could not keep the shot changes of %s", video.parent, exc_info=True)
    return _with_added(video, found, count)


def spans_of(found, count):
    """[(start, end, in, out)]: shots meet in the middle of the mixed frames; the
    first `in` and last `out` frames of a shot are mixed."""
    starts, halves = [0], [(0, 0)]                # (mixed before, mixed after) each boundary
    for a, b in found:
        middle = (a + b) // 2
        if starts[-1] < middle < count:
            starts.append(middle)
            halves.append((max(0, middle - a), max(0, b - middle)))
    starts.append(count)
    halves.append((0, 0))
    spans = []
    for k, (start, end) in enumerate(zip(starts, starts[1:])):
        lead = min(halves[k][1], end - start)
        spans.append((start, end, lead, min(halves[k + 1][0], end - start - lead)))
    return spans


def shot_starts(video, info, progress=None):
    """[0, first frame of every further shot ..., frame count]."""
    return _starts(find(video, info, progress), info["frameCount"])


def _starts(found, count):
    return [*(span[0] for span in spans_of(found, count)), count]
