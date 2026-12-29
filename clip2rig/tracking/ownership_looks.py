"""The looks of poses, kept beside a scene, so that an answer does not read the whole video again.

A look is made of the pixels of one video frame, one pose and the code that takes it. Each is
stored under a digest of exactly these, so a pose, a video or code that changed is not found and
is read again. Kept: what the last decision used, and every other stored look of a pose that is
still one of the members'.
"""

import hashlib
import io
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from clip2rig import atomic
from clip2rig.job_cache import video_key

log = logging.getLogger(__name__)
FILE = "looks.npz"
SHAPE = 8, 4, 4     # of one part's histogram (ownership.body_looks)
# Read once, with the code that runs: a change of any of these files makes every look another one.
CODE = b"".join(Path(__file__).with_name(name).read_bytes()
                for name in ("ownership.py", "ownership_rules.py", "ownership_looks.py"))


def source_digest(package):
    """One digest of every module of the package that decides something; web/ only serves what they decide."""
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        name = path.relative_to(package)
        if name.parts[0] != "web":
            digest.update(name.as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:16]


# The code of the package, as it was when this process took it in.
PACKAGE = source_digest(Path(__file__).resolve().parents[1])


def _stamp(path):
    try:
        found = path.stat()
    except OSError:
        return None
    return [path.name, found.st_ino, found.st_size, found.st_mtime_ns, found.st_ctime_ns]


def head_marks_inputs(job):
    """What the head marks of job are read from, as it is now: the code and the job's files."""
    read = [job / "rig.json", job / "head-marks.json", *sorted((job / "cache").glob("masks-v*.json")),
            *sorted((job / "diag").glob("**/*"))]
    return [PACKAGE, [_stamp(path) for path in read]]


def head_marks_made_of(inputs, written):
    """What a written file of head marks stands for: what it was read from and the file as it is now."""
    return json.dumps([inputs, _stamp(written)])


class KeptLooks:
    def __init__(self, folder, video):
        """video: the ownership.VideoFrames the looks are taken from."""
        self.path = Path(folder) / FILE
        made_of = [video_key(video.path), video.size, cv2.__version__]
        self.made_of = hashlib.sha256(CODE + repr(made_of).encode()).digest()
        self.damaged = False
        self.stored, self.used, self.members = self._load(), {}, {}

    def _load(self):
        try:
            with np.load(self.path) as arrays:
                keys, parts, hists = arrays["keys"].tolist(), arrays["parts"].tolist(), arrays["hists"]
            if hists.shape != (sum(len(names.split()) for names in parts), *SHAPE) or len(keys) != len(parts):
                raise ValueError("the arrays do not fit each other")
            found, at = {}, 0
            for key, names in zip(keys, parts):
                names = names.split()
                found[key] = {name: hists[at + i] for i, name in enumerate(names)}
                at += len(names)
            return found
        except FileNotFoundError:
            return {}
        except Exception as error:      # numpy, zipfile and zlib raise many kinds: each is only a miss
            log.warning("Unreadable %s (%s), the video is read again", self.path, type(error).__name__)
            self.damaged = True
            return {}

    def _key(self, member, t):
        digest = hashlib.sha256(self.made_of + repr((member.names, member.width)).encode())
        digest.update(member.points[t].tobytes() + member.seen[t].tobytes())
        return digest.hexdigest()

    def get(self, member, t):
        """The stored look of this pose on frame t, else None."""
        self.members[id(member)] = member
        key = f"{int(t)}:{self._key(member, t)}"
        found = self.stored.get(key)
        if found is not None:
            self.used[key] = found
        return found

    def put(self, member, t, look):
        self.used[f"{int(t)}:{self._key(member, t)}"] = look

    def save(self):
        for key, look in self.stored.items():
            t = int(key.split(":")[0])
            if key not in self.used and any(
                    t < len(m.points) and key == f"{t}:{self._key(m, t)}" for m in self.members.values()):
                self.used[key] = look       # an answer moves the frames compared, and the next may move them back
        if self.used.keys() == self.stored.keys() and not self.damaged:
            return
        hists = [hist for look in self.used.values() for hist in look.values()]
        packed = io.BytesIO()
        np.savez_compressed(packed, keys=np.array(list(self.used), dtype=str),
                            parts=np.array([" ".join(look) for look in self.used.values()], dtype=str),
                            hists=np.stack(hists) if hists else np.zeros((0, *SHAPE), np.float32))
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            atomic.write_bytes(self.path, packed.getvalue())
        except OSError:
            log.warning("Cannot keep %s", self.path, exc_info=True)
