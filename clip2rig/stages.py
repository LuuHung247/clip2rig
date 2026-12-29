"""Per-job pipeline stages: what runs, how far it got and how long it took."""

import re
import time

from clip2rig import stop

# "49/75 frames" or "49/75 new frames" in a detail: how far a pass over the frames is.
COUNTED = re.compile(r"(\d+)/(\d+) (?:new )?frame")
# Time left is not guessed from less than this.
TIMED_SECONDS = 5

LABELS = {
    "upload": "Upload video",
    "prepare": "Prepare video",
    "cuts": "Find cuts",
    "follow": "Follow person",
    "pose": "Read joints",
    "track": "Track joint points",
    "identity": "Fix left/right labels",
    "refine": "Fix joints around marks",
    "export": "Write rig and check Moho",
    "clean": "Clean and smooth",
    "moho": "Export Moho files",
}
# Weights approximate each stage's share of wall time, so overall progress
# moves at a steady pace. "subject": the stage times of the finished jobs here
# (26 Dec 2026, 40 runs): reading joints, mostly the 3D model, takes over twice
# as long as following the person; cutting is a few percent, the rest seconds.
PREPARE = (("upload", .25), ("prepare", .75))
PLANS = {
    "refine": (("refine", .50), ("export", .15), ("clean", .15), ("moho", .20)),
    "subject": (("cuts", .03), ("follow", .28), ("pose", .64), ("identity", .01),
                ("export", .01), ("clean", .01), ("moho", .02)),
    "human": (("pose", .82), ("identity", .03), ("export", .05), ("clean", .05), ("moho", .05)),
    "creature": (("track", .85), ("export", .05), ("clean", .05), ("moho", .05)),
}


def new_stage(key):
    return {"key": key, "label": LABELS[key], "status": "pending", "progress": 0.,
            "detail": None, "startedAt": None, "endedAt": None}


def snapshot(stages):
    return [dict(stage) for stage in stages or ()]


def count(stage, done, total, now):
    """Note a pass over the frames and, once it has gone on a while, the seconds it still needs."""
    since = stage.get("since")     # [when, how many then, of how many]
    if not since or since[2] != total or done < stage["count"][0]:
        stage["since"] = since = [now, done, total]
    stage["count"] = [done, total]
    took, made = now - since[0], done - since[1]
    stage["left"] = round(took / made * (total - done)) if made > 0 and took >= TIMED_SECONDS else None


class Stages:
    """Writes stage state into the shared job dict under the server lock."""

    def __init__(self, job, lock, plan, keep=()):
        self.job, self.lock, self.weights = job, lock, dict(plan)
        with lock:
            kept = [stage for stage in job.get("stages", []) if stage["key"] in keep]
            job["stages"] = kept + [new_stage(key) for key, _ in plan]

    def _find(self, key):
        return next(stage for stage in self.job["stages"] if stage["key"] == key)

    def report(self, key, ratio, detail=None):
        stop.check()
        now = time.time()
        with self.lock:
            stage = self._find(key)
            if stage["status"] == "pending":
                stage.update(status="running", startedAt=now)
            stage["progress"] = float(min(1., max(0., ratio)))
            if detail is not None:
                stage["detail"] = detail
                if counted := COUNTED.search(detail):
                    count(stage, int(counted[1]), int(counted[2]), now)
            if ratio >= 1:
                stage.update(status="done", endedAt=now)
            self.job["progress"] = min(.99, sum(
                self.weights[item["key"]] * item["progress"]
                for item in self.job["stages"] if item["key"] in self.weights
            ))

    def start(self, key, detail=None):
        self.report(key, 0., detail)

    def done(self, key, detail=None):
        self.report(key, 1., detail)

    def fail(self, message):
        now = time.time()
        with self.lock:
            for stage in self.job["stages"]:
                if stage["status"] == "running":
                    stage.update(status="error", detail=message, endedAt=now)
                elif stage["status"] == "pending":
                    stage["status"] = "skipped"
