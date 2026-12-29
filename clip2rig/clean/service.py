"""Clean video for the web app, in two steps a person starts: find what would be
removed and show it, then remove it (clip2rig/clean/export.py).

Everything is in <job>/clean/. The job's own video is only read: rig and camera
keep reading it, the cleaned video is one more output.

  found.npz, found.json, found.jpg   what the last search found
  clean.mp4, report.json             the video without it
  state.json                         only while a step runs or after it failed
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from clip2rig import card, stop
from clip2rig.camera.tracks import read_frames
from clip2rig.clean import export, inpaint, regions
from clip2rig.pipeline import video_info

log = logging.getLogger(__name__)

STEPS = ("find", "remove")
FOLDER = "clean"
NEXT = "next"               # a step builds here: what there was stays until it has succeeded
VIDEO, PICTURE = "clean.mp4", "found.jpg"
SHOWN = 6                   # frames on the picture of what was found
TILE_WIDTH = 640
MARK = (0, 255, 255)        # BGR: the hatch over what would be removed
DIM = .3                    # brightness of everything that stays
FAILED = "Cleaning the video failed. Try again."
RESTARTED = "The server restarted while cleaning the video. Run it again."
NO_MODEL = "The server has no text removal model yet (see docs/clean.md)."
WAITING = "Waiting for its turn"
DOING = {"find": "Looking for logos, text and health bars", "remove": "Removing"}


class CleanBusy(RuntimeError):
    pass


class NothingFound(RuntimeError):
    pass


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(path, data):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    staged.replace(path)


def save_masks(path, spans, masks):
    packed = {f"m{index}": np.packbits(masks[index]) for index in masks}
    size = masks[next(iter(masks))].shape if len(masks) else (0, 0)
    np.savez_compressed(path, spans=[(s["start"], s["end"]) for s in spans], size=size, **packed)


def load_masks(path):
    """(spans, masks) as clean_video takes them."""
    with np.load(path) as data:
        height, width = (int(v) for v in data["size"])
        spans = [{"start": int(a), "end": int(b)} for a, b in data["spans"]]
        masks = regions.Masks()
        for name in data.files:
            if name.startswith("m"):
                bits = np.unpackbits(data[name], count=height * width)
                masks.add(int(name[1:]), bits.reshape(height, width).astype(bool))
    return spans, masks


def ranges(spans, masks):
    """Stretches of frames with something to remove."""
    found = []
    for index in sorted(masks):
        start, end = spans[index]["start"], spans[index]["end"]
        if found and found[-1]["end"] == start:
            found[-1]["end"] = end
        else:
            found.append({"start": start, "end": end})
    return found


def marked(frame, mask):
    """A copy with the masked part bright, hatched and outlined in white and black,
    and the rest dimmed: no scenery looks like that."""
    shown = (frame * DIM).astype(np.uint8)
    shown[mask] = frame[mask]
    unit = max(1, round(frame.shape[1] / 640))          # one pixel of the picture as shown
    y, x = np.indices(mask.shape)
    shown[mask & ((x + y) % (10 * unit) < 2 * unit)] = MARK
    outline, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(shown, outline, -1, (0, 0, 0), 6 * unit)
    cv2.drawContours(shown, outline, -1, (255, 255, 255), 2 * unit)
    return shown


def picture(video, info, spans, masks, stretches):
    """The middle frame of the longest stretches, what would be removed marked."""
    longest = sorted(stretches, key=lambda s: s["start"] - s["end"])[:SHOWN]
    wanted = sorted((s["start"] + s["end"]) // 2 for s in longest)
    index_of = lambda frame: next((i for i in masks                                      # noqa: E731
                                   if spans[i]["start"] <= frame < spans[i]["end"]), None)
    scale = min(1., TILE_WIDTH / info["width"])
    size = (round(info["width"] * scale), round(info["height"] * scale))
    tiles = []
    for number, frame in read_frames(video, info, [(n, n + 1) for n in wanted], (info["width"], info["height"])):
        frame = np.array(frame)
        index = index_of(number)
        if index is not None:
            frame = marked(frame, masks[index])
        tiles.append(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    if len(tiles) > 1 and len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    across = 1 if len(tiles) == 1 else 2
    return np.vstack([np.hstack(tiles[i:i + across]) for i in range(0, len(tiles), across)])


class CleanJobs:
    """Running steps of this process and the files they leave behind."""

    def __init__(self, find=regions.find, remove=export.clean_video):
        self.find, self.remove = find, remove
        self.lock = Lock()
        self.running = {}
        self.tickets = {}       # folder: what calls its step off

    def cancel(self, job_folder):
        """Call off the step of this video, waiting or under way; False without one."""
        folder = Path(job_folder) / FOLDER
        with self.lock:
            ticket = self.tickets.pop(str(folder), None)
            if ticket is None:
                return False
            ticket.set()
            self.running.pop(str(folder), None)
            (folder / "state.json").unlink(missing_ok=True)
        return True

    def start(self, job_folder, video, step, executor):
        """One step of one video. The executor is the app's GPU queue."""
        folder = Path(job_folder) / FOLDER
        with self.lock:
            if str(folder) in self.running:
                raise CleanBusy("This video is already being cleaned.")
            if step == "remove" and not (_read_json(folder / "found.json") or {}).get("ranges"):
                raise NothingFound("There is nothing to remove yet. Run find first.")
            self.running[str(folder)] = {"status": "running", "step": step, "progress": 0., "detail": WAITING}
            ticket = self.tickets[str(folder)] = stop.Ticket()
        try:
            folder.mkdir(exist_ok=True)
            _write_json(folder / "state.json", {"status": "running", "step": step})
            executor.submit(self._run, folder, Path(video), step, ticket)
        except Exception:
            with self.lock:
                self.running.pop(str(folder), None)
                self.tickets.pop(str(folder), None)
            raise

    def _report(self, folder, ratio, detail):
        stop.check()
        with self.lock:
            state = self.running.get(str(folder))
            if state:
                state.update(progress=round(min(.99, float(ratio)), 3), detail=detail)

    def _run(self, folder, video, step, ticket):
        try:
            if ticket.is_set():
                return
            self._report(folder, 0., DOING[step])
            with card.telling(lambda text: text and self._report(folder, 0., text)), stop.watching(ticket), \
                    card.one_budget():
                stage = "cuts" if step == "find" else "clean"    # only removing runs the fill network
                card.wait(stage)
                keep = card.again(stage, lambda: (self._find if step == "find" else self._remove)(folder, video))
            with self.lock:     # no cancel between the last look and the replacing
                if ticket.is_set():
                    return
                keep()
                (folder / "state.json").unlink(missing_ok=True)
                self.tickets.pop(str(folder), None)
                self.running.pop(str(folder), None)
        except stop.Stopped:
            pass
        except (Exception, card.CardBusy) as error:
            log.exception("Clean %s failed in %s", step, folder)
            message = NO_MODEL if isinstance(error, inpaint.Unavailable) else \
                str(error) if isinstance(error, card.CardBusy) else \
                card.blame() if card.out_of_memory(error) else FAILED
            _write_json(folder / "state.json", {"status": "error", "step": step, "error": message})
        finally:
            shutil.rmtree(folder / NEXT, ignore_errors=True)
            _free_gpu()
            with self.lock:     # one called off leaves alone what a newer step has put there
                if self.tickets.get(str(folder)) is ticket:
                    self.tickets.pop(str(folder))
                    self.running.pop(str(folder), None)

    @staticmethod
    def _room(folder):
        build = folder / NEXT
        shutil.rmtree(build, ignore_errors=True)
        build.mkdir(parents=True)
        return build

    def _find(self, folder, video):
        """Search; what it returns puts the result in place of the older one."""
        build = self._room(folder)
        info = video_info(video)
        # No .runtime/gpu.lock in the server: whoever holds it may be the one calling.
        spans, masks = self.find(video, info, progress=lambda ratio: self._report(folder, ratio, DOING["find"]))
        stretches = ranges(spans, masks)
        if stretches:
            save_masks(build / "found.npz", spans, masks)
            cv2.imwrite(str(build / PICTURE), picture(video, info, spans, masks, stretches))
        _write_json(build / "found.json", {"ranges": stretches, "fps": info["fps"], "frames": info["frameCount"]})

        def keep():     # the new files first, so that there is no moment without a result
            new = [name for name in ("found.npz", PICTURE, "found.json") if (build / name).exists()]
            for name in new:
                (build / name).replace(folder / name)
            for old in (VIDEO, "report.json", PICTURE, "found.npz"):
                if old not in new:
                    (folder / old).unlink(missing_ok=True)
        return keep

    def _remove(self, folder, video):
        """As _find, for the video without what was found."""
        build = self._room(folder)
        report = self.remove(video, build / VIDEO, find=lambda _v, _i: load_masks(folder / "found.npz"),
                             find_uses_gpu=False, lock=False,
                             progress=lambda ratio: self._report(folder, ratio, DOING["remove"]))
        _write_json(build / "report.json", {
            "underPeople": report.get("underPeople", {}).get("frameCount", 0), "frames": report["frames"],
            "times": report.get("times", {})})

        def keep():
            (build / VIDEO).replace(folder / VIDEO)
            (build / "report.json").replace(folder / "report.json")
        return keep

    def status(self, job_folder):
        folder = Path(job_folder) / FOLDER
        with self.lock:
            state = dict(self.running.get(str(folder)) or {})
        if not state:
            state = _read_json(folder / "state.json") or {}
            if state.get("status") == "running":
                state = {**state, "status": "error", "error": RESTARTED}
        found, report = _read_json(folder / "found.json"), _read_json(folder / "report.json")
        done = report is not None and (folder / VIDEO).is_file()
        stamp = (folder / "found.json").stat().st_mtime_ns if found else None
        return {"status": "complete" if done else "found" if found else "none", "step": None, "progress": 0.,
                "detail": None, "error": None, **state, "found": found, "report": report if done else None,
                "stamp": str(stamp) if stamp else None}


def _free_gpu():
    """Hand the card's memory back for the next job of this process."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

