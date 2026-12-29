"""The state of pointing at a person in a scene, and its check (routes)."""

import shutil

from flask import abort, make_response, request
import cv2

from clip2rig import picture as video_picture
from clip2rig import transitions
from clip2rig import review
from clip2rig.tracking.detectors import STRONG_SCORE, scored_boxes
from clip2rig.tracking import point_check, point_pictures, pointing
from clip2rig.tracking import cast, detectors
from clip2rig.pipeline import MODELS
from clip2rig.web import webapp, job_records, job_views, cast_scanning, camera_api, frames_api


def no_sure_answer(record, job, target):
    """Tracking with these anchors would replace the rig the job has by an empty one, and it is not that the
    member was answered "not there" in every shot."""
    return (not target and job_records.has_rig(job)
            and not pointing.absent_everywhere(record, pointing.pages(record["cuts"]), job["id"]))


def point_state(deck, record):
    """What is stored and not done yet, for the members of this scene."""
    waiting = set(pointing.pending(record, [job["id"] for _, job in deck.members]))
    # an answer that is held because it would empty a rig is not one to send again
    return {**job_views.corrected_joints(deck.members), "toCheck": list(pointing.unchecked(record)),
            "unrun": [member["id"] for member, job in deck.members if job["id"] in waiting and not no_sure_answer(
                record, job, pointing.anchors(job, record, pointing.person_absent(webapp.SCENES, job["id"]))[0])],
            "followUnchecked": record["follow"]}


def point_base(scene_id):
    return f"/api/scenes/{scene_id}/point"


def pointed_folder(deck, record):
    """Where the pictures of this shot list are; those of another are dropped."""
    folder = deck.folder / "point" / record["version"]
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.parent.iterdir():     # pictures of frames that are no longer these
        if old != folder and old.is_dir():
            shutil.rmtree(old, ignore_errors=True)
    return folder


def found_bodies(video, frames):
    """{frame: [box]} of the bodies the detector sees there; None when it is not installed."""
    try:
        detector = detectors.models(MODELS)[0]
    except (ValueError, ImportError):
        return None
    area, found = video_picture.area(video), {}
    capture = cv2.VideoCapture(str(video))
    try:
        for at in range(0, len(frames), 8):
            for frame, image in point_pictures._read(capture, frames[at:at + 8]).items():
                found[frame] = [[float(v) for v in box]
                                for box in scored_boxes(detector, image, STRONG_SCORE, area)[0]]
    finally:
        capture.release()
    return found


def in_pixels(row, media):
    return [row[1] * media["width"] / 100, row[2] * media["height"] / 100,
            row[3] * media["width"] / 100, row[4] * media["height"] / 100]


def check_rows(deck, record, waiting):
    """(rows of the pages, what is said of each shot) for the unchecked answers of `waiting` {shot: entries}."""
    media, cuts, fps = deck.members[0][1]["media"], record["cuts"], record.get("fps")
    names = {job["id"]: member["id"] for member, job in deck.members}
    wanted = {shot: point_pictures.shot_frames(cuts[shot], cuts[shot + 1], fps) for shot in waiting}
    found = found_bodies(deck.video(), sorted({f for frames in wanted.values() for f in frames}))
    def numbers(shot):
        """The boxes stored of a shot, as {(member, box)}."""
        return {(names[job], tuple(row[1:5])) for job in names
                for e in pointing._entries(record, job, (cuts[shot], cuts[shot + 1])) for row in e["rows"]}

    rows, said = [], {}
    for shot, frames in wanted.items():
        copy = next((other for other in (shot - 1, shot + 1) if 0 <= other < len(cuts) - 1
                     and point_check.copied(numbers(shot), numbers(other))), None)
        entries = {names[e["job"]]: e for job in names for e in pointing._entries(
            record, job, (cuts[shot], cuts[shot + 1]))}
        parts = {name: {row[0]: row for row in e.get("parts", ())} for name, e in entries.items()}
        little = [name for name, e in entries.items() if parts[name] and not e["rows"]]
        absent = [name for name, e in entries.items() if not e["rows"] and name not in little]
        screen = [name for name, e in entries.items() if e["screen"] and e["rows"]]
        unnamed, empty, tiles = {}, [], []
        off = {name: pointing.off_picture(e, fps) for name, e in entries.items()}
        for number, frame in enumerate(frames, 1):
            boxes = {name: in_pixels(row, media) for name, e in entries.items() for row in e["rows"]
                     if row[0] == frame}
            small = {name: in_pixels(rows_[frame], media) for name, rows_ in parts.items() if frame in rows_}
            no_body, others = point_check.warnings({**boxes, **small}, (found or {}).get(frame, []), media["height"])
            no_body = [name for name in no_body if name not in small]
            marked, same = {}, {}
            for box in others:
                name = f"?{len(unnamed) + 1}"
                unnamed[name] = {"frame": number, "box": [
                    round(v * 100 / size, 1) for v, size in zip(box, [media["width"], media["height"]] * 2)]}
                marked[name] = box
                if member := next((n for n, given in {**boxes, **small}.items() if point_check.same_body(given, box)), None):
                    same[name] = unnamed[name]["same"] = member
            empty += [f"{name} frame {number}" for name in no_body]
            tiles.append({"frame": frame, "number": number, "boxes": {**boxes, **small}, "empty": no_body, "unnamed": marked,
                          "same": same, "parts": [*small]})
        # a box is checked only where it is drawn: a frame the shot picture has not gets a tile of its own
        for frame in sorted({row[0] for found_ in off.values() for row in found_}):
            boxes = {name: in_pixels(row, media) for name, found_ in off.items() for row in found_ if row[0] == frame}
            tiles.append({"frame": frame, "number": f"+{frame}", "boxes": boxes, "empty": [], "unnamed": {},
                          "same": {}})
        title = " | ".join(filter(None, [
            f"shot {shot}", f"{', '.join(absent)}: not here" if absent else "",
            f"{', '.join(little)}: only a part" if little else "",
            f"{', '.join(screen)}: only on a screen" if screen else "",
            f"same boxes as shot {copy} - copied?" if copy is not None else ""]))
        for at in range(0, len(tiles), point_check.PER_ROW):
            rows.append({"shot": shot, "title": title, "frames": tiles[at:at + point_check.PER_ROW]})
        said[str(shot)] = {
            "code": pointing.code_of(waiting[shot]),
            "members": {name: [*pointing.numbered(e, fps), *([f"+{row[0]}", *row[1:]] for row in off[name])]
                        if e["rows"] else "only a part, not tracked" if name in little else "not here"
                        for name, e in sorted(entries.items())},
            "unnamed": unnamed, "noBody": empty, **({"copied": copy} if copy is not None else {})}
    return rows, said, found is not None


@webapp.app.get("/api/scenes/<scene_id>/point/check")
@frames_api.needs_card
def point_check_view(scene_id):
    """The agent's answers nobody has looked at yet, drawn on their frames, many shots to a page."""
    with cast.lock(webapp.SCENES / f"{scene_id}.cast"):
        deck = cast_scanning.cast_of(scene_id)
        if camera_api.busy(deck):
            return {"status": "running", "detail": "tracking", "pages": []}
        cuts = pointed_cuts(deck)
        if cuts is None:
            return {"status": "running", "detail": "cuts", "pages": []}
        media = deck.members[0][1]["media"]
        record = pointed_record(deck, cuts)
        pointing.save(deck.folder, record)
        every = pointing.unchecked(record)
        limit = max(1, min(request.args.get("limit", point_check.ROWS_PER_CALL, type=int), pointing.MOST_PER_CALL))
        taken, total = {}, 0
        for shot, entries in every.items():
            frames = {*point_pictures.shot_frames(cuts[shot], cuts[shot + 1], record.get("fps")),
                      *(row[0] for e in entries for row in e["rows"])}
            count = -(-len(frames) // point_check.PER_ROW)
            if taken and total + count > limit:
                break
            taken[shot], total = entries, total + count
        if not taken:
            return {"status": "ready", "version": record["version"], "pages": [], "shots": {}, "open": 0}
        folder = pointed_folder(deck, record)
        rows, said, detector = check_rows(deck, record, taken)
        references = pointing.references(deck.members, job_records.location)
        labels = {member["id"]: member["label"] for member, _ in deck.members}
        size, step = (media["width"], media["height"]), point_check.rows_per_page(media["width"], media["height"])
        pages, on, undrawn = [], {}, set()
        capture = cv2.VideoCapture(str(deck.video()))
        try:        # a page's frames at a time: a long film's would not fit in memory together
            images = point_pictures._read(capture, [mark["frame"] for m in references for mark in m["marks"]])
            people = [(m["id"], labels[m["id"]], [c.copy() for c in member_crops(m["marks"], images)])
                      for m in references]
            for number, at in enumerate(range(0, len(rows), step)):
                here, name = rows[at:at + step], f"check_{number:03d}.jpg"
                images = point_pictures._read(capture, [t["frame"] for row in here for t in row["frames"]])
                drawn = point_check.page(here, people, images, size)
                undrawn |= {str(row["shot"]) for row in here for t in row["frames"]
                            if t["boxes"] and t["frame"] not in images}
                cv2.imwrite(str(folder / name), drawn, [cv2.IMWRITE_JPEG_QUALITY, 80])
                tall, wide = drawn.shape[:2]
                for row in here:
                    on.setdefault(str(row["shot"]), set()).add(name)
                pages.append({"picture": f"{point_base(scene_id)}/{record['version']}/{name}", "size": [wide, tall],
                              "shots": sorted({row["shot"] for row in here}),
                              "tokens": round(wide * tall / point_check.TOKEN_PIXELS)})
        finally:
            capture.release()
        shown = {shot: {"code": s["code"], "unnamed": s["unnamed"], "pages": sorted(on[shot]),
                        **({"undrawn": True} if shot in undrawn else {})}
                 for shot, s in said.items()}
        if shown != cast._read(folder / "check.json", {}):
            cast._write(folder / "fetched.json", [])    # these are new pictures
            cast._write(folder / "check.json", shown)
        return {"status": "ready", "version": record["version"], "how": point_check.HOW, "pages": pages,
                "shots": said, "open": len(every), "detector": detector}


def member_crops(marks, images):
    """A member cut out at each of their marks, the largest first: the one most likely to be told apart."""
    area = lambda mark: (mark["box"][2] - mark["box"][0]) * (mark["box"][3] - mark["box"][1])     # noqa: E731
    return [point_check.crop(images[mark["frame"]], mark["box"]) for mark in sorted(marks, key=area, reverse=True)
            if mark["frame"] in images]


def pointed_record(deck, cuts):
    """The stored answers for this shot list."""
    video = deck.video()
    return pointing.load(deck.folder, cuts, deck.members[0][1]["media"],
                         ([frame for frame, _by in transitions.added(video)], transitions.removed(video)))


def pointed_cuts(deck):
    """The shot list of the video, or None while it is being found on the job line."""
    member, job = deck.members[0]
    cuts = review.job_cuts(job_records.location(job), job["media"])
    if cuts is None and (why := frames_api.search_shots(job)):
        abort(make_response({"error": why}, 500))
    return cuts
