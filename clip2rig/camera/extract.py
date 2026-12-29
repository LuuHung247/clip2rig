"""Camera of a whole video: pick the simplest model that explains each shot.

Every shot is solved on its own. The 2D solve runs first; 3D is only tried when
2D does not explain the background within the tracking noise, and only wins
when it lowers the error clearly and looks like a physical camera. A solver
error costs that shot its best model, never the other shots. At the end the
shots are placed in one world (world.py).
"""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from clip2rig import card, transitions
from clip2rig.camera.gravity import INLIER_DEG
from clip2rig.camera import da3, gravity, mixed, overlay, room, schema
from clip2rig.camera.schema import (ROLL_CHOSE_3D, ROLL_CONFLICT, ROLL_NO_READER, ROLL_PARTED, ROLL_PARTLY,
                                      ROLL_SPAN_UNCHECKED, ROLL_UNCHECKED, ROLL_WITNESS_FAILED)
from clip2rig.camera.choose import (BASE_FOV, STATIC_PX, choose, explained, explains, from_planar, grade, motion_px,
                                      planar_candidate, spatial_candidate)

log = logging.getLogger(__name__)

MODES = ("auto", "planar", "3d")
GRAVITY_FRAMES = 5
LOST_PX, LOST_INLIERS = 20., .2   # a frame outside both shows something else: a flash, a title
BACKGROUND_FRAMES = 3       # frames looked at to see whether a shot has any background
NO_BACKGROUND = ("Too little of the background could be measured in this shot, so its camera is not known. "
                 "On export the camera keeps the position of the previous shot.")
NO_FLOW_ROOM = "GPU full: a fast stretch was not tracked by the network; a new run may give a different result."
HALVED = ("GPU full: the depth network could only read {} frames at a time, so a new run may give a different camera. "
          "Solve the camera again when the card is free.")
NO_ROOM = "This card does not have enough memory, so the 3D solve was not tried for this shot."
NO_CUT_NETWORK = "TransNetV2 is missing: cuts were found by rules and a transition may be missed."
NO_3D = "The 3D solver did not run (no GPU or model)."
NO_CARD_3D = f"{card.NO_CARD}, so the 3D solver did not run."
SPLIT_DONE, SHOTS_DONE = .05, .9     # progress when the shots are found, and when they are solved


def _lazy(module, name):
    def call(*args, **kwargs):
        return getattr(importlib.import_module(f"clip2rig.camera.{module}"), name)(*args, **kwargs)
    return call


class NoBackground(ValueError):
    """Nothing in the shot tells how the camera moved."""


def _has_background(video, info, start, end, masks):
    from clip2rig.camera.tracks import read_frames, work_size

    size = work_size(info)
    wanted = np.unique(np.linspace(start, end - 1, BACKGROUND_FRAMES + 2)[1:-1].round().astype(int))
    greys = {index: cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for index, image
             in read_frames(video, info, [(int(n), int(n) + 1) for n in wanted], size)}
    return overlay.measurable(list(greys.values()), [masks.background(n, size) for n in greys])


@dataclass(frozen=True)
class Solvers:
    """The solver stages, replaceable in tests. Imports happen on first use so a
    missing or GPU-only stage is a per-shot fallback, not an import error."""
    shots: Callable = _lazy("shots", "split_shots")      # -> [{"start", "end", "blank", "in", "out"}]
    graphics: Callable = _lazy("overlay", "video_overlays")   # -> {span index: what is painted on the screen}
    masks: Callable = _lazy("masks", "build_masks")
    has_background: Callable = _has_background
    tracks: Callable = _lazy("tracks", "track_background")
    planar: Callable = _lazy("planar", "solve_planar")
    solve3d: Callable = _lazy("solve3d", "solve_3d")
    gravity: Callable = _lazy("gravity", "estimate_gravity")
    parting: Callable = _lazy("gravity", "roll_parting")
    describe: Callable = _lazy("describe", "describe_shot")
    link: Callable = _lazy("world", "link_shots")        # document -> document with "world" in its shots


# ---- one shot, then the video ---------------------------------------------

def _shot_masks(video, info, start, end, rigs, graphics, solvers, progress):
    """What is not background: people, and graphics seen in the shot or across the cuts."""
    masks = solvers.masks(video, info, start, end, rigs=rigs, progress=progress)
    if graphics is not None:
        masks.overlay = overlay.combined(masks.overlay, graphics)
    if not solvers.has_background(video, info, start, end, masks):
        raise NoBackground
    return masks


def _solve_model(video, info, start, end, rigs, mode, solvers, tell, graphics=None, keep=None, seen=None):
    """(candidate or None, warnings) for one shot that is not blank. keep(masks)
    is told what was left out of the background. seen: the witness's readings of
    the shot's pictures."""
    count, aspect = end - start, info["width"] / info["height"]
    try:
        tell(0., "masking characters and text")
        masks = _shot_masks(video, info, start, end, rigs, graphics, solvers, lambda r: tell(.2 * r))
        if keep:
            keep(masks)
        tell(.2, "tracking background points")
        tracks = solvers.tracks(video, info, start, end, masks, progress=lambda r: tell(.2 + .4 * r))
    except NoBackground:
        return None, [NO_BACKGROUND]
    except Exception as error:
        if card.taken(error):
            raise
        room.current().refused |= card.unfit(error)
        log.exception("Tracking failed on frames %d-%d", start, end)
        return None, ["Could not track background points in this shot."]
    no_card = []
    planar, warnings = None, [NO_FLOW_ROOM] if getattr(tracks, "starved", False) else []
    try:
        tell(.6, "2D solve")
        planar = planar_candidate(solvers.planar(tracks, info), count)
    except Exception:
        log.exception("Planar solve failed on frames %d-%d", start, end)
        warnings.append("The 2D camera solve failed.")

    def spatial(rotation_only):
        tell(.7 if rotation_only else .82, "rotation solve" if rotation_only else "3D solve")
        try:
            found = solvers.solve3d(video, info, start, end, masks, tracks, rotation_only=rotation_only)
        except Exception as error:
            if card.NO_CARD in str(error):
                no_card.append(True)
            if card.taken(error):
                raise card.CardBusy(card.blame()) from error      # never a camera of a lesser model for that
            room.current().refused |= card.unfit(error)
            raise
        return replace(spatial_candidate(found, count, aspect, rotation_only), start=start)

    def drift(candidate):
        try:
            return solvers.parting(video, info, start, candidate.rotations, seen).parting
        except gravity.ReaderMissing:
            return None
        except Exception as error:
            if card.taken(error):
                raise
            log.warning("The roll witness could not help choose on frames %d-%d: %s", start, end, error)
            return None

    if planar is not None:
        planar = replace(planar, start=start)
    chosen, extra = choose(planar, spatial, mode, aspect, drift)
    if no_card:
        extra = [NO_CARD_3D if warning == NO_3D else warning for warning in extra]
    if (chosen is not None and chosen.solver == "planar" and explains(chosen)
            and motion_px(chosen.planar, aspect) <= STATIC_PX):
        still = np.tile([0., 0., 1., 0.], (count, 1))
        chosen = replace(from_planar("static", still, chosen.residual, chosen.inliers, chosen.valid, chosen.warnings),
                         observed=chosen.observed)
    return chosen, warnings + extra


def _lost_ends(chosen):
    """How many frames at the start and at the end the solved camera says nothing about."""
    lost = ~(chosen.residual <= LOST_PX) & ~(chosen.inliers >= LOST_INLIERS)
    if lost.all():
        return 0, 0
    return int(np.argmin(lost)), int(np.argmin(lost[::-1]))


def _without_lost_ends(chosen, solve, fps):
    """The shot solved again on the frames that can be measured, when some at its
    ends cannot: the first frame is the reference of the whole shot, so a flash
    there would put every frame in the wrong place. The camera carries on over them.
    solve(lead, tail) -> (candidate, warnings) without that many frames."""
    lead, tail = _lost_ends(chosen)
    if chosen.kind == "static" or not lead + tail:
        return None
    again, warnings = solve(lead, tail)
    if again is None:
        return None
    again = mixed.extend(again, lead, tail, fps, BASE_FOV)
    return (again, warnings) if grade(again) != "none" else None


def _cross_examine(shot, candidate, first, video, info, solvers, seen):
    """Ask the single pictures about the solved roll. The answer is only a mark and
    notes on the shot: its camera, validity and confidence stay as solved, and what
    the older check of the vertical found stands whatever comes of this one."""
    older = shot["quality"]["rollChecked"]
    notes, missing = [], False
    try:
        witness = solvers.parting(video, info, first, candidate.rotations, seen)
    except gravity.ReaderMissing as error:
        log.warning("No roll witness on shot %d: %s", shot["index"], error)
        answer, missing, said = "failed", True, {}
        notes = [] if older else [ROLL_NO_READER]
    except Exception as error:
        if card.taken(error):
            raise
        log.exception("The roll witness failed on shot %d", shot["index"])
        answer, said = "failed", {}
        notes = [ROLL_WITNESS_FAILED]
    else:
        said = {"rollSure": [witness.sure, witness.read]}
        if witness.parting is None:
            answer = "unchecked"
            notes = [ROLL_SPAN_UNCHECKED] if older else []
        else:
            answer = "checked"
            said.update(rollSpan=list(witness.span), rollPartingDeg=round(witness.parting, 1))
            if not witness.whole:
                notes = [ROLL_PARTLY.format(witness.sure, witness.read, witness.span[0] + 1, witness.span[1] + 1)]
            if witness.parting > INLIER_DEG:
                said["rollParted"] = round(witness.parting, 1)
                notes.append(ROLL_PARTED.format(witness.parting))
    shot["quality"] = {**shot["quality"], **said, "rollWitness": answer,
                       "rollChecked": older or answer == "checked"}
    if answer == "checked" or missing:      # one note, and the true reason
        shot["warnings"] = [note for note in shot["warnings"] if note != ROLL_UNCHECKED]
    shot["warnings"] += notes


def _compared(shot, candidate, video, info, solvers, seen):
    """Keep the numbers of both solves, so that nobody has to ask why one was taken.
    The second comparison reads no further pictures."""
    other = candidate.other
    if other is None:
        return
    try:
        said = solvers.parting(video, info, other.start, other.rotations, seen).parting
    except Exception as error:
        if card.taken(error):
            raise
        log.warning("No witness for the solve not taken on shot %d: %s", shot["index"], error)
        said = None
    shot["quality"] = {**shot["quality"], "explained": round(explained(candidate), 3), "otherSolve": {
        "solver": other.solver, "kind": other.kind, "explained": round(explained(other), 3),
        "residualPx": other.stats()["residualPx"], "rollPartingDeg": None if said is None else round(said, 1)}}


def _annotate(shot, candidate, first, video, info, rigs, solvers, seen):
    """Gravity and movement labels; either may be missing without failing the shot."""
    picks = np.unique(np.linspace(0, len(candidate.rotations) - 1, GRAVITY_FRAMES).round().astype(int))
    try:
        frames = [first + int(t) for t in picks]
        shot["gravity"] = solvers.gravity(video, info, frames, candidate.rotations[picks])
    except Exception as error:
        if card.taken(error):
            raise               # the whole solve is made again once there is room, or not at all
        log.exception("Gravity failed on shot %d", shot["index"])
        shot["warnings"].append("Could not estimate the direction of gravity.")
    conflict = (shot.get("gravity") or {}).get("rollConflictDeg")
    if conflict is None:               # silence would read as a passed check
        shot["quality"] = {**(shot["quality"] or {}), "rollChecked": False}
        shot["warnings"].append(ROLL_UNCHECKED)
    else:
        shot["quality"] = {**(shot["quality"] or {}), "rollChecked": True, "rollConflictDeg": conflict}
        if conflict > INLIER_DEG:      # more than readings of one up vector scatter
            if shot["gravity"]["rollConflictSure"]:    # not resting on a tilt the reader gets wrong
                shot["confidence"] = "low"
            shot["warnings"].append(ROLL_CONFLICT.format(conflict))
    _cross_examine(shot, candidate, first, video, info, solvers, seen)
    _compared(shot, candidate, video, info, solvers, seen)
    try:
        shot["description"] = solvers.describe(shot, info, rigs=rigs)
    except Exception:
        log.exception("Description failed on shot %d", shot["index"])
        shot["warnings"].append("Could not describe the camera.")


def solve_shot(index, span, video, info, rigs, mode, solvers, tell, graphics=None, keep=None):
    """Solve the clean frames of a span; transitions at its ends only carry the camera on."""
    start, end, lead, tail = span["start"], span["end"], span.get("in", 0), span.get("out", 0)
    first, stop = start + lead, end - tail
    if stop - first < 2:
        return schema.shot_entry(index, start, end, "failed", transition=(lead, tail),
                                 warnings=["This shot is almost all transition; there is no clean frame to solve."])
    seen = {}
    chosen, warnings = _solve_model(video, info, first, stop, rigs, mode, solvers, tell, graphics, keep, seen)
    confidence = grade(chosen) if chosen is not None else "none"
    better = confidence != "none" and _without_lost_ends(
        chosen, lambda a, b: _solve_model(video, info, first + a, stop - b, rigs, mode, solvers, tell, graphics, seen=seen),
        info["fps"])
    if better:
        chosen, warnings = better
        confidence = grade(chosen)
    if confidence == "none":
        quality = chosen.stats() if chosen is not None else None
        if NO_BACKGROUND not in warnings:
            warnings.append("Could not solve a camera reliable enough for this shot.")
        return schema.shot_entry(index, start, end, "failed", quality=quality, transition=(lead, tail),
                                           warnings=warnings)
    bad = int((~chosen.valid).sum())
    if bad:
        warnings.append(f"{bad} frames could not be measured reliably: the camera there is estimated, interpolated or held, not measured.")
    quality = chosen.stats()
    # How far the flat picture travels says nothing of a camera that turns or walks:
    # it runs away. Their movements are in the description, in degrees.
    if chosen.kind in ("static", "planar"):
        quality["motionPx"] = round(motion_px(chosen.planar, info["width"] / info["height"]), 3)
    # Blend first: the mixed frames are carried on from the clean ones, and must not carry on from one nobody saw.
    whole = mixed.extend(mixed.blended(chosen, BASE_FOV), lead, tail, info["fps"], BASE_FOV)
    observed = np.ones(end - start, bool) if whole.observed is None else whole.observed
    frames = [schema.frame_entry(start + t, whole.positions[t], whole.rotations[t], whole.fov_y[t],
                                 planar=whole.planar[t], valid=bool(whole.valid[t]),
                                 observed=bool(observed[t]))
              for t in range(end - start)]
    shot = schema.shot_entry(index, start, end, chosen.kind, frames, chosen.solver, confidence,
                             quality, [*chosen.warnings, *warnings], points=chosen.points, transition=(lead, tail))
    _annotate(shot, chosen, first, video, info, rigs, solvers, seen)
    return shot


def _graphics(video, info, spans, solvers):
    """{span index: overlay or None}; without it each shot only knows its own."""
    try:
        return solvers.graphics(video, info, spans)
    except Exception as error:
        if card.taken(error):
            raise
        log.exception("Looking for on-screen graphics across the cuts failed")
        return {}


def _link(doc, video, info, rigs, solvers, masks, tell):
    """The shots placed in one world; on an error every shot keeps its own space."""
    if sum(bool(shot["frames"]) for shot in doc["shots"]) < 2:
        return doc
    try:
        return solvers.link(video, info, doc, rigs=rigs, masks=masks,
                            progress=lambda ratio, _detail=None: tell(ratio))
    except Exception as error:
        if card.taken(error):
            raise
        log.exception("Linking the shots failed")
        warning = "Could not join the shots into one world; each shot keeps its own axes."
        return {**doc, "shots": [{**shot, "warnings": [*shot["warnings"], warning]} if shot["frames"] else shot
                                 for shot in doc["shots"]]}


def extract_camera(video, info, rigs=(), mode="auto", progress=None, solvers=None):
    """camera.json document of a whole video. progress(ratio, detail).

    All or nothing where somebody else holds the card: card.CardBusy, or running out of memory,
    comes out of here. What does not fit the card is done without and said."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    with room.solve() as solve:
        return _extract(Path(video), info, rigs, mode, progress, solvers or Solvers(), solve)


def _with_window(shot, window):
    """The shot with what the depth network could read, and a warning when that
    was less than asked: also when the 3D solution it gave lost."""
    note = [HALVED.format(window["frames"])] if window["halved"] else []
    note += [NO_ROOM] if window["noRoom"] else []
    return {**shot, "depthWindow": window, "warnings": [*shot["warnings"], *note]}


def _extract(video, info, rigs, mode, progress, solvers, solve):
    report = progress or (lambda _ratio, _detail=None: None)
    total = info["frameCount"]
    report(0., "Finding cuts")
    spans = list(solvers.shots(video, info, lambda r: report(SPLIT_DONE * r, "Finding cuts")))
    graphics = _graphics(video, info, spans, solvers)
    shots, masks = [], {}
    for index, span in enumerate(spans):
        start, end = span["start"], span["end"]
        head = f"Shot {index + 1}/{len(spans)}"

        def tell(share, step=None, start=start, end=end, head=head):
            done = SPLIT_DONE + (SHOTS_DONE - SPLIT_DONE) * (start + share * (end - start)) / total
            report(done, f"{head}: {step}" if step else None)

        tell(0., "starting")
        if span["blank"]:
            shots.append(schema.shot_entry(index, start, end, "blank",
                                           transition=(span.get("in", 0), span.get("out", 0))))
            continue
        solve.shot_window()         # what an earlier shot left is not this one's
        try:
            shots.append(solve_shot(index, span, video, info, rigs, mode, solvers, tell, graphics.get(index),
                                    lambda found, index=index: masks.__setitem__(index, found)))
        except Exception as error:
            if card.taken(error):
                raise
            solve.refused |= card.unfit(error)
            log.exception("Shot %d (frames %d-%d) failed", index, start, end)
            shots.append(schema.shot_entry(index, start, end, "failed",
                                           transition=(span.get("in", 0), span.get("out", 0)),
                                           warnings=["The camera solve of this shot failed."]))
        shots[-1] = _with_window(shots[-1], solve.shot_window())
    if transitions.made_by() == "rules":
        shots = [{**shot, "warnings": [*shot["warnings"], NO_CUT_NETWORK]} for shot in shots]
    card.tell_missing()
    doc = _link(schema.document(info, shots, source=video.name), video, info, rigs, solvers, masks,
                lambda r: report(SHOTS_DONE + (1 - SHOTS_DONE) * r, "Joining the shots into one world"))
    report(1., f"Done, {len(shots)} shots")
    return doc
