/** The subject anchors on screen, and what they were before the user touched
 * them: a list changed elsewhere is taken in without losing an unsaved point. */
import type { Anchor, Job } from './data'

/** A frame changed both here and elsewhere; theirs is missing where it was removed. */
export type Both = { frame: number; theirs?: Anchor }
export type AnchorList = { list: Anchor[]; base: Anchor[]; version?: string; both: Both[]; sent: boolean }

export const noAnchors: AnchorList = { list: [], base: [], both: [], sent: false }

export function openList(job: Job): AnchorList {
  const list = job.subjectAnchors ?? []
  return { list, base: list, version: job.anchorsVersion, both: [], sent: false }
}

const place = (anchor?: Anchor) => anchor ? JSON.stringify([anchor.points, anchor.box ?? null]) : ''
const said = (anchor?: Anchor) => place(anchor) + (anchor?.confirmed ?? '')
const at = (list: Anchor[], frame: number) => list.find(mark => mark.frame === frame)
const sorted = (list: Anchor[]) => [...list].sort((a, b) => a.frame - b.frame)

export function changeAnchor(state: AnchorList, frame: number, anchor?: Anchor): AnchorList {
  const others = state.list.filter(mark => mark.frame !== frame)
  return { ...state, list: anchor ? sorted([...others, anchor]) : others, both: state.both.filter(item => item.frame !== frame) }
}

export const restored = (state: AnchorList, removed: Anchor[]) =>
  removed.reduce((next, anchor) => changeAnchor(next, anchor.frame, anchor), state)

/** The anchors as stored now, with what the user changed here on top. */
export function refreshed(state: AnchorList, job: Job): AnchorList {
  if (job.anchorsVersion === state.version) return state
  const theirs = job.subjectAnchors ?? []
  const both: Both[] = []
  const list = [...new Set([...state.list, ...theirs, ...state.base].map(mark => mark.frame))].flatMap(frame => {
    const [before, mine, now] = [at(state.base, frame), at(state.list, frame), at(theirs, frame)]
    let kept = mine
    // on the same point the user's own word stays; a frame the user did not touch takes what is stored
    if (said(mine) === said(before)) kept = now
    else if (place(mine) !== place(now) && place(now) !== place(before)) both.push({ frame, theirs: now })
    return kept ? [kept] : []
  })
  return { list: sorted(list), base: theirs, version: job.anchorsVersion, both, sent: false }
}

/** After a run or an upload: its own list is the stored one; another's is merged.
 * A job that is ready gives the list its version, so a later run is checked. */
export function settled(state: AnchorList, job: Job): AnchorList {
  if (job.status === 'complete') return state.sent ? openList(job) : refreshed(state, job)
  return job.status === 'ready' ? { ...refreshed(state, job), sent: false } : state
}

/** Changes a run has not stored yet. */
export const unsavedMarks = ({ list, base, sent }: AnchorList) =>
  sent ? [] : list.filter(mark => said(mark) !== said(at(base, mark.frame)))
export const removedMarks = ({ list, base, sent }: AnchorList) =>
  sent ? [] : base.filter(old => !at(list, old.frame))
