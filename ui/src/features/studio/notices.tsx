/** Why a rig is empty or hidden, and why the puppet view is gone. */
import { useState } from 'react'
import type { AnchorList } from './anchor-list'
import { mostlyIn, request, unfoundShots, type Anchor, type Job, type Rig, type Stopped } from './data'

const KINDS: Record<string, string> = {
  run: 'Tracking run', corrections: 'Joint corrections', prepare: 'Video upload', camera: 'Camera solve',
  clean: 'Object removal', check: 'Quality check', film: 'Film render',
}

/** What could not be finished: the same request once more in one click, or thrown away. */
export function StoppedRequests({ stopped, changed }: { stopped: Stopped[]; changed: () => void }) {
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState('')
  async function answer(id: string, method: 'POST' | 'DELETE') {
    setBusy(true)
    setFailed('')
    try {
      await request('/api/requests/' + id, { method })
      changed()
    } catch (err) {
      setFailed(err instanceof Error ? err.message : 'That did not work.')
    } finally {
      setBusy(false)
    }
  }
  return <>
    {stopped.map(item => <div className="inline-actions stopped-request" key={item.id} role="alert">
      <span>{item.name ?? KINDS[item.kind] ?? 'Request'} did not finish: {item.reason}</span>
      {!item.outdated && <button className="button secondary" type="button" disabled={busy} onClick={() => void answer(item.id, 'POST')}>Run again</button>}
      <button className="button quiet" type="button" disabled={busy} onClick={() => void answer(item.id, 'DELETE')}>Dismiss</button>
    </div>)}
    {failed && <p className="error" role="alert">{failed}</p>}
  </>
}

/** What a run does to the placed anchors in a mode that has none, and the way back. */
export function ModeAnchors({ subject, stored, listed, removed, restore }:
  { subject: boolean; stored: number; listed: Anchor[]; removed: Anchor[]; restore: (missing: Anchor[]) => void }) {
  if (!subject && stored) return <p role="status">Running in this mode deletes the person marks you placed ({stored}). Go back to Lock person to get them back.</p>
  const missing = removed.filter(old => !listed.some(mark => mark.frame === old.frame))
  if (!subject || !missing.length) return null
  return <button className="button quiet" type="button" onClick={() => restore(missing)}>Restore deleted marks ({missing.length})</button>
}

const NAMED = 4      // stretches written out, the rest are counted

function named(stretches: [number, number][]) {
  const written = stretches.slice(0, NAMED).map(([start, end]) => `${start + 1}–${end}`).join(', ')
  return stretches.length > NAMED ? `${written}  and ${stretches.length - NAMED} more` : written
}

export function RigNotices({ job, rig }: { job: Job | null; rig?: Rig }) {
  const empty = rig?.frames.every(frame => frame.available === false) ? rig.frames[0]?.unavailableReason : undefined
  const why = job?.outOfDate?.reason ?? (empty && `This rig is empty. ${empty}`)
  const unfound = rig && !empty ? unfoundShots(rig, job?.notHere) : []
  const doubted = unfound.filter(shot => mostlyIn(shot, job?.agentNotHere))
  const open = unfound.filter(shot => !doubted.includes(shot))
  return <>
    {why && <p role="status">{why}</p>}
    {!!open.length && <p>Person not found at: frame {named(open)}. If they are there, click them to place a mark.</p>}
    {!!doubted.length && <p>The agent says this person is not in: frame {named(doubted)}. If they are there, click them to place a mark.</p>}
    {job?.puppetSetAside && <p role="status">The old Moho character film was set aside because the skeleton changed after the new run. Render it again to watch.</p>}
    {job?.puppetHidden && <p role="status">The Moho character film was made from an older skeleton, so it is hidden. Run tracking again, then render the film again.</p>}
  </>
}

export function ChangedAnchors({ both, choose }: { both: AnchorList['both']; choose: (item: AnchorList['both'][number], theirs: boolean) => void }) {
  return <>{both.map(item => <div className="inline-actions" key={item.frame} role="alert">
    <span>Frame {item.frame + 1}: this mark was also just changed somewhere else.</span>
    <button className="button quiet" type="button" onClick={() => choose(item, false)}>Keep my mark</button>
    <button className="button quiet" type="button" onClick={() => choose(item, true)}>{item.theirs ? 'Take the new mark' : 'Delete it too'}</button>
  </div>)}</>
}
