/** One block per shot along the video's time; click or arrow keys to jump. */
import type { CSSProperties, KeyboardEvent } from 'react'
import { groupShots } from './place'
import { confidenceLabels, kindLabels, shotAt, solved } from './shots'
import type { CameraDoc, Shot } from './types'

const clock = (seconds: number) => {
  const whole = Math.floor(seconds)
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`
}

/** What the marks of a shot's block mean, said in words for those who cannot see them. */
function marks(shot: Shot, shared: boolean) {
  const { in: first = 0, out: last = 0 } = shot.transition ?? {}
  return {
    text: `${shared ? ', same world as the current shot' : ''}${first ? `, first ${first} frames are a transition` : ''}${last ? `, last ${last} frames are a transition` : ''}`,
    mixed: first + last > 0,
    widths: { '--in': `${first / (shot.end - shot.start) * 100}%`, '--out': `${last / (shot.end - shot.start) * 100}%` },
  }
}

/** Past this many shots a block is too narrow for stripes. */
const DENSE = 30

const STEP: Record<string, number> = { ArrowLeft: -1, ArrowRight: 1 }

/** resolve: indexes of the shots solved on a full GPU card, worth solving again. */
export function ShotStrip({ doc, frame, seek, resolve = [] }: { doc: CameraDoc; frame: number; seek: (time: number) => void; resolve?: number[] }) {
  const current = shotAt(doc, frame)
  const at = doc.shots.indexOf(current)
  const group = groupShots(doc, current)
  const shared = group.length > 1 ? group : []
  const mixes = doc.shots.some(shot => shot.transition)
  // A little inside the first frame, so rounding cannot land in the shot before.
  const go = (shot: Shot) => seek((shot.start + .1) / doc.fps)
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const index = event.key === 'Home' ? 0 : event.key === 'End' ? doc.shots.length - 1 : at + (STEP[event.key] ?? NaN)
    const next = doc.shots[index]
    if (!next) return
    event.preventDefault()
    go(next)
    event.currentTarget.querySelectorAll('button')[index]?.focus()
  }
  // Only files with transitions get the tighter marks; older ones look as they did.
  return <div className={`camera-timeline${mixes && doc.shots.length > DENSE ? ' is-dense' : ''}`}>
    <button type="button" className="camera-step" disabled={at === 0} onClick={() => go(doc.shots[at - 1]!)} aria-label="Previous shot">‹</button>
    <div className="camera-strip" role="group" aria-label="Shots" onKeyDown={onKeyDown}>
      {doc.shots.map((shot, index) => {
        const together = shared.includes(shot)
        const mark = marks(shot, together && shot !== current)
        const again = resolve.includes(shot.index)
        const full = again ? ', solved while the GPU was full' : ''
        return <button type="button" key={shot.start} tabIndex={index === at ? 0 : -1}
          className={solved(shot) ? undefined : 'is-empty'} data-confidence={shot.kind === 'blank' ? undefined : shot.confidence}
          data-resolve={again || undefined} data-shared={together || undefined} data-mixed={mark.mixed || undefined}
          aria-current={index === at ? 'true' : undefined}
          aria-label={`Shot ${index + 1}, ${clock(shot.start / doc.fps)}, ${kindLabels[shot.kind]}${solved(shot) ? `, confidence ${confidenceLabels[shot.confidence]}` : ''}${mark.text}${full}`}
          title={`Shot ${index + 1}: ${kindLabels[shot.kind]}${mark.text}${full}`}
          style={{ '--length': shot.end - shot.start, ...mark.widths } as CSSProperties} onClick={() => go(shot)} />
      })}
      <span className="camera-playhead" aria-hidden="true" style={{ left: `${frame / doc.frameCount * 100}%` }} />
    </div>
    <button type="button" className="camera-step" disabled={at === doc.shots.length - 1} onClick={() => go(doc.shots[at + 1]!)} aria-label="Next shot">›</button>
    <span className="camera-count">Shot {at + 1}/{doc.shots.length}</span>
    {(shared.length > 0 || mixes || resolve.length > 0) && <p className="camera-key">
      {resolve.length > 0 && <span><i className="is-resolve" />Shot solved while the GPU was full. Solve the camera again.</span>}
      {shared.length > 0 && <span><i className="is-shared" />Same world as the current shot ({shared.length} {shared.length === 1 ? 'shot' : 'shots'})</span>}
      {mixes && <span><i className="is-mixed" />Transition</span>}
    </p>}
  </div>
}
