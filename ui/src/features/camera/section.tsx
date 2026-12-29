/** The "Camera" section: ask for a camera, watch it being solved, read and export it. */
import { useState } from 'react'
import { cancelCamera } from './api'
import { ApplyPanel } from './apply'
import { ExportPanel } from './export'
import { Graphs } from './graphs'
import { OrbitView } from './orbit'
import { placement } from './place'
import { caution, confidenceLabels, kindLabels, shotAt, solved, unmeasured } from './shots'
import type { CameraDoc, Shot } from './types'
import type { CameraState } from './use-camera'

type Props = {
  state: CameraState
  name: string
  frame: number
  onStart: (job: string) => void
  onReload: () => void
}

function ShotInfo({ doc, shot }: { doc: CameraDoc; shot: Shot }) {
  const warning = caution(shot)
  const placed = placement(doc, shot)
  const marked = unmeasured(shot)
  return <div className="camera-shot">
    <h3>Shot {doc.shots.indexOf(shot) + 1}</h3>
    <div className="camera-facts">
      <strong>{kindLabels[shot.kind]}</strong>
      {shot.kind !== 'blank' && <span className={`camera-confidence is-${shot.confidence}`}>Confidence: {confidenceLabels[shot.confidence]}</span>}
    </div>
    {shot.description?.summary && <p>{shot.description.summary}</p>}
    {placed && <p className="camera-muted">{placed}</p>}
    {warning && <p className={shot.kind === 'blank' ? 'camera-muted' : 'camera-caution'}>{warning}</p>}
    {marked && <p className="camera-caution">{marked}</p>}
    {shot.warnings.length > 0 && <ul className="camera-warnings">
      {shot.warnings.map(text => <li key={text}>{text}</li>)}
    </ul>}
  </div>
}

function Result({ doc, frame, job, name, again, onStart }:
  { doc: CameraDoc; frame: number; job: string; name: string; again?: number[]; onStart: (job: string) => void }) {
  const shot = shotAt(doc, frame)
  const current = shot.frames[frame - shot.start]
  const [whole, setWhole] = useState(false)
  return <>
    <div className="camera-result">
      <div>
        <ShotInfo doc={doc} shot={shot} />
        {/* The server solves a whole video, not one shot: say so on the button. */}
        {again?.includes(shot.index) && <div className="camera-row">
          <p className="camera-caution">This shot was solved while the GPU was full.</p>
          <button type="button" className="button secondary" onClick={() => onStart(job)}>Solve camera again (whole video)</button>
        </div>}
        {solved(shot) && <Graphs shot={shot} frame={frame} />}
      </div>
      {current ? <OrbitView doc={doc} shot={shot} frame={current} whole={whole} onWhole={setWhole} />
        : <div className="camera-space camera-none">There is no camera to draw for this shot.</div>}
    </div>
    <ApplyPanel job={job} index={doc.shots.indexOf(shot)} usable={solved(shot)} />
    <ExportPanel job={job} name={name} doc={doc} shot={shot} />
  </>
}

function Failure({ message, onRetry }: { message: string; onRetry: () => void }) {
  return <div className="camera-row">
    <p role="alert" className="camera-error">{message}</p>
    <button type="button" className="button secondary" onClick={onRetry}>Try again</button>
  </div>
}

/** The next look at the solve shows what became of it, so a refusal needs no words here. */
function Cancel({ job }: { job: string }) {
  return <button type="button" className="button quiet" onClick={() => void cancelCamera(job).catch(() => undefined)}>Cancel</button>
}

function Running({ job, progress, detail, lost }: { job: string; progress: number; detail: string | null; lost: boolean }) {
  const percent = Math.round(Math.max(0, Math.min(1, progress)) * 100)
  return <div className="camera-running" role="status">
    <div className="job-progress">
      <span className="spinner" aria-hidden="true" />
      <span className="job-progress-label">Solving camera</span>
      <div className="loading-track" role="progressbar" aria-label="Camera solve progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}>
        <div className={`loading-fill${percent ? '' : ' is-indeterminate'}`} style={percent ? { width: `${percent}%` } : undefined} />
      </div>
      <span>{percent}%</span>
    </div>
    {detail && <p>{detail}</p>}
    {lost && <p className="camera-warn-text">Lost the connection to the solver. Retrying.</p>}
    <Cancel job={job} />
  </div>
}

function Waiting({ job, place, behind, lost }: { job: string; place: number; behind?: string; lost: boolean }) {
  return <div className="camera-running" role="status">
    <p>{`Waiting to solve the camera · place ${place} in the queue${behind ? `, now running: ${behind}` : ''}`}</p>
    {lost && <p className="camera-warn-text">Lost the connection to the solver. Retrying.</p>}
    <Cancel job={job} />
  </div>
}

function Body({ state, name, frame, onStart, onReload }: Props) {
  if (state.phase === 'loading') return <p className="camera-muted" role="status">Reading camera...</p>
  if (state.phase === 'unreachable') return <Failure message={state.error} onRetry={onReload} />
  if (state.status === 'running' && state.queuePlace) {
    return <Waiting job={state.job} place={state.queuePlace} behind={state.queueBehind} lost={state.lost} />
  }
  if (state.status === 'running') return <Running job={state.job} progress={state.progress} detail={state.detail} lost={state.lost} />
  const failure = state.status === 'error'
    ? <Failure message={state.error ?? 'Could not solve the camera.'} onRetry={() => onStart(state.job)} /> : null
  if (state.camera) return <>{failure}<Result doc={state.camera} frame={frame} job={state.job} name={name} again={state.resolveShots} onStart={onStart} /></>
  if (failure) return failure
  return <div className="camera-row">
    <p>Recover the video's camera moves (pan, roll, zoom) from the background, for Blender and other software.</p>
    <button type="button" className="button primary" onClick={() => onStart(state.job)}>Solve camera</button>
  </div>
}

export function CameraSection(props: Props) {
  const { state, onStart } = props
  return <section className="camera" aria-label="Camera">
    <header>
      <h2>Camera</h2>
      {state.phase === 'ready' && state.status === 'complete' &&
        <button type="button" className="camera-link" onClick={() => onStart(state.job)}>Solve again</button>}
    </header>
    <Body {...props} />
  </section>
}
