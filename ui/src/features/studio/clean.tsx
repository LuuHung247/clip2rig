/** Loaded on demand: remove logos, captions and health bars from a prepared
 * video. First what was found is shown, then a person starts the removal. */
import { useEffect, useState } from 'react'
import { formatTime } from './data'

type View = {
  status: 'none' | 'found' | 'complete' | 'running' | 'error'
  progress: number
  detail: string | null
  error: string | null
  found: { ranges: { start: number; end: number }[]; fps: number } | null
  report: { underPeople: number } | null
  stamp: string | null
}

export default function CleanVideo({ id, seek }: { id: string; seek: (seconds: number) => void }) {
  const base = `/api/videos/${encodeURIComponent(id)}/clean`
  const [result, setResult] = useState<{ base: string; view: View } | null>(null)
  const [round, setRound] = useState(0)
  const [failed, setFailed] = useState('')
  const view = result?.base === base ? result.view : null
  const running = view?.status === 'running'

  useEffect(() => {
    const abort = new AbortController()
    const read = () => void fetch(base, { signal: abort.signal, cache: 'no-store' })
      .then(async response => {
        const view = await response.json() as View
        if (!abort.signal.aborted && response.ok && view.status) setResult({ base, view })
      })
      .catch(() => undefined)
    read()
    const timer = running ? window.setInterval(read, 1500) : 0
    return () => { abort.abort(); window.clearInterval(timer) }
  }, [base, running, round])

  async function start(step: 'find' | 'remove') {
    setFailed('')
    try {
      const response = await fetch(base, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ step }) })
      if (!response.ok) setFailed((await response.json() as { error?: string }).error ?? 'Could not start.')
    } catch {
      setFailed('Could not send the request. Check the server.')
    }
    // Whatever the answer, reading again shows what the server now does.
    setRound(value => value + 1)
  }

  if (!view) return null
  async function cancel() {
    await fetch(base, { method: 'DELETE' }).catch(() => undefined)
    setRound(value => value + 1)
  }

  const { found, report, progress } = view
  const percent = Math.round(progress * 100)
  const something = !!found?.ranges.length
  const error = failed || view.error

  return <section className="scene-export clean" aria-label="Clean video">
    <h2>Clean video</h2>
    <p>Remove logos, subtitles and health bars drawn over the picture. Skeletons and camera still read the original video.</p>
    {running && <>
      <p role="status">{view.detail} · {percent}%</p>
      <div className="loading-track" role="progressbar" aria-label="Cleaning progress" aria-valuemin={0}
        aria-valuemax={100} aria-valuenow={percent}>
        <div className="loading-fill" style={{ width: `${percent}%` }} />
      </div>
      <button type="button" className="button quiet" onClick={() => void cancel()}>Cancel</button>
    </>}
    {error && <p className="export-warn" role="alert">{error}</p>}
    {!running && found && !something && <p>No logo, text or health bar found. Text on a shot with a still camera cannot be found.</p>}
    {!running && found && something && !report && <>
      <img src={`${base}/picture?v=${view.stamp}`} alt="A few frames; the outlined parts will be removed" />
      <p>Only the bright parts, outlined in white and hatched yellow, are removed. Dark parts stay. Ranges with parts to remove:</p>
      <ul>{found.ranges.map(({ start, end }) => <li key={start}>
        <button type="button" className="anchor-chip" onClick={() => seek(start / found.fps)}>
          {formatTime(start / found.fps)} – {formatTime(end / found.fps)}
        </button>
      </li>)}</ul>
    </>}
    {!running && report && <>
      <video controls preload="metadata" aria-label="Cleaned video" src={`${base}/video?v=${view.stamp}`} />
      {!!report?.underPeople && <p className="export-warn">Frames where text or a logo covers a person: {report.underPeople}. Those spots are repainted with background and may lose detail of the person.</p>}
    </>}
    {!running && <div className="clean-actions">
      {something && !report && <button type="button" className="button secondary" onClick={() => void start('remove')}>Remove outlined parts</button>}
      {report && <a className="button secondary" href={`${base}/video?download=1`} download>Download cleaned video</a>}
      <button type="button" className={`button ${found ? 'quiet' : 'secondary'}`} onClick={() => void start('find')}>
        {found ? 'Search again' : 'Find text and logos'}
      </button>
    </div>}
  </section>
}
