/** Download the camera for another tool: format, whole video or one shot. */
import { useEffect, useState } from 'react'
import { exportUrl, loadFormats } from './api'
import { DownloadLink } from '@/components/ui/download-link'
import { solved } from './shots'
import type { CameraDoc, ExportFormat, Shot } from './types'

function useFormats(job: string) {
  const [result, setResult] = useState<{ formats: ExportFormat[]; error: string }>({ formats: [], error: '' })
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    const abort = new AbortController()
    loadFormats(job, abort.signal).then(formats => setResult({ formats, error: '' })).catch((reason: unknown) => {
      if (!abort.signal.aborted) setResult({ formats: [], error: reason instanceof Error ? reason.message : 'Could not read the list of formats.' })
    })
    return () => abort.abort()
  }, [job, attempt])
  return { ...result, retry: () => setAttempt(value => value + 1) }
}

export function ExportPanel({ job, name, doc, shot }: { job: string; name: string; doc: CameraDoc; shot: Shot }) {
  const { formats, error, retry } = useFormats(job)
  const [chosen, setChosen] = useState('')
  const [onlyShot, setOnlyShot] = useState(false)
  const format = formats.find(item => item.key === chosen) ?? formats[0]
  const index = doc.shots.indexOf(shot)
  const blocked = !format || (onlyShot && !solved(shot))
  const doubtful = doc.shots.filter(item => item.kind !== 'blank' && (item.confidence === 'low' || item.confidence === 'none')).length
  if (error) {
    return <div className="camera-export"><p role="alert">{error}</p>
      <button type="button" className="button secondary" onClick={retry}>Reload formats</button></div>
  }
  return <div className="camera-export">
    <label>Format
      <select value={format?.key ?? ''} disabled={!format} onChange={e => setChosen(e.currentTarget.value)}>
        {formats.map(item => <option key={item.key} value={item.key}>{item.label}</option>)}
      </select>
    </label>
    <fieldset>
      <legend className="visually-hidden">Export range</legend>
      <label><input type="radio" name="camera-scope" checked={!onlyShot} onChange={() => setOnlyShot(false)} />Whole video</label>
      <label><input type="radio" name="camera-scope" checked={onlyShot} onChange={() => setOnlyShot(true)} />This shot only</label>
    </fieldset>
    <DownloadLink href={blocked ? undefined : exportUrl(job, format.key, onlyShot ? index : null)} label="Download camera"
      filename={`${name.replace(/\.[^.]+$/, '') || 'video'}-camera${onlyShot ? `-shot-${index + 1}` : ''}.${format?.extension.replace(/^\./, '')}`} />
    <p>
      {onlyShot && !solved(shot) ? 'This shot has no camera to download.' : format?.description}
      {!onlyShot && doubtful > 0 && <span className="camera-warn-text"> {doubtful} {doubtful === 1 ? 'shot has' : 'shots have'} low confidence.</span>}
    </p>
  </div>
}
