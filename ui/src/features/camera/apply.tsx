/** Reuse the current shot's camera move on an animation the owner already has. */
import { useState } from 'react'
import type { FormEvent } from 'react'
import { applyCamera } from './api'
import { saveBlob } from '@/lib/download'

type Result = { message: string; failed: boolean }

export function ApplyPanel({ job, index, usable }: { job: string; index: number; usable: boolean }) {
  const [file, setFile] = useState<File | null>(null)
  const [at, setAt] = useState('1')
  const [frames, setFrames] = useState('')
  const [strength, setStrength] = useState(100)
  const [mirror, setMirror] = useState(false)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<Result | null>(null)

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (!file || busy || !usable) return
    setBusy(true)
    setResult(null)
    const name = `${file.name.replace(/\.moho$/i, '')}-camera${index + 1}.moho`
    try {
      saveBlob(await applyCamera(job, file, {
        shot: index, at: Number(at) || 1, frames: frames ? Number(frames) : null, strength: strength / 100, mirror,
      }), name)
      setResult({ message: `Downloaded ${name}. Your original file is unchanged.`, failed: false })
    } catch (reason) {
      setResult({ message: reason instanceof Error ? reason.message : 'Could not apply the camera.', failed: true })
    } finally {
      setBusy(false)
    }
  }

  return <form className="camera-export" aria-label="Use the camera on your own animation" onSubmit={event => void submit(event)}>
    <h3>Use shot {index + 1} on your own animation</h3>
    <label>Moho file
      <input type="file" accept=".moho" onChange={e => { setFile(e.currentTarget.files?.[0] ?? null); setResult(null) }} />
    </label>
    <label>From frame
      <input type="number" min={1} step={1} required value={at} onChange={e => setAt(e.currentTarget.value)} />
    </label>
    <label>Number of frames
      <input type="number" min={1} step={1} placeholder="as video" value={frames} onChange={e => setFrames(e.currentTarget.value)} />
    </label>
    <label>Strength {strength}%
      <input type="range" min={0} max={200} step={10} value={strength} onChange={e => setStrength(Number(e.currentTarget.value))} />
    </label>
    <label><input type="checkbox" checked={mirror} onChange={e => setMirror(e.currentTarget.checked)} />Mirror left to right</label>
    <button type="submit" className="button primary" disabled={!file || busy || !usable}>
      {busy ? 'Applying...' : 'Apply camera'}
    </button>
    <p>{usable ? 'Only the camera in this range changes. Drawings, bones and everything else stay as they are.' : 'This shot has no camera to use.'}</p>
    {result && <p role={result.failed ? 'alert' : 'status'} className={result.failed ? 'camera-warn-text' : undefined}>{result.message}</p>}
  </form>
}
