/** Everything the camera adds to a video view, as one hook for app/ to hand down. */
import { useMemo, useState } from 'react'
import type { UseCameraSlot } from '@/lib/camera-slot'
import { frameAt } from '@/lib/frame-time'
import { Overlay } from './overlay'
import { CameraSection } from './section'
import { shotAt } from './shots'
import { ShotStrip } from './strip'
import { useCamera } from './use-camera'
import { stabilise } from './world'

/** FNV-1a of the text, as a short string. */
function digest(text: string) {
  let hash = 0x811c9dc5
  for (let i = 0; i < text.length; i++) hash = Math.imul(hash ^ text.charCodeAt(i), 0x01000193)
  return (hash >>> 0).toString(36)
}

export const useCameraSlot: UseCameraSlot = ({ jobIds, name, time, picture = time, seek }) => {
  const { state, reload, start } = useCamera(jobIds)
  const [grid, setGrid] = useState(false)
  const doc = state.phase === 'ready' && jobIds.length ? state.camera : null
  const frame = doc ? frameAt(time, doc.fps, doc.frameCount) : 0
  const shown = doc ? frameAt(picture, doc.fps, doc.frameCount) : 0
  // Changes when the camera's content does; also goes into an address.
  const stamp = useMemo(() => doc ? digest(JSON.stringify(doc)) : undefined, [doc])
  const follow = useMemo(() => {
    if (!doc) return null
    const shot = shotAt(doc, frame)
    const place = stabilise(doc, shot, frame)
    return { place, note: place ? '' : 'This shot has no camera, so the skeleton follows the frame.' }
  }, [doc, frame])
  if (!jobIds.length) return { tools: null, videoOverlay: null, timeline: null, section: null, follow: null }
  return {
    follow,
    stamp,
    tools: doc && <button type="button" className="toggle" aria-pressed={grid} onClick={() => setGrid(value => !value)}>Camera grid</button>,
    videoOverlay: doc && grid ? <Overlay doc={doc} frame={shown} /> : null,
    timeline: doc && <ShotStrip doc={doc} frame={frame} seek={seek}
      resolve={state.phase === 'ready' ? state.resolveShots : undefined} />,
    section: <CameraSection state={state} name={name} frame={frame} onStart={job => void start(job)} onReload={reload} />,
  }
}
