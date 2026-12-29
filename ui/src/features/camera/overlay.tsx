/** The solved camera drawn over the original video. */
import { useCallback } from 'react'
import { Canvas } from './canvas'
import type { Draw } from './canvas'
import { drawOverlay } from './draw'
import { shotAt } from './shots'
import type { CameraDoc } from './types'

export function Overlay({ doc, frame }: { doc: CameraDoc; frame: number }) {
  const shot = shotAt(doc, frame)
  const current = shot.frames[frame - shot.start]
  const draw = useCallback<Draw>((context, size) => {
    if (current) drawOverlay(context, size, doc, shot, current)
  }, [doc, shot, current])
  return <Canvas draw={draw} className="camera-overlay" aria-label="Camera grid on the video" />
}
