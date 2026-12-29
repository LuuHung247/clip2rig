/** The camera in space, turned by dragging or with the keyboard. */
import { useCallback, useMemo, useRef, useState } from 'react'
import type { KeyboardEvent, PointerEvent } from 'react'
import { Canvas } from './canvas'
import type { Draw } from './canvas'
import { DEFAULT_ORBIT, drawScene } from './draw'
import type { Orbit } from './draw'
import { drawWorld, drawWorldCamera, worldScene } from './draw-world'
import { shotsIn } from './place'
import type { CameraDoc, CameraFrame, Shot } from './types'

const DRAG = .008
const KEY = .15
const PITCH_LIMIT = 1.5

const turn = (orbit: Orbit, yaw: number, pitch: number, zoom = 1): Orbit => ({
  yaw: orbit.yaw + yaw,
  pitch: Math.max(-PITCH_LIMIT, Math.min(PITCH_LIMIT, orbit.pitch + pitch)),
  zoom: Math.max(.3, Math.min(5, orbit.zoom * zoom)),
})

const keys: Record<string, [number, number, number?]> = {
  ArrowLeft: [-KEY, 0], ArrowRight: [KEY, 0], ArrowUp: [0, -KEY], ArrowDown: [0, KEY],
  '+': [0, 0, 1.2], '=': [0, 0, 1.2], '-': [0, 0, 1 / 1.2],
}

type Props = {
  doc: CameraDoc; shot: Shot; frame: CameraFrame
  /** Kept by the parent, so a shot without a camera does not reset the choice. */
  whole: boolean
  onWhole: (whole: boolean) => void
}

/** The scene of the current group, the same object for every shot of it. */
function useWorld(doc: CameraDoc, group: number | undefined, wanted: boolean) {
  const shots = useMemo(() => shotsIn(doc, group), [doc, group])
  const scene = useMemo(() => wanted && shots.length > 1 ? worldScene(doc, shots) : null, [doc, shots, wanted])
  return { offered: shots.length > 1, scene }
}

export function OrbitView({ doc, shot, frame, whole, onWhole }: Props) {
  const [orbit, setOrbit] = useState(DEFAULT_ORBIT)
  const held = useRef<{ x: number; y: number } | null>(null)
  const { offered, scene } = useWorld(doc, shot.world?.group, whole)
  // In the world view this layer ignores the frame: playing repaints only the camera above.
  const moving = scene ? null : frame
  const draw = useCallback<Draw>((context, size) => {
    if (scene) drawWorld(context, size, doc, scene, shot, orbit)
    else if (moving) drawScene(context, size, doc, shot, moving, orbit)
  }, [doc, shot, moving, orbit, scene])
  const drawCamera = useCallback<Draw>((context, size) => {
    if (scene) drawWorldCamera(context, size, doc, scene, shot, frame, orbit)
  }, [doc, shot, frame, orbit, scene])
  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const from = held.current
    if (!from) return
    held.current = { x: event.clientX, y: event.clientY }
    setOrbit(value => turn(value, -(event.clientX - from.x) * DRAG, -(event.clientY - from.y) * DRAG))
  }
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = keys[event.key]
    if (!step) return
    event.preventDefault()
    setOrbit(value => turn(value, ...step))
  }
  return <figure className={`camera-space${scene ? ' is-world' : ''}`}>
    {offered && <div className="camera-views" role="group" aria-label="Space shown">
      <button type="button" aria-pressed={!whole} onClick={() => onWhole(false)}>This shot</button>
      <button type="button" aria-pressed={whole} onClick={() => onWhole(true)}>Whole world</button>
    </div>}
    <div className="camera-orbit" tabIndex={0} role="group"
      aria-label={`Camera in ${scene ? 'the shared world' : 'space'}. Drag or use the arrow keys to rotate, plus and minus to zoom.`}
      onKeyDown={onKeyDown} onPointerMove={onPointerMove}
      onPointerDown={event => {
        held.current = { x: event.clientX, y: event.clientY }
        event.currentTarget.setPointerCapture?.(event.pointerId)
      }}
      onPointerUp={() => { held.current = null }} onPointerCancel={() => { held.current = null }}>
      <Canvas draw={draw} aria-hidden="true" />
      {scene && <Canvas draw={drawCamera} aria-hidden="true" />}
    </div>
    <figcaption>
      <span><i className="is-camera" />Camera</span>
      <span><i className="is-path" />{scene ? 'Current shot' : 'Path and background points'}</span>
      {scene && <span><i className="is-other" />Other shots in the same world</span>}
      <span><i className="is-plane" />First frame of the shot</span>
      <button type="button" className="camera-link" onClick={() => setOrbit(DEFAULT_ORBIT)}>Reset view</button>
    </figcaption>
  </figure>
}
