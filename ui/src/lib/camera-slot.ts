/** What a video view offers to, and takes from, the camera feature. Types only:
 * the two features never import each other, app/ joins them. */
import type { ReactNode } from 'react'

type CanvasPoint = [number, number]

/** The stabilised world of one frame, laid out on a canvas of a given size. */
export type Placement = {
  /** Source-picture pixel to canvas pixel. */
  place: (x: number, y: number, sourceWidth: number, sourceHeight: number) => CanvasPoint
  /** The picture frame: top left, top right, bottom right, bottom left. */
  outline: CanvasPoint[]
  /** Static background points. */
  marks: CanvasPoint[]
}
export type Follow = { place: ((size: { width: number; height: number }) => Placement) | null; note: string }

export type CameraSlot = {
  /** Toggles that belong with the video controls. */
  tools: ReactNode
  /** Drawn over the original video. */
  videoOverlay: ReactNode
  /** The shot strip under the transport. */
  timeline: ReactNode
  section: ReactNode
  /** Changes when the camera does; what depends on it is then read again. */
  stamp?: string
  /** null until a camera exists. */
  follow: Follow | null
}
export type CameraSlotInput = { jobIds: string[]; name: string; time: number; picture?: number; seek: (time: number) => void }
export type UseCameraSlot = (input: CameraSlotInput) => CameraSlot

const none: CameraSlot = { tools: null, videoOverlay: null, timeline: null, section: null, follow: null }
export const useNoCamera: UseCameraSlot = () => none
