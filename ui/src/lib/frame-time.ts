/** The one conversion between a frame and a <video>'s time. A seek aims at the
 * middle of the frame: asked for k/fps exactly, a browser often shows frame k-1.
 * "Time" counts from the video's first frame, which need not be the player's 0. */
import { useEffect, useLayoutEffect, useRef } from 'react'
import type { RefObject } from 'react'

const starts = new WeakMap<HTMLVideoElement, number>()

/** The frame on screen at a time; the margin absorbs rounding at a frame's start. */
export const frameAt = (time: number, fps: number, count = Infinity) =>
  Math.max(0, Math.min(count - 1, Math.floor(time * fps + .02)))

export const timeOf = (frame: number, fps: number) => (frame + .5) / fps

/** Call when the metadata arrives: the player then stands on the first frame. */
export function noteStart(video: HTMLVideoElement) {
  if (!starts.has(video)) starts.set(video, video.currentTime)
}

export const shownTime = (video: HTMLVideoElement, time = video.currentTime) => time - (starts.get(video) ?? 0)

/** Seek to a frame; returns the time it is at. */
export function seekFrame(video: HTMLVideoElement, frame: number, fps: number) {
  // Before the video is read, currentTime is only what we ask for: not its start.
  if (!video.readyState) starts.set(video, 0)
  const time = timeOf(frame, fps)
  video.currentTime = (starts.get(video) ?? 0) + time
  return time
}

/** Report the time of each frame the browser actually puts on screen, where it can. */
export function usePresentedFrames(player: RefObject<HTMLVideoElement | null>, key: unknown,
  onFrame: (time: number, seeking: boolean) => void) {
  const latest = useRef(onFrame)
  useLayoutEffect(() => { latest.current = onFrame })
  useEffect(() => {
    const video = player.current
    if (!video || !video.requestVideoFrameCallback) return
    let handle = 0
    function sync(_now: number, { mediaTime }: VideoFrameCallbackMetadata) {
      latest.current(shownTime(video!, mediaTime), video!.seeking)
      handle = video!.requestVideoFrameCallback(sync)
    }
    handle = video.requestVideoFrameCallback(sync)
    return () => video.cancelVideoFrameCallback(handle)
  }, [player, key])
}
