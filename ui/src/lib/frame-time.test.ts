import { describe, expect, it } from 'vitest'
import { frameAt, noteStart, seekFrame, shownTime, timeOf } from './frame-time'

const RATES = [24000 / 1001, 24, 30000 / 1001, 30, 60000 / 1001, 60]
const player = (currentTime = 0, readyState = 1) => ({ currentTime, readyState, seeking: false }) as HTMLVideoElement

describe('frame <-> time', () => {
  it('aims at the middle of a frame and reads it back, also from the frame start', () => {
    for (const fps of RATES) {
      for (let frame = 0; frame < 5000; frame++) {
        expect(timeOf(frame, fps) * fps - frame).toBeCloseTo(.5)
        expect(frameAt(timeOf(frame, fps), fps)).toBe(frame)
        expect(frameAt(frame / fps, fps)).toBe(frame)
        // a presented frame's own time, rounded by the browser to microseconds
        expect(frameAt(Math.round(frame / fps * 1e6) / 1e6, fps)).toBe(frame)
      }
    }
  })

  it('stays inside the video', () => {
    expect(frameAt(-1, 30, 90)).toBe(0)
    expect(frameAt(3, 30, 90)).toBe(89)
  })

  it('counts from the first frame of a video that does not start at 0', () => {
    const video = player(1.5)
    noteStart(video)
    const time = seekFrame(video, 3, 30)
    expect(video.currentTime).toBeCloseTo(1.5 + 3.5 / 30)
    expect(time).toBeCloseTo(3.5 / 30)
    expect(frameAt(shownTime(video), 30)).toBe(3)
    expect(frameAt(shownTime(video, 1.5 + 4 / 30), 30)).toBe(4)
  })

  it('does not take a position asked for before the video was read as its start', () => {
    const video = player(0, 0)
    seekFrame(video, 12, 24)
    noteStart(video)
    expect(shownTime(video)).toBeCloseTo(12.5 / 24)
  })
})
