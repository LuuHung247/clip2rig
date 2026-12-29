import { describe, expect, it } from 'vitest'
import { detectionSpans, presenceNote, shotPresence, uncertainSpans } from './data'
import type { Rig } from './data'

describe('shotPresence', () => {
  it('marks only shots where the subject appears at least once', () => {
    const frames = Array.from({ length: 9 }, (_, index) => ({ joints: {}, available: index === 1 || index === 7 }))
    const rig: Rig = { fps: 30, width: 10, height: 10, bones: [], frames, cuts: [3, 6] }
    expect(Array.from(shotPresence(rig))).toEqual([1, 1, 1, 0, 0, 0, 1, 1, 1])
  })

  it('treats a rig without cuts as one shot', () => {
    const rig: Rig = { fps: 30, width: 10, height: 10, bones: [], frames: [{ joints: {}, available: false }, { joints: {}, available: true }] }
    expect(Array.from(shotPresence(rig))).toEqual([1, 1])
  })
})

it('groups playable gap markers by reason without merging through a cut or a visible frame', () => {
  const hidden = { joints: {}, available: false }
  const rig: Rig = { fps: 30, width: 10, height: 10, bones: [], cuts: [2], frames: [
    hidden, hidden, hidden, { ...hidden, subjectPresence: 'tracked' },
    { joints: {} }, { ...hidden, subjectPresence: 'out_of_view' },
  ] }
  expect(detectionSpans(rig)).toEqual([
    { start: 0, end: 2, reason: 'unknown' }, { start: 2, end: 3, reason: 'unknown' },
    { start: 3, end: 4, reason: 'pose' }, { start: 5, end: 6, reason: 'absent' },
  ])
})

describe('presenceNote', () => {
  it('leaves older gaps unconfirmed and uses explicit visibility evidence when present', () => {
    const hidden = { joints: {}, available: false }
    expect(presenceNote(hidden)).toContain('Not known')
    expect(presenceNote({ ...hidden, subjectPresence: 'out_of_view' })).toContain('left the frame')
    expect(presenceNote({ ...hidden, subjectPresence: 'lost_track' })).toContain('not tracked')
    expect(presenceNote({ ...hidden, subjectPresence: 'recovered' })).toContain('too few joints')
    const why = 'Not known whether this range belongs to P1 or P2.'
    expect(presenceNote({ ...hidden, subjectPresence: 'unconfirmed', unavailableReason: why })).toBe(why)
  })
})

describe('uncertainSpans', () => {
  const doubt = (bones: string[]) => ({ joints: {}, uncertain: bones })
  const sure = { joints: {} }
  const three = ['left_knee', 'left_hind_paw', 'neck']
  // At 12 fps: stretches closer than 3 frames join, stretches under 2 frames are dropped.
  const rig = (frames: Rig['frames'], cuts?: number[]): Rig => ({ fps: 12, width: 10, height: 10, bones: [], frames, cuts })

  it('marks frames with three or more doubted bones and names the most doubted', () => {
    const frames = [sure, doubt(['left_knee']), doubt(three), doubt([...three, 'nose']), doubt(['left_knee', 'nose', 'neck']), sure]
    expect(uncertainSpans(rig(frames))).toEqual([{ start: 2, end: 5, bones: ['left_knee', 'neck', 'left_hind_paw'] }])
  })

  it('joins close stretches, not across a cut, and drops lone frames and hidden ones', () => {
    const frames = [doubt(three), sure, doubt(three), sure, sure, sure, doubt(three), sure, sure, sure,
      doubt(three), doubt(three), doubt(three), { ...doubt(three), available: false }]
    expect(uncertainSpans(rig(frames, [11])).map(({ start, end }) => [start, end])).toEqual([[0, 3], [11, 13]])
  })
})
