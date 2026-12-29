import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'
import { unfoundShots, type Job, type Rig } from './data'
import { RigNotices } from './notices'

afterEach(cleanup)

const rig = (presence: string, cuts = [20, 24, 40]) => ({
  fps: 10, width: 320, height: 200, bones: [], cuts,
  frames: Array.from({ length: 60 }, (_, index) => ({ joints: {}, subjectPresence: index < 20 ? 'tracked' : presence })),
}) as unknown as Rig

it('lists the shots without one tracked frame, in one quiet line', () => {
  // 20-23 is shorter than half a second; 40-59 follows 24-39
  expect(unfoundShots(rig('unconfirmed'))).toEqual([[24, 40], [40, 60]])
  render(<RigNotices job={null} rig={rig('unconfirmed')} />)
  expect(screen.getByText(/Person not found at: frame 25–40, 41–60/)).toBeTruthy()
  expect(screen.queryByRole('status')).toBeNull()
  expect(screen.queryByRole('alert')).toBeNull()
})

it('leaves out the shots the person was said not to be in', () => {
  render(<RigNotices job={{ notHere: [[24, 40]] } as unknown as Job} rig={rig('unconfirmed')} />)
  expect(screen.getByText(/Person not found at: frame 41–60\./)).toBeTruthy()
})

it('still shows a shot only an agent called empty, and says who said so', () => {
  render(<RigNotices job={{ agentNotHere: [[24, 40]] } as unknown as Job} rig={rig('unconfirmed')} />)
  expect(screen.getByText(/Person not found at: frame 41–60\./)).toBeTruthy()
  expect(screen.getByText(/The agent says this person is not in: frame 25–40\./)).toBeTruthy()
})

it('names a few stretches and counts the rest', () => {
  const cuts = [20, 26, 32, 38, 44, 50]
  render(<RigNotices job={null} rig={rig('unconfirmed', cuts)} />)
  expect(screen.getByText(/frame 21–26, 27–32, 33–38, 39–44 and 2 more\./)).toBeTruthy()
})

it('says nothing when every shot has a tracked frame or the rig has no subject', () => {
  expect(unfoundShots(rig('tracked'))).toEqual([])
  expect(unfoundShots({ ...rig('unconfirmed'), frames: [{ joints: {} }] } as unknown as Rig)).toEqual([])
})
