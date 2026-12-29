/** The people of a scene: chosen on the video, made by the server, told apart. */
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import People from './people'

beforeEach(() => {
  localStorage.clear()
  vi.stubGlobal('matchMedia', () => ({ matches: true }))
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
})
afterEach(() => { cleanup(); vi.useRealTimers(); vi.restoreAllMocks(); vi.unstubAllGlobals(); window.history.replaceState(null, '', '/') })

const media = { audio: false, width: 320, height: 200, fps: 10, frameCount: 60, duration: 6 }
type FakeJob = { id: string; name: string; status: string; subjectAnchors: object[]; error?: string | null; anchorsVersion: string }
const job = (id: string, extra: Partial<FakeJob> = {}) => ({ id, name: 'fight.mp4', status: 'ready', progress: 1, videoUrl: '/v', rigUrl: '/r',
  mohoUrl: '/m', media, subjectAnchors: [], anchorsVersion: 'v', ...extra })

type Person = { chooseAgain?: boolean; job: string; name: string; frame: number; point: number[]; state: string; progress: number; error: string | null; place?: number; note?: string; stage?: string; count?: string; left?: number }
type Fake = { id: string; video: string; scene: string | null; name: string; finished: boolean; pending: boolean; people: Person[] }
const person = (id: string, name: string, state: string, error: string | null = null): Person => ({ job: id, name, frame: 0, point: [5, 5], state, progress: state === 'done' ? 1 : .4, error })

/** A server with jobs, one scene, its builds and one question. It keeps every answer, as the real one does. */
function server(jobs: Record<string, ReturnType<typeof job>>, members: { job: string; label: string }[] = [], builds: Fake[] = []) {
  const calls: { method: string; url: string; body: Record<string, unknown> }[] = []
  const state = { unsure: undefined as object | undefined, members, builds, answered: false, absent: [] as object[], still: [] as object[], last: undefined as object | undefined, refuse: '' }
  const scene = () => ({ id: 's1', name: 'fight', videoUrl: '/v', members: state.members.map((member, k) => ({ ...member, id: `P${k + 1}`, rigUrl: '/r', mohoUrl: '/m' })) })
  const question = { id: 'q1', member: 'P2', job: 'b', label: 'Ann', start: 10, end: 20, candidates: [{ n: 0, picture: '/p0' }, { n: 1, picture: '/p1', heldBy: 'P1' }], note: 'Skeleton lost at frames 12–15.' }
  const said = (kind: string) => ({ kind, job: 'b', label: 'Ann', start: 10, end: 20, by: 'user' })
  vi.stubGlobal('fetch', vi.fn((url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET'
    const body = init?.body ? JSON.parse(init.body as string) as Record<string, unknown> : {}
    if (method !== 'GET') calls.push({ method, url, body })
    const reply = (value: unknown, status = 200) => Promise.resolve(new Response(JSON.stringify(value), { status }))
    const [path, query] = url.split('?')
    if (path!.startsWith('/api/scene-builds')) {
      if (method === 'GET') return reply({ builds: query ? state.builds : state.builds.filter(build => !build.finished) })
      if (path === '/api/scene-builds') {
        const people = (body.people as { name: string }[]).map((one, k) => person(`n${k}`, one.name, 'running'))
        state.builds = [{ id: 'bd', video: body.video as string, scene: null, name: 'fight', finished: false, pending: true, people }]
        return reply(state.builds[0], 202)
      }
      if (method === 'DELETE' && path === '/api/scene-builds/bd') state.builds = []
      return reply({}, 202)
    }
    const id = path!.match(/^\/api\/videos\/(\w+)$/)?.[1]
    if (id) return reply(jobs[id])
    if (url === '/api/scenes/s1' && method === 'PUT') { state.members = body.members as typeof members; return reply(scene()) }
    if (url === '/api/scenes/s1') return reply(scene())
    if (url === '/api/scenes/s1/cast' && method === 'GET') {
      return reply({ status: 'ready', questions: state.answered || state.absent.length ? [] : [{ ...question, unsure: state.unsure }], notHere: state.absent, stillMissing: state.still, last: state.last })
    }
    if (url === '/api/scenes/s1/cast' && state.refuse) return reply({ error: state.refuse }, 409)
    if (url === '/api/scenes/s1/cast') {
      if (body.answer === 'undo_last') { state.answered = false; state.absent = []; state.last = undefined }
      else if (body.answer === 'undo') state.absent = []
      else if (body.answer === 'other') return reply({ manual: { job: 'b', frames: [10, 19] } })
      else if (body.answer === 'not_here') { state.absent = [{ ...question, id: 'n1', by: 'user' }]; state.last = said('not_here') }
      else { state.answered = true; state.last = said(body.answer === 'at' ? 'hand' : 'pick') }
      return reply({}, 202)
    }
    return reply({ error: 'unknown' }, 404)
  }))
  return { calls, state }
}

const click = async (name: string | RegExp) => fireEvent.click(await screen.findByRole('button', { name }))
async function choose(name: string) {
  await click(/^Place person at frame/)
  const layer = screen.getByRole('button', { name: 'Choose the person on the video' })
  fireEvent.keyDown(layer, { key: 'Enter' })
  fireEvent.change(await screen.findByRole('textbox', { name: 'Name' }), { target: { value: name } })
  await click('Add')
  expect(screen.getByRole('button', { name: /^Place person at frame/ })).toHaveFocus()
}

it('sends everybody in one request and then only shows what the server is doing', async () => {
  const { calls } = server({ a: job('a') })
  render(<People jobId="a" />)
  await choose('Ben')
  await choose('Ann')
  await click('Start building 2 people')
  expect(await screen.findByText('You can close the page', { exact: false })).toBeInTheDocument()
  expect(screen.getAllByText('Building 40%')).toHaveLength(2)
  expect(calls.map(call => `${call.method} ${call.url}`)).toEqual(['POST /api/scene-builds'])
  expect(calls[0]!.body).toEqual({ video: 'a', by: 'user', people: [{ name: 'Ben', frame: 0, point: [160, 100] }, { name: 'Ann', frame: 0, point: [160, 100] }] })
  expect(localStorage).toHaveLength(0)
})

const two = () => ({ a: job('a', { status: 'complete' }), b: job('b', { status: 'complete' }) })
const members = () => [{ job: 'a', label: 'Ben' }, { job: 'b', label: 'Ann' }]
const building = (scene: string | null, finished: boolean, ...people: Person[]): Fake => ({ id: 'bd', video: 'a', scene, name: 'fight', finished,
  pending: !finished && people.some(one => one.state !== 'failed' && (one.state !== 'done' || scene === null)), people })

it('opened anew on the video: shows the build in progress, and can cancel it', async () => {
  const { calls } = server({ a: job('a') }, [], [building(null, false, person('a', 'Ben', 'done'), person('b', 'Ann', 'waiting'))])
  vi.stubGlobal('confirm', () => true)
  render(<People jobId="a" />)
  expect(await screen.findByText('Waiting')).toBeInTheDocument()
  expect(screen.queryByRole('region', { name: 'Choose people' })).toBeNull()
  await click('Cancel build')
  expect(await screen.findByRole('region', { name: 'Choose people' })).toBeInTheDocument()
  expect(calls.map(call => `${call.method} ${call.url}`)).toEqual(['DELETE /api/scene-builds/bd'])
  // nobody has to be placed again
  expect(screen.getByRole('button', { name: 'Start building 2 people' })).toBeEnabled()
  await click('Start building 2 people')
  expect(calls.at(-1)!.body).toMatchObject({ people: [{ name: 'Ben', frame: 0 }, { name: 'Ann', frame: 0 }] })
})

it('opened anew on the video after the end: goes to the scene it became', async () => {
  server(two(), members(), [building('s1', true, person('a', 'Ben', 'done'), person('b', 'Ann', 'done'))])
  render(<People jobId="a" />)
  expect(await screen.findByText('· 1 question left')).toBeInTheDocument()
  expect(window.location.search).toBe('?scene=s1&people=1')
})

it('keeps asking when everybody is read but the scene is not made yet', async () => {
  const { state } = server(two(), members(), [building(null, false, person('a', 'Ben', 'done'), person('b', 'Ann', 'done'))])
  render(<People jobId="a" />)
  expect(await screen.findByRole('region', { name: 'Building' })).toBeInTheDocument()
  state.builds = [building('s1', true, person('a', 'Ben', 'done'), person('b', 'Ann', 'done'))]
  expect(await screen.findByText('· 1 question left', undefined, { timeout: 4000 })).toBeInTheDocument()
})

it('says who is missing from the scene and runs that person again', async () => {
  const { calls } = server(two(), [members()[0]!], [building('s1', false, person('a', 'Ben', 'done'), person('b', 'Ann', 'failed', 'Nobody found at that point.'))])
  render(<People sceneId="s1" />)
  expect(await screen.findByText('Still missing from the scene')).toBeInTheDocument()
  expect(screen.getByText('Nobody found at that point.')).toBeInTheDocument()
  await click('Run this person again')
  await waitFor(() => expect(calls.at(-1)).toMatchObject({ method: 'POST', url: '/api/scene-builds/bd/people/b' }))
})

it('offers only choosing again for a click that would end the same way', async () => {
  const lost = { ...person('b', 'Ann', 'failed', 'Cannot separate Ann at the clicked point, frame 42'), chooseAgain: true }
  const { calls } = server(two(), members(), [building('s1', false, person('a', 'Ben', 'done'), lost)])
  render(<People sceneId="s1" />)
  expect(await screen.findByText('Cannot separate Ann at the clicked point, frame 42')).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: 'Run this person again' })).toBeNull()
  expect(screen.queryByRole('button', { name: 'Remove' })).toBeNull()
  await click('Remove and choose again')
  expect(calls.map(call => `${call.method} ${call.url}`)).toEqual(['DELETE /api/scene-builds/bd/people/b'])
})

it('takes an answer by key or click, says by a person, and undoes what the server last kept', async () => {
  const { calls } = server(two(), members())
  render(<People sceneId="s1" />)
  expect(await screen.findByText('· 1 question left')).toBeInTheDocument()
  expect(screen.getByText('now P1')).toBeInTheDocument()
  act(() => { fireEvent.keyDown(document.body, { key: 'x' }) })
  expect(await screen.findByText(/Ann is not there, frames 11 to 20/)).toBeInTheDocument()
  expect(calls.at(-1)!.body).toEqual({ id: 'q1', answer: 'not_here', by: 'user' })
  await click('Undo Ann, frames 11 to 20 (Z)')
  expect(await screen.findByRole('img', { name: 'Person number 1' })).toBeInTheDocument()
  expect(calls.at(-1)!.body).toEqual({ id: 'last', answer: 'undo_last', by: 'user' })
  await click(/This person \(2\)/)
  expect(await screen.findByText('No questions left.', { exact: false })).toBeInTheDocument()
  expect(calls.at(-1)!.body).toEqual({ id: 'q1', answer: 1, by: 'user' })
})

it('offers the undo to a page that did not give the answer, after a reload too', async () => {
  const { calls, state } = server(two(), members())
  state.answered = true
  state.last = { kind: 'pick', job: 'b', label: 'Ann', start: 10, end: 20, by: 'user' }
  render(<People sceneId="s1" />)
  await screen.findByRole('button', { name: /^Undo Ann/ })
  act(() => { fireEvent.keyDown(document.body, { key: 'z' }) })
  await waitFor(() => expect(calls.at(-1)!.body).toEqual({ id: 'last', answer: 'undo_last', by: 'user' }))
  expect(await screen.findByRole('img', { name: 'Person number 1' })).toBeInTheDocument()
})

it('shows what an answer about a part of a shot covers', async () => {
  server(two(), members())
  render(<People sceneId="s1" />)
  expect(await screen.findByText('Skeleton lost at frames 12–15.')).toBeInTheDocument()
})

it('lists what was picked and still has no skeleton', async () => {
  const { state } = server(two(), members())
  state.still = [{ job: 'b', label: 'Ann', start: 10, end: 20, gone: [[12, 15]] }]
  render(<People sceneId="s1" />)
  expect(await screen.findByText(/Ann: chosen, still no skeleton yet, frames 13 to 15/)).toBeInTheDocument()
})

it('lets the person be shown by hand when none of the pictures is right', async () => {
  const { calls } = server(two(), members())
  render(<People sceneId="s1" />)
  await click(/^None of these/)
  await screen.findByRole('button', { name: /^Point at this person at frame 11/ })
  await click(/^Point at this person at frame/)
  fireEvent.keyDown(screen.getByRole('button', { name: 'Choose the person on the video' }), { key: 'Enter' })
  await waitFor(() => expect(calls.at(-1)!.body).toEqual({ id: 'b', answer: 'at', frame: 10, point: [160, 100], start: 10, end: 20, by: 'user' }))
  expect(calls.at(-1)!.url).toBe('/api/scenes/s1/cast')
})

it('takes a person out of the scene after asking', async () => {
  const { state } = server(two(), members())
  vi.stubGlobal('confirm', () => true)
  render(<People sceneId="s1" />)
  fireEvent.click((await screen.findAllByRole('button', { name: 'Remove from scene' }))[0]!)
  await waitFor(() => expect(state.members).toEqual([{ job: 'b', label: 'Ann' }]))
})

it('says why an answer was refused, even when an earlier run of that person had failed', async () => {
  const { state } = server({ ...two(), b: job('b', { status: 'complete', error: 'The last run failed.' }) }, members())
  state.last = { kind: 'pick', job: 'b', label: 'Ann', start: 10, end: 20, by: 'user' }
  state.refuse = 'This person is now P1.'
  render(<People sceneId="s1" />)
  expect(await screen.findByText('The last run failed.')).toBeInTheDocument()
  await click(/This person \(2\)/)
  expect(await screen.findByText('This person is now P1.')).toBeInTheDocument()
  await new Promise(done => setTimeout(done, 100))
  expect(screen.getByText('This person is now P1.')).toBeInTheDocument()
})

it('says the place in the line, and what a run waits for', async () => {
  server({ a: job('a') }, [], [building(null, false, { ...person('a', 'Ben', 'running'), note: 'The graphics card is busy, retrying in 20 seconds.' },
    { ...person('b', 'Ann', 'waiting'), place: 1 })])
  render(<People jobId="a" />)
  expect(await screen.findByText('Waiting · place 1 in the queue')).toBeInTheDocument()
  expect(screen.getByText('The graphics card is busy, retrying in 20 seconds.')).toBeInTheDocument()
})

it('names the step each person is at and how long it still needs', async () => {
  server({ a: job('a') }, [], [building(null, false, { ...person('a', 'Ben', 'running'), stage: 'Reading joints', count: '49/75', left: 170 },
    { ...person('b', 'Ann', 'running'), stage: 'Tracking people' })])
  render(<People jobId="a" />)
  expect(await screen.findByText('Reading joints 49/75 · this step: about 3 min left')).toBeInTheDocument()
  expect(screen.getByText('Tracking people')).toBeInTheDocument()
})

it('draws the chosen people on the video and keeps them over a reload until the build is asked for', async () => {
  const { calls } = server({ a: job('a') })
  const first = render(<People jobId="a" />)
  await choose('Ben')
  expect(first.container.querySelector('.chosen text')).toHaveTextContent('Ben')
  first.unmount()
  const again = render(<People jobId="a" />)
  await screen.findByRole('button', { name: 'Start building 1 person' })
  expect(again.container.querySelectorAll('.chosen circle')).toHaveLength(1)
  await click('Start building 1 person')
  await screen.findByText('You can close the page', { exact: false })
  expect(calls.at(-1)!.body.people).toEqual([{ name: 'Ben', frame: 0, point: [160, 100] }])
  expect(localStorage).toHaveLength(0)
})

it('shows with the question why the agent could not tell', async () => {
  const { state } = server({ a: job('a'), b: job('b') }, [{ job: 'a', label: 'Ben' }, { job: 'b', label: 'Ann' }])
  state.unsure = { by: 'agent', reason: 'two people overlap, no face visible' }
  render(<People sceneId="s1" />)
  expect(await screen.findByText(/The agent is not sure: two people overlap/)).toBeInTheDocument()
})
