import { act, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import ProductList from './product-list'
import { flip, rise } from './opening'

const done = { code: 'done', text: 'Done', progress: 1 }
const judged = (verdict: string, text: string) => ({ verdict, text, mark: text, state: 'checked', unchecked: null })
const product = (id: string, name: string, extra: object = {}) => ({
  kind: 'scene', id, name, createdAt: Date.now() / 1000, url: `/?scene=${id}`, page: `/outputs/scene/${id}`,
  api: `/api/outputs/scene/${id}`, base: `/api/scenes/${id}`, seconds: 78.4,
  people: [{ id: 'P1', label: 'Girl', url: '/?video=a' }, { id: 'P2', label: 'Man in black', url: '/?video=b' }],
  camera: true, tracked: true, state: done, quality: judged('PASS', 'Passed'), updating: false,
  pictures: { columns: 4, tile: [480, 270], frames: Array(12).fill(0), posterUrl: `/${id}.jpg`, sheetUrl: `/${id}-sheet.jpg` },
  film: null, filmJob: { state: 'idle', waiting: false }, versions: [], ...extra,
})
const products = [
  product('a', 'Đorđe fight', { quality: judged('LOOK', '3 spots to look at') }),
  product('b', 'Bboy', { state: { code: 'running', text: 'Processing 40 %', progress: .4 } }),
  product('c', 'Couple dance'),
  product('d', 'Álbum damaged', { state: { code: 'failed', text: 'Failed: P1: out of memory', progress: 0 }, quality: null }),
]

let shown: object[]
let bin: object[]
let refused = ''
const sent = vi.fn()
const json = (body: unknown, status = 200) => Promise.resolve(new Response(JSON.stringify(body), { status }))
const names = () => within(screen.getByRole('region', { name: 'Film list' })).getAllByRole('heading').map(item => item.textContent)
const row = (name: string) => screen.getByRole('heading', { name }).closest('li')!

beforeEach(() => {
  shown = products
  bin = []
  refused = ''
  sent.mockClear()
  sessionStorage.clear()
  vi.stubGlobal('matchMedia', () => ({ matches: true }))
  vi.stubGlobal('fetch', vi.fn((url: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET'
    if (method !== 'GET') {
      if (refused) return json({ error: refused }, 409)
      sent(method, url, JSON.parse(init!.body as string))
      const id = url.split('/')[4]
      const mine = (item: object) => (item as { id: string }).id === id
      if (method === 'DELETE') { bin = shown.filter(mine); shown = shown.filter(item => !mine(item)) }
      if (method === 'POST') { shown = [...shown, ...bin.filter(mine)]; bin = [] }
      if (method === 'PATCH') shown = shown.map(item => mine(item) ? { ...item, name: 'New name' } : item)
      return json({})
    }
    if (url.endsWith('view=list')) return json({ products: shown, broken: [], removed: bin.length })
    return url.endsWith('view=removed') ? json({ products: bin }) : json({}, 404)
  }))
})
afterEach(() => { vi.useRealTimers(); window.history.replaceState(null, '', '/') })

it('says of each product in words what it is, how good it is, and links to it', async () => {
  render(<ProductList />)
  const link = await screen.findByRole('link', { name: 'Đorđe fight' })
  expect(link).toHaveAttribute('href', '/?scene=a')
  expect(row('Đorđe fight')).toHaveTextContent('3 spots to look at')
  expect(row('Đorđe fight')).toHaveTextContent('1:182 peopleHas camera')
  expect(row('Bboy')).toHaveTextContent('Processing 40 %')
  expect(row('Álbum damaged')).toHaveTextContent('Failed: P1: out of memory')
  expect(within(row('Bboy')).getByRole('link', { name: 'Follow Bboy' })).toBeInTheDocument()
  expect(within(row('Bboy')).getByRole('button', { name: 'Download Bboy' })).toBeInTheDocument()
})

it('shows the words the server has for an outdated result, short in the row', async () => {
  const old = { verdict: 'UNCHECKED', text: 'Not rechecked · old result: Not passed (outdated)', unchecked: null,
    state: 'outdated', mark: 'Not rechecked' }
  shown = [product('a', 'One', { quality: old }), product('b', 'Two', { quality: { ...old, state: 'waiting', mark: 'Waiting for recheck',
    text: 'Waiting for recheck · old result: Not passed (outdated)' } })]
  render(<ProductList />)
  await screen.findByRole('heading', { name: 'One' })
  expect(row('One')).toHaveTextContent('Not rechecked')
  expect(row('Two')).toHaveTextContent('Waiting for recheck')
})

it('searches without accents, filters and sorts, and keeps all of it in the address', async () => {
  const user = userEvent.setup()
  render(<ProductList />)
  await screen.findByRole('heading', { name: 'Bboy' })
  const filter = (name: RegExp) => user.click(screen.getByRole('link', { name }))
  await filter(/^Needs a look 2/)
  expect(names()).toEqual(['Đorđe fight', 'Álbum damaged'])
  expect(window.location.search).toBe('?show=look')
  await filter(/^Waiting or running 1/)
  expect(names()).toEqual(['Bboy'])
  await filter(/^Passed 1/)
  expect(names()).toEqual(['Couple dance'])
  await filter(/^All 4/)
  await user.selectOptions(screen.getByRole('combobox', { name: 'Sort' }), 'name')
  expect(names()).toEqual(['Álbum damaged', 'Bboy', 'Couple dance', 'Đorđe fight'])
  await user.type(screen.getByRole('searchbox', { name: 'Search by name' }), 'dorde')
  expect(names()).toEqual(['Đorđe fight'])
  expect(window.location.search).toBe('?sort=name&q=dorde')
  expect(sessionStorage.getItem('clip2rig.list')).toBe('/?sort=name&q=dorde')
  await user.type(screen.getByRole('searchbox'), 'zz')
  expect(screen.getByText('No film has that name.')).toBeInTheDocument()
})

it('opens with the view of the address', async () => {
  window.history.replaceState(null, '', '/?show=pass&sort=name')
  render(<ProductList />)
  await screen.findByRole('heading', { name: 'Couple dance' })
  expect(names()).toEqual(['Couple dance'])
  expect(screen.getByRole('link', { name: /^Passed/ })).toHaveAttribute('aria-current', 'page')
})

it('asks before it removes, undoes it, and shows what is in the bin', async () => {
  const user = userEvent.setup()
  render(<ProductList />)
  await screen.findByRole('heading', { name: 'Couple dance' })
  const ask = async () => {
    await user.click(screen.getByRole('button', { name: 'More actions for Couple dance' }))
    await user.click(screen.getByRole('button', { name: 'Delete' }))
  }
  await ask()
  expect(sent).not.toHaveBeenCalled()
  await user.click(screen.getByRole('button', { name: 'Cancel' }))
  expect(screen.getByRole('button', { name: 'Delete' })).toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: 'Delete' }))
  await user.click(screen.getByRole('button', { name: 'Move to trash' }))
  expect(await screen.findByText(/Moved Couple dance to the trash/)).toBeInTheDocument()
  expect(sent).toHaveBeenLastCalledWith('DELETE', '/api/outputs/scene/c', { by: 'user', clip: true })
  await vi.waitFor(() => expect(names()).not.toContain('Couple dance'))
  await user.click(screen.getByRole('button', { name: 'Undo' }))
  expect(await screen.findByRole('heading', { name: 'Couple dance' })).toBeInTheDocument()
  expect(sent).toHaveBeenLastCalledWith('POST', '/api/outputs/scene/c/restore', { by: 'user', clip: true })

  await ask()
  await user.click(screen.getByRole('button', { name: 'Move to trash' }))
  await user.click(await screen.findByRole('link', { name: 'Trash 1' }))
  await user.click(await screen.findByRole('button', { name: 'Restore' }))
  expect(await screen.findByText('The trash is empty.')).toBeInTheDocument()
  expect(window.location.search).toBe('?show=bin')
})

it('says before removing how many older versions go with it', async () => {
  const user = userEvent.setup()
  shown = [product('a', 'One', { versions: [{ id: 'x', name: 'Old' }, { id: 'y', name: 'Older' }] })]
  render(<ProductList />)
  await user.click(await screen.findByRole('button', { name: 'More actions for One' }))
  await user.click(screen.getByRole('button', { name: 'Delete' }))
  expect(screen.getByText(/Move One and 2 older versions of this clip to the trash/)).toBeInTheDocument()
})

it('counts a result that is being read again under neither "Passed" nor "Needs a look"', async () => {
  shown = [product('a', 'One', { updating: true, quality: { verdict: 'UNCHECKED', state: 'reading', mark: 'Reading again', text: 'Reading again',
    unchecked: null } })]
  render(<ProductList />)
  await screen.findByRole('heading', { name: 'One' })
  expect(row('One')).toHaveTextContent('Reading again')
  // no figure: nobody has read it yet, and 0 would say that somebody had
  expect(screen.getByRole('link', { name: /^Passed/ })).toHaveTextContent('Passed …')
  expect(screen.getByRole('link', { name: /^Needs a look/ })).toHaveTextContent('Needs a look …')
  expect(screen.getByRole('link', { name: /^All/ })).toHaveTextContent('All 1')
  await userEvent.setup().click(screen.getByRole('link', { name: /^Needs a look/ }))
  expect(screen.getByText('Reading check results. One moment.')).toBeInTheDocument()
})

it('says why a product cannot be removed', async () => {
  const user = userEvent.setup()
  refused = 'This film is being processed.'
  render(<ProductList />)
  await user.click(await screen.findByRole('button', { name: 'More actions for Bboy' }))
  await user.click(screen.getByRole('button', { name: 'Delete' }))
  await user.click(screen.getByRole('button', { name: 'Move to trash' }))
  expect(await screen.findByRole('alert')).toHaveTextContent('This film is being processed.')
  expect(names()).toContain('Bboy')
})

it('renames in place', async () => {
  const user = userEvent.setup()
  render(<ProductList />)
  await user.click(await screen.findByRole('button', { name: 'More actions for Couple dance' }))
  await user.click(screen.getByRole('button', { name: 'Rename' }))
  await user.keyboard('New name{Enter}')
  expect(await screen.findByRole('heading', { name: 'New name' })).toBeInTheDocument()
  expect(sent).toHaveBeenCalledWith('PATCH', '/api/outputs/scene/c', { name: 'New name' })
})

it('asks again soon while something runs, and by itself after the server was away', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  render(<ProductList />)
  await screen.findByRole('heading', { name: 'Bboy' })
  shown = [product('b', 'Bboy')]
  await act(() => vi.advanceTimersByTimeAsync(2600))
  expect(row('Bboy')).toHaveTextContent('Passed')
  const answer = vi.mocked(fetch).getMockImplementation()!
  vi.mocked(fetch).mockImplementation(() => Promise.reject(new TypeError('Failed to fetch')))
  await act(() => vi.advanceTimersByTimeAsync(15_100))
  expect(screen.getByRole('alert')).toHaveTextContent('Retrying')
  expect(names()).toEqual(['Bboy'])
  vi.mocked(fetch).mockImplementation(answer)
  await act(() => vi.advanceTimersByTimeAsync(3100))
  expect(screen.queryByRole('alert')).not.toBeInTheDocument()
})

it('names scene files that cannot be read', async () => {
  vi.stubGlobal('fetch', vi.fn(() => json({ products: [], broken: ['abc.json'], removed: 0 })))
  render(<ProductList />)
  expect(await screen.findByRole('alert')).toHaveTextContent('abc.json')
})

it('brings the rows up and leaves no style behind; stands still when motion is reduced', async () => {
  const rows = [document.createElement('li'), document.createElement('li')]
  expect(rise(rows)).toBeUndefined()
  vi.stubGlobal('matchMedia', () => ({ matches: false }))
  const end = rise(rows)!
  expect(rows[1]!.style.opacity).toBe('0')
  await vi.waitFor(() => expect(rows.map(item => item.style.opacity + item.style.translate)).toEqual(['', '']), { timeout: 3000 })
  end()
})

it('goes through the pictures of the sheet only once it is read, and puts the still one back', async () => {
  const images: { onload: (() => void) | null; src: string }[] = []
  vi.stubGlobal('Image', class { onload = null; src = ''; constructor() { images.push(this) } })
  const strip = document.createElement('span')
  const pictures = { columns: 4, tile: [480, 270] as [number, number], frames: Array<number>(12).fill(0), sheetUrl: '/s.jpg' }
  expect(flip(strip, pictures)).toBeUndefined()
  vi.stubGlobal('matchMedia', () => ({ matches: false }))
  const stop = flip(strip, pictures)!
  expect(strip.style.backgroundImage).toBe('')
  images[0]!.onload!()
  expect(strip.style.backgroundImage).toContain('/s.jpg')
  await vi.waitFor(() => expect(strip.style.backgroundPosition).toMatch(/^33\.3.*% 0%$/), { timeout: 3000 })
  stop()
  expect(strip.style.backgroundImage).toBe('')
})

it('says when requests may have been lost', async () => {
  vi.stubGlobal('fetch', vi.fn(() => json({ products: [], broken: [], removed: 0, notice: 'It may be gone.' })))
  render(<ProductList />)
  expect((await screen.findByRole('alert')).textContent).toBe('It may be gone.')
})

it('shows an upload that was stopped as one row with its name, reason and buttons', async () => {
  vi.stubGlobal('fetch', vi.fn(() => json({ products: [], broken: [], removed: 0,
    stopped: [{ id: 's', kind: 'prepare', name: 'clip.mp4', reason: 'It was stopped.' }] })))
  render(<ProductList />)
  const said = await screen.findByRole('alert')
  expect(said.textContent).toContain('clip.mp4 did not finish: It was stopped.')
  expect(within(said).getByRole('button', { name: 'Run again' })).toBeTruthy()
  expect(within(said).getByRole('button', { name: 'Dismiss' })).toBeTruthy()
})

it('counts waiting work as waiting, and a file that could not be read as nothing to look at', async () => {
  shown = [...products,
    product('e', 'Check queued', { quality: { ...judged('UNCHECKED', 'Waiting for check'), state: 'waiting' } }),
    product('f', 'Film queued', { filmJob: { state: 'running', waiting: true } }),
    product('g', 'Damaged file', { seconds: null, quality: null, state: { code: 'failed', text: 'Failed: Could not open the video', progress: 0 } })]
  render(<ProductList />)
  await screen.findByRole('heading', { name: 'Damaged file' })
  expect(screen.getByRole('link', { name: /^Waiting or running 3/ })).toBeInTheDocument()
  expect(screen.getByRole('link', { name: /^Needs a look 2/ })).toBeInTheDocument()
  expect(row('Film queued')).toHaveTextContent('Passed · film waiting')
})
