/** The start page: every product in one compact list. Loaded on demand. */
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { MouseEvent } from 'react'
import { Away, retryDelay } from '@/lib/away'
import { keepListAddress } from '@/lib/address'
import { addressOf, chosen, loadIndex, readView, restore, tests } from './products-api'
import type { Product, ProductIndex, Show, View } from './products-api'
import { ProductRow } from './product-row'
import { rise } from './opening'
import { StoppedRequests } from './notices'
import './products.css'

const FILTERS: [Exclude<Show, 'bin'>, string][] = [['all', 'All'], ['working', 'Waiting or running'], ['look', 'Needs a look'], ['pass', 'Passed']]
const BUSY_MS = 2500
const IDLE_MS = 15_000
/** Rows that move in on opening; those below are out of view. */
const RISING = 12

const changing = (item: Product) => item.updating || item.state.code === 'running' || item.quality?.state === 'checking'
  || item.filmJob.state === 'running' && !item.filmJob.waiting

function useIndex(bin: boolean) {
  const [result, setResult] = useState<{ bin: boolean; index: ProductIndex } | null>(null)
  const [error, setError] = useState<Error | null>(null)
  const [round, setRound] = useState(0)
  useEffect(() => {
    const abort = new AbortController()
    let timer: number
    let tries = 0
    const later = (wait: number) => { timer = window.setTimeout(read, wait) }
    async function read() {
      try {
        const index = await loadIndex(bin, abort.signal)
        if (abort.signal.aborted) return
        tries = 0
        setError(null)
        setResult({ bin, index })
        later(index.products.some(changing) && !document.hidden ? BUSY_MS : IDLE_MS)
      } catch (reason) {
        if (abort.signal.aborted) return
        setError(reason as Error)
        if (reason instanceof Away) later(retryDelay(tries++))
      }
    }
    void read()
    return () => { abort.abort(); window.clearTimeout(timer) }
  }, [bin, round])
  return { index: result?.bin === bin ? result.index : null, error, again: useCallback(() => setRound(value => value + 1), []) }
}

/** The view, kept in the address. */
function useView() {
  const [view, setView] = useState(() => readView(window.location.search))
  useEffect(() => {
    const address = addressOf(view)
    if (address !== window.location.pathname + window.location.search) window.history.replaceState(null, '', address)
    keepListAddress(address)
  }, [view])
  return [view, (change: Partial<View>) => setView(current => ({ ...current, ...change }))] as const
}

const SCROLL = 'clip2rig.list-scroll'

/** Going back finds the list where it was, although its rows arrive after the page. */
function usePlace(ready: boolean) {
  useLayoutEffect(() => {
    if (!ready) return
    const entry = performance.getEntriesByType?.('navigation')[0] as PerformanceNavigationTiming | undefined
    if (entry?.type === 'back_forward') window.scrollTo(0, Number(sessionStorage.getItem(SCROLL)))
    const keep = () => sessionStorage.setItem(SCROLL, String(window.scrollY))
    window.addEventListener('pagehide', keep)
    return () => window.removeEventListener('pagehide', keep)
  }, [ready])
}

function nothing({ show, text }: View) {
  if (text) return 'No film has that name.'
  return show === 'bin' ? 'The trash is empty.' : show === 'all' ? 'No films yet. Add a video to start.'
    : 'No films in this list.'
}

export default function ProductList() {
  const [view, change] = useView()
  const bin = view.show === 'bin'
  const { index, error, again } = useIndex(bin)
  const [gone, setGone] = useState<Product | null>(null)
  const [said, setSaid] = useState('')
  const list = useRef<HTMLUListElement>(null)
  const ready = !!index
  usePlace(ready)
  useLayoutEffect(() => {
    if (ready) return rise([...list.current!.children].slice(0, RISING) as HTMLElement[])
  }, [ready])

  const shown = index ? chosen(index.products, view) : []
  // A result still being read is in neither group yet: their numbers are not known.
  const unread = !bin && !!index?.products.some(item => item.updating && item.tracked)
  const unsure = (show: Show) => unread && (show === 'look' || show === 'pass')
  const link = (show: Show) => ({
    href: addressOf({ ...view, show }), 'aria-current': view.show === show ? 'page' as const : undefined,
    onClick: (event: MouseEvent) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey) return
      event.preventDefault()
      change({ show })
    },
  })
  async function undo(item: Product) {
    try {
      await restore(item)
      setSaid(`Restored ${item.name}.`)
    } catch (reason) {
      setSaid((reason as Error).message)
    }
    setGone(null)
    again()
  }

  return <section className="products" aria-label="Film list">
    <div className="products-tools">
      <input type="search" placeholder="Search by name" aria-label="Search by name" value={view.text}
        onChange={event => change({ text: event.currentTarget.value })} />
      <nav aria-label="Filter films">
        {FILTERS.map(([show, label]) => <a key={show} {...link(show)}>{label}{' '}
          {index && !bin && (unsure(show) ? <span title="Reading check results">…</span>
            : <span>{index.products.filter(tests[show]).length}</span>)}</a>)}
        {(bin || !!index?.removed) && <a {...link('bin')}>Trash <span>{index?.removed}</span></a>}
      </nav>
      <label><span>Sort</span>
        <select value={view.sort} onChange={event => change({ sort: event.currentTarget.value as View['sort'] })}>
          <option value="new">Newest</option><option value="name">By name</option>
        </select>
      </label>
    </div>
    {error && <p className="products-note" role="alert">{error.message} {error instanceof Away ? 'Retrying.'
      : <button type="button" className="button secondary" onClick={again}>Try again</button>}</p>}
    {index?.notice && <p className="products-note" role="alert">{index.notice}</p>}
    {!!index?.broken.length && <p className="products-note" role="alert">
      Damaged scene files that cannot be read, so they are not listed: {index.broken.join(', ')} (in .runtime/scenes).</p>}
    {!index && !error && <p className="products-note" role="status"><span className="spinner" aria-hidden="true" /> Loading the list...</p>}
    {index && !shown.length && <p className="products-note">{unsure(view.show) ? 'Reading check results. One moment.' : nothing(view)}</p>}
    {!bin && index?.stopped && <StoppedRequests stopped={index.stopped} changed={again} />}
    <ul ref={list} className="products-list">
      {shown.map(item => <ProductRow key={item.kind + item.id} item={item} changed={again}
        restore={bin ? () => void undo(item) : undefined} onRemoved={() => { setGone(item); setSaid(''); again() }} />)}
    </ul>
    <p className="products-foot"><a href="/outputs">Text version of every result, for web-browsing AI</a></p>
    <div className="products-undo" role="status">
      {gone ? <p>Moved {gone.name} to the trash. <button type="button" className="button secondary" onClick={() => void undo(gone)}>Undo</button>
        <button type="button" className="button quiet" onClick={() => setGone(null)}>Close</button></p> : said && <p>{said}
        <button type="button" className="button quiet" onClick={() => setSaid('')}>Close</button></p>}
    </div>
  </section>
}
