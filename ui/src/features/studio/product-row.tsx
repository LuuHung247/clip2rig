/** One product of the list: its picture, what it is, how good it is, and what can be done with it. */
import { useEffect, useRef, useState } from 'react'
import type { FormEvent, PointerEvent } from 'react'
import { Popover } from '@/components/ui/popover'
import { FormatList } from './format-list'
import { flip } from './opening'
import { remove, rename } from './products-api'
import type { Product } from './products-api'
import { useExport } from './use-export'

const OPEN_WORDS = { running: 'Follow', ready: 'Open', failed: 'Open', done: 'View' }

function length(seconds: number) {
  const whole = Math.max(1, Math.round(seconds))
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`
}

/** 26 Dec, with the year when it is not this one. */
function day(date: Date) {
  const year = date.getFullYear() === new Date().getFullYear() ? undefined : 'numeric'
  return date.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year })
}

/** The result, small. While the mouse is on the row it goes through the clip in twelve steps. */
function usePictures({ pictures }: Product) {
  const strip = useRef<HTMLSpanElement>(null)
  const stop = useRef<(() => void) | undefined>(undefined)
  const end = () => { stop.current?.(); stop.current = undefined }
  function start(event: PointerEvent) {
    end()
    if (event.pointerType === 'mouse' && pictures && strip.current) stop.current = flip(strip.current, pictures)
  }
  useEffect(() => end, [])
  return { strip, hover: { onPointerEnter: start, onPointerLeave: end } }
}

/** "Passed", "3 spots to look at", "Processing 40 %": said once, quietly. */
function Mark({ item: { state, quality, filmJob } }: { item: Product }) {
  if (state.code !== 'done' || !quality) return <p className="product-mark" data-tone={state.code} title={state.text}>{state.text}</p>
  const { verdict, mark, text, unchecked } = quality
  return <p className="product-mark" data-tone={verdict} title={unchecked ? `${text}. Not checked: ${unchecked}` : text}>
    {mark}{filmJob.state === 'running' && ` · ${filmJob.waiting ? 'film waiting' : 'rendering film'}`}</p>
}

/** Mounted when the chooser opens, so the formats are asked for only then. */
function Files({ item: { base, name, film } }: { item: Product }) {
  return <FormatList choice={useExport(base)} scope={{ base, name: name.replace(/\.[^.]+$/, '') }} film={film} />
}

function Remove({ name, older, confirm, cancel }: { name: string; older: number; confirm: () => void; cancel: () => void }) {
  return <>
    <p>Move {name}{older > 0 && ` and ${older} older ${older === 1 ? 'version' : 'versions'} of this clip`} to the trash? You can restore it at any time.</p>
    <div className="menu-ask">
      <button type="button" className="button secondary" autoFocus onClick={confirm}>Move to trash</button>
      <button type="button" className="button quiet" onClick={cancel}>Cancel</button>
    </div>
  </>
}

type Props = {
  item: Product
  /** Something was done: the list is read again. */
  changed: () => void
  onRemoved: () => void
  /** In the bin: puts it back. */
  restore?: () => void
}

export function ProductRow({ item, changed, onRemoved, restore }: Props) {
  const [naming, setNaming] = useState(false)
  const [asking, setAsking] = useState(false)
  const [error, setError] = useState('')
  const act = (work: Promise<unknown>, done: () => void) => {
    setError('')
    work.then(done, (reason: unknown) => setError((reason as Error).message))
  }
  function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const name = String(new FormData(event.currentTarget).get('name')).trim()
    if (name && name !== item.name) act(rename(item, name), () => { setNaming(false); changed() })
    else setNaming(false)
  }
  const { name, url, seconds, people, camera, pictures, state } = item
  const { strip, hover } = usePictures(item)
  const created = new Date(item.createdAt * 1000)
  const open = OPEN_WORDS[state.code]
  // The link of the name covers the row, so the whole row opens the product.
  return <li className="product" {...hover}>
    <div className="product-picture">
      {pictures && <><img src={pictures.posterUrl} alt="" loading="lazy" decoding="async" /><span ref={strip} /></>}
      {state.code === 'running' && <i style={{ width: `${state.progress * 100}%` }} />}
    </div>
    {naming ? <form className="product-name" onSubmit={save} onKeyDown={event => { if (event.key === 'Escape') setNaming(false) }}>
      <input name="name" aria-label="Film name" defaultValue={name} maxLength={120} autoFocus onFocus={event => event.currentTarget.select()} />
      <button type="submit" className="button secondary">Save</button>
    </form> : <h2 className="product-name"><a href={url} title={name}>{name}</a></h2>}
    <Mark item={item} />
    <p className="product-facts">
      <span>{seconds !== null && length(seconds)}</span>
      <span>{people.length > 0 && `${people.length} ${people.length === 1 ? 'person' : 'people'}`}</span>
      <span>{camera && 'Has camera'}</span>
      <time dateTime={created.toISOString()}>{day(created)}</time>
    </p>
    <div className="product-do">
      {restore ? <button type="button" className="button secondary" onClick={restore}>Restore</button> : <>
        <a className="button secondary product-open" href={url} aria-label={`${open} ${name}`}>{open}</a>
        {item.tracked && <Popover title={`Download ${name}`} name={`Download ${name}`} look="button quiet"
          label={<><span className="wide">Download</span><span className="narrow">↓</span></>}>
          {() => <Files item={item} />}</Popover>}
        <Popover title={name} name={`More actions for ${name}`} look="button quiet" label="•••" onClose={() => setAsking(false)}>
          {close => asking ? <Remove name={name} older={item.versions.length} cancel={() => setAsking(false)}
            confirm={() => { close(); act(remove(item), onRemoved) }} /> : <>
            <a className="menu-item" href={item.page}>All files and spots to look at</a>
            <button className="menu-item" type="button" onClick={() => { close(); setNaming(true) }}>Rename</button>
            <button className="menu-item" type="button" onClick={() => setAsking(true)}>Delete</button>
          </>}</Popover>
      </>}
    </div>
    {error && <p className="error" role="alert">{error}</p>}
  </li>
}
