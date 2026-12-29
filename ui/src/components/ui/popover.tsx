/** A button and the panel it opens: beside the button, or from the bottom of a phone. Closes on Escape and when
 * the pointer or the focus goes elsewhere. */
import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import type { KeyboardEvent, ReactNode } from 'react'

const EDGE = 8
/** Sent up by something in a closed panel that has to be seen. */
export const ATTENTION = 'attention'

type Props = {
  /** The heading of the panel. */
  title: string
  label: ReactNode
  /** The button's name where its label alone says too little. */
  name?: string
  look?: string
  disabled?: boolean
  onClose?: () => void
  /** Mounted while open, and after that as long as one of them is aria-busy when it closes. */
  children: (close: () => void) => ReactNode
}

export function Popover({ title, label, name, look = 'button primary', disabled, onClose, children }: Props) {
  const [open, setOpen] = useState(false)
  // Closed over something still at work: kept, out of sight, until the next time it is closed.
  const [held, setHeld] = useState(false)
  const root = useRef<HTMLDivElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  const panel = useRef<HTMLDivElement>(null)
  const id = useId()
  const shown = open && !disabled

  function close() {
    setOpen(false)
    setHeld(!!document.getElementById(id)?.querySelector('[aria-busy="true"]'))
    onClose?.()
  }
  const leave = useRef(close)
  useLayoutEffect(() => { leave.current = close })

  useEffect(() => {
    if (!shown) return
    const outside = (event: Event) => { if (!root.current?.contains(event.target as Node)) leave.current() }
    document.addEventListener('pointerdown', outside)
    document.addEventListener('focusin', outside)
    return () => { document.removeEventListener('pointerdown', outside); document.removeEventListener('focusin', outside) }
  }, [shown])

  // Above the button when there is no room below it, and no higher than the room there is. Its lines come later, so it is measured as they do.
  useLayoutEffect(() => {
    const element = panel.current
    if (!shown || !element) return
    element.focus({ preventScroll: true })
    const place = () => {
      const at = button.current!.getBoundingClientRect()
      const below = window.innerHeight - at.bottom - EDGE
      const up = element.scrollHeight > below && at.top > below
      element.dataset.up = String(up)
      element.style.setProperty('--room', `${(up ? at.top : below) - EDGE}px`)
    }
    place()
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(place)
    observer.observe(element)
    return () => observer.disconnect()
  }, [shown])

  useEffect(() => {
    const element = panel.current
    if (!held || !element) return
    const show = () => setOpen(true)
    element.addEventListener(ATTENTION, show)
    return () => element.removeEventListener(ATTENTION, show)
  }, [held])

  function key(event: KeyboardEvent) {
    if (event.key === 'Escape' && shown) {
      event.stopPropagation()
      close()
      button.current?.focus()
      return
    }
    const step = event.key === 'ArrowDown' ? 1 : event.key === 'ArrowUp' ? -1 : 0
    if (!step || !shown || !panel.current) return
    event.preventDefault()
    const items = [...panel.current.querySelectorAll<HTMLElement>('a[href], button')]
    const at = items.indexOf(document.activeElement as HTMLElement)
    items[at < 0 ? (step > 0 ? 0 : items.length - 1) : (at + step + items.length) % items.length]?.focus()
  }

  return <div className="popover" ref={root} onKeyDown={key}>
    <button ref={button} type="button" className={look} aria-label={name} aria-haspopup="dialog" aria-expanded={shown}
      aria-controls={shown ? id : undefined} disabled={disabled} onClick={() => shown ? close() : setOpen(true)}>{label}</button>
    {shown && <div className="popover-shade" onPointerDown={close} />}
    {(shown || held) && <div ref={panel} id={id} className="popover-panel" role="dialog" aria-labelledby={`${id}-title`}
      tabIndex={-1} hidden={!shown}>
      <h2 id={`${id}-title`} className="popover-title">{title}</h2>
      {children(close)}
    </div>}
  </div>
}
