/** A download link that shows it is working and keeps errors on the page. */
import { useRef, useState } from 'react'
import type { MouseEvent, ReactNode } from 'react'
import { saveFile } from '@/lib/download'
import { ATTENTION } from './popover'

/** Starts the line of a warning that holds a long list. */
const LIST = 'Each range: '

type Props = { href: string | undefined; filename: string; label: string; disabled?: boolean
  /** The class of the link. */
  look?: string
  /** Shown in the link after its label. */
  about?: ReactNode
  onStart?: () => void }

export function DownloadLink({ href, filename, label, disabled = false, look = 'button primary', about, onStart }: Props) {
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState({ href: '', message: '' })
  const [warned, setWarned] = useState({ href: '', message: '' })
  const blocked = disabled || !href
  const root = useRef<HTMLSpanElement>(null)
  /** Opens a closed panel this link is in: what there is to say must be seen. */
  const call = () => root.current?.dispatchEvent(new Event(ATTENTION, { bubbles: true }))

  async function download(event: MouseEvent) {
    // Modified clicks keep what the browser does with a link.
    if (blocked || event.ctrlKey || event.metaKey || event.shiftKey) return
    event.preventDefault()
    if (busy) return
    onStart?.()
    setBusy(true)
    setFailed({ href: '', message: '' })
    try {
      const message = await saveFile(href, filename)
      setWarned({ href, message })
      if (message) call()
    } catch (reason) {
      setFailed({ href, message: reason instanceof Error ? reason.message : 'Could not export the file.' })
      call()
    } finally {
      setBusy(false)
    }
  }

  return <span className="download" ref={root} aria-busy={busy}>
    <a className={look} role="link" tabIndex={0} href={blocked ? undefined : href} aria-disabled={blocked || busy}
      download={blocked ? undefined : filename} onClick={event => void download(event)}>
      {busy && <span className="spinner is-dark" aria-hidden="true" />}
      {about ? <b>{busy ? 'Exporting...' : label}</b> : busy ? 'Exporting...' : label}
      {about}
    </a>
    {busy && <span className="visually-hidden" role="status">Exporting the file. This can take a while.</span>}
    {warned.message && warned.href === href && <span className="download-error" role="status">
      {warned.message.split('\n').map(line => line.startsWith(LIST)
        ? <details key={line}><summary>Show each range</summary>{line.slice(LIST.length)}</details> : line)}
    </span>}
    {failed.message && failed.href === href && <span className="download-error" role="alert">{failed.message}</span>}
  </span>
}
