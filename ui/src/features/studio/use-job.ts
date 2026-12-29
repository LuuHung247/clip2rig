import { useEffect, useState } from 'react'

export type Job = { state: string; progress: number; detail: string | null; error: string | null; waiting?: boolean; queued?: boolean }

/** GET url again and again: often while its job runs, else now and then, because
 * the server starts checks and films by itself. start() posts to it. null: not readable. */
export function useJob<T extends { job: Job }>(url: string) {
  const [result, setResult] = useState<{ url: string; data: T } | null>(null)
  const [round, setRound] = useState(0)
  const [failed, setFailed] = useState({ url: '', message: '' })
  const running = result?.data.job.state === 'running'
  useEffect(() => {
    const abort = new AbortController()
    const read = () => void fetch(url, { signal: abort.signal, cache: 'no-store' })
      .then(async response => {
        const data = await response.json() as T
        if (!abort.signal.aborted) setResult(response.ok && data.job ? { url, data } : null)
      })
      .catch(() => undefined)
    read()
    const timer = window.setInterval(read, running ? 1500 : 5000)
    return () => { abort.abort(); window.clearInterval(timer) }
  }, [url, running, round])
  async function start() {
    setFailed({ url, message: '' })
    try {
      const response = await fetch(url, { method: 'POST' })
      if (!response.ok) setFailed({ url, message: (await response.json() as { error?: string }).error ?? 'Could not start.' })
    } catch {
      setFailed({ url, message: 'Could not send the request. Check the server.' })
    }
    // Whatever the answer, reading again shows what the server now does.
    setRound(value => value + 1)
  }
  return { data: result?.url === url ? result.data : null, start: () => void start(),
    reload: () => setRound(value => value + 1), failed: failed.url === url ? failed.message : '' }
}
