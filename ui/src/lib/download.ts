/** Saving a file the server makes, and what it says about it. */

export function saveBlob(blob: Blob, name: string) {
  const link = document.createElement('a')
  link.download = name
  link.href = URL.createObjectURL(blob)
  document.body.append(link)
  link.click()
  link.remove()
  // The browser reads the blob after the click returns.
  window.setTimeout(() => URL.revokeObjectURL(link.href), 30_000)
}

/** The name in a Content-Disposition header: the server knows when a download is a .zip. */
export function fileName(header: string | null, fallback: string): string {
  const encoded = header?.match(/filename\*=UTF-8''([^;]+)/i)?.[1]
  if (encoded) return decodeURIComponent(encoded)
  return header?.match(/filename="?([^";]+)"?/i)?.[1] ?? fallback
}

/** What the server says the downloaded file cannot do, else ''. */
export function exportWarning(headers: Headers): string {
  return decodeURIComponent(headers.get('X-Export-Warning') ?? '')
}

/** Fetch first, so an error is shown on the page instead of being saved as a file. Returns the warning. */
export async function saveFile(url: string, fallback: string): Promise<string> {
  const response = await fetch(url).catch(() => { throw new Error('Cannot reach the server.') })
  if (!response.ok) {
    const data = await response.json().catch(() => null) as { error?: unknown } | null
    // A proxy answers for a server that is down with no words of its own.
    const silent = response.status >= 500 ? `The server did not answer (error ${response.status}). Wait a moment, then try again.`
      : `Could not export the file (error ${response.status}).`
    throw new Error(typeof data?.error === 'string' ? data.error : silent)
  }
  saveBlob(await response.blob(), fileName(response.headers.get('Content-Disposition'), fallback))
  return exportWarning(response.headers)
}
