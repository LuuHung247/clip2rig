/** What the download of an opened product covers, the button that opens the formats, and the quality verdict. */
import { Suspense, useState } from 'react'
import type { ReactNode } from 'react'
import { Popover } from '@/components/ui/popover'
import { exportUrl } from './export-api'
import type { ExportOptions, StillShot } from './export-api'
import { FormatList } from './format-list'
import type { FileScope } from './format-list'
import type { ExportChoice } from './use-export'
import { Extra } from './quality-lazy'

/** What one download covers: a video, a whole scene, or one person of it (member). */
export type ExportScope = FileScope & { key: string; label: string }
/** The old .moho download. It alone has the vector and framing options, and no camera. */
export type LegacyMoho = { url: string; filename: string; tools: ReactNode }

type Props = {
  choice: ExportChoice
  scopes: ExportScope[]
  options?: ExportOptions
  ready: boolean
  legacy?: LegacyMoho
  note?: string
  /** Moves the video to a finding of the quality check. */
  seek?: (seconds: number) => void
}

const LISTED = 8

function stillNote(shots: StillShot[]): string {
  const numbers = shots.slice(0, LISTED).map(item => item.shot + 1).join(', ')
  const more = shots.length > LISTED ? `  and ${shots.length - LISTED} more` : ''
  return `No camera solved for ${shots.length > 1 ? 'shots' : 'shot'} ${numbers}${more}: the camera in the file stays still there.`
}

export function ExportMenu({ choice, scopes, options, ready, legacy, note, seek }: Props) {
  const [picked, setPicked] = useState('')
  const [wantCamera, setWantCamera] = useState(true)
  const scope = scopes.find(item => item.key === picked) ?? scopes[0]
  const { error } = choice
  // The list may still belong to another video: only its own camera counts.
  const known = !!scope && choice.base === scope.base
  const solved = known && choice.hasCamera
  const camera = solved && wantCamera

  return <div className="export-menu" role="group" aria-label="Export files">
    <div className="export-row">
      {scopes.length > 1 && <label>Export for
        <select value={scope?.key} onChange={e => setPicked(e.currentTarget.value)}>
          {scopes.map(item => <option key={item.key} value={item.key}>{item.label}</option>)}
        </select>
      </label>}
      {solved && <label className="export-switch">
        <input type="checkbox" role="switch" checked={wantCamera} onChange={e => setWantCamera(e.currentTarget.checked)} />
        Include camera
      </label>}
      {ready && !camera && legacy?.tools}
      <Popover title={`Download ${scope?.name}`} label="Download" disabled={!ready || !scope}>
        {() => <FormatList choice={choice} scope={scope!} options={options} camera={wantCamera} legacy={legacy} />}
      </Popover>
    </div>
    {legacy && camera && <p>With the camera included, the Moho file always has vector art and the framing follows the camera.</p>}
    {known && !choice.hasCamera && !error && <p>The camera is not solved yet, so the file has no camera.</p>}
    {camera && choice.stillShots.length > 0 && <p className="export-warn">{stillNote(choice.stillShots)}</p>}
    {note && <p>{note}</p>}
    {ready && scope && <Suspense><Extra base={scope.base} seek={seek}
      query={`${exportUrl(scope.base, '', { ...options, member: scope.member }).split('?')[1]!}&scope=${camera ? 'all' : 'characters'}`} /></Suspense>}
  </div>
}
