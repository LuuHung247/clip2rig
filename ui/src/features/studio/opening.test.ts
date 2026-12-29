import { afterEach, describe, expect, it, vi } from 'vitest'
import { playOpening } from './opening'

function page() {
  const root = document.createElement('div')
  root.innerHTML = '<div data-scene="command"></div><div data-vfx="monitor"></div><div data-scene="tracking"></div>'
  document.body.replaceChildren(root)
  return { root, parts: [...root.children] as HTMLElement[] }
}

const motion = (reduced: boolean) => vi.stubGlobal('matchMedia', () => ({ matches: reduced }))

afterEach(() => vi.unstubAllGlobals())

describe('playOpening', () => {
  it('starts each part low and faint, brings it up and leaves no style behind', async () => {
    motion(false)
    const { root, parts } = page()
    playOpening(root)
    expect(parts.map(part => [part.style.opacity, part.style.translate]))
      .toEqual([['0.35', '0px 6px'], ['0.3', '0px 10px'], ['0.5', '0px 8px']])
    await vi.waitFor(() => expect(Number(parts[0]!.style.opacity)).toBeGreaterThan(.35))
    await vi.waitFor(() => expect(parts.map(part => part.style.opacity + part.style.translate)).toEqual(['', '', '']), { timeout: 3000 })
  })

  it('takes its styles back when the page goes away', () => {
    motion(false)
    const { root, parts } = page()
    playOpening(root)!()
    expect(parts.map(part => part.style.opacity)).toEqual(['', '', ''])
  })

  it('stays still when motion is reduced', () => {
    motion(true)
    const { root, parts } = page()
    playOpening(root)
    expect(parts[1]!.style.opacity).toBe('')
  })
})
