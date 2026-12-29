import { useLayoutEffect, useRef } from 'react'
import type { CanvasHTMLAttributes } from 'react'

export type Draw = (context: CanvasRenderingContext2D, size: { width: number; height: number }) => void

function paint(element: HTMLCanvasElement, draw: Draw) {
  const context = element.getContext('2d')
  if (!context) return
  const { width, height } = element.getBoundingClientRect()
  const dpi = Math.min(window.devicePixelRatio || 1, 2)
  if (element.width !== Math.round(width * dpi) || element.height !== Math.round(height * dpi)) {
    element.width = Math.round(width * dpi)
    element.height = Math.round(height * dpi)
  }
  context.setTransform(dpi, 0, 0, dpi, 0, 0)
  context.clearRect(0, 0, width, height)
  draw(context, { width, height })
}

/** A canvas that repaints when `draw` changes and when it is resized. */
export function Canvas({ draw, ...props }: { draw: Draw } & CanvasHTMLAttributes<HTMLCanvasElement>) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const latest = useRef(draw)
  useLayoutEffect(() => {
    latest.current = draw
    if (canvas.current) paint(canvas.current, draw)
  }, [draw])
  useLayoutEffect(() => {
    const element = canvas.current
    if (!element || typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(() => paint(element, latest.current))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return <canvas ref={canvas} {...props} />
}
