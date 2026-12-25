// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { CaptureResult, ScrollRequest, UIElement } from './backend.js'
import { InputRefused, type InputTarget } from './inputSafety.js'

interface View { window: string; content: string; position: number | undefined; document: string | undefined }
interface Move { from: View; request: ScrollRequest }

/** Treat unmodified paging keys like scrolling the focused pane, not a way to reset a loop. */
export function scrollStep(action: string, request: InputTarget): ScrollRequest | undefined {
  if (action === 'key') {
    const key = request.key?.trim().toLowerCase()
    if (key === 'pagedown' || key === 'pageup') return { dx: 0, dy: key === 'pagedown' ? 1 : -1, captureAfter: !!request.captureAfter }
  }
  if (action !== 'scroll' || request.dx === undefined || request.dy === undefined) return undefined
  return { ...request, dx: request.dx, dy: request.dy, captureAfter: !!request.captureAfter }
}

// A second vertical bar could belong to another pane. Don't guess which one moved.
function position(elements: readonly UIElement[]): number | undefined {
  let found: number | undefined
  for (const el of elements) {
    if (el.role !== 'AXScrollBar') continue
    const frame = el.bounds ?? el.attributes?.frame
    if (Array.isArray(frame) && Number(frame[2]) >= Number(frame[3])) continue
    const value = el.attributes?.value
    const n = typeof value === 'string' && value.trim() ? Number(value) : value
    if (found !== undefined || typeof n !== 'number' || !(n >= 0 && n <= 1)) return undefined
    found = n
  }
  return found
}

function fingerprint(capture: CaptureResult): View | undefined {
  const { elements = [], pngB64 } = capture
  if (!pngB64 && !elements.length) return undefined
  const identity = capture.pid && capture.windowId
    ? [capture.pid, capture.windowId] : [capture.app, capture.windowTitle]
  // The AX prefix may be all toolbar even when the document is changing. Never retain the image or text.
  const bar = position(elements)
  const rows = elements.map(el => {
    const text = el.attributes?.axLabel ?? el.label
    return [el.role, typeof text === 'string' ? Bun.hash(text).toString() : '', el.attributes?.value, el.attributes?.frame ?? el.bounds]
  })
  const content = pngB64 ? `image:${Bun.hash(pngB64)}` : `ax:${Bun.hash(JSON.stringify(rows))}`
  // A blinking cursor changes pixels at a document boundary. Require a long, stable text node as
  // well as a single scrollbar pinned at that edge; a stationary sidebar alone isn't evidence.
  const document = (bar === 0 || bar === 1) && elements.some(el => el.role === 'AXStaticText' && (el.label?.length ?? 0) >= 500)
    ? String(Bun.hash(JSON.stringify(rows))) : undefined
  return { window: String(Bun.hash(JSON.stringify(identity))), content, position: bar, document }
}

// Repeated positions tolerate small overshoots, but never merge adjacent steps in a forward read.
function oscillating(a: View, b: View, c: View, d: View): boolean {
  if (a.position === undefined || b.position === undefined || c.position === undefined || d.position === undefined) return false
  const distance = Math.abs(c.position - d.position), tolerance = Math.min(0.01, distance / 4)
  return distance > 0 && Math.abs(a.position - c.position) <= tolerance && Math.abs(b.position - d.position) <= tolerance
}

const vertical = (r: ScrollRequest) => Math.abs(r.dy) >= Math.abs(r.dx)
const direction = (r: ScrollRequest) => Math.sign(vertical(r) ? r.dy : r.dx)
const near = (a?: number, b?: number) => a === b || (a !== undefined && b !== undefined && Math.abs(a - b) <= 48)
const sameTarget = (a: ScrollRequest, b: ScrollRequest) => vertical(a) === vertical(b)
  && a.element === b.element && near(a.x, b.x) && near(a.y, b.y)
function same(a: View, b: View, request?: ScrollRequest): boolean {
  if (a.position !== b.position) return false
  if (a.content === b.content) return true
  return !!request && vertical(request) && a.document !== undefined && a.document === b.document
    && (a.position === 0 ? request.dy < 0 : request.dy > 0)
}
const pivot = 'Try Find, read long text with a named AX capture, or target a different pane'

/** Only acknowledged scrolls advance history. A manual recapture can show delayed movement, not another attempt. */
export class ScrollProgress {
  private current: View | undefined
  private pending: ScrollRequest | undefined
  private history: Move[] = []
  private blocked: ScrollRequest[] = []

  reset(): void {
    this.current = this.pending = undefined
    this.history = []
    this.blocked = []
  }

  before(request: ScrollRequest): void {
    if (this.blocked.some(r => sameTarget(r, request) && direction(r) === direction(request))) {
      throw new InputRefused(`Repeated scroll made no progress. ${pivot}`)
    }
  }

  sent(request: ScrollRequest): void { this.pending = request }

  observe(capture: CaptureResult): string | undefined {
    const next = fingerprint(capture), from = this.current, request = this.pending
    this.current = next
    this.pending = undefined
    const [last, older] = this.history
    if (!request && from && next && from.window === next.window && from.position === next.position) {
      // Recapturing a bar we just saw move is not a new step, even if a cursor blinked.
      if (same(from, next, last?.request) || (last && vertical(last.request) && next.position !== undefined
        && last.from.position !== undefined && last.from.position !== next.position)) return undefined
    }
    this.blocked = []
    if (!next || !from || from.window !== next.window || !request) {
      this.history = []
      return undefined
    }

    const continuing = last && sameTarget(last.request, request)
    this.history = continuing ? [{ from, request }, last] : [{ from, request }]
    const percent = next.position === undefined ? '' : ` Scrollbar ${Math.round(next.position * 100)}%.`
    const hint = vertical(request) ? `${percent} Positive dy scrolls down.` : ''
    if (same(from, next, request)) {
      if (continuing && same(last.from, next, last.request)) this.blocked = [request, last.request]
      return `Scroll: view unchanged.${hint} ${pivot}.`
    }
    if (continuing && older) {
      // A-B-A alone is a legitimate backtrack. Two distinct repeating bar values can
      // establish A-B-A-B even if a cursor or animation changes the screenshot bytes.
      const bars = vertical(request) && oscillating(older.from, last.from, from, next)
      if (bars || (same(older.from, from) && same(last.from, next))) {
        this.blocked = [last.request] // block only B -> A, not continuing past B
        return `Scroll cycle: alternating between two views.${hint} ${pivot}.`
      }
    }
    return undefined
  }
}
