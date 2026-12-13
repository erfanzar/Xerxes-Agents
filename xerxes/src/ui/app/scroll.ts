// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { ScrollBoxHandle } from '../lib/terminalTypes.js'

import type { SelectionApi } from './interfaces.js'

export interface SelectionSnap { anchor?: { row: number } | null; focus?: { row: number } | null; isDragging?: boolean }
export interface ScrollWithSelectionOptions {
  readonly scrollRef: { readonly current: ScrollBoxHandle | null }
  readonly selection: SelectionApi
}

function scrollBoundsForDelta(s: ScrollBoxHandle, cur: number, delta: number) {
  const viewport = Math.max(0, s.getViewportHeight())
  let max = Math.max(0, Math.max(viewport, s.getScrollHeight()) - viewport)
  if (delta > 0 && cur + delta >= max - 1) max = Math.max(0, Math.max(viewport, s.getFreshScrollHeight()) - viewport)
  return { max, viewport }
}

export function scrollWithSelectionBy(delta: number, { scrollRef, selection }: ScrollWithSelectionOptions): void {
  const s = scrollRef.current
  if (!s) return
  const cur = s.getScrollTop() + s.getPendingDelta()
  const { max, viewport } = scrollBoundsForDelta(s, cur, delta)
  const actual = Math.max(0, Math.min(max, cur + delta)) - cur
  if (actual === 0) return

  const sel = selection.getState() as null | SelectionSnap
  const top = s.getViewportTop(), bottom = top + viewport - 1
  if (sel?.anchor && sel.focus && sel.anchor.row >= top && sel.anchor.row <= bottom && (sel.isDragging || (sel.focus.row >= top && sel.focus.row <= bottom))) {
    if (actual > 0) selection.captureScrolledRows(top, top + actual - 1, 'above')
    else selection.captureScrolledRows(bottom + actual + 1, bottom, 'below')
    ;(sel.isDragging ? selection.shiftAnchor : selection.shiftSelection)(-actual, top, bottom)
  }
  s.scrollBy(actual)
}
