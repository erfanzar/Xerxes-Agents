// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement } from 'react'
import type { RailPanel } from './railTabs.js'

export interface PanelLayout {
  sidebarWidth: number; reviewListWidth?: number; inspectorWidth: number; sidebarHidden: boolean
  /** Width of the conversation beside the work sheet, and whether the full thread list is docked. */
  conversationWidth?: number; threadsOpen?: boolean
  panelWidths: Readonly<Partial<Record<RailPanel, number>>>
}
const defaults: PanelLayout = { sidebarWidth: 272, inspectorWidth: 340, sidebarHidden: false, panelWidths: {} }
const PANEL_MAX = 1400
const STORAGE_KEY = 'xerxes.desktop.layout.v1'

export const PANEL_SIZES: Readonly<Record<RailPanel, { readonly width: number; readonly min: number }>> = {
  activity: { width: 366, min: 300 }, subagents: { width: 366, min: 300 }, swarm: { width: 588, min: 360 },
  btw: { width: 420, min: 320 }, background: { width: 366, min: 300 }, outputs: { width: 366, min: 300 },
  usage: { width: 366, min: 300 }, docs: { width: 640, min: 400 }, files: { width: 730, min: 420 },
  review: { width: 918, min: 480 }, terminal: { width: 666, min: 360 }, browser: { width: 538, min: 420 },
}
export const REVIEW_LIST_SIZE = { width: 360, min: 300 }
export const CHAT_MIN_WIDTH = 400

export function panelWidthOf(layout: PanelLayout, panel: RailPanel): number {
  const saved = layout.panelWidths[panel]
  if (saved !== undefined) return saved
  return panel === 'activity' && layout.inspectorWidth !== defaults.inspectorWidth ? layout.inspectorWidth : PANEL_SIZES[panel].width
}

export const vibesPanelLayout = (layout: PanelLayout): PanelLayout =>
  ({ ...layout, sidebarWidth: layout.sidebarWidth === defaults.sidebarWidth ? 270 : layout.sidebarWidth })

const clamp = (v: unknown, fallback: number, min: number, max: number): number =>
  typeof v === 'number' && Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : fallback

export function parsePanelLayout(value: unknown): PanelLayout {
  const rec = value && typeof value === 'object' ? value as Record<string, unknown> : {}
  const saved = rec.panelWidths && typeof rec.panelWidths === 'object' ? rec.panelWidths as Record<string, unknown> : {}
  const panelWidths: Partial<Record<RailPanel, number>> = {}
  for (const [panel, size] of Object.entries(PANEL_SIZES) as [RailPanel, { width: number; min: number }][]) {
    if (typeof saved[panel] === 'number' && Number.isFinite(saved[panel])) panelWidths[panel] = clamp(saved[panel], size.width, size.min, PANEL_MAX)
  }
  const listWidth = rec.reviewListWidth
  return {
    ...(typeof listWidth === 'number' && Number.isFinite(listWidth) ? { reviewListWidth: clamp(listWidth, REVIEW_LIST_SIZE.width, REVIEW_LIST_SIZE.min, PANEL_MAX) } : {}),
    ...(typeof rec.conversationWidth === 'number' && Number.isFinite(rec.conversationWidth) ? { conversationWidth: clamp(rec.conversationWidth, 448, 360, PANEL_MAX) } : {}),
    ...(rec.threadsOpen === true ? { threadsOpen: true } : {}),
    sidebarWidth: clamp(rec.sidebarWidth, 272, 180, 360), inspectorWidth: clamp(rec.inspectorWidth, 340, 260, PANEL_MAX),
    sidebarHidden: rec.sidebarHidden === true, panelWidths,
  }
}

export function usePanelLayout(): { layout: PanelLayout; setLayout: (patch: Partial<PanelLayout>) => void } {
  const [layout, update] = useState<PanelLayout>(() => {
    if (typeof window === 'undefined') return defaults
    try { return parsePanelLayout(JSON.parse(window.localStorage.getItem(STORAGE_KEY) || '{}')) } catch { return defaults }
  })
  const setLayout = (patch: Partial<PanelLayout>): void => update(cur => {
    const next = parsePanelLayout({ ...cur, ...patch })
    try { window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next)) } catch { /* ignore */ }
    return next
  })
  return { layout, setLayout }
}

export function PanelDivider({ label, value, min, max, reverse = false, onChange }: {
  label: string; value: number; min: number; max: number; reverse?: boolean; onChange: (value: number) => void
}): ReactElement {
  const [drag, setDrag] = useState<{ x: number; value: number } | null>(null)
  const change = (next: number): void => onChange(Math.max(min, Math.min(max, next)))
  return (
    <div className="panel-divider" data-dragging={drag ? 'true' : undefined} role="separator" aria-label={label}
      aria-orientation="vertical" aria-valuenow={value} aria-valuemin={min} aria-valuemax={max} tabIndex={0}
      onPointerDown={e => { e.currentTarget.focus(); e.currentTarget.setPointerCapture(e.pointerId); setDrag({ x: e.clientX, value }); e.preventDefault() }}
      onPointerMove={e => { if (drag) change(drag.value + (e.clientX - drag.x) * (reverse ? -1 : 1)) }}
      onPointerUp={() => setDrag(null)} onLostPointerCapture={() => setDrag(null)}
      onKeyDown={e => {
        if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); change(value + (e.key === 'ArrowRight' ? 16 : -16) * (reverse ? -1 : 1)) }
        else if (e.key === 'Home') { e.preventDefault(); change(min) }
        else if (e.key === 'End') { e.preventDefault(); change(max) }
      }} />
  )
}
