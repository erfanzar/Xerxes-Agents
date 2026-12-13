// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useState, type ReactElement } from 'react'
import { readStorage, writeStorage } from './panelPrimitives.js'
import { isMacPlatform } from './runModeView.js'
import type { Snapshot } from './store.js'
import { TerminalPanel } from './TerminalPanel.js'
import { T3Icon } from './T3Icons.js'

export const TERMINAL_DRAWER_KEY = 'xerxes.desktop.terminalDrawer.v1', TERMINAL_DRAWER_DEFAULT_HEIGHT = 280, TERMINAL_DRAWER_MIN_HEIGHT = 180, TERMINAL_DRAWER_MAX_HEIGHT = 620

export const clampTerminalDrawerHeight = (height: unknown): number =>
  typeof height === 'number' && Number.isFinite(height) ? Math.max(TERMINAL_DRAWER_MIN_HEIGHT, Math.min(TERMINAL_DRAWER_MAX_HEIGHT, Math.round(height))) : TERMINAL_DRAWER_DEFAULT_HEIGHT

export function loadTerminalDrawerHeight(): number {
  const raw = readStorage(TERMINAL_DRAWER_KEY)
  if (!raw) return TERMINAL_DRAWER_DEFAULT_HEIGHT
  try { return clampTerminalDrawerHeight((JSON.parse(raw) as { height?: unknown })?.height) } catch { return TERMINAL_DRAWER_DEFAULT_HEIGHT }
}

export const saveTerminalDrawerHeight = (height: number): void => writeStorage(TERMINAL_DRAWER_KEY, JSON.stringify({ height: clampTerminalDrawerHeight(height) }))

export function TerminalDrawer({ snap, height, onResize, onMoveToRightPanel, onClose }: { readonly snap: Snapshot; readonly height: number; readonly onResize: (nextHeight: number) => void; readonly onMoveToRightPanel: () => void; readonly onClose: () => void }): ReactElement {
  const [drag, setDrag] = useState<{ readonly y: number; readonly height: number } | null>(null)
  const clamped = clampTerminalDrawerHeight(height), folder = snap.cwd.replaceAll('\\', '/').split('/').filter(Boolean).at(-1) || 'workspace'
  const updateHeight = (next: number): void => { const b = clampTerminalDrawerHeight(next); onResize(b); saveTerminalDrawerHeight(b) }
  const keyTargets: Record<string, number> = { ArrowUp: clamped + 24, ArrowDown: clamped - 24, Home: TERMINAL_DRAWER_MIN_HEIGHT, End: TERMINAL_DRAWER_MAX_HEIGHT }
  return <section className="t3-term-drawer" data-thread-terminal-drawer="true" aria-label="Terminal drawer" style={{ height: `${clamped}px` }}>
    <div className="t3-term-drawer__resize" role="separator" aria-label="Resize terminal drawer" aria-orientation="horizontal" aria-valuenow={clamped} aria-valuemin={TERMINAL_DRAWER_MIN_HEIGHT} aria-valuemax={TERMINAL_DRAWER_MAX_HEIGHT} tabIndex={0}
      onPointerDown={e => { e.currentTarget.focus(); e.currentTarget.setPointerCapture(e.pointerId); setDrag({ y: e.clientY, height: clamped }); e.preventDefault() }}
      onPointerMove={e => { if (drag) updateHeight(drag.height + (drag.y - e.clientY)) }}
      onPointerUp={() => setDrag(null)} onLostPointerCapture={() => setDrag(null)}
      onKeyDown={e => { const next = keyTargets[e.key]; if (next !== undefined) { e.preventDefault(); updateHeight(next) } }} />
    <header className="t3-term-drawer__head">
      <div className="t3-term-drawer__title"><T3Icon name="terminal" size={13} /><span>Terminal</span><span className="t3-term-drawer__meta">{folder}{snap.branch ? ` · ${snap.branch}` : ''}</span></div>
      <div className="t3-term-drawer__actions">
        <button type="button" className="t3-term-drawer__btn" title="Move terminal to right panel" aria-label="Move terminal to right panel" onClick={onMoveToRightPanel}><T3Icon name="panelRight" size={13} /></button>
        <button type="button" className="t3-term-drawer__btn" title={`Close terminal drawer (${isMacPlatform() ? '⌘J' : 'Ctrl+J'})`} aria-label="Close terminal drawer" onClick={onClose}><T3Icon name="close" size={13} /></button>
      </div>
    </header>
    <div className="t3-term-drawer__body"><TerminalPanel snap={snap} /></div>
  </section>
}
