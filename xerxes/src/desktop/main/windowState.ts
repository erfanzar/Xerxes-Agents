// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isAbsolute } from 'node:path'

import { isRecord } from '../../core/parse.js'
import { readCachedSync, writeAtomicSync } from './jsonStore.js'
import { remoteTarget, type RemoteTarget } from './remote.js'

export interface WindowBounds { x: number; y: number; width: number; height: number }
export interface SavedWindow {
  windowGroup?: string
  active?: boolean
  workspace: string | null
  sessionId: string | null
  remote: RemoteTarget | null
  bounds: WindowBounds
  maximized: boolean
  fullscreen: boolean
}

export const MAX_SAVED_WINDOWS = 100
export const MAX_RESTORED_VIEWS = 10
const TAG = 'window-layout'

export function parseWindowLayout(value: unknown): SavedWindow[] {
  if (!isRecord(value) || value.version !== 1 || !Array.isArray(value.windows) || value.windows.length > MAX_SAVED_WINDOWS) {
    throw new Error('Invalid saved window layout')
  }
  return value.windows.map((item: unknown) => {
    if (!isRecord(item)) throw new Error('Invalid saved window')
    const b = isRecord(item.bounds) ? item.bounds : undefined
    if (!b || (['x', 'y', 'width', 'height'] as const).some(k => typeof b[k] !== 'number' || !Number.isSafeInteger(b[k]) || Math.abs(b[k] as number) > 100_000)
      || (b.width as number) < 1 || (b.height as number) < 1) throw new Error('Invalid saved window bounds')
    if (item.workspace !== null && (typeof item.workspace !== 'string' || !isAbsolute(item.workspace) || /[\x00-\x1f]/.test(item.workspace))) throw new Error('Invalid saved workspace')
    if (item.sessionId !== null && (typeof item.sessionId !== 'string' || !/^[a-zA-Z0-9_-]{1,256}$/.test(item.sessionId))) throw new Error('Invalid saved session')
    if (typeof item.maximized !== 'boolean' || typeof item.fullscreen !== 'boolean') throw new Error('Invalid saved window mode')
    if (item.windowGroup !== undefined && (typeof item.windowGroup !== 'string' || !/^[a-zA-Z0-9_-]{1,64}$/.test(item.windowGroup))) throw new Error('Invalid window group')
    if (item.active !== undefined && typeof item.active !== 'boolean') throw new Error('Invalid active view')
    const remote = item.remote === null ? null : remoteTarget(item.remote)
    return {
      ...(typeof item.windowGroup === 'string' ? { windowGroup: item.windowGroup } : {}),
      ...(typeof item.active === 'boolean' ? { active: item.active } : {}),
      workspace: remote ? null : (item.workspace as string | null),
      sessionId: item.sessionId as string | null,
      remote,
      bounds: { x: b.x as number, y: b.y as number, width: b.width as number, height: b.height as number },
      maximized: item.maximized,
      fullscreen: item.fullscreen,
    }
  })
}

const cloneWindows = (windows: readonly SavedWindow[]): SavedWindow[] =>
  windows.map(w => ({ ...w, bounds: { ...w.bounds }, remote: w.remote ? { ...w.remote } : null }))

/** Keep the entire restored frame on a connected work area, including a moved dock. */
export function visibleWindowBounds(bounds: WindowBounds, areas: readonly WindowBounds[]): WindowBounds {
  const overlap = (a: WindowBounds) => Math.max(0, Math.min(bounds.x + bounds.width, a.x + a.width) - Math.max(bounds.x, a.x))
    * Math.max(0, Math.min(bounds.y + bounds.height, a.y + a.height) - Math.max(bounds.y, a.y))
  const area = [...areas].sort((a, b) => overlap(b) - overlap(a))[0]
  if (!area) return bounds
  const width = Math.min(area.width, Math.max(760, bounds.width)), height = Math.min(area.height, Math.max(560, bounds.height))
  return { width, height, x: Math.min(Math.max(bounds.x, area.x), area.x + area.width - width), y: Math.min(Math.max(bounds.y, area.y), area.y + area.height - height) }
}

export function loadWindowLayout(file: string): SavedWindow[] | null {
  const res = readCachedSync(file, raw => parseWindowLayout(JSON.parse(raw)), TAG)
  if (res.ok) return cloneWindows(res.value)
  if (!res.missing && res.error !== undefined) console.error('Could not restore desktop windows:', res.error)
  return null
}

export function saveWindowLayout(file: string, windows: readonly SavedWindow[]): void {
  const validated = parseWindowLayout({ version: 1, windows })
  writeAtomicSync(file, `${JSON.stringify({ version: 1, windows: validated })}\n`, {
    dirMode: 0o700, fileMode: 0o600, tag: TAG, cacheValue: validated,
  })
}

interface RecordedSurface { read: () => SavedWindow; usedAt: number }

/** Tracks open surfaces ranked by recency and remembers the last closing window on quit. */
export class WindowLayoutRecorder {
  private readonly live = new Map<number, RecordedSurface>()
  private lastClosed: SavedWindow[] | null = null
  private clock = 0

  set(id: number, read: () => SavedWindow): void { this.live.set(id, { read, usedAt: ++this.clock }); this.lastClosed = null }
  get(id: number): (() => SavedWindow) | undefined { return this.live.get(id)?.read }
  delete(id: number): void { this.live.delete(id) }
  used(id: number): void { const e = this.live.get(id); if (e) e.usedAt = ++this.clock }
  mostRecent(ids: Iterable<number>): number | undefined {
    let best: number | undefined, bestAt = -1
    for (const id of ids) { const t = this.live.get(id)?.usedAt; if (t !== undefined && t > bestAt) { best = id; bestAt = t } }
    return best
  }
  closing(windowGroup: string): void { this.lastClosed = this.rows().filter(row => row.windowGroup === windowGroup) }
  rows(): SavedWindow[] {
    if (!this.live.size) return this.lastClosed ?? []
    const entries = [...this.live.values()].map(e => ({ row: e.read(), usedAt: e.usedAt }))
    const rank = (a: typeof entries[number], b: typeof entries[number]) => Number(b.row.active === true) - Number(a.row.active === true) || b.usedAt - a.usedAt
    const groups = new Map<string | undefined, typeof entries>()
    for (const e of entries) { const g = groups.get(e.row.windowGroup) ?? []; g.push(e); groups.set(e.row.windowGroup, g) }
    const kept = new Set([...groups.values()].flatMap(g => g.sort(rank).slice(0, MAX_RESTORED_VIEWS)).sort(rank).slice(0, MAX_SAVED_WINDOWS))
    return entries.filter(e => kept.has(e)).map(e => e.row)
  }
}
