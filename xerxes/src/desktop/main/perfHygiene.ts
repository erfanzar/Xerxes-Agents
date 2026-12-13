// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { cleanFolder } from './contextNavigation.js'
import type { SavedWindow } from './windowState.js'

export const CHROMIUM_PERFORMANCE_SWITCHES: ReadonlyArray<readonly [string] | readonly [string, string]> = [
  ['disable-background-networking'], ['disable-component-update'], ['disable-domain-reliability'], ['disable-sync'], ['no-first-run'],
]
export interface CommandLineLike { appendSwitch(switchName: string, value?: string): void }

export function applyChromiumPerformanceSwitches(commandLine: CommandLineLike): void {
  for (const entry of CHROMIUM_PERFORMANCE_SWITCHES) {
    if (entry.length === 2) commandLine.appendSwitch(entry[0], entry[1]); else commandLine.appendSwitch(entry[0])
  }
}

export const surfaceIdentityKey = (state: Pick<SavedWindow, 'workspace' | 'sessionId' | 'remote'>): string =>
  state.remote
    ? `ssh:${state.remote.target}:${cleanFolder(state.remote.workspacePath)}:${state.sessionId ?? ''}`
    : `local:${state.workspace ? cleanFolder(state.workspace) : ''}:${state.sessionId ?? ''}`

export interface StartupWindowPlan { readonly group: string; readonly primary: SavedWindow; readonly deferred: readonly SavedWindow[] }

export function planStartupSurfaces(saved: readonly SavedWindow[]): StartupWindowPlan[] {
  if (!saved.length) return []
  const byGroup = new Map<string, SavedWindow[]>()
  for (const row of saved) {
    const group = row.windowGroup ?? 'legacy-workspaces', list = byGroup.get(group) ?? []
    list.push(row); byGroup.set(group, list)
  }
  const plans: StartupWindowPlan[] = []
  for (const [group, rows] of byGroup) {
    const deduped: SavedWindow[] = [], indexByKey = new Map<string, number>()
    for (const row of rows) {
      const key = surfaceIdentityKey(row), idx = indexByKey.get(key)
      if (idx === undefined) { indexByKey.set(key, deduped.length); deduped.push(row) }
      else deduped[idx] = { ...row, active: deduped[idx]!.active === true || row.active === true }
    }
    let primaryIdx = -1
    for (let i = deduped.length - 1; i >= 0; i -= 1) if (deduped[i]!.active === true) { primaryIdx = i; break }
    if (primaryIdx === -1) primaryIdx = deduped.length - 1
    const primary: SavedWindow = { ...deduped[primaryIdx]!, active: true }
    const deferred = deduped.filter((_r, i) => i !== primaryIdx).map(r => ({ ...r, active: false }))
    plans.push({ group, primary, deferred })
  }
  return plans
}

export const MAX_WARM_BACKGROUND_VIEWS = 2
export const IDLE_VIEW_HIBERNATE_MS = 10 * 60 * 1000
export interface BackgroundViewCandidate {
  readonly id: number; readonly isBasePage: boolean; readonly isActive: boolean
  readonly hasActiveTurn: boolean; readonly isBusy: boolean; readonly lastActiveAt: number
}
export interface ViewEvictionOptions { readonly maxWarmBackgroundViews?: number; readonly idleHibernateMs?: number }

export function pickEvictableBackgroundViews(candidates: readonly BackgroundViewCandidate[], now: number, options: ViewEvictionOptions = {}): number[] {
  const maxWarm = Math.max(0, options.maxWarmBackgroundViews ?? MAX_WARM_BACKGROUND_VIEWS)
  const idleMs = Math.max(0, options.idleHibernateMs ?? IDLE_VIEW_HIBERNATE_MS)
  const bg = candidates.filter(c => !c.isBasePage && !c.isActive)
  const evictable = bg.filter(c => !c.hasActiveTurn && !c.isBusy).sort((a, b) => a.lastActiveAt - b.lastActiveAt)
  const toEvict = new Set<number>()
  if (idleMs > 0) for (const c of evictable) if (now - c.lastActiveAt >= idleMs) toEvict.add(c.id)
  let excess = bg.length - toEvict.size - maxWarm
  for (const c of evictable) {
    if (excess <= 0) break
    if (!toEvict.has(c.id)) { toEvict.add(c.id); excess -= 1 }
  }
  return [...toEvict]
}

export function setBoundedMapEntry<K, V>(map: Map<K, V>, key: K, value: V, maxEntries: number): void {
  const limit = Math.max(1, maxEntries)
  if (map.has(key)) map.delete(key)
  while (map.size >= limit) { const oldest = map.keys().next().value; if (oldest === undefined) break; map.delete(oldest) }
  map.set(key, value)
}

export const resolveSuspendedBrowserUrl = (currentUrl: string, retryUrl: string): string =>
  /^https?:\/\//i.test(currentUrl) ? currentUrl : /^https?:\/\//i.test(retryUrl) ? retryUrl : ''

export interface IdleCacheTrimmerOptions {
  readonly trim: () => Promise<void> | void
  readonly idleDelayMs?: number; readonly minIntervalMs?: number; readonly now?: () => number
  readonly setTimer?: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>
  readonly clearTimer?: (handle: ReturnType<typeof setTimeout>) => void
}
export interface IdleCacheTrimmer { markBackground(): void; markForeground(): void; triggerNow(): void; dispose(): void }
export const DEFAULT_CACHE_TRIM_IDLE_MS = 5 * 60 * 1000
export const DEFAULT_CACHE_TRIM_COOLDOWN_MS = 15 * 60 * 1000

export function createIdleCacheTrimmer(options: IdleCacheTrimmerOptions): IdleCacheTrimmer {
  const idleDelayMs = options.idleDelayMs ?? DEFAULT_CACHE_TRIM_IDLE_MS, minIntervalMs = options.minIntervalMs ?? DEFAULT_CACHE_TRIM_COOLDOWN_MS
  const now = options.now ?? Date.now
  const schedule = options.setTimer ?? ((fn, ms) => { const t = setTimeout(fn, ms); t.unref?.(); return t })
  const cancel = options.clearTimer ?? (h => clearTimeout(h))
  let timer: ReturnType<typeof setTimeout> | undefined, lastTrimAt = Number.NEGATIVE_INFINITY, disposed = false, inFlight = false
  const cancelPending = (): void => { if (timer !== undefined) { cancel(timer); timer = undefined } }
  const runTrim = (): void => {
    cancelPending()
    if (disposed || inFlight) return
    const current = now()
    if (current - lastTrimAt < minIntervalMs) return
    lastTrimAt = current; inFlight = true
    try {
      const res = options.trim()
      if (res && typeof (res as PromiseLike<void>).then === 'function') void Promise.resolve(res).catch(() => {}).finally(() => { inFlight = false })
      else inFlight = false
    } catch { inFlight = false }
  }
  return {
    markBackground() { if (!disposed && timer === undefined) timer = schedule(runTrim, Math.max(idleDelayMs, minIntervalMs - (now() - lastTrimAt))) },
    markForeground: cancelPending,
    triggerNow: runTrim,
    dispose() { disposed = true; cancelPending() },
  }
}
