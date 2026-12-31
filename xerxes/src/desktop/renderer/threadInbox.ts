// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from 'react'

export const THREAD_INBOX_KEY = 'xerxes.desktop.threadInbox.v2'
const LEGACY_THREAD_INBOX_KEY = 'xerxes.desktop.threadInbox.v1'
export const THREAD_META_KEY = 'xerxes.desktop.threadMeta.v1'
const MAX_THREAD_META_ENTRIES = 300

export interface ThreadMetaEntry {
  readonly id: string
  readonly title?: string
  readonly cwd?: string
  readonly host?: string
  readonly provider?: string
  readonly branch?: string
  readonly status?: string
  readonly turnStartedAt?: number
  readonly activeAt?: number
  /** Work this thread was last seen doing. Only the window that owns a Darius job can tell when that job ends. */
  readonly busy?: 'turn' | 'job'
  /** The work ended and nobody has opened the thread since. */
  readonly unseen?: 'done' | 'waiting'
  readonly updatedAt: number
}
export type ThreadMetaMap = Readonly<Record<string, ThreadMetaEntry>>
export type SidebarViewMode = 'inbox' | 'folders'

export const PROJECT_MONOGRAM_COLORS = [
  'blue', 'indigo', 'violet', 'purple', 'pink', 'rose', 'orange', 'amber', 'emerald', 'teal', 'cyan', 'sky',
] as const
export type ProjectMonogramColor = typeof PROJECT_MONOGRAM_COLORS[number]

export interface ThreadInboxState {
  readonly viewMode: SidebarViewMode
  readonly projectScope: readonly string[]
  readonly hiddenWorkspaces: readonly string[]
  readonly pinnedIds: readonly string[]
  readonly settledIds: readonly string[]
  readonly snoozed: Readonly<Record<string, number>>
  readonly snoozedOpen: boolean
  readonly settledOpen: boolean
}

export interface InboxUndoEntry {
  readonly threadId: string
  readonly title: string
  readonly verb: 'Settled' | 'Restored' | 'Snoozed' | 'Woke' | 'Pinned' | 'Unpinned' | 'Removed'
  readonly previous: ThreadInboxState
}

const DEFAULT_INBOX_STATE: ThreadInboxState = {
  viewMode: 'folders', projectScope: [], hiddenWorkspaces: [], pinnedIds: [], settledIds: [], snoozed: {}, snoozedOpen: false, settledOpen: true,
}

interface StorageLike { getItem(key: string): string | null; setItem(key: string, value: string): void }

function defaultStorage(): StorageLike | undefined {
  try { return (globalThis as { localStorage?: StorageLike }).localStorage } catch { return undefined }
}

function uniqueStrings(value: unknown, max = 500): string[] {
  if (!Array.isArray(value)) return []
  const seen = new Set<string>(), out: string[] = []
  for (const item of value) {
    if (typeof item !== 'string' || !item || item.length > 512 || seen.has(item)) continue
    seen.add(item); out.push(item)
    if (out.length >= max) break
  }
  return out
}

export function normalizeWorkspacePath(cwd: string): string {
  const trimmed = cwd.trim().replace(/\/+$/, '')
  return trimmed || (cwd.trim().startsWith('/') ? '/' : '')
}

export function parseThreadInboxState(value: unknown): ThreadInboxState {
  const r = value && typeof value === 'object' ? (value as Record<string, unknown>) : {}
  const snoozed: Record<string, number> = {}
  if (r.snoozed && typeof r.snoozed === 'object' && !Array.isArray(r.snoozed)) {
    let count = 0
    for (const [id, wakeAt] of Object.entries(r.snoozed as Record<string, unknown>)) {
      if (!id || id.length > 256 || typeof wakeAt !== 'number' || !Number.isFinite(wakeAt) || wakeAt <= 0) continue
      snoozed[id] = wakeAt
      if (++count >= 500) break
    }
  }
  return {
    viewMode: r.viewMode === 'inbox' ? 'inbox' : 'folders',
    projectScope: uniqueStrings(r.projectScope, 200),
    hiddenWorkspaces: uniqueStrings(Array.isArray(r.hiddenWorkspaces) ? r.hiddenWorkspaces.map(i => (typeof i === 'string' ? normalizeWorkspacePath(i) : '')) : [], 200),
    pinnedIds: uniqueStrings(r.pinnedIds, 200),
    settledIds: uniqueStrings(r.settledIds, 500),
    snoozed,
    snoozedOpen: r.snoozedOpen === true,
    settledOpen: r.settledOpen !== false,
  }
}

export function loadThreadInboxState(storage: StorageLike | undefined = defaultStorage()): ThreadInboxState {
  try {
    const raw = storage?.getItem(THREAD_INBOX_KEY)
    if (raw) return parseThreadInboxState(JSON.parse(raw))
    const legacy = storage?.getItem(LEGACY_THREAD_INBOX_KEY)
    if (legacy) return parseThreadInboxState({ ...(JSON.parse(legacy) as Record<string, unknown>), viewMode: 'folders' })
    return DEFAULT_INBOX_STATE
  } catch { return DEFAULT_INBOX_STATE }
}

export function saveThreadInboxState(state: ThreadInboxState, storage: StorageLike | undefined = defaultStorage()): void {
  try { storage?.setItem(THREAD_INBOX_KEY, JSON.stringify(state)) } catch { /* in-memory fallback */ }
}

let cachedState: ThreadInboxState | null = null
const listeners = new Set<() => void>()
const getState = (): ThreadInboxState => (cachedState ??= loadThreadInboxState())
const emit = (): void => { for (const fn of listeners) fn() }

export function setThreadInboxState(updater: (current: ThreadInboxState) => ThreadInboxState): ThreadInboxState {
  const next = parseThreadInboxState(updater(getState()))
  cachedState = next; saveThreadInboxState(next); emit()
  return next
}
export function setSidebarViewMode(viewMode: SidebarViewMode): void { setThreadInboxState(c => ({ ...c, viewMode })) }
export function subscribeThreadInbox(listener: () => void): () => void { listeners.add(listener); return () => { listeners.delete(listener) } }

let cachedMeta: ThreadMetaMap | null = null
const metaListeners = new Set<() => void>()
const getThreadMeta = (): ThreadMetaMap => (cachedMeta ??= loadThreadMetaMap())
const emitMeta = (): void => { for (const fn of metaListeners) fn() }

export function resetThreadInboxCacheForTests(): void { seenProgress.clear(); cachedState = null; cachedMeta = null }
export function subscribeThreadMeta(listener: () => void): () => void { metaListeners.add(listener); return () => { metaListeners.delete(listener) } }

const strField = (v: unknown, max = 512): string | undefined => (typeof v === 'string' && v.trim() ? v.trim().slice(0, max) : undefined)
const numField = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : undefined)

export function parseThreadMetaMap(value: unknown): ThreadMetaMap {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return {}
  const out: Record<string, ThreadMetaEntry> = {}
  let count = 0
  for (const [id, raw] of Object.entries(value as Record<string, unknown>)) {
    if (!id || id.length > 256 || !raw || typeof raw !== 'object' || Array.isArray(raw)) continue
    const rec = raw as Record<string, unknown>
    const title = strField(rec.title, 512), cwd = strField(rec.cwd, 4096), host = strField(rec.host, 200)
    const provider = strField(rec.provider, 64), branch = strField(rec.branch, 200), status = strField(rec.status, 32)
    const turnStartedAt = numField(rec.turnStartedAt), activeAt = numField(rec.activeAt)
    out[id] = {
      id,
      ...(title ? { title } : {}), ...(cwd ? { cwd } : {}), ...(host ? { host } : {}),
      ...(provider ? { provider } : {}), ...(branch ? { branch } : {}), ...(status ? { status } : {}),
      ...(turnStartedAt !== undefined ? { turnStartedAt } : {}), ...(activeAt !== undefined ? { activeAt } : {}),
      ...(rec.busy === 'turn' || rec.busy === 'job' ? { busy: rec.busy } : {}), ...(rec.unseen === 'done' || rec.unseen === 'waiting' ? { unseen: rec.unseen } : {}),
      updatedAt: numField(rec.updatedAt) ?? Date.now(),
    }
    if (++count >= MAX_THREAD_META_ENTRIES) break
  }
  return out
}

export function loadThreadMetaMap(storage: StorageLike | undefined = defaultStorage()): ThreadMetaMap {
  try { const raw = storage?.getItem(THREAD_META_KEY); return raw ? parseThreadMetaMap(JSON.parse(raw)) : {} }
  catch { return {} }
}

export function saveThreadMetaMap(map: ThreadMetaMap, storage: StorageLike | undefined = defaultStorage()): void {
  try { storage?.setItem(THREAD_META_KEY, JSON.stringify(map)) } catch { /* in-memory fallback */ }
}

export interface ThreadMetaObservation {
  readonly id: string
  readonly title?: string
  readonly cwd?: string
  readonly host?: string
  readonly provider?: string
  readonly authoritativeProvider?: boolean
  readonly branch?: string
  readonly status?: string
  readonly turnStartedAt?: number
  readonly activeAt?: number
}

export function recordThreadMetaObservations(
  observations: readonly ThreadMetaObservation[],
  now: number = Date.now(),
  storage: StorageLike | undefined = defaultStorage(),
): ThreadMetaMap {
  if (observations.length === 0) return getThreadMeta()
  const current = getThreadMeta()
  let next: Record<string, ThreadMetaEntry> | null = null
  for (const obs of observations) {
    if (!obs.id) continue
    const prev = (next ?? current)[obs.id]
    const working = obs.status === 'working' || obs.status === 'running'
    const title = obs.title && !obs.title.startsWith('#') ? obs.title : (prev?.title ?? obs.title)
    const cwd = obs.cwd || prev?.cwd, host = obs.host || prev?.host, branch = obs.branch || prev?.branch
    const provider = obs.authoritativeProvider && obs.provider ? obs.provider
      : (obs.provider && obs.provider !== 'xerxes' ? obs.provider : (prev?.provider ?? obs.provider))
    const status = obs.status ?? prev?.status
    const turnStartedAt = working ? (obs.turnStartedAt ?? prev?.turnStartedAt ?? obs.activeAt ?? now) : undefined
    const activeAt = obs.activeAt !== undefined ? Math.max(prev?.activeAt ?? 0, obs.activeAt) : prev?.activeAt
    const candidate: ThreadMetaEntry = {
      id: obs.id,
      ...(title ? { title } : {}), ...(cwd ? { cwd } : {}), ...(host ? { host } : {}),
      ...(provider ? { provider } : {}), ...(branch ? { branch } : {}), ...(status ? { status } : {}),
      ...(turnStartedAt !== undefined ? { turnStartedAt } : {}), ...(activeAt !== undefined ? { activeAt } : {}),
      ...(prev?.busy ? { busy: prev.busy } : {}), ...(prev?.unseen ? { unseen: prev.unseen } : {}),
      updatedAt: prev?.updatedAt ?? now,
    }
    if (prev && prev.title === candidate.title && prev.cwd === candidate.cwd && prev.host === candidate.host
      && prev.provider === candidate.provider && prev.branch === candidate.branch && prev.status === candidate.status
      && prev.turnStartedAt === candidate.turnStartedAt && prev.activeAt === candidate.activeAt) continue
    if (!next) next = { ...current }
    next[obs.id] = { ...candidate, updatedAt: now }
  }
  if (!next) return current
  const keys = Object.keys(next)
  if (keys.length > MAX_THREAD_META_ENTRIES) {
    const pinnedSet = new Set(getState().pinnedIds)
    const order = new Map(observations.map((o, i) => [o.id, i]))
    const entries = next
    const running = (id: string) => entries[id]!.status === 'working' || entries[id]!.status === 'running'
    const retained = keys.sort((a, b) => {
      const pinned = Number(pinnedSet.has(b)) - Number(pinnedSet.has(a))
      if (pinned) return pinned
      const tracked = Number(!!(entries[b]!.busy || entries[b]!.unseen)) - Number(!!(entries[a]!.busy || entries[a]!.unseen))
      if (tracked) return tracked
      const l = order.get(a), r = order.get(b)
      if (l === undefined && r === undefined) return entries[b]!.updatedAt - entries[a]!.updatedAt
      if (l === undefined) return 1
      if (r === undefined) return -1
      return Number(running(b)) - Number(running(a)) || (entries[b]!.activeAt ?? 0) - (entries[a]!.activeAt ?? 0) || l - r
    }).slice(0, MAX_THREAD_META_ENTRIES)
    if (retained.every(k => current[k] === entries[k])) return current
    next = Object.fromEntries(retained.map(k => [k, entries[k]!]))
  }
  cachedMeta = next; saveThreadMetaMap(next, storage); emitMeta()
  return next
}

export interface ThreadProgress {
  readonly id: string
  readonly busy: 'turn' | 'job' | null
  readonly waiting?: boolean
  /** Open in this window. */
  readonly open: boolean
}

// Lists refresh at different times in different windows. For a thread that is not open here, only a
// change this window saw counts, so an old list cannot undo what the window showing it knows.
const seenProgress = new Map<string, string>()

/** Remembers which threads finished while nobody was looking. Opening one in a focused window clears it. */
export function recordThreadProgress(
  rows: readonly ThreadProgress[], focused: boolean, now: number = Date.now(), storage: StorageLike | undefined = defaultStorage(), seen: Map<string, string> = seenProgress,
): ThreadMetaMap {
  const current = getThreadMeta()
  let next: Record<string, ThreadMetaEntry> | null = null
  for (const row of rows) {
    const prev: ThreadMetaEntry | undefined = (next ?? current)[row.id]
    const state = row.busy ?? (row.waiting ? 'waiting' : 'idle'), changed = seen.get(row.id) !== state
    seen.set(row.id, state)
    if (!row.open && (!changed || prev?.busy === 'job')) continue
    let busy: ThreadMetaEntry['busy'] = prev?.busy, unseen: ThreadMetaEntry['unseen'] = prev?.unseen
    if (row.busy) { busy = row.busy; unseen = undefined }
    // A question pauses a turn without ending it.
    else if (busy && (row.open || !row.waiting)) { busy = undefined; unseen = row.waiting ? 'waiting' : 'done' }
    if (row.open && focused) unseen = undefined
    if (busy === prev?.busy && unseen === prev?.unseen) continue
    const { busy: _busy, unseen: _unseen, ...rest }: ThreadMetaEntry = prev ?? { id: row.id, updatedAt: now }
    const entry: ThreadMetaEntry = { ...rest, ...(busy ? { busy } : {}), ...(unseen ? { unseen } : {}), updatedAt: now }
    next = { ...(next ?? current), [row.id]: entry }
  }
  if (!next) return current
  cachedMeta = next; saveThreadMetaMap(next, storage); emitMeta()
  return next
}

const jobLock = (id: string): string => `xerxes.desktop.job:${id}`

/** Held by the window that runs a job. The browser releases it even if that window crashes. */
export function holdJob(id: string): () => void {
  let release = (): void => {}
  const closed = new Promise<void>(resolve => { release = resolve })
  void globalThis.navigator?.locks?.request(jobLock(id), () => closed)
  return release
}

/** Jobs marked as running that no window runs any more, for example after a crash. They wait for the owner. */
export function recordAbandonedJobs(held: readonly string[], now: number = Date.now(), storage: StorageLike | undefined = defaultStorage()): ThreadMetaMap {
  const lost = Object.values(getThreadMeta()).filter(m => m.busy === 'job' && !held.includes(jobLock(m.id)))
  return recordThreadProgress(lost.map(m => ({ id: m.id, busy: null, waiting: true, open: true })), false, now, storage, new Map())
}

/** What a thread's row should say when the list itself only knows it is not running a turn. */
export function threadProgressStatus(entry: ThreadMetaEntry | undefined): 'working' | 'waiting' | 'done' | undefined {
  return entry?.unseen ?? (entry?.busy === 'job' ? 'working' : undefined)
}

function useStorageSync(key: string, onReload: () => void): void {
  useEffect(() => {
    if (typeof window === 'undefined') return
    const onStorage = (e: StorageEvent): void => { if (e.key === null || e.key === key) onReload() }
    window.addEventListener('storage', onStorage)
    return () => window.removeEventListener('storage', onStorage)
  }, [key, onReload])
}

export function useThreadMetaCache(): ThreadMetaMap {
  const meta = useSyncExternalStore(subscribeThreadMeta, getThreadMeta, getThreadMeta)
  const reload = useCallback(() => { cachedMeta = loadThreadMetaMap(); emitMeta() }, [])
  useStorageSync(THREAD_META_KEY, reload)
  return meta
}

// ── Pure inbox mutations ──

const withoutId = (list: readonly string[], id: string): string[] => list.filter(item => item !== id)
const omitKey = (map: Readonly<Record<string, number>>, id: string): Record<string, number> => {
  const copy = { ...map }; delete copy[id]; return copy
}

export function isSnoozedActive(snoozed: Readonly<Record<string, number>>, id: string, now: number = Date.now()): boolean {
  const wakeAt = snoozed[id]
  return typeof wakeAt === 'number' && wakeAt > now
}

export function togglePinInState(state: ThreadInboxState, id: string): ThreadInboxState {
  if (state.pinnedIds.includes(id)) return { ...state, pinnedIds: withoutId(state.pinnedIds, id) }
  return { ...state, pinnedIds: [id, ...state.pinnedIds], settledIds: withoutId(state.settledIds, id), snoozed: omitKey(state.snoozed, id) }
}

export function setSettledInState(state: ThreadInboxState, id: string, settled: boolean): ThreadInboxState {
  if (!settled) return { ...state, settledIds: withoutId(state.settledIds, id) }
  return { ...state, pinnedIds: withoutId(state.pinnedIds, id), settledIds: [id, ...withoutId(state.settledIds, id)], snoozed: omitKey(state.snoozed, id) }
}

export function hideWorkspaceInState(state: ThreadInboxState, cwd: string): ThreadInboxState {
  const clean = normalizeWorkspacePath(cwd)
  if (!clean) return state
  return {
    ...state,
    projectScope: state.projectScope.filter(i => normalizeWorkspacePath(i) !== clean),
    hiddenWorkspaces: state.hiddenWorkspaces.includes(clean) ? state.hiddenWorkspaces : [...state.hiddenWorkspaces, clean],
  }
}

export function unhideWorkspaceInState(state: ThreadInboxState, cwd: string): ThreadInboxState {
  const clean = normalizeWorkspacePath(cwd)
  if (!clean || !state.hiddenWorkspaces.includes(clean)) return state
  return { ...state, hiddenWorkspaces: withoutId(state.hiddenWorkspaces, clean) }
}

export function setSnoozedInState(state: ThreadInboxState, id: string, wakeAt: number | null): ThreadInboxState {
  if (wakeAt === null) return { ...state, snoozed: omitKey(state.snoozed, id) }
  return { ...state, pinnedIds: withoutId(state.pinnedIds, id), settledIds: withoutId(state.settledIds, id), snoozed: { ...state.snoozed, [id]: wakeAt } }
}

export interface SnoozePreset { readonly id: string; readonly label: string; readonly detail: string; readonly wakeAt: number }

function formatClockTime(ms: number): string {
  try { return new Date(ms).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' }) } catch { return '' }
}

export function snoozePresets(now: number = Date.now()): readonly SnoozePreset[] {
  const oneHour = now + 60 * 60_000, threeHours = now + 3 * 60 * 60_000
  const atNine = (days: number): number => { const d = new Date(now); d.setDate(d.getDate() + days); d.setHours(9, 0, 0, 0); return d.getTime() }
  return [
    { id: '1h', label: '1 hour', detail: formatClockTime(oneHour), wakeAt: oneHour },
    { id: '3h', label: '3 hours', detail: formatClockTime(threeHours), wakeAt: threeHours },
    { id: 'tomorrow', label: 'Tomorrow', detail: '9:00 AM', wakeAt: atNine(1) },
    { id: 'week', label: 'Next week', detail: '7 days', wakeAt: atNine(7) },
  ]
}

export function formatSnoozeRemaining(wakeAt: number, now: number = Date.now()): string {
  const diff = wakeAt - now
  if (diff <= 0) return 'now'
  const mins = Math.ceil(diff / 60_000)
  if (mins < 60) return `${mins}m`
  const hrs = Math.round(mins / 60)
  return hrs < 24 ? `${hrs}h` : `${Math.round(hrs / 24)}d`
}

export interface InboxPartition<T> {
  readonly pinned: readonly T[]
  readonly active: readonly T[]
  readonly snoozed: readonly T[]
  readonly settled: readonly T[]
}

export function partitionInboxThreads<T extends { readonly id: string; readonly status?: string; readonly offline?: boolean; readonly current?: boolean; readonly unseen?: boolean }>(
  rows: readonly T[],
  state: ThreadInboxState,
  now: number = Date.now(),
): InboxPartition<T> {
  const pinOrder = new Map<string, number>(state.pinnedIds.map((id, i) => [id, i]))
  const pinned: T[] = [], finished: T[] = [], active: T[] = [], snoozed: T[] = [], settled: T[] = []
  for (const row of rows) {
    // Derive settled from live state so a new turn brings the thread back automatically.
    // The open thread stays listed whatever its state, so the list always shows where you are.
    const activeTurn = row.current || !row.offline && (row.status === 'working' || row.status === 'running' || row.status === 'waiting')
    if (pinOrder.has(row.id)) pinned.push(row)
    else if (activeTurn) active.push(row)
    else if (isSnoozedActive(state.snoozed, row.id, now)) snoozed.push(row)
    else if (row.unseen) finished.push(row)
    else settled.push(row)
  }
  pinned.sort((a, b) => (pinOrder.get(a.id) ?? 0) - (pinOrder.get(b.id) ?? 0))
  // Finished work stays on top until it is opened.
  return { pinned, active: [...finished, ...active], snoozed, settled }
}

export function monogramForProject(name: string, seed?: string): { readonly text: string; readonly color: ProjectMonogramColor } {
  const clean = name.trim() || 'W'
  const words = clean.replace(/([a-z])([A-Z])/g, '$1 $2').split(/[^A-Za-z0-9]+/).filter(Boolean)
  let text: string
  if (words.length >= 2) text = `${words[0]![0]!}${words[1]![0]!}`.toUpperCase()
  else {
    const single = words[0] ?? clean, digit = single.match(/[0-9]/)
    text = digit && single.length >= 2 && single[0] !== digit[0] ? `${single[0]!}${digit[0]!}`.toUpperCase() : single.slice(0, 2).toUpperCase()
  }
  const src = (seed || clean).toLowerCase()
  let hash = 2166136261
  for (let i = 0; i < src.length; i += 1) { hash ^= src.charCodeAt(i); hash = Math.imul(hash, 16777619) }
  return { text, color: PROJECT_MONOGRAM_COLORS[Math.abs(hash) % PROJECT_MONOGRAM_COLORS.length]! }
}

export function useThreadInbox(): {
  readonly state: ThreadInboxState
  readonly undo: InboxUndoEntry | null
  readonly dismissUndo: () => void
  readonly applyUndo: () => void
  readonly setViewMode: (mode: SidebarViewMode) => void
  readonly toggleProjectScope: (cwd: string) => void
  readonly clearProjectScope: () => void
  readonly togglePin: (id: string, title: string) => void
  readonly settle: (id: string, title: string, settled: boolean) => void
  readonly snooze: (id: string, title: string, wakeAt: number | null) => void
  readonly toggleShelf: (shelf: 'snoozed' | 'settled') => void
  readonly hideWorkspace: (cwd: string, label: string) => void
  readonly unhideWorkspace: (cwd: string) => void
} {
  const state = useSyncExternalStore(subscribeThreadInbox, getState, () => DEFAULT_INBOX_STATE)
  const [undo, setUndo] = useState<InboxUndoEntry | null>(null)
  const reload = useCallback(() => { cachedState = loadThreadInboxState(); emit() }, [])
  useStorageSync(THREAD_INBOX_KEY, reload)

  useEffect(() => {
    if (!undo) return
    const timer = setTimeout(() => setUndo(null), 7000)
    return () => clearTimeout(timer)
  }, [undo])

  const setViewMode = useCallback((viewMode: SidebarViewMode) => setThreadInboxState(c => ({ ...c, viewMode })), [])
  const toggleProjectScope = useCallback((cwd: string) => setThreadInboxState(c => ({
    ...c, projectScope: c.projectScope.includes(cwd) ? withoutId(c.projectScope, cwd) : [...c.projectScope, cwd],
  })), [])
  const clearProjectScope = useCallback(() => setThreadInboxState(c => ({ ...c, projectScope: [] })), [])
  const togglePin = useCallback((id: string, title: string) => {
    const previous = getState()
    setThreadInboxState(c => togglePinInState(c, id))
    setUndo({ threadId: id, title: title || 'Thread', verb: previous.pinnedIds.includes(id) ? 'Unpinned' : 'Pinned', previous })
  }, [])
  const settle = useCallback((id: string, title: string, settled: boolean) => {
    const previous = getState()
    setThreadInboxState(c => setSettledInState(c, id, settled))
    setUndo({ threadId: id, title: title || 'Thread', verb: settled ? 'Settled' : 'Restored', previous })
  }, [])
  const snooze = useCallback((id: string, title: string, wakeAt: number | null) => {
    const previous = getState()
    setThreadInboxState(c => setSnoozedInState(c, id, wakeAt))
    setUndo({ threadId: id, title: title || 'Thread', verb: wakeAt === null ? 'Woke' : 'Snoozed', previous })
  }, [])
  const toggleShelf = useCallback((shelf: 'snoozed' | 'settled') => setThreadInboxState(c =>
    shelf === 'snoozed' ? { ...c, snoozedOpen: !c.snoozedOpen } : { ...c, settledOpen: !c.settledOpen }), [])
  const hideWorkspace = useCallback((cwd: string, label: string) => {
    const previous = getState()
    setThreadInboxState(c => hideWorkspaceInState(c, cwd))
    setUndo({ threadId: cwd, title: label || cwd, verb: 'Removed', previous })
  }, [])
  const unhideWorkspace = useCallback((cwd: string) => setThreadInboxState(c => unhideWorkspaceInState(c, cwd)), [])
  const applyUndo = useCallback(() => setUndo(c => { if (c) setThreadInboxState(() => c.previous); return null }), [])
  const dismissUndo = useCallback(() => setUndo(null), [])

  return useMemo(() => ({
    state, undo, dismissUndo, applyUndo, setViewMode, toggleProjectScope, clearProjectScope,
    togglePin, settle, snooze, toggleShelf, hideWorkspace, unhideWorkspace,
  }), [state, undo, dismissUndo, applyUndo, setViewMode, toggleProjectScope, clearProjectScope,
    togglePin, settle, snooze, toggleShelf, hideWorkspace, unhideWorkspace])
}
