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
  readonly updatedAt: number
}
export type ThreadMetaMap = Readonly<Record<string, ThreadMetaEntry>>
/** VS Code's task switcher: one list, or running tasks first. */
export type SidebarViewMode = 'inbox' | 'folders'
/** How the desktop chat list is divided. */
export type ChatGrouping = 'date' | 'folder' | 'status'
export const CHAT_GROUPINGS: ReadonlyArray<{ readonly value: ChatGrouping; readonly label: string }> = [
  { value: 'date', label: 'Date' }, { value: 'folder', label: 'Folder' }, { value: 'status', label: 'Status' },
]

export const PROJECT_MONOGRAM_COLORS = [
  'blue', 'indigo', 'violet', 'purple', 'pink', 'rose', 'orange', 'amber', 'emerald', 'teal', 'cyan', 'sky',
] as const
export type ProjectMonogramColor = typeof PROJECT_MONOGRAM_COLORS[number]

export interface ThreadInboxState {
  readonly viewMode: SidebarViewMode
  readonly groupBy: ChatGrouping
  readonly projectScope: readonly string[]
  readonly hiddenWorkspaces: readonly string[]
  readonly pinnedIds: readonly string[]
  /** Chats the user put away. Only the user archives one; a new message brings it back. */
  readonly archivedIds: readonly string[]
  /** Chats that finished while another one was open, until they are opened. */
  readonly unreadIds: readonly string[]
}

export interface InboxUndoEntry {
  readonly threadId: string
  readonly title: string
  readonly verb: 'Archived' | 'Restored' | 'Pinned' | 'Unpinned' | 'Removed'
  readonly previous: ThreadInboxState
}

const DEFAULT_INBOX_STATE: ThreadInboxState = {
  viewMode: 'folders', groupBy: 'date', projectScope: [], hiddenWorkspaces: [], pinnedIds: [], archivedIds: [], unreadIds: [],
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
  return {
    viewMode: r.viewMode === 'inbox' ? 'inbox' : 'folders',
    groupBy: r.groupBy === 'folder' || r.groupBy === 'status' ? r.groupBy : 'date',
    projectScope: uniqueStrings(r.projectScope, 200),
    hiddenWorkspaces: uniqueStrings(Array.isArray(r.hiddenWorkspaces) ? r.hiddenWorkspaces.map(i => (typeof i === 'string' ? normalizeWorkspacePath(i) : '')) : [], 200),
    pinnedIds: uniqueStrings(r.pinnedIds, 200),
    archivedIds: uniqueStrings(r.archivedIds, 2000),
    unreadIds: uniqueStrings(r.unreadIds, 200),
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
  const current = getState(), updated = updater(current)
  if (updated === current) return current
  const next = parseThreadInboxState(updated)
  cachedState = next; saveThreadInboxState(next); emit()
  return next
}
export function setSidebarViewMode(viewMode: SidebarViewMode): void { setThreadInboxState(c => ({ ...c, viewMode })) }
export function setChatGrouping(groupBy: ChatGrouping): void { setThreadInboxState(c => ({ ...c, groupBy })) }
export function subscribeThreadInbox(listener: () => void): () => void { listeners.add(listener); return () => { listeners.delete(listener) } }

let cachedMeta: ThreadMetaMap | null = null
const metaListeners = new Set<() => void>()
const getThreadMeta = (): ThreadMetaMap => (cachedMeta ??= loadThreadMetaMap())
const emitMeta = (): void => { for (const fn of metaListeners) fn() }

export function resetThreadInboxCacheForTests(): void { cachedState = null; cachedMeta = null }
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

export function togglePinInState(state: ThreadInboxState, id: string): ThreadInboxState {
  if (state.pinnedIds.includes(id)) return { ...state, pinnedIds: withoutId(state.pinnedIds, id) }
  return { ...state, pinnedIds: [id, ...state.pinnedIds], archivedIds: withoutId(state.archivedIds, id) }
}

export function setArchivedInState(state: ThreadInboxState, id: string, archived: boolean): ThreadInboxState {
  if (!archived) return { ...state, archivedIds: withoutId(state.archivedIds, id) }
  return { ...state, pinnedIds: withoutId(state.pinnedIds, id), unreadIds: withoutId(state.unreadIds, id), archivedIds: [id, ...withoutId(state.archivedIds, id)] }
}

interface ChatRowLike { readonly id: string; readonly status?: string; readonly offline?: boolean; readonly current?: boolean; readonly activeAt?: number }

/** Working on a reply, or stopped to ask something. A chat on an unreachable machine counts as neither. */
export const isChatBusy = (row: ChatRowLike): boolean => !row.offline && (row.status === 'working' || row.status === 'running' || row.status === 'waiting')

/**
 * Keep the marks true as chats run: one that finishes out of sight is unread until it is opened, and an
 * archived one that starts again comes back. `busyBefore` is the set of chats that were busy last time.
 * `onScreen` is false for a window or view nobody can see: its open chat has not been read.
 */
export function followChats(state: ThreadInboxState, rows: readonly ChatRowLike[], busyBefore: ReadonlySet<string>, onScreen: boolean): ThreadInboxState {
  const unread = new Set(state.unreadIds), archived = new Set(state.archivedIds)
  for (const row of rows) {
    if ((row.current && onScreen) || isChatBusy(row)) unread.delete(row.id)
    else if (busyBefore.has(row.id) && !row.offline) unread.add(row.id)
    if (isChatBusy(row)) archived.delete(row.id)
  }
  if (unread.size === state.unreadIds.length && archived.size === state.archivedIds.length && state.unreadIds.every(id => unread.has(id))) return state
  return { ...state, unreadIds: [...unread], archivedIds: state.archivedIds.filter(id => archived.has(id)) }
}

/** A deleted chat leaves no pin or mark behind. */
export function forgetChatInState(state: ThreadInboxState, id: string): ThreadInboxState {
  if (![state.pinnedIds, state.archivedIds, state.unreadIds].some(list => list.includes(id))) return state
  return { ...state, pinnedIds: withoutId(state.pinnedIds, id), archivedIds: withoutId(state.archivedIds, id), unreadIds: withoutId(state.unreadIds, id) }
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

export interface ChatPartition<T> { readonly pinned: readonly T[]; readonly recent: readonly T[]; readonly archived: readonly T[] }

/** A chat leaves the list only when it is archived. Finishing, failing or sitting idle never moves it. */
export function partitionChats<T extends ChatRowLike>(rows: readonly T[], state: Pick<ThreadInboxState, 'pinnedIds' | 'archivedIds'>): ChatPartition<T> {
  const pinOrder = new Map<string, number>(state.pinnedIds.map((id, i) => [id, i])), away = new Set(state.archivedIds)
  const pinned: T[] = [], recent: T[] = [], archived: T[] = []
  for (const row of rows) (pinOrder.has(row.id) ? pinned : away.has(row.id) && !isChatBusy(row) ? archived : recent).push(row)
  pinned.sort((a, b) => (pinOrder.get(a.id) ?? 0) - (pinOrder.get(b.id) ?? 0))
  // A chat that is open or running but has no saved time yet belongs at the top, any other one without a time at the end.
  const at = (row: T): number => row.activeAt ?? (row.current || isChatBusy(row) ? Number.POSITIVE_INFINITY : 0)
  const latest = (list: T[]): T[] => list.map((row, i) => ({ row, i, t: at(row) })).sort((a, b) => (a.t === b.t ? a.i - b.i : b.t - a.t)).map(e => e.row)
  return { pinned, recent: latest(recent), archived: latest(archived) }
}

export interface ChatGroup<T> { readonly key: string; readonly label: string; readonly rows: readonly T[] }

export function groupChats<T extends ChatRowLike>(rows: readonly T[], by: 'date' | 'status', now: number = Date.now()): ReadonlyArray<ChatGroup<T>> {
  const midnight = new Date(now); midnight.setHours(0, 0, 0, 0)
  // Counted on the calendar, so a day with a clock change still starts at midnight.
  const daysAgo = (days: number): number => { const d = new Date(midnight); d.setDate(d.getDate() - days); return d.getTime() }
  const today = daysAgo(0), yesterday = daysAgo(1), week = daysAgo(7)
  const groups: ReadonlyArray<readonly [string, string, (row: T) => boolean]> = by === 'status'
    ? [
        ['needs', 'Needs you', r => !r.offline && (r.status === 'waiting' || r.status === 'failed' || r.status === 'error')],
        ['working', 'Working', isChatBusy], ['idle', 'Finished', () => true],
      ]
    : [
        ['today', 'Today', r => (r.activeAt === undefined ? Boolean(r.current) || isChatBusy(r) : r.activeAt >= today)],
        ['yesterday', 'Yesterday', r => (r.activeAt ?? 0) >= yesterday], ['week', 'Previous 7 days', r => (r.activeAt ?? 0) >= week], ['older', 'Older', () => true],
      ]
  const out = groups.map(([key, label]) => ({ key, label, rows: [] as T[] }))
  for (const row of rows) out[groups.findIndex(([, , takes]) => takes(row))]!.rows.push(row)
  return out.filter(g => g.rows.length > 0)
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
  readonly setGrouping: (groupBy: ChatGrouping) => void
  readonly toggleProjectScope: (cwd: string) => void
  readonly clearProjectScope: () => void
  readonly togglePin: (id: string, title: string) => void
  readonly archive: (id: string, title: string, archived: boolean) => void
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

  const toggleProjectScope = useCallback((cwd: string) => setThreadInboxState(c => ({
    ...c, projectScope: c.projectScope.includes(cwd) ? withoutId(c.projectScope, cwd) : [...c.projectScope, cwd],
  })), [])
  const clearProjectScope = useCallback(() => setThreadInboxState(c => ({ ...c, projectScope: [] })), [])
  const togglePin = useCallback((id: string, title: string) => {
    const previous = getState()
    setThreadInboxState(c => togglePinInState(c, id))
    setUndo({ threadId: id, title: title || 'Chat', verb: previous.pinnedIds.includes(id) ? 'Unpinned' : 'Pinned', previous })
  }, [])
  const archive = useCallback((id: string, title: string, archived: boolean) => {
    const previous = getState()
    setThreadInboxState(c => setArchivedInState(c, id, archived))
    setUndo({ threadId: id, title: title || 'Chat', verb: archived ? 'Archived' : 'Restored', previous })
  }, [])
  const hideWorkspace = useCallback((cwd: string, label: string) => {
    const previous = getState()
    setThreadInboxState(c => hideWorkspaceInState(c, cwd))
    setUndo({ threadId: cwd, title: label || cwd, verb: 'Removed', previous })
  }, [])
  const unhideWorkspace = useCallback((cwd: string) => setThreadInboxState(c => unhideWorkspaceInState(c, cwd)), [])
  const applyUndo = useCallback(() => setUndo(c => { if (c) setThreadInboxState(() => c.previous); return null }), [])
  const dismissUndo = useCallback(() => setUndo(null), [])

  return useMemo(() => ({
    state, undo, dismissUndo, applyUndo, setGrouping: setChatGrouping, toggleProjectScope, clearProjectScope,
    togglePin, archive, hideWorkspace, unhideWorkspace,
  }), [state, undo, dismissUndo, applyUndo, toggleProjectScope, clearProjectScope,
    togglePin, archive, hideWorkspace, unhideWorkspace])
}
