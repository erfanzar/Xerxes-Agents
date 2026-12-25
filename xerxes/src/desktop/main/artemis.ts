// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../../core/parse.js'
import { SHORTCUTS, type ActivityFilter, type ActivityStatus, type ActivityView, type ShortcutState } from '../artemis.js'
import { contextSessions } from './contextNavigation.js'

export interface ActivityEndpoint { readonly scope: string; readonly label: string; read(): Promise<unknown> }
export interface ActivityTask {
  readonly scope: string; readonly id: string; readonly cwd: string
  readonly title: string; readonly label: string; readonly status: ActivityStatus
}
interface Activity { readonly counts: ActivityView['counts']; readonly tasks: ActivityTask[] }

const statusPriority = { waiting: 0, failed: 1, working: 2 }
const pending = (v: unknown) => typeof v === 'number' && Number.isSafeInteger(v) && v > 0
const clean = (s: string) => s.replace(/[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]/gu, ' ').trim().slice(0, 100)

async function bounded<T>(read: () => Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    return await Promise.race([read(), new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error('Task status timed out')), 2500); timer.unref?.()
    })])
  } finally { clearTimeout(timer) }
}

/** Only live summaries, one per connected endpoint. A missed read never becomes an all-clear. */
export async function collectActivity(endpoints: readonly ActivityEndpoint[], supervisor: () => Promise<unknown>): Promise<Activity> {
  const counts = { working: 0, waiting: 0, failed: 0, unavailable: 0 }
  const unique = new Map<string, ActivityEndpoint>()
  for (const e of endpoints) if (!unique.has(e.scope)) unique.set(e.scope, e)
  const reads = [...unique.values()].map(async e => {
    const rows = await bounded(() => e.read())
    if (!Array.isArray(rows)) throw new Error('Invalid session list')
    const byId = new Map(rows.filter(isRecord).map(row => [row.id ?? row.session_id, row]))
    const tasks: ActivityTask[] = []
    for (const row of contextSessions([], rows)) {
      const raw = byId.get(row.id)
      if (!raw) continue
      const needsOwner = pending(raw.pending_interaction_count) || raw.status === 'waiting' || raw.status === 'blocked' || raw.goal_phase === 'blocked' || (isRecord(raw.goal) && raw.goal.phase === 'blocked')
      const failed = raw.status === 'error' || raw.last_stop_reason === 'provider_failed' || raw.last_stop_reason === 'turn_failed'
      const status = needsOwner ? 'waiting' : row.status === 'working' || raw.status === 'starting' ? 'working' : failed ? 'failed' : row.status
      if (status !== 'waiting' && status !== 'working' && status !== 'failed') continue
      tasks.push({ scope: e.scope, id: row.id, cwd: row.cwd, label: clean(e.label), title: clean(row.title), status })
    }
    if (rows.length > 200) counts.unavailable++ // contextSessions bounds untrusted input
    return tasks
  })
  reads.push(bounded(supervisor).then(s => {
    if (!isRecord(s) || typeof s.working !== 'boolean' || typeof s.pending_count !== 'number') throw new Error('Superagent status unavailable')
    const status = pending(s.pending_count) ? 'waiting' : s.working ? 'working' : null
    return status ? [{ scope: 'superagent', id: '', cwd: '', label: 'Local', title: 'Superagent', status }] : []
  }))
  const tasks: ActivityTask[] = []
  for (const result of await Promise.allSettled(reads)) {
    if (result.status === 'rejected') counts.unavailable++
    else for (const task of result.value) { counts[task.status]++; tasks.push(task) }
  }
  tasks.sort((a, b) => statusPriority[a.status] - statusPriority[b.status])
  return { counts, tasks }
}

/** Numbering belongs to a single panel or voice call. Never accept a path or session id from the panel. */
export function createTaskList(read: () => Promise<Activity>) {
  let shown: ActivityTask[] = [], revision = 0, until = 0
  return {
    async list(filter: ActivityFilter): Promise<ActivityView> {
      const next = ++revision
      const { counts, tasks } = await read()
      if (next !== revision) throw new Error('Refresh the task list')
      shown = tasks.filter(t => filter === 'all' || t.status === filter).slice(0, 99)
      until = Date.now() + 60_000
      return { counts, rows: shown.map(({ title, label, status }) => ({ title, label, status })), filter }
    },
    async select(index: number) {
      const target = shown[index], current = revision
      if (!target || Date.now() >= until) return null
      const { tasks } = await read()
      if (current !== revision || Date.now() >= until) return null
      return tasks.find(t => t.id === target.id && t.scope === target.scope && t.cwd === target.cwd && t.status === target.status) ?? null
    },
    clear() { ++revision; shown = []; until = 0 },
  }
}

export function activityMessage({ counts: c, rows, filter }: ActivityView): string {
  const stats = filter === 'waiting' ? `${c.waiting} need your attention` : filter === 'failed' ? `${c.failed} failed` : filter === 'working' ? `${c.working} working` : `${c.working} working, ${c.waiting} need you, ${c.failed} failed`
  return `${stats}.${c.unavailable ? ' Some tasks are unavailable.' : ''}${rows.length ? ' Say “open the first one” to see the first task.' : ''}`
}

interface ShortcutPort { register(key: string, callback: () => void): boolean; unregister(key: string): void }
export function installShortcut(port: ShortcutPort, toggle: () => void, save: (key: string) => void) {
  let state: ShortcutState = { active: 'off' }
  const change = (key: unknown, persist = true): ShortcutState => {
    const old = state.active
    if (typeof key !== 'string' || !SHORTCUTS.some(k => k === key)) return state = { active: old, error: 'Choose a listed shortcut' }
    if (key === old && !state.error) return state
    const register = key !== old && key !== 'off'
    let bound = false
    try {
      if (register) {
        bound = port.register(key, toggle)
        if (!bound) return state = { active: old, error: 'Shortcut unavailable. Choose another or use File → Ask Artemis' }
      }
      if (persist) save(key)
    } catch {
      if (bound) port.unregister(key)
      return state = { active: old, error: 'Could not set the shortcut. Check Desktop settings' }
    }
    if (old !== 'off' && key !== old) port.unregister(old)
    return state = { active: key }
  }
  return { change, state: () => state, dispose() { if (state.active !== 'off') port.unregister(state.active); state = { active: 'off' } } }
}
