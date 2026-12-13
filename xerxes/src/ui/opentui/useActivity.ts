// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useEffect, useState } from 'react'
import { isPlainObject, nonNegNum } from '../../client/wireSchema.js'
import { useOptionalGateway } from '../app/gatewayContext.js'

export interface ActivityRow {
  id: string; kind: 'shell' | 'watcher' | 'schedule' | 'task'; title: string; detail: string; state: string
  startedAt: number | null; endedAt: number | null; action: 'stop' | 'pause' | 'cancel' | null
  scope: 'session' | 'workspace'; revision?: string; nextRunAt?: string | null
  lastState?: string | null; lastEndedAt?: number | null; exitCode?: number | null
}
export interface ActivitySnapshot { rows: ActivityRow[]; omitted: number }
export const ACTIVITY_NOTICE_MS = 30_000
const KINDS = new Set(['shell', 'watcher', 'schedule', 'task']), SCOPES = new Set(['session', 'workspace'])
const ACTIONS = new Set<string | null>([null, 'stop', 'pause', 'cancel'])

export function parseActivity(value: unknown): ActivitySnapshot {
  if (!isPlainObject(value)) throw new Error('Invalid activity response')
  if (value.ok !== true || !Array.isArray(value.rows)) throw new Error(typeof value.error === 'string' ? value.error : 'Activity unavailable')
  const rows = value.rows.map((item: unknown): ActivityRow => {
    if (!isPlainObject(item) || typeof item.id !== 'string' || !item.id || !KINDS.has(String(item.kind)) || typeof item.title !== 'string' || typeof item.state !== 'string' || typeof item.detail !== 'string' || !SCOPES.has(String(item.scope)) || !ACTIONS.has(item.action as string | null)) throw new Error('Invalid activity row')
    if ((item.startedAt !== null && nonNegNum(item.startedAt) === undefined) || (item.endedAt !== null && nonNegNum(item.endedAt) === undefined)) throw new Error('Invalid activity timestamp')
    return item as unknown as ActivityRow
  })
  return { rows, omitted: nonNegNum(value.omitted) ?? 0 }
}
export const isActive = (row: ActivityRow) => row.state === 'running' || row.state === 'watching' || row.state === 'cancelling'
export const recentOutcomes = (rows: ActivityRow[], now: number) => rows.filter(r => { const ended = r.kind === 'schedule' ? r.lastEndedAt : r.endedAt; return typeof ended === 'number' && ended <= now && now - ended < ACTIVITY_NOTICE_MS })

export function useActivity(sessionId: string | null) {
  const gateway = useOptionalGateway()
  const [snapshot, setSnapshot] = useState<{ sessionId: string; value: ActivitySnapshot | null; error: string } | null>(null)
  const [revision, setRevision] = useState(0), [now, setNow] = useState(Date.now)
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 1000); timer.unref?.(); return () => clearInterval(timer) }, [])
  useEffect(() => {
    if (!gateway?.gw || !sessionId) return
    let active = true, pending = false, dirty = false, generation = 0
    const load = async () => {
      if (pending) { dirty = true; return }
      pending = true; const attempt = generation
      try { const value = parseActivity(await gateway.gw.request('background.activity', { session_id: sessionId })); if (active && attempt === generation) setSnapshot({ sessionId, value, error: '' }) }
      catch (e) { if (active && attempt === generation) setSnapshot({ sessionId, value: null, error: e instanceof Error ? e.message : String(e) }) }
      finally { pending = false; if (active && dirty) { dirty = false; void load() } }
    }
    const refresh = () => { void load() }
    const disconnected = () => { generation++; if (active) setSnapshot({ sessionId, value: null, error: 'Daemon disconnected' }) }
    const bindings = [['background_changed', refresh], ['session.info', refresh], ['close', disconnected], ['exit', disconnected]] as const
    for (const [ev, fn] of bindings) gateway.gw.on(ev, fn)
    void load()
    return () => { active = false; for (const [ev, fn] of bindings) gateway.gw.off(ev, fn) }
  }, [gateway, sessionId, revision])
  const connected = Boolean(gateway?.gw && sessionId), current = connected && snapshot?.sessionId === sessionId ? snapshot : null
  return { rows: current?.value?.rows ?? [], omitted: current?.value?.omitted ?? 0, error: current?.error ?? '', hasSnapshot: Boolean(current?.value), loading: connected && !current, revision, now, refresh: () => setRevision(n => n + 1), gateway }
}
