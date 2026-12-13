// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs'
import { dirname } from 'node:path'

export interface DaemonExitRecord {
  readonly at: string; readonly reason: 'restart' | 'shutdown' | 'crash'; readonly pid: number
  readonly build: string; readonly requested_by?: string; readonly sessions: number
  readonly unsaved_sessions: number; readonly detail?: string
}

const MAX_TEXT = 300, MAX_LOG_BYTES = 256 * 1024
const clean = (v: string | undefined): string | undefined => v?.replace(/[\r\n\t]+/g, ' ').trim().slice(0, MAX_TEXT) || undefined

export function recordDaemonExit(path: string, record: DaemonExitRecord): void {
  const requestedBy = clean(record.requested_by), detail = clean(record.detail)
  const line = JSON.stringify({
    at: record.at, reason: record.reason, pid: record.pid, build: record.build,
    ...(requestedBy ? { requested_by: requestedBy } : {}),
    sessions: record.sessions, unsaved_sessions: record.unsaved_sessions,
    ...(detail ? { detail } : {}),
  })
  try { mkdirSync(dirname(path), { recursive: true }); appendFileSync(path, `${line}\n`, { encoding: 'utf8', mode: 0o600 }) }
  catch (error) { console.error(`Could not record why the daemon stopped: ${error instanceof Error ? error.message : String(error)}`) }
}

export function lastDaemonExit(path: string): DaemonExitRecord | undefined {
  try {
    if (!existsSync(path)) return undefined
    const text = readFileSync(path, 'utf8')
    const lines = (text.length > MAX_LOG_BYTES ? text.slice(-MAX_LOG_BYTES) : text).split('\n').map(l => l.trim()).filter(Boolean)
    for (let i = lines.length - 1; i >= 0; i--) {
      try { const value = JSON.parse(lines[i]!) as unknown; if (isExitRecord(value)) return value } catch { /* torn last line */ }
    }
  } catch { /* unreadable */ }
  return undefined
}

export function describeDaemonExit(record: DaemonExitRecord): string {
  const verb = record.reason === 'restart' ? 'restarted' : record.reason === 'shutdown' ? 'was stopped' : 'crashed'
  const by = record.requested_by ? ` by ${record.requested_by}` : ''
  const lost = record.unsaved_sessions > 0 ? `; ${record.unsaved_sessions} chat${record.unsaved_sessions === 1 ? '' : 's'} without a finished turn could not be kept` : ''
  const detail = record.reason === 'crash' && record.detail ? ` (${record.detail})` : ''
  return `The Xerxes runtime ${verb} at ${record.at}${by}${detail}${lost}.`
}

function isExitRecord(v: unknown): v is DaemonExitRecord {
  if (!v || typeof v !== 'object') return false
  const r = v as Record<string, unknown>
  return typeof r.at === 'string' && (r.reason === 'restart' || r.reason === 'shutdown' || r.reason === 'crash')
    && typeof r.pid === 'number' && typeof r.build === 'string' && typeof r.sessions === 'number' && typeof r.unsaved_sessions === 'number'
}
