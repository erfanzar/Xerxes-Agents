// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isPlainObject } from '../../client/wireSchema.js'

export type RpcRecord = Record<string, unknown>

export function record(value: unknown): RpcRecord {
  if (!isPlainObject(value)) throw new Error('Invalid daemon response')
  return value
}

export const text = (value: unknown): string => (typeof value === 'string' ? value : '')

const DAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']

export function cronInEnglish(expression: string): string {
  const parts = expression.trim().split(/\s+/)
  if (parts.length !== 5) return expression
  const [minute, hour, dom, month, dow] = parts as [string, string, string, string, string]
  const h = Number(hour), m = Number(minute)
  if (dom === '*' && month === '*' && dow === '*') {
    const minutes = hour === '*' ? /^\*\/([1-9]\d?)$/.exec(minute)?.[1] : undefined, hours = /^\*\/([1-9]\d?)$/.exec(hour)?.[1]
    if (minutes) return minutes === '1' ? 'Every minute' : `Every ${minutes} minutes`
    if (minute === '0' && (hour === '*' || hours === '1')) return 'Every hour'
    if (minute === '0' && hours) return `Every ${hours} hours`
  }
  if (!Number.isInteger(h) || !Number.isInteger(m) || h < 0 || h > 23 || m < 0 || m > 59) return expression
  const time = `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}`
  if (dom === '*' && month === '*' && dow === '*') return `Every day at ${time}`
  if (dom === '*' && month === '*' && /^[0-6]$/.test(dow)) return `Every ${DAYS[Number(dow)]} at ${time}`
  if (dom === '*' && month === '*' && dow === '1-5') return `Weekdays at ${time}`
  if (month === '*' && dow === '*' && /^\d{1,2}$/.test(dom)) return `Day ${dom} of each month at ${time}`
  return expression
}

export function scheduleTime(value: string, timezone: string, locale?: string): string {
  const date = new Date(value)
  if (!Number.isFinite(date.getTime())) return 'Time unavailable'
  try { return `${date.toLocaleString(locale, { timeZone: timezone || 'UTC' })} · ${timezone || 'UTC'}` }
  catch { return `${date.toISOString()} (schedule timezone unavailable)` }
}

export function records(value: unknown): RpcRecord[] {
  if (!Array.isArray(value)) throw new Error('Invalid daemon list response')
  return value.map(record)
}

export async function desktopCall(
  bridge: { call(method: string, params?: RpcRecord): Promise<unknown> }, key: string, method: string, params: RpcRecord = {},
): Promise<RpcRecord> {
  const result = record(await bridge.call(method, { ...params, ...(key ? { session_key: key } : {}) }))
  if (result.ok === false || result.kind === 'error') throw new Error(text(result.error) || text(result.message) || `${method} failed`)
  return result
}

export interface Specialist { id: string; description: string; error: string }

export function specialistsOf(value: unknown): Specialist[] {
  return records(value).map(row => {
    if (!text(row.id) || typeof row.description !== 'string') throw new Error('Invalid specialist record')
    return { id: text(row.id), description: text(row.description), error: text(row.error) }
  })
}

const ACTIVE_BG = new Set(['running', 'watching', 'working', 'cancelling'])
export const activeBackgroundCount = (value: unknown): number => records(value).filter(r => ACTIVE_BG.has(text(r.state))).length

export function diffSections(diff: RpcRecord): { path: string; start: number; end: number; untracked: boolean }[] {
  const lines = records(diff.lines ?? [])
  const untracked = new Set(Array.isArray(diff.untracked) ? diff.untracked : [])
  const sections: { path: string; start: number; end: number; untracked: boolean }[] = []
  for (const [i, line] of lines.entries()) {
    if (line.kind !== 'file') continue
    const prev = sections.at(-1)
    if (prev) prev.end = i
    const path = text(line.text)
    sections.push({ path, start: i, end: lines.length, untracked: untracked.has(path) })
  }
  for (const path of untracked) {
    if (typeof path === 'string' && !sections.some(s => s.path === path)) sections.push({ path, start: lines.length, end: lines.length, untracked: true })
  }
  return sections
}

export const desktopError = (value: unknown): string =>
  (value instanceof Error ? value.message : String(value)).replace(/^Error invoking remote method '[^']+': (?:Error: )?/, '').replace(/^rpc -?\d+: /, '')
