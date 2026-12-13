// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { appendFileSync, chmodSync, closeSync, fstatSync, mkdirSync, openSync, readSync } from 'node:fs'
import { dirname, join } from 'node:path'

import { isRecord } from '../core/parse.js'
import { xerxesHome } from '../daemon/paths.js'
import type { DataTrust, DisclosureRecord, OutboundPurpose, OutboundRequestSummary } from './boundaryTypes.js'

export const MAX_DISCLOSURE_READ_BYTES = 4 * 1024 * 1024
export const DEFAULT_DISCLOSURE_READ_LIMIT = 50
export const MAX_DISCLOSURE_READ_LIMIT = 1000
const MAX_REASON_CHARS = 500

const TRUSTS: ReadonlySet<string> = new Set<DataTrust>(['local', 'cloud'])
const PURPOSES: ReadonlySet<string> = new Set<OutboundPurpose>(['turn', 'subagent', 'advisor', 'title', 'compaction', 'helper'])
const DECISIONS: ReadonlySet<string> = new Set(['sent', 'approved', 'denied'])

export const defaultDisclosureLogPath = (environment: Record<string, string | undefined> = process.env): string =>
  join(xerxesHome(environment), 'boundary', 'disclosures.jsonl')

export interface DisclosureLogOptions { readonly path?: string; readonly now?: () => Date }

export class DisclosureLog {
  readonly path: string
  private readonly now: () => Date

  constructor(options: DisclosureLogOptions = {}) {
    this.path = options.path ?? defaultDisclosureLogPath()
    this.now = options.now ?? (() => new Date())
  }

  record(summary: OutboundRequestSummary, decision: DisclosureRecord['decision'], reason?: string): DisclosureRecord {
    const trimmed = reason?.trim()
    const record: DisclosureRecord = {
      at: this.now().toISOString(),
      ...(summary.sessionId === undefined ? {} : { sessionId: summary.sessionId }),
      ...(summary.agentId === undefined ? {} : { agentId: summary.agentId }),
      provider: summary.provider, model: summary.model, trust: summary.trust, purpose: summary.purpose,
      bytes: summary.bytes, digest: createHash('sha256').update(summary.text, 'utf8').digest('hex'), decision,
      ...(trimmed ? { reason: trimmed.slice(0, MAX_REASON_CHARS) } : {}),
    }
    mkdirSync(dirname(this.path), { recursive: true, mode: 0o700 })
    appendFileSync(this.path, `${JSON.stringify(record)}\n`, { encoding: 'utf8', mode: 0o600 })
    chmodSync(this.path, 0o600)
    return record
  }

  read(options: { readonly limit?: number; readonly sessionId?: string } = {}): DisclosureRecord[] {
    const limit = Math.min(Math.max(1, Math.trunc(options.limit ?? DEFAULT_DISCLOSURE_READ_LIMIT)), MAX_DISCLOSURE_READ_LIMIT)
    const tail = readTail(this.path, MAX_DISCLOSURE_READ_BYTES)
    if (!tail) return []
    const lines = tail.text.split('\n')
    if (tail.truncated) lines.shift()
    const records: DisclosureRecord[] = []
    for (let i = lines.length - 1; i >= 0 && records.length < limit; i -= 1) {
      const rec = parseRecord(lines[i] ?? '')
      if (rec && (options.sessionId === undefined || rec.sessionId === options.sessionId)) records.push(rec)
    }
    return records
  }
}

const clip = (value: string, limit: number): string => (value.length <= limit ? value : `${value.slice(0, limit - 1)}…`)

export function renderDisclosures(records: readonly DisclosureRecord[]): string {
  if (!records.length) return 'No outbound requests recorded.'
  const header = ['time', 'decision', 'trust', 'purpose', 'provider/model', 'bytes', 'digest', 'reason']
  const rows = records.map(r => [
    r.at.replace('T', ' ').replace(/\.\d+Z$/, 'Z'), r.decision, r.trust, r.purpose,
    clip(`${r.provider}/${r.model}`, 40), String(r.bytes), r.digest.slice(0, 12), clip(r.reason ?? '', 60),
  ])
  const widths = header.map((t, col) => Math.max(t.length, ...rows.map(r => r[col]?.length ?? 0)))
  const fmt = (row: readonly string[]) => row.map((cell, col) => cell.padEnd(widths[col] ?? 0)).join('  ').trimEnd()
  return [fmt(header), fmt(widths.map(w => '-'.repeat(w))), ...rows.map(fmt)].join('\n')
}

function readTail(path: string, maxBytes: number): { readonly text: string; readonly truncated: boolean } | undefined {
  let fd: number
  try { fd = openSync(path, 'r') } catch (error) {
    if (error instanceof Error && 'code' in error && error.code === 'ENOENT') return undefined
    throw error
  }
  try {
    const size = fstatSync(fd).size
    const len = Math.min(size, maxBytes)
    const buf = Buffer.alloc(len)
    let offset = 0
    while (offset < len) {
      const n = readSync(fd, buf, offset, len - offset, size - len + offset)
      if (n <= 0) break
      offset += n
    }
    return { text: buf.subarray(0, offset).toString('utf8'), truncated: size > len }
  } finally { closeSync(fd) }
}

function parseRecord(line: string): DisclosureRecord | undefined {
  if (!line.trim()) return undefined
  let value: unknown
  try { value = JSON.parse(line) } catch { return undefined }
  if (!isRecord(value)) return undefined
  if (typeof value.at !== 'string' || typeof value.provider !== 'string' || typeof value.model !== 'string'
    || typeof value.trust !== 'string' || !TRUSTS.has(value.trust)
    || typeof value.purpose !== 'string' || !PURPOSES.has(value.purpose)
    || typeof value.bytes !== 'number' || !Number.isSafeInteger(value.bytes) || value.bytes < 0
    || typeof value.digest !== 'string' || !/^[0-9a-f]{64}$/.test(value.digest)
    || typeof value.decision !== 'string' || !DECISIONS.has(value.decision)) return undefined
  return {
    at: value.at,
    ...(typeof value.sessionId === 'string' ? { sessionId: value.sessionId } : {}),
    ...(typeof value.agentId === 'string' ? { agentId: value.agentId } : {}),
    provider: value.provider, model: value.model, trust: value.trust as DataTrust, purpose: value.purpose as OutboundPurpose,
    bytes: value.bytes, digest: value.digest, decision: value.decision as DisclosureRecord['decision'],
    ...(typeof value.reason === 'string' ? { reason: value.reason } : {}),
  }
}
