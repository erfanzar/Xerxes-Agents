// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'

import { atomicWriteTextSync } from '../core/atomicFs.js'
import { isRecord } from '../core/parse.js'

export const ApprovalScope = Object.freeze({ ONCE: 'once', SESSION: 'session', ALWAYS: 'always' } as const)
export type ApprovalScope = (typeof ApprovalScope)[keyof typeof ApprovalScope]

export interface ApprovalRecordInput {
  readonly argsHash?: string
  readonly createdAt?: string
  readonly granted: boolean
  readonly scope: ApprovalScope
  readonly sessionId?: string
  readonly toolName: string
}

export interface ApprovalRecordData {
  readonly args_hash: string
  readonly created_at: string
  readonly granted: boolean
  readonly scope: ApprovalScope
  readonly session_id: string
  readonly tool_name: string
}

export class ApprovalRecord {
  readonly argsHash: string
  readonly createdAt: string
  readonly granted: boolean
  readonly scope: ApprovalScope
  readonly sessionId: string
  readonly toolName: string

  constructor(input: ApprovalRecordInput) {
    this.toolName = requiredText(input.toolName, 'toolName')
    this.scope = requireScope(input.scope)
    if (typeof input.granted !== 'boolean') throw new TypeError('granted must be a boolean')
    this.granted = input.granted
    this.sessionId = optionalText(input.sessionId)
    this.argsHash = optionalText(input.argsHash)
    this.createdAt = input.createdAt === undefined ? new Date().toISOString() : validIso(input.createdAt)
  }

  toRecord(): ApprovalRecordData {
    return {
      tool_name: this.toolName, scope: this.scope, granted: this.granted,
      session_id: this.sessionId, args_hash: this.argsHash, created_at: this.createdAt,
    }
  }

  toJSON(): ApprovalRecordData { return this.toRecord() }

  static fromRecord(value: unknown): ApprovalRecord {
    if (!isRecord(value)) throw new TypeError('approval record must be an object')
    const opt = (v: unknown, name: string): string | undefined => {
      if (v === undefined) return undefined
      if (typeof v !== 'string') throw new TypeError(`${name} must be a string`)
      return v
    }
    if (typeof value.tool_name !== 'string') throw new TypeError('tool_name must be a string')
    if (typeof value.granted !== 'boolean') throw new TypeError('granted must be a boolean')
    const sessionId = opt(value.session_id, 'session_id')
    const argsHash = opt(value.args_hash, 'args_hash')
    const createdAt = opt(value.created_at, 'created_at')
    return new ApprovalRecord({
      toolName: value.tool_name, scope: requireScope(value.scope), granted: value.granted,
      ...(sessionId === undefined ? {} : { sessionId }),
      ...(argsHash === undefined ? {} : { argsHash }),
      ...(createdAt === undefined ? {} : { createdAt }),
    })
  }
}

export interface ApprovalStoreOptions {
  readonly persistencePath?: string
  readonly now?: () => Date
}

export class ApprovalStore {
  readonly persistencePath: string | undefined
  private readonly now: () => Date
  private records: ApprovalRecord[]

  constructor(options: ApprovalStoreOptions = {}) {
    this.persistencePath = options.persistencePath?.trim() ? resolve(options.persistencePath) : undefined
    this.now = options.now ?? (() => new Date())
    this.records = this.load()
  }

  add(input: ApprovalRecord | ApprovalRecordInput): ApprovalRecord {
    const record = input instanceof ApprovalRecord
      ? input
      : new ApprovalRecord({ ...input, ...(input.createdAt === undefined ? { createdAt: this.timestamp() } : {}) })
    this.records.push(record)
    if (record.scope === ApprovalScope.ALWAYS) this.flush()
    return record
  }

  check(toolName: string, sessionId: string, argsHash = '', options: { readonly skipAlways?: boolean } = {}): boolean | undefined {
    const tool = requiredText(toolName, 'toolName')
    const session = optionalText(sessionId)
    const hash = optionalText(argsHash)
    for (let i = this.records.length - 1; i >= 0; i -= 1) {
      const r = this.records[i]
      if (!r || r.toolName !== tool) continue
      if (options.skipAlways === true && r.scope === ApprovalScope.ALWAYS) continue
      const scoped = r.argsHash === '' || r.argsHash === hash
      if (r.scope === ApprovalScope.ALWAYS && scoped) return r.granted
      if (r.scope === ApprovalScope.SESSION && r.sessionId === session && scoped) return r.granted
      if (r.scope === ApprovalScope.ONCE && r.sessionId === session && r.argsHash === hash) return r.granted
    }
    return undefined
  }

  list(): readonly ApprovalRecord[] {
    return this.records.map(r => new ApprovalRecord({
      toolName: r.toolName, scope: r.scope, granted: r.granted,
      sessionId: r.sessionId, argsHash: r.argsHash, createdAt: r.createdAt,
    }))
  }

  clearSession(sessionId: string): number {
    const session = optionalText(sessionId)
    const before = this.records.length
    this.records = this.records.filter(r => r.scope === ApprovalScope.ALWAYS || r.sessionId !== session)
    return before - this.records.length
  }

  private load(): ApprovalRecord[] {
    if (!this.persistencePath) return []
    try {
      const raw = JSON.parse(readFileSync(this.persistencePath, 'utf8')) as unknown
      return Array.isArray(raw) ? raw.map(item => ApprovalRecord.fromRecord(item)).filter(r => r.scope === ApprovalScope.ALWAYS) : []
    } catch { return [] }
  }

  private flush(): void {
    if (!this.persistencePath) return
    const seen = new Set<string>()
    const durable: ApprovalRecordData[] = []
    for (const r of [...this.load(), ...this.records.filter(rec => rec.scope === ApprovalScope.ALWAYS)]) {
      const data = r.toRecord()
      const key = stableJson(data)
      if (!seen.has(key)) { seen.add(key); durable.push(data) }
    }
    mkdirSync(dirname(this.persistencePath), { recursive: true, mode: 0o700 })
    atomicWriteTextSync(this.persistencePath, `${JSON.stringify(durable, null, 2)}\n`, { mode: 0o600 })
  }

  private timestamp(): string {
    const date = this.now()
    if (Number.isNaN(date.valueOf())) throw new RangeError('now must return a valid date')
    return date.toISOString()
  }
}

export const approvalArgumentsHash = (value: unknown): string =>
  createHash('sha256').update(stableJson(value), 'utf8').digest('hex')

function requiredText(value: string, name: string): string {
  if (typeof value !== 'string') throw new TypeError(`${name} must be a string`)
  const text = value.trim()
  if (!text || text.includes('\0')) throw new TypeError(`${name} must be a non-empty safe string`)
  return text
}

function optionalText(value: string | undefined): string {
  if (value === undefined) return ''
  if (typeof value !== 'string' || value.includes('\0')) throw new TypeError('approval record text must be a safe string')
  return value
}

function requireScope(value: unknown): ApprovalScope {
  if (value === ApprovalScope.ONCE || value === ApprovalScope.SESSION || value === ApprovalScope.ALWAYS) return value
  throw new TypeError('scope must be once, session, or always')
}

function validIso(value: string): string {
  if (typeof value !== 'string' || Number.isNaN(Date.parse(value))) throw new TypeError('createdAt must be an ISO timestamp')
  return value
}

function stableJson(value: unknown): string {
  if (value === null) return 'null'
  if (typeof value === 'string') return JSON.stringify(value)
  if (typeof value === 'boolean') return value ? 'true' : 'false'
  if (typeof value === 'number') return Number.isFinite(value) ? JSON.stringify(value) : JSON.stringify(String(value))
  if (typeof value === 'bigint') return JSON.stringify(value.toString())
  if (Array.isArray(value)) return `[${value.map(stableJson).join(',')}]`
  if (isRecord(value)) return `{${Object.keys(value).sort().map(k => `${JSON.stringify(k)}:${stableJson(value[k])}`).join(',')}}`
  return JSON.stringify(String(value))
}
