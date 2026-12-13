// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { appendFile, mkdir, readFile, stat } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { parseJsonlEventLog, truncateTornTail } from '../core/jsonlEventLog.js'
import type { JsonObject } from '../types/toolCalls.js'
import { isMissing, isRecord, StatCache, statSig, withKeyLock } from './shared.js'

const governedMemoryWrites = new Map<string, Promise<void>>()
const eventCache = new StatCache<readonly GovernedMemoryEvent[]>(256)

export type ReviewStatus = 'pending' | 'approved' | 'rejected'
export type SensitivityLevel = 'public' | 'internal' | 'confidential' | 'restricted'
export interface MemoryRecord {
  readonly id: string; readonly content: string; readonly source: string; readonly agentId: string
  readonly turnId?: string; readonly createdAt: number; readonly reviewStatus: ReviewStatus; readonly sensitivity: SensitivityLevel
  readonly expiresAt?: number; readonly correctionOf?: string; readonly correctionReason?: string; readonly payload?: JsonObject
}
export interface GovernedMemoryState { readonly records: ReadonlyMap<string, MemoryRecord> }
export interface MemoryHistoryRecord extends MemoryRecord {
  readonly everApproved: boolean; readonly reviewedAt?: number; readonly reviewReason?: string
  readonly expiredAt?: number; readonly expiredReason?: string; readonly expiredPayload?: JsonObject
}
export interface GovernedMemoryHistory { readonly records: ReadonlyMap<string, MemoryHistoryRecord> }
export interface GovernedMemoryOptions { readonly directory: string; readonly now?: () => number }
export interface RecordMemoryOptions {
  id: string; content: string; source: string; agentId: string; turnId?: string; sensitivity?: SensitivityLevel
  expiresAt?: number; readonly correctionOf?: string; readonly correctionReason?: string; readonly payload?: JsonObject
}

type GovernedMemoryEvent =
  | { readonly type: 'recorded'; readonly record: MemoryRecord }
  | { readonly type: 'reviewed'; readonly id: string; readonly status: ReviewStatus; readonly reviewedAt: number; readonly reason?: string }
  | { readonly type: 'classified'; readonly id: string; readonly sensitivity: SensitivityLevel; readonly classifiedAt: number }
  | { readonly type: 'payload_updated'; readonly id: string; readonly patch: JsonObject }
  | { readonly type: 'expired'; readonly id: string; readonly expiredAt: number; readonly reason?: string; readonly payload?: JsonObject }

export class GovernedMemoryStore {
  readonly logPath: string
  readonly now: () => number

  constructor(options: GovernedMemoryOptions) {
    this.logPath = join(options.directory, 'governed-memory.jsonl')
    this.now = options.now ?? (() => Date.now())
  }

  async load(): Promise<GovernedMemoryState> {
    const records = new Map<string, MemoryRecord>()
    for (const e of await this.readEvents()) {
      if (e.type === 'recorded') records.set(e.record.id, e.record)
      else if (e.type === 'expired') records.delete(e.id)
      else {
        const cur = records.get(e.id)
        if (!cur) continue
        records.set(e.id, e.type === 'reviewed' ? { ...cur, reviewStatus: e.status }
          : e.type === 'classified' ? { ...cur, sensitivity: e.sensitivity }
          : { ...cur, payload: { ...cur.payload, ...e.patch } })
      }
    }
    return { records }
  }

  async loadHistory(): Promise<GovernedMemoryHistory> {
    const records = new Map<string, MemoryHistoryRecord>()
    for (const e of await this.readEvents()) {
      if (e.type === 'recorded') {
        const prev = records.get(e.record.id)
        records.set(e.record.id, { ...prev, ...e.record, everApproved: prev?.everApproved === true || e.record.reviewStatus === 'approved' })
        continue
      }
      const cur = records.get(e.id)
      if (!cur) continue
      if (e.type === 'reviewed') {
        const { reviewReason: _r, ...rec } = cur
        records.set(e.id, { ...rec, reviewStatus: e.status, reviewedAt: e.reviewedAt, everApproved: cur.everApproved || e.status === 'approved', ...(e.reason === undefined ? {} : { reviewReason: e.reason }) })
      } else if (e.type === 'classified') records.set(e.id, { ...cur, sensitivity: e.sensitivity })
      else if (e.type === 'payload_updated') records.set(e.id, { ...cur, payload: { ...cur.payload, ...e.patch } })
      else {
        const { expiredReason: _r, expiredPayload: _p, ...rec } = cur
        records.set(e.id, { ...rec, expiredAt: e.expiredAt, ...(e.reason === undefined ? {} : { expiredReason: e.reason }), ...(e.payload === undefined ? {} : { expiredPayload: e.payload }) })
      }
    }
    return { records }
  }

  async record(options: RecordMemoryOptions): Promise<MemoryRecord> {
    return this.serialized(async () => {
      await this.appendUnlocked({ type: 'recorded', record: buildRecord(options, this.now()) })
      const persisted = (await this.load()).records.get(options.id)
      if (!persisted) throw new Error('memory record creation failed')
      return persisted
    })
  }

  review(id: string, status: ReviewStatus, reason?: string): Promise<void> {
    return this.serialized(() => this.appendUnlocked({ type: 'reviewed', id, status, reviewedAt: this.now(), ...(reason === undefined ? {} : { reason }) }))
  }
  updatePayload(id: string, patch: JsonObject): Promise<void> {
    return this.serialized(() => this.appendUnlocked({ type: 'payload_updated', id, patch }))
  }
  classify(id: string, sensitivity: SensitivityLevel): Promise<void> {
    return this.serialized(() => this.appendUnlocked({ type: 'classified', id, sensitivity, classifiedAt: this.now() }))
  }
  expire(id: string, reason?: string, provenance?: { readonly at: number; readonly payload: JsonObject }): Promise<void> {
    return this.serialized(() => this.appendUnlocked({
      type: 'expired', id, expiredAt: provenance?.at ?? this.now(),
      ...(reason === undefined ? {} : { reason }), ...(provenance === undefined ? {} : { payload: provenance.payload }),
    }))
  }

  async correct(o: { readonly originalId: string; readonly newId: string; readonly content: string; readonly reason: string; readonly payload?: JsonObject }): Promise<MemoryRecord> {
    if (o.newId === o.originalId) throw new Error('corrected memory record must use a distinct id')
    return this.serialized(async () => {
      if ((await this.loadHistory()).records.has(o.newId)) throw new Error('corrected memory record id already exists')
      const orig = (await this.load()).records.get(o.originalId)
      if (!orig) throw new Error('original memory record not found')
      const payload = o.payload ?? orig.payload
      await this.appendUnlocked({
        type: 'recorded',
        record: buildRecord({
          id: o.newId, content: o.content, source: orig.source, agentId: orig.agentId, sensitivity: orig.sensitivity,
          correctionOf: o.originalId, correctionReason: o.reason,
          ...(orig.turnId === undefined ? {} : { turnId: orig.turnId }), ...(orig.expiresAt === undefined ? {} : { expiresAt: orig.expiresAt }),
          ...(payload === undefined ? {} : { payload }),
        }, this.now()),
      })
      const persisted = (await this.load()).records.get(o.newId)
      if (!persisted) throw new Error('memory record creation failed')
      return persisted
    })
  }

  private serialized<T>(op: () => Promise<T>): Promise<T> { return withKeyLock(governedMemoryWrites, resolve(this.logPath), op) }

  private async appendUnlocked(event: GovernedMemoryEvent): Promise<void> {
    await mkdir(dirname(this.logPath), { recursive: true })
    await truncateTornTail(this.logPath)
    await appendFile(this.logPath, `${JSON.stringify({ ...event, loggedAt: this.now() })}\n`, 'utf8')
    eventCache.delete(resolve(this.logPath))
  }

  private async readEvents(): Promise<readonly GovernedMemoryEvent[]> {
    const key = resolve(this.logPath)
    let sig
    try { sig = statSig(await stat(this.logPath)) } catch (e) { if (isMissing(e)) return []; throw e }
    const cached = eventCache.get(key, sig)
    if (cached !== undefined) return cached
    let text = ''
    try { text = await readFile(this.logPath, 'utf8') } catch (e) { if (!isMissing(e)) throw e }
    const { events } = parseJsonlEventLog(text, { label: 'governed memory event log', isValid: isEvent })
    eventCache.set(key, sig, events)
    return events
  }
}

function buildRecord(o: RecordMemoryOptions, now: number): MemoryRecord {
  return {
    id: o.id, content: o.content, source: o.source, agentId: o.agentId, createdAt: now, reviewStatus: 'pending', sensitivity: o.sensitivity ?? 'internal',
    ...(o.turnId === undefined ? {} : { turnId: o.turnId }), ...(o.expiresAt === undefined ? {} : { expiresAt: o.expiresAt }),
    ...(o.correctionOf === undefined ? {} : { correctionOf: o.correctionOf }), ...(o.correctionReason === undefined ? {} : { correctionReason: o.correctionReason }),
    ...(o.payload === undefined ? {} : { payload: o.payload }),
  }
}
function isEvent(v: unknown): v is GovernedMemoryEvent {
  if (!isRecord(v) || typeof v.type !== 'string') return false
  if (v.type === 'recorded') return isRecord(v.record) && typeof v.record.id === 'string'
  if (v.type === 'payload_updated') return typeof v.id === 'string' && isRecord(v.patch)
  return (v.type === 'reviewed' || v.type === 'classified' || v.type === 'expired') && typeof v.id === 'string'
}
