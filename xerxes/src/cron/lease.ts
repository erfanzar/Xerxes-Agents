// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { mkdirSync, statSync, unlinkSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { isAlreadyExistsError, isMissingFileError, readJsonSync } from '../core/atomicFs.js'
import { isRecord, stringValue } from '../core/parse.js'
import { processCommand, processIsAlive } from '../core/processLiveness.js'

export interface CronLeaseRecord { readonly acquiredAt: string; readonly command: string; readonly ownerKey: string; readonly pid: number }
export type CronLeaseHolderState = 'owned' | 'refused' | 'stale'
export type CronLeaseState = 'acquired' | 'owned' | 'refused'
export interface CronLeaseOutcome { readonly held: boolean; readonly holder: CronLeaseRecord | undefined; readonly state: CronLeaseState }
export interface CronLeaseClaim { readonly commandOf: (pid: number) => string; readonly isAlive: (pid: number) => boolean; readonly ownerKey: string; readonly pid: number }
export interface CronLeaseOptions { readonly commandOf?: (pid: number) => string; readonly isAlive?: (pid: number) => boolean; readonly ownerKey: string; readonly pid?: number }

const LEASE_FILE_MODE = 0o600
const UNREADABLE_LEASE_GRACE_MS = 2_000
const toClaim = (o: CronLeaseOptions): CronLeaseClaim => ({ commandOf: o.commandOf ?? processCommand, isAlive: o.isAlive ?? processIsAlive, ownerKey: o.ownerKey, pid: o.pid ?? process.pid })

/** Take an exclusive cron lease (`wx`), recovering a stale lease at most once. */
export function acquireCronLease(path: string, options: CronLeaseOptions): CronLeaseOutcome {
  const claim = toClaim(options)
  const created = createLeaseFile(path, claim)
  if (created) return { held: true, holder: created, state: 'acquired' }
  const holder = readCronLease(path)
  if (holder) {
    const state = classifyCronLeaseHolder(holder, claim)
    if (state !== 'stale') return { held: state === 'owned', holder, state }
  } else {
    try { if (Date.now() - statSync(path).mtimeMs < UNREADABLE_LEASE_GRACE_MS) return { held: false, holder: undefined, state: 'refused' } } catch {}
  }
  const current = readCronLease(path)
  const unchanged = holder ? current !== undefined && current.pid === holder.pid && current.ownerKey === holder.ownerKey && current.acquiredAt === holder.acquiredAt : current === undefined
  if (!unchanged) return { held: false, holder: current, state: 'refused' }
  try { unlinkSync(path) } catch (error) { if (!isMissingFileError(error)) throw error }
  const recovered = createLeaseFile(path, claim)
  return recovered ? { held: true, holder: recovered, state: 'acquired' } : { held: false, holder: readCronLease(path), state: 'refused' }
}

/** Classify a lease we did not create; unreadable live commands fail closed (`refused`). */
export function classifyCronLeaseHolder(holder: CronLeaseRecord, claim: CronLeaseClaim): CronLeaseHolderState {
  if (holder.pid === claim.pid && holder.ownerKey === claim.ownerKey) return 'owned'
  if (!claim.isAlive(holder.pid)) return 'stale'
  const observed = claim.commandOf(holder.pid)
  return !observed || !holder.command || observed === holder.command ? 'refused' : 'stale'
}

/** Release a lease this process holds. Another owner's lease is left alone. */
export function releaseCronLease(path: string, options: CronLeaseOptions): boolean {
  const claim = toClaim(options), holder = readCronLease(path)
  if (!holder || holder.pid !== claim.pid || holder.ownerKey !== claim.ownerKey) return false
  try { unlinkSync(path); return true } catch (error) { if (isMissingFileError(error)) return false; throw error }
}

/** Read the current lease record, or undefined when absent or unreadable. */
export function readCronLease(path: string): CronLeaseRecord | undefined {
  const p = readJsonSync(path)
  if (!isRecord(p) || typeof p.pid !== 'number' || !Number.isSafeInteger(p.pid) || p.pid <= 0 || typeof p.owner_key !== 'string' || !p.owner_key) return undefined
  return { acquiredAt: stringValue(p.acquired_at), command: stringValue(p.command), ownerKey: p.owner_key, pid: p.pid }
}

function createLeaseFile(path: string, claim: CronLeaseClaim): CronLeaseRecord | undefined {
  const record: CronLeaseRecord = { acquiredAt: new Date().toISOString(), command: claim.commandOf(claim.pid), ownerKey: claim.ownerKey, pid: claim.pid }
  mkdirSync(dirname(path), { recursive: true })
  try {
    writeFileSync(path, `${JSON.stringify({ acquired_at: record.acquiredAt, command: record.command, owner_key: record.ownerKey, pid: record.pid })}\n`, { encoding: 'utf8', flag: 'wx', mode: LEASE_FILE_MODE })
    return record
  } catch (error) { if (isAlreadyExistsError(error)) return undefined; throw error }
}
