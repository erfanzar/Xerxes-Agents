// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, createHmac, timingSafeEqual } from 'node:crypto'
import { chmod, link, lstat, readFile, rm, writeFile } from 'node:fs/promises'

import type { RevocationListener } from '../identityPort.js'
import type { HubActor } from '../protocol.js'
import type { HubIdentityStore, UserRow } from './store.js'

/** Shared plumbing for Hub identity: errors, limits, hashing, rate limiting, secret files. */

export type HubIdentityErrorCode =
  | 'invalid_request' | 'unauthorized' | 'forbidden' | 'not_found' | 'conflict'
  | 'rate_limited' | 'unavailable' | 'step_up_required' | 'pending_confirmation' | 'internal'

const HTTP_STATUS: Readonly<Record<HubIdentityErrorCode, number>> = {
  invalid_request: 400, unauthorized: 401, forbidden: 403, step_up_required: 403,
  pending_confirmation: 403, not_found: 404, conflict: 409, rate_limited: 429, unavailable: 503, internal: 500,
}

export class HubIdentityError extends Error {
  readonly code: HubIdentityErrorCode
  constructor(code: HubIdentityErrorCode, message: string, options?: { readonly cause?: unknown }) {
    super(message, options)
    this.name = 'HubIdentityError'
    this.code = code
  }
  get status(): number { return HTTP_STATUS[this.code] }
}

export interface Clock { now(): number }
export type RandomSource = (bytes: number) => Uint8Array
export interface HubIdentityLimits {
  readonly sessionTtlMs: number; readonly inactivityMs: number; readonly absoluteMs: number
  readonly pairingTtlMs: number; readonly confirmTtlMs: number; readonly refreshGraceMs: number
  readonly inviteMaxTtlMs: number; readonly challengeTtlMs: number; readonly pushDedupeMs: number
}

const DAY = 86_400_000
export const DEFAULT_LIMITS: HubIdentityLimits = Object.freeze({
  sessionTtlMs: 300_000, inactivityMs: 7 * DAY, absoluteMs: 30 * DAY, pairingTtlMs: 120_000,
  confirmTtlMs: 300_000, refreshGraceMs: 10_000, inviteMaxTtlMs: 7 * DAY, challengeTtlMs: 300_000, pushDedupeMs: 60_000,
})

/** Limits are configurable downward only; a larger value than the default is refused. */
export function resolveLimits(partial: Partial<HubIdentityLimits> = {}): HubIdentityLimits {
  const resolved: Record<string, number> = { ...DEFAULT_LIMITS }
  for (const [key, value] of Object.entries(partial)) {
    if (value === undefined) continue
    const ceiling = (DEFAULT_LIMITS as unknown as Record<string, number>)[key]
    if (ceiling === undefined) throw new RangeError(`unknown identity limit ${key}`)
    const min = key === 'refreshGraceMs' ? 0 : 1
    if (!Number.isFinite(value) || value < min || value > ceiling) throw new RangeError(`identity limit ${key} must be between ${min} and ${ceiling}`)
    resolved[key] = value
  }
  return resolved as unknown as HubIdentityLimits
}

export class RateLimiter {
  private readonly hits = new Map<string, number[]>()
  allow(key: string, limit: number, windowMs: number, now: number): boolean {
    const fresh = (this.hits.get(key) ?? []).filter(t => now - t < windowMs)
    if (fresh.length >= limit) { this.hits.set(key, fresh); return false }
    fresh.push(now)
    this.hits.set(key, fresh)
    if (this.hits.size > 10_000) {
      for (const [k, times] of this.hits) { const last = times.at(-1); if (last === undefined || now - last >= windowMs) this.hits.delete(k) }
    }
    return true
  }
}

export interface IssuedTokens {
  readonly refreshToken: string; readonly sessionToken: string; readonly sessionId: string
  readonly csrfToken: string; readonly sessionExpiresAt: number; readonly refreshMaxAgeSeconds: number
}
export interface GraceEntry {
  readonly tokens: IssuedTokens; readonly expiresAt: number; readonly raceUntil?: number
  readonly forkFamilyId?: string; replayed?: boolean
}
export interface RevocationState { readonly floor: number; readonly fired: Set<string>; dataVersion: number | undefined }
export interface ChallengeEntry { readonly purpose: 'register' | 'assert'; readonly sessionId: string; readonly userId: string; readonly expiresAt: number }
export interface VapidKeys { readonly publicKey: string; readonly privateKeyPem: string }
export type PushFetch = (
  url: string,
  init: { readonly method: 'POST'; readonly headers: Record<string, string>; readonly body: Uint8Array },
) => Promise<{ readonly status: number }>

export interface IdentityContext {
  readonly store: HubIdentityStore; readonly clock: Clock; readonly random: RandomSource
  readonly pepper: Buffer; readonly signerFingerprint: string; readonly publicOrigin: string | undefined
  readonly limits: HubIdentityLimits; readonly rate: RateLimiter; readonly listeners: Set<RevocationListener>
  readonly graceCache: Map<string, GraceEntry>; readonly revocationState: RevocationState
  readonly challenges: Map<string, ChallengeEntry>; readonly pushDedupe: Map<string, number>
  readonly fetch: PushFetch; readonly pushHosts: readonly string[]; readonly vapidSubject: string | undefined
  readonly vapid: VapidKeys; readonly extraOrigins: readonly string[]; readonly onListenerError: (error: unknown) => void
}

const isErrCode = (err: unknown, code: string): boolean => typeof err === 'object' && err !== null && 'code' in err && err.code === code

/** Load a 0600 secret file, or create it atomically (private temp file, then `link`). */
export async function loadOrCreateSecretFile(path: string, generate: () => string): Promise<string> {
  const read = async (): Promise<string | undefined> => {
    try {
      const info = await lstat(path)
      if (!info.isFile()) throw new Error(`${path} must be a regular file`)
      if ((info.mode & 0o077) !== 0) await chmod(path, 0o600)
      return await readFile(path, 'utf8')
    } catch (error) { if (isErrCode(error, 'ENOENT')) return undefined; throw error }
  }
  const existing = await read()
  if (existing !== undefined) return existing
  const tmp = `${path}.${crypto.randomUUID()}.tmp`
  try {
    await writeFile(tmp, generate(), { mode: 0o600, flag: 'wx' })
    try { await link(tmp, path) } catch (error) { if (!isErrCode(error, 'EEXIST')) throw error }
  } finally { await rm(tmp, { force: true }) }
  const created = await read()
  if (created === undefined) throw new Error(`could not create ${path}`)
  return created
}

export function normalizeOrigin(value: string): string | undefined {
  try {
    const url = new URL(value)
    return (url.protocol === 'https:' || url.protocol === 'http:') && url.origin === value ? url.origin : undefined
  } catch { return undefined }
}

const LOOPBACK_ORIGIN = /^http:\/\/(?:localhost|127\.0\.0\.1|\[::1\])(?::\d{1,5})?$/
export const isLoopbackOrigin = (origin: string): boolean => LOOPBACK_ORIGIN.test(origin)
export const base64url = (bytes: Uint8Array): string => Buffer.from(bytes).toString('base64url')
export const randomToken = (ctx: Pick<IdentityContext, 'random'>, bytes: number): string => base64url(ctx.random(bytes))
export const newId = (ctx: Pick<IdentityContext, 'random'>, prefix: string, bytes = 9): string => `${prefix}_${randomToken(ctx, bytes)}`
export const hashSecret = (ctx: Pick<IdentityContext, 'pepper'>, domain: string, value: string): string =>
  createHmac('sha256', ctx.pepper).update(domain).update('\0').update(value).digest('hex')
export const constantTimeEqual = (left: string, right: string): boolean =>
  timingSafeEqual(createHash('sha256').update(left).digest(), createHash('sha256').update(right).digest())
export const sha256Hex = (value: string | Uint8Array): string => createHash('sha256').update(value).digest('hex')

export function cleanText(value: unknown, fallback: string, max: number): string {
  if (typeof value !== 'string') return fallback
  // eslint-disable-next-line no-control-regex
  const cleaned = value.replace(/[\u0000-\u001f\u007f]/g, '').trim().slice(0, max)
  return cleaned.length > 0 ? cleaned : fallback
}

export function jsonResponse(status: number, body: unknown, cookies: readonly string[] = []): Response {
  const headers = new Headers({ 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' })
  for (const cookie of cookies) headers.append('set-cookie', cookie)
  return new Response(JSON.stringify(body), { status, headers })
}

export const actorFor = (user: Pick<UserRow, 'id' | 'display_name' | 'kind'>, deviceId?: string): HubActor => ({
  principal_kind: user.kind, principal_id: user.id, display_name: user.display_name, user_id: user.id,
  ...(deviceId === undefined ? {} : { device_id: deviceId }),
})

export const errorResponse = (error: HubIdentityError): Response =>
  jsonResponse(error.status, { error: { code: error.code, message: error.message } })
