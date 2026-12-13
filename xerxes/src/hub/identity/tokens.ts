// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { HubPrincipal, HubScope } from '../../security/principal.js'
import type { AuthenticatedContext, HubHttpRequestInfo } from '../identityPort.js'
import { auditAction } from './audit.js'
import { parseCookieHeader, REFRESH_COOKIE, SESSION_COOKIE, serializeHostCookie } from './cookies.js'
import { actorFor, constantTimeEqual, hashSecret, isLoopbackOrigin, newId, normalizeOrigin, randomToken, type IdentityContext, type IssuedTokens } from './core.js'
import { fireRevocations, parseCeilingList, revokeDeviceRows, revokeFamilyRows, syncRevocations, type RevocationEvent } from './devices.js'
import { cachedGrantsFor } from './grants.js'
import type { DeviceRow, FamilyRow, SessionRow, UserRow } from './store.js'

/** Device refresh tokens (atomic rotation, grace window, bounded fork branches) and short browser sessions. */

export const REFRESH_PREFIX = 'xr1.'
export const SESSION_PREFIX = 'xs1.'
export const FORK_REPLAY_MS = 3 * 60 * 1000
export const MAX_FAMILIES_PER_DEVICE = 4

const MAX_TOKEN_LENGTH = 200
const SPENT_GENERATION = -1
const SAFE_METHODS: ReadonlySet<string> = new Set(['GET', 'HEAD', 'OPTIONS'])

export type RefreshRefusal = 'malformed' | 'unknown_token' | 'family_revoked' | 'device_revoked' | 'spent_token' | 'race'
export type RefreshOutcome =
  | { readonly kind: 'ok'; readonly tokens: IssuedTokens; readonly user: UserRow; readonly device: DeviceRow }
  | { readonly kind: 'invalid'; readonly reason?: RefreshRefusal } | { readonly kind: 'pending' } | { readonly kind: 'expired' } | { readonly kind: 'reuse' }
export interface Authed { readonly auth: AuthenticatedContext; readonly user: UserRow; readonly device: DeviceRow; readonly session: SessionRow; readonly sessionToken: string }
export type AuthResult = { readonly ok: true; readonly value: Authed } | { readonly ok: false; readonly reason: 'origin' | 'session' | 'csrf' }

type InternalOutcome = {
  readonly outcome: RefreshOutcome; readonly events: readonly RevocationEvent[]
  readonly remember?: { readonly hash: string; readonly tokens: IssuedTokens; readonly forkFamilyId?: string }
}

export function originAllowed(ctx: Pick<IdentityContext, 'publicOrigin' | 'extraOrigins'>, origin: string): boolean {
  const n = normalizeOrigin(origin)
  return n !== undefined && (isLoopbackOrigin(n) || ctx.publicOrigin === n || ctx.extraOrigins.includes(n))
}
export const csrfFor = (ctx: Pick<IdentityContext, 'pepper'>, sessionToken: string): string => hashSecret(ctx, 'csrf', sessionToken)

export function mintSession(ctx: IdentityContext, familyId: string, device: Pick<DeviceRow, 'id' | 'user_id' | 'absolute_expires_at'>, refreshToken: string): IssuedTokens {
  const now = ctx.clock.now(), sessionToken = SESSION_PREFIX + randomToken(ctx, 32), sessionId = newId(ctx, 'ses'), expiresAt = now + ctx.limits.sessionTtlMs
  ctx.store.run(
    'INSERT INTO hub_sessions (id, family_id, device_id, user_id, hash, created_at, expires_at, revoked_at, stepup_at) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL)',
    sessionId, familyId, device.id, device.user_id, hashSecret(ctx, 'session', sessionToken), now, expiresAt,
  )
  const refreshMs = Math.max(0, Math.min(ctx.limits.inactivityMs, device.absolute_expires_at - now))
  return { refreshToken, sessionToken, sessionId, csrfToken: csrfFor(ctx, sessionToken), sessionExpiresAt: expiresAt, refreshMaxAgeSeconds: Math.floor(refreshMs / 1000) }
}

function createFamily(ctx: IdentityContext, device: Pick<DeviceRow, 'id' | 'user_id' | 'absolute_expires_at'>): { familyId: string; tokens: IssuedTokens } {
  const now = ctx.clock.now(), familyId = newId(ctx, 'fam'), refreshToken = REFRESH_PREFIX + randomToken(ctx, 32)
  ctx.store.run('INSERT INTO hub_token_families (id, device_id, generation, rotated_at, last_used_at, created_at, revoked_at) VALUES (?, ?, 1, NULL, ?, ?, NULL)', familyId, device.id, now, now)
  ctx.store.run('INSERT INTO hub_refresh_tokens (hash, family_id, generation, issued_at) VALUES (?, ?, 1, ?)', hashSecret(ctx, 'refresh', refreshToken), familyId, now)
  return { familyId, tokens: mintSession(ctx, familyId, device, refreshToken) }
}

export const startFamily = (ctx: IdentityContext, device: Pick<DeviceRow, 'id' | 'user_id' | 'absolute_expires_at'>): IssuedTokens => createFamily(ctx, device).tokens
export const cookiesFor = (ctx: IdentityContext, tokens: IssuedTokens): string[] => [
  serializeHostCookie(REFRESH_COOKIE, tokens.refreshToken, tokens.refreshMaxAgeSeconds),
  serializeHostCookie(SESSION_COOKIE, tokens.sessionToken, Math.max(0, Math.floor((tokens.sessionExpiresAt - ctx.clock.now()) / 1000))),
]

export function refreshTokens(ctx: IdentityContext, refreshToken: string): RefreshOutcome {
  if (!refreshToken.startsWith(REFRESH_PREFIX) || refreshToken.length > MAX_TOKEN_LENGTH) return { kind: 'invalid', reason: 'malformed' }
  const hash = hashSecret(ctx, 'refresh', refreshToken)
  const fail = (reason?: RefreshRefusal): InternalOutcome => ({ outcome: { kind: 'invalid', ...(reason === undefined ? {} : { reason }) }, events: [] })
  const result = ctx.store.transaction<InternalOutcome>(() => {
    const token = ctx.store.one<{ hash: string; family_id: string; generation: number }>('SELECT hash, family_id, generation FROM hub_refresh_tokens WHERE hash = ?', hash)
    if (!token) return fail('unknown_token')
    const family = ctx.store.one<FamilyRow>('SELECT * FROM hub_token_families WHERE id = ?', token.family_id)
    if (!family || family.revoked_at !== null) return fail('family_revoked')
    const device = ctx.store.one<DeviceRow>('SELECT * FROM hub_devices WHERE id = ?', family.device_id)
    const user = device ? ctx.store.one<UserRow>('SELECT * FROM hub_users WHERE id = ?', device.user_id) : undefined
    if (!device || !user || device.status === 'revoked' || user.revoked_at !== null) return fail('device_revoked')
    const now = ctx.clock.now()
    if (device.status === 'pending') {
      return device.created_at + ctx.limits.confirmTtlMs <= now
        ? { outcome: { kind: 'expired' }, events: revokeDeviceRows(ctx, device.id, 'unconfirmed') } : { outcome: { kind: 'pending' }, events: [] }
    }
    if (device.absolute_expires_at <= now) return { outcome: { kind: 'expired' }, events: revokeDeviceRows(ctx, device.id, 'expired') }
    if (family.last_used_at + ctx.limits.inactivityMs <= now) {
      const other = ctx.store.one<{ id: string }>('SELECT id FROM hub_token_families WHERE device_id = ? AND id != ? AND revoked_at IS NULL AND last_used_at > ? LIMIT 1', device.id, family.id, now - ctx.limits.inactivityMs)
      return { outcome: { kind: 'expired' }, events: other ? revokeFamilyRows(ctx, family, 'expired') : revokeDeviceRows(ctx, device.id, 'expired') }
    }
    if (token.generation === SPENT_GENERATION) {
      const grace = ctx.graceCache.get(hash)
      if (grace && grace.expiresAt > now && (grace.raceUntil ?? grace.expiresAt) > now) return { outcome: { kind: 'ok', tokens: grace.tokens, user, device }, events: [] }
      if (grace && grace.expiresAt > now && grace.forkFamilyId !== undefined && grace.replayed !== true) {
        const fork = ctx.store.one<FamilyRow>('SELECT * FROM hub_token_families WHERE id = ?', grace.forkFamilyId)
        if (fork && fork.revoked_at === null && fork.device_id === device.id && fork.generation === 1 && fork.rotated_at === null) {
          grace.replayed = true
          const reissued = grace.tokens.sessionExpiresAt > now ? grace.tokens : mintSession(ctx, fork.id, device, grace.tokens.refreshToken)
          auditAction(ctx, { actor: actorFor(user, device.id), action: `identity.family.fork_replay:${device.id}`, params: { family: fork.id } })
          return { outcome: { kind: 'ok', tokens: reissued, user, device }, events: [] }
        }
      }
      return fail('spent_token')
    }
    if (token.generation !== family.generation) {
      const grace = ctx.graceCache.get(hash)
      if (grace && grace.expiresAt > now && token.generation === family.generation - 1) return { outcome: { kind: 'ok', tokens: grace.tokens, user, device }, events: [] }
      return forkFamily(ctx, hash, token.generation, family, device, user, now)
    }
    const next = family.generation + 1, successor = REFRESH_PREFIX + randomToken(ctx, 32)
    ctx.store.run('INSERT INTO hub_refresh_tokens (hash, family_id, generation, issued_at) VALUES (?, ?, ?, ?)', hashSecret(ctx, 'refresh', successor), family.id, next, now)
    if (ctx.store.run('UPDATE hub_token_families SET generation = ?, rotated_at = ?, last_used_at = ? WHERE id = ? AND generation = ? AND revoked_at IS NULL', next, now, now, family.id, family.generation) !== 1) return fail('race')
    ctx.store.run('UPDATE hub_devices SET last_seen_at = ? WHERE id = ?', now, device.id)
    ctx.store.run('DELETE FROM hub_sessions WHERE family_id = ? AND expires_at < ?', family.id, now - 3_600_000)
    const tokens = mintSession(ctx, family.id, device, successor)
    return { outcome: { kind: 'ok', tokens, user, device }, events: [], remember: { hash, tokens } }
  })
  const now = ctx.clock.now()
  if (result.remember) {
    const fork = result.remember.forkFamilyId, win = fork === undefined ? ctx.limits.refreshGraceMs : Math.max(ctx.limits.refreshGraceMs, FORK_REPLAY_MS)
    ctx.graceCache.set(result.remember.hash, { tokens: result.remember.tokens, expiresAt: now + win, raceUntil: now + ctx.limits.refreshGraceMs, ...(fork === undefined ? {} : { forkFamilyId: fork }) })
  }
  for (const [k, entry] of ctx.graceCache) if (entry.expiresAt <= now) ctx.graceCache.delete(k)
  fireRevocations(ctx, result.events)
  return result.outcome
}

function forkFamily(ctx: IdentityContext, hash: string, generation: number, family: FamilyRow, device: DeviceRow, user: UserRow, now: number): InternalOutcome {
  if (ctx.store.run('UPDATE hub_refresh_tokens SET generation = ? WHERE hash = ? AND generation = ?', SPENT_GENERATION, hash, generation) !== 1) return { outcome: { kind: 'invalid' }, events: [] }
  const actor = actorFor(user, device.id), events: RevocationEvent[] = []
  const live = ctx.store.all<FamilyRow>('SELECT * FROM hub_token_families WHERE device_id = ? AND revoked_at IS NULL ORDER BY last_used_at ASC, created_at ASC', device.id)
  for (const old of live.slice(0, Math.max(0, live.length - (MAX_FAMILIES_PER_DEVICE - 1)))) events.push(...revokeFamilyRows(ctx, old, 'family_limit', actor))
  const { familyId: forkFamilyId, tokens } = createFamily(ctx, device)
  ctx.store.run('UPDATE hub_devices SET last_seen_at = ? WHERE id = ?', now, device.id)
  auditAction(ctx, { actor, action: `identity.family.fork:${device.id}`, params: { from: family.id, generation } })
  return { outcome: { kind: 'ok', tokens, user, device }, events, remember: { hash, tokens, forkFamilyId } }
}

export function deviceForRefreshToken(ctx: IdentityContext, refreshToken: string): { device: DeviceRow; user: UserRow } | undefined {
  if (!refreshToken.startsWith(REFRESH_PREFIX) || refreshToken.length > MAX_TOKEN_LENGTH) return undefined
  const row = ctx.store.one<{ family_id: string }>('SELECT family_id FROM hub_refresh_tokens WHERE hash = ?', hashSecret(ctx, 'refresh', refreshToken))
  const family = row ? ctx.store.one<FamilyRow>('SELECT * FROM hub_token_families WHERE id = ?', row.family_id) : undefined
  if (!family || family.revoked_at !== null) return undefined
  const device = ctx.store.one<DeviceRow>('SELECT * FROM hub_devices WHERE id = ?', family.device_id)
  if (!device || device.status === 'revoked') return undefined
  const user = ctx.store.one<UserRow>('SELECT * FROM hub_users WHERE id = ?', device.user_id)
  return user ? { device, user } : undefined
}

export function authenticateRequest(ctx: IdentityContext, info: HubHttpRequestInfo, options: { readonly requireCsrf?: boolean } = {}): AuthResult {
  syncRevocations(ctx)
  if (info.origin !== undefined && !originAllowed(ctx, info.origin)) return { ok: false, reason: 'origin' }
  const sessionToken = parseCookieHeader(info.cookie).get(SESSION_COOKIE)
  if (sessionToken === undefined || !sessionToken.startsWith(SESSION_PREFIX) || sessionToken.length > MAX_TOKEN_LENGTH) return { ok: false, reason: 'session' }
  const now = ctx.clock.now()
  const session = ctx.store.one<SessionRow>('SELECT * FROM hub_sessions WHERE hash = ?', hashSecret(ctx, 'session', sessionToken))
  if (!session || session.revoked_at !== null || session.expires_at <= now) return { ok: false, reason: 'session' }
  const device = ctx.store.one<DeviceRow>('SELECT * FROM hub_devices WHERE id = ?', session.device_id)
  if (!device || device.status !== 'active' || device.absolute_expires_at <= now) return { ok: false, reason: 'session' }
  const family = ctx.store.one<FamilyRow>('SELECT * FROM hub_token_families WHERE id = ?', session.family_id)
  if (!family || family.revoked_at !== null) return { ok: false, reason: 'session' }
  const user = ctx.store.one<UserRow>('SELECT * FROM hub_users WHERE id = ?', session.user_id)
  if (!user || user.kind !== 'user' || user.revoked_at !== null) return { ok: false, reason: 'session' }
  if ((options.requireCsrf ?? !SAFE_METHODS.has(info.method.toUpperCase())) && !(info.csrfToken !== undefined && constantTimeEqual(info.csrfToken, csrfFor(ctx, sessionToken)))) {
    return { ok: false, reason: 'csrf' }
  }
  const ceiling = device.scope_ceiling === null ? undefined : new Set<HubScope>(parseCeilingList(device.scope_ceiling))
  const principal: HubPrincipal = { kind: 'user', id: user.id, displayName: user.display_name, deviceId: device.id, ...(ceiling === undefined ? {} : { deviceScopeCeiling: ceiling }), hubOwner: user.is_owner === 1 }
  return { ok: true, value: { auth: { principal, grants: cachedGrantsFor(ctx.store, user.id), browserSessionId: session.id, actor: actorFor(user, device.id) }, user, device, session, sessionToken } }
}
