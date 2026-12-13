// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { RevocationListener } from '../identityPort.js'
import type { HubActor } from '../protocol.js'
import { isHubScope, type HubScope } from '../../security/principal.js'
import { LOCAL_ADMIN_ACTOR, auditAction } from './audit.js'
import { HubIdentityError, type IdentityContext } from './core.js'
import type { DeviceRow, FamilyRow, UserRow } from './store.js'

/** Device listing and post-commit synchronous revocation fanout. */

export type RevocationEvent = Parameters<RevocationListener>[0]
export interface DeviceSummary {
  readonly id: string; readonly userId: string; readonly displayName: string; readonly label: string
  readonly status: DeviceRow['status']; readonly scopeCeiling: readonly string[] | null
  readonly createdAt: number; readonly activatedAt: number | null; readonly lastSeenAt: number | null
  readonly expiresAt: number; readonly revokedAt: number | null; readonly revokedReason: string | null
}

const makeEvent = (principalId: string, deviceId: string | undefined, reason: string, browserSessionId?: string): RevocationEvent => ({
  principalId, ...(deviceId === undefined ? {} : { deviceId }), ...(browserSessionId === undefined ? {} : { browserSessionId }), reason,
})

export function revokeDeviceRows(ctx: IdentityContext, deviceId: string, reason: string, actor: HubActor = LOCAL_ADMIN_ACTOR): RevocationEvent[] {
  const device = ctx.store.one<DeviceRow>('SELECT * FROM hub_devices WHERE id = ?', deviceId)
  if (!device || device.status === 'revoked') return []
  const now = ctx.clock.now()
  const sessions = ctx.store.all<{ id: string }>('SELECT id FROM hub_sessions WHERE device_id = ? AND revoked_at IS NULL AND expires_at > ?', deviceId, now)
  ctx.store.run("UPDATE hub_devices SET status = 'revoked', revoked_at = ?, revoked_reason = ? WHERE id = ?", now, reason, deviceId)
  ctx.store.run('UPDATE hub_token_families SET revoked_at = ? WHERE device_id = ? AND revoked_at IS NULL', now, deviceId)
  ctx.store.run('UPDATE hub_sessions SET revoked_at = ? WHERE device_id = ? AND revoked_at IS NULL', now, deviceId)
  ctx.store.run('DELETE FROM hub_push_subscriptions WHERE device_id = ?', deviceId)
  ctx.store.bumpGrants()
  auditAction(ctx, { actor, action: `identity.device.revoke:${deviceId}`, params: { reason } })
  return [makeEvent(device.user_id, deviceId, reason), ...sessions.map(s => makeEvent(device.user_id, deviceId, reason, s.id))]
}

export function revokeFamilyRows(ctx: IdentityContext, family: Pick<FamilyRow, 'id' | 'device_id'>, reason: string, actor: HubActor = LOCAL_ADMIN_ACTOR): RevocationEvent[] {
  const device = ctx.store.one<DeviceRow>('SELECT * FROM hub_devices WHERE id = ?', family.device_id)
  if (!device) return []
  const now = ctx.clock.now()
  const sessions = ctx.store.all<{ id: string }>('SELECT id FROM hub_sessions WHERE family_id = ? AND revoked_at IS NULL AND expires_at > ?', family.id, now)
  if (ctx.store.run('UPDATE hub_token_families SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL', now, family.id) === 0) return []
  ctx.store.run('UPDATE hub_sessions SET revoked_at = ? WHERE family_id = ? AND revoked_at IS NULL', now, family.id)
  ctx.store.bumpGrants()
  auditAction(ctx, { actor, action: `identity.family.revoke:${device.id}`, params: { reason, family: family.id } })
  return sessions.map(s => makeEvent(device.user_id, device.id, reason, s.id))
}

export function revokeUserRows(ctx: IdentityContext, userId: string, reason: string, actor: HubActor = LOCAL_ADMIN_ACTOR): RevocationEvent[] {
  const user = ctx.store.one<UserRow>('SELECT * FROM hub_users WHERE id = ?', userId)
  if (!user) throw new HubIdentityError('not_found', 'user does not exist')
  if (user.is_owner === 1) throw new HubIdentityError('conflict', 'the hub owner cannot be revoked; revoke their devices instead')
  if (user.revoked_at === null) ctx.store.run('UPDATE hub_users SET revoked_at = ?, revoked_reason = ? WHERE id = ?', ctx.clock.now(), reason, userId)
  const events: RevocationEvent[] = []
  for (const d of ctx.store.all<{ id: string }>("SELECT id FROM hub_devices WHERE user_id = ? AND status != 'revoked'", userId)) events.push(...revokeDeviceRows(ctx, d.id, reason, actor))
  ctx.store.run('DELETE FROM hub_push_subscriptions WHERE user_id = ?', userId)
  ctx.store.bumpGrants()
  if (events.length === 0) events.push(makeEvent(userId, undefined, reason))
  auditAction(ctx, { actor, action: `identity.user.revoke:${userId}`, params: { reason } })
  return events
}

export function revokeAllRows(ctx: IdentityContext, reason: string, actor: HubActor = LOCAL_ADMIN_ACTOR): RevocationEvent[] {
  const events: RevocationEvent[] = []
  for (const d of ctx.store.all<{ id: string }>("SELECT id FROM hub_devices WHERE status != 'revoked'")) events.push(...revokeDeviceRows(ctx, d.id, reason, actor))
  ctx.store.bumpGrants()
  auditAction(ctx, { actor, action: 'identity.devices.revoke_all', params: { reason } })
  return events
}

export function fireRevocations(ctx: IdentityContext, events: readonly RevocationEvent[]): void {
  for (const event of events) {
    if (event.deviceId !== undefined && event.browserSessionId === undefined) ctx.revocationState.fired.add(event.deviceId)
    for (const listener of [...ctx.listeners]) { try { listener(event) } catch (error) { ctx.onListenerError(error) } }
  }
}

export function syncRevocations(ctx: IdentityContext): void {
  const version = ctx.store.dataVersion(), prev = ctx.revocationState.dataVersion
  if (version === prev) return
  ctx.revocationState.dataVersion = version
  if (prev !== undefined) ctx.store.invalidateGrants()
  const events: RevocationEvent[] = []
  for (const row of ctx.store.all<{ id: string; user_id: string; revoked_reason: string | null }>("SELECT id, user_id, revoked_reason FROM hub_devices WHERE status = 'revoked' AND revoked_at >= ?", ctx.revocationState.floor)) {
    if (ctx.revocationState.fired.has(row.id)) continue
    const reason = row.revoked_reason ?? 'revoked'
    events.push(makeEvent(row.user_id, row.id, reason))
    for (const s of ctx.store.all<{ id: string }>('SELECT id FROM hub_sessions WHERE device_id = ?', row.id)) events.push(makeEvent(row.user_id, row.id, reason, s.id))
  }
  fireRevocations(ctx, events)
}

export function listDevices(ctx: Pick<IdentityContext, 'store'>, filter: { readonly userId?: string; readonly includeRevoked?: boolean } = {}): DeviceSummary[] {
  return ctx.store.all<DeviceRow & { display_name: string }>(
    `SELECT d.*, u.display_name AS display_name FROM hub_devices d JOIN hub_users u ON u.id = d.user_id WHERE (?1 IS NULL OR d.user_id = ?1) AND (?2 = 1 OR d.status != 'revoked') ORDER BY d.created_at ASC, d.id ASC`,
    filter.userId ?? null, filter.includeRevoked === true ? 1 : 0,
  ).map(r => ({
    id: r.id, userId: r.user_id, displayName: r.display_name, label: r.label, status: r.status,
    scopeCeiling: r.scope_ceiling === null ? null : parseCeilingList(r.scope_ceiling),
    createdAt: r.created_at, activatedAt: r.activated_at, lastSeenAt: r.last_seen_at,
    expiresAt: r.absolute_expires_at, revokedAt: r.revoked_at, revokedReason: r.revoked_reason,
  }))
}

export function revokeDevice(ctx: IdentityContext, deviceId: string, reason: string, actor: HubActor = LOCAL_ADMIN_ACTOR): void {
  fireRevocations(ctx, ctx.store.transaction(() => {
    if (!ctx.store.one('SELECT id FROM hub_devices WHERE id = ?', deviceId)) throw new HubIdentityError('not_found', 'device does not exist')
    return revokeDeviceRows(ctx, deviceId, reason, actor)
  }))
}
export const revokeUser = (ctx: IdentityContext, userId: string, reason: string, actor: HubActor = LOCAL_ADMIN_ACTOR): void =>
  fireRevocations(ctx, ctx.store.transaction(() => revokeUserRows(ctx, userId, reason, actor)))
export const revokeAll = (ctx: IdentityContext, reason: string, actor: HubActor = LOCAL_ADMIN_ACTOR): void =>
  fireRevocations(ctx, ctx.store.transaction(() => revokeAllRows(ctx, reason, actor)))
export function parseCeilingList(json: string): HubScope[] {
  const value: unknown = JSON.parse(json)
  return Array.isArray(value) ? value.filter(isHubScope) : []
}
