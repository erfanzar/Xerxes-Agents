// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isHubRole, type HubRole } from '../../security/principal.js'
import type { HubActor } from '../protocol.js'
import { LOCAL_ADMIN_ACTOR, auditAction } from './audit.js'
import { HubIdentityError, actorFor, cleanText, hashSecret, newId, randomToken, type IdentityContext, type IssuedTokens } from './core.js'
import { insertGrant } from './grants.js'
import { buildTicketUrl, cancelTicket, checkTicketRate, claimTicket, comparisonCodeFor, fingerprintId, provisionDevice, requirePublicOrigin } from './pairing.js'
import { tryRenderQr } from './qr.js'
import type { DeviceRow, InviteRow, UserRow } from './store.js'
import { startFamily } from './tokens.js'

/** Single-use, resource-scoped owner invitations (`workspace` or `session`, never `owner` role). */

export type InviteResource =
  | { readonly type: 'workspace'; readonly workspaceId: string }
  | { readonly type: 'session'; readonly workspaceId: string; readonly sessionId: string }

export interface CreateInviteInput {
  readonly createdBy: string; readonly workspaceId: string; readonly sessionId?: string
  readonly role: HubRole; readonly expiresInMs?: number; readonly label?: string; readonly confirm?: boolean
}
export interface InviteCreated {
  readonly inviteId: string; readonly url: string; readonly comparisonCode: string; readonly expiresAt: number
  readonly resources: readonly InviteResource[]; readonly role: HubRole; readonly confirmRequired: boolean
  readonly qrSvg: string | null; readonly qrTerminal: string | null
}
export interface AcceptedInvite {
  readonly status: 'active' | 'pending_confirmation'; readonly tokens: IssuedTokens
  readonly user: UserRow; readonly device: DeviceRow; readonly comparisonCode: string
}

const DEFAULT_INVITE_TTL_MS = 86_400_000

function readId(value: string | undefined, field: string): string {
  if (typeof value !== 'string' || value.length === 0 || value.length > 200) throw new HubIdentityError('invalid_request', `${field} must be a non-empty string of at most 200 characters`)
  return value
}

export function createInvite(ctx: IdentityContext, input: CreateInviteInput, actor: HubActor = LOCAL_ADMIN_ACTOR): InviteCreated {
  requirePublicOrigin(ctx)
  if (!isHubRole(input.role)) throw new HubIdentityError('invalid_request', 'unknown role')
  if (input.role === 'owner') throw new HubIdentityError('forbidden', 'the owner role cannot be granted by invite')
  const workspaceId = readId(input.workspaceId, 'workspaceId')
  const resources: InviteResource[] = [input.sessionId === undefined ? { type: 'workspace', workspaceId } : { type: 'session', workspaceId, sessionId: readId(input.sessionId, 'sessionId') }]
  const ttl = input.expiresInMs ?? DEFAULT_INVITE_TTL_MS
  if (!Number.isFinite(ttl) || ttl < 1 || ttl > ctx.limits.inviteMaxTtlMs) throw new HubIdentityError('invalid_request', `invite lifetime must be between 1 ms and ${ctx.limits.inviteMaxTtlMs} ms`)
  const confirm = input.confirm !== false, code = randomToken(ctx, 16), inviteId = newId(ctx, 'inv', 6)
  const comparisonCode = comparisonCodeFor(code, ctx.signerFingerprint), now = ctx.clock.now(), expiresAt = now + ttl
  ctx.store.transaction(() => {
    const creator = ctx.store.one<UserRow>('SELECT * FROM hub_users WHERE id = ?', input.createdBy)
    if (!creator || creator.revoked_at !== null) throw new HubIdentityError('not_found', 'inviting user does not exist')
    if (creator.is_owner !== 1) throw new HubIdentityError('forbidden', 'only the hub owner can create invites')
    ctx.store.run(
      "INSERT INTO hub_invites (id, created_by, code_hash, resources, role, confirm_required, label, created_at, expires_at, status, failed_attempts, consumed_at, accepted_user_id, comparison_hash, confirm_attempts, device_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', 0, NULL, NULL, ?, 0, NULL)",
      inviteId, creator.id, hashSecret(ctx, 'ticket', `${inviteId}:${code}`), JSON.stringify(resources), input.role,
      confirm ? 1 : 0, cleanText(input.label, 'Invited device', 80), now, expiresAt, hashSecret(ctx, 'compare', `${inviteId}:${comparisonCode}`),
    )
    auditAction(ctx, { actor, action: `identity.invite.create:${inviteId}`, params: { resources, role: input.role, confirm, expiresAt } })
  })
  const url = buildTicketUrl(ctx, '/invite', { hub_id: fingerprintId(ctx), invite_id: inviteId, code })
  return { inviteId, url, comparisonCode, expiresAt, resources, role: input.role, confirmRequired: confirm, ...tryRenderQr(url) }
}

export function acceptInvite(
  ctx: IdentityContext,
  input: { readonly inviteId: string; readonly code: string; readonly displayName?: string; readonly deviceLabel?: string; readonly remoteAddress?: string },
): AcceptedInvite {
  checkTicketRate(ctx, 'accept', input.inviteId, input.remoteAddress, 'invite')
  const result = claimTicket<InviteRow, AcceptedInvite>(ctx, 'hub_invites', input.inviteId, input.code, row => {
    const creator = ctx.store.one<UserRow>('SELECT * FROM hub_users WHERE id = ?', row.created_by)
    if (!creator || creator.revoked_at !== null) throw new HubIdentityError('conflict', 'the inviting owner is no longer active')
    const userId = newId(ctx, 'usr')
    ctx.store.run("INSERT INTO hub_users (id, kind, display_name, is_owner, created_at) VALUES (?, 'user', ?, 0, ?)", userId, cleanText(input.displayName, 'Guest', 60), ctx.clock.now())
    const resources = JSON.parse(row.resources) as InviteResource[]
    for (const resource of resources) insertGrant(ctx, { principalId: userId, resource, effect: 'allow', role: row.role as HubRole }, row.created_by)
    const active = row.confirm_required === 0
    const device = provisionDevice(ctx, { userId, label: cleanText(input.deviceLabel, row.label, 80), active, scopes: null })
    const tokens = startFamily(ctx, device)
    ctx.store.run('UPDATE hub_invites SET device_id = ?, accepted_user_id = ? WHERE id = ?', device.id, userId, row.id)
    const user = ctx.store.one<UserRow>('SELECT * FROM hub_users WHERE id = ?', userId)
    if (!user) throw new HubIdentityError('internal', 'invited user was not created')
    auditAction(ctx, { actor: actorFor(user, device.id), action: `identity.invite.accept:${row.id}`, params: { userId, resources, role: row.role, active } })
    return { status: active ? 'active' : 'pending_confirmation', tokens, user, device, comparisonCode: comparisonCodeFor(input.code, ctx.signerFingerprint) }
  })
  if (result.kind === 'invalid') throw new HubIdentityError('unauthorized', 'invite code is invalid, expired or already used')
  return result.value
}

export const cancelInvite = (ctx: IdentityContext, id: string, actor: HubActor = LOCAL_ADMIN_ACTOR): void =>
  cancelTicket(ctx, 'hub_invites', id, 'invite', actor)
