// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomBytes } from 'node:crypto'
import { join } from 'node:path'

import type { HubGrant } from '../../security/principal.js'
import type { AuthenticatedContext, HubAuditInput, HubHttpRequestInfo, HubIdentityPort, RevocationListener } from '../identityPort.js'
import { ensureHubDirectories, type HubPaths } from '../paths.js'
import { LOCAL_ADMIN_ACTOR, SYSTEM_ACTOR, appendAudit, listAudit, verifyAuditChain, type AuditVerification, type StoredAuditEvent } from './audit.js'
import {
  DEFAULT_LIMITS, HubIdentityError, RateLimiter, cleanText, loadOrCreateSecretFile, newId, normalizeOrigin, resolveLimits,
  type Clock, type HubIdentityLimits, type IdentityContext, type PushFetch, type RandomSource,
} from './core.js'
import { listDevices, revokeAll, revokeDevice, revokeUser, syncRevocations, type DeviceSummary } from './devices.js'
import { cachedGrantsFor, listGrants, updateGrants, type UpdateGrantsInput } from './grants.js'
import { handleIdentityHttp } from './http.js'
import { acceptInvite, cancelInvite, createInvite, type AcceptedInvite, type CreateInviteInput, type InviteCreated } from './invites.js'
import { DEFAULT_PUSH_HOSTS, sendPush, type PushMessage, type PushResult } from './notifications.js'
import { cancelPairing, confirmPairing, createPairing, type ConfirmResult, type CreatePairingInput, type PairingCreated } from './pairing.js'
import { HubIdentityStore } from './store.js'
import { authenticateRequest } from './tokens.js'
import { requireRecentStepUp as requireStepUp, STEP_UP_MAX_AGE_MS } from './webauthn.js'
import { generateVapidPem, vapidPublicKeyOf } from './webPush.js'

export const IDENTITY_DATABASE_FILENAME = 'identity.sqlite'
export const PEPPER_FILENAME = 'identity-pepper'
export const VAPID_FILENAME = 'vapid-key.pem'

export interface CreateHubIdentityOptions {
  readonly paths: HubPaths; readonly signerFingerprint: string; readonly publicOrigin?: string
  readonly clock?: Clock; readonly random?: RandomSource; readonly limits?: Partial<HubIdentityLimits>
  readonly fetch?: PushFetch; readonly pushHosts?: readonly string[]; readonly vapidSubject?: string
  readonly extraOrigins?: readonly string[]; readonly onListenerError?: (error: unknown) => void; readonly revocationPollMs?: number
}
export interface UserSummary { readonly id: string; readonly displayName: string; readonly owner: boolean; readonly revoked: boolean; readonly createdAt: number }

export interface HubIdentityAdmin {
  bootstrapOwner(input: { readonly name: string }): { readonly userId: string }
  ownerUserId(): string | undefined
  listUsers(): UserSummary[]
  createPairing(input: CreatePairingInput): PairingCreated
  confirmPairing(id: string, comparisonCode: string): ConfirmResult
  cancelPairing(pairingId: string): void
  listDevices(filter?: { readonly userId?: string; readonly includeRevoked?: boolean }): DeviceSummary[]
  revokeDevice(deviceId: string, reason?: string): void
  revokeUser(userId: string, reason?: string): void
  revokeAll(reason?: string): void
  createInvite(input: CreateInviteInput): InviteCreated
  cancelInvite(inviteId: string): void
  acceptInvite(input: { readonly inviteId: string; readonly code: string; readonly displayName?: string; readonly deviceLabel?: string }): AcceptedInvite
  updateGrants(input: UpdateGrantsInput): HubGrant[]
  listGrants(principalId: string): HubGrant[]
  listAudit(options?: { readonly afterSequence?: number; readonly limit?: number }): StoredAuditEvent[]
  verifyAuditChain(): AuditVerification
  requireRecentStepUp(sessionId: string, maxAgeMs?: number): void
  sendPush(userId: string, message: PushMessage): Promise<PushResult>
  syncRevocations(): void
  readonly vapidPublicKey: string
}

export type HubIdentity = HubIdentityPort & { grantsVersion(): number; close(): void; admin: HubIdentityAdmin }

const defaultFetch: PushFetch = async (url, init) => ({
  status: (await fetch(url, { method: init.method, headers: init.headers, body: new Blob([Uint8Array.from(init.body)]) })).status,
})

function requireOrigin(value: string, label: string): string {
  const n = normalizeOrigin(value)
  if (n === undefined) throw new RangeError(`${label} ${JSON.stringify(value)} must be an exact origin`)
  return n
}

export async function createHubIdentity(options: CreateHubIdentityOptions): Promise<HubIdentity> {
  if (!/^[0-9a-f]{64}$/.test(options.signerFingerprint)) throw new RangeError('signerFingerprint must be a sha256 hex digest')
  const publicOrigin = options.publicOrigin === undefined ? undefined : requireOrigin(options.publicOrigin, 'publicOrigin')
  const extraOrigins = (options.extraOrigins ?? []).map(o => requireOrigin(o, 'extra origin'))
  const clock: Clock = options.clock ?? { now: () => Date.now() }
  const random: RandomSource = options.random ?? (bytes => randomBytes(bytes))
  const limits = resolveLimits(options.limits ?? {})

  await ensureHubDirectories(options.paths)
  const pepper = Buffer.from((await loadOrCreateSecretFile(join(options.paths.stateDir, PEPPER_FILENAME), () => randomBytes(32).toString('base64url'))).trim(), 'base64url')
  if (pepper.length < 32) throw new Error('identity pepper file is corrupt')
  const vapidPem = await loadOrCreateSecretFile(join(options.paths.stateDir, VAPID_FILENAME), generateVapidPem)
  const vapid = { publicKey: vapidPublicKeyOf(vapidPem), privateKeyPem: vapidPem }
  const store = await HubIdentityStore.open(join(options.paths.stateDir, IDENTITY_DATABASE_FILENAME))

  const listeners = new Set<RevocationListener>()
  const ctx: IdentityContext = {
    store, clock, random, pepper, signerFingerprint: options.signerFingerprint, publicOrigin, limits,
    rate: new RateLimiter(), listeners, graceCache: new Map(),
    revocationState: { floor: clock.now(), fired: new Set(), dataVersion: store.dataVersion() },
    challenges: new Map(), pushDedupe: new Map(), fetch: options.fetch ?? defaultFetch,
    pushHosts: options.pushHosts ?? DEFAULT_PUSH_HOSTS, vapidSubject: options.vapidSubject, vapid, extraOrigins,
    onListenerError: options.onListenerError ?? (err => console.error('[hub identity] revocation listener failed:', err instanceof Error ? err.message : String(err))),
  }

  const admin: HubIdentityAdmin = {
    bootstrapOwner(input) {
      const name = cleanText(input.name, '', 60)
      if (name === '') throw new HubIdentityError('invalid_request', 'owner name is required')
      const userId = newId(ctx, 'usr')
      store.transaction(() => {
        if (store.one('SELECT id FROM hub_users WHERE is_owner = 1')) throw new HubIdentityError('conflict', 'an owner already exists; there is no remote claim')
        store.run("INSERT INTO hub_users (id, kind, display_name, is_owner, created_at) VALUES (?, 'user', ?, 1, ?)", userId, name, clock.now())
        store.bumpGrants()
        appendAudit(ctx, { actor: LOCAL_ADMIN_ACTOR, action: `identity.owner.bootstrap:${userId}`, requestHash: '0'.repeat(64), decision: 'allowed', outcome: 'accepted' })
      })
      return { userId }
    },
    ownerUserId: () => store.one<{ id: string }>('SELECT id FROM hub_users WHERE is_owner = 1')?.id,
    listUsers: () => store.all<{ id: string; display_name: string; is_owner: number; revoked_at: number | null; created_at: number }>('SELECT * FROM hub_users ORDER BY created_at ASC, id ASC')
      .map(r => ({ id: r.id, displayName: r.display_name, owner: r.is_owner === 1, revoked: r.revoked_at !== null, createdAt: r.created_at })),
    createPairing: input => createPairing(ctx, input), confirmPairing: (id, code) => confirmPairing(ctx, id, code), cancelPairing: id => cancelPairing(ctx, id),
    listDevices: filter => listDevices(ctx, filter),
    revokeDevice: (id, reason = 'revoked_by_admin') => revokeDevice(ctx, id, reason),
    revokeUser: (id, reason = 'revoked_by_admin') => revokeUser(ctx, id, reason),
    revokeAll: (reason = 'revoked_by_admin') => revokeAll(ctx, reason),
    createInvite: input => createInvite(ctx, input), cancelInvite: id => cancelInvite(ctx, id), acceptInvite: input => acceptInvite(ctx, input),
    updateGrants: input => updateGrants(ctx, input), listGrants: id => listGrants(store, id),
    listAudit: opts => listAudit(store, opts), verifyAuditChain: () => verifyAuditChain(store),
    requireRecentStepUp: (sessionId, maxAgeMs = STEP_UP_MAX_AGE_MS) => requireStepUp(ctx, sessionId, maxAgeMs),
    sendPush: (userId, message) => sendPush(ctx, userId, message), syncRevocations: () => syncRevocations(ctx), vapidPublicKey: vapid.publicKey,
  }

  const pollMs = options.revocationPollMs ?? 2000
  const timer = pollMs > 0 ? setInterval(() => { try { syncRevocations(ctx) } catch (err) { ctx.onListenerError(err) } }, pollMs) : undefined
  timer?.unref()
  let closed = false

  return {
    admin,
    async authenticate(request: HubHttpRequestInfo): Promise<AuthenticatedContext | null> { const r = authenticateRequest(ctx, request); return r.ok ? r.value.auth : null },
    grantsFor: (principalId: string): readonly HubGrant[] => cachedGrantsFor(store, principalId),
    grantsVersion: (): number => store.grantsVersion,
    onRevoked(listener: RevocationListener): () => void { listeners.add(listener); return () => { listeners.delete(listener) } },
    async audit(record: HubAuditInput): Promise<void> { appendAudit(ctx, record) },
    handleHttp: (request, info) => handleIdentityHttp(ctx, request, info),
    close(): void { if (closed) return; closed = true; if (timer) clearInterval(timer); store.close() },
  }
}

export { DEFAULT_LIMITS, SYSTEM_ACTOR }
export type { HubIdentityLimits }
