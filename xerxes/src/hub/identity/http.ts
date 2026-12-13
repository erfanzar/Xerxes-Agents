// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isHubRole, type HubRole } from '../../security/principal.js'
import type { HubHttpRequestInfo } from '../identityPort.js'
import { auditAction } from './audit.js'
import { clearHostCookie, parseCookieHeader, REFRESH_COOKIE, SESSION_COOKIE } from './cookies.js'
import { HubIdentityError, actorFor, errorResponse, jsonResponse, sha256Hex, type IdentityContext, type IssuedTokens } from './core.js'
import { listDevices, revokeDevice } from './devices.js'
import { updateGrants } from './grants.js'
import { acceptInvite, createInvite } from './invites.js'
import { subscribePush, unsubscribePush } from './notifications.js'
import { confirmPairing, consumePairing, createPairing } from './pairing.js'
import type { DeviceRow, UserRow } from './store.js'
import { authenticateRequest, cookiesFor, csrfFor, deviceForRefreshToken, originAllowed, refreshTokens, type Authed } from './tokens.js'
import { assertionOptions, passkeysFor, registrationOptions, removePasskey, requireRecentStepUp, verifyAssertion, verifyRegistration } from './webauthn.js'

/** Identity HTTP routes under `/api/hub/v1/` (cookie auth, CSRF, origin checks, passkey step-up). */

const PREFIX = '/api/hub/v1/'
const MAX_BODY_BYTES = 64 * 1024
const KEEP_COOKIES_ON: ReadonlySet<string> = new Set(['spent_token', 'race'])

interface Call { readonly ctx: IdentityContext; readonly request: Request; readonly info: HubHttpRequestInfo }
type Route = (call: Call) => Promise<Response> | Response
type Method = 'GET' | 'POST'

const iso = (ms: number): string => new Date(ms).toISOString()

function mergeInfo(request: Request, info: HubHttpRequestInfo): HubHttpRequestInfo {
  const h = request.headers
  const cookie = info.cookie ?? h.get('cookie') ?? undefined, origin = info.origin ?? h.get('origin') ?? undefined
  const host = info.host ?? h.get('host') ?? undefined, csrfToken = info.csrfToken ?? h.get('x-xerxes-csrf') ?? undefined
  return {
    method: request.method, url: request.url,
    ...(cookie === undefined ? {} : { cookie }), ...(origin === undefined ? {} : { origin }),
    ...(host === undefined ? {} : { host }), ...(csrfToken === undefined ? {} : { csrfToken }),
    ...(info.remoteAddress === undefined ? {} : { remoteAddress: info.remoteAddress }),
  }
}

async function readJson(request: Request): Promise<Record<string, unknown>> {
  if (!(request.headers.get('content-type') ?? '').toLowerCase().startsWith('application/json')) throw new HubIdentityError('invalid_request', 'content-type must be application/json')
  if (Number(request.headers.get('content-length') ?? '0') > MAX_BODY_BYTES) throw new HubIdentityError('invalid_request', 'request body is too large')
  const raw = await request.text()
  if (Buffer.byteLength(raw, 'utf8') > MAX_BODY_BYTES) throw new HubIdentityError('invalid_request', 'request body is too large')
  let value: unknown
  try { value = JSON.parse(raw) as unknown } catch { throw new HubIdentityError('invalid_request', 'request body is not valid JSON') }
  if (typeof value !== 'object' || value === null || Array.isArray(value)) throw new HubIdentityError('invalid_request', 'request body must be a JSON object')
  return value as Record<string, unknown>
}

function text(body: Record<string, unknown>, field: string, max = 500): string {
  const v = body[field]
  if (typeof v !== 'string' || v.length === 0 || v.length > max) throw new HubIdentityError('invalid_request', `${field} must be a non-empty string of at most ${max} characters`)
  return v
}
const optText = (body: Record<string, unknown>, field: string, max = 500): string | undefined => (body[field] === undefined ? undefined : text(body, field, max))

function gateOrigin(call: Call, required = false): void {
  if (call.info.origin === undefined) { if (required) throw new HubIdentityError('forbidden', 'an allowed Origin header is required'); return }
  if (!originAllowed(call.ctx, call.info.origin)) throw new HubIdentityError('forbidden', 'origin is not allowed')
}

function requireUser(call: Call): Authed {
  const res = authenticateRequest(call.ctx, call.info)
  if (res.ok) return res.value
  throw new HubIdentityError(res.reason === 'session' ? 'unauthorized' : 'forbidden', res.reason === 'origin' ? 'origin is not allowed' : res.reason === 'csrf' ? 'csrf token missing or invalid' : 'a valid session is required')
}

function requireOwnerStepUp(call: Call, authed: Authed): void {
  if (authed.user.is_owner !== 1) throw new HubIdentityError('forbidden', 'only the hub owner can do this')
  requireRecentStepUp(call.ctx, authed.session.id)
}

const authed = (fn: (call: Call, a: Authed) => Promise<Response> | Response): Route => call => fn(call, requireUser(call))
const authedJson = (fn: (call: Call, a: Authed, body: Record<string, unknown>) => Promise<Response> | Response): Route => async call => fn(call, requireUser(call), await readJson(call.request))
const ownerJson = (fn: (call: Call, a: Authed, body: Record<string, unknown>) => Promise<Response> | Response): Route => async call => {
  const a = requireUser(call); requireOwnerStepUp(call, a); return fn(call, a, await readJson(call.request))
}

const sessionRes = (ctx: IdentityContext, status: 'active' | 'pending_confirmation', tokens: IssuedTokens, user: Pick<UserRow, 'id' | 'display_name'>, device: Pick<DeviceRow, 'id'>, extra: Record<string, unknown> = {}): Response =>
  jsonResponse(200, { status, user: { id: user.id, display_name: user.display_name }, device_id: device.id, csrf_token: tokens.csrfToken, session_expires_at: iso(tokens.sessionExpiresAt), ...extra }, cookiesFor(ctx, tokens))

const endedRes = (reason?: string): Response =>
  jsonResponse(401, { error: { code: 'unauthorized', message: 'the session ended; pair this device again', ...(reason === undefined ? {} : { reason }) } }, reason !== undefined && KEEP_COOKIES_ON.has(reason) ? [] : [clearHostCookie(REFRESH_COOKIE), clearHostCookie(SESSION_COOKIE)])

function auditRefusal(call: Call, reason: string, token?: string): void {
  try {
    let device = ''
    if (token !== undefined) { try { device = deviceForRefreshToken(call.ctx, token)?.device.id ?? '' } catch { device = '' } }
    auditAction(call.ctx, { actor: { principal_kind: 'user', principal_id: 'anonymous', display_name: 'Unauthenticated caller' }, action: `identity.refresh.refused:${reason}${device ? `:${device}` : ''}`, decision: 'denied', outcome: 'rejected' })
  } catch { /* Diagnostics must never change the answer. */ }
}

const ROUTES = new Map<string, readonly [Method, Route]>([
  ['pair/consume', ['POST', async call => {
    gateOrigin(call)
    const body = await readJson(call.request), deviceLabel = optText(body, 'device_label', 80)
    const c = consumePairing(call.ctx, { pairingId: text(body, 'pairing_id', 100), code: text(body, 'code', 200), ...(deviceLabel === undefined ? {} : { deviceLabel }), ...(call.info.remoteAddress === undefined ? {} : { remoteAddress: call.info.remoteAddress }) })
    return sessionRes(call.ctx, c.status, c.tokens, c.user, c.device, { comparison_code: c.comparisonCode, hub_fingerprint: call.ctx.signerFingerprint })
  }]],
  ['invites/accept', ['POST', async call => {
    gateOrigin(call)
    const body = await readJson(call.request), displayName = optText(body, 'display_name', 60), deviceLabel = optText(body, 'device_label', 80)
    const a = acceptInvite(call.ctx, { inviteId: text(body, 'invite_id', 100), code: text(body, 'code', 200), ...(displayName === undefined ? {} : { displayName }), ...(deviceLabel === undefined ? {} : { deviceLabel }), ...(call.info.remoteAddress === undefined ? {} : { remoteAddress: call.info.remoteAddress }) })
    return sessionRes(call.ctx, a.status, a.tokens, a.user, a.device, { comparison_code: a.comparisonCode, hub_fingerprint: call.ctx.signerFingerprint })
  }]],
  ['session/refresh', ['POST', call => {
    gateOrigin(call, true)
    if (!call.ctx.rate.allow(`refresh:${call.info.remoteAddress ?? 'unknown'}`, 60, 60_000, call.ctx.clock.now())) throw new HubIdentityError('rate_limited', 'too many refresh attempts')
    const token = parseCookieHeader(call.info.cookie).get(REFRESH_COOKIE)
    if (token === undefined) { auditRefusal(call, 'no_session'); return endedRes('no_session') }
    const out = refreshTokens(call.ctx, token)
    if (out.kind === 'ok') return sessionRes(call.ctx, 'active', out.tokens, out.user, out.device)
    if (out.kind === 'pending') return jsonResponse(202, { status: 'pending_confirmation' })
    const reason = out.kind === 'invalid' ? out.reason ?? 'invalid' : out.kind
    auditRefusal(call, reason, token)
    return endedRes(reason)
  }]],
  ['session/logout', ['POST', call => {
    gateOrigin(call, true)
    const rt = parseCookieHeader(call.info.cookie).get(REFRESH_COOKIE)
    let target = rt === undefined ? undefined : deviceForRefreshToken(call.ctx, rt)
    if (!target) { const a = authenticateRequest(call.ctx, call.info, { requireCsrf: false }); if (a.ok) target = { device: a.value.device, user: a.value.user } }
    if (target) revokeDevice(call.ctx, target.device.id, 'logout', actorFor(target.user, target.device.id))
    return jsonResponse(200, { ok: true }, [clearHostCookie(REFRESH_COOKIE), clearHostCookie(SESSION_COOKIE)])
  }]],
  ['session', ['GET', authed((call, a) => jsonResponse(200, { user: { id: a.user.id, display_name: a.user.display_name, owner: a.user.is_owner === 1 }, device_id: a.device.id, csrf_token: csrfFor(call.ctx, a.sessionToken), session_expires_at: iso(a.session.expires_at), passkeys: passkeysFor(call.ctx, a.user.id).length }))]],
  ['devices', ['GET', authed((call, a) => {
    const all = new URL(call.request.url).searchParams.get('all') === '1' && a.user.is_owner === 1
    return jsonResponse(200, { devices: listDevices(call.ctx, all ? {} : { userId: a.user.id }).map(d => ({ id: d.id, user_id: d.userId, display_name: d.displayName, label: d.label, status: d.status, created_at: iso(d.createdAt), last_seen_at: d.lastSeenAt === null ? null : iso(d.lastSeenAt), expires_at: iso(d.expiresAt), current: d.id === a.device.id })) })
  })]],
  ['devices/revoke', ['POST', authedJson((call, a, body) => {
    const id = text(body, 'device_id', 100), target = call.ctx.store.one<DeviceRow>('SELECT * FROM hub_devices WHERE id = ?', id)
    if (!target) throw new HubIdentityError('not_found', 'device does not exist')
    if (target.user_id !== a.user.id) requireOwnerStepUp(call, a)
    revokeDevice(call.ctx, id, 'revoked_by_user', a.auth.actor)
    return jsonResponse(200, { ok: true })
  })]],
  ['pairings', ['POST', ownerJson((call, a, body) => {
    const role = optText(body, 'role', 20), label = optText(body, 'label', 80)
    if (role !== undefined && !isHubRole(role)) throw new HubIdentityError('invalid_request', 'unknown role')
    const c = createPairing(call.ctx, { userId: optText(body, 'user_id', 100) ?? a.user.id, ...(label === undefined ? {} : { label }), ...(role === undefined ? {} : { role: role as HubRole }) }, a.auth.actor)
    return jsonResponse(201, { pairing_id: c.pairingId, url: c.url, comparison_code: c.comparisonCode, expires_at: iso(c.expiresAt), qr_svg: c.qrSvg })
  })]],
  ['pairings/confirm', ['POST', ownerJson((call, a, body) => jsonResponse(200, { ok: true, device_id: confirmPairing(call.ctx, text(body, 'pairing_id', 100), text(body, 'comparison_code', 20), a.auth.actor).deviceId }))]],
  ['invites', ['POST', ownerJson((call, a, body) => {
    const role = text(body, 'role', 20), sessionId = optText(body, 'session_id', 200), label = optText(body, 'label', 80), exp = body.expires_in_ms
    if (!isHubRole(role)) throw new HubIdentityError('invalid_request', 'unknown role')
    if (exp !== undefined && typeof exp !== 'number') throw new HubIdentityError('invalid_request', 'expires_in_ms must be a number')
    const c = createInvite(call.ctx, { createdBy: a.user.id, workspaceId: text(body, 'workspace_id', 200), role, ...(sessionId === undefined ? {} : { sessionId }), ...(typeof exp === 'number' ? { expiresInMs: exp } : {}), ...(label === undefined ? {} : { label }) }, a.auth.actor)
    return jsonResponse(201, { invite_id: c.inviteId, url: c.url, comparison_code: c.comparisonCode, expires_at: iso(c.expiresAt), resources: c.resources, role: c.role, qr_svg: c.qrSvg })
  })]],
  ['grants', ['POST', ownerJson((call, a, body) => {
    if (!Array.isArray(body.grants)) throw new HubIdentityError('invalid_request', 'grants must be an array')
    const mode = body.mode
    if (mode !== undefined && mode !== 'replace' && mode !== 'add') throw new HubIdentityError('invalid_request', 'mode must be replace or add')
    return jsonResponse(200, { grants: updateGrants(call.ctx, { principalId: text(body, 'principal_id', 100), grants: body.grants as unknown[], ...(mode === undefined ? {} : { mode }) }, a.auth.actor) })
  })]],
  ['passkeys', ['GET', authed((call, a) => jsonResponse(200, { passkeys: passkeysFor(call.ctx, a.user.id).map(k => ({ id: k.id, label: k.label, alg: k.alg, created_at: iso(k.created_at), last_used_at: k.last_used_at === null ? null : iso(k.last_used_at) })) }))]],
  ['passkeys/register/options', ['POST', authed((call, a) => {
    if (passkeysFor(call.ctx, a.user.id).length > 0) requireRecentStepUp(call.ctx, a.session.id)
    return jsonResponse(200, registrationOptions(call.ctx, a.user, a.session))
  })]],
  ['passkeys/register/verify', ['POST', authed(async (call, a) => {
    if (passkeysFor(call.ctx, a.user.id).length > 0) requireRecentStepUp(call.ctx, a.session.id)
    const body = await readJson(call.request), c = verifyRegistration(call.ctx, a.user, a.session, { clientDataJSON: body.clientDataJSON, attestationObject: body.attestationObject, label: body.label })
    auditAction(call.ctx, { actor: a.auth.actor, action: `identity.passkey.register:${sha256Hex(c.id).slice(0, 16)}` })
    return jsonResponse(201, { id: c.id, alg: c.alg, label: c.label })
  })]],
  ['passkeys/assert/options', ['POST', authed((call, a) => jsonResponse(200, assertionOptions(call.ctx, a.user, a.session)))]],
  ['passkeys/assert/verify', ['POST', authedJson((call, a, body) => {
    const res = verifyAssertion(call.ctx, a.user, a.session, { id: body.id, clientDataJSON: body.clientDataJSON, authenticatorData: body.authenticatorData, signature: body.signature })
    auditAction(call.ctx, { actor: a.auth.actor, action: 'identity.passkey.step_up' })
    return jsonResponse(200, { ok: true, step_up_at: iso(res.stepUpAt) })
  })]],
  ['passkeys/remove', ['POST', authed(async (call, a) => {
    requireRecentStepUp(call.ctx, a.session.id)
    const id = text(await readJson(call.request), 'id', 1400)
    removePasskey(call.ctx, a.user.id, id)
    auditAction(call.ctx, { actor: a.auth.actor, action: `identity.passkey.remove:${sha256Hex(id).slice(0, 16)}` })
    return jsonResponse(200, { ok: true })
  })]],
  ['push/vapid-key', ['GET', authed(call => jsonResponse(200, { public_key: call.ctx.vapid.publicKey }))]],
  ['push/subscribe', ['POST', authedJson((call, a, body) => {
    const row = subscribePush(call.ctx, { userId: a.user.id, deviceId: a.device.id }, { endpoint: body.endpoint, keys: body.keys })
    auditAction(call.ctx, { actor: a.auth.actor, action: `identity.push.subscribe:${row.id}` })
    return jsonResponse(201, { subscription_id: row.id })
  })]],
  ['push/unsubscribe', ['POST', authedJson((call, a, body) => jsonResponse(200, { removed: unsubscribePush(call.ctx, { deviceId: a.device.id }, body.endpoint) }))]],
])

export async function handleIdentityHttp(ctx: IdentityContext, request: Request, info: HubHttpRequestInfo): Promise<Response | undefined> {
  const path = new URL(request.url).pathname
  if (!path.startsWith(PREFIX)) return undefined
  const entry = ROUTES.get(path.slice(PREFIX.length))
  if (!entry) return undefined
  if (request.method.toUpperCase() !== entry[0]) return new Response(null, { status: 405, headers: { allow: entry[0] } })
  try { return await entry[1]({ ctx, request, info: mergeInfo(request, info) }) }
  catch (error) {
    if (error instanceof HubIdentityError) return errorResponse(error)
    console.error('[hub identity] request failed:', error instanceof Error ? error.message : String(error))
    return errorResponse(new HubIdentityError('internal', 'identity service failed'))
  }
}
