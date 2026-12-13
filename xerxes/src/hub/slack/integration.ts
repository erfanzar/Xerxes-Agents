// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomUUID } from 'node:crypto'
import { join } from 'node:path'
import type { AuthenticatedContext, HubIdentityPort } from '../identityPort.js'
import { HUB_LIMITS, HubProtocolError, readId, utf8ByteLength, type HubSlackMethod } from '../protocol.js'
import type { HubMethodHandler } from '../server.js'
import { openHubDatabase } from '../sqlite.js'
import { SUPERVISOR_DISPLAY_NAME, SUPERVISOR_PRINCIPAL_ID } from '../supervisor/audit.js'
import type { SupervisorSlackPort } from '../supervisor/slackTools.js'
import type { UserPrincipal } from '../supervisor/threads.js'
import { loadSlackApp, removeSlackApp, saveSlackApp, slackClientValue, type SavedSlackApp } from './appStore.js'
import { SLACK_BROKER_ORIGIN_ENV, readSlackBrokerOrigin, SlackBroker, type SlackBrokerAttempt } from './broker.js'
import { SlackHttp } from './http.js'
import { isSlackConfigToken, slackAppManifest } from './manifest.js'
import type { SlackUserGrant } from './oauth.js'
import { SlackPolicy, type SlackInbox } from './policy.js'
import { HubSlackTransport, SlackTransportError, type SlackFetch, type SlackIdentity, type SlackOAuthConfig, type SlackPeer } from './transport.js'
import { matches, sameSlackAccount } from './wire.js'

export const SLACK_CALLBACK_PATH = '/api/hub/v1/slack/oauth/callback'
const CLIENT_ID = 'XERXES_HUB_SLACK_CLIENT_ID', CLIENT_SECRET = 'XERXES_HUB_SLACK_CLIENT_SECRET', REDIRECT_URI = 'XERXES_HUB_SLACK_REDIRECT_URI', FLOW_TTL_MS = 10 * 60_000
const SLACK_METHODS: readonly HubSlackMethod[] = [
  'supervisor.slack.status', 'supervisor.slack.connect', 'supervisor.slack.app.save', 'supervisor.slack.app.create', 'supervisor.slack.app.remove',
  'supervisor.slack.confirm_connection', 'supervisor.slack.disconnect', 'supervisor.slack.contact.lookup', 'supervisor.slack.contact.confirm',
  'supervisor.slack.contact.remove', 'supervisor.slack.contact.mode', 'supervisor.slack.dm.open', 'supervisor.slack.draft.send',
]
export const slackBrokerFromEnvironment = (env: Readonly<Record<string, string | undefined>>): string | undefined => {
  const o = env[SLACK_BROKER_ORIGIN_ENV]?.trim(); return o ? readSlackBrokerOrigin(o) : undefined
}
export function slackOAuthFromEnvironment(env: Readonly<Record<string, string | undefined>>): SlackOAuthConfig | undefined {
  const clientId = env[CLIENT_ID]?.trim(), clientSecret = env[CLIENT_SECRET]?.trim(), redirectUri = env[REDIRECT_URI]?.trim()
  if (!clientId && !clientSecret && !redirectUri) return undefined
  if (!clientId || !clientSecret || !redirectUri) throw new Error(`Slack requires ${CLIENT_ID}, ${CLIENT_SECRET}, and ${REDIRECT_URI}.`)
  return { clientId, clientSecret, redirectUri }
}
export interface HubSlackIntegration {
  readonly handlers: Readonly<Record<HubSlackMethod, HubMethodHandler>>; readonly tools?: SupervisorSlackPort
  callback(request: Request): Promise<Response>; close(): Promise<void>
}
export interface HubSlackOptions {
  readonly databasePath: string; readonly stateDir: string; readonly identity: Pick<HubIdentityPort, 'audit' | 'onRevoked'>
  readonly isHubOwner: (id: string) => boolean; readonly publicOrigins: readonly string[]
  readonly oauth?: SlackOAuthConfig; readonly brokerOrigin?: string; readonly brokerEnrollmentToken?: string
  readonly fetch?: SlackFetch; readonly now?: () => number
}

const digest = (t: string): string => createHash('sha256').update(t).digest('hex')
const team = (id: unknown): id is string => matches(id, /^T[A-Z0-9]{2,31}$/u)
const user = (id: unknown): id is string => matches(id, /^[UW][A-Z0-9]{2,31}$/u)
const wireId = (a: SlackIdentity) => ({ team_id: a.teamId, user_id: a.userId })
const anySig = (...list: (AbortSignal | undefined)[]): AbortSignal => AbortSignal.any(list.filter((s): s is AbortSignal => s !== undefined))
const requireKeys = (params: Readonly<Record<string, unknown>>, ...keys: string[]): void => {
  if (Object.keys(params).length !== keys.length || keys.some(k => !Object.hasOwn(params, k))) throw new HubProtocolError('invalid_request', 'Invalid parameters for this Slack method.')
}
const boundedRows = <T>(newestFirst: readonly T[]): T[] => {
  let rem = HUB_LIMITS.normalFrameBytes / 2 - 1024; const out: T[] = []
  for (const r of newestFirst) { if ((rem -= utf8ByteLength(JSON.stringify(r)) + 1) < 0) break; out.push(r) }
  return out
}
const dmToWire = (inbox: SlackInbox): Record<string, unknown> => ({
  team_id: inbox.contact.teamId, user_id: inbox.contact.peerId, display_name: inbox.contact.displayName,
  messages: boundedRows(inbox.messages.map(r => ({ id: r.id, direction: r.direction, text: r.text, created_at: r.createdAt })).reverse()).reverse(),
  drafts: boundedRows(inbox.drafts.map(r => ({ id: r.id, text: r.text }))),
})
const RPC_CODES: Readonly<Partial<Record<SlackTransportError['code'], HubProtocolError['code']>>> = {
  not_approved: 'forbidden', not_found: 'not_found', not_connected: 'not_found', invalid_request: 'invalid_request', rate_limited: 'rate_limited', oauth_unsupported: 'unconfigured',
}
const rpcError = (err: unknown): HubProtocolError => err instanceof HubProtocolError ? err
  : err instanceof SlackTransportError ? new HubProtocolError(RPC_CODES[err.code] ?? 'unavailable', err.message)
    : new HubProtocolError('unavailable', 'Slack is temporarily unavailable.')

export function createHubSlackIntegration(options: HubSlackOptions): HubSlackIntegration {
  const httpsOrigins = [...new Set(options.publicOrigins.map(o => { try { return readSlackBrokerOrigin(o.trim()) } catch { return undefined } }).filter((o): o is string => o !== undefined))]
  const checkRedirect = (uri: string): URL => {
    let url: URL | undefined; try { url = new URL(uri) } catch { /* invalid */ }
    if (!url || url.protocol !== 'https:' || url.pathname !== SLACK_CALLBACK_PATH || url.username || url.password || url.search || url.hash || url.href !== uri || !httpsOrigins.includes(url.origin)) {
      throw new Error(`Slack redirect must use an explicitly configured Hub HTTPS origin and ${SLACK_CALLBACK_PATH}.`)
    }
    return url
  }
  const hubRedirectUri = httpsOrigins[0] ? checkRedirect(`${httpsOrigins[0]}${SLACK_CALLBACK_PATH}`).href : undefined
  const transportOpts = (id: string) => ({ stateDir: join(options.stateDir, `slack-owner-${digest(id)}`), ...(options.fetch ? { fetch: options.fetch } : {}), ...(options.now ? { now: options.now } : {}) })
  const managed = options.brokerOrigin !== undefined, operatorApp = options.oauth !== undefined || managed
  let saved: SavedSlackApp | undefined
  if (!operatorApp && hubRedirectUri) try { saved = loadSlackApp(options.stateDir) } catch { saved = undefined }
  const configFor = (app: SavedSlackApp | undefined): SlackOAuthConfig | undefined => options.oauth ?? (app && hubRedirectUri ? { ...app, redirectUri: hubRedirectUri } : undefined)
  let oauthConfig = configFor(saved), redirect = oauthConfig ? checkRedirect(oauthConfig.redirectUri) : undefined
  const oauthForOwner = (id: string, cfg = oauthConfig) => new HubSlackTransport({ ...transportOpts(id), ...(cfg ? { oauth: cfg } : {}) })
  if (oauthConfig) oauthForOwner('validation-only')
  const http = new SlackHttp(options.fetch ?? ((u, i) => fetch(u, i)), 10_000)
  const broker = options.brokerOrigin && options.brokerEnrollmentToken ? new SlackBroker(options.brokerOrigin, options.brokerEnrollmentToken, options.fetch) : undefined
  const browserSignIn = (): boolean => (managed ? broker !== undefined : redirect !== undefined)
  const appSource = (): 'operator' | 'saved' | 'none' => (operatorApp ? 'operator' : saved ? 'saved' : 'none')
  const db = openHubDatabase(options.databasePath), active = new Set<Promise<unknown>>(), shutdown = new AbortController(), disconnecting = new Set<string>(), epochs = new Map<string, AbortController>()
  type Phase = { kind: 'busy' } | { kind: 'self_hosted'; stateHash: string; binding: string } | { kind: 'managed'; attempt: SlackBrokerAttempt; pollAt: number } | { kind: 'review'; grant: SlackUserGrant }
  type Flow = { owner: string; deviceId: string; sessionId: string; expiresAt: number; abort: AbortController; oauth: HubSlackTransport; timer: ReturnType<typeof setTimeout>; phase: Phase }
  let pending: Flow | undefined, savingApp = false, closing: Promise<void> | undefined
  const now = options.now ?? Date.now, isOwner = (id: string): boolean => !shutdown.signal.aborted && options.isHubOwner(id) === true
  const owner = (p: AuthenticatedContext['principal'], sig?: AbortSignal): UserPrincipal => {
    if (p.kind !== 'user' || !p.hubOwner || !isOwner(p.id)) throw new HubProtocolError('forbidden', 'Only the current Hub owner can access Slack.')
    sig?.throwIfAborted(); return p
  }
  const signalFor = (id: string, caller?: AbortSignal): AbortSignal => {
    let ep = epochs.get(id); if (!ep) epochs.set(id, (ep = new AbortController()))
    return anySig(shutdown.signal, ep.signal, caller)
  }
  const setupDb = () => {
    db.exec('CREATE TABLE IF NOT EXISTS hub_slack_connection (owner_id TEXT PRIMARY KEY, team_id TEXT NOT NULL, user_id TEXT NOT NULL);')
    const q = {
      get: db.prepare<SlackIdentity, [string]>('SELECT team_id AS teamId, user_id AS userId FROM hub_slack_connection WHERE owner_id = ?'),
      ins: db.prepare<void, [string, string, string]>('INSERT INTO hub_slack_connection VALUES (?, ?, ?)'),
      del: db.prepare<void, [string]>('DELETE FROM hub_slack_connection WHERE owner_id = ?'),
    }
    return { q, policy: new SlackPolicy({ db, isHubOwner: isOwner, transportForOwner: (id, approve) => new HubSlackTransport({
      ...transportOpts(id), approvePeer: (peer, op) => isOwner(id) && sameSlackAccount(q.get.get(id) ?? undefined, peer) && approve(peer, op),
    }) }) }
  }
  let q: ReturnType<typeof setupDb>['q'], policy: SlackPolicy
  try { ({ q, policy } = setupDb()) } catch (error) { db.close(); throw error }

  const accountOf = (id: string): SlackIdentity | undefined => q.get.get(id) ?? undefined
  const clearFlow = (f: Flow): void => { clearTimeout(f.timer); f.abort.abort(); if (pending === f) pending = undefined }
  const cancelFlow = (f: Flow): void => { if (f.phase.kind === 'busy') f.abort.abort(); else clearFlow(f) }
  const usable = (f: Flow): boolean => !f.abort.signal.aborted && f.expiresAt > now() && isOwner(f.owner)
  const bound = (ctx: AuthenticatedContext, p: UserPrincipal): Flow | undefined => {
    const f = pending; if (f && !usable(f)) { cancelFlow(f); return undefined }
    return f?.owner === p.id && f.deviceId === p.deviceId && f.sessionId === ctx.browserSessionId ? f : undefined
  }
  const clearRetryable = (ctx: AuthenticatedContext, p: UserPrincipal): void => {
    if (pending && !usable(pending)) cancelFlow(pending)
    if (pending && bound(ctx, p) === pending && pending.phase.kind === 'self_hosted') clearFlow(pending)
  }
  const offRevoked = options.identity.onRevoked(ev => {
    const f = pending
    if (f?.owner === ev.principalId && (ev.deviceId === undefined || f.deviceId === ev.deviceId) && (ev.browserSessionId === undefined || f.sessionId === ev.browserSessionId)) cancelFlow(f)
    if (ev.deviceId === undefined && ev.browserSessionId === undefined) { epochs.get(ev.principalId)?.abort(); epochs.delete(ev.principalId) }
  })
  const track = <T>(p: Promise<T>): Promise<T> => { active.add(p); return p.finally(() => { active.delete(p) }) }
  const status = (ctx: AuthenticatedContext, p: UserPrincipal): Record<string, unknown> => {
    owner(p); const acc = accountOf(p.id), phase = bound(ctx, p)?.phase
    const contacts = acc ? policy.listContacts(p).filter(c => sameSlackAccount(acc, c)) : []
    return {
      configured: true, browser_sign_in: browserSignIn(), app: appSource(), redirect_url: hubRedirectUri ?? null,
      connection: acc ? wireId(acc) : null, pending_identity: phase?.kind === 'review' ? wireId(phase.grant.account) : null,
      contacts: contacts.map(r => ({ team_id: r.teamId, user_id: r.peerId, display_name: r.displayName, mode: r.mode })),
    }
  }
  const review = (f: Flow, grant: SlackUserGrant): void => {
    if (!usable(f) || !team(grant.account.teamId) || !user(grant.account.userId)) throw new SlackTransportError('invalid_state')
    f.phase = { kind: 'review', grant }
  }
  const pollBroker = async (f: Flow, attempt: SlackBrokerAttempt, sockSig?: AbortSignal): Promise<void> => {
    if (!broker) return
    f.phase = { kind: 'busy' }
    const sig = anySig(f.abort.signal, sockSig)
    try {
      const res = await broker.redeem(attempt, sig).catch((err: unknown) => {
        if (!(err instanceof SlackTransportError) || err.code !== 'rate_limited' || !usable(f)) throw err
        f.phase = { kind: 'managed', attempt, pollAt: now() + Math.max(2, err.retryAfterSeconds ?? 2) * 1000 }; return undefined
      })
      sig.throwIfAborted()
      if (res?.status === 'ready') { await f.oauth.verifyGrant(res.grant, sig); sig.throwIfAborted(); review(f, res.grant) }
      else if (res?.status === 'pending' && usable(f)) f.phase = { kind: 'managed', attempt, pollAt: now() + 2000 }
    } finally { if (f.phase.kind === 'busy') clearFlow(f) }
  }
  const peerFor = (id: string, teamId: unknown, peerId: unknown): SlackPeer => {
    if (!team(teamId) || !user(peerId)) throw new HubProtocolError('invalid_request', 'Exact Slack team and user IDs are required.')
    const acc = accountOf(id)
    if (acc?.teamId !== teamId) throw new HubProtocolError('not_found', 'No connected Slack account for this team.')
    if (acc.userId === peerId) throw new HubProtocolError('invalid_request', 'Select a Slack user other than the connected account.')
    return { ...acc, peerId }
  }
  const audit = (ctx: AuthenticatedContext, method: HubSlackMethod, ids: readonly string[] = []): Promise<void> => options.identity.audit({
    actor: ctx.actor, action: method, requestHash: digest(JSON.stringify([method, ...ids])), decision: 'allowed', outcome: 'n/a',
  })

  const handleApp = async (method: 'supervisor.slack.app.save' | 'supervisor.slack.app.create' | 'supervisor.slack.app.remove', ctx: AuthenticatedContext, p: UserPrincipal, params: Readonly<Record<string, unknown>>, sockSig?: AbortSignal) => {
    const isSave = method === 'supervisor.slack.app.save', isCreate = method === 'supervisor.slack.app.create'
    requireKeys(params, ...(isSave ? ['client_id', 'client_secret'] : isCreate ? ['config_token'] : []))
    if (operatorApp) throw new HubProtocolError('conflict', 'This Hub’s Slack sign-in is set by its operator settings.')
    if (!hubRedirectUri) throw new HubProtocolError('unconfigured', 'Slack needs this Hub’s HTTPS address to send you back after signing in, and the Hub has none. Give the Hub a public HTTPS address, then try again.')
    clearRetryable(ctx, p)
    if (pending || savingApp) throw new HubProtocolError('conflict', 'A Slack sign-in is in progress. Finish it or wait for it to expire.')
    const connMsg = `Disconnect your Slack account before ${isSave || isCreate ? 'changing' : 'removing'} its app.`
    const checkDisconnected = () => { if (accountOf(p.id) || disconnecting.has(p.id)) throw new HubProtocolError('conflict', connMsg) }
    checkDisconnected()
    const verifiedRedirect = checkRedirect(hubRedirectUri), configToken = isCreate && typeof params.config_token === 'string' ? params.config_token.trim() : ''
    if (isCreate && !isSlackConfigToken(configToken)) throw new HubProtocolError('invalid_request', 'Paste the Access Token from Your App Configuration Tokens on api.slack.com/apps. It starts with xoxe.xoxp-.')
    let clientId = typeof params.client_id === 'string' ? params.client_id.trim() : '', clientSecret = typeof params.client_secret === 'string' ? params.client_secret.trim() : ''
    if (isSave && (!slackClientValue(clientId) || !slackClientValue(clientSecret))) throw new HubProtocolError('invalid_request', 'Paste the Client ID and Client Secret from your Slack app’s Basic Information page.')
    savingApp = true
    try {
      await audit(ctx, method); owner(p, sockSig)
      if (!isSave && !isCreate) {
        if (pending) throw new HubProtocolError('conflict', connMsg); checkDisconnected()
        try { await removeSlackApp(options.stateDir) } catch { throw new HubProtocolError('unavailable', 'The Hub could not remove the Slack app settings.') }
        saved = undefined; oauthConfig = undefined; redirect = undefined; return status(ctx, p)
      }
      const sig = anySig(shutdown.signal, sockSig)
      if (isCreate) {
        const created = await http.createAppFromManifest(configToken, slackAppManifest(verifiedRedirect.href), sig)
        if (created.kind === 'bad_token') throw new HubProtocolError('invalid_request', 'Slack didn’t accept this configuration token. It may have expired (they last 12 hours). Generate a new one and paste its Access Token.')
        if (created.kind !== 'created' || !slackClientValue(created.clientId) || !slackClientValue(created.clientSecret)) throw new HubProtocolError('unavailable', 'Slack couldn’t create the XERXES app. Try again, or set it up by hand.')
        clientId = created.clientId; clientSecret = created.clientSecret
      }
      const app = { clientId, clientSecret }, config = configFor(app)
      if (!config) throw new SlackTransportError('invalid_state')
      const nextRedirect = checkRedirect(config.redirectUri); oauthForOwner('validation-only', config)
      if (isSave && await http.checkClient(clientId, clientSecret, config.redirectUri, sig) === 'bad_client') {
        throw new HubProtocolError('invalid_request', 'Slack didn’t accept this Client ID and Client Secret. Copy both again from your app’s Basic Information page.')
      }
      owner(p, sig); if (pending) throw new HubProtocolError('conflict', connMsg); checkDisconnected()
      try { await saveSlackApp(options.stateDir, app) } catch { throw new HubProtocolError('unavailable', 'The Hub could not save the Slack app settings.') }
      saved = app; oauthConfig = config; redirect = nextRedirect
    } finally { savingApp = false }
    return status(ctx, p)
  }

  const run = (method: HubSlackMethod): HubMethodHandler => ({ context: ctx, signal: sockSig }, params) => track((async () => {
    const p = owner(ctx.principal, sockSig), id = p.id
    if (method === 'supervisor.slack.status') {
      requireKeys(params); const f = bound(ctx, p)
      if (f?.phase.kind === 'managed' && f.phase.pollAt <= now()) await pollBroker(f, f.phase.attempt, sockSig)
      sockSig?.throwIfAborted(); return status(ctx, p)
    }
    if (method === 'supervisor.slack.connect') {
      requireKeys(params)
      if (managed && !broker) throw new HubProtocolError('unavailable', 'Managed Slack sign-in is unavailable on this Hub.')
      if (!browserSignIn()) throw new HubProtocolError('unconfigured', 'Set up your Slack app first in XERXES → Slack.')
      clearRetryable(ctx, p)
      if (savingApp) throw new HubProtocolError('conflict', 'Slack app setup is in progress. Wait a moment, then try again.')
      if (accountOf(id) || disconnecting.has(id)) throw new HubProtocolError('conflict', 'Disconnect the current Slack account before connecting another.')
      if (pending) throw new HubProtocolError('conflict', 'Slack authorization is already pending. Finish it or wait for it to expire.')
      const f: Flow = { owner: id, deviceId: p.deviceId, sessionId: ctx.browserSessionId, expiresAt: now() + FLOW_TTL_MS,
        abort: new AbortController(), oauth: oauthForOwner(id), phase: { kind: 'busy' }, timer: setTimeout(() => cancelFlow(f), FLOW_TTL_MS) }
      f.timer.unref(); pending = f; const sig = anySig(f.abort.signal, sockSig)
      try {
        await audit(ctx, method); owner(p, sig)
        if (broker) {
          const { authorizeUrl, attempt, pairingCode } = await broker.start(sig)
          if (!usable(f)) throw new SlackTransportError('invalid_state')
          sig.throwIfAborted(); f.phase = { kind: 'managed', attempt, pollAt: now() }
          return { authorize_url: authorizeUrl, expires_at: f.expiresAt, ...(pairingCode === undefined ? {} : { pairing_code: pairingCode }) }
        }
        const binding = randomUUID(), { authorizeUrl } = f.oauth.beginOAuth(binding), state = new URL(authorizeUrl).searchParams.get('state')
        if (!state) throw new SlackTransportError('invalid_state')
        f.phase = { kind: 'self_hosted', stateHash: digest(state), binding }; return { authorize_url: authorizeUrl }
      } finally { if (f.phase.kind === 'busy') clearFlow(f) }
    }
    if (method === 'supervisor.slack.app.save' || method === 'supervisor.slack.app.create' || method === 'supervisor.slack.app.remove') return handleApp(method, ctx, p, params, sockSig)
    if (method === 'supervisor.slack.confirm_connection' || method === 'supervisor.slack.disconnect') {
      requireKeys(params, 'team_id', 'user_id')
      if (!team(params.team_id) || !user(params.user_id)) throw new HubProtocolError('invalid_request', 'Exact Slack account IDs are required.')
      const acc: SlackIdentity = { teamId: params.team_id, userId: params.user_id }
      if (method === 'supervisor.slack.disconnect') {
        await audit(ctx, method, [acc.teamId, acc.userId]); owner(p, sockSig)
        if (!sameSlackAccount(accountOf(id), acc) || disconnecting.has(id)) throw new HubProtocolError('not_found', 'No matching connected Slack account.')
        disconnecting.add(id)
        try {
          db.transaction(() => { for (const c of policy.listContacts(p)) if (sameSlackAccount(acc, c)) policy.removeContact(p, c); q.del.run(id) }).immediate()
          epochs.get(id)?.abort(); epochs.delete(id); await oauthForOwner(id).disconnect(acc)
        } finally { disconnecting.delete(id) }
        return status(ctx, p)
      }
      const f = bound(ctx, p)
      if (f?.phase.kind !== 'review' || !sameSlackAccount(f.phase.grant.account, acc)) throw new HubProtocolError('not_found', 'No matching Slack account is awaiting confirmation on this device.')
      const { grant } = f.phase, sig = anySig(f.abort.signal, sockSig); f.phase = { kind: 'busy' }; let persisted = false
      try {
        await audit(ctx, method, [acc.teamId, acc.userId]); owner(p, sig)
        if (!usable(f) || accountOf(id)) throw new SlackTransportError('invalid_state')
        await f.oauth.saveGrant(grant, sig); persisted = true; owner(p, sig)
        if (!usable(f)) throw new SlackTransportError('invalid_state')
        q.ins.run(id, acc.teamId, acc.userId)
      } catch (error) { if (persisted) await f.oauth.disconnect(acc); throw error } finally { clearFlow(f) }
      return status(ctx, p)
    }
    const extra = method === 'supervisor.slack.contact.mode' ? ['mode'] : method === 'supervisor.slack.draft.send' ? ['draft_id', 'text'] : []
    requireKeys(params, 'team_id', 'user_id', ...extra)
    const peer = peerFor(id, params.team_id, params.user_id), sig = signalFor(id, sockSig)
    if (method === 'supervisor.slack.contact.lookup') {
      const profile = await policy.lookupContact(p, peer, sig); owner(p, sig)
      return { identity: { team_id: peer.teamId, user_id: profile.userId, display_name: profile.displayName } }
    }
    if (method === 'supervisor.slack.dm.open') { await policy.poll(id, peer, sig); owner(p, sig); return dmToWire(policy.readInbox(p, peer)) }
    const { mode, text } = params, draftId = method === 'supervisor.slack.draft.send' ? readId(params.draft_id, 'draft_id') : undefined
    if (method === 'supervisor.slack.contact.mode' && mode !== 'draft' && mode !== 'auto') throw new HubProtocolError('invalid_request', 'Invalid Slack contact mode.')
    await audit(ctx, method, [peer.teamId, peer.userId, peer.peerId, ...(draftId === undefined ? [] : [draftId]), ...(typeof mode === 'string' ? [mode] : [])])
    owner(p, sig)
    if (method === 'supervisor.slack.contact.confirm') await policy.confirmContact(p, peer, sig)
    else if (method === 'supervisor.slack.contact.remove') policy.removeContact(p, peer)
    else if (method === 'supervisor.slack.contact.mode' && (mode === 'auto' || mode === 'draft')) policy.setContactMode(p, peer, mode)
    else if (method === 'supervisor.slack.draft.send') {
      if (draftId === undefined || typeof text !== 'string') throw new HubProtocolError('invalid_request', 'Exact reviewed Slack text is required.')
      const res = await policy.sendDraft(p, peer, { draftId, text }, sig); owner(p, sig)
      if (res.state !== 'sent') throw new HubProtocolError('conflict', 'Slack delivery could not be confirmed. Check the DM before taking further action.')
      return dmToWire(policy.readInbox(p, peer))
    }
    return status(ctx, p)
  })().catch((error: unknown) => { throw rpcError(error) }))

  const callback = async (request: Request): Promise<Response> => {
    const reply = (code: number, text: string, allow?: string): Response => new Response(text, {
      status: code, headers: { 'content-type': 'text/plain; charset=utf-8', 'cache-control': 'no-store', 'referrer-policy': 'no-referrer', ...(allow ? { allow } : {}) },
    })
    if (!redirect || shutdown.signal.aborted || request.headers.get('host') !== redirect.host) return reply(404, 'Not found.')
    if (request.method !== 'GET') return reply(405, 'Method not allowed.', 'GET')
    const f = pending, url = new URL(request.url)
    if (url.pathname !== SLACK_CALLBACK_PATH) return reply(404, 'Not found.')
    const states = url.searchParams.getAll('state'), state = states[0]
    if (!f || f.phase.kind !== 'self_hosted' || states.length !== 1 || !state || !/^[A-Za-z0-9_-]{43}$/u.test(state)
      || digest(state) !== f.phase.stateHash || !usable(f)) return reply(400, 'Invalid or expired Slack authorization. Return to Xerxes.')
    const { binding } = f.phase; f.phase = { kind: 'busy' }
    try {
      const codes = url.searchParams.getAll('code'), errors = url.searchParams.getAll('error')
      review(f, await f.oauth.verifyOAuth(binding, { state, ...(codes.length === 1 && errors.length === 0 && codes[0] !== undefined ? { code: codes[0] } : { error: 'denied' }) }, f.abort.signal))
      return reply(200, 'Return to Xerxes to verify and confirm your Slack account.')
    } catch { return reply(400, 'Slack authorization did not complete. Return to Xerxes.') } finally { if (f.phase.kind === 'busy') clearFlow(f) }
  }

  return {
    handlers: Object.fromEntries(SLACK_METHODS.map(m => [m, run(m)])) as Record<HubSlackMethod, HubMethodHandler>,
    tools: {
      isOwner: id => isOwner(id) && accountOf(id) !== undefined,
      contacts: id => { if (!isOwner(id)) throw new Error('Hub owner required.'); const acc = accountOf(id); return acc ? policy.contactsForPoll(id).filter(r => sameSlackAccount(acc, r)) : [] },
      prepare: (id, target, text, signal, requestId) => track((async () => {
        if (!isOwner(id)) throw new Error('Hub owner required.')
        const turn = policy.supervisorContext({ kind: 'agent', id: SUPERVISOR_PRINCIPAL_ID, displayName: SUPERVISOR_DISPLAY_NAME, onBehalfOf: id }, id, peerFor(id, target.teamId, target.peerId))
        const res = await policy.reply(turn, { requestId, text }, signalFor(id, signal))
        if (res.state === 'pending') return 'drafted' as const
        if (res.state === 'sent') return 'sent' as const
        throw new Error('Slack delivery is uncertain.')
      })()),
    },
    callback: request => track(callback(request)),
    close: () => closing ??= (async () => { shutdown.abort(); offRevoked(); if (pending) clearFlow(pending); await Promise.allSettled(active); db.close() })(),
  }
}
