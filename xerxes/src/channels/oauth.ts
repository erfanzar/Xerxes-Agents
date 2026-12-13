// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomBytes } from 'node:crypto'

import { CredentialStorage, defaultCredentialStorage } from '../auth/storage.js'
import { OAuthError, OAuthToken, type OAuthFetch } from '../mcp/oauth.js'
import { isRecord } from './webhookRelay.js'

const DEFAULT_INSTALL_ID = 'default'
const RESERVED_PARAMS = new Set(['client_id', 'redirect_uri', 'response_type', 'scope', 'state'])

export interface ChannelOAuthProvider {
  readonly authorizeUrl: string; readonly clientId: string; readonly clientSecret?: string
  readonly extraAuthorizeParams?: Readonly<Record<string, string>>; readonly name: string
  readonly redirectUri: string; readonly scopes?: readonly string[]; readonly tokenUrl: string
}
export interface ChannelOAuthTokenStore { load(key: string): Promise<OAuthToken | undefined>; save(key: string, token: OAuthToken): Promise<void> }
export interface ChannelOAuthClientOptions {
  readonly fetchImplementation?: OAuthFetch; readonly now?: () => number; readonly refreshSkewSeconds?: number
  readonly stateGenerator?: () => string; readonly stateTtlSeconds?: number; readonly storage?: ChannelOAuthTokenStore
}
export interface ChannelAuthorizeContext { readonly state: string; readonly url: string }
export interface CompleteChannelAuthorizeOptions { readonly code: string; readonly installId?: string; readonly state: string }

export class ChannelOAuthStateError extends OAuthError {
  constructor(message: string) { super(message); this.name = 'ChannelOAuthStateError' }
}

/** OAuth authorization-code client with per-installation storage, one-time state, and coalesced refresh. */
export class ChannelOAuthClient {
  readonly provider: ChannelOAuthProvider
  private readonly fetchImplementation: OAuthFetch
  private readonly now: () => number
  private readonly refreshLocks = new Map<string, Promise<OAuthToken>>()
  private readonly refreshSkewSeconds: number
  private readonly stateGenerator: () => string
  private readonly states = new Map<string, number>()
  private readonly stateTtlSeconds: number
  private readonly storage: ChannelOAuthTokenStore

  constructor(provider: ChannelOAuthProvider, options: ChannelOAuthClientOptions = {}) {
    this.provider = normalizeProvider(provider)
    this.fetchImplementation = options.fetchImplementation ?? fetch
    this.now = options.now ?? (() => Date.now() / 1000)
    this.refreshSkewSeconds = positiveFinite(options.refreshSkewSeconds ?? 60, 'refreshSkewSeconds')
    this.stateGenerator = options.stateGenerator ?? (() => Buffer.from(randomBytes(24)).toString('base64url'))
    this.stateTtlSeconds = positiveFinite(options.stateTtlSeconds ?? 600, 'stateTtlSeconds')
    this.storage = options.storage ?? credentialChannelOAuthStore()
  }

  beginAuthorize(): ChannelAuthorizeContext {
    const state = this.issueState(), url = new URL(this.provider.authorizeUrl)
    url.searchParams.set('response_type', 'code')
    url.searchParams.set('client_id', this.provider.clientId)
    url.searchParams.set('redirect_uri', this.provider.redirectUri)
    url.searchParams.set('state', state)
    if (this.provider.scopes?.length) url.searchParams.set('scope', this.provider.scopes.join(' '))
    for (const [k, v] of Object.entries(this.provider.extraAuthorizeParams ?? {})) url.searchParams.set(k, v)
    return Object.freeze({ state, url: url.toString() })
  }

  async completeAuthorize(options: CompleteChannelAuthorizeOptions): Promise<OAuthToken> {
    const issuedAt = this.states.get(options.state)
    this.states.delete(options.state)
    this.pruneStates()
    if (issuedAt === undefined || this.now() - issuedAt > this.stateTtlSeconds) {
      throw new ChannelOAuthStateError('OAuth callback state is invalid, expired, or already consumed')
    }
    if (!options.code.trim()) throw new OAuthError('OAuth authorization code must not be empty')
    const installId = reqId(options.installId ?? DEFAULT_INSTALL_ID, 'installId')
    const token = await this.requestToken({
      client_id: this.provider.clientId, code: options.code, grant_type: 'authorization_code', redirect_uri: this.provider.redirectUri,
      ...(this.provider.clientSecret ? { client_secret: this.provider.clientSecret } : {}),
    })
    await this.storage.save(channelOAuthStorageKey(this.provider.name, installId), token)
    return token
  }

  async getToken(installId = DEFAULT_INSTALL_ID): Promise<OAuthToken | undefined> {
    return this.storage.load(channelOAuthStorageKey(this.provider.name, reqId(installId, 'installId')))
  }

  async getValidToken(installId = DEFAULT_INSTALL_ID): Promise<OAuthToken | undefined> {
    const id = reqId(installId, 'installId'), token = await this.getToken(id)
    if (!token || !token.isExpired(this.refreshSkewSeconds, this.now())) return token
    try { return await this.refresh(id) } catch { return undefined }
  }

  async refresh(installId = DEFAULT_INSTALL_ID): Promise<OAuthToken> {
    const id = reqId(installId, 'installId'), active = this.refreshLocks.get(id)
    if (active) return active
    const pending = this.refreshStored(id)
    this.refreshLocks.set(id, pending)
    try { return await pending } finally { if (this.refreshLocks.get(id) === pending) this.refreshLocks.delete(id) }
  }

  private issueState(): string {
    this.pruneStates()
    for (let i = 0; i < 8; i += 1) {
      const s = this.stateGenerator()
      if (!s || !s.trim()) throw new OAuthError('OAuth state generator returned an empty state')
      if (!this.states.has(s)) { this.states.set(s, this.now()); return s }
    }
    throw new OAuthError('OAuth state generator repeatedly returned an existing state')
  }

  private pruneStates(): void {
    const cutoff = this.now() - this.stateTtlSeconds
    for (const [s, at] of this.states) if (at < cutoff) this.states.delete(s)
  }

  private async refreshStored(installId: string): Promise<OAuthToken> {
    const cur = await this.getToken(installId)
    if (!cur) throw new OAuthError('No OAuth token is stored for this channel installation')
    if (!cur.isExpired(this.refreshSkewSeconds, this.now())) return cur
    if (!cur.refreshToken) throw new OAuthError('No OAuth refresh token is available; reauthorize this channel installation')
    const refreshed = await this.requestToken({
      client_id: this.provider.clientId, grant_type: 'refresh_token', refresh_token: cur.refreshToken,
      ...(this.provider.clientSecret ? { client_secret: this.provider.clientSecret } : {}),
    })
    const token = refreshed.refreshToken
      ? refreshed
      : new OAuthToken({
          accessToken: refreshed.accessToken, ...(refreshed.expiresAt === undefined ? {} : { expiresAt: refreshed.expiresAt }),
          refreshToken: cur.refreshToken, scopes: refreshed.scopes, tokenType: refreshed.tokenType,
        })
    await this.storage.save(channelOAuthStorageKey(this.provider.name, installId), token)
    return token
  }

  private async requestToken(fields: Readonly<Record<string, string>>): Promise<OAuthToken> {
    let res: Response
    try {
      res = await this.fetchImplementation(this.provider.tokenUrl, {
        body: new URLSearchParams(fields).toString(),
        headers: { Accept: 'application/json', 'Content-Type': 'application/x-www-form-urlencoded' }, method: 'POST',
      })
    } catch (error) { throw new OAuthError('OAuth token request failed', undefined, error) }
    if (!res.ok) throw new OAuthError(`OAuth token request failed with HTTP ${res.status}`, res.status)
    let body: string
    try { body = await res.text() } catch (error) { throw new OAuthError('OAuth token response could not be read', res.status, error) }
    return tokenFromPayload(parsePayload(body, res.headers.get('content-type')), this.now())
  }
}

export const credentialChannelOAuthStore = (credentials: CredentialStorage = defaultCredentialStorage()): ChannelOAuthTokenStore =>
  Object.freeze({ load: (key: string) => credentials.load(key), save: async (key: string, token: OAuthToken) => { await credentials.save(key, token) } })

export const channelOAuthStorageKey = (providerName: string, installId = DEFAULT_INSTALL_ID): string =>
  `channel-oauth.${digest(reqId(providerName, 'provider name'))}.${digest(reqId(installId, 'installId'))}`

function normalizeProvider(p: ChannelOAuthProvider): ChannelOAuthProvider {
  let extra: Readonly<Record<string, string>> | undefined
  if (p.extraAuthorizeParams !== undefined) {
    const out: Record<string, string> = {}
    for (const [k, v] of Object.entries(p.extraAuthorizeParams)) {
      const key = reqId(k, 'OAuth authorize parameter name')
      if (RESERVED_PARAMS.has(key)) throw new OAuthError(`OAuth authorize parameter ${key} is controlled by ChannelOAuthClient`)
      if (typeof v !== 'string' || v.includes('\r') || v.includes('\n')) throw new OAuthError(`OAuth authorize parameter ${key} must be a newline-free string`)
      out[key] = v
    }
    extra = Object.freeze(out)
  }
  return Object.freeze({
    authorizeUrl: checkedUrl(p.authorizeUrl, 'authorizeUrl', true), clientId: reqId(p.clientId, 'clientId'),
    ...(p.clientSecret === undefined ? {} : { clientSecret: p.clientSecret }),
    ...(extra === undefined ? {} : { extraAuthorizeParams: extra }),
    name: reqId(p.name, 'provider name'), redirectUri: checkedUrl(p.redirectUri, 'redirectUri', false),
    scopes: Object.freeze((p.scopes ?? []).map(s => reqId(s, 'OAuth scope'))),
    tokenUrl: checkedUrl(p.tokenUrl, 'tokenUrl', true),
  })
}

function tokenFromPayload(p: Record<string, unknown>, now: number): OAuthToken {
  const nested = isRecord(p.authed_user) ? p.authed_user : undefined
  const accessToken = (typeof p.access_token === 'string' && p.access_token) || (typeof nested?.access_token === 'string' && nested.access_token) || ''
  if (!accessToken) throw new OAuthError('OAuth token response missing access_token')
  const rawExp = p.expires_in
  const expiresIn = rawExp === undefined || rawExp === null ? undefined
    : typeof rawExp === 'number' ? rawExp : typeof rawExp === 'string' ? Number(rawExp) : Number.NaN
  if (expiresIn !== undefined && (!Number.isFinite(expiresIn) || expiresIn < 0)) {
    throw new OAuthError(Number.isFinite(expiresIn) ? 'OAuth token response field expires_in must not be negative' : 'OAuth token response field expires_in must be a finite number')
  }
  const optStr = (v: unknown, f: string): string | undefined => {
    if (v === undefined || v === null) return undefined
    if (typeof v !== 'string') throw new OAuthError(`OAuth token response field ${f} must be a string`)
    return v
  }
  const rawScope = p.scope ?? p.scopes
  const scopes = rawScope === undefined || rawScope === null || rawScope === '' ? []
    : typeof rawScope === 'string' ? rawScope.split(/\s+/).filter(Boolean)
    : Array.isArray(rawScope) && rawScope.every(v => typeof v === 'string') ? rawScope
    : (() => { throw new OAuthError('OAuth token response scopes must be a string or string array') })()
  const refreshToken = optStr(p.refresh_token, 'refresh_token'), tokenType = optStr(p.token_type, 'token_type')
  return new OAuthToken({
    accessToken, ...(expiresIn === undefined ? {} : { expiresAt: now + expiresIn }),
    ...(refreshToken === undefined ? {} : { refreshToken }), scopes, ...(tokenType === undefined ? {} : { tokenType }),
  })
}

function parsePayload(body: string, contentType: string | null): Record<string, unknown> {
  const trimmed = body.trim()
  if (!trimmed) throw new OAuthError('OAuth token response was empty')
  if (contentType?.toLowerCase().includes('application/json') || trimmed.startsWith('{')) {
    let parsed: unknown
    try { parsed = JSON.parse(trimmed) } catch (e) { throw new OAuthError('OAuth token response was not valid JSON', undefined, e) }
    if (!isRecord(parsed)) throw new OAuthError('OAuth token response must be a JSON object')
    return parsed
  }
  return Object.fromEntries(new URLSearchParams(trimmed))
}

function reqId(value: string, field: string): string { const n = value.trim(); if (!n) throw new OAuthError(`${field} must not be empty`); return n }
function checkedUrl(value: string, field: string, httpsOnly: boolean): string {
  let u: URL; try { u = new URL(value) } catch (e) { throw new OAuthError(`${field} must be an absolute URL`, undefined, e) }
  if (httpsOnly && u.protocol !== 'https:') throw new OAuthError(`${field} must use HTTPS`)
  return u.toString()
}
function positiveFinite(value: number, field: string): number {
  if (!Number.isFinite(value) || value <= 0) throw new OAuthError(`${field} must be a positive finite number`)
  return value
}
const digest = (v: string): string => createHash('sha256').update(v, 'utf8').digest('base64url').slice(0, 32)
