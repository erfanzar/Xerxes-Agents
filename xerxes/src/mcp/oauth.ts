// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomBytes } from 'node:crypto'

import { base64Url, type OAuthFetch } from '../auth/oauthFlows.js'
import { ClientError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'

export type { OAuthFetch }

const DEFAULT_REDIRECT_URI = 'http://127.0.0.1:5454/callback', PKCE_RANDOM_BYTES = 96

export interface OAuthConfig {
  readonly clientSecret?: string
  readonly authorizeUrl: string; readonly clientId: string; readonly redirectUri?: string
  readonly scopes?: readonly string[]; readonly tokenUrl: string; readonly allowInsecureLoopback?: boolean
}
export interface OAuthTokenInit { readonly accessToken: string; readonly expiresAt?: number; readonly refreshToken?: string; readonly scopes?: readonly string[]; readonly tokenType?: string }
export interface OAuthTokenRecord { readonly access_token: string; readonly expires_at: number | null; readonly refresh_token: string | null; readonly scopes: readonly string[]; readonly token_type: string }
export interface OAuthFetchOptions { readonly fetchImplementation?: OAuthFetch; readonly now?: () => number; readonly signal?: AbortSignal }
export interface OAuthPkceOptions { readonly verifier?: string }
export interface OAuthPkcePair { readonly challenge: string; readonly verifier: string }

export class OAuthError extends ClientError {
  readonly status: number | undefined
  constructor(message: string, status?: number, cause: unknown = undefined) {
    super('oauth', message, cause, status === undefined ? {} : { status }); this.status = status
  }
}

export class OAuthToken {
  readonly accessToken: string
  readonly expiresAt: number | undefined
  readonly refreshToken: string | undefined
  readonly scopes: readonly string[]
  readonly tokenType: string

  constructor(input: OAuthTokenInit) {
    if (!input.accessToken) throw new OAuthError('accessToken must not be empty')
    const tokenType = input.tokenType ?? 'Bearer'
    if (!tokenType) throw new OAuthError('tokenType must not be empty')
    if (input.expiresAt !== undefined && !Number.isFinite(input.expiresAt)) throw new OAuthError('expiresAt must be a finite epoch timestamp')
    this.accessToken = input.accessToken; this.refreshToken = input.refreshToken; this.tokenType = tokenType
    this.expiresAt = input.expiresAt; this.scopes = Object.freeze([...(input.scopes ?? [])])
  }

  isExpired(skewSeconds = 30, now = Date.now() / 1000): boolean { return this.expiresAt !== undefined && now >= this.expiresAt - skewSeconds }
  toRecord(): OAuthTokenRecord { return { access_token: this.accessToken, refresh_token: this.refreshToken ?? null, token_type: this.tokenType, expires_at: this.expiresAt ?? null, scopes: [...this.scopes] } }
  toJSON(): OAuthTokenRecord { return this.toRecord() }

  static fromResponse(payload: unknown, now = Date.now() / 1000): OAuthToken {
    const rec = reqObj(payload, 'OAuth token response must be a JSON object')
    const accessToken = reqStr(rec, 'access_token'), expiresIn = optNum(rec.expires_in, 'expires_in')
    const refreshToken = optStr(rec.refresh_token, 'refresh_token'), tokenType = optStr(rec.token_type, 'token_type')
    if (rec.scope !== undefined && typeof rec.scope !== 'string') throw new OAuthError('OAuth token response field scope must be a string')
    return new OAuthToken({
      accessToken, ...(refreshToken === undefined ? {} : { refreshToken }), ...(tokenType === undefined ? {} : { tokenType }),
      ...(expiresIn === undefined ? {} : { expiresAt: now + expiresIn }), ...(rec.scope ? { scopes: rec.scope.split(/\s+/).filter(Boolean) } : {}),
    })
  }

  static fromRecord(payload: unknown): OAuthToken {
    const rec = reqObj(payload, 'OAuth credential record must be a JSON object')
    const accessToken = reqStr(rec, 'access_token'), refreshToken = optStr(rec.refresh_token, 'refresh_token')
    const tokenType = rec.token_type === undefined ? 'Bearer' : reqStr(rec, 'token_type')
    const expiresAt = optNum(rec.expires_at, 'expires_at')
    if (rec.scopes !== undefined && rec.scopes !== null && (!Array.isArray(rec.scopes) || rec.scopes.some(i => typeof i !== 'string'))) {
      throw new OAuthError('OAuth credential field scopes must be a string array')
    }
    return new OAuthToken({
      accessToken, ...(refreshToken === undefined ? {} : { refreshToken }), tokenType,
      ...(expiresAt === undefined ? {} : { expiresAt }), scopes: (rec.scopes as string[] | undefined) ?? [],
    })
  }
}

export function generatePkcePair(options: OAuthPkceOptions = {}): OAuthPkcePair {
  const verifier = options.verifier ?? base64Url(randomBytes(PKCE_RANDOM_BYTES))
  return { verifier, challenge: pkceChallenge(verifier) }
}

export function pkceChallenge(verifier: string): string {
  if (!verifier || !/^[\x20-\x7e]+$/.test(verifier)) throw new OAuthError('PKCE verifier must be a non-empty ASCII string')
  return base64Url(createHash('sha256').update(verifier, 'ascii').digest())
}

export function buildAuthorizeUrl(config: OAuthConfig, options: { readonly codeChallenge: string; readonly state: string }): string {
  const c = resolveConfig(config)
  if (!options.state) throw new OAuthError('OAuth state must not be empty')
  if (!options.codeChallenge) throw new OAuthError('OAuth code challenge must not be empty')
  const url = new URL(c.authorizeUrl)
  for (const [k, v] of [['response_type', 'code'], ['client_id', c.clientId], ['redirect_uri', c.redirectUri], ['state', options.state], ['code_challenge', options.codeChallenge], ['code_challenge_method', 'S256']] as const) url.searchParams.set(k, v)
  if (c.scopes.length) url.searchParams.set('scope', c.scopes.join(' ')); else url.searchParams.delete('scope')
  return url.toString()
}

export async function exchangeCode(config: OAuthConfig, options: OAuthFetchOptions & { readonly code: string; readonly codeVerifier: string }): Promise<OAuthToken> {
  const c = resolveConfig(config)
  if (!options.code) throw new OAuthError('OAuth authorization code must not be empty')
  if (!options.codeVerifier) throw new OAuthError('OAuth PKCE verifier must not be empty')
  return OAuthToken.fromResponse(await requestToken(c, {
    grant_type: 'authorization_code', code: options.code, redirect_uri: c.redirectUri, client_id: c.clientId, code_verifier: options.codeVerifier,
  }, options), options.now?.())
}

export async function refreshToken(config: OAuthConfig, token: OAuthToken, options: OAuthFetchOptions = {}): Promise<OAuthToken> {
  const c = resolveConfig(config)
  if (!token.refreshToken) throw new OAuthError('no refreshToken available')
  const refreshed = OAuthToken.fromResponse(await requestToken(c, { grant_type: 'refresh_token', refresh_token: token.refreshToken, client_id: c.clientId }, options), options.now?.())
  if (refreshed.refreshToken && refreshed.scopes.length > 0) return refreshed
  return new OAuthToken({
    accessToken: refreshed.accessToken, refreshToken: refreshed.refreshToken ?? token.refreshToken, tokenType: refreshed.tokenType,
    ...(refreshed.expiresAt === undefined ? {} : { expiresAt: refreshed.expiresAt }), scopes: refreshed.scopes.length > 0 ? refreshed.scopes : token.scopes,
  })
}

interface ResolvedOAuthConfig { readonly authorizeUrl: string; readonly clientId: string; readonly clientSecret?: string; readonly redirectUri: string; readonly scopes: readonly string[]; readonly tokenUrl: string }

function resolveConfig(config: OAuthConfig): ResolvedOAuthConfig {
  if (!config.clientId) throw new OAuthError('OAuth clientId must not be empty')
  if (!config.authorizeUrl) throw new OAuthError('OAuth authorizeUrl must not be empty')
  if (!config.tokenUrl) throw new OAuthError('OAuth tokenUrl must not be empty')
  const lb = config.allowInsecureLoopback === true
  return {
    ...(config.clientSecret ? { clientSecret: config.clientSecret } : {}),
    clientId: config.clientId, authorizeUrl: secureEndpoint(config.authorizeUrl, 'authorizeUrl', lb),
    tokenUrl: secureEndpoint(config.tokenUrl, 'tokenUrl', lb), redirectUri: config.redirectUri ?? DEFAULT_REDIRECT_URI,
    scopes: Object.freeze([...(config.scopes ?? [])]),
  }
}

function secureEndpoint(value: string, field: 'authorizeUrl' | 'tokenUrl', allowLoopback: boolean): string {
  let url: URL
  try { url = new URL(value) } catch (e) { throw new OAuthError(`OAuth ${field} must be an absolute URL`, undefined, e) }
  if (url.protocol === 'https:') return url.toString()
  const host = url.hostname.toLowerCase().replace(/^\[|\]$/g, '')
  if (url.protocol === 'http:' && allowLoopback && (host === 'localhost' || host === '127.0.0.1' || host === '::1')) return url.toString()
  throw new OAuthError(`OAuth ${field} must use HTTPS${allowLoopback ? ' or HTTP on a loopback host' : ''}`)
}

async function requestToken(config: ResolvedOAuthConfig, fields: Readonly<Record<string, string>>, options: OAuthFetchOptions): Promise<Record<string, unknown>> {
  let res: Response
  try {
    res = await (options.fetchImplementation ?? fetch)(config.tokenUrl, {
      method: 'POST', headers: { Accept: 'application/json', 'Content-Type': 'application/x-www-form-urlencoded' },
      body: new URLSearchParams(config.clientSecret ? { ...fields, client_secret: config.clientSecret } : fields).toString(),
      redirect: 'manual', ...(options.signal ? { signal: options.signal } : {}),
    })
  } catch (e) { throw new OAuthError('OAuth token request failed', undefined, e) }
  if (!res.ok) throw new OAuthError(`OAuth token request failed with HTTP ${res.status}`, res.status)
  let body: string
  try { body = await res.text() } catch (e) { throw new OAuthError('OAuth token response could not be read', res.status, e) }
  const trimmed = body.trim()
  if (!trimmed) throw new OAuthError('OAuth token response was empty')
  if (res.headers.get('content-type')?.toLowerCase().includes('application/json') || trimmed.startsWith('{')) {
    try { return reqObj(JSON.parse(trimmed), 'OAuth token response must be a JSON object') }
    catch (e) { if (e instanceof OAuthError) throw e; throw new OAuthError('OAuth token response was not valid JSON', undefined, e) }
  }
  return Object.fromEntries(new URLSearchParams(trimmed))
}

const reqObj = (v: unknown, msg: string): Record<string, unknown> => { if (!isRecord(v)) throw new OAuthError(msg); return v }
const reqStr = (rec: Record<string, unknown>, k: string): string => { const v = rec[k]; if (typeof v !== 'string' || !v) throw new OAuthError(`OAuth token response missing required ${k}`); return v }
const optStr = (v: unknown, k: string): string | undefined => { if (v === undefined || v === null) return undefined; if (typeof v !== 'string') throw new OAuthError(`OAuth token response field ${k} must be a string`); return v }
const optNum = (v: unknown, k: string): number | undefined => {
  if (v === undefined || v === null) return undefined
  const n = typeof v === 'number' ? v : typeof v === 'string' ? Number(v) : Number.NaN
  if (!Number.isFinite(n)) throw new OAuthError(`OAuth token response field ${k} must be a finite number`)
  return n
}
