// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomBytes, timingSafeEqual } from 'node:crypto'

import { requireSkillText, skillJsonObject, type SkillFetch } from '../http.js'

export const GOOGLE_WORKSPACE_SCOPES = [
  'https://www.googleapis.com/auth/gmail.readonly', 'https://www.googleapis.com/auth/gmail.send',
  'https://www.googleapis.com/auth/gmail.modify', 'https://www.googleapis.com/auth/calendar',
  'https://www.googleapis.com/auth/drive.readonly', 'https://www.googleapis.com/auth/contacts.readonly',
  'https://www.googleapis.com/auth/spreadsheets', 'https://www.googleapis.com/auth/documents.readonly',
] as const

export const GOOGLE_AUTHORIZATION_ENDPOINT = 'https://accounts.google.com/o/oauth2/v2/auth'
export const GOOGLE_TOKEN_ENDPOINT = 'https://oauth2.googleapis.com/token'
export const GOOGLE_REVOCATION_ENDPOINT = 'https://oauth2.googleapis.com/revoke'

const HTTP_URL_RE = /^https?:\/\//i
const PRINTABLE_ASCII_RE = /^[\x20-\x7e]+$/

export interface GoogleWorkspaceToken { readonly accessToken: string; readonly expiresAt?: number; readonly refreshToken?: string; readonly scopes: readonly string[]; readonly tokenType: string }
export interface GooglePendingAuthorization { readonly codeVerifier: string; readonly createdAt: number; readonly redirectUri: string; readonly state: string }
export interface GoogleWorkspaceAuthorizationStorage {
  loadPendingAuthorization(): Promise<GooglePendingAuthorization | undefined>
  loadToken(): Promise<GoogleWorkspaceToken | undefined>
  removePendingAuthorization(): Promise<void>
  removeToken(): Promise<void>
  savePendingAuthorization(pending: GooglePendingAuthorization): Promise<void>
  saveToken(token: GoogleWorkspaceToken): Promise<void>
}
export interface GoogleAuthorizationBrowser { open(url: string): Promise<void> }
export interface GoogleWorkspaceOAuthConfig {
  readonly authorizationEndpoint?: string; readonly clientId: string; readonly clientSecret?: string
  readonly redirectUri: string; readonly revocationEndpoint?: string; readonly scopes?: readonly string[]; readonly tokenEndpoint?: string
}
export interface GoogleWorkspaceOAuthClientOptions {
  readonly browser?: GoogleAuthorizationBrowser; readonly fetchImplementation: SkillFetch
  readonly now?: () => number; readonly randomBytes?: (size: number) => Uint8Array; readonly storage: GoogleWorkspaceAuthorizationStorage
}
export interface GoogleAuthorizationRequest { readonly codeVerifier: string; readonly state: string; readonly url: string }
export interface GoogleAuthorizationStatus { readonly missingScopes: readonly string[]; readonly state: 'authorized' | 'expired' | 'missing' | 'partial' }
export interface GoogleOAuthClientSecretEntry { readonly auth_uri?: unknown; readonly client_id?: unknown; readonly client_secret?: unknown; readonly token_uri?: unknown }
export interface GoogleOAuthClientSecretDocument { readonly installed?: GoogleOAuthClientSecretEntry; readonly web?: GoogleOAuthClientSecretEntry }

export class GoogleWorkspaceAuthorizationError extends Error {
  constructor(message: string, options: { readonly cause?: unknown } = {}) { super(message, options); this.name = 'GoogleWorkspaceAuthorizationError' }
}

const authError = (message: string, cause?: unknown): GoogleWorkspaceAuthorizationError =>
  new GoogleWorkspaceAuthorizationError(message, cause === undefined ? {} : { cause })

export class GoogleWorkspaceOAuthClient {
  private readonly config: NormalizedOAuthConfig
  private readonly now: () => number
  private readonly randomBytes: (size: number) => Uint8Array

  constructor(config: GoogleWorkspaceOAuthConfig, private readonly opts: GoogleWorkspaceOAuthClientOptions) {
    this.config = normalizeConfig(config)
    this.now = opts.now ?? (() => Date.now() / 1_000)
    this.randomBytes = opts.randomBytes ?? randomBytes
  }

  async beginAuthorization(options: { readonly openBrowser?: boolean } = {}): Promise<GoogleAuthorizationRequest> {
    const codeVerifier = Buffer.from(this.randomBytes(48)).toString('base64url')
    const state = Buffer.from(this.randomBytes(24)).toString('base64url')
    if (!codeVerifier || !state) throw authError('could not generate OAuth PKCE state')
    const pending: GooglePendingAuthorization = { codeVerifier, createdAt: this.now(), redirectUri: this.config.redirectUri, state }
    await this.opts.storage.savePendingAuthorization(pending)
    const url = this.authorizationUrl(pending)
    if (options.openBrowser === true) {
      if (!this.opts.browser) throw authError('a browser adapter is required to open authorization URLs')
      await this.opts.browser.open(url)
    }
    return { codeVerifier, state, url }
  }

  async completeAuthorization(callbackOrCode: string, signal?: AbortSignal): Promise<GoogleWorkspaceToken> {
    const pending = await this.opts.storage.loadPendingAuthorization()
    if (!pending) throw authError('no pending Google OAuth authorization exists; start authorization again')
    const callback = parseAuthorizationCallback(callbackOrCode), trimmed = callbackOrCode.trim(), isUrl = HTTP_URL_RE.test(trimmed)
    if (isUrl) {
      const cbUrl = new URL(trimmed), expected = new URL(pending.redirectUri)
      if (cbUrl.origin !== expected.origin || cbUrl.pathname !== expected.pathname) throw authError('Google OAuth callback redirect URI did not match the pending authorization')
    }
    if ((isUrl && callback.state === undefined) || (callback.state !== undefined && !constantTimeEquals(callback.state, pending.state))) {
      throw authError('Google OAuth callback state did not match the pending authorization')
    }
    const token = await this.requestToken({ code: callback.code, code_verifier: pending.codeVerifier, grant_type: 'authorization_code', redirect_uri: pending.redirectUri }, signal)
    await this.opts.storage.saveToken(token)
    await this.opts.storage.removePendingAuthorization()
    return token
  }

  async accessToken(signal?: AbortSignal): Promise<string> {
    const token = await this.opts.storage.loadToken()
    if (!token) throw authError('Google Workspace is not authorized; begin authorization first')
    return (isExpired(token, this.now()) ? await this.refresh(signal) : token).accessToken
  }

  async authorizationStatus(): Promise<GoogleAuthorizationStatus> {
    const token = await this.opts.storage.loadToken()
    if (!token) return { missingScopes: [], state: 'missing' }
    const missing = missingScopes(token.scopes, this.config.scopes)
    return { missingScopes: missing, state: isExpired(token, this.now()) ? 'expired' : missing.length ? 'partial' : 'authorized' }
  }

  async refresh(signal?: AbortSignal): Promise<GoogleWorkspaceToken> {
    const current = await this.opts.storage.loadToken()
    if (!current?.refreshToken) throw authError('no Google OAuth refresh token is available')
    const refreshed = await this.requestToken({ grant_type: 'refresh_token', refresh_token: current.refreshToken }, signal)
    const token: GoogleWorkspaceToken = {
      ...refreshed, refreshToken: refreshed.refreshToken ?? current.refreshToken,
      scopes: refreshed.scopes.length ? refreshed.scopes : current.scopes,
    }
    await this.opts.storage.saveToken(token)
    return token
  }

  async revoke(signal?: AbortSignal): Promise<boolean> {
    const token = await this.opts.storage.loadToken()
    if (!token) return false
    const res = await this.postForm(this.config.revocationEndpoint, { token: token.refreshToken ?? token.accessToken }, {}, signal)
    if (!res.ok) throw authError(`Google token revocation failed with HTTP ${res.status}`)
    await this.opts.storage.removeToken()
    await this.opts.storage.removePendingAuthorization()
    return true
  }

  private authorizationUrl(pending: GooglePendingAuthorization): string {
    const url = new URL(this.config.authorizationEndpoint)
    for (const [k, v] of Object.entries({
      access_type: 'offline', client_id: this.config.clientId, code_challenge: pkceChallenge(pending.codeVerifier),
      code_challenge_method: 'S256', include_granted_scopes: 'true', prompt: 'consent',
      redirect_uri: pending.redirectUri, response_type: 'code', scope: this.config.scopes.join(' '), state: pending.state,
    })) url.searchParams.set(k, v)
    return url.toString()
  }

  private async requestToken(fields: Readonly<Record<string, string>>, signal?: AbortSignal): Promise<GoogleWorkspaceToken> {
    const payload = { client_id: this.config.clientId, ...fields, ...(this.config.clientSecret === undefined ? {} : { client_secret: this.config.clientSecret }) }
    const res = await this.postForm(this.config.tokenEndpoint, payload, { Accept: 'application/json' }, signal)
    if (!res.ok) throw authError(`Google OAuth token request failed with HTTP ${res.status}`)
    let body: unknown
    try { body = await res.json() } catch (error) { throw authError('Google OAuth token response was not valid JSON', error) }
    return parseToken(body, this.now(), this.config.scopes)
  }

  private async postForm(url: string, fields: Readonly<Record<string, string>>, headers: Readonly<Record<string, string>>, signal?: AbortSignal): Promise<Response> {
    try {
      return await this.opts.fetchImplementation(url, {
        body: new URLSearchParams(fields).toString(), headers: { ...headers, 'Content-Type': 'application/x-www-form-urlencoded' },
        method: 'POST', ...(signal === undefined ? {} : { signal }),
      })
    } catch (error) { throw authError('Google OAuth request failed', error) }
  }
}

export function googleWorkspaceOAuthConfigFromClientSecret(
  document: GoogleOAuthClientSecretDocument,
  options: { readonly redirectUri: string; readonly scopes?: readonly string[] },
): GoogleWorkspaceOAuthConfig {
  const entry = document.installed ?? document.web
  if (!entry) throw authError('Google OAuth client secret must contain an installed or web client')
  return {
    authorizationEndpoint: requiredSecretText(entry.auth_uri, 'auth_uri'), clientId: requiredSecretText(entry.client_id, 'client_id'),
    clientSecret: requiredSecretText(entry.client_secret, 'client_secret'), redirectUri: requireSkillText(options.redirectUri, 'redirectUri'),
    ...(options.scopes === undefined ? {} : { scopes: options.scopes }), tokenEndpoint: requiredSecretText(entry.token_uri, 'token_uri'),
  }
}

export function parseAuthorizationCallback(callbackOrCode: string): { readonly code: string; readonly state?: string } {
  const value = requireSkillText(callbackOrCode, 'callbackOrCode')
  if (!HTTP_URL_RE.test(value)) return { code: value }
  let url: URL
  try { url = new URL(value) } catch (error) { throw authError('Google OAuth callback URL is invalid', error) }
  if (url.username || url.password) throw authError('Google OAuth callback URL must not contain embedded credentials')
  const errorName = url.searchParams.get('error'), code = url.searchParams.get('code'), state = url.searchParams.get('state')
  if (errorName) throw authError(`Google OAuth authorization was denied (${errorName})`)
  if (!code) throw authError('Google OAuth callback did not contain an authorization code')
  return { code, ...(state === null ? {} : { state }) }
}

export const googleWorkspaceTokenFromRecord = (value: unknown): GoogleWorkspaceToken => parseToken(value, 0, [])
export const googleWorkspaceTokenRecord = (token: GoogleWorkspaceToken): Readonly<Record<string, unknown>> => ({
  access_token: token.accessToken, expires_at: token.expiresAt ?? null, refresh_token: token.refreshToken ?? null,
  scopes: [...token.scopes], token_type: token.tokenType,
})
export function pkceChallenge(verifier: string): string {
  if (!verifier || !PRINTABLE_ASCII_RE.test(verifier)) throw authError('PKCE verifier must be a non-empty ASCII string')
  return createHash('sha256').update(verifier, 'ascii').digest('base64url')
}

interface NormalizedOAuthConfig {
  readonly authorizationEndpoint: string; readonly clientId: string; readonly clientSecret: string | undefined
  readonly redirectUri: string; readonly revocationEndpoint: string; readonly scopes: readonly string[]; readonly tokenEndpoint: string
}

function normalizeConfig(config: GoogleWorkspaceOAuthConfig): NormalizedOAuthConfig {
  const scopes = [...(config.scopes ?? GOOGLE_WORKSPACE_SCOPES)].map(s => requireSkillText(s, 'Google OAuth scope'))
  if (!scopes.length) throw authError('Google OAuth scopes must not be empty')
  return {
    authorizationEndpoint: absoluteUrl(config.authorizationEndpoint ?? GOOGLE_AUTHORIZATION_ENDPOINT, 'authorizationEndpoint'),
    clientId: requireSkillText(config.clientId, 'clientId'),
    clientSecret: config.clientSecret === undefined ? undefined : requireSkillText(config.clientSecret, 'clientSecret'),
    redirectUri: absoluteUrl(config.redirectUri, 'redirectUri'),
    revocationEndpoint: absoluteUrl(config.revocationEndpoint ?? GOOGLE_REVOCATION_ENDPOINT, 'revocationEndpoint'),
    scopes: Object.freeze(scopes), tokenEndpoint: absoluteUrl(config.tokenEndpoint ?? GOOGLE_TOKEN_ENDPOINT, 'tokenEndpoint'),
  }
}

function parseToken(value: unknown, now: number, fallbackScopes: readonly string[]): GoogleWorkspaceToken {
  const rec = skillJsonObject(value, 'Google OAuth token response')
  const accessToken = requiredSecretText(rec.access_token, 'access_token'), expiresIn = optionalNonNegative(rec.expires_in, 'expires_in')
  const expiresAt = rec.expires_at === undefined || rec.expires_at === null ? (expiresIn === undefined ? undefined : now + expiresIn) : optionalNonNegative(rec.expires_at, 'expires_at')
  const refreshToken = rec.refresh_token === undefined || rec.refresh_token === null ? undefined : requiredSecretText(rec.refresh_token, 'refresh_token')
  const tokenType = (rec.token_type === undefined || rec.token_type === null ? undefined : requiredSecretText(rec.token_type, 'token_type')) ?? 'Bearer'
  return {
    accessToken, ...(expiresAt === undefined ? {} : { expiresAt }), ...(refreshToken === undefined ? {} : { refreshToken }),
    scopes: Object.freeze(scopesFromValue(rec.scopes ?? rec.scope, fallbackScopes)), tokenType,
  }
}

const constantTimeEquals = (a: string, b: string): boolean => { const ab = Buffer.from(a, 'utf8'), bb = Buffer.from(b, 'utf8'); return ab.byteLength === bb.byteLength && timingSafeEqual(ab, bb) }
const isExpired = (token: GoogleWorkspaceToken, now: number): boolean => token.expiresAt !== undefined && now >= token.expiresAt - 30
const missingScopes = (granted: readonly string[], required: readonly string[]): string[] => { const set = new Set(granted); return required.filter(s => !set.has(s)) }
function scopesFromValue(value: unknown, fallback: readonly string[]): string[] {
  if (value === undefined || value === null) return [...fallback]
  if (typeof value === 'string') return value.split(/\s+/).filter(Boolean)
  if (Array.isArray(value) && value.every(s => typeof s === 'string' && s.trim())) return [...value]
  throw authError('Google OAuth scopes must be a space-separated string or string array')
}
function optionalNonNegative(value: unknown, name: string): number | undefined {
  if (value === undefined || value === null) return undefined
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) throw authError(`${name} must be a non-negative finite number`)
  return value
}
const requiredSecretText = (value: unknown, name: string): string => { if (typeof value !== 'string' || !value.trim()) throw authError(`${name} must be a non-empty string`); return value.trim() }
const absoluteUrl = (value: string, name: string): string => { try { return new URL(requireSkillText(value, name)).toString() } catch (error) { throw authError(`${name} must be an absolute URL`, error) } }
