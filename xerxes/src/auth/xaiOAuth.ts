// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ProviderError } from '../core/errors.js'
import {
  OAuthFileSession, defaultNowSeconds, parseFlowCredential, pollDeviceCodeFlow, positiveNumberField,
  postFormRequest, readJsonObject, sharedCredentialFlight, stringField,
  type OAuthFetch, type OAuthFlowCredential, type OAuthSessionBaseOptions,
} from './oauthFlows.js'

export const XAI_OAUTH_PROVIDER = 'xai', XAI_OAUTH_CLIENT_ID = 'b1a00492-073a-47ea-816f-4c329264a828'
export const XAI_OAUTH_SCOPE = 'openid profile email offline_access grok-cli:access api:access'
export const XAI_DEVICE_CODE_URL = 'https://auth.x.ai/oauth2/device/code', XAI_TOKEN_URL = 'https://auth.x.ai/oauth2/token'
export const XAI_REFRESH_SKEW_SECONDS = 300
const DEFAULT_TOKEN_LIFETIME_SECONDS = 3_600

export interface XaiDeviceCode {
  readonly deviceCode: string; readonly userCode: string; readonly verificationUri: string
  readonly verificationUriComplete?: string; readonly intervalSeconds?: number; readonly expiresInSeconds: number
}
export type XaiOAuthSessionOptions = OAuthSessionBaseOptions

function validateVerificationUri(raw: unknown): string {
  if (typeof raw !== 'string' || !raw) throw new ProviderError(XAI_OAUTH_PROVIDER, 'Invalid xAI OAuth response field: verification_uri')
  let url: URL
  try { url = new URL(raw) } catch { throw new ProviderError(XAI_OAUTH_PROVIDER, 'Untrusted verification URI in xAI OAuth response') }
  if (url.protocol !== 'https:') throw new ProviderError(XAI_OAUTH_PROVIDER, 'Untrusted verification URI in xAI OAuth response')
  return url.href
}

async function postForm(url: string, fields: Record<string, string>, signal?: AbortSignal, ctx: { readonly fetchImplementation?: OAuthFetch } = {}): Promise<{ ok: boolean; status: number; body: Record<string, unknown> }> {
  const res = await postFormRequest(url, fields, { ...ctx, ...(signal ? { signal } : {}), timeoutMs: 30_000, timeoutLabel: 'xAI request', abortMessage: 'Login cancelled' })
  return { ok: res.ok, status: res.status, body: (await readJsonObject(res)) ?? {} }
}

const requestFailure = (action: string, res: { status: number; body: Record<string, unknown> }): ProviderError => {
  const detail = [stringField(res.body, 'error'), stringField(res.body, 'error_description')].filter(Boolean).join(': ')
  return new ProviderError(XAI_OAUTH_PROVIDER, `xAI OAuth ${action} failed (HTTP ${res.status})${detail ? `: ${detail}` : ''}`)
}

export function xaiDeviceCodeFromResponse(body: Record<string, unknown>): XaiDeviceCode {
  const deviceCode = stringField(body, 'device_code'), userCode = stringField(body, 'user_code'), expiresInSeconds = positiveNumberField(body, 'expires_in')
  if (!deviceCode || !userCode || expiresInSeconds === undefined) throw new ProviderError(XAI_OAUTH_PROVIDER, 'Invalid xAI OAuth device response fields')
  const intervalSeconds = positiveNumberField(body, 'interval'), complete = body.verification_uri_complete
  return {
    deviceCode, userCode, verificationUri: validateVerificationUri(body.verification_uri),
    ...(typeof complete === 'string' && complete ? { verificationUriComplete: validateVerificationUri(complete) } : {}),
    ...(intervalSeconds === undefined ? {} : { intervalSeconds }), expiresInSeconds,
  }
}

export function xaiCredentialFromTokenResponse(body: Record<string, unknown>, nowSeconds: number, previousRefreshToken?: string): OAuthFlowCredential {
  const access = stringField(body, 'access_token')
  if (!access) throw new ProviderError(XAI_OAUTH_PROVIDER, 'Invalid xAI OAuth response field: access_token')
  const refresh = body.refresh_token !== undefined ? stringField(body, 'refresh_token') : previousRefreshToken
  if (!refresh) throw new ProviderError(XAI_OAUTH_PROVIDER, 'Invalid xAI OAuth response field: refresh_token')
  const lifetime = body.expires_in === undefined ? DEFAULT_TOKEN_LIFETIME_SECONDS : positiveNumberField(body, 'expires_in')
  if (lifetime === undefined) throw new ProviderError(XAI_OAUTH_PROVIDER, 'Invalid xAI OAuth response field: expires_in')
  return { access, refresh, expires: Math.floor(nowSeconds + lifetime) }
}

export async function requestXaiDeviceCode(options: { readonly fetchImplementation?: OAuthFetch; readonly signal?: AbortSignal } = {}): Promise<XaiDeviceCode> {
  const res = await postForm(XAI_DEVICE_CODE_URL, { client_id: XAI_OAUTH_CLIENT_ID, scope: XAI_OAUTH_SCOPE, referrer: 'xerxes' }, options.signal, options)
  if (!res.ok) throw requestFailure('device authorization', res)
  return xaiDeviceCodeFromResponse(res.body)
}

export async function refreshXaiToken(refreshToken: string, options: { readonly fetchImplementation?: OAuthFetch; readonly signal?: AbortSignal; readonly now?: () => number } = {}): Promise<OAuthFlowCredential> {
  const res = await postForm(XAI_TOKEN_URL, { grant_type: 'refresh_token', client_id: XAI_OAUTH_CLIENT_ID, refresh_token: refreshToken }, options.signal, options)
  if (!res.ok) throw requestFailure('token refresh', res)
  return xaiCredentialFromTokenResponse(res.body, (options.now ?? defaultNowSeconds)(), refreshToken)
}

export class XaiOAuthSession extends OAuthFileSession<OAuthFlowCredential> {
  constructor(options: XaiOAuthSessionOptions = {}) { super('xai-oauth.json', options) }
  credential(signal?: AbortSignal): Promise<OAuthFlowCredential> { return sharedCredentialFlight(this.storedPath(), () => this.resolve(), signal) }
  async refresh(credential: OAuthFlowCredential, signal?: AbortSignal): Promise<OAuthFlowCredential> {
    if (!credential.refresh) throw new ConfigurationError('xai_oauth', "xAI credential carries no refresh token. Run 'xerxes auth login xai'.")
    const fresh = await refreshXaiToken(credential.refresh, { ...this.fetchOpt(), ...(signal ? { signal } : {}), now: this.now })
    await this.persist(fresh)
    return fresh
  }
  async login(onUserCode: (userCode: string, verificationUri: string) => void, signal?: AbortSignal): Promise<OAuthFlowCredential> {
    const device = await requestXaiDeviceCode({ ...this.fetchOpt(), ...(signal ? { signal } : {}) })
    onUserCode(device.userCode, device.verificationUriComplete ?? device.verificationUri)
    const credential = await pollDeviceCodeFlow({
      ...(device.intervalSeconds === undefined ? {} : { intervalSeconds: device.intervalSeconds }),
      expiresInSeconds: device.expiresInSeconds, waitBeforeFirstPoll: true, ...(signal ? { signal } : {}), sleep: this.sleep, now: this.now,
      poll: async () => {
        const res = await postForm(XAI_TOKEN_URL, { grant_type: 'urn:ietf:params:oauth:grant-type:device_code', client_id: XAI_OAUTH_CLIENT_ID, device_code: device.deviceCode }, signal, this.fetchOpt())
        const err = stringField(res.body, 'error')
        if (err === 'authorization_pending') return { status: 'pending' }
        if (err === 'slow_down') { const i = positiveNumberField(res.body, 'interval'); return { status: 'slow_down', ...(i === undefined ? {} : { intervalSeconds: i }) } }
        if (err === 'access_denied' || err === 'authorization_denied') return { status: 'failed', message: 'xAI device authorization was denied' }
        if (err === 'expired_token') return { status: 'failed', message: 'xAI device code expired' }
        if (err || !res.ok) return { status: 'failed', message: requestFailure('device token polling', res).message }
        return { status: 'complete', value: xaiCredentialFromTokenResponse(res.body, this.now()) }
      },
    })
    await this.persist(credential)
    return credential
  }
  protected parseStored(record: Record<string, unknown>): OAuthFlowCredential | undefined { return parseFlowCredential(record, true) }
  private async resolve(): Promise<OAuthFlowCredential> {
    const stored = await this.stored()
    if (stored && !this.isExpired(stored.expires, XAI_REFRESH_SKEW_SECONDS)) return stored
    if (stored) return this.refresh(stored)
    throw new ConfigurationError('xai_oauth', "No xAI subscription session found. Run 'xerxes auth login xai'.")
  }
}
