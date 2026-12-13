// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ProviderError } from '../core/errors.js'
import {
  OAuthFileSession, abortableSleep, defaultNowSeconds, defaultSleep, parseFlowCredential, pollDeviceCodeFlow,
  positiveNumberField, postFormRequest, readJsonObject, sharedCredentialFlight, stringField,
  type DeviceCodePollResult, type OAuthFetch, type OAuthFlowCredential, type OAuthSessionBaseOptions,
} from './oauthFlows.js'

export const KIMI_CODE_OAUTH_PROVIDER = 'kimi-code', KIMI_CODE_OAUTH_CLIENT_ID = '17e5f671-d194-4dfb-9706-5516cb48c098'
export const KIMI_CODE_OAUTH_HOST_DEFAULT = 'https://auth.kimi.com', KIMI_CODE_REFRESH_SKEW_SECONDS = 300
const DEVICE_TIMEOUT_SECONDS = 900, DEFAULT_POLL_SECONDS = 5, REQUEST_TIMEOUT_MS = 30_000, REFRESH_MAX_RETRIES = 3

export interface KimiCodeDeviceAuthorization {
  readonly deviceCode: string; readonly userCode: string; readonly verificationUri: string
  readonly verificationUriComplete: string; readonly intervalSeconds: number; readonly expiresInSeconds: number
}
export type KimiCodingOAuthSessionOptions = OAuthSessionBaseOptions

export const kimiCodeOauthHost = (env: Readonly<Record<string, string | undefined>>): string =>
  (env.KIMI_CODE_OAUTH_HOST?.trim() || env.KIMI_OAUTH_HOST?.trim() || KIMI_CODE_OAUTH_HOST_DEFAULT).replace(/\/+$/, '')

const trustedHttpUrl = (v: unknown): string | undefined => {
  if (typeof v !== 'string' || !v) return undefined
  try { const u = new URL(v); return u.protocol === 'https:' || u.protocol === 'http:' ? u.href : undefined } catch { return undefined }
}

export function kimiCodeTokenFromResponse(payload: Record<string, unknown> | undefined, operation: string, nowSeconds: number): OAuthFlowCredential {
  const access = stringField(payload, 'access_token'), refresh = stringField(payload, 'refresh_token'), expiresIn = positiveNumberField(payload, 'expires_in')
  if (!access || !refresh || expiresIn === undefined) {
    throw new ProviderError(KIMI_CODE_OAUTH_PROVIDER, `Kimi Code token ${operation} response missing fields: ${JSON.stringify(payload ?? null)}`)
  }
  return { access, refresh, expires: Math.floor(nowSeconds + expiresIn) }
}

export async function startKimiCodeDeviceAuthorization(
  oauthHost: string, options: { readonly fetchImplementation?: OAuthFetch; readonly signal?: AbortSignal } = {},
): Promise<KimiCodeDeviceAuthorization> {
  const res = await postFormRequest(`${oauthHost}/api/oauth/device_authorization`, { client_id: KIMI_CODE_OAUTH_CLIENT_ID }, { ...options, timeoutMs: REQUEST_TIMEOUT_MS, timeoutLabel: 'Kimi Code request' })
  if (!res.ok) { const t = await res.text().catch(() => ''); throw new ProviderError(KIMI_CODE_OAUTH_PROVIDER, `Kimi Code device authorization failed with status ${res.status}${t ? `: ${t.slice(0, 512)}` : ''}`) }
  const json = await readJsonObject(res), deviceCode = stringField(json, 'device_code'), userCode = stringField(json, 'user_code')
  const verificationUri = trustedHttpUrl(json?.verification_uri), verificationUriComplete = trustedHttpUrl(json?.verification_uri_complete)
  if (!deviceCode || !userCode || !verificationUri || !verificationUriComplete) {
    throw new ProviderError(KIMI_CODE_OAUTH_PROVIDER, `Invalid Kimi Code device authorization response: ${JSON.stringify(json ?? null)}`)
  }
  return {
    deviceCode, userCode, verificationUri, verificationUriComplete,
    intervalSeconds: positiveNumberField(json, 'interval') ?? DEFAULT_POLL_SECONDS,
    expiresInSeconds: positiveNumberField(json, 'expires_in') ?? DEVICE_TIMEOUT_SECONDS,
  }
}

async function pollKimiCodeTokenOnce(
  oauthHost: string, device: KimiCodeDeviceAuthorization,
  options: { readonly fetchImplementation?: OAuthFetch; readonly signal?: AbortSignal; readonly now?: () => number },
): Promise<DeviceCodePollResult<OAuthFlowCredential>> {
  const res = await postFormRequest(`${oauthHost}/api/oauth/token`, {
    client_id: KIMI_CODE_OAUTH_CLIENT_ID, device_code: device.deviceCode, grant_type: 'urn:ietf:params:oauth:grant-type:device_code',
  }, { ...options, timeoutMs: REQUEST_TIMEOUT_MS, timeoutLabel: 'Kimi Code request' })
  if (res.status >= 500) { const t = await res.text().catch(() => ''); return { status: 'failed', message: `Kimi Code device token request failed with status ${res.status}${t ? `: ${t}` : ''}` } }
  const json = await readJsonObject(res)
  if (res.ok && stringField(json, 'access_token')) return { status: 'complete', value: kimiCodeTokenFromResponse(json, 'poll', (options.now ?? defaultNowSeconds)()) }
  const err = json?.error, desc = typeof json?.error_description === 'string' ? `: ${json.error_description}` : ''
  if (err === 'authorization_pending') return { status: 'pending' }
  if (err === 'slow_down') { const i = positiveNumberField(json, 'interval'); return { status: 'slow_down', ...(i === undefined ? {} : { intervalSeconds: i }) } }
  if (err === 'expired_token') return { status: 'failed', message: 'Kimi Code device authorization expired. Please restart login.' }
  if (err === 'access_denied') return { status: 'failed', message: 'Kimi Code login was denied.' }
  return { status: 'failed', message: `Kimi Code device token request failed (status ${res.status})${typeof err === 'string' ? `: ${err}${desc}` : ''}` }
}

export async function refreshKimiCodeToken(
  oauthHost: string, refreshToken: string,
  options: { readonly fetchImplementation?: OAuthFetch; readonly signal?: AbortSignal; readonly sleep?: (ms: number) => Promise<void>; readonly now?: () => number } = {},
): Promise<OAuthFlowCredential> {
  const sleep = options.sleep ?? defaultSleep
  let lastError: Error | undefined
  for (let attempt = 0; attempt <= REFRESH_MAX_RETRIES; attempt++) {
    if (options.signal?.aborted) throw new Error('Kimi Code token refresh aborted')
    if (attempt > 0) {
      await abortableSleep(1_000 * 2 ** (attempt - 1), options.signal, sleep, 'Kimi Code token refresh aborted')
      if (options.signal?.aborted) throw new Error('Kimi Code token refresh aborted')
    }
    let res: Response
    try {
      res = await postFormRequest(`${oauthHost}/api/oauth/token`, { client_id: KIMI_CODE_OAUTH_CLIENT_ID, grant_type: 'refresh_token', refresh_token: refreshToken }, { ...options, timeoutMs: REQUEST_TIMEOUT_MS, timeoutLabel: 'Kimi Code request' })
    } catch (e) { if (options.signal?.aborted) throw new Error('Kimi Code token refresh aborted'); lastError = e instanceof Error ? e : new Error(String(e)); continue }
    const json = await readJsonObject(res)
    if (res.ok) return kimiCodeTokenFromResponse(json, 'refresh', (options.now ?? defaultNowSeconds)())
    if (res.status === 401 || res.status === 403 || json?.error === 'invalid_grant') {
      throw new ProviderError(KIMI_CODE_OAUTH_PROVIDER, `Kimi Code token refresh unauthorized (status ${res.status})${typeof json?.error_description === 'string' ? `: ${json.error_description}` : ''}`)
    }
    if ((res.status === 429 || res.status >= 500) && attempt < REFRESH_MAX_RETRIES) { lastError = new Error(`Kimi Code token refresh failed with status ${res.status}`); continue }
    throw new ProviderError(KIMI_CODE_OAUTH_PROVIDER, `Kimi Code token refresh failed with status ${res.status}${json ? `: ${JSON.stringify(json).slice(0, 512)}` : ''}`)
  }
  throw lastError ?? new ProviderError(KIMI_CODE_OAUTH_PROVIDER, 'Kimi Code token refresh failed')
}

export class KimiCodingOAuthSession extends OAuthFileSession<OAuthFlowCredential> {
  constructor(options: KimiCodingOAuthSessionOptions = {}) { super('kimi-code-oauth.json', options) }
  credential(signal?: AbortSignal): Promise<OAuthFlowCredential> { return sharedCredentialFlight(this.storedPath(), () => this.resolve(), signal) }
  async refresh(credential: OAuthFlowCredential, signal?: AbortSignal): Promise<OAuthFlowCredential> {
    if (!credential.refresh) throw new ConfigurationError('kimi_code_oauth', "Kimi Code credential carries no refresh token. Run 'xerxes auth login kimi'.")
    const fresh = await refreshKimiCodeToken(kimiCodeOauthHost(this.environment), credential.refresh, { ...this.fetchOpt(), ...(signal ? { signal } : {}), sleep: this.sleep, now: this.now })
    await this.persist(fresh)
    return fresh
  }
  async login(onUserCode: (userCode: string, verificationUri: string) => void, signal?: AbortSignal): Promise<OAuthFlowCredential> {
    const oauthHost = kimiCodeOauthHost(this.environment), reqOpts = { ...this.fetchOpt(), ...(signal ? { signal } : {}) }
    const device = await startKimiCodeDeviceAuthorization(oauthHost, reqOpts)
    onUserCode(device.userCode, device.verificationUriComplete)
    const token = await pollDeviceCodeFlow({
      intervalSeconds: device.intervalSeconds, expiresInSeconds: device.expiresInSeconds, waitBeforeFirstPoll: true,
      ...(signal ? { signal } : {}), sleep: this.sleep, now: this.now,
      poll: () => pollKimiCodeTokenOnce(oauthHost, device, { ...reqOpts, now: this.now }),
    })
    await this.persist(token)
    return token
  }
  protected parseStored(record: Record<string, unknown>): OAuthFlowCredential | undefined { return parseFlowCredential(record, true) }
  private async resolve(): Promise<OAuthFlowCredential> {
    const stored = await this.stored()
    if (stored && !this.isExpired(stored.expires, KIMI_CODE_REFRESH_SKEW_SECONDS)) return stored
    if (stored) return this.refresh(stored)
    throw new ConfigurationError('kimi_code_oauth', "No Kimi Code subscription session found. Run 'xerxes auth login kimi'.")
  }
}
