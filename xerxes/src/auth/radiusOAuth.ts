// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ProviderError } from '../core/errors.js'
import { openInBrowser } from './codexLogin.js'
import {
  OAuthFileSession, constantTimeEquals, defaultNowSeconds, generatePkceS256, htmlResponse, oauthCallbackHtml,
  parseFlowCredential, pollDeviceCodeFlow, positiveNumberField, postFormRequest, readJsonObject,
  runLoopbackCallback, sharedFlightByKey, stringField,
  type OAuthFetch, type OAuthFlowCredential, type OAuthSessionBaseOptions,
} from './oauthFlows.js'

export const RADIUS_OAUTH_PROVIDER = 'radius'
export const RADIUS_OAUTH_CLIENT_ID = 'pi-gateway'
export const RADIUS_OAUTH_SCOPE = 'gateway offline_access'
export const RADIUS_REFRESH_SKEW_SECONDS = 60
const CALLBACK_PORT = 1456, CALLBACK_PATH = '/oauth/callback'

export interface RadiusCredential extends OAuthFlowCredential { readonly gateway: string }
export type RadiusOAuthSessionOptions = OAuthSessionBaseOptions
export const normalizeRadiusGatewayUrl = (value: string): string => (/^https?:\/\//iu.test(value) ? value : `https://${value}`).replace(/\/+$/u, '')

class RadiusOAuthResponseError extends ProviderError {
  constructor(status: number, readonly oauthError: string | undefined, description: string | undefined, message: string) {
    const detail = oauthError ? (description ? `${oauthError}: ${description}` : oauthError) : description || String(status)
    super(RADIUS_OAUTH_PROVIDER, `${message}: ${detail}`); this.name = 'RadiusOAuthResponseError'
  }
}

async function readOAuthResponseError(response: Response, message: string): Promise<RadiusOAuthResponseError> {
  const text = await response.text().catch(() => '')
  let oauthError: string | undefined, description: string | undefined
  if (text) {
    try { const d = JSON.parse(text) as Record<string, unknown>; oauthError = stringField(d, 'error'); description = stringField(d, 'error_description') }
    catch { description = text }
  }
  return new RadiusOAuthResponseError(response.status, oauthError, description, message)
}

async function requestRadiusToken(
  gateway: string, body: Record<string, string>,
  options: { readonly fetchImplementation?: OAuthFetch; readonly signal?: AbortSignal; readonly now?: () => number },
): Promise<RadiusCredential> {
  const response = await postFormRequest(new URL('/v1/oauth/token', gateway), body, { ...options, abortMessage: 'Login cancelled' })
  if (!response.ok) throw await readOAuthResponseError(response, 'Radius OAuth token request failed')
  const data = await readJsonObject(response), oauthError = stringField(data, 'error')
  if (oauthError) throw new RadiusOAuthResponseError(response.status, oauthError, stringField(data, 'error_description'), 'Radius OAuth token request failed')
  const access = stringField(data, 'access_token'), refresh = stringField(data, 'refresh_token'), expiresIn = positiveNumberField(data, 'expires_in')
  if (!access || !refresh || expiresIn === undefined) throw new ProviderError(RADIUS_OAUTH_PROVIDER, 'Radius OAuth token response is missing required fields')
  const scope = stringField(data, 'scope')
  return { gateway, access, refresh, expires: Math.floor((options.now ?? defaultNowSeconds)() + expiresIn), ...(scope ? { scope } : {}) }
}

export async function loadRadiusOAuthDiscovery(gateway: string, options: { readonly fetchImplementation?: OAuthFetch; readonly signal?: AbortSignal } = {}): Promise<string> {
  let response: Response
  try {
    response = await (options.fetchImplementation ?? fetch)(new URL('/v1/oauth', gateway), { headers: { accept: 'application/json' }, ...(options.signal ? { signal: options.signal } : {}) })
  } catch (error) { if (options.signal?.aborted) throw new Error('Login cancelled'); throw error }
  if (!response.ok) {
    const text = await response.text().catch(() => '')
    throw new ProviderError(RADIUS_OAUTH_PROVIDER, `Could not load Radius OAuth config from ${gateway}: ${response.status} ${text.slice(0, 256)}`)
  }
  const endpoint = stringField(await readJsonObject(response), 'authorizationEndpoint')
  if (!endpoint) throw new ProviderError(RADIUS_OAUTH_PROVIDER, `Invalid Radius OAuth config from ${gateway}`)
  return endpoint
}

export async function loginRadiusWithBrowser(
  gateway: string, authorizationEndpoint: string,
  options: { readonly signal?: AbortSignal; readonly openUrl?: (url: string) => void; readonly now?: () => number; readonly fetchImplementation?: OAuthFetch; readonly callbackPort?: number; readonly timeoutMs?: number } = {},
): Promise<RadiusCredential> {
  if (options.signal?.aborted) throw new Error('Login cancelled')
  const { verifier, challenge } = await generatePkceS256(), state = crypto.randomUUID()
  const cb = runLoopbackCallback<string>({
    port: options.callbackPort ?? CALLBACK_PORT,
    timeoutMs: options.timeoutMs ?? 10 * 60 * 1_000,
    ...(options.signal ? { signal: options.signal } : {}),
    onTimeout: () => new Error('Radius OAuth browser login timed out'),
    onAbort: () => new Error('Login cancelled'),
    fetch(request, finish) {
      const url = new URL(request.url)
      if (url.pathname !== CALLBACK_PATH) return htmlResponse(oauthCallbackHtml('error', 'Callback route not found.'), 404)
      if (!constantTimeEquals(url.searchParams.get('state') ?? '', state)) return htmlResponse(oauthCallbackHtml('error', 'OAuth state mismatch.'), 400)
      const error = url.searchParams.get('error')
      if (error) { finish(undefined, new Error('OAuth callback did not complete.')); return htmlResponse(oauthCallbackHtml('error', url.searchParams.get('error_description') ?? error), 400) }
      const code = url.searchParams.get('code')
      if (!code) return htmlResponse(oauthCallbackHtml('error', 'Missing authorization code.'), 400)
      finish(code)
      return htmlResponse(oauthCallbackHtml('success', 'Signed in to Radius. You may now close this page.'))
    },
  })
  const redirectUri = `http://127.0.0.1:${cb.port}${CALLBACK_PATH}`
  const authorizeUrl = new URL(authorizationEndpoint)
  authorizeUrl.search = new URLSearchParams({
    response_type: 'code', client_id: RADIUS_OAUTH_CLIENT_ID, redirect_uri: redirectUri,
    scope: RADIUS_OAUTH_SCOPE, code_challenge: challenge, code_challenge_method: 'S256', handoff: 'url', state,
  }).toString()
  try {
    ;(options.openUrl ?? openInBrowser)(authorizeUrl.toString())
    const code = await cb.result
    return await requestRadiusToken(gateway, {
      grant_type: 'authorization_code', client_id: RADIUS_OAUTH_CLIENT_ID, redirect_uri: redirectUri, code, code_verifier: verifier,
    }, options)
  } finally { cb.close() }
}

export async function requestRadiusDeviceAuthorization(
  gateway: string, options: { readonly fetchImplementation?: OAuthFetch; readonly signal?: AbortSignal } = {},
): Promise<{ deviceCode: string; userCode: string; verificationUri: string; expiresInSeconds: number; intervalSeconds?: number }> {
  const response = await postFormRequest(new URL('/v1/oauth/device', gateway), { client_id: RADIUS_OAUTH_CLIENT_ID, scope: RADIUS_OAUTH_SCOPE }, { ...options, abortMessage: 'Login cancelled' })
  if (!response.ok) throw await readOAuthResponseError(response, 'Radius OAuth device authorization failed')
  const data = await readJsonObject(response)
  const deviceCode = stringField(data, 'device_code'), userCode = stringField(data, 'user_code')
  const verificationUri = stringField(data, 'verification_uri'), expiresInSeconds = positiveNumberField(data, 'expires_in')
  if (!deviceCode || !userCode || !verificationUri || expiresInSeconds === undefined) {
    throw new ProviderError(RADIUS_OAUTH_PROVIDER, 'Radius OAuth device authorization response is missing required fields')
  }
  const intervalSeconds = positiveNumberField(data, 'interval')
  return { deviceCode, userCode, verificationUri, expiresInSeconds, ...(intervalSeconds === undefined ? {} : { intervalSeconds }) }
}

export async function loginRadiusWithDeviceCode(
  gateway: string,
  options: { readonly fetchImplementation?: OAuthFetch; readonly signal?: AbortSignal; readonly now?: () => number; readonly sleep?: (ms: number) => Promise<void>; readonly onUserCode?: (userCode: string, verificationUri: string) => void } = {},
): Promise<RadiusCredential> {
  const device = await requestRadiusDeviceAuthorization(gateway, options)
  options.onUserCode?.(device.userCode, device.verificationUri)
  return pollDeviceCodeFlow({
    ...(device.intervalSeconds === undefined ? {} : { intervalSeconds: device.intervalSeconds }),
    expiresInSeconds: device.expiresInSeconds,
    ...(options.signal ? { signal: options.signal } : {}), ...(options.sleep ? { sleep: options.sleep } : {}), ...(options.now ? { now: options.now } : {}),
    poll: async () => {
      try {
        return { status: 'complete', value: await requestRadiusToken(gateway, { grant_type: 'urn:ietf:params:oauth:grant-type:device_code', client_id: RADIUS_OAUTH_CLIENT_ID, device_code: device.deviceCode }, options) }
      } catch (e) {
        if (!(e instanceof RadiusOAuthResponseError)) throw e
        if (e.oauthError === 'authorization_pending') return { status: 'pending' }
        if (e.oauthError === 'slow_down') return { status: 'slow_down' }
        if (e.oauthError === 'expired_token') return { status: 'failed', message: 'Device authorization expired.' }
        if (e.oauthError === 'access_denied') return { status: 'failed', message: 'Device authorization was denied.' }
        throw e
      }
    },
  })
}

export class RadiusOAuthSession extends OAuthFileSession<RadiusCredential> {
  private readonly pendingByGateway = new Map<string, Promise<RadiusCredential>>()
  constructor(options: RadiusOAuthSessionOptions = {}) { super('radius-oauth.json', options) }

  resolveGateway(explicit?: string): string {
    const value = explicit?.trim() || this.environment.RADIUS_GATEWAY?.trim() || ''
    if (!value) throw new ConfigurationError('radius_gateway', "No Radius gateway configured. Pass one to 'xerxes auth login radius <gateway>' or set RADIUS_GATEWAY.")
    return normalizeRadiusGatewayUrl(value)
  }

  async credential(explicitGateway?: string, signal?: AbortSignal): Promise<RadiusCredential> {
    if (signal?.aborted) throw signal.reason ?? new Error('Radius credential request aborted')
    const gateway = this.resolveGateway(explicitGateway)
    return sharedFlightByKey(this.pendingByGateway, gateway, () => this.resolve(gateway), signal, () => new Error('Radius credential request aborted'))
  }

  async refresh(credential: RadiusCredential, signal?: AbortSignal): Promise<RadiusCredential> {
    if (!credential.refresh) throw new ConfigurationError('radius_oauth', "Radius credential carries no refresh token. Run 'xerxes auth login radius'.")
    const fresh = await requestRadiusToken(credential.gateway, { grant_type: 'refresh_token', client_id: RADIUS_OAUTH_CLIENT_ID, refresh_token: credential.refresh }, { ...this.fetchOpt(), ...(signal ? { signal } : {}), now: this.now })
    await this.persist(fresh)
    return fresh
  }

  async login(options: { readonly gateway?: string; readonly method?: 'browser' | 'device'; readonly signal?: AbortSignal; readonly openUrl?: (url: string) => void; readonly onUserCode?: (userCode: string, verificationUri: string) => void } = {}): Promise<RadiusCredential> {
    const gateway = this.resolveGateway(options.gateway)
    const shared = { ...this.fetchOpt(), ...(options.signal ? { signal: options.signal } : {}), now: this.now, sleep: this.sleep }
    const cred = options.method === 'device'
      ? await loginRadiusWithDeviceCode(gateway, { ...shared, ...(options.onUserCode ? { onUserCode: options.onUserCode } : {}) })
      : await loginRadiusWithBrowser(gateway, await loadRadiusOAuthDiscovery(gateway, shared), { ...this.fetchOpt(), ...(options.signal ? { signal: options.signal } : {}), ...(options.openUrl ? { openUrl: options.openUrl } : {}), now: this.now })
    await this.persist(cred)
    return cred
  }

  protected parseStored(record: Record<string, unknown>): RadiusCredential | undefined {
    const base = parseFlowCredential(record, true), gateway = stringField(record, 'gateway')
    return base && gateway ? { ...base, gateway } : undefined
  }

  private async resolve(explicitGateway: string | undefined, signal?: AbortSignal): Promise<RadiusCredential> {
    const gateway = this.resolveGateway(explicitGateway), stored = await this.stored()
    if (stored && stored.gateway === gateway && !this.isExpired(stored.expires, RADIUS_REFRESH_SKEW_SECONDS)) return stored
    if (stored && stored.gateway === gateway) return this.refresh(stored, signal)
    throw new ConfigurationError('radius_oauth', `No Radius session for ${gateway}. Run 'xerxes auth login radius ${gateway}'.`)
  }
}
