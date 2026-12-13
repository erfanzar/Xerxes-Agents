// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ProviderError } from '../core/errors.js'
import { asRecord, finiteNumber } from '../core/parse.js'
import { OAuthFileSession, awaitWithAbort, envFirst, postFormRequest, requestDeadline, stringField } from './oauthFlows.js'

export const COPILOT_PROVIDER = 'github-copilot', COPILOT_CLIENT_ID = 'Iv1.b507a08c87ecfe98', COPILOT_SCOPE = 'read:user'
export const COPILOT_DEVICE_CODE_URL = 'https://github.com/login/device/code'
export const COPILOT_TOKEN_URL = 'https://github.com/login/oauth/access_token'
export const COPILOT_TOKEN_EXCHANGE_URL = 'https://api.github.com/copilot_internal/v2/token'
export const COPILOT_DEVICE_GRANT_TYPE = 'urn:ietf:params:oauth:grant-type:device_code'
export const COPILOT_MODELS_API_VERSION = '2026-06-01', COPILOT_API_BASE_DEFAULT = 'https://api.individual.githubcopilot.com'
export const COPILOT_REFRESH_SKEW_SECONDS = 300, COPILOT_REQUEST_TIMEOUT_MS = 15_000
export const COPILOT_USER_AGENT = 'GitHubCopilotChat/0.35.0', COPILOT_EDITOR_VERSION = 'vscode/1.107.0'
export const COPILOT_EDITOR_PLUGIN_VERSION = 'copilot-chat/0.35.0', COPILOT_INTEGRATION_ID = 'vscode-chat'

export interface CopilotCredential { access: string; refresh: string; expires: number; enterpriseUrl?: string; availableModelIds?: string[] }
export interface CopilotSessionOptions {
  readonly environment?: Readonly<Record<string, string | undefined>>; readonly fetchImplementation?: typeof fetch
  readonly xerxesHome?: string; readonly now?: () => number; readonly sleep?: (ms: number) => Promise<void>
}
interface DeviceFlowStart { readonly deviceCode: string; readonly expiresInSeconds: number; readonly intervalSeconds: number; readonly userCode: string; readonly verificationUri: string }

const STATIC_HEADERS = { Accept: 'application/json', 'Editor-Version': COPILOT_EDITOR_VERSION, 'Editor-Plugin-Version': COPILOT_EDITOR_PLUGIN_VERSION, 'Copilot-Integration-Id': COPILOT_INTEGRATION_ID } as const

async function retryDelay(ms: number, signal?: AbortSignal, sleep?: (ms: number) => Promise<void>): Promise<void> {
  signal?.throwIfAborted()
  let timer: ReturnType<typeof setTimeout> | undefined, onAbort: (() => void) | undefined
  try {
    await new Promise<void>((resolve, reject) => {
      onAbort = () => reject(signal?.reason)
      signal?.addEventListener('abort', onAbort, { once: true })
      if (sleep) void Promise.resolve().then(() => sleep(ms)).then(resolve, reject)
      else { timer = setTimeout(resolve, ms); timer.unref?.() }
    })
    signal?.throwIfAborted()
  } finally { if (timer !== undefined) clearTimeout(timer); if (onAbort) signal?.removeEventListener('abort', onAbort) }
}

export function copilotApiBase(token: string): string {
  const proxy = /proxy-ep=(?:https?:\/\/)?([^;,\s"']+)/i.exec(token)?.[1]
  if (proxy) return `https://${proxy.replace(/\/+$/, '').replace(/^proxy\./i, 'api.')}`
  const ent = /(?:^|;)\s*(?:enterprise|ent|domain)=([a-z0-9.-]+\.[a-z]{2,})/i.exec(token)?.[1]
  return ent ? `https://copilot-api.${ent.replace(/^https?:\/\//i, '').replace(/\/+$/, '')}` : COPILOT_API_BASE_DEFAULT
}

export const copilotAuthHeaders = (c: CopilotCredential): Record<string, string> => ({ Authorization: `Bearer ${c.access}`, 'User-Agent': COPILOT_USER_AGENT, ...STATIC_HEADERS })
export const copilotRequestHeaders = (o: { readonly hasImages?: boolean; readonly lastMessageRole?: string } = {}): Record<string, string> => ({
  'X-Initiator': o.lastMessageRole?.trim().toLowerCase() === 'user' ? 'user' : 'agent', 'Openai-Intent': 'conversation-edits',
  ...(o.hasImages ? { 'Copilot-Vision-Request': 'true' } : {}),
})

export async function fetchCopilotModels(
  credential: CopilotCredential,
  options: { readonly apiBase?: string; readonly fetchImplementation?: typeof fetch; readonly signal?: AbortSignal; readonly sleep?: (ms: number) => Promise<void> } = {},
): Promise<string[]> {
  const url = `${(options.apiBase ?? copilotApiBase(credential.access)).replace(/\/+$/, '')}/models`
  for (let attempt = 0; ; attempt += 1) {
    options.signal?.throwIfAborted()
    const deadline = requestDeadline(COPILOT_REQUEST_TIMEOUT_MS, 'Copilot request', options.signal)
    try {
      const response = await (options.fetchImplementation ?? fetch)(url, {
        headers: { ...copilotAuthHeaders(credential), 'X-GitHub-Api-Version': COPILOT_MODELS_API_VERSION }, signal: deadline.signal,
      })
      if (response.status === 429 && attempt < 2) {
        const ra = Number(response.headers.get('retry-after'))
        await response.body?.cancel(); deadline.dispose()
        await retryDelay((Number.isFinite(ra) && ra >= 0 ? Math.min(ra, 30) : 1) * 1_000, options.signal, options.sleep)
        continue
      }
      if (!response.ok) throw new ProviderError(COPILOT_PROVIDER, `Copilot model list request failed (${response.status}): ${(await response.text()).slice(0, 512)}`)
      const payload = asRecord(await response.json())
      deadline.signal.throwIfAborted()
      const ids: string[] = []
      for (const entry of Array.isArray(payload?.data) ? payload.data : []) {
        const rec = asRecord(entry), caps = asRecord(rec?.capabilities), state = stringField(asRecord(rec?.policy), 'state')
        if (!rec || asRecord(caps?.supports)?.tool_calls === false || caps?.tool_calls === false || (state !== undefined && state !== 'enabled') || rec.model_picker_enabled === false) continue
        const id = stringField(rec, 'id'); if (id) ids.push(id)
      }
      return ids
    } finally { deadline.dispose() }
  }
}

export class CopilotSession extends OAuthFileSession<CopilotCredential> {
  private pending: Promise<CopilotCredential> | undefined
  constructor(options: CopilotSessionOptions = {}) { super('copilot.json', options) }

  async credential(signal?: AbortSignal): Promise<CopilotCredential> {
    if (signal?.aborted) throw signal.reason ?? new Error('Copilot credential request aborted')
    let flight = this.pending
    if (!flight) {
      const tracked = this.resolve().finally(() => { if (this.pending === tracked) this.pending = undefined })
      void tracked.catch(() => undefined); this.pending = tracked; flight = tracked
    }
    return awaitWithAbort(flight, signal, () => new Error('Copilot credential request aborted'))
  }

  async refresh(credential: CopilotCredential, signal?: AbortSignal): Promise<CopilotCredential> {
    if (!credential.refresh) throw new ConfigurationError('copilot_auth', "Copilot credential carries no refresh token. Run 'xerxes auth login copilot'.")
    const fresh = await this.exchange(credential.refresh, signal), enterpriseUrl = fresh.enterpriseUrl ?? credential.enterpriseUrl
    const next: CopilotCredential = {
      access: fresh.access, refresh: credential.refresh, expires: fresh.expires,
      ...(enterpriseUrl === undefined ? {} : { enterpriseUrl }),
      ...(credential.availableModelIds === undefined ? {} : { availableModelIds: credential.availableModelIds }),
    }
    await this.persist(next)
    return next
  }

  async login(onUserCode: (userCode: string, verificationUri: string) => void, signal?: AbortSignal): Promise<CopilotCredential> {
    const device = await this.startDeviceFlow(signal)
    onUserCode(device.userCode, device.verificationUri)
    const githubToken = await this.pollForDeviceToken(device, signal), fresh = await this.exchange(githubToken, signal)
    const cred: CopilotCredential = { access: fresh.access, refresh: githubToken, expires: fresh.expires, ...(fresh.enterpriseUrl === undefined ? {} : { enterpriseUrl: fresh.enterpriseUrl }) }
    await this.persist(cred)
    return cred
  }

  protected parseStored(rec: Record<string, unknown>): CopilotCredential | undefined {
    const access = stringField(rec, 'access'), refresh = stringField(rec, 'refresh'), expires = finiteNumber(rec.expires)
    if (!access || !refresh || expires === undefined) return undefined
    const enterpriseUrl = stringField(rec, 'enterpriseUrl')
    const availableModelIds = Array.isArray(rec.availableModelIds) ? rec.availableModelIds.filter((id): id is string => typeof id === 'string' && id.length > 0) : undefined
    return { access, refresh, expires, ...(enterpriseUrl ? { enterpriseUrl } : {}), ...(availableModelIds?.length ? { availableModelIds } : {}) }
  }

  private async resolve(signal?: AbortSignal): Promise<CopilotCredential> {
    const stored = await this.stored(), refresh = stored?.refresh ?? envFirst(this.environment, ['COPILOT_GITHUB_TOKEN', 'GH_TOKEN', 'GITHUB_TOKEN'])
    if (!refresh) throw new ConfigurationError('copilot_auth', "No Copilot session found. Run 'xerxes auth login copilot', or set COPILOT_GITHUB_TOKEN.")
    if (stored && stored.access && !this.isExpired(stored.expires, COPILOT_REFRESH_SKEW_SECONDS)) return { ...stored, refresh }
    return this.refresh({ access: stored?.access ?? '', refresh, expires: stored?.expires ?? 0, ...(stored?.enterpriseUrl ? { enterpriseUrl: stored.enterpriseUrl } : {}) }, signal)
  }

  private async startDeviceFlow(signal?: AbortSignal): Promise<DeviceFlowStart> {
    const res = await postFormRequest(COPILOT_DEVICE_CODE_URL, { client_id: COPILOT_CLIENT_ID, scope: COPILOT_SCOPE }, { ...this.fetchOpt(), ...(signal ? { signal } : {}), timeoutMs: COPILOT_REQUEST_TIMEOUT_MS, timeoutLabel: 'Copilot request' })
    const p = asRecord(await res.json()), deviceCode = stringField(p, 'device_code'), userCode = stringField(p, 'user_code'), verificationUri = stringField(p, 'verification_uri')
    if (!deviceCode || !userCode || !verificationUri) throw new ProviderError(COPILOT_PROVIDER, 'device flow start returned an incomplete payload')
    return { deviceCode, userCode, verificationUri, intervalSeconds: finiteNumber(p?.interval) ?? 5, expiresInSeconds: finiteNumber(p?.expires_in) ?? 900 }
  }

  private async pollForDeviceToken(device: DeviceFlowStart, signal?: AbortSignal): Promise<string> {
    const deadline = this.now() + device.expiresInSeconds
    let interval = device.intervalSeconds
    for (;;) {
      signal?.throwIfAborted()
      if (this.now() > deadline) throw new ProviderError(COPILOT_PROVIDER, 'device code expired before authorization completed')
      await retryDelay(Math.max(0, interval) * 1_000, signal, this.sleep)
      const res = await postFormRequest(COPILOT_TOKEN_URL, { client_id: COPILOT_CLIENT_ID, device_code: device.deviceCode, grant_type: COPILOT_DEVICE_GRANT_TYPE }, { ...this.fetchOpt(), ...(signal ? { signal } : {}), timeoutMs: COPILOT_REQUEST_TIMEOUT_MS, timeoutLabel: 'Copilot request' })
      const p = asRecord(await res.json()), token = stringField(p, 'access_token')
      if (token) return token
      const err = stringField(p, 'error')
      if (err === 'authorization_pending') continue
      if (err === 'slow_down') { interval += 5; continue }
      throw new ProviderError(COPILOT_PROVIDER, `device flow failed: ${err ?? 'unknown error'}`)
    }
  }

  private async exchange(githubToken: string, signal?: AbortSignal): Promise<{ access: string; enterpriseUrl?: string; expires: number }> {
    const deadline = requestDeadline(COPILOT_REQUEST_TIMEOUT_MS, 'Copilot request', signal)
    let res: Response
    try { res = await (this.fetchImplementation ?? fetch)(COPILOT_TOKEN_EXCHANGE_URL, { headers: { Authorization: `Bearer ${githubToken}`, ...STATIC_HEADERS }, signal: deadline.signal }) }
    finally { deadline.dispose() }
    if (!res.ok) throw new ProviderError(COPILOT_PROVIDER, `Copilot token exchange failed (${res.status}): ${(await res.text()).slice(0, 512)}`)
    const p = asRecord(await res.json()), access = stringField(p, 'token')
    if (!access) throw new ProviderError(COPILOT_PROVIDER, 'Copilot token exchange returned no token')
    const expiresAt = finiteNumber(p?.expires_at), refreshIn = finiteNumber(p?.refresh_in)
    if (expiresAt === undefined && refreshIn === undefined) throw new ProviderError(COPILOT_PROVIDER, 'Copilot token exchange reported no expiry')
    const api = stringField(asRecord(p?.endpoints), 'api')
    let isIndividual = false; try { isIndividual = api !== undefined && new URL(api).host === new URL(COPILOT_API_BASE_DEFAULT).host } catch { /* false */ }
    return { access, expires: expiresAt ?? Math.floor(this.now()) + refreshIn!, ...(api && !isIndividual ? { enterpriseUrl: api } : {}) }
  }
}
