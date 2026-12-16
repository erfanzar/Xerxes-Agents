// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { join } from 'node:path'

import { ConfigurationError, ProviderError } from '../core/errors.js'
import { asRecord } from '../core/parse.js'
import { reportModelCapability } from '../llms/modelsDev.js'
import { buildAuthorizeUrl, OAuthToken, type OAuthConfig, type OAuthFetch } from '../mcp/oauth.js'
import { defaultNowSeconds, requestDeadline, sharedFlightByKey, stringField } from './oauthFlows.js'
import { CredentialConflictError, CredentialStorage } from './storage.js'

export const CODEX_PROVIDER = 'openai-codex', CODEX_CLIENT_ID = 'app_EMoamEEZ73f0CkXaXp7hrann'
export const CODEX_AUTHORIZE_URL = 'https://auth.openai.com/oauth/authorize'
export const CODEX_TOKEN_URL = 'https://auth.openai.com/oauth/token'
export const CODEX_REVOKE_URL = 'https://auth.openai.com/oauth/revoke'
export const CODEX_BASE_URL = 'https://chatgpt.com/backend-api/codex'
export const CODEX_SCOPES = ['openid', 'profile', 'email', 'offline_access'] as const
export const CODEX_ORIGINATOR = 'codex_cli_rs', CODEX_REFRESH_SKEW_SECONDS = 120, CODEX_REQUEST_TIMEOUT_MS = 15_000, CODEX_CLIENT_VERSION = '1.0.0'

export interface CodexClaims { readonly accountId: string | undefined; readonly email: string | undefined; readonly expiresAt: number | undefined; readonly planType: string | undefined }
export interface CodexCredential { readonly accessToken: string; readonly accountId: string | undefined; readonly planType: string | undefined }
export interface CodexSessionOptions {
  readonly environment?: Readonly<Record<string, string | undefined>>; readonly fetchImplementation?: OAuthFetch
  readonly homeDirectory?: string; readonly now?: () => number; readonly storage?: CredentialStorage
}
export interface CodexReasoningLevel { readonly description: string | undefined; readonly effort: string }
export interface CodexModel {
  readonly contextLimit: number | undefined; readonly defaultReasoningLevel: string | undefined; readonly displayName: string | undefined
  readonly harnessCoupled: boolean; readonly id: string; readonly reasoningLevels: readonly CodexReasoningLevel[]
}
export interface CodexModelCatalogOptions { readonly baseUrl?: string; readonly fetchImplementation?: typeof fetch; readonly excludeHarnessModels?: boolean; readonly signal?: AbortSignal }

export const codexOAuthConfig = (redirectUri: string, env: Readonly<Record<string, string | undefined>> = process.env): OAuthConfig => ({
  clientId: env.CODEX_APP_SERVER_LOGIN_CLIENT_ID?.trim() || CODEX_CLIENT_ID,
  authorizeUrl: CODEX_AUTHORIZE_URL,
  tokenUrl: env.CODEX_REFRESH_TOKEN_URL_OVERRIDE?.trim() || CODEX_TOKEN_URL,
  scopes: [...CODEX_SCOPES], redirectUri,
})
export const codexBaseUrl = (env: Readonly<Record<string, string | undefined>> = process.env): string => env.CODEX_BASE_URL?.trim() || CODEX_BASE_URL
export const codexCliHome = (env: Readonly<Record<string, string | undefined>> = process.env, homeDirectory = homedir()): string => env.CODEX_HOME?.trim() || join(homeDirectory, '.codex')

export function decodeJwtClaims(token: string): Record<string, unknown> | undefined {
  const payload = token.split('.')[1]
  if (!payload) return undefined
  try { return asRecord(JSON.parse(Buffer.from(payload, 'base64url').toString('utf8'))) } catch { return undefined }
}

export function codexClaims(accessToken: string): CodexClaims {
  const claims = decodeJwtClaims(accessToken) ?? {}, auth = asRecord(claims['https://api.openai.com/auth']), profile = asRecord(claims['https://api.openai.com/profile'])
  return { accountId: stringField(auth, 'chatgpt_account_id'), email: stringField(profile, 'email'), expiresAt: typeof claims.exp === 'number' ? claims.exp : undefined, planType: stringField(auth, 'chatgpt_plan_type') }
}

export async function importCodexCliTokens(env: Readonly<Record<string, string | undefined>> = process.env, homeDirectory = homedir()): Promise<OAuthToken | undefined> {
  let parsed: unknown
  try { parsed = JSON.parse(await readFile(join(codexCliHome(env, homeDirectory), 'auth.json'), 'utf8')) } catch { return undefined }
  const tokens = asRecord(asRecord(parsed)?.tokens), accessToken = stringField(tokens, 'access_token')
  if (!accessToken) return undefined
  const refresh = stringField(tokens, 'refresh_token'), expiresAt = codexClaims(accessToken).expiresAt
  return new OAuthToken({ accessToken, ...(refresh === undefined ? {} : { refreshToken: refresh }), ...(expiresAt === undefined ? {} : { expiresAt }), scopes: [...CODEX_SCOPES] })
}

/** Process-global single-flight registry keyed by resolved credential directory. */
const credentialFlightsByStoragePath = new Map<string, Promise<CodexCredential>>()
const isInvalidGrantError = (e: unknown): boolean => e instanceof ProviderError && /invalid_grant|refresh_token_reused/i.test(e.message)
const credentialFrom = (token: OAuthToken): CodexCredential => { const { accountId, planType } = codexClaims(token.accessToken); return { accessToken: token.accessToken, accountId, planType } }

export class CodexSession {
  private readonly environment: Readonly<Record<string, string | undefined>>
  private readonly fetchImplementation: OAuthFetch | undefined
  private readonly homeDirectory: string
  private readonly now: () => number
  private pending: Promise<CodexCredential> | undefined
  private readonly storage: CredentialStorage

  constructor(options: CodexSessionOptions = {}) {
    this.environment = options.environment ?? process.env
    this.fetchImplementation = options.fetchImplementation
    this.homeDirectory = options.homeDirectory ?? homedir()
    this.now = options.now ?? defaultNowSeconds
    this.storage = options.storage ?? CredentialStorage.default()
  }

  /** Single-flight credential resolution; never binds caller abort signal into the shared flight. */
  async credential(_signal?: AbortSignal): Promise<CodexCredential> {
    const tracked = sharedFlightByKey(credentialFlightsByStoragePath, this.storage.baseDirectory, () => this.resolve())
      .finally(() => { if (this.pending === tracked) this.pending = undefined })
    this.pending = tracked
    return tracked
  }

  async store(token: OAuthToken, options: { readonly expectedFingerprint?: string | null } = {}): Promise<void> { await this.storage.save(CODEX_PROVIDER, token, options) }
  logout(): Promise<boolean> { return this.storage.remove(CODEX_PROVIDER) }
  stored(): Promise<OAuthToken | undefined> { return this.storage.load(CODEX_PROVIDER) }

  private async resolve(): Promise<CodexCredential> {
    const stored = await this.storage.loadWithFingerprint(CODEX_PROVIDER), cli = await importCodexCliTokens(this.environment, this.homeDirectory)
    const expected = { expectedFingerprint: stored.fingerprint }, token = this.preferCliSession(stored.token, cli) ?? stored.token ?? cli
    if (!token) throw new ConfigurationError('codex_auth', "No ChatGPT session found. Run 'xerxes auth login codex', or sign in with the Codex CLI.")
    if (!token.isExpired(CODEX_REFRESH_SKEW_SECONDS, this.now())) {
      if (token !== stored.token) await this.storeUnlessRaced(token, expected)
      return credentialFrom(token)
    }
    try { return await this.refreshAndStore(token, expected) }
    catch (error) {
      if (token === stored.token && cli && isInvalidGrantError(error) && !cli.isExpired(0, this.now())) { await this.storeUnlessRaced(cli, expected); return credentialFrom(cli) }
      if (isInvalidGrantError(error)) { const recovered = await this.retryWithRacedRefresh(token, stored.fingerprint); if (recovered) return recovered }
      throw error
    }
  }

  private async storeUnlessRaced(token: OAuthToken, expected: { readonly expectedFingerprint?: string | null }): Promise<void> {
    try { await this.store(token, expected) } catch (e) { if (!(e instanceof CredentialConflictError)) throw e }
  }

  private async refreshAndStore(token: OAuthToken, expected: { readonly expectedFingerprint?: string | null }): Promise<CodexCredential> {
    const refreshed = await this.refresh(token)
    await this.storeUnlessRaced(refreshed, expected)
    return credentialFrom(refreshed)
  }

  private async retryWithRacedRefresh(attempted: OAuthToken, fingerprint: string | null): Promise<CodexCredential | undefined> {
    const current = await this.storage.loadWithFingerprint(CODEX_PROVIDER)
    if (current.fingerprint === fingerprint || !current.token || current.token.refreshToken === attempted.refreshToken) return undefined
    if (!current.token.isExpired(CODEX_REFRESH_SKEW_SECONDS, this.now())) return credentialFrom(current.token)
    try { return await this.refreshAndStore(current.token, { expectedFingerprint: current.fingerprint }) } catch { return undefined }
  }

  private preferCliSession(stored: OAuthToken | undefined, cli: OAuthToken | undefined): OAuthToken | undefined {
    if (!stored || !cli?.refreshToken) return undefined
    const sel = codexClaims(cli.accessToken).accountId, cur = codexClaims(stored.accessToken).accountId
    if (sel && cur && sel !== cur) return cli
    if (cli.isExpired(CODEX_REFRESH_SKEW_SECONDS, this.now())) return undefined
    return (cli.expiresAt ?? 0) > (stored.expiresAt ?? 0) ? cli : undefined
  }

  private async refresh(token: OAuthToken): Promise<OAuthToken> {
    if (!token.refreshToken) throw new ConfigurationError('codex_auth', "ChatGPT session expired and carries no refresh token. Run 'xerxes auth login codex'.")
    const config = codexOAuthConfig('', this.environment)
    buildAuthorizeUrl(config, { codeChallenge: 'endpoint-validation', state: 'endpoint-validation' })
    const deadline = requestDeadline(CODEX_REQUEST_TIMEOUT_MS, 'Codex request')
    let response: Response
    try {
      response = await (this.fetchImplementation ?? fetch)(config.tokenUrl, {
        method: 'POST', headers: { Accept: 'application/json', 'Content-Type': 'application/x-www-form-urlencoded' },
        body: new URLSearchParams({ client_id: config.clientId, grant_type: 'refresh_token', refresh_token: token.refreshToken }).toString(),
        redirect: 'manual', signal: deadline.signal,
      })
    } finally { deadline.dispose() }
    if (!response.ok) {
      const body = (await response.text()).slice(0, 512)
      if (response.status === 429) {
        const retryAfter = response.headers.get('retry-after')
        throw new ProviderError(CODEX_PROVIDER, `ChatGPT plan quota is exhausted (429); the session is still valid${retryAfter ? `, retry after ${retryAfter}s` : ''}. ${body}`)
      }
      throw new ProviderError(CODEX_PROVIDER, `ChatGPT token refresh failed (${response.status}): ${body}`)
    }
    const next = OAuthToken.fromResponse(await response.json(), this.now())
    if (next.refreshToken) return next
    return new OAuthToken({
      accessToken: next.accessToken, refreshToken: token.refreshToken, tokenType: next.tokenType,
      ...(next.expiresAt === undefined ? {} : { expiresAt: next.expiresAt }), scopes: next.scopes,
    })
  }
}

export async function fetchCodexModelCatalog(credential: CodexCredential, options: CodexModelCatalogOptions = {}): Promise<readonly CodexModel[]> {
  const url = `${(options.baseUrl ?? codexBaseUrl()).replace(/\/+$/, '')}/models?client_version=${encodeURIComponent(CODEX_CLIENT_VERSION)}`
  const deadline = requestDeadline(CODEX_REQUEST_TIMEOUT_MS, 'Codex request', options.signal)
  let response: Response
  try {
    response = await (options.fetchImplementation ?? fetch)(url, { headers: { ...codexAuthHeaders(credential), Accept: 'application/json' }, signal: deadline.signal })
  } finally { deadline.dispose() }
  if (!response.ok) throw new ProviderError(CODEX_PROVIDER, `Codex model catalog request failed (${response.status}): ${(await response.text()).slice(0, 512)}`)
  const payload = asRecord(await response.json()), models: CodexModel[] = []
  for (const entry of Array.isArray(payload?.models) ? payload.models : []) {
    const rec = asRecord(entry), id = stringField(rec, 'id') ?? stringField(rec, 'slug')
    if (!id) continue
    const ctx = rec?.context_window, reasoningLevels = reasoningLevelsFrom(rec?.supported_reasoning_levels), defaultReasoningLevel = stringField(rec, 'default_reasoning_level')
    models.push({
      id, displayName: stringField(rec, 'display_name'), contextLimit: typeof ctx === 'number' && ctx > 0 ? ctx : undefined, defaultReasoningLevel,
      harnessCoupled: stringField(rec, 'tool_mode') === 'code_mode_only' || stringField(rec, 'multi_agent_version') !== undefined || rec?.use_responses_lite === true,
      reasoningLevels,
    })
    const efforts = reasoningLevels.map(l => l.effort), offEffort = efforts.find(e => e.toLowerCase() === 'none')
    const modalities: unknown = rec?.input_modalities
    reportModelCapability(CODEX_PROVIDER, id, {
      grammarTools: rec?.apply_patch_tool_type === 'freeform', toolSearch: rec?.supports_search_tool === true,
      ...(Array.isArray(modalities) ? { imageInput: modalities.includes('image') } : {}),
      ...(efforts.length ? { reasoning: { supported: true, canDisable: offEffort !== undefined, efforts: efforts.filter(e => e !== offEffort), ...(offEffort ? { offEffort } : {}), ...(defaultReasoningLevel ? { defaultEffort: defaultReasoningLevel } : {}) } } : {}),
    })
  }
  return options.excludeHarnessModels ? models.filter(m => !m.harnessCoupled) : models
}

export const codexAuthHeaders = (credential: CodexCredential, sessionId?: string): Record<string, string> => ({
  Authorization: `Bearer ${credential.accessToken}`, originator: CODEX_ORIGINATOR, 'OpenAI-Beta': 'responses=experimental',
  ...(credential.accountId ? { 'chatgpt-account-id': credential.accountId } : {}), ...(sessionId ? { session_id: sessionId } : {}),
})

function reasoningLevelsFrom(value: unknown): readonly CodexReasoningLevel[] {
  if (!Array.isArray(value)) return []
  const levels: CodexReasoningLevel[] = []
  for (const entry of value) {
    if (typeof entry === 'string' && entry.trim()) { levels.push({ effort: entry.trim(), description: undefined }); continue }
    const rec = asRecord(entry), effort = stringField(rec, 'effort')
    if (effort) levels.push({ effort, description: stringField(rec, 'description') })
  }
  return levels
}
