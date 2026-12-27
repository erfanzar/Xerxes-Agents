// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ProviderError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import { openInBrowser } from './codexLogin.js'
import {
  OAuthFileSession, constantTimeEquals, envFirst, generatePkceS256, htmlResponse, oauthCallbackHtml,
  parseFlowCredential, readJsonObject, requestDeadline, runLoopbackCallback, sharedCredentialFlight,
  type OAuthFetch, type OAuthFlowCredential, type OAuthSessionBaseOptions,
} from './oauthFlows.js'

export const ANTHROPIC_OAUTH_PROVIDER = 'anthropic'
export const ANTHROPIC_OAUTH_CLIENT_ID = '9d1c250a-e61b-44d9-88ed-5944d1962f5e'
export const ANTHROPIC_AUTHORIZE_URL = 'https://claude.ai/oauth/authorize'
export const ANTHROPIC_TOKEN_URL = 'https://platform.claude.com/v1/oauth/token'
export const ANTHROPIC_CALLBACK_PORT = 53_692
export const ANTHROPIC_CALLBACK_PATH = '/callback'
export const ANTHROPIC_REDIRECT_URI = `http://localhost:${ANTHROPIC_CALLBACK_PORT}${ANTHROPIC_CALLBACK_PATH}`
export const ANTHROPIC_OAUTH_SCOPES = 'org:create_api_key user:profile user:inference user:sessions:claude_code user:mcp_servers user:file_upload'
export const ANTHROPIC_REFRESH_SKEW_SECONDS = 300
export const ANTHROPIC_REQUEST_TIMEOUT_MS = 30_000
export const ANTHROPIC_LOGIN_TIMEOUT_MS = 10 * 60 * 1_000
export const CLAUDE_CODE_USER_AGENT = 'claude-cli/2.1.75'
export const ANTHROPIC_OAUTH_IDENTITY_PROMPT = 'You are Claude Code, Anthropic\u2019s official CLI for Claude.'

export type AnthropicEnvironment = Readonly<Record<string, string | undefined>>
export type AnthropicOAuthSessionOptions = OAuthSessionBaseOptions
export interface AnthropicLoginOptions {
  readonly signal?: AbortSignal; readonly timeoutMs?: number; readonly openUrl?: (url: string) => void
  readonly onAuthorizationUrl?: (url: string) => void; readonly callbackHost?: string; readonly callbackPort?: number
  readonly manualInput?: () => Promise<string | undefined>
}

export const isAnthropicOAuthToken = (token: string): boolean => token.includes('sk-ant-oat')
export const anthropicOAuthHeaders = (accessToken: string, isOAuthToken: boolean): Record<string, string> => isOAuthToken
  ? { Authorization: `Bearer ${accessToken}`, 'anthropic-beta': 'claude-code-20250219,oauth-2025-04-20', 'User-Agent': CLAUDE_CODE_USER_AGENT, 'x-app': 'cli' }
  : { Authorization: `Bearer ${accessToken}` }

const claudeCodeToolLookup = new Map([
  'Read', 'Write', 'Edit', 'Bash', 'Grep', 'Glob', 'AskUserQuestion', 'EnterPlanMode', 'ExitPlanMode',
  'KillShell', 'NotebookEdit', 'Skill', 'Task', 'TaskOutput', 'TodoWrite', 'WebFetch', 'WebSearch',
].map(n => [n.toLowerCase(), n]))
export const toClaudeCodeToolName = (name: string): string => claudeCodeToolLookup.get(name.toLowerCase()) ?? name

export function parseAnthropicAuthorizationInput(input: string): { code?: string; state?: string } {
  const value = input.trim()
  if (!value) return {}
  const pick = (code: string | null | undefined, state: string | null | undefined) => ({ ...(code == null ? {} : { code }), ...(state == null ? {} : { state }) })
  try { const u = new URL(value); return pick(u.searchParams.get('code'), u.searchParams.get('state')) } catch { /* not a URL */ }
  if (value.includes('#')) { const [code, state] = value.split('#', 2); return pick(code, state) }
  if (value.includes('code=')) { const p = new URLSearchParams(value); return pick(p.get('code'), p.get('state')) }
  return { code: value }
}

interface Ctx { readonly fetchImplementation?: OAuthFetch }

async function postJson(url: string, body: Record<string, string>, signal: AbortSignal | undefined, ctx: Ctx = {}): Promise<Record<string, unknown>> {
  const deadline = requestDeadline(ANTHROPIC_REQUEST_TIMEOUT_MS, 'Anthropic request', signal)
  let response: Response
  try {
    response = await (ctx.fetchImplementation ?? fetch)(url, {
      method: 'POST', headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(body), signal: deadline.signal,
    })
  } finally { deadline.dispose() }
  const payload = await readJsonObject(response)
  if (!response.ok) throw new ProviderError(ANTHROPIC_OAUTH_PROVIDER, `Anthropic token request failed (HTTP ${response.status})${payload ? `: ${JSON.stringify(payload).slice(0, 512)}` : ''}`)
  if (!payload) throw new ProviderError(ANTHROPIC_OAUTH_PROVIDER, 'Anthropic token request returned invalid JSON')
  return payload
}

function credentialFromTokenResponse(p: Record<string, unknown>, nowMs: number): OAuthFlowCredential {
  const { access_token: access, refresh_token: refresh, expires_in: expiresIn, scope } = p
  if (typeof access !== 'string' || !access || typeof refresh !== 'string' || !refresh || typeof expiresIn !== 'number' || !Number.isFinite(expiresIn) || expiresIn <= 0) {
    throw new ProviderError(ANTHROPIC_OAUTH_PROVIDER, `Anthropic token response missing fields: ${JSON.stringify(p).slice(0, 512)}`)
  }
  const email = isRecord(p.account) ? p.account.email_address : undefined
  return { access, refresh, expires: Math.floor(nowMs / 1_000 + expiresIn), ...(typeof scope === 'string' && scope ? { scope } : {}), ...(typeof email === 'string' && email ? { email } : {}) }
}

export async function exchangeAnthropicAuthorizationCode(code: string, state: string, verifier: string, signal?: AbortSignal, ctx: Ctx = {}): Promise<OAuthFlowCredential> {
  return credentialFromTokenResponse(await postJson(ANTHROPIC_TOKEN_URL, {
    grant_type: 'authorization_code', client_id: ANTHROPIC_OAUTH_CLIENT_ID, code, state, redirect_uri: ANTHROPIC_REDIRECT_URI, code_verifier: verifier,
  }, signal, ctx), Date.now())
}

export async function refreshAnthropicToken(refreshToken: string, signal?: AbortSignal, ctx: Ctx = {}): Promise<OAuthFlowCredential> {
  return credentialFromTokenResponse(await postJson(ANTHROPIC_TOKEN_URL, {
    grant_type: 'refresh_token', client_id: ANTHROPIC_OAUTH_CLIENT_ID, refresh_token: refreshToken,
  }, signal, ctx), Date.now())
}

async function loginWithBrowserFlow(options: AnthropicLoginOptions, pkce: { verifier: string; challenge: string }, ctx: Ctx = {}): Promise<OAuthFlowCredential> {
  const expectedState = pkce.verifier
  const authorizeUrl = `${ANTHROPIC_AUTHORIZE_URL}?${new URLSearchParams({
    code: 'true', client_id: ANTHROPIC_OAUTH_CLIENT_ID, response_type: 'code', redirect_uri: ANTHROPIC_REDIRECT_URI,
    scope: ANTHROPIC_OAUTH_SCOPES, code_challenge: pkce.challenge, code_challenge_method: 'S256', state: expectedState,
  })}`
  options.onAuthorizationUrl?.(authorizeUrl)

  const cb = runLoopbackCallback<{ code?: string; state?: string }>({
    hostname: options.callbackHost ?? '127.0.0.1',
    port: options.callbackPort ?? ANTHROPIC_CALLBACK_PORT,
    timeoutMs: options.timeoutMs ?? ANTHROPIC_LOGIN_TIMEOUT_MS,
    ...(options.signal ? { signal: options.signal } : {}),
    onTimeout: () => new Error('Anthropic sign-in timed out before the browser returned'),
    onAbort: () => new Error('Login cancelled'),
    fetch(request, finish) {
      const url = new URL(request.url)
      if (url.pathname !== ANTHROPIC_CALLBACK_PATH) return htmlResponse(oauthCallbackHtml('error', 'Callback route not found.'), 404)
      const error = url.searchParams.get('error')
      if (error) {
        // Declined in the browser: say so in the app at once instead of waiting for the time limit.
        if (constantTimeEquals(url.searchParams.get('state') ?? '', expectedState)) finish(undefined, new Error(`Anthropic sign-in was not completed: ${error}`))
        return htmlResponse(oauthCallbackHtml('error', 'You are not signed in. Go back to Xerxes to try again.', `Error: ${error}`), 400)
      }
      const code = url.searchParams.get('code'), state = url.searchParams.get('state')
      if (!code || !state) return htmlResponse(oauthCallbackHtml('error', 'Missing code or state parameter.'), 400)
      if (!constantTimeEquals(state, expectedState)) return htmlResponse(oauthCallbackHtml('error', 'State mismatch.'), 400)
      finish({ code, state })
      return htmlResponse(oauthCallbackHtml('success', 'You can close this page and go back to Xerxes.'))
    },
  })

  const manualPromise = options.manualInput?.().then(
    input => {
      if (!input) { cb.finish({}); return }
      const parsed = parseAnthropicAuthorizationInput(input)
      if (parsed.state && parsed.state !== pkce.verifier) cb.finish(undefined, new Error('OAuth state mismatch'))
      else cb.finish({ ...(parsed.code === undefined ? {} : { code: parsed.code }), state: parsed.state ?? pkce.verifier })
    },
    err => cb.finish(undefined, err instanceof Error ? err : new Error(String(err))),
  )
  ;(options.openUrl ?? openInBrowser)(authorizeUrl)

  try {
    const { code, state } = await cb.result
    if (options.signal?.aborted) throw new Error('Login cancelled')
    if (!code) throw new Error('Missing authorization code')
    if (!state) throw new Error('Missing OAuth state')
    return await exchangeAnthropicAuthorizationCode(code, state, pkce.verifier, options.signal, ctx)
  } finally { void manualPromise; cb.close() }
}

export class AnthropicOAuthSession extends OAuthFileSession<OAuthFlowCredential> {
  constructor(options: AnthropicOAuthSessionOptions = {}) { super('anthropic-oauth.json', options) }
  credential(signal?: AbortSignal): Promise<OAuthFlowCredential> { return sharedCredentialFlight(this.storedPath(), () => this.resolve(), signal) }
  async refresh(credential: OAuthFlowCredential, signal?: AbortSignal): Promise<OAuthFlowCredential> {
    if (!credential.refresh) throw new ConfigurationError('anthropic_oauth', "Anthropic credential carries no refresh token. Run 'xerxes auth login anthropic'.")
    const next: OAuthFlowCredential = { ...(credential.email ? { email: credential.email } : {}), ...await refreshAnthropicToken(credential.refresh, signal, this.fetchOpt()) }
    await this.persist(next)
    return next
  }
  async login(options: AnthropicLoginOptions = {}): Promise<OAuthFlowCredential> {
    const credential = await loginWithBrowserFlow(options, await generatePkceS256(), this.fetchOpt())
    await this.persist(credential)
    return credential
  }
  protected parseStored(record: Record<string, unknown>): OAuthFlowCredential | undefined { return parseFlowCredential(record, true) }
  private async resolve(): Promise<OAuthFlowCredential> {
    const stored = await this.stored()
    if (stored && !this.isExpired(stored.expires, ANTHROPIC_REFRESH_SKEW_SECONDS)) return stored
    if (stored) return this.refresh(stored)
    const ambient = envFirst(this.environment, ['ANTHROPIC_AUTH_TOKEN', 'ANTHROPIC_OAUTH_TOKEN'])
    if (ambient) return { access: ambient, refresh: '', expires: Number.MAX_SAFE_INTEGER }
    throw new ConfigurationError('anthropic_oauth', "No Anthropic subscription session found. Run 'xerxes auth login anthropic'.")
  }
}
