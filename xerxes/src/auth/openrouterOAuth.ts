// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ProviderError } from '../core/errors.js'
import { asRecord } from '../core/parse.js'
import { openInBrowser } from './codexLogin.js'
import {
  OAuthFileSession, generatePkceS256, htmlResponse, oauthCallbackHtml, parseFlowCredential,
  readJsonObject, requestDeadline, runLoopbackCallback, stringField,
  type OAuthFetch, type OAuthFlowCredential,
} from './oauthFlows.js'

export const OPENROUTER_OAUTH_PROVIDER = 'openrouter'
export const OPENROUTER_AUTHORIZE_URL = 'https://openrouter.ai/auth'
export const OPENROUTER_TOKEN_URL = 'https://openrouter.ai/api/v1/auth/keys'
export const OPENROUTER_LOGIN_TIMEOUT_MS = 5 * 60 * 1_000
const TOKEN_EXCHANGE_TIMEOUT_MS = 30_000

export interface OpenRouterLoginOptions {
  readonly signal?: AbortSignal; readonly timeoutMs?: number; readonly openUrl?: (url: string) => void
  readonly fetchImplementation?: OAuthFetch; readonly manualInput?: () => Promise<string | undefined>
}

export function parseOpenRouterAuthorizationInput(input: string): string | undefined {
  const value = input.trim()
  if (!value) return undefined
  try { return new URL(value).searchParams.get('code') ?? undefined } catch { /* not a URL */ }
  return value.includes('code=') ? (new URLSearchParams(value).get('code') ?? undefined) : value
}

export async function exchangeOpenRouterAuthorizationCode(
  code: string, verifier: string, signal?: AbortSignal, context: { readonly fetchImplementation?: OAuthFetch } = {},
): Promise<OAuthFlowCredential> {
  if (signal?.aborted) throw new Error('Login cancelled')
  const deadline = requestDeadline(TOKEN_EXCHANGE_TIMEOUT_MS, 'OpenRouter OAuth token exchange', signal)
  let response: Response, body: Record<string, unknown> = {}
  try {
    response = await (context.fetchImplementation ?? fetch)(OPENROUTER_TOKEN_URL, {
      method: 'POST', headers: { accept: 'application/json', 'content-type': 'application/json' },
      body: JSON.stringify({ code, code_verifier: verifier, code_challenge_method: 'S256' }), signal: deadline.signal,
    })
    const parsed = await readJsonObject(response)
    if (parsed) body = parsed
    else if (response.ok) throw new ProviderError(OPENROUTER_OAUTH_PROVIDER, 'OpenRouter OAuth returned invalid JSON')
  } catch (error) {
    if (signal?.aborted) throw new Error('Login cancelled')
    if (deadline.signal.aborted) throw new Error('OpenRouter OAuth token exchange timed out')
    throw error
  } finally { deadline.dispose() }
  if (!response.ok) {
    const detail = stringField(body, 'error_description') ?? stringField(body, 'message') ?? stringField(body, 'error') ?? stringField(asRecord(body.error), 'message')
    throw new ProviderError(OPENROUTER_OAUTH_PROVIDER, `OpenRouter OAuth key exchange failed (HTTP ${response.status})${detail ? `: ${detail}` : ''}`)
  }
  const key = stringField(body, 'key')
  if (!key) throw new ProviderError(OPENROUTER_OAUTH_PROVIDER, 'OpenRouter OAuth response carries no "key"')
  return { access: key, refresh: '', expires: Number.MAX_SAFE_INTEGER }
}

export class OpenRouterOAuthSession extends OAuthFileSession<OAuthFlowCredential> {
  constructor(options: { readonly xerxesHome?: string; readonly now?: () => number } = {}) { super('openrouter-oauth.json', options) }

  async credential(signal?: AbortSignal): Promise<OAuthFlowCredential> {
    signal?.throwIfAborted()
    const stored = await this.stored()
    if (stored) return stored
    throw new ConfigurationError('openrouter_oauth', "No OpenRouter OAuth session found. Run 'xerxes auth login openrouter'.")
  }

  async refresh(credential: OAuthFlowCredential, _signal?: AbortSignal): Promise<OAuthFlowCredential> { return credential }

  async login(options: OpenRouterLoginOptions = {}): Promise<OAuthFlowCredential> {
    if (options.signal?.aborted) throw new Error('Login cancelled')
    const { verifier, challenge } = await generatePkceS256()
    const callbackPath = `/oauth/callback/${crypto.randomUUID()}`
    const fetchCtx = options.fetchImplementation ? { fetchImplementation: options.fetchImplementation } : {}
    let claimed = false, manualInput: string | undefined, manualError: Error | undefined

    const cb = runLoopbackCallback<OAuthFlowCredential | undefined>({
      port: 0, timeoutMs: options.timeoutMs ?? OPENROUTER_LOGIN_TIMEOUT_MS,
      ...(options.signal ? { signal: options.signal } : {}),
      onTimeout: () => new Error('OpenRouter OAuth login timed out'),
      onAbort: () => new Error('Login cancelled'),
      fetch(request, finish) {
        const url = new URL(request.url)
        if (url.pathname !== callbackPath) return htmlResponse(oauthCallbackHtml('error', 'OAuth callback route not found.'), 404)
        if (claimed) return htmlResponse(oauthCallbackHtml('error', 'This OAuth callback has already been used.'), 409)
        const err = url.searchParams.get('error')
        if (err) {
          const desc = url.searchParams.get('error_description') ?? err
          finish(undefined, new Error(`OpenRouter authorization failed: ${desc}`))
          return htmlResponse(oauthCallbackHtml('error', 'OpenRouter authorization was denied.', desc), 400)
        }
        const code = url.searchParams.get('code')
        if (!code) return htmlResponse(oauthCallbackHtml('error', 'OpenRouter returned no authorization code.'), 400)
        claimed = true
        return exchangeOpenRouterAuthorizationCode(code, verifier, options.signal, fetchCtx).then(
          result => { finish(result); return htmlResponse(oauthCallbackHtml('success', 'Signed in to OpenRouter. You may now close this page.')) },
          e => {
            const msg = e instanceof Error ? e.message : 'Unknown token exchange error'
            finish(undefined, e instanceof Error ? e : new Error(msg))
            return htmlResponse(oauthCallbackHtml('error', 'OpenRouter key exchange failed.', msg), 502)
          },
        )
      },
    })
    if (!cb.port) { cb.close(); throw new Error('Could not determine the OpenRouter OAuth callback port') }

    const authorizeUrl = new URL(OPENROUTER_AUTHORIZE_URL)
    authorizeUrl.search = new URLSearchParams({ callback_url: `http://127.0.0.1:${cb.port}${callbackPath}`, code_challenge: challenge, code_challenge_method: 'S256' }).toString()
    const manualPromise = options.manualInput?.().then(
      input => { manualInput = input; if (!claimed) cb.finish(undefined) },
      error => { manualError = error instanceof Error ? error : new Error(String(error)); if (!claimed) cb.finish(undefined) },
    )
    try {
      ;(options.openUrl ?? openInBrowser)(authorizeUrl.toString())
      const cred = await cb.result
      if (manualError) throw manualError
      if (cred) { await this.persist(cred); return cred }
      await manualPromise
      if (manualError) throw manualError
      const code = manualInput ? parseOpenRouterAuthorizationInput(manualInput) : undefined
      if (!code) throw new Error('Missing authorization code')
      const manual = await exchangeOpenRouterAuthorizationCode(code, verifier, options.signal, fetchCtx)
      await this.persist(manual)
      return manual
    } finally { void manualPromise; cb.close() }
  }

  protected parseStored(record: Record<string, unknown>): OAuthFlowCredential | undefined { return parseFlowCredential(record, false) }
}
