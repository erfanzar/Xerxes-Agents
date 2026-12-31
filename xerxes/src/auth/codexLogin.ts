// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn } from 'node:child_process'

import { ProviderError } from '../core/errors.js'
import { buildAuthorizeUrl, exchangeCode, generatePkcePair, OAuthToken, type OAuthFetch } from '../mcp/oauth.js'
import { CODEX_PROVIDER, codexOAuthConfig } from './codexAuth.js'
import { parseBrowserReturn, runLoopbackCallback } from './oauthFlows.js'

export const CODEX_CALLBACK_PORT = 1455
export const CODEX_CALLBACK_PATH = '/auth/callback'
export const CODEX_LOGIN_TIMEOUT_MS = 10 * 60 * 1_000

export interface CodexLoginOptions {
  readonly environment?: Readonly<Record<string, string | undefined>>; readonly fetchImplementation?: OAuthFetch
  readonly openUrl?: (url: string) => void; readonly onAuthorizationUrl?: (url: string) => void
  readonly port?: number; readonly signal?: AbortSignal; readonly timeoutMs?: number
}
export interface CodexLoginResult { readonly token: OAuthToken }

export const codexRedirectUri = (port = CODEX_CALLBACK_PORT): string => `http://localhost:${port}${CODEX_CALLBACK_PATH}`

export async function loginWithChatGpt(options: CodexLoginOptions = {}): Promise<CodexLoginResult> {
  const port = options.port ?? CODEX_CALLBACK_PORT
  const config = codexOAuthConfig(codexRedirectUri(port), options.environment ?? process.env)
  const { verifier, challenge } = generatePkcePair(), state = crypto.randomUUID()
  const parsed = new URL(buildAuthorizeUrl(config, { state, codeChallenge: challenge }))
  parsed.searchParams.set('id_token_add_organizations', 'true')
  parsed.searchParams.set('codex_cli_simplified_flow', 'true')
  const authorizeUrl = parsed.toString()
  options.onAuthorizationUrl?.(authorizeUrl)

  const cb = runLoopbackCallback<string>({
    port, timeoutMs: options.timeoutMs ?? CODEX_LOGIN_TIMEOUT_MS, forceStop: false,
    ...(options.signal ? { signal: options.signal } : {}),
    onTimeout: () => new ProviderError(CODEX_PROVIDER, 'ChatGPT sign-in timed out before the browser returned'),
    onAbort: () => new ProviderError(CODEX_PROVIDER, 'ChatGPT sign-in was cancelled'),
    fetch(request, finish, signInPage) {
      const result = parseBrowserReturn(request, CODEX_CALLBACK_PATH, state)
      if (result.kind === 'invalid') return signInPage('ChatGPT', 'invalid', result.status)
      if (result.kind !== 'code') {
        finish(undefined, new ProviderError(CODEX_PROVIDER, result.kind === 'denied' ? 'ChatGPT sign-in failed: access denied' : 'ChatGPT sign-in failed'))
        return signInPage('ChatGPT', result.kind, 400)
      }
      finish(result.code)
      return signInPage('ChatGPT', 'received')
    },
  })
  ;(options.openUrl ?? openInBrowser)(authorizeUrl)

  const token = await exchangeCode(config, {
    code: await cb.result, codeVerifier: verifier,
    ...(options.fetchImplementation ? { fetchImplementation: options.fetchImplementation } : {}),
    ...(options.signal ? { signal: options.signal } : {}),
  })
  return { token }
}

export function openInBrowser(url: string): void {
  const [cmd, args] = process.platform === 'darwin' ? ['open', [] as string[]]
    : process.platform === 'win32' ? ['cmd', ['/c', 'start', '']] : ['xdg-open', [] as string[]]
  try { const child = spawn(cmd, [...args, url], { detached: true, stdio: 'ignore' }); child.on('error', () => {}); child.unref() }
  catch { /* non-fatal */ }
}
