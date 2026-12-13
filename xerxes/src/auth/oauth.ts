// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomBytes } from 'node:crypto'

import {
  buildAuthorizeUrl,
  exchangeCode,
  generatePkcePair,
  refreshToken,
  OAuthToken,
  type OAuthConfig,
  type OAuthFetch,
  type OAuthFetchOptions,
} from '../mcp/oauth.js'

export { OAuthToken }
export type { OAuthConfig }

export interface AuthorizeContext { readonly codeVerifier: string; readonly state: string; readonly url: string }
export interface OAuthClientOptions {
  readonly fetchImplementation?: OAuthFetch
  readonly now?: () => number
  readonly stateGenerator?: () => string
}

const defaultState = (): string => Buffer.from(randomBytes(24)).toString('base64url')

export class OAuthClient {
  private readonly fetchImplementation: OAuthFetch | undefined
  private readonly now: (() => number) | undefined
  private readonly stateGenerator: () => string

  constructor(readonly config: OAuthConfig, options: OAuthClientOptions = {}) {
    this.fetchImplementation = options.fetchImplementation
    this.now = options.now
    this.stateGenerator = options.stateGenerator ?? defaultState
  }

  beginAuthorize(): AuthorizeContext {
    const { verifier, challenge } = generatePkcePair()
    const state = this.stateGenerator()
    if (!state) throw new Error('OAuth state generator returned an empty state')
    return { url: buildAuthorizeUrl(this.config, { state, codeChallenge: challenge }), state, codeVerifier: verifier }
  }

  finishAuthorize(code: string, codeVerifier: string, signal?: AbortSignal): Promise<OAuthToken> {
    return exchangeCode(this.config, { code, codeVerifier, ...this.requestOptions(signal) })
  }

  refresh(token: OAuthToken, signal?: AbortSignal): Promise<OAuthToken> {
    return refreshToken(this.config, token, this.requestOptions(signal))
  }

  private requestOptions(signal?: AbortSignal): OAuthFetchOptions {
    return {
      ...(this.fetchImplementation ? { fetchImplementation: this.fetchImplementation } : {}),
      ...(this.now ? { now: this.now } : {}),
      ...(signal ? { signal } : {}),
    }
  }
}

const preset = (authorizeUrl: string, tokenUrl: string, scopes: readonly string[]) =>
  (clientId: string): OAuthConfig => ({ clientId, authorizeUrl, tokenUrl, scopes })

export const githubPatPreset = preset('https://github.com/login/oauth/authorize', 'https://github.com/login/oauth/access_token', ['read:user'])
export const openaiPreset = preset('https://auth.openai.com/oauth/authorize', 'https://auth.openai.com/oauth/token', ['openid', 'profile'])
export const anthropicPreset = preset('https://console.anthropic.com/oauth/authorize', 'https://console.anthropic.com/oauth/token', ['openid'])
export const copilotPreset = preset('https://github.com/login/oauth/authorize', 'https://github.com/login/oauth/access_token', ['copilot'])
