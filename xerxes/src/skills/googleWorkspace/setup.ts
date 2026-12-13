// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { GoogleAuthorizationRequest, GoogleAuthorizationStatus, GoogleWorkspaceOAuthClient, GoogleWorkspaceToken } from './oauth.js'

export interface GoogleWorkspaceSetupGuidance {
  readonly credentials: string
  readonly security: string
  readonly steps: readonly string[]
}

const SETUP_GUIDANCE: GoogleWorkspaceSetupGuidance = {
  credentials: 'Create a Google OAuth desktop or web client in Google Cloud and pass its values to GoogleWorkspaceOAuthClient explicitly.',
  security: 'Provide caller-owned encrypted authorization storage and a deliberate browser adapter; Xerxes does not discover token files, environment variables, or system credentials.',
  steps: [
    'Inject GoogleWorkspaceAuthorizationStorage, a fetch implementation, and GoogleWorkspaceOAuthConfig.',
    'Call beginAuthorization() to obtain a PKCE-protected browser URL, optionally using an injected browser adapter.',
    'After consent, pass the returned redirect URL or code to completeAuthorization().',
    'Inject the OAuth client into GoogleWorkspaceClient as its token provider, then dispatch structured bridge commands.',
    'Call revoke() when authorization should be removed; it revokes remotely before clearing caller-owned storage.',
  ],
}

export const googleWorkspaceSetupGuidance = (): GoogleWorkspaceSetupGuidance => ({ ...SETUP_GUIDANCE, steps: [...SETUP_GUIDANCE.steps] })

export class GoogleWorkspaceSetup {
  constructor(private readonly oauth: GoogleWorkspaceOAuthClient) {}
  guidance = (): GoogleWorkspaceSetupGuidance => googleWorkspaceSetupGuidance()
  status = (): Promise<GoogleAuthorizationStatus> => this.oauth.authorizationStatus()
  begin = (options: { readonly openBrowser?: boolean } = {}): Promise<GoogleAuthorizationRequest> => this.oauth.beginAuthorization(options)
  complete = (callbackOrCode: string, signal?: AbortSignal): Promise<GoogleWorkspaceToken> => this.oauth.completeAuthorization(callbackOrCode, signal)
  revoke = (signal?: AbortSignal): Promise<boolean> => this.oauth.revoke(signal)
}
