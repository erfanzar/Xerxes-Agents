// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { ProviderProfile } from '../bridge/profiles.js'
import type { LlmClientFactoryOptions } from '../llms/client.js'
import { ProviderAccountRegistry } from './providerAccountRegistry.js'

/** Account identity and per-profile transport flags belong to the client factory, never to ambient defaults. */
export function profileSessionOptions(
  profile: Pick<ProviderProfile, 'oauth_account_id' | 'isolated_auth' | 'responses_api'> | undefined,
  accounts: Pick<ProviderAccountRegistry, 'sessionOptions'> = new ProviderAccountRegistry(),
): LlmClientFactoryOptions {
  const base = profile?.oauth_account_id
    ? accounts.sessionOptions(profile.oauth_account_id)
    : profile?.isolated_auth
      ? { isolatedAuth: true }
      : {}
  return profile?.responses_api === undefined ? base : { ...base, responsesApi: profile.responses_api }
}
