// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError } from '../core/errors.js'
import { optionalString } from '../core/parse.js'
import { OpenAiCompatibleClient, type FetchImplementation } from './client.js'

export const CLOUDFLARE_WORKERS_AI_BASE_URL_TEMPLATE =
  'https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1'

export interface CloudflareWorkersAiConfig { readonly accountId: string; readonly apiKey: string }

export function resolveCloudflareWorkersAiConfig(
  env: Readonly<Record<string, string | undefined>> = process.env,
  overrides: { readonly apiKey?: string } = {},
): CloudflareWorkersAiConfig {
  const apiKey = optionalString(overrides.apiKey) ?? optionalString(env.CLOUDFLARE_API_KEY)
  const accountId = optionalString(env.CLOUDFLARE_ACCOUNT_ID)
  if (!apiKey && !accountId) throw new ConfigurationError('CLOUDFLARE_API_KEY', 'Cloudflare Workers AI needs CLOUDFLARE_API_KEY and CLOUDFLARE_ACCOUNT_ID')
  if (!apiKey) throw new ConfigurationError('CLOUDFLARE_API_KEY', 'Cloudflare Workers AI needs CLOUDFLARE_API_KEY')
  if (!accountId) throw new ConfigurationError('CLOUDFLARE_ACCOUNT_ID', 'Cloudflare Workers AI needs CLOUDFLARE_ACCOUNT_ID')
  return { accountId, apiKey }
}

export const cloudflareWorkersAiBaseUrl = (accountId: string): string =>
  CLOUDFLARE_WORKERS_AI_BASE_URL_TEMPLATE.replaceAll('{CLOUDFLARE_ACCOUNT_ID}', accountId)

export function createCloudflareWorkersAiClient(options: {
  readonly env?: Readonly<Record<string, string | undefined>>
  readonly fetchImplementation?: FetchImplementation
  readonly overrides?: { readonly apiKey?: string }
} = {}): OpenAiCompatibleClient {
  const { accountId, apiKey } = resolveCloudflareWorkersAiConfig(options.env, options.overrides)
  return new OpenAiCompatibleClient({
    apiKey,
    baseUrl: cloudflareWorkersAiBaseUrl(accountId),
    ...(options.fetchImplementation ? { fetchImplementation: options.fetchImplementation } : {}),
    providerName: 'cloudflare-workers-ai',
  })
}
