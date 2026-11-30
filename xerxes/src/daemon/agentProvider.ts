// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { profileSessionOptions } from '../auth/profileSessionOptions.js'
import { resolvedProfileContextLimit, resolvedProfileMaxOutputTokens, type ProfileStore, type ProviderProfile } from '../bridge/profiles.js'
import type { createLlmClient, LlmClient } from '../llms/client.js'
import { wireCapability } from '../llms/modelsDev.js'
import { getProviderConfig, resolveProvider } from '../llms/providerRegistry.js'
import type { RecoverEngine } from '../local/engineRecovery.js'
import { unavailableAgentProfile } from '../runtime/modelInventory.js'
import type { NativeSubagentHostOptions } from './subagentHost.js'

type AgentProfiles = Pick<ProfileStore, 'get'> & Partial<Pick<ProfileStore, 'list'>>
const ROUTE_ENV_KEYS: Readonly<Record<string, readonly string[]>> = {
  azure: ['AZURE_OPENAI_BASE_URL', 'AZURE_OPENAI_RESOURCE_NAME', 'AZURE_OPENAI_DEPLOYMENT_NAME_MAP', 'AZURE_OPENAI_API_VERSION'],
  'google-vertex': ['GOOGLE_CLOUD_PROJECT', 'GCLOUD_PROJECT', 'GOOGLE_CLOUD_LOCATION'],
  'amazon-bedrock': ['AWS_REGION', 'AWS_DEFAULT_REGION', 'AWS_PROFILE'],
  'cloudflare-ai-gateway': ['CLOUDFLARE_ACCOUNT_ID', 'CLOUDFLARE_GATEWAY_ID'],
  'cloudflare-workers-ai': ['CLOUDFLARE_ACCOUNT_ID', 'CLOUDFLARE_GATEWAY_ID'],
}

function lookupRoute(profiles: AgentProfiles, name: string, model: string): { profile: ProviderProfile; route: string } {
  const profile = profiles.get(name)
  if (!profile) throw unavailableAgentProfile(name, model, profiles.list?.() ?? [])
  const route = providerRouteIdentity(model, { provider: profile.provider, baseUrl: profile.base_url, ...(profile.responses_api === undefined ? {} : { responsesApi: profile.responses_api }) })
  return { profile, route }
}

function lazyClient(model: string, profile: ProviderProfile): LlmClient {
  const overrides = { api_key: profile.api_key, base_url: profile.base_url, provider: profile.provider }
  const sessionOpts = profileSessionOptions(profile)
  let inner: LlmClient | undefined
  return {
    async *stream(req, sig) { inner ??= (await import('../llms/client.js')).createLlmClient(model, overrides, sessionOpts); yield* inner.stream(req, sig) },
    async close() { await inner?.close?.() },
  }
}

/** With `recoverEngineFor`, a child whose profile points at a local engine Xerxes started gets that engine back after a crash, as the main turn does. */
export function agentProviderResolver(
  profiles: AgentProfiles, createClient?: typeof createLlmClient,
  recoverEngineFor?: (route: { readonly baseUrl: string | undefined; readonly model: string }) => RecoverEngine | undefined,
): NonNullable<NativeSubagentHostOptions['resolveProviderProfile']> {
  return (name, model, expectedRoute) => {
    const { profile, route } = lookupRoute(profiles, name, model)
    if (expectedRoute !== undefined && route !== expectedRoute) throw new Error('Agent provider route changed; restore the original provider configuration or dispatch new work')
    const recoverEngine = recoverEngineFor?.({ baseUrl: profile.base_url || undefined, model })
    return {
      llm: createClient ? createClient(model, { api_key: profile.api_key, base_url: profile.base_url, provider: profile.provider }, profileSessionOptions(profile)) : lazyClient(model, profile),
      contextLimit: c => resolvedProfileContextLimit(profile, c),
      maxOutputTokens: c => resolvedProfileMaxOutputTokens(profile, c),
      ...(recoverEngine === undefined ? {} : { recoverEngine }),
    }
  }
}

export function providerRouteIdentity(model: string, conn: { readonly provider?: string; readonly baseUrl?: string; readonly responsesApi?: boolean }): string {
  const provider = resolveProvider(model, { provider: conn.provider, base_url: conn.baseUrl }), config = getProviderConfig(provider), wire = wireCapability({ provider, model })
  const baseUrl = conn.baseUrl || (provider === 'openai-codex' ? (process.env.CODEX_BASE_URL?.trim() || 'https://chatgpt.com/backend-api/codex') : wire.apiBaseUrl ?? config.baseUrl) || ''
  return createHash('sha256').update(JSON.stringify({
    version: 1, provider, baseUrl, transport: wire.api ?? config.transport, responsesApi: conn.responsesApi === true,
    environment: (ROUTE_ENV_KEYS[provider] ?? []).map(k => [k, process.env[k] ?? '']),
  })).digest('hex')
}

export const agentProviderRouteResolver = (profiles: AgentProfiles): ((name: string, model: string) => string) =>
  (name, model) => lookupRoute(profiles, name, model).route
