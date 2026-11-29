// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { claudeExecutable } from '../auth/claudeCodeLogin.js'
import type { ProviderProfile } from '../bridge/profiles.js'
import { isOpenAiOutputTokenProvider } from '../llms/outputTokens.js'
import { resolveProvider } from '../llms/providerRegistry.js'
import { nativeSamplingDefaults } from '../llms/samplingDefaults.js'
import { DEFAULT_PERMISSION_MODE, type PermissionMode } from '../streaming/permissions.js'
import type { DaemonConfig } from './config.js'

export interface RuntimeConnection {
  readonly apiKey?: string; readonly baseUrl?: string; readonly maxTokens?: number; readonly model: string
  readonly permissionMode: PermissionMode; readonly provider?: string; readonly oauthAccountId?: string
  readonly isolatedAuth?: boolean; readonly reasoningEffort?: string; readonly responsesApi?: boolean
  readonly serviceTier?: string; readonly temperature?: number; readonly thinking?: boolean
  readonly thinkingBudget?: number; readonly topK?: number; readonly topP?: number
}

const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined)
const str = (v: unknown): string => (typeof v === 'string' ? v : '')
const bool = (v: unknown): boolean | undefined => (typeof v === 'boolean' ? v : v === 'true' || v === '1' ? true : v === 'false' || v === '0' ? false : undefined)

export function runtimeConnection(
  config: DaemonConfig,
  profile: ProviderProfile | undefined,
  options: { readonly claudeCodeChosen?: boolean; readonly claudeCodeInstalled?: () => boolean } = {},
): RuntimeConnection | undefined {
  const rt = config.runtime
  const claudeInstalled = options.claudeCodeInstalled ?? (() => claudeExecutable(process.env) !== undefined)
  const prof = profile && (profile.provider !== 'claude-code' || (options.claudeCodeChosen === true && claudeInstalled())) ? profile : undefined
  const model = str(rt.model) || prof?.model || ''
  if (!model) return undefined

  const baseUrl = str(rt.base_url) || prof?.base_url
  const apiKey = str(rt.api_key) || prof?.api_key
  const provider = str(rt.provider) || prof?.provider
  const openAi = openAiOutputTokens(model, { ...(provider ? { provider } : {}), ...(baseUrl ? { base_url: baseUrl } : {}) })
  const stripSentinel = (v: number | undefined) => (v === -1 && !openAi ? undefined : v)
  const maxTokens = stripSentinel(num(rt.max_tokens)) ?? stripSentinel(num(prof?.sampling.max_tokens))
  const defaults = nativeSamplingDefaults(model, { provider, baseUrl })
  const temperature = num(rt.temperature) ?? num(prof?.sampling.temperature) ?? defaults.temperature
  const topK = num(rt.top_k) ?? num(prof?.sampling.top_k) ?? defaults.top_k
  const topP = num(rt.top_p) ?? num(prof?.sampling.top_p)
  const responsesApi = prof?.responses_api ?? bool(rt.responses_api)
  const { thinking, reasoningEffort } = thinkingDefaults(rt, prof)
  const thinkingBudget = num(rt.thinking_budget) ?? num(prof?.sampling.thinking_budget)
  const serviceTier = str(rt.service_tier) || str(prof?.sampling.service_tier)
  return {
    model, permissionMode: runtimePermissionMode(str(rt.permission_mode)) ?? DEFAULT_PERMISSION_MODE,
    ...(baseUrl ? { baseUrl } : {}), ...(apiKey ? { apiKey } : {}), ...(provider ? { provider } : {}),
    ...(prof?.oauth_account_id ? { oauthAccountId: prof.oauth_account_id } : {}),
    ...(prof?.isolated_auth ? { isolatedAuth: true } : {}), ...(reasoningEffort ? { reasoningEffort } : {}),
    ...(responsesApi === undefined ? {} : { responsesApi }), ...(serviceTier ? { serviceTier } : {}),
    ...(maxTokens === undefined ? {} : { maxTokens }), ...(temperature === undefined ? {} : { temperature }),
    ...(thinking === undefined ? {} : { thinking }), ...(thinkingBudget === undefined ? {} : { thinkingBudget }),
    ...(topK === undefined ? {} : { topK }), ...(topP === undefined ? {} : { topP }),
  }
}

/**
 * The thinking defaults a turn starts from: daemon settings first, then the
 * profile's sampling. The runner reads them once at start; a turn also reads
 * them from its own profile as it is now (`resolveSessionProvider`), so a
 * default saved from the thinking picker reaches new tasks without a restart
 * and matches what the picker shows.
 */
export function thinkingDefaults(
  runtime: Readonly<Record<string, unknown>>,
  profile: Pick<ProviderProfile, 'sampling'> | undefined,
): { readonly thinking?: boolean; readonly reasoningEffort?: string } {
  const thinking = bool(runtime.thinking) ?? bool(profile?.sampling.thinking)
  const reasoningEffort = str(runtime.reasoning_effort) || str(profile?.sampling.reasoning_effort)
  return { ...(thinking === undefined ? {} : { thinking }), ...(reasoningEffort ? { reasoningEffort } : {}) }
}

export function openAiOutputTokens(model: string, overrides: Readonly<Record<string, unknown>>): boolean {
  try { return isOpenAiOutputTokenProvider(resolveProvider(model, overrides)) } catch { return false }
}

export const runtimePermissionMode = (v: unknown): RuntimeConnection['permissionMode'] | undefined =>
  v === 'accept-all' || v === 'auto' || v === 'manual' || v === 'plan' ? v : undefined
