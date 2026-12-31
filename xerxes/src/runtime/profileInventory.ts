// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AgentSettingsStore } from '../agents/settingsStore.js'
import { CodexSession, fetchCodexModelCatalog, type CodexModel } from '../auth/codexAuth.js'
import { CopilotSession, fetchCopilotModels } from '../auth/copilotAuth.js'
import { profileSessionOptions } from '../auth/profileSessionOptions.js'
import { profileQuota } from '../auth/profileUsage.js'
import { reportedModelReasoning, type ProfileStore, type ProviderProfile } from '../bridge/profiles.js'
import { discoverModelCatalog, profileDiscoveryApiKey, sanitizeModelDiscoveryError } from '../daemon/modelDiscovery.js'
import type { RuntimeConnection } from '../daemon/runtimeConnection.js'
import { claudeCodeCatalog, claudeCodeReasoningLevels } from '../llms/claudeCodeCatalog.js'
import { modelsDev, reportDynamicTools, reportImageInput, reportModelCapability, type LiveReasoning } from '../llms/modelsDev.js'
import { getApiKey, getProviderConfig, isProviderName, resolveProvider } from '../llms/providerRegistry.js'
import { DEFAULT_RADIUS_GATEWAY, loadRadiusGatewayConfig, normalizeRadiusGatewayUrl } from '../llms/radiusGateway.js'
import { cardReasoningLevels, catalogReasoningLevels, fallbackReasoningLevels, liveReasoningLevels, providerReasoningLevels, selectableEfforts } from '../llms/reasoningLevels.js'
import type { ModelInventoryHost } from '../tools/modelInventoryTools.js'
import { inventoryCapabilities } from './inventoryCapabilities.js'
import { modelInventory, unavailableAgentProfile, type ModelInventoryPort } from './modelInventory.js'

export interface ProfileInventoryOptions { readonly copilotModels?: (signal?: AbortSignal) => Promise<readonly string[]> }
type InventoryProfiles = Pick<ProfileStore, 'list' | 'active' | 'get'>

export function inheritedSelectionValidator(connection: RuntimeConnection) {
  const provider = resolveProvider(connection.model, { provider: connection.provider, base_url: connection.baseUrl })
  const profile: ProviderProfile = {
    name: 'inherited', provider, model: connection.model,
    api_key: connection.apiKey || (connection.isolatedAuth ? '' : getApiKey(provider)),
    ...(connection.isolatedAuth ? { isolated_auth: true } : {}),
    ...(connection.oauthAccountId ? { oauth_account_id: connection.oauthAccountId } : {}),
    base_url: connection.baseUrl || getProviderConfig(provider).baseUrl || '', sampling: {},
  }
  const validate = profileSelectionValidator({ list: () => [{ ...profile, active: true }], active: () => profile, get: n => (n === profile.name ? profile : undefined) })
  return async (model: string, effort?: string, signal?: AbortSignal): Promise<void> => {
    signal?.throwIfAborted()
    if (model === profile.model && effort === undefined) return
    await validate(profile.name, model, effort, signal)
  }
}

async function copilotCatalog(signal?: AbortSignal): Promise<readonly string[]> {
  const credential = await new CopilotSession().credential(signal)
  signal?.throwIfAborted()
  return fetchCopilotModels(credential, { ...(signal ? { signal } : {}) })
}

export function profileInventoryHost(profiles: ProfileStore, settings: AgentSettingsStore, options: ProfileInventoryOptions = {}): ModelInventoryHost {
  return async (sessionId, params, signal) => {
    if (!sessionId.trim()) throw new Error('Inventory requires a session')
    const profileName = typeof params.provider_profile === 'string' ? params.provider_profile.trim() || undefined : undefined
    return withProfileInventory(profiles, settings, signal, port => modelInventory(port, params, signal), profileName, options)
  }
}

export function profileSelectionValidator(profiles: InventoryProfiles, options: ProfileInventoryOptions = {}) {
  return async (name: string, model: string, effort?: string, signal?: AbortSignal): Promise<void> => {
    signal?.throwIfAborted()
    if (!name.trim() || name.length > 512 || !model.trim() || model.length > 512 || (effort !== undefined && (!effort.trim() || effort.length > 64))) {
      throw new Error('Invalid agent provider/model/reasoning selection')
    }
    await withProfileInventory(profiles, undefined, signal, async port => {
      const profile = port.profiles().find(v => v.name === name)
      if (!profile) throw unavailableAgentProfile(name, model, port.profiles())
      const catalog = await port.discover(name)
      signal?.throwIfAborted()
      if (model !== profile.model && !catalog.models.some(v => v.id === model)) throw new Error(`Model is not configured or discovered for agent provider ${name}: ${model}`)
      if (effort !== undefined) {
        const reported = await port.reasoning(name, model)
        if (reported.source !== 'provider_fallback' && !reported.efforts.includes(effort)) throw new Error(`Unsupported reasoning effort for agent model ${model}: ${effort}`)
      }
    }, name, options)
  }
}

const profileIdentity = (v: ProviderProfile | undefined): string | undefined =>
  v ? JSON.stringify([v.name, v.provider, v.api_key, v.base_url, v.model, v.sampling, v.model_overrides]) : undefined

async function withProfileInventory<T>(
  profiles: InventoryProfiles, settings: AgentSettingsStore | undefined, signal: AbortSignal | undefined,
  read: (port: ModelInventoryPort) => Promise<T>, profileName?: string, options: ProfileInventoryOptions = {},
): Promise<T> {
  signal?.throwIfAborted()
  await modelsDev.load().catch(() => undefined)
  const snapshot = profiles.list(), active = profiles.active()?.name
  const selected = (name: string): ProviderProfile => {
    const p = snapshot.find(v => v.name === name)
    if (!p) throw new Error('Unknown provider profile')
    return p
  }
  let codexModels: readonly CodexModel[] = []
  const reportedReasoning = new Map<string, LiveReasoning>()
  const result = await read({
    profiles: () => snapshot.map(p => ({ name: p.name, provider: p.provider, model: p.model, active: p.name === active })),
    routingNotes: () => settings?.routingNotes() ?? [],
    quota: (name, sig) => profileQuota(selected(name), { ...(sig ? { signal: sig } : {}) }),
    discover: async name => {
      const profile = selected(name), apiKey = profileDiscoveryApiKey(profile)
      let catalog: Awaited<ReturnType<ModelInventoryPort['discover']>>
      try {
        if (profile.provider === 'claude-code') {
          catalog = { source: 'provider', models: (await claudeCodeCatalog.load()).map(e => ({ id: `claude-code/${e.value}`, ...(e.contextLimit ? { context_limit: e.contextLimit, context_source: 'provider' } : {}) })) }
        } else if (profile.provider === 'github-copilot') {
          const models = await (options.copilotModels ?? copilotCatalog)(signal)
          signal?.throwIfAborted()
          catalog = { source: 'provider', models: models.map(id => ({ id })) }
        } else if (profile.provider === 'radius') {
          const r = await loadRadiusGatewayConfig(normalizeRadiusGatewayUrl(profile.base_url.trim() || DEFAULT_RADIUS_GATEWAY), apiKey || undefined, signal)
          catalog = {
            source: 'provider',
            models: r.models.map(m => ({
              id: m.id,
              ...(Number.isSafeInteger(m.contextWindow) && m.contextWindow > 0 ? { context_limit: m.contextWindow, context_source: 'provider' } : {}),
              ...(Number.isSafeInteger(m.maxTokens) && m.maxTokens > 0 ? { max_output_tokens: m.maxTokens, output_source: 'provider' } : {}),
            })),
          }
        } else if (profile.provider === 'openai-codex') {
          const cred = await (profileSessionOptions(profile).codexSession ?? new CodexSession()).credential(signal)
          signal?.throwIfAborted()
          codexModels = await fetchCodexModelCatalog(cred, { baseUrl: profile.base_url, ...(signal ? { signal } : {}) })
          catalog = { source: 'provider', models: codexModels.map(m => ({ id: m.id, ...(m.contextLimit === undefined ? {} : { context_limit: m.contextLimit, context_source: 'provider' }) })) }
        } else {
          const items = await discoverModelCatalog({ provider: profile.provider, baseUrl: profile.base_url, apiKey, allowPrivateEndpoint: true, ...(signal ? { signal } : {}) })
          for (const m of items) {
            if (m.reasoning) reportedReasoning.set(JSON.stringify([profile.name, m.id]), m.reasoning)
            reportModelCapability(profile.provider, m.id, m.reasoning ? { reasoning: m.reasoning } : {})
            reportDynamicTools(profile.base_url, m.id, m.dynamicTools)
            reportImageInput(profile.base_url, m.id, m.imageInput)
          }
          catalog = {
            source: 'provider',
            models: items.map(m => ({
              id: m.id,
              ...(m.contextLimit === undefined ? {} : { context_limit: m.contextLimit, context_source: 'provider' }),
              ...(m.maxOutputTokens === undefined ? {} : { max_output_tokens: m.maxOutputTokens, output_source: 'provider' }),
            })),
          }
        }
      } catch (err) {
        signal?.throwIfAborted()
        if (profile.provider === 'github-copilot') throw new Error('GitHub Copilot model discovery failed; check the Copilot login and connection, then retry')
        throw new Error(sanitizeModelDiscoveryError(err, { apiKey, baseUrl: profile.base_url }))
      }
      return { ...catalog, models: catalog.models.map(m => inventoryCapabilities(profile, m)) }
    },
    reasoning: async (name, model) => {
      const profile = selected(name), provider = isProviderName(profile.provider) ? profile.provider : undefined
      const live = codexModels.find(v => v.id === model)
      if (profile.provider === 'claude-code') await claudeCodeCatalog.load().catch(() => undefined)
      await modelsDev.load()
      const levels = live?.reasoningLevels.length
        ? providerReasoningLevels(live.reasoningLevels.map(l => ({ effort: l.effort, ...(l.description === undefined ? {} : { description: l.description }) })), live.defaultReasoningLevel)
        : profile.provider === 'claude-code' ? claudeCodeReasoningLevels(claudeCodeCatalog.find(model))
          : liveReasoningLevels(reportedReasoning.get(JSON.stringify([profile.name, model])) ?? reportedModelReasoning(profile, model), 'provider')
            ?? catalogReasoningLevels(model, provider, profile.base_url) ?? cardReasoningLevels(model) ?? fallbackReasoningLevels(provider)
      return { efforts: selectableEfforts(levels), source: levels.provenance ?? 'unknown', shape: levels.shape, ...(levels.defaultEffort === undefined ? {} : { defaultEffort: levels.defaultEffort }) }
    },
  })
  signal?.throwIfAborted()
  if (profileName !== undefined && profileIdentity(profiles.get(profileName)) !== profileIdentity(selected(profileName))) {
    throw new Error('Provider profile changed during discovery; retry')
  }
  return result
}
