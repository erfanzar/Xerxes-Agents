// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'
import type { FetchImplementation } from './client.js'

export const DEFAULT_RADIUS_GATEWAY = 'https://radius.pi.dev'

export interface RadiusGatewayModelCost {
  cacheRead: number; cacheWrite: number; input: number; output: number
  tiers?: { inputTokensAbove: number; input: number; output: number; cacheRead: number; cacheWrite: number }[]
}
export interface RadiusGatewayModel {
  contextWindow: number; cost: RadiusGatewayModelCost; id: string; input: ('text' | 'image')[]
  maxTokens: number; name: string; reasoning: boolean; thinkingLevelMap?: Record<string, string | null>
}
export interface RadiusGatewayConfig { baseUrl: string; models: RadiusGatewayModel[] }
export interface RadiusGatewayModelSpec extends RadiusGatewayModel { api: 'pi-messages'; baseUrl: string; provider: string }
export interface LoadRadiusGatewayConfigOptions { readonly fetchImplementation?: FetchImplementation }

const isModel = (v: unknown): v is RadiusGatewayModel =>
  isRecord(v) && typeof v.id === 'string' && typeof v.name === 'string' && typeof v.reasoning === 'boolean'
  && Array.isArray(v.input) && isRecord(v.cost) && typeof v.contextWindow === 'number' && typeof v.maxTokens === 'number'

export function sanitizeRadiusGatewayConfig(config: unknown): RadiusGatewayConfig | undefined {
  if (!isRecord(config) || typeof config.baseUrl !== 'string' || !Array.isArray(config.models)) return undefined
  return { baseUrl: config.baseUrl, models: config.models.filter(isModel).map(m => ({ ...m })) }
}

export const normalizeRadiusGatewayUrl = (value: string): string => (/^https?:\/\//iu.test(value) ? value : `https://${value}`).replace(/\/+$/u, '')
export const getRadiusCredentialConfig = (config: unknown): RadiusGatewayConfig | undefined => sanitizeRadiusGatewayConfig(config)
export const getRadiusModelsFromConfig = (providerId: string, config: RadiusGatewayConfig): RadiusGatewayModelSpec[] =>
  config.models.map(m => ({ ...m, api: 'pi-messages' as const, provider: providerId, baseUrl: config.baseUrl }))

export async function loadRadiusGatewayConfig(
  gateway: string, apiKeyOrToken?: string, signal?: AbortSignal, options: LoadRadiusGatewayConfigOptions = {},
): Promise<RadiusGatewayConfig> {
  const headers: Record<string, string> = { accept: 'application/json', ...(apiKeyOrToken ? { authorization: `Bearer ${apiKeyOrToken}` } : {}) }
  const res = await (options.fetchImplementation ?? fetch)(new URL('/v1/config', gateway), { headers, ...(signal ? { signal } : {}) })
  if (!res.ok) {
    const body = (await res.text()).trim()
    throw new Error(`Could not load Radius config from ${gateway}: ${res.status}: ${body.length > 512 ? `${body.slice(0, 512)}…` : body}`)
  }
  const config = sanitizeRadiusGatewayConfig(await res.json())
  if (!config) throw new Error(`Invalid Radius config from ${gateway}`)
  return config
}
