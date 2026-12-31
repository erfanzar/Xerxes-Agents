// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'

export const MODELS_DEV_URL = 'https://models.dev/api.json'

export interface LiveReasoning {
  readonly supported: boolean; readonly canDisable: boolean; readonly efforts: readonly string[]
  readonly defaultEffort?: string; readonly offEffort?: string; readonly budget?: boolean
}
export interface LiveCost { readonly input?: number; readonly output?: number; readonly cacheRead?: number; readonly cacheWrite?: number }
export type WireApi = 'anthropic-messages' | 'openai-responses' | 'openai-completions' | 'google-generative-ai'

export interface LiveModelCapability {
  readonly imageInput?: boolean
  readonly displayName?: string; readonly description?: string; readonly contextLimit?: number; readonly maxOutputTokens?: number
  readonly reasoning?: LiveReasoning; readonly temperature?: boolean; readonly cost?: LiveCost
  readonly api?: WireApi; readonly apiBaseUrl?: string; readonly grammarTools?: boolean
  readonly toolSearch?: boolean; readonly additionalTools?: boolean; readonly dynamicTools?: boolean; readonly toolReferences?: boolean
}

const NPM_TO_WIRE_API: Readonly<Record<string, WireApi>> = {
  '@ai-sdk/anthropic': 'anthropic-messages', '@ai-sdk/google-vertex/anthropic': 'anthropic-messages',
  '@ai-sdk/openai': 'openai-responses', '@ai-sdk/azure': 'openai-responses',
  '@ai-sdk/google': 'google-generative-ai', '@ai-sdk/google-vertex': 'google-generative-ai',
  '@ai-sdk/openai-compatible': 'openai-completions',
}
export const wireApiFromNpm = (npm: unknown): WireApi | undefined => (typeof npm === 'string' ? NPM_TO_WIRE_API[npm] : undefined)

interface ModelsDevProvider { readonly id: string; readonly api?: string; readonly models: ReadonlyMap<string, LiveModelCapability> }
const rec = (v: unknown): Record<string, unknown> => (isRecord(v) ? v : {})
const txt = (v: unknown): string | undefined => (typeof v === 'string' && v.trim() ? v.trim() : undefined)
const pos = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) && v > 0 ? Math.floor(v) : undefined)
const prc = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : undefined)

export function reasoningFromModelsDev(reasoning: unknown, options: unknown): LiveReasoning | undefined {
  if (reasoning === false) return { supported: false, canDisable: false, efforts: [] }
  if (reasoning !== true) return undefined
  const list = Array.isArray(options) ? options.map(rec) : []
  const values = list.filter(o => o.type === 'effort').flatMap(o => (Array.isArray(o.values) ? o.values : []))
    .filter((v): v is string => typeof v === 'string' && v.trim() !== '')
  const offEffort = values.find(v => v.toLowerCase() === 'none')
  const efforts = [...new Set(values.filter(v => v.toLowerCase() !== 'none'))]
  const budget = list.some(o => o.type === 'budget_tokens')
  return {
    supported: true, canDisable: budget || list.some(o => o.type === 'toggle') || offEffort !== undefined || !efforts.length,
    efforts, ...(offEffort ? { offEffort } : {}), ...(budget ? { budget } : {}),
  }
}

function capabilityFromModelsDev(value: unknown, providerNpm?: unknown): LiveModelCapability | undefined {
  const m = rec(value), route = rec(m.provider)
  if (!txt(m.id)) return undefined
  const limit = rec(m.limit), cost = rec(m.cost), api = wireApiFromNpm(route.npm ?? providerNpm), apiBaseUrl = txt(route.api)
  const reasoning = reasoningFromModelsDev(m.reasoning, m.reasoning_options)
  const modalities = rec(m.modalities).input
  const input = prc(cost.input), output = prc(cost.output), cacheRead = prc(cost.cache_read), cacheWrite = prc(cost.cache_write)
  const liveCost: LiveCost = { ...(input === undefined ? {} : { input }), ...(output === undefined ? {} : { output }), ...(cacheRead === undefined ? {} : { cacheRead }), ...(cacheWrite === undefined ? {} : { cacheWrite }) }
  const displayName = txt(m.name), description = txt(m.description), contextLimit = pos(limit.context), maxOutputTokens = pos(limit.output)
  return {
    ...(Array.isArray(modalities) ? { imageInput: modalities.includes('image') } : {}),
    ...(displayName ? { displayName } : {}), ...(description ? { description } : {}),
    ...(contextLimit ? { contextLimit } : {}), ...(maxOutputTokens ? { maxOutputTokens } : {}),
    ...(reasoning ? { reasoning } : {}), ...(typeof m.temperature === 'boolean' ? { temperature: m.temperature } : {}),
    ...(Object.keys(liveCost).length ? { cost: liveCost } : {}), ...(api ? { api } : {}), ...(apiBaseUrl ? { apiBaseUrl } : {}),
  }
}

export function parseModelsDev(value: unknown): ModelsDevProvider[] {
  const providers: ModelsDevProvider[] = []
  for (const [key, raw] of Object.entries(rec(value))) {
    const prov = rec(raw), models = new Map<string, LiveModelCapability>()
    for (const [mk, mv] of Object.entries(rec(prov.models))) {
      const cap = capabilityFromModelsDev(mv, prov.npm)
      if (cap) models.set(txt(rec(mv).id) ?? mk, cap)
    }
    const api = txt(prov.api)
    providers.push({ id: txt(prov.id) ?? key, ...(api ? { api } : {}), models })
  }
  return providers
}

export function endpointKey(url: string | undefined): string | undefined {
  if (!url?.trim()) return undefined
  try { const p = new URL(url.trim()); return `${p.host.toLowerCase()}${p.pathname.replace(/\/+$/, '')}` } catch { return undefined }
}

const isLocalEndpoint = (ep: string): boolean => {
  const h = ep.split('/')[0]!.replace(/:\d+$/, '').replace(/^\[|\]$/g, '')
  return h === 'localhost' || h.endsWith('.local') || h === '::1' || /^(127\.|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(h)
}

function consensusCapability(matches: readonly LiveModelCapability[]): LiveModelCapability | undefined {
  const first = matches[0]
  if (!first || !matches.every(f => f.contextLimit === first.contextLimit && f.maxOutputTokens === first.maxOutputTokens && JSON.stringify(f.reasoning) === JSON.stringify(first.reasoning))) return undefined
  const unanimousCost = matches.every(f => f.cost?.input === first.cost?.input && f.cost?.output === first.cost?.output && f.cost?.cacheRead === first.cost?.cacheRead && f.cost?.cacheWrite === first.cost?.cacheWrite)
  const unanimousTemp = matches.every(f => f.temperature === first.temperature)
  const { cost: _c, temperature: _t, imageInput, ...rest } = first
  const shared = imageInput !== undefined && matches.every(f => f.imageInput === imageInput) ? { ...rest, imageInput } : rest
  return { ...shared, ...(unanimousCost && first.cost ? { cost: first.cost } : {}), ...(unanimousTemp && first.temperature !== undefined ? { temperature: first.temperature } : {}) }
}

export interface ModelsDevQuery { readonly baseUrl?: string; readonly provider?: string; readonly model: string }

const CANONICAL_ALIASES: Readonly<Record<string, string>> = {
  'claude-code': 'claude-code', codex: 'openai-codex', chatgpt: 'openai-codex', 'openai-codex': 'openai-codex',
  copilot: 'github-copilot', 'gh-copilot': 'github-copilot', 'github-copilot': 'github-copilot',
  'azure-openai': 'azure', 'azure-openai-responses': 'azure', bedrock: 'amazon-bedrock', aws: 'amazon-bedrock', 'amazon-bedrock': 'amazon-bedrock',
  groqcloud: 'groq', 'x-ai': 'xai', hf: 'huggingface', 'hugging-face': 'huggingface', moonshot: 'moonshotai', 'moonshot-cn': 'moonshotai-cn',
  'zai-coding': 'zai-coding-cn', bigmodel: 'zai-coding-cn', vercel: 'vercel-ai-gateway', 'vercel-gateway': 'vercel-ai-gateway',
  'opencode-zen': 'opencode', cloudflare: 'cloudflare-ai-gateway', 'cf-ai-gateway': 'cloudflare-ai-gateway',
  'pi-gateway': 'radius', vertex: 'google-vertex', 'google-vertex': 'google-vertex', 'workers-ai': 'cloudflare-workers-ai', 'cf-workers-ai': 'cloudflare-workers-ai',
}
const MODELS_DEV_IDS: Readonly<Record<string, readonly string[]>> = {
  gemini: ['google'], qwen: ['alibaba', 'qwen'], zhipu: ['zai', 'zhipuai', 'zai-coding-plan', 'zhipu'], 'kimi-code': ['kimi-for-coding', 'kimi-code'],
}
const canonicalProviderId = (raw: string): string => { const n = raw.trim().toLowerCase().replaceAll('_', '-'); return CANONICAL_ALIASES[n] ?? n }

export function findInModelsDev(providers: readonly ModelsDevProvider[], query: ModelsDevQuery): LiveModelCapability | undefined {
  const model = query.model.trim()
  if (!model) return undefined
  const slash = model.indexOf('/'), bare = slash >= 0 ? model.slice(slash + 1) : model
  const lookup = (p: ModelsDevProvider) => p.models.get(model) ?? p.models.get(bare)
  const ep = endpointKey(query.baseUrl)
  if (ep) {
    for (const p of providers) if (endpointKey(p.api) === ep) { const f = lookup(p); if (f) return f }
    const host = ep.split('/')[0]
    const hostCons = consensusCapability(providers.filter(p => endpointKey(p.api)?.split('/')[0] === host).map(lookup).filter((f): f is LiveModelCapability => f !== undefined))
    if (hostCons) return hostCons
    if (isLocalEndpoint(ep)) return undefined
  }
  const explicit = query.provider?.trim() ? canonicalProviderId(query.provider) : undefined
  const prefix = !explicit && slash > 0 ? canonicalProviderId(model.slice(0, slash)) : undefined
  for (const wanted of [explicit, prefix]) {
    if (!wanted) continue
    const matches = (MODELS_DEV_IDS[wanted] ?? [wanted]).flatMap(id => providers.filter(p => p.id === id)).map(lookup).filter((f): f is LiveModelCapability => f !== undefined)
    if (matches.length === 1) return matches[0]
    const vc = consensusCapability(matches)
    if (vc) return vc
  }
  return consensusCapability(providers.map(lookup).filter((f): f is LiveModelCapability => f !== undefined))
}

export interface ModelsDevOptions {
  readonly url?: string; readonly ttlMs?: number; readonly fetchImplementation?: (url: string, init?: RequestInit) => Promise<Response>
  readonly now?: () => number; readonly environment?: Readonly<Record<string, string | undefined>>
}

export class ModelsDevCatalog {
  private providers: readonly ModelsDevProvider[] = []
  private fetchedAt = 0
  private inflight: Promise<readonly ModelsDevProvider[]> | undefined
  private readonly ttlMs: number
  private readonly now: () => number

  constructor(private readonly options: ModelsDevOptions = {}) {
    this.ttlMs = options.ttlMs ?? 10 * 60_000
    this.now = options.now ?? Date.now
  }

  private get disabled(): boolean {
    const env = this.options.environment ?? process.env, setting = env.XERXES_MODELS_DEV?.trim() ?? ''
    if (/^(0|off|false|no)$/i.test(setting)) return true
    return !this.options.fetchImplementation && env.NODE_ENV === 'test' && !/^(1|on|true|yes)$/i.test(setting)
  }

  peek(): readonly ModelsDevProvider[] { return this.providers }
  seed(document: unknown): void { this.providers = parseModelsDev(document); this.fetchedAt = this.now() }
  find(query: ModelsDevQuery): LiveModelCapability | undefined { return findInModelsDev(this.providers, query) }

  async load(refresh = false, signal?: AbortSignal): Promise<readonly ModelsDevProvider[]> {
    if (this.disabled) return this.providers
    if (!refresh && this.providers.length && this.now() - this.fetchedAt < this.ttlMs) return this.providers
    this.inflight ??= this.fetch(signal).then(p => { this.providers = p; this.fetchedAt = this.now(); return p }).finally(() => { this.inflight = undefined })
    try { return await this.inflight } catch { return this.providers }
  }

  private async fetch(signal?: AbortSignal): Promise<ModelsDevProvider[]> {
    const url = (this.options.environment ?? process.env).XERXES_MODELS_DEV_URL?.trim() || this.options.url || MODELS_DEV_URL
    const timeout = AbortSignal.timeout(20_000)
    const fetchSignal = signal ? AbortSignal.any([timeout, signal]) : timeout
    const res = await (this.options.fetchImplementation ?? ((u: string, i?: RequestInit) => fetch(u, i)))(url, { headers: { Accept: 'application/json' }, signal: fetchSignal })
    if (!res.ok) throw new Error(`models.dev answered ${res.status}`)
    const providers = parseModelsDev(await res.json())
    if (!providers.length) throw new Error('models.dev returned no providers')
    return providers
  }
}

export const modelsDev = new ModelsDevCatalog()

const reported = new Map<string, LiveModelCapability>()
function reportKey(provider: string, model: string): string {
  const cp = canonicalProviderId(provider), tm = model.trim(), slash = tm.indexOf('/')
  return `${cp}\u0000${slash > 0 && canonicalProviderId(tm.slice(0, slash)) === cp ? tm.slice(slash + 1) : tm}`
}

export function reportModelCapability(provider: string, model: string, capability: LiveModelCapability): void {
  const k = reportKey(provider, model); reported.set(k, { ...reported.get(k), ...capability })
}
export const reportedModelCapability = (provider: string, model: string): LiveModelCapability | undefined => reported.get(reportKey(provider, model))
export const clearReportedCapabilities = (): void => { reported.clear(); endpointImageInput.clear(); endpointDynamicTools.clear() }

// Image support belongs to the server, not only the model: one server can run a vision model text-only.
const endpointImageInput = new Map<string, boolean>()
const serverModelKey = (baseUrl: string | undefined, model: string): string | undefined => {
  const ep = endpointKey(baseUrl)
  return ep === undefined ? undefined : `${ep}\u0000${model.trim()}`
}
// So does accepting tool definitions in the middle of a conversation.
const endpointDynamicTools = new Map<string, boolean>()
function reportServerFlag(flags: Map<string, boolean>, baseUrl: string | undefined, model: string, value: boolean | undefined): void {
  const k = serverModelKey(baseUrl, model)
  if (k === undefined) return
  if (value === undefined) flags.delete(k)
  else flags.set(k, value)
}
function reportedServerFlag(flags: ReadonlyMap<string, boolean>, baseUrl: string | undefined, model: string): boolean | undefined {
  const k = serverModelKey(baseUrl, model)
  return k === undefined ? undefined : flags.get(k)
}
/** Record what a server's model list states; undefined forgets an earlier statement. */
export const reportImageInput = (baseUrl: string | undefined, model: string, imageInput: boolean | undefined): void =>
  reportServerFlag(endpointImageInput, baseUrl, model, imageInput)
export const reportedImageInput = (baseUrl: string | undefined, model: string): boolean | undefined => reportedServerFlag(endpointImageInput, baseUrl, model)
/** Whether the server's model list says it reads `{ role: 'system', tools }` messages; undefined forgets an earlier statement. */
export const reportDynamicTools = (baseUrl: string | undefined, model: string, dynamicTools: boolean | undefined): void =>
  reportServerFlag(endpointDynamicTools, baseUrl, model, dynamicTools)

export function wireCapability(query: ModelsDevQuery & { readonly provider: string }): LiveModelCapability {
  const known = providerCapability(query), bare = reportKey(query.provider, query.model).split('\u0000')[1] ?? query.model
  const flag = (flags: ReadonlyMap<string, boolean>) => reportedServerFlag(flags, query.baseUrl, query.model) ?? reportedServerFlag(flags, query.baseUrl, bare)
  const imageInput = flag(endpointImageInput), dynamicTools = flag(endpointDynamicTools)
  return { ...known, ...(imageInput === undefined ? {} : { imageInput }), ...(dynamicTools === undefined ? {} : { dynamicTools }) }
}

function providerCapability(query: ModelsDevQuery & { readonly provider: string }): LiveModelCapability {
  const own = reported.get(reportKey(query.provider, query.model)), catalog = modelsDev.find(query)
  if (!own) return catalog ?? {}
  if (!catalog) return own
  return { ...catalog, ...own, ...(own.reasoning ?? catalog.reasoning ? { reasoning: own.reasoning ?? catalog.reasoning! } : {}) }
}
