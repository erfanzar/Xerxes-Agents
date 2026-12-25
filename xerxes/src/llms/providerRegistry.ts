// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import { modelsDev, reportedModelCapability, type LiveCost } from './modelsDev.js'

export type ProviderTransport = 'anthropic' | 'claude-code' | 'openai'
export interface ProviderRetryPolicy { readonly delaysMs: readonly number[]; readonly maxSuggestedDelayMs: number }

export const DEFAULT_RETRY_POLICY: ProviderRetryPolicy = Object.freeze({
  delaysMs: [10_000, 10_000, 10_000, 10_000], maxSuggestedDelayMs: 60_000,
})
const LOCAL_RETRY: ProviderRetryPolicy = { delaysMs: [250, 500], maxSuggestedDelayMs: 5_000 }

export interface ProviderConfig {
  readonly apiKeyEnv?: string; readonly baseUrl?: string; readonly defaultApiKey?: string
  readonly name: string; readonly retry?: ProviderRetryPolicy; readonly transport: ProviderTransport
  readonly modelsDevVendor?: string; readonly billing?: 'subscription'
}

const p = (name: string, transport: ProviderTransport, o: Omit<ProviderConfig, 'name' | 'transport'>): ProviderConfig => ({ name, transport, ...o })

export const PROVIDERS = {
  anthropic: p('anthropic', 'anthropic', { apiKeyEnv: 'ANTHROPIC_API_KEY', baseUrl: 'https://api.anthropic.com' }),
  openai: p('openai', 'openai', { apiKeyEnv: 'OPENAI_API_KEY', baseUrl: 'https://api.openai.com/v1' }),
  'openai-codex': p('openai-codex', 'openai', { baseUrl: 'https://chatgpt.com/backend-api/codex', modelsDevVendor: 'openai', billing: 'subscription' }),
  'github-copilot': p('github-copilot', 'openai', { apiKeyEnv: 'COPILOT_GITHUB_TOKEN', baseUrl: 'https://api.individual.githubcopilot.com', billing: 'subscription' }),
  azure: p('azure', 'openai', { apiKeyEnv: 'AZURE_OPENAI_API_KEY' }),
  'amazon-bedrock': p('amazon-bedrock', 'openai', { baseUrl: 'https://bedrock-runtime.us-east-1.amazonaws.com' }),
  groq: p('groq', 'openai', { apiKeyEnv: 'GROQ_API_KEY', baseUrl: 'https://api.groq.com/openai/v1' }),
  xai: p('xai', 'openai', { apiKeyEnv: 'XAI_API_KEY', baseUrl: 'https://api.x.ai/v1' }),
  cerebras: p('cerebras', 'openai', { apiKeyEnv: 'CEREBRAS_API_KEY', baseUrl: 'https://api.cerebras.ai/v1' }),
  together: p('together', 'openai', { apiKeyEnv: 'TOGETHER_API_KEY', baseUrl: 'https://api.together.ai/v1' }),
  baseten: p('baseten', 'openai', { apiKeyEnv: 'BASETEN_API_KEY', baseUrl: 'https://inference.baseten.co/v1' }),
  huggingface: p('huggingface', 'openai', { apiKeyEnv: 'HF_TOKEN', baseUrl: 'https://router.huggingface.co/v1' }),
  nvidia: p('nvidia', 'openai', { apiKeyEnv: 'NVIDIA_API_KEY', baseUrl: 'https://integrate.api.nvidia.com/v1' }),
  moonshotai: p('moonshotai', 'openai', { apiKeyEnv: 'MOONSHOT_API_KEY', baseUrl: 'https://api.moonshot.ai/v1' }),
  'moonshotai-cn': p('moonshotai-cn', 'openai', { apiKeyEnv: 'MOONSHOT_API_KEY', baseUrl: 'https://api.moonshot.cn/v1' }),
  'zai-coding-cn': p('zai-coding-cn', 'openai', { apiKeyEnv: 'ZAI_CODING_CN_API_KEY', baseUrl: 'https://open.bigmodel.cn/api/coding/paas/v4' }),
  'qwen-token-plan': p('qwen-token-plan', 'openai', { apiKeyEnv: 'QWEN_TOKEN_PLAN_API_KEY', baseUrl: 'https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1' }),
  'qwen-token-plan-cn': p('qwen-token-plan-cn', 'openai', { apiKeyEnv: 'QWEN_TOKEN_PLAN_CN_API_KEY', baseUrl: 'https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1' }),
  'qwen-token-plan-individual': p('qwen-token-plan-individual', 'openai', { apiKeyEnv: 'QWEN_TOKEN_PLAN_API_KEY', baseUrl: 'https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1' }),
  xiaomi: p('xiaomi', 'openai', { apiKeyEnv: 'XIAOMI_API_KEY', baseUrl: 'https://api.xiaomimimo.com/v1' }),
  'xiaomi-token-plan-ams': p('xiaomi-token-plan-ams', 'openai', { apiKeyEnv: 'XIAOMI_TOKEN_PLAN_AMS_API_KEY', baseUrl: 'https://token-plan-ams.xiaomimimo.com/v1' }),
  'xiaomi-token-plan-cn': p('xiaomi-token-plan-cn', 'openai', { apiKeyEnv: 'XIAOMI_TOKEN_PLAN_CN_API_KEY', baseUrl: 'https://token-plan-cn.xiaomimimo.com/v1' }),
  'xiaomi-token-plan-sgp': p('xiaomi-token-plan-sgp', 'openai', { apiKeyEnv: 'XIAOMI_TOKEN_PLAN_SGP_API_KEY', baseUrl: 'https://token-plan-sgp.xiaomimimo.com/v1' }),
  'ant-ling': p('ant-ling', 'openai', { apiKeyEnv: 'ANT_LING_API_KEY', baseUrl: 'https://api.ant-ling.com/v1' }),
  'minimax-cn': p('minimax-cn', 'anthropic', { apiKeyEnv: 'MINIMAX_CN_API_KEY', baseUrl: 'https://api.minimaxi.com/anthropic' }),
  'vercel-ai-gateway': p('vercel-ai-gateway', 'anthropic', { apiKeyEnv: 'AI_GATEWAY_API_KEY', baseUrl: 'https://ai-gateway.vercel.sh' }),
  fireworks: p('fireworks', 'openai', { apiKeyEnv: 'FIREWORKS_API_KEY', baseUrl: 'https://api.fireworks.ai/inference/v1' }),
  opencode: p('opencode', 'openai', { apiKeyEnv: 'OPENCODE_API_KEY', baseUrl: 'https://opencode.ai/zen/v1' }),
  'opencode-go': p('opencode-go', 'openai', { apiKeyEnv: 'OPENCODE_API_KEY', baseUrl: 'https://opencode.ai/zen/go/v1' }),
  'cloudflare-ai-gateway': p('cloudflare-ai-gateway', 'openai', { apiKeyEnv: 'CLOUDFLARE_API_KEY' }),
  radius: p('radius', 'openai', { apiKeyEnv: 'RADIUS_API_KEY', baseUrl: 'https://radius.pi.dev' }),
  openrouter: p('openrouter', 'openai', { apiKeyEnv: 'OPENROUTER_API_KEY', baseUrl: 'https://openrouter.ai/api/v1' }),
  'claude-code': p('claude-code', 'claude-code', { baseUrl: 'claude-code://local', modelsDevVendor: 'anthropic', billing: 'subscription' }),
  gemini: p('gemini', 'openai', { apiKeyEnv: 'GEMINI_API_KEY', baseUrl: 'https://generativelanguage.googleapis.com/v1beta' }),
  kimi: p('kimi', 'openai', { apiKeyEnv: 'MOONSHOT_API_KEY', baseUrl: 'https://api.moonshot.cn/v1' }),
  'kimi-code': p('kimi-code', 'openai', { apiKeyEnv: 'KIMI_CODE_API_KEY', baseUrl: 'https://api.kimi.com/coding/v1' }),
  'google-vertex': p('google-vertex', 'openai', { baseUrl: 'https://aiplatform.googleapis.com' }),
  mistral: p('mistral', 'openai', { apiKeyEnv: 'MISTRAL_API_KEY', baseUrl: 'https://api.mistral.ai' }),
  'cloudflare-workers-ai': p('cloudflare-workers-ai', 'openai', { apiKeyEnv: 'CLOUDFLARE_API_KEY' }),
  qwen: p('qwen', 'openai', { apiKeyEnv: 'DASHSCOPE_API_KEY', baseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1' }),
  zhipu: p('zhipu', 'openai', { apiKeyEnv: 'ZHIPU_API_KEY', baseUrl: 'https://api.z.ai/api/coding/paas/v4' }),
  deepseek: p('deepseek', 'openai', { apiKeyEnv: 'DEEPSEEK_API_KEY', baseUrl: 'https://api.deepseek.com/v1' }),
  minimax: p('minimax', 'openai', { apiKeyEnv: 'MINIMAX_API_KEY', baseUrl: 'https://api.minimax.io/v1' }),
  ollama: p('ollama', 'openai', { baseUrl: 'http://localhost:11434/v1', defaultApiKey: 'ollama', retry: LOCAL_RETRY }),
  lmstudio: p('lmstudio', 'openai', { baseUrl: 'http://localhost:1234/v1', defaultApiKey: 'lm-studio', retry: LOCAL_RETRY }),
  custom: p('custom', 'openai', { apiKeyEnv: 'CUSTOM_API_KEY' }),
} as const satisfies Record<string, ProviderConfig>

export type ProviderName = keyof typeof PROVIDERS
export type ProviderOverrides = Readonly<Record<string, unknown>>

const PROVIDER_ALIASES: Readonly<Record<string, ProviderName>> = {
  claude_code: 'claude-code', codex: 'openai-codex', chatgpt: 'openai-codex', openai_codex: 'openai-codex',
  copilot: 'github-copilot', 'gh-copilot': 'github-copilot', github_copilot: 'github-copilot',
  'azure-openai': 'azure', azure_openai: 'azure', 'azure-openai-responses': 'azure',
  bedrock: 'amazon-bedrock', aws: 'amazon-bedrock', amazon_bedrock: 'amazon-bedrock',
  groqcloud: 'groq', 'x-ai': 'xai', hf: 'huggingface', 'hugging-face': 'huggingface',
  moonshot: 'moonshotai', 'moonshot-cn': 'moonshotai-cn', moonshotai_cn: 'moonshotai-cn',
  'zai-coding': 'zai-coding-cn', bigmodel: 'zai-coding-cn', vercel: 'vercel-ai-gateway', vercel_gateway: 'vercel-ai-gateway',
  minimax_cn: 'minimax-cn', 'opencode-zen': 'opencode', cloudflare: 'cloudflare-ai-gateway', 'cf-ai-gateway': 'cloudflare-ai-gateway',
  'pi-gateway': 'radius', vertex: 'google-vertex', google_vertex: 'google-vertex',
  'workers-ai': 'cloudflare-workers-ai', workers_ai: 'cloudflare-workers-ai', 'cf-workers-ai': 'cloudflare-workers-ai',
}

const MODELS_DEV_PROVIDER_NAMES: Readonly<Record<string, ProviderName>> = {
  google: 'gemini', zai: 'zhipu', zhipuai: 'zhipu', 'zai-coding-plan': 'zhipu',
  alibaba: 'qwen', 'kimi-for-coding': 'kimi-code', moonshotai: 'moonshotai', 'moonshotai-cn': 'moonshotai-cn',
}

const SELF_NAMESPACED_MODEL_PROVIDERS: ReadonlySet<ProviderName> = new Set(['nvidia'])
const normalizeAlias = (raw: string): ProviderName | undefined => PROVIDER_ALIASES[raw] ?? (isProviderName(raw) ? raw : undefined)
const httpHost = (value: string): string | undefined => {
  try { const u = new URL(value); return u.protocol === 'http:' || u.protocol === 'https:' ? u.host.toLowerCase() : undefined } catch { return undefined }
}

export const isProviderName = (value: string): value is ProviderName => Object.hasOwn(PROVIDERS, value)
export const getProviderConfig = (providerName: ProviderName): ProviderConfig => PROVIDERS[providerName]
export const bareModel = (model: string): string => { const s = model.indexOf('/'); return s >= 0 ? model.slice(s + 1) : model }

export function detectProvider(model: string, environment: Readonly<Record<string, string | undefined>> = process.env): ProviderName {
  const slash = model.indexOf('/')
  if (slash >= 0) {
    const explicit = model.slice(0, slash).toLowerCase()
    const resolved = normalizeAlias(explicit)
    if (resolved) return resolved
    throw new ConfigurationError('model', `unknown provider prefix '${explicit}' in '${model}'; use a registered provider prefix, a plugin provider selected through the client factory, or a bare model id`)
  }
  const owners = new Set<ProviderName>()
  for (const prov of modelsDev.peek()) {
    if (!prov.models.has(model)) continue
    const name = MODELS_DEV_PROVIDER_NAMES[prov.id] ?? (isProviderName(prov.id) ? prov.id : undefined)
    if (name) owners.add(name)
  }
  if (owners.size === 1) return [...owners][0]!
  const keyed = [...owners].filter(name => {
    const envVar = PROVIDERS[name].apiKeyEnv
    return Boolean((envVar && environment[envVar]) || (name === 'gemini' && environment.GOOGLE_API_KEY))
  })
  return keyed.length === 1 ? keyed[0]! : 'openai'
}

export function providerModel(model: string, providerName: ProviderName): string {
  const slash = model.indexOf('/')
  if (slash < 0) return model
  const rest = model.slice(slash + 1), resolvedPrefix = normalizeAlias(model.slice(0, slash).toLowerCase())
  if (resolvedPrefix === providerName || (resolvedPrefix === 'kimi' && providerName === 'kimi-code')) {
    return SELF_NAMESPACED_MODEL_PROVIDERS.has(providerName) && !rest.includes('/') ? model : rest
  }
  return model
}

export function resolveProvider(model: string, overrides: ProviderOverrides = {}): ProviderName {
  const configKey = typeof overrides.provider === 'string' ? 'provider' : 'provider_type'
  const configured = overrides[configKey]
  if (typeof configured === 'string' && configured.trim()) {
    const resolved = normalizeAlias(configured.toLowerCase().replaceAll('_', '-'))
    if (resolved) return resolved
    throw new ConfigurationError(configKey, `unknown provider '${configured}'; omit provider/provider_type to enable automatic model routing`)
  }
  const baseUrl = (typeof overrides.base_url === 'string' ? overrides.base_url : typeof overrides.custom_base_url === 'string' ? overrides.custom_base_url : '').toLowerCase()
  const lowerModel = model.toLowerCase()
  if (baseUrl.startsWith('claude-code://') || lowerModel.startsWith('claude-code/')) return 'claude-code'
  if (baseUrl.includes('/backend-api/codex')) return 'openai-codex'
  if (baseUrl.includes('openrouter.ai') || lowerModel.startsWith('openrouter/')) return 'openrouter'
  if (baseUrl.includes('kimi.com/coding')) return 'kimi-code'
  const slash = model.indexOf('/')
  const prefixed = slash > 0 && normalizeAlias(model.slice(0, slash).toLowerCase()) !== undefined
  if (!prefixed) {
    const host = httpHost(baseUrl)
    if (host) {
      const matches = (Object.keys(PROVIDERS) as ProviderName[]).filter(n => httpHost(PROVIDERS[n].baseUrl ?? '') === host)
      if (matches.length === 1) return matches[0]!
    }
  }
  return detectProvider(model)
}

export function ambientApiKeyAllowed(providerName: ProviderName, requestBaseUrl: string | undefined, env: Readonly<Record<string, string | undefined>> = process.env): boolean {
  if (!requestBaseUrl?.trim() || env.XERXES_ALLOW_AMBIENT_KEY?.trim() === '1') return true
  const own = (PROVIDERS[providerName] as ProviderConfig).baseUrl
  if (!own) return true
  if (providerName === 'gemini') { try { return new URL(requestBaseUrl).origin === new URL(own).origin } catch { return false } }
  const ownHost = httpHost(own)
  return ownHost !== undefined && httpHost(requestBaseUrl) === ownHost
}

export function getApiKey(providerName: ProviderName, overrides: ProviderOverrides = {}, env: Readonly<Record<string, string | undefined>> = process.env, requestBaseUrl?: string): string {
  const configured = overrides[`${providerName}_api_key`]
  if (typeof configured === 'string' && configured) return configured
  const cfg: ProviderConfig = PROVIDERS[providerName]
  if (cfg.apiKeyEnv && ambientApiKeyAllowed(providerName, requestBaseUrl, env)) {
    const val = env[cfg.apiKeyEnv] || (providerName === 'gemini' ? env.GOOGLE_API_KEY : undefined)
    if (val) return val
  }
  return cfg.defaultApiKey ?? ''
}

export function ambientApiKeyWithheldHint(providerName: ProviderName, requestBaseUrl: string | undefined, env: Readonly<Record<string, string | undefined>> = process.env): string | undefined {
  const variable = providerName === 'gemini' && !env.GEMINI_API_KEY && env.GOOGLE_API_KEY ? 'GOOGLE_API_KEY' : (PROVIDERS[providerName] as ProviderConfig).apiKeyEnv
  if (!variable || !env[variable] || ambientApiKeyAllowed(providerName, requestBaseUrl, env)) return undefined
  return `Xerxes withheld the ambient ${variable} from ${httpHost(requestBaseUrl ?? '') ?? 'this endpoint'} because it is not ${providerName}'s own host; set an api_key on the profile or XERXES_ALLOW_AMBIENT_KEY=1.`
}

export const DEFAULT_PROVIDER_CONNECT_TIMEOUT_MS = 15_000
/**
 * A model server on this machine, such as Ollama, may answer nothing until it has loaded the model and read the
 * whole prompt, which takes minutes on a laptop. One that is not running refuses the connection at once.
 */
export const LOCAL_PROVIDER_CONNECT_TIMEOUT_MS = 300_000

export function isLoopbackBaseUrl(baseUrl: string | undefined): boolean {
  if (!baseUrl) return false
  const trimmed = baseUrl.trim().toLowerCase()
  if (trimmed.startsWith('unix:') || trimmed.startsWith('http+unix:')) return true
  try {
    const h = new URL(trimmed).hostname.replace(/^\[|\]$/g, '')
    return h === 'localhost' || h === '::1' || /^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(h)
  } catch { return false }
}

/** The time a server gets to start its answer: longer on this machine, unless the settings name one. */
export const connectTimeoutFor = (configuredMs: number, baseUrl: string | undefined): number =>
  configuredMs === DEFAULT_PROVIDER_CONNECT_TIMEOUT_MS && isLoopbackBaseUrl(baseUrl) ? LOCAL_PROVIDER_CONNECT_TIMEOUT_MS : configuredMs

export const localServerGaveNoAnswer = (error: unknown): boolean =>
  error instanceof Error && error.name === 'ProviderConnectTimeoutError' && 'timeoutMs' in error && Number(error.timeoutMs) >= LOCAL_PROVIDER_CONNECT_TIMEOUT_MS

export const defaultMaxNetworkRetries = (baseUrl?: string): number => (isLoopbackBaseUrl(baseUrl) ? 3 : 6)

export interface ProviderNetworkConfig { readonly connectTimeoutMs: number; readonly maxNetworkRetries?: number }

function boundedInt(raw: unknown, key: string, min: number, max: number): number | undefined {
  if (raw === undefined || raw === null || raw === '') return undefined
  const value = typeof raw === 'string' ? Number(raw) : raw
  if (typeof value !== 'number' || !Number.isInteger(value) || value < min || value > max) throw new ValidationError(key, `must be an integer from ${min} to ${max}`, raw)
  return value
}

export function parseProviderNetworkConfig(runtime: Readonly<Record<string, unknown>>, env: Readonly<Record<string, string | undefined>> = process.env): ProviderNetworkConfig {
  const dedicated = runtime.provider_network
  if (dedicated !== undefined && dedicated !== null && !isRecord(dedicated)) {
    throw new ValidationError('provider_network', 'must be an object with connect_timeout_ms and/or max_network_retries', dedicated)
  }
  const file: Readonly<Record<string, unknown>> = { ...(isRecord(runtime.provider) ? runtime.provider : {}), ...(dedicated ?? {}) }
  const envTimeout = env.XERXES_PROVIDER_CONNECT_TIMEOUT_MS?.trim(), envRetries = env.XERXES_PROVIDER_MAX_NETWORK_RETRIES?.trim()
  const connectTimeoutMs = boundedInt(envTimeout || file.connect_timeout_ms, envTimeout ? 'XERXES_PROVIDER_CONNECT_TIMEOUT_MS' : 'provider.connect_timeout_ms', 1, 600_000) ?? DEFAULT_PROVIDER_CONNECT_TIMEOUT_MS
  const maxNetworkRetries = boundedInt(envRetries || file.max_network_retries, envRetries ? 'XERXES_PROVIDER_MAX_NETWORK_RETRIES' : 'provider.max_network_retries', 0, 100)
  return { connectTimeoutMs, ...(maxNetworkRetries === undefined ? {} : { maxNetworkRetries }) }
}

export const providerDefaultHeaders = (providerName: ProviderName): Record<string, string> =>
  providerName === 'kimi-code' ? { 'User-Agent': 'claude-code/1.0.0', 'X-Stainless-Lang': 'claude-code', 'X-Client-Name': 'claude-code' } : {}

export interface CostSource {
  readonly provider?: string; readonly baseUrl?: string; readonly reported?: LiveCost
  readonly cacheReadTokens?: number; readonly cacheWriteTokens?: number
}

export function providerBilledBySubscription(provider: string | undefined, options: { readonly apiKey?: string } = {}): boolean {
  if (!provider) return false
  if (provider === 'anthropic') return !options.apiKey?.trim()
  return isProviderName(provider) ? PROVIDERS[provider].billing === 'subscription' : false
}

const nonNeg = (v: number | undefined): v is number => typeof v === 'number' && Number.isFinite(v) && v >= 0

export function calcCost(model: string, inputTokens: number, outputTokens: number, source: CostSource = {}): number | undefined {
  if (!nonNeg(inputTokens) || !nonNeg(outputTokens)) return undefined
  if ((source.cacheReadTokens !== undefined && !nonNeg(source.cacheReadTokens)) || (source.cacheWriteTokens !== undefined && !nonNeg(source.cacheWriteTokens))) return undefined
  const slash = model.indexOf('/')
  const providerHint = source.provider?.trim() || (slash > 0 ? normalizeAlias(model.slice(0, slash).trim().toLowerCase()) : undefined)
  const price = source.reported
    ?? (providerHint ? reportedModelCapability(providerHint, model)?.cost : undefined)
    ?? modelsDev.find({ model, ...(source.provider ? { provider: source.provider } : {}), ...(source.baseUrl ? { baseUrl: source.baseUrl } : {}) })?.cost
  if (!price || !nonNeg(price.input) || !nonNeg(price.output)) return undefined
  if ((source.cacheReadTokens && price.cacheRead !== undefined && !nonNeg(price.cacheRead)) || (source.cacheWriteTokens && price.cacheWrite !== undefined && !nonNeg(price.cacheWrite))) return undefined
  const total = (inputTokens * price.input + outputTokens * price.output
    + (source.cacheReadTokens && price.cacheRead !== undefined ? source.cacheReadTokens * price.cacheRead : 0)
    + (source.cacheWriteTokens && price.cacheWrite !== undefined ? source.cacheWriteTokens * price.cacheWrite : 0)) / 1_000_000
  return nonNeg(total) ? total : undefined
}

export const retryPolicyForModel = (model: string, overrides: ProviderOverrides = {}): ProviderRetryPolicy =>
  PROVIDERS[resolveProvider(model, overrides)].retry ?? DEFAULT_RETRY_POLICY

export interface EffectiveContextLimitOptions { readonly contextLimit?: number; readonly requestedOutputTokens?: number }

export function effectiveContextLimit(options: EffectiveContextLimitOptions = {}): number {
  const reported = options.contextLimit
  if (typeof reported !== 'number' || !Number.isFinite(reported) || reported <= 0) return 0
  const limit = Math.floor(reported), req = options.requestedOutputTokens
  return limit - (typeof req === 'number' && Number.isFinite(req) && req > 0 ? Math.min(limit, Math.floor(req)) : 0)
}
