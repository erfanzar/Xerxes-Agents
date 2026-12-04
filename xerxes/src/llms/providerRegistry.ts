// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { modelsDev, reportedModelCapability, type LiveCost } from './modelsDev.js'
import { ConfigurationError, ValidationError } from '../core/errors.js'

export type ProviderTransport = 'anthropic' | 'claude-code' | 'openai'

export interface ProviderRetryPolicy {
  /** Backoff schedule in ms; a route makes `delaysMs.length + 1` attempts. */
  readonly delaysMs: readonly number[]
  /**
   * Ceiling for provider-suggested Retry-After waits, so one bad hint cannot
   * park a turn for hours.
   */
  readonly maxSuggestedDelayMs: number
}

/** Schedule every route without an explicit policy inherits. */
export const DEFAULT_RETRY_POLICY: ProviderRetryPolicy = Object.freeze({
  // Five attempts at a fixed ten-second cadence, then the turn fails —
  // the recovery contract for a dropped provider connection.
  delaysMs: [10_000, 10_000, 10_000, 10_000],
  maxSuggestedDelayMs: 60_000,
})

export interface ProviderConfig {
  readonly apiKeyEnv?: string
  readonly baseUrl?: string
  readonly defaultApiKey?: string
  readonly name: string
  /** Route-specific transient-failure patience; absent means the default policy. */
  readonly retry?: ProviderRetryPolicy
  readonly transport: ProviderTransport
  /**
   * The models.dev provider that lists this adapter's models, when neither
   * its own id nor its endpoint is in models.dev: a subscription serving a
   * vendor's models (Codex → openai, Claude Code → anthropic). Used for a
   * model's name and description only — never its API price, which a
   * subscription does not pay.
   */
  readonly modelsDevVendor?: string
  /**
   * `subscription` when a plan pays for the calls (an OAuth or plan login),
   * so published per-token prices are not what the person is charged and
   * cost views say "included in plan" instead of a dollar figure.
   */
  readonly billing?: 'subscription'
}

const provider = (
  name: string,
  transport: ProviderTransport,
  options: Omit<ProviderConfig, 'name' | 'transport'>,
): ProviderConfig => ({ name, transport, ...options })

/** Provider connection and routing metadata; model capacities live in the Pi catalog layer. */
export const PROVIDERS = {
  anthropic: provider('anthropic', 'anthropic', {
    apiKeyEnv: 'ANTHROPIC_API_KEY',
    baseUrl: 'https://api.anthropic.com',
  }),
  openai: provider('openai', 'openai', {
    apiKeyEnv: 'OPENAI_API_KEY',
    baseUrl: 'https://api.openai.com/v1',
  }),
  // Subscription-backed: a ChatGPT Plus/Pro/Business plan authorizes this
  // endpoint with an OAuth session, so it has no API-key environment variable.
  // Peak-hour 429s clear within seconds-to-minutes; the shared 5×10s default
  // gives them forty seconds of room before the turn fails.
  'openai-codex': provider('openai-codex', 'openai', {
    baseUrl: 'https://chatgpt.com/backend-api/codex',
    modelsDevVendor: 'openai',
    billing: 'subscription',
  }),
  // Subscription-backed like Codex: the GitHub OAuth device flow mints a
  // short-lived proxy token, and the api host derives from that token's
  // proxy-ep claim (copilotApiBase) rather than this static default.
  'github-copilot': provider('github-copilot', 'openai', {
    apiKeyEnv: 'COPILOT_GITHUB_TOKEN',
    baseUrl: 'https://api.individual.githubcopilot.com',
    billing: 'subscription',
  }),
  // Deployment-scoped: the base URL comes from AZURE_OPENAI_RESOURCE_NAME or
  // base_url and the model id maps to a deployment name, so there is no
  // meaningful static default here.
  azure: provider('azure', 'openai', {
    apiKeyEnv: 'AZURE_OPENAI_API_KEY',
  }),
  // AWS-backed: SigV4/bearer auth and the SDK credential chain resolve inside
  // the Bedrock adapter; this endpoint is only the default pin when neither
  // AWS_REGION nor AWS_PROFILE is configured (pi-ai endpoint rules).
  'amazon-bedrock': provider('amazon-bedrock', 'openai', {
    baseUrl: 'https://bedrock-runtime.us-east-1.amazonaws.com',
  }),
  groq: provider('groq', 'openai', {
    apiKeyEnv: 'GROQ_API_KEY',
    baseUrl: 'https://api.groq.com/openai/v1',
  }),
  xai: provider('xai', 'openai', {
    apiKeyEnv: 'XAI_API_KEY',
    baseUrl: 'https://api.x.ai/v1',
  }),
  cerebras: provider('cerebras', 'openai', {
    apiKeyEnv: 'CEREBRAS_API_KEY',
    baseUrl: 'https://api.cerebras.ai/v1',
  }),
  together: provider('together', 'openai', {
    apiKeyEnv: 'TOGETHER_API_KEY',
    baseUrl: 'https://api.together.ai/v1',
  }),
  baseten: provider('baseten', 'openai', {
    apiKeyEnv: 'BASETEN_API_KEY',
    baseUrl: 'https://inference.baseten.co/v1',
  }),
  huggingface: provider('huggingface', 'openai', {
    apiKeyEnv: 'HF_TOKEN',
    baseUrl: 'https://router.huggingface.co/v1',
  }),
  nvidia: provider('nvidia', 'openai', {
    apiKeyEnv: 'NVIDIA_API_KEY',
    baseUrl: 'https://integrate.api.nvidia.com/v1',
  }),
  // Moonshot's international host; the 'kimi' provider is the .cn host.
  moonshotai: provider('moonshotai', 'openai', {
    apiKeyEnv: 'MOONSHOT_API_KEY',
    baseUrl: 'https://api.moonshot.ai/v1',
  }),
  'moonshotai-cn': provider('moonshotai-cn', 'openai', {
    apiKeyEnv: 'MOONSHOT_API_KEY',
    baseUrl: 'https://api.moonshot.cn/v1',
  }),
  'zai-coding-cn': provider('zai-coding-cn', 'openai', {
    apiKeyEnv: 'ZAI_CODING_CN_API_KEY',
    baseUrl: 'https://open.bigmodel.cn/api/coding/paas/v4',
  }),
  'qwen-token-plan': provider('qwen-token-plan', 'openai', {
    apiKeyEnv: 'QWEN_TOKEN_PLAN_API_KEY',
    baseUrl: 'https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1',
  }),
  'qwen-token-plan-cn': provider('qwen-token-plan-cn', 'openai', {
    apiKeyEnv: 'QWEN_TOKEN_PLAN_CN_API_KEY',
    baseUrl: 'https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1',
  }),
  'qwen-token-plan-individual': provider('qwen-token-plan-individual', 'openai', {
    apiKeyEnv: 'QWEN_TOKEN_PLAN_API_KEY',
    baseUrl: 'https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1',
  }),
  xiaomi: provider('xiaomi', 'openai', {
    apiKeyEnv: 'XIAOMI_API_KEY',
    baseUrl: 'https://api.xiaomimimo.com/v1',
  }),
  'xiaomi-token-plan-ams': provider('xiaomi-token-plan-ams', 'openai', {
    apiKeyEnv: 'XIAOMI_TOKEN_PLAN_AMS_API_KEY',
    baseUrl: 'https://token-plan-ams.xiaomimimo.com/v1',
  }),
  'xiaomi-token-plan-cn': provider('xiaomi-token-plan-cn', 'openai', {
    apiKeyEnv: 'XIAOMI_TOKEN_PLAN_CN_API_KEY',
    baseUrl: 'https://token-plan-cn.xiaomimimo.com/v1',
  }),
  'xiaomi-token-plan-sgp': provider('xiaomi-token-plan-sgp', 'openai', {
    apiKeyEnv: 'XIAOMI_TOKEN_PLAN_SGP_API_KEY',
    baseUrl: 'https://token-plan-sgp.xiaomimimo.com/v1',
  }),
  'ant-ling': provider('ant-ling', 'openai', {
    apiKeyEnv: 'ANT_LING_API_KEY',
    baseUrl: 'https://api.ant-ling.com/v1',
  }),
  // Anthropic-messages hosts (pi-ai serves these through the Anthropic protocol).
  'minimax-cn': provider('minimax-cn', 'anthropic', {
    apiKeyEnv: 'MINIMAX_CN_API_KEY',
    baseUrl: 'https://api.minimaxi.com/anthropic',
  }),
  'vercel-ai-gateway': provider('vercel-ai-gateway', 'anthropic', {
    apiKeyEnv: 'AI_GATEWAY_API_KEY',
    baseUrl: 'https://ai-gateway.vercel.sh',
  }),
  // Multi-API gateways: the transport is decided per model from the catalog
  // entry's api field (see MULTI_API_PROVIDERS in client.ts).
  fireworks: provider('fireworks', 'openai', {
    apiKeyEnv: 'FIREWORKS_API_KEY',
    baseUrl: 'https://api.fireworks.ai/inference/v1',
  }),
  opencode: provider('opencode', 'openai', {
    apiKeyEnv: 'OPENCODE_API_KEY',
    baseUrl: 'https://opencode.ai/zen/v1',
  }),
  'opencode-go': provider('opencode-go', 'openai', {
    apiKeyEnv: 'OPENCODE_API_KEY',
    baseUrl: 'https://opencode.ai/zen/go/v1',
  }),
  // Account-templated gateway: the concrete base URL is resolved from
  // CLOUDFLARE_ACCOUNT_ID/CLOUDFLARE_GATEWAY_ID (or base_url) per API family.
  'cloudflare-ai-gateway': provider('cloudflare-ai-gateway', 'openai', {
    apiKeyEnv: 'CLOUDFLARE_API_KEY',
  }),
  // Pi's own gateway: the wire protocol is pi-messages (see llms/piMessages.ts)
  // and the model catalog is live (radiusGateway.ts), not static.
  radius: provider('radius', 'openai', {
    apiKeyEnv: 'RADIUS_API_KEY',
    baseUrl: 'https://radius.pi.dev',
  }),
  openrouter: provider('openrouter', 'openai', {
    apiKeyEnv: 'OPENROUTER_API_KEY',
    baseUrl: 'https://openrouter.ai/api/v1',
  }),
  'claude-code': provider('claude-code', 'claude-code', {
    baseUrl: 'claude-code://local',
    modelsDevVendor: 'anthropic',
    billing: 'subscription',
  }),
  // The factory uses the native Generate Content adapter, not OpenAI compat.
  gemini: provider('gemini', 'openai', {
    apiKeyEnv: 'GEMINI_API_KEY',
    baseUrl: 'https://generativelanguage.googleapis.com/v1beta',
  }),
  kimi: provider('kimi', 'openai', {
    apiKeyEnv: 'MOONSHOT_API_KEY',
    baseUrl: 'https://api.moonshot.cn/v1',
  }),
  'kimi-code': provider('kimi-code', 'openai', {
    apiKeyEnv: 'KIMI_CODE_API_KEY',
    baseUrl: 'https://api.kimi.com/coding/v1',
  }),
  // Auth is GCP Application Default Credentials (or a Vertex express API
  // key), not a registry-managed API key, so there is no apiKeyEnv here.
  'google-vertex': provider('google-vertex', 'openai', {
    baseUrl: 'https://aiplatform.googleapis.com',
  }),
  mistral: provider('mistral', 'openai', {
    apiKeyEnv: 'MISTRAL_API_KEY',
    baseUrl: 'https://api.mistral.ai',
  }),
  // The endpoint is account-scoped: the base URL is materialized from
  // CLOUDFLARE_ACCOUNT_ID at client construction, not stored statically.
  'cloudflare-workers-ai': provider('cloudflare-workers-ai', 'openai', {
    apiKeyEnv: 'CLOUDFLARE_API_KEY',
  }),
  qwen: provider('qwen', 'openai', {
    apiKeyEnv: 'DASHSCOPE_API_KEY',
    baseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
  }),
  zhipu: provider('zhipu', 'openai', {
    apiKeyEnv: 'ZHIPU_API_KEY',
    baseUrl: 'https://api.z.ai/api/coding/paas/v4',
  }),
  deepseek: provider('deepseek', 'openai', {
    apiKeyEnv: 'DEEPSEEK_API_KEY',
    baseUrl: 'https://api.deepseek.com/v1',
  }),
  minimax: provider('minimax', 'openai', {
    apiKeyEnv: 'MINIMAX_API_KEY',
    baseUrl: 'https://api.minimax.io/v1',
  }),
  ollama: provider('ollama', 'openai', {
    baseUrl: 'http://localhost:11434/v1',
    defaultApiKey: 'ollama',
    // A local daemon either answers or is down; long cloud-style backoffs just
    // stall the turn in front of a user who can see the server.
    retry: { delaysMs: [250, 500], maxSuggestedDelayMs: 5_000 },
  }),
  lmstudio: provider('lmstudio', 'openai', {
    baseUrl: 'http://localhost:1234/v1',
    defaultApiKey: 'lm-studio',
    retry: { delaysMs: [250, 500], maxSuggestedDelayMs: 5_000 },
  }),
  custom: provider('custom', 'openai', {
    apiKeyEnv: 'CUSTOM_API_KEY',
  }),
} as const satisfies Record<string, ProviderConfig>

export type ProviderName = keyof typeof PROVIDERS

export type ProviderOverrides = Readonly<Record<string, unknown>>


const PROVIDER_ALIASES: Readonly<Record<string, ProviderName>> = {
  'claude_code': 'claude-code',
  codex: 'openai-codex',
  'chatgpt': 'openai-codex',
  'openai_codex': 'openai-codex',
  copilot: 'github-copilot',
  'gh-copilot': 'github-copilot',
  'github_copilot': 'github-copilot',
  'azure-openai': 'azure',
  'azure_openai': 'azure',
  'azure-openai-responses': 'azure',
  bedrock: 'amazon-bedrock',
  aws: 'amazon-bedrock',
  'amazon_bedrock': 'amazon-bedrock',
  groqcloud: 'groq',
  'x-ai': 'xai',
  'hf': 'huggingface',
  'hugging-face': 'huggingface',
  moonshot: 'moonshotai',
  'moonshot-cn': 'moonshotai-cn',
  'moonshotai_cn': 'moonshotai-cn',
  'zai-coding': 'zai-coding-cn',
  bigmodel: 'zai-coding-cn',
  vercel: 'vercel-ai-gateway',
  'vercel_gateway': 'vercel-ai-gateway',
  'minimax_cn': 'minimax-cn',
  'opencode-zen': 'opencode',
  cloudflare: 'cloudflare-ai-gateway',
  'cf-ai-gateway': 'cloudflare-ai-gateway',
  'pi-gateway': 'radius',
  vertex: 'google-vertex',
  'google_vertex': 'google-vertex',
  'workers-ai': 'cloudflare-workers-ai',
  'workers_ai': 'cloudflare-workers-ai',
  'cf-workers-ai': 'cloudflare-workers-ai',
}

/**
 * models.dev names some providers differently from Xerxes (`google` is the
 * Gemini API, `zai`/`zhipuai` are Zhipu). A table of provider names — never
 * of models.
 */
const MODELS_DEV_PROVIDER_NAMES: Readonly<Record<string, ProviderName>> = {
  google: 'gemini',
  zai: 'zhipu',
  zhipuai: 'zhipu',
  'zai-coding-plan': 'zhipu',
  alibaba: 'qwen',
  'kimi-for-coding': 'kimi-code',
  moonshotai: 'moonshotai',
  'moonshotai-cn': 'moonshotai-cn',
}

function xerxesProviderFor(modelsDevId: string): ProviderName | undefined {
  const mapped = MODELS_DEV_PROVIDER_NAMES[modelsDevId]
  if (mapped) return mapped
  return isProviderName(modelsDevId) ? modelsDevId : undefined
}

export function isProviderName(value: string): value is ProviderName {
  return Object.hasOwn(PROVIDERS, value)
}

/** Honor `provider/model` routing syntax before consulting model prefixes. */
export function detectProvider(model: string, environment: Readonly<Record<string, string | undefined>> = process.env): ProviderName {
  const slash = model.indexOf('/')
  if (slash >= 0) {
    const explicit = model.slice(0, slash).toLowerCase()
    const alias = PROVIDER_ALIASES[explicit]
    if (alias) {
      return alias
    }
    if (isProviderName(explicit)) {
      return explicit
    }
    // An explicit `prefix/model` is a routing decision, not a guess: silently
    // retargeting an unrecognized prefix to OpenAI would send the request to
    // the wrong provider. Plugin provider prefixes are resolved by the client
    // factory before this registry path runs.
    throw new ConfigurationError(
      'model',
      `unknown provider prefix '${explicit}' in '${model}'; use a registered provider prefix, ` +
      'a plugin provider selected through the client factory, or a bare model id',
    )
  }
  // A bare id: whichever provider models.dev lists it under, when that is a
  // single provider Xerxes can drive — or, when several resell it, the single
  // one of those this environment holds a key for. Otherwise the
  // OpenAI-compatible default — never a guess from the model's name.
  const owners = new Set<ProviderName>()
  for (const provider of modelsDev.peek()) {
    if (!provider.models.has(model)) continue
    const name = xerxesProviderFor(provider.id)
    if (name) owners.add(name)
  }
  if (owners.size === 1) return [...owners][0]!
  const keyed = [...owners].filter(name => {
    const variable = PROVIDERS[name].apiKeyEnv
    return Boolean((variable && environment[variable]) || (name === 'gemini' && environment.GOOGLE_API_KEY))
  })
  return keyed.length === 1 ? keyed[0]! : 'openai'
}

export function bareModel(model: string): string {
  const slash = model.indexOf('/')
  return slash >= 0 ? model.slice(slash + 1) : model
}

/** Providers whose native upstream model IDs use the provider's own name as an org prefix (e.g. `nvidia/nemotron-...`). */
const SELF_NAMESPACED_MODEL_PROVIDERS: ReadonlySet<ProviderName> = new Set([
  'nvidia',
])

export function providerModel(model: string, providerName: ProviderName): string {
  const slash = model.indexOf('/')
  if (slash < 0) return model
  const prefix = model.slice(0, slash).toLowerCase()
  const rest = model.slice(slash + 1)
  const resolvedPrefix = PROVIDER_ALIASES[prefix] ?? (isProviderName(prefix) ? prefix : undefined)
  if (resolvedPrefix === providerName || (resolvedPrefix === 'kimi' && providerName === 'kimi-code')) {
    if (SELF_NAMESPACED_MODEL_PROVIDERS.has(providerName) && !rest.includes('/')) {
      return model
    }
    return rest
  }
  return model
}

export function resolveProvider(model: string, overrides: ProviderOverrides = {}): ProviderName {
  const configKey = typeof overrides.provider === 'string' ? 'provider' : 'provider_type'
  const configured = overrides[configKey]
  // An empty string is an unset override (many callers default to ''), not an
  // unknown provider name — fall through to automatic routing like `undefined`.
  if (typeof configured === 'string' && configured.trim()) {
    const normalized = configured.toLowerCase().replaceAll('_', '-')
    const alias = PROVIDER_ALIASES[normalized]
    if (alias) return alias
    if (isProviderName(normalized)) return normalized
    throw new ConfigurationError(
      configKey,
      `unknown provider '${configured}'; omit provider/provider_type to enable automatic model routing`,
    )
  }

  const baseUrl = typeof overrides.base_url === 'string'
    ? overrides.base_url.toLowerCase()
    : typeof overrides.custom_base_url === 'string'
      ? overrides.custom_base_url.toLowerCase()
      : ''
  if (baseUrl.startsWith('claude-code://') || model.toLowerCase().startsWith('claude-code/')) {
    return 'claude-code'
  }
  // Routing to the subscription backend is explicit only — `codex/gpt-5.3-codex`
  // or a matching base URL. A `-codex` model suffix is deliberately NOT a
  // trigger: silently moving `openai/gpt-5.3-codex` off the metered API onto
  // the user's ChatGPT plan changes who pays for the turn.
  if (baseUrl.includes('/backend-api/codex')) {
    return 'openai-codex'
  }
  if (baseUrl.includes('openrouter.ai') || model.toLowerCase().startsWith('openrouter/')) {
    return 'openrouter'
  }
  if (baseUrl.includes('kimi.com/coding')) {
    return 'kimi-code'
  }
  const slash = model.indexOf('/')
  const prefixed = slash > 0 && isProviderName(PROVIDER_ALIASES[model.slice(0, slash).toLowerCase()] ?? model.slice(0, slash).toLowerCase())
  return (!prefixed && providerServingBaseUrl(baseUrl)) || detectProvider(model)
}

/**
 * The one provider whose own endpoint is this base URL (same host and port),
 * e.g. the Gemini API root or Ollama's local port. Hosts several providers
 * share answer nothing.
 */
function providerServingBaseUrl(baseUrl: string): ProviderName | undefined {
  const host = urlHost(baseUrl)
  if (!host) return undefined
  const matches = (Object.keys(PROVIDERS) as ProviderName[]).filter(name => urlHost(PROVIDERS[name].baseUrl ?? '') === host)
  return matches.length === 1 ? matches[0] : undefined
}

function urlHost(value: string): string | undefined {
  try {
    const url = new URL(value)
    return url.protocol.startsWith('http') ? url.host.toLowerCase() : undefined
  } catch {
    return undefined
  }
}

export function getProviderConfig(providerName: ProviderName): ProviderConfig {
  return PROVIDERS[providerName]
}

/**
 * The API key for a provider: an explicit `<provider>_api_key` override, else
 * the provider's environment variable, else its placeholder default.
 *
 * `requestBaseUrl` is where the request will actually go. An environment key
 * is ambient — the user exported it for that vendor — so it is attached only
 * when the request goes to that provider's own registry host (or when no base
 * URL override is given). A custom endpoint that merely falls back to the
 * `openai` route therefore never receives `OPENAI_API_KEY`. Providers with no
 * registry default (custom, azure, account-scoped gateways) name a variable
 * that exists only for the user's chosen endpoint, so theirs is still sent.
 * `XERXES_ALLOW_AMBIENT_KEY=1` restores the old behavior.
 */
export function getApiKey(
  providerName: ProviderName,
  overrides: ProviderOverrides = {},
  environment: Readonly<Record<string, string | undefined>> = process.env,
  requestBaseUrl?: string,
): string {
  const configured = overrides[`${providerName}_api_key`]
  if (typeof configured === 'string' && configured) {
    return configured
  }
  const providerConfig: ProviderConfig = PROVIDERS[providerName]
  if (providerConfig.apiKeyEnv && ambientApiKeyAllowed(providerName, requestBaseUrl, environment)) {
    const environmentValue = environment[providerConfig.apiKeyEnv]
      || (providerName === 'gemini' ? environment.GOOGLE_API_KEY : undefined)
    if (environmentValue) {
      return environmentValue
    }
  }
  return providerConfig.defaultApiKey ?? ''
}

/** Whether a provider's environment key may accompany a request to `requestBaseUrl`. */
export function ambientApiKeyAllowed(
  providerName: ProviderName,
  requestBaseUrl: string | undefined,
  environment: Readonly<Record<string, string | undefined>> = process.env,
): boolean {
  if (requestBaseUrl === undefined || !requestBaseUrl.trim()) return true
  if (environment.XERXES_ALLOW_AMBIENT_KEY?.trim() === '1') return true
  const own = (PROVIDERS[providerName] as ProviderConfig).baseUrl
  if (!own) return true
  if (providerName === 'gemini') {
    try {
      return new URL(requestBaseUrl).origin === new URL(own).origin
    } catch {
      return false
    }
  }
  const ownHost = httpHost(own)
  return ownHost !== undefined && httpHost(requestBaseUrl) === ownHost
}

/**
 * Why a request carries no key although one is exported: a one-line hint for
 * a 401, or undefined when nothing was withheld.
 */
export function ambientApiKeyWithheldHint(
  providerName: ProviderName,
  requestBaseUrl: string | undefined,
  environment: Readonly<Record<string, string | undefined>> = process.env,
): string | undefined {
  const variable = providerName === 'gemini' && !environment.GEMINI_API_KEY && environment.GOOGLE_API_KEY
    ? 'GOOGLE_API_KEY'
    : (PROVIDERS[providerName] as ProviderConfig).apiKeyEnv
  if (!variable || !environment[variable]) return undefined
  if (ambientApiKeyAllowed(providerName, requestBaseUrl, environment)) return undefined
  const host = httpHost(requestBaseUrl ?? '') ?? 'this endpoint'
  return `Xerxes withheld the ambient ${variable} from ${host} because it is not ${providerName}'s own host; `
    + 'set an api_key on the profile or XERXES_ALLOW_AMBIENT_KEY=1.'
}

/** host[:port] of an http(s) URL, lowercased; undefined for anything else. */
function httpHost(value: string): string | undefined {
  try {
    const url = new URL(value)
    return url.protocol === 'http:' || url.protocol === 'https:' ? url.host.toLowerCase() : undefined
  } catch {
    return undefined
  }
}

/** Default connect / response-headers timeout for a provider request. */
export const DEFAULT_PROVIDER_CONNECT_TIMEOUT_MS = 15_000
const MAX_PROVIDER_CONNECT_TIMEOUT_MS = 600_000
const MAX_NETWORK_RETRIES_LIMIT = 100

/** True for a base URL on this machine: localhost, 127.0.0.0/8, ::1, or a unix socket. */
export function isLoopbackBaseUrl(baseUrl: string | undefined): boolean {
  if (!baseUrl) return false
  const trimmed = baseUrl.trim().toLowerCase()
  if (trimmed.startsWith('unix:') || trimmed.startsWith('http+unix:')) return true
  let hostname: string
  try {
    hostname = new URL(trimmed).hostname
  } catch {
    return false
  }
  hostname = hostname.replace(/^\[|\]$/g, '')
  return hostname === 'localhost'
    || hostname === '::1'
    || /^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(hostname)
}

/**
 * How many times a turn retries a refused, reset or unreachable connection
 * before it fails: a local server either answers or is down, so it gets 3;
 * a remote route gets 6 (about a minute of backoff).
 */
export function defaultMaxNetworkRetries(baseUrl?: string): number {
  return isLoopbackBaseUrl(baseUrl) ? 3 : 6
}

/** Parsed `runtime.provider` settings. */
export interface ProviderNetworkConfig {
  readonly connectTimeoutMs: number
  /** Absent means {@link defaultMaxNetworkRetries} for the route's base URL. */
  readonly maxNetworkRetries?: number
}

/**
 * Parse `runtime.provider: { connect_timeout_ms, max_network_retries }`.
 * `XERXES_PROVIDER_CONNECT_TIMEOUT_MS` / `XERXES_PROVIDER_MAX_NETWORK_RETRIES`
 * win over the file. Invalid values throw a ValidationError naming the key.
 */
export function parseProviderNetworkConfig(
  runtime: Readonly<Record<string, unknown>>,
  env: Readonly<Record<string, string | undefined>> = process.env,
): ProviderNetworkConfig {
  // `runtime.provider` is already the provider NAME in existing configs
  // (runtimeConnection.ts reads it as a string), so the network settings live
  // under `provider_network`. An object under `provider` is still accepted;
  // a string there is the provider name and is ignored here, never an error.
  const legacy = runtime.provider
  const dedicated = runtime.provider_network
  if (dedicated !== undefined && dedicated !== null && (typeof dedicated !== 'object' || Array.isArray(dedicated))) {
    throw new ValidationError('provider_network', 'must be an object with connect_timeout_ms and/or max_network_retries', dedicated)
  }
  const legacySection = legacy !== null && typeof legacy === 'object' && !Array.isArray(legacy) ? legacy as Readonly<Record<string, unknown>> : {}
  const file: Readonly<Record<string, unknown>> = { ...legacySection, ...((dedicated ?? {}) as Readonly<Record<string, unknown>>) }
  const connectTimeoutMs = boundedInteger(
    env.XERXES_PROVIDER_CONNECT_TIMEOUT_MS?.trim() || file.connect_timeout_ms,
    env.XERXES_PROVIDER_CONNECT_TIMEOUT_MS?.trim() ? 'XERXES_PROVIDER_CONNECT_TIMEOUT_MS' : 'provider.connect_timeout_ms',
    1,
    MAX_PROVIDER_CONNECT_TIMEOUT_MS,
  ) ?? DEFAULT_PROVIDER_CONNECT_TIMEOUT_MS
  const maxNetworkRetries = boundedInteger(
    env.XERXES_PROVIDER_MAX_NETWORK_RETRIES?.trim() || file.max_network_retries,
    env.XERXES_PROVIDER_MAX_NETWORK_RETRIES?.trim() ? 'XERXES_PROVIDER_MAX_NETWORK_RETRIES' : 'provider.max_network_retries',
    0,
    MAX_NETWORK_RETRIES_LIMIT,
  )
  return { connectTimeoutMs, ...(maxNetworkRetries === undefined ? {} : { maxNetworkRetries }) }
}

function boundedInteger(raw: unknown, key: string, min: number, max: number): number | undefined {
  if (raw === undefined || raw === null || raw === '') return undefined
  const value = typeof raw === 'string' ? Number(raw) : raw
  if (typeof value !== 'number' || !Number.isInteger(value) || value < min || value > max) {
    throw new ValidationError(key, `must be an integer from ${min} to ${max}`, raw)
  }
  return value
}

export function providerDefaultHeaders(providerName: ProviderName): Record<string, string> {
  if (providerName !== 'kimi-code') {
    return {}
  }
  return {
    'User-Agent': 'claude-code/1.0.0',
    'X-Stainless-Lang': 'claude-code',
    'X-Client-Name': 'claude-code',
  }
}

export interface CostSource {
  readonly provider?: string
  readonly baseUrl?: string
  /** Prices the provider itself published for this model (its /models entry). */
  readonly reported?: LiveCost
  readonly cacheReadTokens?: number
  readonly cacheWriteTokens?: number
}

/**
 * True when a plan, not per-token billing, pays for this provider's calls.
 * An `anthropic` profile without an API key signs in with a Claude Pro/Max
 * subscription session, so it counts as a plan too.
 */
export function providerBilledBySubscription(provider: string | undefined, options: { readonly apiKey?: string } = {}): boolean {
  if (!provider) return false
  if (provider === 'anthropic') return !options.apiKey?.trim()
  const config = Object.prototype.hasOwnProperty.call(PROVIDERS, provider)
    ? PROVIDERS[provider as keyof typeof PROVIDERS] as ProviderConfig
    : undefined
  return config?.billing === 'subscription'
}

function nonNegativeFinite(value: number | undefined): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function explicitProviderPrefix(model: string): ProviderName | undefined {
  const slash = model.indexOf('/')
  if (slash <= 0) return undefined
  const prefix = model.slice(0, slash).trim().toLowerCase()
  return PROVIDER_ALIASES[prefix] ?? (isProviderName(prefix) ? prefix : undefined)
}

/**
 * What a run cost, in USD, from published prices only: the provider's own,
 * else models.dev's. Undefined when nobody publishes a price for the model —
 * an unknown cost, never an invented one (and never a fake $0).
 */
export function calcCost(model: string, inputTokens: number, outputTokens: number, source: CostSource = {}): number | undefined {
  if (!nonNegativeFinite(inputTokens) || !nonNegativeFinite(outputTokens)) return undefined
  if (source.cacheReadTokens !== undefined && !nonNegativeFinite(source.cacheReadTokens)) return undefined
  if (source.cacheWriteTokens !== undefined && !nonNegativeFinite(source.cacheWriteTokens)) return undefined
  const providerHint = source.provider?.trim() || explicitProviderPrefix(model)
  const price = source.reported
    ?? (providerHint ? reportedModelCapability(providerHint, model)?.cost : undefined)
    ?? modelsDev.find({ model, ...(source.provider ? { provider: source.provider } : {}), ...(source.baseUrl ? { baseUrl: source.baseUrl } : {}) })?.cost
  if (!price || !nonNegativeFinite(price.input) || !nonNegativeFinite(price.output)) return undefined
  if (source.cacheReadTokens && price.cacheRead !== undefined && !nonNegativeFinite(price.cacheRead)) return undefined
  if (source.cacheWriteTokens && price.cacheWrite !== undefined && !nonNegativeFinite(price.cacheWrite)) return undefined
  const cacheRead = source.cacheReadTokens && price.cacheRead !== undefined ? source.cacheReadTokens * price.cacheRead : 0
  const cacheWrite = source.cacheWriteTokens && price.cacheWrite !== undefined ? source.cacheWriteTokens * price.cacheWrite : 0
  const total = (inputTokens * price.input + outputTokens * price.output + cacheRead + cacheWrite) / 1_000_000
  return nonNegativeFinite(total) ? total : undefined
}

/** Transient-failure patience for the route that would serve this model. */
export function retryPolicyForModel(model: string, overrides: ProviderOverrides = {}): ProviderRetryPolicy {
  return PROVIDERS[resolveProvider(model, overrides)].retry ?? DEFAULT_RETRY_POLICY
}

export interface EffectiveContextLimitOptions {
  /** Resolved model window from profile overrides or Pi's generated catalog. */
  readonly contextLimit?: number
  /** Actual configured reply allowance for this request. */
  readonly requestedOutputTokens?: number
}

/** Prompt budget from resolved model capacity and caller-configured output. */
export function effectiveContextLimit(options: EffectiveContextLimitOptions = {}): number {
  const reported = options.contextLimit
  if (typeof reported !== 'number' || !Number.isFinite(reported) || reported <= 0) return 0
  const limit = Math.floor(reported)
  const requested = options.requestedOutputTokens
  const reserve = typeof requested === 'number' && Number.isFinite(requested) && requested > 0
    ? Math.min(limit, Math.floor(requested))
    : 0
  return limit - reserve
}
