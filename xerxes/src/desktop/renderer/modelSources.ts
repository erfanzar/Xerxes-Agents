// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * A model by its real name, and the sources that can serve it. People pick a
 * model first ("Claude Opus 5.6"); the source (an account, an API key,
 * OpenRouter, their own endpoint) is how Xerxes reaches it. The same model has
 * a different id at each source, so ids are compared by `modelKey`.
 */

import type { ModelChoice, ProviderRow } from './types.js'

export type SourceKind = 'claude' | 'chatgpt' | 'key' | 'custom'

export interface FeaturedModel { readonly id: string; readonly name: string; readonly family: string; readonly released: string }
export interface FeaturedMaker { readonly id: string; readonly name: string; readonly models: readonly FeaturedModel[] }
export interface WantedModel { readonly key: string; readonly name: string; readonly maker: string }

export interface SourceOption {
  readonly id: string; readonly kind: SourceKind; readonly name: string; readonly detail: string
  /** For a key: the provider type Xerxes connects it as, its address, and where a key is made. */
  readonly provider?: string; readonly baseUrl?: string; readonly keyUrl?: string
}

const key = (provider: string, name: string, baseUrl: string, keyUrl: string, detail: string): SourceOption =>
  ({ id: `${provider}-key`, kind: 'key', name: `${name} API key`, detail, provider, baseUrl, keyUrl })

const PAY = (host: string): string => `Pay for what you use, with a key from ${host}`
const CLAUDE: SourceOption = { id: 'claude', kind: 'claude', name: 'Claude account', detail: 'Use your Claude Pro, Max or Team plan' }
const CHATGPT: SourceOption = { id: 'chatgpt', kind: 'chatgpt', name: 'ChatGPT account', detail: 'Use your ChatGPT Plus, Pro or Team plan' }
export const OPENROUTER: SourceOption = key('openrouter', 'OpenRouter', 'https://openrouter.ai/api/v1', 'https://openrouter.ai/keys', 'One key for models from every maker')
export const CUSTOM: SourceOption = { id: 'custom', kind: 'custom', name: 'Custom endpoint', detail: 'Your company’s or your own server, by its web address' }

const KEYS: Readonly<Record<string, SourceOption>> = {
  anthropic: key('anthropic', 'Anthropic', 'https://api.anthropic.com', 'https://console.anthropic.com/settings/keys', PAY('console.anthropic.com')),
  openai: key('openai', 'OpenAI', 'https://api.openai.com/v1', 'https://platform.openai.com/api-keys', PAY('platform.openai.com')),
  google: key('gemini', 'Google Gemini', 'https://generativelanguage.googleapis.com/v1beta', 'https://aistudio.google.com/apikey', PAY('aistudio.google.com')),
  xai: key('xai', 'xAI', 'https://api.x.ai/v1', 'https://console.x.ai', PAY('console.x.ai')),
  deepseek: key('deepseek', 'DeepSeek', 'https://api.deepseek.com/v1', 'https://platform.deepseek.com/api_keys', PAY('platform.deepseek.com')),
  mistral: key('mistral', 'Mistral', 'https://api.mistral.ai', 'https://console.mistral.ai/api-keys', PAY('console.mistral.ai')),
  moonshotai: key('moonshotai', 'Moonshot AI', 'https://api.moonshot.ai/v1', 'https://platform.moonshot.ai/console/api-keys', PAY('platform.moonshot.ai')),
}

/** Where a maker's models can be reached, easiest first. A maker without a direct route here is served by OpenRouter. */
export function sourcesFor(maker: string): SourceOption[] {
  const account = maker === 'anthropic' ? [CLAUDE] : maker === 'openai' ? [CHATGPT] : []
  return [...account, ...(KEYS[maker] ? [KEYS[maker]] : []), OPENROUTER, CUSTOM]
}

/** Every source, for connecting one without a model in mind. */
export const ALL_SOURCES: readonly SourceOption[] = [CLAUDE, CHATGPT, KEYS.anthropic!, KEYS.openai!, KEYS.google!, OPENROUTER, KEYS.xai!, KEYS.deepseek!, KEYS.mistral!, KEYS.moonshotai!, CUSTOM]

const PROVIDER_MAKER: Readonly<Record<string, string>> = {
  anthropic: 'anthropic', 'claude-code': 'anthropic', openai: 'openai', 'openai-codex': 'openai', gemini: 'google', 'google-vertex': 'google',
  xai: 'xai', deepseek: 'deepseek', mistral: 'mistral', moonshotai: 'moonshotai', 'moonshotai-cn': 'moonshotai', kimi: 'moonshotai', zhipu: 'zai', qwen: 'alibaba',
}
const PREFIX_MAKER: Readonly<Record<string, string>> = { 'x-ai': 'xai', 'z-ai': 'zai', qwen: 'alibaba', mistralai: 'mistral', 'claude-code': 'anthropic' }
const MAKER_NAMES: Readonly<Record<string, string>> = {
  anthropic: 'Anthropic', openai: 'OpenAI', google: 'Google', xai: 'xAI', deepseek: 'DeepSeek', moonshotai: 'Moonshot AI', zai: 'Z.ai', alibaba: 'Alibaba', mistral: 'Mistral',
}
const ID_MAKER: ReadonlyArray<readonly [RegExp, string]> = [
  [/^claude|^(opus|sonnet|haiku|fable)\b/, 'anthropic'], [/^(gpt|o\d|chatgpt|codex)/, 'openai'], [/^(gemini|gemma)/, 'google'], [/^grok/, 'xai'],
  [/^deepseek/, 'deepseek'], [/^kimi/, 'moonshotai'], [/^glm/, 'zai'], [/^qwen/, 'alibaba'], [/^(mistral|magistral|ministral|codestral)/, 'mistral'],
]

/** Who made a model: said by the id at a source that carries several makers, else by the source itself. */
export function makerOf(id: string, provider = ''): string {
  const slash = id.indexOf('/'), prefix = slash > 0 ? id.slice(0, slash).toLowerCase() : '', bare = id.slice(slash + 1).toLowerCase()
  if (prefix) return PREFIX_MAKER[prefix] ?? prefix
  return ID_MAKER.find(([pattern]) => pattern.test(bare))?.[1] ?? PROVIDER_MAKER[provider] ?? provider
}
export const makerName = (maker: string): string => MAKER_NAMES[maker] ?? (maker ? titleWords(maker) : 'Other')

/** One key for a model however a source spells it: `anthropic/claude-opus-5.6`, `claude-opus-5-6-20261221` and `claude-opus-5-6` agree. */
export function modelKey(id: string): string {
  return id.slice(id.lastIndexOf('/') + 1).trim().toLowerCase()
    .replace(/\[[^\]]*\]$/, '').replace(/:(?:free|nitro|floor|online|thinking|extended)$/, '').replace(/[._\s]+/g, '-')
    .replace(/-(?:20\d{6}|20\d\d-\d\d-\d\d|latest)$/, '')
}

const UPPER = new Set(['gpt', 'glm', 'oss', 'api', 'ai', 'vl', 'it', 'moe', 'hy'])
const titleWords = (raw: string): string => raw.split(/[-_\s]+/).filter(Boolean)
  .map(word => UPPER.has(word.toLowerCase()) ? word.toUpperCase() : /^\d+(?:\.\d+)?[bmk]$/i.test(word) ? word.toUpperCase() : /^o\d/.test(word) ? word : word[0]!.toUpperCase() + word.slice(1)).join(' ')

/** A readable name from an id, for models no source gives one: `claude-opus-5-6` is "Claude Opus 5.6". */
export function prettyModelName(id: string): string {
  const bare = id.slice(id.lastIndexOf('/') + 1).trim().replace(/\.gguf$/i, '')
  if (!bare || /\s/.test(bare)) return bare
  const dated = bare.replace(/-(?:20\d{6}|20\d\d-\d\d-\d\d)$/, '')
  // Version numbers some makers write with dashes, and a small open model's file suffix.
  const words = dated.replace(/(^|-)(\d{1,2})-(\d{1,2})(?=-|$)/g, '$1$2.$3').replace(/[-_](?:q\d\w*|mlx|gguf|instruct|\dbit)(?=[-_]|$)/gi, '')
  return titleWords(words).replace(/\b(GPT|GLM) (\d)/, '$1-$2').replace(/\bDeepseek\b/, 'DeepSeek')
}

const CLAUDE_ALIAS = /^(?:claude-code\/)?(opus|sonnet|haiku|fable)$/i
/** The model behind a listed id. A Claude account lists "opus" and the like, and says which model that is only while it can be reached. */
export function realModelId(choice: Pick<ModelChoice, 'id' | 'resolvedId'>, featured: readonly FeaturedMaker[] = []): string {
  if (choice.resolvedId) return choice.resolvedId
  const family = CLAUDE_ALIAS.exec(choice.id)?.[1]?.toLowerCase()
  return family ? featured.find(m => m.id === 'anthropic')?.models.find(m => m.family.toLowerCase().includes(family))?.id ?? choice.id : choice.id
}

/** What to call a model on screen: its maker's name for it, never an alias such as "default" and never a raw id. */
export function modelName(id: string, choice?: Pick<ModelChoice, 'label' | 'resolvedName' | 'resolvedId'>, featured: readonly FeaturedMaker[] = []): string {
  const wanted = modelKey(realModelId({ id, ...(choice?.resolvedId ? { resolvedId: choice.resolvedId } : {}) }, featured))
  for (const maker of featured) for (const m of maker.models) if (wanted === modelKey(m.id)) return m.name
  if (choice?.resolvedName) return withFamily(choice.resolvedName)
  if (choice?.resolvedId) return prettyModelName(choice.resolvedId)
  const label = choice?.label?.trim().replace(/^[\w .-]+:\s+(?=\S)/, '')
  return label && !/^default\b/i.test(label) ? withFamily(label) : /(?:^|\/)default$/i.test(id) ? 'Claude (chosen by your account)' : withFamily(prettyModelName(id))
}
const withFamily = (name: string): string => /^(opus|sonnet|haiku|fable)\b/i.test(name) ? `Claude ${name}` : name

const NOT_CHAT = /embed|whisper|tts|audio|speech|transcri|dall-?e|imagen|image|video|veo|sora|moderation|rerank|guard|realtime|live|translate|banana|babbage|davinci|lyria|robotics|aqa|search-api|similarity/i
/** Whether a listed model can hold a conversation; a key's list also has speech, picture and embedding models. */
export const isChatModel = (id: string): boolean => !NOT_CHAT.test(id)

type SourceProfile = Pick<ProviderRow, 'name' | 'label' | 'provider'> & { readonly baseUrl?: string; readonly local?: boolean }
/** The usual ports of the programs people run models with on their own computer. */
const LOCAL_SERVERS: Readonly<Record<string, string>> = { 11434: 'Ollama', 1234: 'LM Studio' }
const SOURCE_NAMES: Readonly<Record<string, string>> = { 'claude-code': 'Claude account', 'openai-codex': 'ChatGPT account', openrouter: 'OpenRouter', gemini: 'Google Gemini key', 'github-copilot': 'GitHub Copilot' }

/** What to call a connected source: how someone connected it, never the runtime's name for the program behind it. */
export function sourceName(profile: SourceProfile): string {
  const known = SOURCE_NAMES[profile.provider], own = profile.label || profile.name
  if (profile.local) {
    const port = profile.baseUrl && URL.canParse(profile.baseUrl) ? new URL(profile.baseUrl).port : ''
    return LOCAL_SERVERS[port] ?? (profile.provider === 'ollama' ? 'Ollama' : port ? `Local server at port ${port}` : 'Local server')
  }
  if (profile.provider === 'claude-code' || profile.provider === 'openai-codex') {
    // An account signed in to here carries the label it was given, which only matters once there are two.
    const label = own.replace(/^(?:claude-code|claude|openai-codex|codex|chatgpt)\b[-\s·]*/i, '').trim()
    const again = /^account-(\d+)$/i.exec(label)
    if (again) return `${known} ${again[1]}`
    return label && !/^(?:account|sign-in|code|oauth)$/i.test(label) ? `${known} (${label})` : known!
  }
  if (profile.provider === 'custom' || !profile.provider) return own
  if (known) return known
  const maker = PROVIDER_MAKER[profile.provider]
  return `${maker ? makerName(maker) : titleWords(profile.provider)} key`
}

/** Whose account a source is, and what keeps its sign-in: Claude Code or Codex on this computer, or Xerxes. */
export interface SourceAccount { readonly email?: string; readonly plan?: string; readonly via: 'claude_code' | 'codex' | 'xerxes' }
export interface SourceModels {
  readonly name: string; readonly label: string; readonly provider: string; readonly active: boolean; readonly local?: boolean; readonly models: readonly ModelChoice[]; readonly warning?: string
  readonly account?: SourceAccount
  /** An account signed in to through Xerxes, which can be signed out here. */
  readonly accountId?: string
  /** The last characters of a saved key. */
  readonly keyHint?: string
}
/** An account that is set up here but cannot answer until someone signs in. */
export type SignedOutSource = Pick<SourceModels, 'name' | 'label' | 'provider' | 'accountId'>

/** The model in use as something to connect to. "Default" at an account is whichever model it gives, so its newest stands in for it. */
export function wantedModel(model: { readonly key: string; readonly name: string; readonly model: string }, provider: string, featured: readonly FeaturedMaker[]): WantedModel {
  const maker = makerOf(model.model, provider), first = model.key === 'default' ? featured.find(m => m.id === maker)?.models[0] : undefined
  return first ? { key: modelKey(first.id), name: first.name, maker } : { key: model.key, name: model.name, maker }
}

export const accountOption = (provider: string): SourceOption | undefined => provider === 'claude-code' ? CLAUDE : provider === 'openai-codex' ? CHATGPT : undefined

/** Which account or key a source is, in one line: "ana@example.com · Max plan · signed in through Claude Code". */
export function sourceIdentity(source: Pick<SourceModels, 'provider' | 'account' | 'keyHint'>): string {
  if (source.keyHint) return `Key ending in ${source.keyHint}`
  const account = source.account
  if (!account) return ''
  const via = account.via === 'claude_code' ? 'signed in through Claude Code' : account.via === 'codex' ? 'signed in through Codex' : 'signed in through Xerxes'
  if (!account.email && !account.plan) return via[0]!.toUpperCase() + via.slice(1)
  return [account.email, account.plan ? `${account.plan} plan` : '', via].filter(Boolean).join(' · ')
}
export interface ModelRow {
  readonly key: string; readonly name: string; readonly maker: string
  readonly sources: readonly { readonly profile: string; readonly name: string; readonly model: string }[]
}

/** One row per model across the connected cloud sources, each with the sources that serve it; the source in use comes first. */
export function modelRows(profiles: readonly SourceModels[], featured: readonly FeaturedMaker[] = []): ModelRow[] {
  const rows = new Map<string, { key: string; name: string; maker: string; sources: { profile: string; name: string; model: string }[] }>()
  for (const profile of [...profiles].sort((a, b) => Number(b.active) - Number(a.active))) {
    if (profile.local) continue
    const seen = new Set<string>()
    for (const model of profile.models) {
      // An unexplained "default" beside named models is one of them.
      if (!isChatModel(model.id) || (!model.resolvedId && profile.models.length > 1 && /^(?:claude-code\/)?default$/i.test(model.id))) continue
      const real = realModelId(model, featured), k = modelKey(real)
      // Two aliases of one model at one source ("default" and "opus") are one choice.
      if (seen.has(k)) continue
      seen.add(k)
      const row = rows.get(k) ?? { key: k, name: modelName(model.id, model, featured), maker: makerOf(real, profile.provider), sources: [] }
      row.sources.push({ profile: profile.name, name: sourceName(profile), model: model.id })
      rows.set(k, row)
    }
  }
  return [...rows.values()]
}

/** The rows worth showing before anyone searches: the featured models, the one in use, and everything from a source with a short list. */
export function shortlist(rows: readonly ModelRow[], profiles: readonly SourceModels[], featured: readonly FeaturedMaker[], inUse: string): ModelRow[] {
  const keys = new Set(featured.flatMap(maker => maker.models.map(m => modelKey(m.id)))), small = new Set(profiles.filter(p => p.models.length <= 12).map(p => p.name))
  const order = new Map([...keys].map((k, index) => [k, index]))
  const listed = rows.filter(row => keys.has(row.key) || row.key === inUse || row.sources.some(source => small.has(source.profile)))
  return listed.sort((a, b) => (order.get(a.key) ?? 1_000) - (order.get(b.key) ?? 1_000))
}

export function byMaker(rows: readonly ModelRow[]): { readonly maker: string; readonly name: string; readonly rows: readonly ModelRow[] }[] {
  const groups = new Map<string, ModelRow[]>()
  for (const row of rows) groups.set(row.maker, [...groups.get(row.maker) ?? [], row])
  return [...groups].map(([maker, list]) => ({ maker, name: makerName(maker), rows: list }))
}

/** The wanted model as a source lists it, if it does. */
export const findModel = (models: readonly ModelChoice[], wanted: string, featured: readonly FeaturedMaker[] = []): ModelChoice | undefined => models.find(m => modelKey(realModelId(m, featured)) === wanted)

/** A connected source's models to choose from: conversation models by name, the newest featured ones first. */
export function sourceChoices(source: SourceModels, featured: readonly FeaturedMaker[]): ModelRow[] {
  const order = new Map(featured.flatMap(maker => maker.models.map(m => modelKey(m.id))).map((k, index) => [k, index]))
  return modelRows([source], featured).sort((a, b) => (order.get(a.key) ?? 1_000) - (order.get(b.key) ?? 1_000))
}

/** A profile name for a key that no other profile has; the provider's own name when it is free or already that provider's. */
export function sourceProfileName(option: SourceOption, baseUrl: string, providers: readonly Pick<ProviderRow, 'name' | 'provider' | 'baseUrl'>[]): string {
  let host = ''
  try { host = new URL(baseUrl).host } catch { /* checked by the runtime */ }
  const wanted = option.kind === 'custom' ? host || 'custom' : option.provider ?? 'custom', provider = option.kind === 'custom' ? 'custom' : option.provider
  for (let n = 1; ; n += 1) {
    const name = n === 1 ? wanted : `${wanted}-${n}`, taken = providers.find(p => p.name.toLowerCase() === name.toLowerCase())
    if (!taken || (taken.provider === provider && (option.kind !== 'custom' || taken.baseUrl === baseUrl))) return name
  }
}

/** An address as people paste it: with a scheme, and without the page they copied it from. */
export function tidyEndpoint(raw: string): string {
  const value = raw.trim().replace(/\/(?:chat\/completions|models|completions|responses)\/?$/i, '').replace(/\/+$/, '')
  if (!value || /^https?:\/\//i.test(value)) return value
  return /^(?:localhost|127\.|10\.|192\.168\.|\[::1\])/.test(value) ? `http://${value}` : `https://${value}`
}
