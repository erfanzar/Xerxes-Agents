// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isIP } from 'node:net'
import type { ProviderProfile } from '../bridge/profiles.js'
import type { FetchImplementation } from '../llms/client.js'
import type { LiveCost, LiveReasoning } from '../llms/modelsDev.js'
import { PROVIDERS, getApiKey, getProviderConfig, isProviderName, providerDefaultHeaders, type ProviderName } from '../llms/providerRegistry.js'
import { REDACTED, redactString } from '../security/redact.js'

export const MODEL_DISCOVERY_MAX_RESPONSE_BYTES = 1_048_576
export const MODEL_DISCOVERY_TIMEOUT_MS = 8_000

export interface ModelDiscoveryInput {
  readonly allowPrivateEndpoint?: boolean; readonly apiKey?: string; readonly baseUrl: string
  readonly environment?: Readonly<Record<string, string | undefined>>; readonly provider: string
  readonly resolveProviderCredential?: boolean; readonly signal?: AbortSignal
}
export interface ModelDiscoveryOptions {
  readonly fetchImplementation?: FetchImplementation; readonly resolveHostname?: (hostname: string) => Promise<readonly string[]>
  readonly maxResponseBytes?: number; readonly timeoutMs?: number
}
export interface DiscoveredModel {
  readonly contextLimit?: number; readonly id: string; readonly maxOutputTokens?: number
  readonly displayName?: string; readonly reasoning?: LiveReasoning; readonly cost?: LiveCost; readonly dynamicTools?: boolean
  /** Set only when the server states it; undefined means unknown, not text-only. */
  readonly imageInput?: boolean
}

const platformFetch = globalThis.fetch
const canonical = (p: string): string => p.trim().toLowerCase().replaceAll('_', '-')
const isRec = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const normHost = (h: string): string => h.toLowerCase().replace(/^\[|\]$/gu, '')
const posInt = (v: number | undefined, fb: number): number => v !== undefined && Number.isFinite(v) && v > 0 ? Math.trunc(v) : fb
const firstStr = (...vs: unknown[]): string => (vs.find(v => typeof v === 'string' && v.trim()) as string | undefined)?.trim() ?? ''
const firstPosInt = (...vs: unknown[]): number | undefined => vs.find((v): v is number => typeof v === 'number' && Number.isSafeInteger(v) && v > 0)

export function profileDiscoveryApiKey(profile: ProviderProfile, environment: Readonly<Record<string, string | undefined>> = process.env): string {
  if (profile.isolated_auth && !profile.api_key.trim()) throw new Error('The selected account has no dedicated API key')
  return discoveryApiKey(profile.provider, profile.api_key, environment, profile.base_url)
}

export function discoveryApiKey(
  provider: string, explicitApiKey: string | undefined, environment: Readonly<Record<string, string | undefined>> = process.env, baseUrl?: string,
): string {
  const explicit = explicitApiKey?.trim()
  if (explicit) return explicit
  const name = canonical(provider)
  if (!isProviderName(name)) return ''
  const cfg = PROVIDERS[name]
  if (baseUrl !== undefined && !providerOwnsEndpoint(cfg.baseUrl, baseUrl)) return ''
  if (name === 'gemini') return getApiKey(name, {}, environment, baseUrl).trim()
  return (cfg.apiKeyEnv ? environment[cfg.apiKeyEnv]?.trim() : '') || cfg.defaultApiKey || ''
}

export const discoverModelIds = async (input: ModelDiscoveryInput, options: ModelDiscoveryOptions = {}): Promise<string[]> =>
  (await discoverModelCatalog(input, options)).map(m => m.id)

export async function discoverModelCatalog(input: ModelDiscoveryInput, options: ModelDiscoveryOptions = {}): Promise<DiscoveredModel[]> {
  const err = validateModelDiscoveryUrl(input.baseUrl, input.allowPrivateEndpoint === true)
  if (err) throw new Error(err)
  const fetchImpl = options.fetchImplementation ?? globalThis.fetch
  const provider = isGoogleHost(input.baseUrl) ? 'gemini' : canonical(input.provider)
  const apiKey = input.resolveProviderCredential === false ? (input.apiKey?.trim() ?? '') : discoveryApiKey(provider, input.apiKey, input.environment, input.baseUrl)
  const timeoutMs = posInt(options.timeoutMs, MODEL_DISCOVERY_TIMEOUT_MS), maxBytes = posInt(options.maxResponseBytes, MODEL_DISCOVERY_MAX_RESPONSE_BYTES)
  const ctrl = new AbortController(), onAbort = () => ctrl.abort(input.signal?.reason)
  input.signal?.addEventListener('abort', onAbort, { once: true })
  const timer = setTimeout(() => ctrl.abort(new Error(`model discovery timed out after ${timeoutMs}ms`)), timeoutMs)
  timer.unref?.()
  try {
    if (input.signal?.aborted) ctrl.abort(input.signal.reason)
    const resolveHost = input.allowPrivateEndpoint === true ? undefined
      : options.resolveHostname ?? (fetchImpl === platformFetch ? resolveModelDiscoveryHostname : undefined)
    const models = new Map<string, DiscoveredModel>(), seenTokens = new Set<string>()
    const url = new URL(modelDiscoveryEndpoint(input.baseUrl, provider))
    let remaining = maxBytes
    for (let page = 0; ; page++) {
      ctrl.signal.throwIfAborted()
      if (resolveHost) await abortable(validateResolvedHost(input.baseUrl, resolveHost), ctrl.signal)
      const res = await abortable(fetchImpl(url.toString(), { headers: modelDiscoveryHeaders(provider, apiKey), redirect: 'error', signal: ctrl.signal }), ctrl.signal)
      if (!res.ok) throw new Error(`model endpoint returned HTTP ${res.status}`)
      const body = await boundedResponseText(res, remaining, ctrl.signal)
      remaining -= new TextEncoder().encode(body).byteLength
      let parsed: unknown
      try { parsed = JSON.parse(body) } catch { throw new Error('model endpoint returned invalid JSON') }
      for (const m of modelCatalogFromResponse(parsed, provider)) models.set(m.id, { ...models.get(m.id), ...m })
      const next = provider === 'gemini' && isRec(parsed) ? parsed.nextPageToken : undefined
      if (next === undefined || next === '') return [...models.values()]
      if (typeof next !== 'string' || next.length > 2048 || seenTokens.has(next) || page >= 19) throw new Error('model endpoint returned invalid or excessive pagination')
      if (remaining <= 0) throw new Error(`model endpoint response exceeded ${maxBytes} bytes`)
      seenTokens.add(next); url.searchParams.set('pageToken', next)
    }
  } catch (error) { throw new Error(sanitizeModelDiscoveryError(error, { apiKey, baseUrl: input.baseUrl })) }
  finally { clearTimeout(timer); input.signal?.removeEventListener('abort', onAbort) }
}

/**
 * OpenRouter lists its models to anyone, so a list says nothing about the key. Ask about the key itself; undefined when
 * it is accepted, or when the question could not be answered (the list just did, so the service is up).
 */
export async function publicCatalogKeyError(
  input: { readonly provider: string; readonly baseUrl: string; readonly apiKey: string }, fetchImplementation: FetchImplementation = globalThis.fetch,
): Promise<string | undefined> {
  if (canonical(input.provider) !== 'openrouter') return undefined
  if (!input.apiKey.trim()) return 'OpenRouter needs an API key'
  try {
    const res = await fetchImplementation(`${input.baseUrl.replace(/\/+$/u, '')}/key`, {
      headers: { authorization: `Bearer ${input.apiKey.trim()}` }, redirect: 'error', signal: AbortSignal.timeout(MODEL_DISCOVERY_TIMEOUT_MS),
    })
    return res.status === 401 || res.status === 403 ? 'OpenRouter did not accept this key' : undefined
  } catch { return undefined }
}

/**
 * What a failed model listing means for someone connecting a source, in a sentence they can act on. `noList` is a server
 * that answered but has no list to give, where naming the model by hand still works.
 */
export function sourceProblem(reason: string): { readonly code: 'bad_key' | 'no_list' | 'unreachable' | 'failed'; readonly message: string } {
  const status = Number(/HTTP (\d{3})/.exec(reason)?.[1] ?? 0)
  if (status === 401 || status === 403 || /did not accept this key|needs an API key|API key not valid|dedicated API key/i.test(reason)) {
    return { code: 'bad_key', message: 'That key was not accepted. Check that you copied all of it.' }
  }
  if (status === 404 || status === 405 || status === 501 || /returned no model ids|reported no models|invalid JSON/i.test(reason)) {
    return { code: 'no_list', message: 'This address does not list its models. Type the model name.' }
  }
  if (status >= 500 || status === 429) return { code: 'failed', message: `The service is having trouble right now (error ${status}). Try again in a minute.` }
  if (/timed out|aborted|unable to connect|ECONN|ENOTFOUND|fetch failed|could not be resolved|network|socket/i.test(reason)) {
    return { code: 'unreachable', message: 'Could not reach this service. Check the address and your internet connection.' }
  }
  if (/local_only|XERXES_LOCAL_ONLY/.test(reason)) return { code: 'failed', message: 'Xerxes is locked to this computer by a setting outside the app (XERXES_LOCAL_ONLY), so it cannot connect to a cloud model.' }
  return { code: 'failed', message: `Could not connect: ${reason}` }
}

export function validateModelDiscoveryUrl(baseUrl: string, allowPrivateEndpoint = false): string | undefined {
  let parsed: URL
  try { parsed = new URL(baseUrl) } catch { return 'Invalid model discovery URL' }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return 'Model discovery URL scheme must be http or https'
  if (!parsed.hostname) return 'Model discovery URL must have a host'
  if (parsed.username || parsed.password) return 'Model discovery URL must not contain credentials'
  if (allowPrivateEndpoint) return undefined
  const host = normHost(parsed.hostname)
  if (host === 'localhost' || host.endsWith('.localhost') || host.endsWith('.local') || host === 'metadata.google.internal' || isPrivateAddress(host)) {
    return 'Private or local model discovery URLs are not allowed'
  }
  return undefined
}

export function modelDiscoveryEndpoint(baseUrl: string, provider: string): string {
  const name = canonical(provider)
  const url = new URL(name === 'gemini' ? nativeGeminiBaseUrl(baseUrl) : baseUrl)
  const path = url.pathname.replace(/\/+$/u, '')
  if (!path.toLowerCase().endsWith('/models')) {
    const versioned = (isProviderName(name) && getProviderConfig(name).transport === 'anthropic' && !/\/v\d+(?:beta\d*)?$/iu.test(path))
      || (name === 'mistral' && !/\/v\d+$/iu.test(path))
    url.pathname = `${path}${versioned ? '/v1/models' : '/models'}`
  }
  url.hash = ''
  return url.toString()
}

export const modelsFromResponse = (value: unknown): string[] => modelCatalogFromResponse(value).map(m => m.id)

export function modelCatalogFromResponse(value: unknown, provider = ''): DiscoveredModel[] {
  if (!isRec(value)) return []
  const list = Array.isArray(value.data) ? value.data : Array.isArray(value.models) ? value.models : []
  const models = new Map<string, DiscoveredModel>(), gemini = canonical(provider) === 'gemini'
  for (const item of list) {
    const r = isRec(item) ? item : undefined
    if (gemini && r && Array.isArray(r.supportedGenerationMethods) && !r.supportedGenerationMethods.includes('generateContent')) continue
    const rawId = typeof item === 'string' ? item.trim() : r ? firstStr(r.id, r.name, r.model) : ''
    const id = gemini ? rawId.replace(/^models\//u, '') : rawId
    if (!id) continue
    const prev = models.get(id)
    const contextLimit = (r ? firstPosInt(r.context_length, r.contextLength, r.context_window, r.max_context_length, r.max_model_len, gemini ? r.inputTokenLimit : undefined) : undefined) ?? prev?.contextLimit
    const maxOutputTokens = (r ? firstPosInt(r.max_output_tokens, r.maxOutputTokens, r.max_tokens, gemini ? r.outputTokenLimit : undefined) : undefined) ?? prev?.maxOutputTokens
    const rawName = r ? firstStr(r.display_name, r.displayName) : undefined
    const displayName = rawName && rawName !== id ? rawName : prev?.displayName
    const reasoning = (r ? reportedReasoning(r) : undefined) ?? prev?.reasoning
    const cost = (r ? reportedCost(r) : undefined) ?? prev?.cost
    const imageInput = (r ? reportedImageInput(r) : undefined) ?? prev?.imageInput
    models.set(id, {
      id, ...(contextLimit === undefined ? {} : { contextLimit }), ...(maxOutputTokens === undefined ? {} : { maxOutputTokens }),
      ...(displayName ? { displayName } : {}), ...(reasoning ? { reasoning } : {}), ...(cost ? { cost } : {}),
      ...(r && typeof r.supports_dynamic_tools === 'boolean' ? { dynamicTools: r.supports_dynamic_tools } : {}),
      ...(imageInput === undefined ? {} : { imageInput }),
    })
  }
  return [...models.values()]
}

export function reportedReasoning(model: Record<string, unknown>): LiveReasoning | undefined {
  const t = typeof model.supports_thinking_type === 'string' ? model.supports_thinking_type.trim().toLowerCase() : undefined
  const te = isRec(model.think_efforts) ? model.think_efforts : undefined
  const efforts = te?.support === true && Array.isArray(te.valid_efforts) ? te.valid_efforts.filter((v): v is string => typeof v === 'string' && v.trim() !== '') : []
  const defaultEffort = typeof te?.default_effort === 'string' ? te.default_effort.trim() : undefined
  const params = Array.isArray(model.supported_parameters) ? model.supported_parameters.filter((v): v is string => typeof v === 'string') : undefined
  const supported = t === 'no' ? false : t === 'only' || t === 'both' || efforts.length > 0 ? true
    : typeof model.supports_reasoning === 'boolean' ? model.supports_reasoning
      : params ? params.includes('reasoning') || params.includes('include_reasoning') : undefined
  if (supported === undefined) return undefined
  if (!supported) return { supported: false, canDisable: false, efforts: [] }
  return { supported: true, canDisable: t !== 'only', efforts: [...new Set(efforts)], ...(defaultEffort && efforts.includes(defaultEffort) ? { defaultEffort } : {}) }
}

/** Explicit modality lists win over a bare vision flag. */
export function reportedImageInput(model: Record<string, unknown>): boolean | undefined {
  const architecture = isRec(model.architecture) ? model.architecture : undefined, capabilities = isRec(model.capabilities) ? model.capabilities : undefined
  for (const list of [model.input_modalities, architecture?.input_modalities]) if (Array.isArray(list) && list.length) return list.includes('image')
  return [model.vision, capabilities?.vision].find((v): v is boolean => typeof v === 'boolean')
}

export function reportedCost(model: Record<string, unknown>): LiveCost | undefined {
  if (!isRec(model.pricing)) return undefined
  const cost: Record<string, number> = {}
  for (const [src, dst] of [['prompt', 'input'], ['completion', 'output'], ['input_cache_read', 'cacheRead'], ['input_cache_write', 'cacheWrite']] as const) {
    const raw = model.pricing[src], n = typeof raw === 'string' ? Number(raw) : raw
    if (typeof n === 'number' && Number.isFinite(n) && n >= 0) cost[dst] = n * 1_000_000
  }
  return Object.keys(cost).length ? cost as LiveCost : undefined
}

export function sanitizeModelDiscoveryError(error: unknown, sensitive: { readonly apiKey?: string; readonly baseUrl?: string } = {}): string {
  let msg = error instanceof Error ? error.message : String(error)
  const key = sensitive.apiKey?.trim(), base = sensitive.baseUrl?.trim()
  if (key) msg = msg.replaceAll(key, REDACTED)
  if (base) { try { for (const v of new URL(base).searchParams.values()) if (v) msg = msg.replaceAll(v, REDACTED) } catch { /* Invalid URL. */ } }
  return redactString(msg)
}

function nativeGeminiBaseUrl(value: string): string {
  try {
    const url = new URL(value)
    if (url.hostname !== 'generativelanguage.googleapis.com') return value
    url.pathname = url.pathname.replace(/\/openai(\/models)?\/?$/, '$1')
    return url.toString()
  } catch { return value }
}

function isGoogleHost(baseUrl: string | undefined): boolean {
  try { return Boolean(baseUrl) && new URL(baseUrl!).hostname === 'generativelanguage.googleapis.com' } catch { return false }
}

function modelDiscoveryHeaders(provider: string, apiKey: string): Record<string, string> {
  const h: Record<string, string> = { Accept: 'application/json' }, name = canonical(provider)
  if (name === 'gemini') { if (apiKey) h['x-goog-api-key'] = apiKey; return h }
  if (isProviderName(name) && getProviderConfig(name).transport === 'anthropic') { h['anthropic-version'] = '2023-06-01'; if (apiKey) h['x-api-key'] = apiKey; return h }
  if (isProviderName(name)) Object.assign(h, providerDefaultHeaders(name as ProviderName))
  if (apiKey) h.Authorization = `Bearer ${apiKey}`
  return h
}

async function boundedResponseText(response: Response, maxBytes: number, signal: AbortSignal): Promise<string> {
  const len = Number.parseInt(response.headers.get('content-length') ?? '', 10)
  if (Number.isFinite(len) && len > maxBytes) throw new Error(`model endpoint response exceeded ${maxBytes} bytes`)
  if (!response.body) return ''
  const reader = response.body.getReader(), decoder = new TextDecoder()
  let bytes = 0, text = ''
  try {
    for (;;) {
      const chunk = await abortable(reader.read(), signal)
      if (chunk.done) break
      bytes += chunk.value.byteLength
      if (bytes > maxBytes) { await reader.cancel(); throw new Error(`model endpoint response exceeded ${maxBytes} bytes`) }
      text += decoder.decode(chunk.value, { stream: true })
    }
    return text + decoder.decode()
  } finally { try { await reader.cancel() } catch { /* Preserve primary error. */ } reader.releaseLock() }
}

async function abortable<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  const err = () => signal.reason instanceof Error ? signal.reason : new Error('Model discovery was aborted')
  if (signal.aborted) throw err()
  return new Promise<T>((resolve, reject) => {
    const abort = () => reject(err())
    signal.addEventListener('abort', abort, { once: true })
    promise.then(resolve, reject).finally(() => signal.removeEventListener('abort', abort))
  })
}

async function resolveModelDiscoveryHostname(hostname: string): Promise<readonly string[]> {
  return (await (await import('node:dns/promises')).lookup(hostname, { all: true, verbatim: true })).map(a => a.address)
}

async function validateResolvedHost(baseUrl: string, resolveHost: (h: string) => Promise<readonly string[]>): Promise<void> {
  const host = normHost(new URL(baseUrl).hostname)
  if (isIP(host)) return
  let addrs: readonly string[]
  try { addrs = await resolveHost(host) } catch { throw new Error('Model discovery host could not be resolved') }
  if (!addrs.length) throw new Error('Model discovery host could not be resolved')
  if (addrs.some(a => isPrivateAddress(normHost(a)))) throw new Error('Private or local model discovery URLs are not allowed')
}

function providerOwnsEndpoint(providerBaseUrl: string | undefined, candidateBaseUrl: string): boolean {
  if (!providerBaseUrl) return false
  try {
    const p = new URL(providerBaseUrl), c = new URL(candidateBaseUrl)
    if (p.origin !== c.origin) return false
    const pPath = p.pathname.replace(/\/+$/u, '') || '/', cPath = c.pathname.replace(/\/+$/u, '') || '/'
    return pPath === '/' || cPath === pPath || cPath.startsWith(`${pPath}/`)
  } catch { return false }
}

function isPrivateAddress(hostname: string): boolean {
  if (!isIP(hostname)) return false
  if (hostname === '::' || hostname === '::1') return true
  if (hostname.includes(':')) {
    const norm = hostname.toLowerCase(), mapped = ipv4MappedAddress(norm)
    return mapped ? isPrivateAddress(mapped) : /^(?:fc|fd|fe[89ab])/u.test(norm)
  }
  const [a = -1, b = -1] = hostname.split('.').map(Number)
  return a === 0 || a === 10 || a === 127 || a >= 224 || (a === 100 && b >= 64 && b <= 127)
    || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168)
}

function ipv4MappedAddress(address: string): string | undefined {
  const dotted = /^::ffff:(\d{1,3}(?:\.\d{1,3}){3})$/iu.exec(address)?.[1]
  if (dotted && isIP(dotted) === 4) return dotted
  const hex = /^::ffff:([\da-f]{1,4}):([\da-f]{1,4})$/iu.exec(address)
  if (!hex) return undefined
  const hi = Number.parseInt(hex[1] ?? '', 16), lo = Number.parseInt(hex[2] ?? '', 16)
  return Number.isFinite(hi) && Number.isFinite(lo) ? `${hi >>> 8}.${hi & 0xff}.${lo >>> 8}.${lo & 0xff}` : undefined
}
