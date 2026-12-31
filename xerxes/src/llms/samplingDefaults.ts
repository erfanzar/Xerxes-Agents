// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { modelCard, type PublishedSampling } from './modelCards.js'
import { isLoopbackBaseUrl, resolveProvider } from './providerRegistry.js'

/**
 * Chosen for speculative decoding (MTP, DFlash and other drafters). Engines keep a drafted token only when it matches
 * the token the model then picks, so picks close to the top choice keep the most drafts. Not temperature 0: thinking
 * models can fall into endless repetition there, and a retry would give the same answer again.
 */
export const DEFAULT_TEMPERATURE = 0.2
export const DEFAULT_TOP_P = 0.9
/** At most 32: Inferrax samples on the GPU up to there and scans the whole vocabulary on the CPU above it. */
export const DEFAULT_TOP_K = 20
/** 0 is off. It is still sent, because llama.cpp turns min_p on when a request leaves it out. */
export const DEFAULT_MIN_P = 0

export interface SamplingValues {
  readonly temperature: number; readonly topP: number; readonly topK: number
  readonly minP: number; readonly presencePenalty: number; readonly repetitionPenalty: number
}
export type SamplingMode = 'thinking' | 'instruct'

export const publishedSamplingProfile = (model: string): PublishedSampling | undefined => modelCard(model).sampling
export const publishedSampling = (model: string, mode: SamplingMode): SamplingValues | undefined => publishedSamplingProfile(model)?.[mode]
export const formatSamplingValues = (v: SamplingValues): string =>
  `temperature ${v.temperature}, top_p ${v.topP}, top_k ${v.topK}, min_p ${v.minP}, presence_penalty ${v.presencePenalty}, repetition_penalty ${v.repetitionPenalty}`

/** Where a request goes; used only to tell a local open-weight engine from a hosted API. */
export interface SamplingRoute { readonly provider?: string | undefined; readonly baseUrl?: string | undefined }

const LOCAL_PROVIDERS: ReadonlySet<string> = new Set(['ollama', 'lmstudio'])

/** Loopback, RFC 1918, link-local, or IPv6 unique-local host: an engine on this machine or its network. */
export function isLocalSamplingEndpoint(baseUrl: string | undefined): boolean {
  if (!baseUrl?.trim()) return false
  if (isLoopbackBaseUrl(baseUrl)) return true
  let host: string
  try { host = new URL(baseUrl.trim()).hostname.toLowerCase().replace(/^\[|\]$/g, '') } catch { return false }
  const v4 = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host)
  if (v4) {
    const [a, b] = [Number(v4[1]), Number(v4[2])]
    return a === 10 || (a === 192 && b === 168) || (a === 172 && b >= 16 && b <= 31) || (a === 169 && b === 254)
      || (a === 100 && b >= 64 && b <= 127) // CGNAT / Tailscale 100.64.0.0/10
  }
  // mDNS LAN hostnames (gpu-box.local) are on the local network by definition.
  if (host.endsWith('.local')) return true
  return /^f[cd][0-9a-f]{2}:/.test(host) || /^fe[89ab][0-9a-f]:/.test(host)
}

/** True when the route reaches a local engine (Ollama, LM Studio, or a loopback/private OpenAI-compatible URL). */
export function isLocalSamplingRoute(model: string | undefined, route: SamplingRoute): boolean {
  if (isLocalSamplingEndpoint(route.baseUrl)) return true
  try {
    return LOCAL_PROVIDERS.has(resolveProvider(model ?? '', {
      ...(route.provider ? { provider: route.provider } : {}), ...(route.baseUrl ? { base_url: route.baseUrl } : {}),
    }))
  } catch { return false }
}

/**
 * Sampling Xerxes fills in when neither the user nor the profile set a value. A published model-card profile
 * applies on its own path, so nothing is filled here. Local open-weight engines get the values above. Hosted APIs
 * get nothing, so the vendor's tuned default applies.
 */
export const nativeSamplingDefaults = (model: string | undefined, route: SamplingRoute = {}): NativeSampling =>
  (model !== undefined && publishedSamplingProfile(model)) || !isLocalSamplingRoute(model, route)
    ? {}
    : { temperature: DEFAULT_TEMPERATURE, top_p: DEFAULT_TOP_P, top_k: DEFAULT_TOP_K, min_p: DEFAULT_MIN_P }

export type NativeSampling = { readonly temperature?: number; readonly top_p?: number; readonly top_k?: number; readonly min_p?: number }
export const ROUTE_SAMPLING_KEYS = ['temperature', 'top_p', 'top_k', 'min_p'] as const
export interface RequestSampling { readonly temperature?: number; readonly topP?: number; readonly topK?: number; readonly minP?: number }

/** What a request on this route samples with: the first source that sets a key wins, then Xerxes's own default. */
export function routeSampling(model: string | undefined, route: SamplingRoute, ...sources: readonly Readonly<Record<string, unknown>>[]): NativeSampling {
  const defaults = nativeSamplingDefaults(model, route)
  return Object.fromEntries(ROUTE_SAMPLING_KEYS.flatMap(key => {
    const value = sources.map(source => source[key]).find((v): v is number => typeof v === 'number' && Number.isFinite(v)) ?? defaults[key]
    return value === undefined ? [] : [[key, value]]
  }))
}

export const requestSampling = (s: NativeSampling): RequestSampling => samplingParams({
  ...(s.temperature === undefined ? {} : { temperature: s.temperature }), ...(s.top_p === undefined ? {} : { topP: s.top_p }),
  ...(s.top_k === undefined ? {} : { topK: s.top_k }), ...(s.min_p === undefined ? {} : { minP: s.min_p }),
})

export function samplingParams(s: RequestSampling): RequestSampling {
  return {
    ...(s.temperature === undefined ? {} : { temperature: s.temperature }), ...(s.topP === undefined ? {} : { topP: s.topP }),
    ...(s.topK === undefined ? {} : { topK: s.topK }), ...(s.minP === undefined ? {} : { minP: s.minP }),
  }
}
