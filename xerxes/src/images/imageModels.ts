// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import generated from './imageModels.generated.json' with { type: 'json' }
import type { ImagesContentKind, ImagesModel, ImagesModelCost } from './types.js'

interface GeneratedImageModelRecord {
  readonly api: string; readonly baseUrl: string; readonly cost: ImagesModelCost; readonly id: string
  readonly headers?: Readonly<Record<string, string>>; readonly input: readonly ImagesContentKind[]
  readonly name: string; readonly output: readonly ImagesContentKind[]; readonly provider: string
}
interface GeneratedImageCatalog {
  readonly source: { readonly package: string; readonly version: string; readonly generated_at?: string }
  readonly providers: Readonly<Record<string, readonly GeneratedImageModelRecord[]>>
}

const CATALOG = generated as unknown as GeneratedImageCatalog
export const IMAGE_MODEL_SOURCE = CATALOG.source
export const DEFAULT_IMAGE_MODEL_REFERENCE = 'openrouter/auto'

const REGISTRY = new Map<string, readonly ImagesModel[]>()
const BY_PROVIDER_ID = new Map<string, Map<string, ImagesModel>>()
const BY_ID_FIRST = new Map<string, ImagesModel>()
for (const [provider, rawModels] of Object.entries(CATALOG.providers).sort(([a], [b]) => a.localeCompare(b))) {
  const models: ImagesModel[] = rawModels.map(m => ({
    api: m.api, baseUrl: m.baseUrl, cost: m.cost, id: m.id,
    ...(m.headers ? { headers: m.headers } : {}), input: [...m.input], name: m.name, output: [...m.output], provider: m.provider,
  }))
  REGISTRY.set(provider, models)
  const idMap = new Map<string, ImagesModel>()
  for (const m of models) { idMap.set(m.id, m); if (!BY_ID_FIRST.has(m.id)) BY_ID_FIRST.set(m.id, m) }
  BY_PROVIDER_ID.set(provider, idMap)
}
const SORTED_PROVIDERS = [...REGISTRY.keys()]
const ALL_MODELS: readonly ImagesModel[] = [...REGISTRY.values()].flat()
const normalizeProvider = (p: string): string => p.trim().toLowerCase().replaceAll('_', '-')

export const getImageProviders = (): string[] => [...SORTED_PROVIDERS]
export const getImageModels = (provider?: string): readonly ImagesModel[] =>
  provider === undefined ? ALL_MODELS : (REGISTRY.get(normalizeProvider(provider)) ?? [])
export const getImageModel = (provider: string, modelId: string): ImagesModel | undefined =>
  BY_PROVIDER_ID.get(normalizeProvider(provider))?.get(modelId)

export function resolveImageModel(reference?: string): ImagesModel {
  const requested = reference?.trim()
  if (!requested) {
    const fallback = getImageModel('openrouter', DEFAULT_IMAGE_MODEL_REFERENCE)
    if (!fallback) throw new Error(`default image model '${DEFAULT_IMAGE_MODEL_REFERENCE}' is missing from the generated catalog`)
    return fallback
  }
  const slash = requested.indexOf('/')
  if (slash > 0) {
    const prefix = requested.slice(0, slash).toLowerCase()
    const prefixed = BY_PROVIDER_ID.get(prefix)?.get(requested.slice(slash + 1))
    if (prefixed) return prefixed
  }
  const direct = BY_ID_FIRST.get(requested)
  if (direct) return direct
  throw new Error(`unknown image model '${requested}'; available providers: ${SORTED_PROVIDERS.join(', ')}`)
}
