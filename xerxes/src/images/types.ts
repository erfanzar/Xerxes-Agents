// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type KnownImagesApi = 'openrouter-images'
export type ImagesApi = KnownImagesApi | (string & {})
export type ImagesContentKind = 'text' | 'image'
export type ImagesContent =
  | { readonly type: 'text'; readonly text: string }
  | { readonly type: 'image'; readonly data: string; readonly mimeType: string }

export interface ImagesContext { readonly input: readonly ImagesContent[] }
export interface ImagesModelCost { readonly cacheRead: number; readonly cacheWrite: number; readonly input: number; readonly output: number }
export interface ImagesModel {
  readonly api: ImagesApi; readonly id: string; readonly input: readonly ImagesContentKind[]
  readonly headers?: Readonly<Record<string, string>>; readonly name: string; readonly provider: string
  readonly baseUrl: string; readonly output: readonly ImagesContentKind[]; readonly cost: ImagesModelCost
}
export interface ImagesUsageCost { readonly cacheRead: number; readonly cacheWrite: number; readonly input: number; readonly output: number; readonly total: number }
export interface ImagesUsage { readonly cacheRead: number; readonly cacheWrite: number; readonly cost: ImagesUsageCost; readonly input: number; readonly output: number; readonly totalTokens: number }
export type ImagesStopReason = 'aborted' | 'error' | 'stop'

export interface AssistantImages {
  readonly api: ImagesApi; readonly errorMessage?: string; readonly model: string; readonly output: readonly ImagesContent[]
  readonly provider: string; readonly responseId?: string; readonly stopReason: ImagesStopReason
  readonly timestamp: number; readonly usage?: ImagesUsage
}

export interface ImagesOptions {
  readonly apiKey?: string; readonly headers?: Readonly<Record<string, string>>
  readonly fetch?: (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
  readonly timeoutMs?: number; readonly maxRetries?: number; readonly maxRetryDelayMs?: number
  readonly sleep?: (ms: number) => Promise<void>; readonly signal?: AbortSignal
}

export interface ImagesApiProvider {
  readonly api: ImagesApi
  readonly generateImages: (model: ImagesModel, context: ImagesContext, options?: ImagesOptions) => Promise<AssistantImages>
}

export function imagesError(model: ImagesModel, message: string, options?: ImagesOptions, timestamp = Date.now()): AssistantImages {
  return {
    api: model.api, ...(message ? { errorMessage: message } : {}), model: model.id,
    output: [], provider: model.provider, stopReason: options?.signal?.aborted ? 'aborted' : 'error', timestamp,
  }
}
