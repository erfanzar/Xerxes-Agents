// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { modelCard, type PublishedSampling } from './modelCards.js'

export const DEFAULT_TEMPERATURE = 0.6
export const DEFAULT_TOP_K = 64

export interface SamplingValues {
  readonly temperature: number; readonly topP: number; readonly topK: number
  readonly minP: number; readonly presencePenalty: number; readonly repetitionPenalty: number
}
export type SamplingMode = 'thinking' | 'instruct'

export const publishedSamplingProfile = (model: string): PublishedSampling | undefined => modelCard(model).sampling
export const publishedSampling = (model: string, mode: SamplingMode): SamplingValues | undefined => publishedSamplingProfile(model)?.[mode]
export const formatSamplingValues = (v: SamplingValues): string =>
  `temperature ${v.temperature}, top_p ${v.topP}, top_k ${v.topK}, min_p ${v.minP}, presence_penalty ${v.presencePenalty}, repetition_penalty ${v.repetitionPenalty}`
export const nativeSamplingDefaults = (model: string | undefined): { readonly temperature?: number; readonly top_k?: number } =>
  model !== undefined && publishedSamplingProfile(model) ? {} : { temperature: DEFAULT_TEMPERATURE, top_k: DEFAULT_TOP_K }
