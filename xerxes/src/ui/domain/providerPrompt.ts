// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { ClarifyReq } from '../types.js'

const CANCEL = 'cancel'
const TITLES: Readonly<Record<string, string>> = {
  action: 'Provider profiles', field: 'Edit provider', profile: 'Edit provider', value: 'Edit provider', confirm: 'Remove provider'
}

export type ProviderPrompt = ClarifyReq & { source: 'provider' }

export const providerPromptCancelAnswer = (prompt: ClarifyReq): string =>
  prompt.choices?.find(c => c.trim().toLowerCase() === CANCEL) ?? ''
export const providerPromptChoices = (prompt: ClarifyReq): string[] =>
  (prompt.choices ?? []).filter(c => c.trim().toLowerCase() !== CANCEL)
export const providerPromptTitle = (questionId?: string): string => (questionId ? TITLES[questionId] : undefined) ?? 'Add provider'
export const isProviderPrompt = (prompt: ClarifyReq | null): prompt is ProviderPrompt => prompt?.source === 'provider'
export const providerPromptIsSecret = (prompt: ClarifyReq): boolean => prompt.questionId === 'api_key'
