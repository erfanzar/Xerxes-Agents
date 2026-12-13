// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import type { ClarifyReq } from '../types.js'
import { isProviderPrompt, providerPromptCancelAnswer, providerPromptChoices, providerPromptIsSecret, providerPromptTitle } from './providerPrompt.js'

const prompt: ClarifyReq = {
  allowFreeform: false, choices: ['local (kimi @ localhost)', '+ Add new profile…', 'Cancel'],
  question: 'Provider profiles — pick a profile to switch, or choose an action:', questionId: 'action', requestId: 'provider-request:action', source: 'provider',
}

it('keeps cancellation on Escape instead of presenting it as a profile row', () => {
  expect(providerPromptChoices(prompt)).toEqual(['local (kimi @ localhost)', '+ Add new profile…'])
  expect(providerPromptCancelAnswer(prompt)).toBe('Cancel')
})
it('labels provider stages without exposing the daemon clarify primitive', () => {
  for (const [id, title] of [['action', 'Provider profiles'], ['model', 'Add provider'], ['field', 'Edit provider'], ['confirm', 'Remove provider']] as const) expect(providerPromptTitle(id)).toBe(title)
})
it('distinguishes provider prompts and credential entry', () => {
  expect([isProviderPrompt(prompt), providerPromptIsSecret({ ...prompt, questionId: 'api_key' }), isProviderPrompt({ ...prompt, source: 'agent' })]).toEqual([true, true, false])
})
