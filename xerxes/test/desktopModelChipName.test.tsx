// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { resolvedModelName } from '../src/desktop/renderer/store.js'
import { compactModelTriggerName, modelChipName } from '../src/desktop/renderer/T3ModelPicker.js'

const claudeDefault = {
  id: 'claude-code/default',
  display_name: 'Default (recommended)',
  description: 'Opus 5.5 · Best for everyday, complex tasks',
  resolved_model: 'claude-opus-5-5',
}

test('an alias is named by the model it resolves to, in the provider\'s own words', () => {
  expect(resolvedModelName(claudeDefault)).toBe('Opus 5.5')
  expect(resolvedModelName({ ...claudeDefault, id: 'claude-code/claude-fable-5-2[1m]', description: 'Fable 5.2 · Most capable for your hardest tasks', resolved_model: 'claude-fable-5-2' })).toBe('Fable 5.2')
  // Without a resolved model, or without a name before the dot, there is nothing to name it by.
  expect(resolvedModelName({ ...claudeDefault, resolved_model: undefined })).toBe('')
  expect(resolvedModelName({ id: 'openrouter/x', description: 'A fast general model for everyday chat and code.', resolved_model: 'x' })).toBe('')
  expect(resolvedModelName(undefined)).toBe('')
})

test('the composer names the model, never a bare alias', () => {
  const models = [{ id: 'claude-code/default', provider: 'Claude Code', label: 'Default (recommended)', hint: claudeDefault.description, resolvedName: 'Opus 5.5' }]
  expect(modelChipName('claude-code/default', models)).toBe('Opus 5.5')
  // Before the catalog arrives, the provider rather than "default".
  expect(modelChipName('claude-code/default', [])).toBe('Claude Code')
  // Otherwise the provider's label, else the id without its prefix.
  expect(modelChipName('openrouter/deepseek/deepseek-v4.1-flash', [{ id: 'openrouter/deepseek/deepseek-v4.1-flash', provider: 'OpenRouter', label: 'DeepSeek V4.1 Flash' }])).toBe('DeepSeek V4.1 Flash')
  expect(modelChipName('ternary-bonsai-2.5-27b', [])).toBe('ternary-bonsai-2.5-27b')
  expect(modelChipName('', [])).toBe('Choose model')
})

test('the compact trigger keeps "Claude Code" whole while shortening model families', () => {
  expect(compactModelTriggerName('Claude Code')).toBe('Claude Code')
  expect(compactModelTriggerName('Claude Sonnet 4.6')).toBe('Sonnet 4.6')
  expect(compactModelTriggerName('Opus 5.5')).toBe('Opus 5.5')
})
