// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  byMaker, findModel, isChatModel, makerOf, modelKey, modelName, modelRows, prettyModelName, shortlist, sourceName, sourceProfileName, sourcesFor, tidyEndpoint, ALL_SOURCES, CUSTOM, OPENROUTER,
  type SourceModels,
} from '../src/desktop/renderer/modelSources.js'
import { BUILTIN_FEATURED, featuredFromModelsDev } from '../src/llms/featuredModels.js'
import { PROVIDERS } from '../src/llms/providerRegistry.js'

const choice = (id: string, extra: Record<string, string> = {}) => ({ id, provider: 'x', ...extra })
const claude: SourceModels = { name: 'claude-code', label: 'claude-code', provider: 'claude-code', active: false, models: [
  choice('claude-code/default', { label: 'Default (recommended)', resolvedName: 'Opus 5.6', resolvedId: 'claude-opus-5-6[1m]' }), choice('claude-code/opus', { label: 'Opus', resolvedId: 'claude-opus-5-6' }), choice('claude-code/haiku', { label: 'Haiku', resolvedId: 'claude-haiku-5-5' }),
] }
const router: SourceModels = { name: 'openrouter', label: 'openrouter', provider: 'openrouter', active: true, models: [
  choice('anthropic/claude-opus-5.6', { label: 'Anthropic: Claude Opus 5.6' }), choice('openai/gpt-6.3-astra'), choice('openai/text-embedding-4'), ...Array.from({ length: 30 }, (_, i) => choice(`someone/model-${i}`)),
] }

test('one model has one key however each source spells it', () => {
  for (const id of ['claude-opus-5-6', 'anthropic/claude-opus-5.6', 'claude-opus-5-6-20261221', 'claude-opus-5-6[1m]', 'Claude-Opus-5.6']) expect(modelKey(id)).toBe('claude-opus-5-6')
  expect(modelKey('gpt-6.3-astra')).not.toBe(modelKey('gpt-6.2-astra'))
  expect(modelKey('deepseek/deepseek-v4.1-flash:free')).toBe('deepseek-v4-1-flash')
})

test('names on screen are the real model names, never an alias or a raw id', () => {
  expect(modelName('claude-code/default', claude.models[0])).toBe('Claude Opus 5.6')
  expect(modelName('claude-code/default', claude.models[0], BUILTIN_FEATURED)).toBe('Claude Opus 5.6')
  expect(modelName('claude-code/default', { label: 'Default (recommended)' })).toBe('Claude (chosen by your account)')
  expect(modelName('anthropic/claude-opus-5.6', { label: 'Anthropic: Claude Opus 5.6' })).toBe('Claude Opus 5.6')
  expect(['claude-opus-5-6', 'claude-haiku-4-5-20251001', 'gpt-6.3-astra', 'ternary-bonsai-2.5-27b', 'z-ai/glm-5.4', 'deepseek/deepseek-v4-pro', 'gemini-3.8-flash', 'o3', 'qwen4-35b-a3b', 'My Model'].map(prettyModelName))
    .toEqual(['Claude Opus 5.6', 'Claude Haiku 4.5', 'GPT-6.3 Astra', 'Ternary Bonsai 2.5 27B', 'GLM-5.4', 'DeepSeek V4 Pro', 'Gemini 3.8 Flash', 'o3', 'Qwen4 35B A3b', 'My Model'])
})

test('sources are named by how they were connected, not by the program behind them', () => {
  expect(sourceName(claude)).toBe('Claude account')
  expect(sourceName({ name: 'claude-work', label: 'claude-work', provider: 'claude-code' })).toBe('Claude account (work)')
  expect(sourceName({ name: 'openai-codex', label: 'Codex', provider: 'openai-codex' })).toBe('ChatGPT account')
  expect(sourceName({ name: 'anthropic', label: 'anthropic', provider: 'anthropic' })).toBe('Anthropic key')
  expect(sourceName({ name: 'llm.corp.example', label: 'llm.corp.example', provider: 'custom' })).toBe('llm.corp.example')
  const onThisMac = (baseUrl: string, provider = 'custom') => sourceName({ name: 'localhost', label: 'localhost', provider, baseUrl, local: true })
  expect([onThisMac('http://127.0.0.1:11434/v1', 'openai'), onThisMac('http://localhost:1234/v1'), onThisMac('http://localhost:9000/v1')]).toEqual(['Ollama', 'LM Studio', 'Local server at port 9000'])
  for (const option of ALL_SOURCES) expect(`${option.name} ${option.detail}`).not.toMatch(/Claude Code|Codex|harness|provider profile|ACP/i)
})

test('a model lists the sources that serve it, and the ones offered are types Xerxes can connect', () => {
  expect(sourcesFor('anthropic').map(s => s.name)).toEqual(['Claude account', 'Anthropic API key', 'OpenRouter API key', 'Custom endpoint'])
  expect(sourcesFor('openai').map(s => s.id)).toEqual(['chatgpt', 'openai-key', 'openrouter-key', 'custom'])
  expect(sourcesFor('zai')).toEqual([OPENROUTER, CUSTOM])
  for (const option of ALL_SOURCES) if (option.kind === 'key') expect((PROVIDERS as Record<string, { baseUrl?: string }>)[option.provider!]?.baseUrl).toBe(option.baseUrl!)
})

test('the menu has one row per model, with its sources, and leaves out models that cannot chat', () => {
  const rows = modelRows([claude, router], BUILTIN_FEATURED), opus = rows.find(r => r.key === 'claude-opus-5-6')!
  expect(opus).toEqual({ key: 'claude-opus-5-6', name: 'Claude Opus 5.6', maker: 'anthropic', sources: [
    { profile: 'openrouter', name: 'OpenRouter', model: 'anthropic/claude-opus-5.6' }, { profile: 'claude-code', name: 'Claude account', model: 'claude-code/default' },
  ] })
  expect(rows.some(r => r.key.includes('embedding'))).toBe(false)
  const short = shortlist(rows, [claude, router], BUILTIN_FEATURED, 'model-7')
  expect(short.map(r => r.name)).toEqual(['Claude Opus 5.6', 'Claude Haiku 5.5', 'GPT-6.3 Astra', 'Model 7'])
  expect(byMaker(short).map(g => g.name)).toEqual(['Anthropic', 'OpenAI', 'Someone'])
  expect(modelRows([{ ...claude, local: true }])).toEqual([])
  expect(findModel(claude.models, 'claude-haiku-5-5')?.id).toBe('claude-code/haiku')
  expect(isChatModel('gpt-6.3-astra')).toBe(true)
  expect(makerOf('gemini-helium', 'gemini')).toBe('google')
})

test('a new key never overwrites another provider’s profile, and replaces its own', () => {
  const saved = [{ name: 'openai', provider: 'custom', baseUrl: 'https://proxy.example/v1' }, { name: 'openrouter', provider: 'openrouter', baseUrl: OPENROUTER.baseUrl! }]
  expect(sourceProfileName(sourcesFor('openai')[1]!, 'https://api.openai.com/v1', saved)).toBe('openai-2')
  expect(sourceProfileName(OPENROUTER, OPENROUTER.baseUrl!, saved)).toBe('openrouter')
  expect(sourceProfileName(CUSTOM, 'https://llm.corp.example/v1', saved)).toBe('llm.corp.example')
})

test('an address is accepted the way people paste it', () => {
  expect(tidyEndpoint(' llm.corp.example/v1/chat/completions ')).toBe('https://llm.corp.example/v1')
  expect(tidyEndpoint('localhost:8000/v1/')).toBe('http://localhost:8000/v1')
  expect(tidyEndpoint('https://a.example/v1/models')).toBe('https://a.example/v1')
})

test('featured models are the newest of each family, without snapshots, previews or industry builds', () => {
  const m = (id: string, name: string, family: string, release_date: string, extra: object = {}) => [id, { id, name, family, release_date, tool_call: true, modalities: { output: ['text'] }, ...extra }]
  const makers = featuredFromModelsDev({ openai: { models: Object.fromEntries([
    m('gpt-6.3-astra-healthcare', 'GPT-6.3 Astra Healthcare', 'gpt-astra', '2026-12-11'), m('gpt-6.2-astra', 'GPT-6.2 Astra', 'gpt-astra', '2026-11-17'), m('gpt-6.3-astra', 'GPT-6.3 Astra', 'gpt-astra', '2026-12-11'),
    m('gpt-image-3', 'GPT Image 3', 'gpt-image', '2026-12-01', { modalities: { output: ['image'] } }), m('gpt-6-luna', 'GPT-6 Luna', 'gpt-luna', '2026-09-22'), m('gpt-3', 'GPT-3', 'gpt', '2020-06-01'),
  ]) } })
  expect(makers).toEqual([{ id: 'openai', name: 'OpenAI', models: [
    { id: 'gpt-6.3-astra', name: 'GPT-6.3 Astra', family: 'gpt-astra', released: '2026-12-11' }, { id: 'gpt-6-luna', name: 'GPT-6 Luna', family: 'gpt-luna', released: '2026-09-22' },
  ] }])
  expect(featuredFromModelsDev('nonsense')).toEqual([])
})
