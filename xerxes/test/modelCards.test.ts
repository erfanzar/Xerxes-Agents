// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { resolvedProfileModelCapabilities, type ProviderProfile } from '../src/bridge/profiles.js'
import { DEFAULT_CARD, MODEL_CARDS, modelCard } from '../src/llms/modelCards.js'
import { nativeSamplingDefaults, publishedSamplingProfile } from '../src/llms/samplingDefaults.js'
import { BUILTIN_MODELS, parseLocalConfig } from '../src/local/catalog.js'
import { defaultEscalationMode } from '../src/runtime/escalationPolicy.js'
import { automaticPromptProfile, parsePromptProfileConfig } from '../src/runtime/leanPrompt.js'
import { formatModelCardReport, modelCardReport } from '../src/runtime/modelCardReport.js'
import { withTempDir } from './support/tempWorkspace.js'

const seenEverywhere = (model: string) => ({
  card: modelCard(model).id,
  sampling: publishedSamplingProfile(model)?.source,
  output: resolvedProfileModelCapabilities(undefined, model).maxOutputTokens,
  prompt: automaticPromptProfile({ model }),
  escalation: defaultEscalationMode({ runtime: {}, env: {}, model, local: () => false }),
  nativeDefaults: nativeSamplingDefaults(model),
})

test('each Bonsai id resolves to one card, and every consumer reads that card', () => {
  for (const [model, id] of [
    ['ternary-bonsai-2-27b-mlx', 'ternary-bonsai-2-27b'], ['prism-ml/Ternary-Bonsai-2-27B-mlx-2bit', 'ternary-bonsai-2-27b'],
    ['OsaurusAI/Bonsai-2-27B-Ternary-JANG', 'ternary-bonsai-2-27b'], ['mannix/bonsai-2-27b:latest', 'ternary-bonsai-2-27b'],
    ['bonsai-9b', 'bonsai-9b'], ['local/bonsai-9b', 'bonsai-9b'], ['prism-ml/Bonsai-2-9B-gguf', 'bonsai-9b'],
    ['bonsai-2-4b', 'bonsai-2-4b'], ['Ternary-Bonsai-2-2B-mlx-2bit', 'bonsai-2-2b'],
    ['bonsai-8b', 'bonsai'], ['ternary-bonsai-27b-mlx', 'bonsai'],
  ] as const) {
    const card = modelCard(model)
    expect(card.id).toBe(id)
    expect(seenEverywhere(model)).toEqual({
      card: id, sampling: card.sampling?.source, output: card.maxOutputTokens, prompt: 'lean', escalation: 'on',
      nativeDefaults: {},
    })
  }
})

test('model cards display local-model labels while keeping model and download identities', () => {
  expect(MODEL_CARDS.map(c => c.label)).toEqual([
    'Ternary local-model 2.5 27B', 'Ternary local-model 2 27B', 'local-model 2 9B', 'local-model 2 4B', 'local-model 2 2B', 'local-model (no published card)',
  ])
  const card = modelCard('prism-ml/Ternary-Bonsai-2-27B-mlx-2bit')
  expect(card.id).toBe('ternary-bonsai-2-27b')
  expect(card.llamaServer?.fileName).toBe('Ternary-Bonsai-2-27B-Q2_0.gguf')
  expect(card.mlx?.repo).toBe('prism-ml/Ternary-Bonsai-2-27B-mlx-2bit')
  expect(formatModelCardReport(modelCardReport({ model: card.id, runtime: {}, env: {} })))
    .toStartWith('Model card for `ternary-bonsai-2-27b`: Ternary local-model 2 27B')
})

test('a model without a card is unchanged: no sampling, no output cap, the window decides the prompt', () => {
  for (const model of ['qwen3-27b', 'gpt-4o-mini', 'claude-sonnet-5-5', 'llama-3.1-8b']) {
    expect(modelCard(model)).toBe(DEFAULT_CARD)
    expect(seenEverywhere(model)).toEqual({
      card: 'default', sampling: undefined, output: undefined, prompt: 'full', escalation: 'off', nativeDefaults: {},
    })
    expect(automaticPromptProfile({ model, contextLimit: 16_384 })).toBe('lean')
  }
  expect(modelCard(undefined)).toBe(DEFAULT_CARD)
  expect(modelCard('')).toBe(DEFAULT_CARD)
})

test('the most specific card wins: the 27B is never read as the 2B or the family', () => {
  expect(modelCard('bonsai-2-27b').id).toBe('ternary-bonsai-2-27b')
  // 2.5 and 2 are separate cards: neither id is read as the other.
  for (const id of ['Ternary-Bonsai-2.5-27B-Q2_0.gguf', 'ternary-bonsai-2.5-27b', 'bonsai-2-5-27b']) expect(modelCard(id).id).toBe('ternary-bonsai-2.5-27b')
  for (const id of ['Ternary-Bonsai-2-27B-Q2_0.gguf', 'ternary-bonsai-2-27b']) expect(modelCard(id).id).toBe('ternary-bonsai-2-27b')
  expect(modelCard('bonsai-2-2b').id).toBe('bonsai-2-2b')
  expect(MODEL_CARDS.filter(c => c.match?.test('bonsai-anything')).map(c => c.id)).toEqual(['bonsai'])
})

test('the local catalog is built from the cards that have a llama-server build', () => {
  expect(BUILTIN_MODELS.map(e => e.id)).toEqual(['bonsai-9b', 'ternary-bonsai-2.5-27b', 'ternary-bonsai-2-27b'])
  const card = modelCard('ternary-bonsai-2-27b')
  expect(BUILTIN_MODELS.find(e => e.id === 'ternary-bonsai-2-27b')).toMatchObject({
    label: card.label, fileName: card.llamaServer?.fileName, minMemoryBytes: card.llamaServer?.minMemoryBytes,
    ctxSize: card.llamaServer?.ctxSize, nativeContext: card.nativeContext, lmstudio: card.lmstudio,
  })
  expect(() => parseLocalConfig({ local: { models: { 'bonsai-2-4b': { url: 'https://example.com/a.gguf', sha256: 'a'.repeat(64) } } } }, {}))
    .toThrow(/unknown model id \(known: bonsai-9b, ternary-bonsai-2\.5-27b, ternary-bonsai-2-27b\)/)
})

const bonsaiProfile = (max_output_tokens: number) => ({
  name: 'bonsai-local', provider: 'custom', base_url: 'http://127.0.0.1:1234/v1',
  model: 'ternary-bonsai-2-27b-mlx', model_overrides: { 'ternary-bonsai-2-27b-mlx': { max_output_tokens } },
}) as unknown as ProviderProfile

test('settings still win over the card', () => {
  expect(resolvedProfileModelCapabilities(bonsaiProfile(8_192), 'ternary-bonsai-2-27b-mlx').maxOutputTokens).toBe(8_192)
  expect(parsePromptProfileConfig({ prompt_profile: 'full' }, {}, undefined, { model: 'ternary-bonsai-2-27b-mlx' })).toBe('full')
  expect(defaultEscalationMode({ runtime: {}, env: {}, model: 'gpt-4o-mini', local: () => true })).toBe('on')
})

test('the card report names what set each value', () => {
  const report = modelCardReport({
    model: 'ternary-bonsai-2-27b-mlx', runtime: {}, env: { XERXES_PROMPT_PROFILE: 'full', XERXES_ESCALATION: 'off' },
    profile: bonsaiProfile(16_384), loadedWindow: 42_752,
  })
  const byName = Object.fromEntries(report.settings.map(s => [s.name, s]))
  expect(byName['Sampling']).toMatchObject({ effective: 'card', from: "Prism's model card" })
  expect(byName['Output limit']).toMatchObject({ card: '32,768 tokens', effective: '16,384 tokens', from: "profile's max_output_tokens" })
  expect(byName['Context window']).toMatchObject({ card: 'reads 262,144 tokens', effective: '42,752 tokens', from: 'loaded by the engine' })
  expect(byName['Prompt and tools']).toMatchObject({ card: 'lean', effective: 'full', from: 'XERXES_PROMPT_PROFILE' })
  expect(byName['Result checks and escalation']).toMatchObject({ card: 'on', effective: 'off', from: 'XERXES_ESCALATION' })
  for (const s of [
    'LM Studio ternary-bonsai-2-27b-mlx (needs 16 GiB)',
    'llama-server Ternary-Bonsai-2-27B-Q2_0.gguf (needs 20 GiB and llama.cpp b11555+',
    'mlx_lm.server prism-ml/Ternary-Bonsai-2-27B-mlx-2bit (needs 16 GiB and mlx-lm 0.32.2+)',
  ]) expect(byName['Local builds']?.card).toContain(s)
})

test('a model without a card reports Xerxes defaults, not the values the daemon materialized', () => {
  // Xerxes materializes 0.6 / top_k 64 only for a local engine, so the route is local here.
  const report = modelCardReport({ model: 'gpt-4o-mini', runtime: { provider: 'custom', base_url: 'http://127.0.0.1:1234/v1' }, env: {}, samplingSet: { temperature: 0.6, top_k: 64 } })
  expect(formatModelCardReport(report)).toStartWith("No model card for `gpt-4o-mini`: Xerxes's general defaults apply.")
  expect(report.settings.find(s => s.name === 'Sampling')).toMatchObject({ card: '—', effective: 'temperature 0.6, top_k 64', from: 'Xerxes default' })
  expect(report.settings.some(s => s.name === 'Local builds')).toBe(false)
})

test('xerxes local-model and its legacy bonsai alias print the card without a daemon', () =>
  withTempDir(async home => {
    const env = { PATH: process.env.PATH ?? '', HOME: home, XERXES_HOME: home, NO_COLOR: '1', XERXES_CLAUDE_CODE_AUTOUPDATE: '0', XERXES_AUTO_INSTALL_CLAUDE_CODE: '0' }
    const runCli = async (args: string[]) => {
      const p = Bun.spawn([process.execPath, join(import.meta.dir, '../src/cli.ts'), ...args], { env, stdout: 'pipe', stderr: 'pipe' })
      const [stdout, stderr, code] = await Promise.all([new Response(p.stdout).text(), new Response(p.stderr).text(), p.exited])
      return { stdout, stderr, code }
    }
    for (const cmd of ['local-model', 'bonsai']) {
      const help = await runCli([cmd, '--help'])
      expect(help.code).toBe(0)
      expect(help.stderr).toContain('Usage: xerxes local-model [model]')
      const card = await runCli([cmd, 'bonsai-2-4b'])
      expect(card.code).toBe(0)
      expect(card.stdout).toContain('Model card for `bonsai-2-4b`: local-model 2 4B (`bonsai-2-4b`)')
      expect(card.stdout).toContain('| Sampling | temperature 1, top_p 0.95, top_k 20, min_p 0, presence_penalty 1')
      expect(card.stdout).toContain('use /local-model there.')
      const usage = await runCli([cmd, 'a', 'b'])
      expect(usage.code).toBe(2)
      expect(usage.stderr).toContain('Usage: xerxes local-model [model]')
    }
  }, 'xerxes-local-model-cli-'), 30_000)
