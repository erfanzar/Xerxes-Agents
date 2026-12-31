// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { resolvedProfileModelCapabilities, type ProviderProfile } from '../src/bridge/profiles.js'
import { runtimeConnection } from '../src/daemon/runtimeConnection.js'
import { OpenAiCompatibleClient, type CompletionRequest, type LlmDelta } from '../src/llms/client.js'
import { modelCard } from '../src/llms/modelCards.js'
import type { ProviderName } from '../src/llms/providerRegistry.js'
import { DEFAULT_MIN_P, DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P, nativeSamplingDefaults, publishedSamplingProfile } from '../src/llms/samplingDefaults.js'

async function payloadFor(request: Omit<CompletionRequest, 'messages'>, providerName: ProviderName = 'custom') {
  let payload: Record<string, unknown> | undefined
  const client = new OpenAiCompatibleClient({
    providerName, apiKey: 'lm-studio', baseUrl: 'http://127.0.0.1:1234/v1',
    fetchImplementation: async (_i, init) => {
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return new Response(`data: ${JSON.stringify({ choices: [{ delta: { content: 'ok' }, finish_reason: 'stop' }] })}\n\ndata: [DONE]\n\n`, { headers: { 'Content-Type': 'text/event-stream' } })
    },
  })
  const deltas: LlmDelta[] = []
  for await (const d of client.stream({ ...request, messages: [{ role: 'user', content: 'Hello' }] })) deltas.push(d)
  expect(deltas.at(-1)?.finishReason).toBe('stop')
  if (!payload) throw new Error('no request was sent')
  return payload
}

test('Bonsai 2 ids map to the profile Prism publishes for their size', () => {
  for (const id of ['ternary-bonsai-2-27b-mlx', 'ternary-bonsai-2-27b', 'prism-ml/Ternary-Bonsai-2-27B-mlx-2bit', 'OsaurusAI/Bonsai-2-27B-Ternary-JANG', 'mannix/bonsai-2-27b:latest']) {
    expect(publishedSamplingProfile(id)?.thinking).toEqual({ temperature: 1, topP: 0.95, topK: 20, minP: 0, presencePenalty: 0, repetitionPenalty: 1 })
    expect(modelCard(id).maxOutputTokens).toBe(32_768)
  }
  for (const id of ['Ternary-Bonsai-2-2B-mlx-2bit', 'bonsai-2-4b', 'bonsai-9b', 'local/bonsai-9b']) {
    expect(publishedSamplingProfile(id)?.thinking.presencePenalty).toBe(1)
    expect(modelCard(id).maxOutputTokens).toBeUndefined()
  }
  expect(publishedSamplingProfile('bonsai-2-27b')?.instruct).toEqual({ temperature: 0.7, topP: 0.8, topK: 20, minP: 0, presencePenalty: 1.5, repetitionPenalty: 1 })
  for (const id of ['qwen3-27b', 'gpt-4o-mini', 'bonsai-90b', 'bonsai-8b']) expect(publishedSamplingProfile(id)).toBeUndefined()
})

test('native defaults apply to local engines only and step aside for a published profile', () => {
  expect(nativeSamplingDefaults('gpt-4o-mini', { baseUrl: 'http://127.0.0.1:1234/v1' })).toEqual({ temperature: DEFAULT_TEMPERATURE, top_p: DEFAULT_TOP_P, top_k: DEFAULT_TOP_K, min_p: DEFAULT_MIN_P })
  expect(nativeSamplingDefaults(undefined, { provider: 'ollama' })).toEqual({ temperature: DEFAULT_TEMPERATURE, top_p: DEFAULT_TOP_P, top_k: DEFAULT_TOP_K, min_p: DEFAULT_MIN_P })
  expect(nativeSamplingDefaults('gpt-4o-mini')).toEqual({})
  expect(nativeSamplingDefaults('ternary-bonsai-2-27b-mlx')).toEqual({})
})

test("a Bonsai request with nothing configured sends Prism's whole thinking profile to a local engine", async () => {
  for (const provider of ['custom', 'openai', 'lmstudio'] as const) {
    expect(await payloadFor({ model: 'ternary-bonsai-2-27b-mlx' }, provider)).toMatchObject({
      temperature: 1, top_p: 0.95, top_k: 20, min_p: 0, presence_penalty: 0, repetition_penalty: 1, repeat_penalty: 1,
    })
  }
})

test('explicit request values and extra-body fields win over the published profile', async () => {
  expect(await payloadFor({
    model: 'ternary-bonsai-2-27b-mlx', temperature: 0.3, topP: 0.9, topK: 40,
    repetitionPenalty: 1.05, presencePenalty: 0.5, extraBody: { min_p: 0.05 },
  })).toMatchObject({ temperature: 0.3, top_p: 0.9, top_k: 40, min_p: 0.05, presence_penalty: 0.5, repetition_penalty: 1.05, repeat_penalty: 1.05 })
})

test('a Bonsai request that turns thinking off gets the non-thinking profile', async () => {
  expect(await payloadFor({ model: 'ternary-bonsai-2-27b-mlx', extraBody: { chat_template_kwargs: { enable_thinking: false } } }))
    .toMatchObject({ temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty: 1.5 })
})

test('thinking off reaches Bonsai as its chat-template switch, with the non-thinking profile', async () => {
  expect(await payloadFor({ model: 'ternary-bonsai-2-27b', thinking: { effort: 'off' } }))
    .toMatchObject({ chat_template_kwargs: { enable_thinking: false }, temperature: 0.7, top_p: 0.8, presence_penalty: 1.5 })
  expect(await payloadFor({ model: 'ternary-bonsai-2-27b', thinking: { effort: 'high' } })).not.toHaveProperty('chat_template_kwargs')
  expect(await payloadFor({ model: 'ternary-bonsai-2-27b' })).not.toHaveProperty('chat_template_kwargs')
  expect(await payloadFor({ model: 'qwen3-27b', thinking: { effort: 'off' } })).not.toHaveProperty('chat_template_kwargs')
})

test('a local engine gets the whole sampling of any model, and only what was set', async () => {
  expect(await payloadFor({ model: 'qwen3-27b', topK: 64, minP: 0, repetitionPenalty: 1.1 })).toMatchObject({ top_k: 64, min_p: 0, repetition_penalty: 1.1 })
  const bare = await payloadFor({ model: 'qwen3-27b' })
  for (const key of ['top_k', 'min_p', 'repetition_penalty', 'repeat_penalty']) expect(bare).not.toHaveProperty(key)
})

test('a strict local proxy that refuses the extra fields is asked again without them, and remembered', async () => {
  const sent: Record<string, unknown>[] = []
  let status = 400, message = "Unknown parameter: 'top_k'"
  const client = new OpenAiCompatibleClient({
    providerName: 'custom', apiKey: 'k', baseUrl: 'http://127.0.0.1:4999/v1',
    fetchImplementation: async (_i, init) => {
      const body = JSON.parse(String(init?.body)) as Record<string, unknown>; sent.push(body)
      return 'top_k' in body ? Response.json({ error: { message } }, { status }) : Response.json({ choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }] })
    },
  })
  const ask = (model: string) => client.complete({ model, messages: [{ role: 'user', content: 'Hello' }], topK: 64, minP: 0, topP: 0.95 })
  expect((await ask('strict')).content).toBe('ok')
  expect((await ask('strict')).content).toBe('ok')
  expect(sent.map(body => 'top_k' in body)).toEqual([true, false, false])
  expect(sent[1]).toMatchObject({ top_p: 0.95 })
  // Any other refusal is reported once, with its message.
  message = 'context length exceeded'
  await expect(ask('other')).rejects.toThrow('context length exceeded')
  status = 500; message = 'top_k crashed'
  await expect(ask('other')).rejects.toThrow('top_k crashed')
  expect(sent).toHaveLength(5)
})

test('the CLI connection leaves Bonsai sampling unset unless someone set it', () => {
  const cfg = (runtime: Record<string, unknown>) => ({ runtime }) as unknown as Parameters<typeof runtimeConnection>[0]
  const bonsai = runtimeConnection(cfg({ model: 'ternary-bonsai-2-27b-mlx', provider: 'custom' }), undefined)
  expect(bonsai?.temperature).toBeUndefined()
  expect(bonsai?.topK).toBeUndefined()
  expect(runtimeConnection(cfg({ model: 'ternary-bonsai-2-27b-mlx', temperature: 0.8, top_k: 30 }), undefined)).toMatchObject({ temperature: 0.8, topK: 30 })
  expect(runtimeConnection(cfg({ model: 'gpt-4o-mini', base_url: 'http://127.0.0.1:1234/v1' }), undefined)).toMatchObject({ temperature: DEFAULT_TEMPERATURE, topP: DEFAULT_TOP_P, topK: DEFAULT_TOP_K, minP: DEFAULT_MIN_P })
})

test("Bonsai 2 27B gets Prism's output ceiling only when nothing else states one", () => {
  expect(resolvedProfileModelCapabilities(undefined, 'ternary-bonsai-2-27b-mlx')).toMatchObject({ maxOutputTokens: 32_768, outputSource: 'catalog' })
  const profile = {
    name: 'bonsai-local', provider: 'custom', base_url: 'http://127.0.0.1:1234/v1', model: 'ternary-bonsai-2-27b-mlx',
    model_overrides: { 'ternary-bonsai-2-27b-mlx': { max_output_tokens: 16_384 } },
  } as unknown as ProviderProfile
  expect(resolvedProfileModelCapabilities(profile, 'ternary-bonsai-2-27b-mlx')).toMatchObject({ maxOutputTokens: 16_384, outputSource: 'override' })
  expect(resolvedProfileModelCapabilities(undefined, 'bonsai-9b').maxOutputTokens).toBeUndefined()
})
