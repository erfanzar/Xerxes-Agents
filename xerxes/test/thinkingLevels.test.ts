// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { AnthropicMessagesClient } from '../src/llms/anthropic.js'
import { OpenAiCompatibleClient, type CompletionRequest, type LlmDelta } from '../src/llms/client.js'
import { clearReportedCapabilities, reportModelCapability } from '../src/llms/modelsDev.js'
import type { ProviderName } from '../src/llms/providerRegistry.js'
import { detectThinkingDirective, resolveTurnThinking, ULTRA_THINKING_DIRECTIVE } from '../src/runtime/thinkingLevels.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import { clearModelsDev } from './fixtures/modelsDev.js'

const HI = [{ role: 'user' as const, content: 'hi' }]
const ANTHROPIC_OK =
  'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n' +
  'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n' +
  'event: message_stop\ndata: {"type":"message_stop"}\n\n'
const OPENAI_OK = 'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'

async function captureAnthropic(request: Partial<CompletionRequest> & Pick<CompletionRequest, 'model' | 'messages'>, providerName?: string) {
  let body: Record<string, unknown> = {}
  const client = new AnthropicMessagesClient({
    apiKey: 'test-key',
    ...(providerName === undefined ? {} : { providerName }),
    fetchImplementation: async (_u, init) => {
      body = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>
      return new Response(ANTHROPIC_OK, { headers: { 'Content-Type': 'text/event-stream' } })
    },
  })
  for await (const _ of client.stream(request)) void _
  return body
}

async function captureOpenAi(baseUrl: string, providerName: ProviderName, request: CompletionRequest) {
  let body: Record<string, unknown> = {}
  const client = new OpenAiCompatibleClient({
    apiKey: 'test-key', baseUrl, providerName,
    fetchImplementation: async (_u, init) => {
      body = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>
      return new Response(OPENAI_OK, { headers: { 'Content-Type': 'text/event-stream' } })
    },
  })
  for await (const _ of client.stream(request)) void _
  return body
}

test('thinking keywords resolve the Claude ladder with longest phrase first', () => {
  expect(detectThinkingDirective('please think about this')).toBeUndefined()
  expect(detectThinkingDirective('think hard before editing')?.budgetTokens).toBe(10_000)
  expect(detectThinkingDirective('megathink the rollout')?.level).toBe('think_hard')
  expect(detectThinkingDirective('think harder about the proof')?.budgetTokens).toBe(20_000)
  expect(detectThinkingDirective('ULTRATHINK this architecture')?.budgetTokens).toBe(32_000)
  expect(detectThinkingDirective('think harder, not just think')?.level).toBe('think_harder')
  expect(detectThinkingDirective('ultrathink and think hard')?.level).toBe('ultrathink')
})

test('keyword detection is whole-word and case-insensitive', () => {
  expect(detectThinkingDirective('rethinking the plan')).toBeUndefined()
  expect(detectThinkingDirective('thinking is hard')).toBeUndefined()
  expect(detectThinkingDirective('a thinker thinks')).toBeUndefined()
  expect(detectThinkingDirective('Think Hard about it')?.level).toBe('think_hard')
  expect(detectThinkingDirective('')).toBeUndefined()
})

test('turn thinking precedence: ultra mode, then keyword, then session defaults, then off', () => {
  expect(resolveTurnThinking({ prompt: 'plain prompt', ultraMode: true })).toEqual(ULTRA_THINKING_DIRECTIVE)
  expect(resolveTurnThinking({ prompt: 'ultrathink this', ultraMode: false })?.level).toBe('ultrathink')
  expect(resolveTurnThinking({ defaults: { budgetTokens: 24_576, effort: 'high' }, prompt: 'plain prompt', ultraMode: false }))
    .toEqual({ budgetTokens: 24_576, effort: 'high', level: 'think_hard', matchedKeyword: 'session default' })
  expect(resolveTurnThinking({ defaults: { enabled: true }, prompt: 'plain', ultraMode: false })?.budgetTokens).toBe(10_000)
  expect(resolveTurnThinking({ defaults: { enabled: false, budgetTokens: 9_999 }, prompt: 'plain', ultraMode: false })).toBeUndefined()
  expect(resolveTurnThinking({ prompt: 'plain prompt', ultraMode: false })).toBeUndefined()
  expect(resolveTurnThinking({ defaults: { enabled: false }, prompt: 'think harder please', ultraMode: false })?.level).toBe('think_harder')
})

test('session default effort: low is preserved and off-values disable thinking', () => {
  expect(resolveTurnThinking({ defaults: { effort: 'low' }, prompt: 'plain', ultraMode: false })?.effort).toBe('low')
  expect(resolveTurnThinking({ defaults: { budgetTokens: 8_000, effort: 'low' }, prompt: 'plain', ultraMode: false })?.effort).toBe('low')
  expect(resolveTurnThinking({ defaults: { budgetTokens: 8_000, enabled: true, effort: 'off' }, prompt: 'plain', ultraMode: false })).toBeUndefined()
  expect(resolveTurnThinking({ defaults: { effort: 'none' }, prompt: 'plain', ultraMode: false })).toBeUndefined()
})

test('runTurn threads the thinking directive into the provider request', async () => {
  const requests: CompletionRequest[] = []
  const events: StreamEvent[] = []
  for await (const event of runTurn(
    { model: 'glm-5.2', permissionMode: 'accept-all', state: createAgentState(), thinking: { budgetTokens: 32_000, effort: 'high' }, userMessage: 'ultrathink this task' },
    { llm: { async *stream(r): AsyncGenerator<LlmDelta> { requests.push(r); yield { content: 'done' } } } },
  )) events.push(event)

  expect(requests).toHaveLength(1)
  expect(requests[0]?.thinking).toEqual({ budgetTokens: 32_000, effort: 'high' })
  expect(events.at(-1)).toMatchObject({ type: 'turn_done' })
})

test('OpenAI-compatible payload maps neutral thinking to reasoning fields', async () => {
  clearModelsDev()
  clearReportedCapabilities()
  const body = await captureOpenAi('https://provider.test/v1', 'zhipu', { model: 'glm-5.2', messages: HI, thinking: { budgetTokens: 24_576, effort: 'high' } })
  expect(body['reasoning_effort']).toBe('high')
  expect(body['thinking_budget']).toBe(24_576)
})

test('Anthropic payload maps neutral thinking to an enabled budget block', async () => {
  const body = await captureAnthropic({ model: 'claude-sonnet-4-5', messages: HI, thinking: { budgetTokens: 20_000, effort: 'high' } })
  expect(body['thinking']).toEqual({ type: 'enabled', budget_tokens: 20_000 })
})

test('Anthropic thinking raises max_tokens past the budget and withholds incompatible sampling', async () => {
  const escalated = await captureAnthropic({ model: 'claude-sonnet-4-5', messages: HI, temperature: 0.6, thinking: { budgetTokens: 32_000, effort: 'high' }, topP: 0.9 })
  expect(escalated['max_tokens']).toBe(32_000 + 4_096)
  expect(escalated['temperature']).toBeUndefined()
  expect(escalated['top_p']).toBeUndefined()
  expect(escalated['thinking']).toEqual({ type: 'enabled', budget_tokens: 32_000 })

  const explicit = await captureAnthropic({ model: 'claude-sonnet-4-5', maxTokens: 64_000, messages: HI, temperature: 1, thinking: { budgetTokens: 4_000, effort: 'medium' } })
  expect(explicit['max_tokens']).toBe(64_000)
  expect(explicit['temperature']).toBe(1)

  const plain = await captureAnthropic({ model: 'claude-sonnet-4-5', messages: HI, temperature: 0.6, topP: 0.9 })
  expect(plain['max_tokens']).toBe(32768)
  expect(plain['temperature']).toBe(0.6)
  expect(plain['top_p']).toBe(0.9)
  expect(plain['thinking']).toEqual({ type: 'disabled' })
})

test('Anthropic adaptive models take thinking: adaptive plus output_config effort (pi parity)', async () => {
  reportModelCapability('anthropic', 'claude-sonnet-4-6', { reasoning: { supported: true, canDisable: false, efforts: ['low', 'medium', 'high', 'max'] } })
  reportModelCapability('kimi-code', 'k3-256k', { reasoning: { supported: true, canDisable: false, efforts: ['low', 'high', 'max'] } })
  try {
    const adaptive = await captureAnthropic({ model: 'claude-sonnet-4-6', messages: HI, thinking: { budgetTokens: 20_000, effort: 'high' } })
    expect(adaptive['thinking']).toEqual({ type: 'adaptive', display: 'summarized' })
    expect(adaptive['output_config']).toEqual({ effort: 'high' })
    expect(adaptive['max_tokens']).toBe(32768)

    const kimiOff = await captureAnthropic({ model: 'k3-256k', messages: HI, thinking: { effort: 'off' } }, 'kimi-code')
    expect(kimiOff['thinking']).toBeUndefined()
    const kimiOn = await captureAnthropic({ model: 'k3-256k', messages: HI, thinking: { effort: 'max' } }, 'kimi-code')
    expect(kimiOn['thinking']).toEqual({ type: 'adaptive', display: 'summarized' })
    expect(kimiOn['output_config']).toEqual({ effort: 'max' })
  } finally { clearReportedCapabilities() }
})

test('OpenRouter sends an off effort only when the model reports one (a route taking low/high/max rejected none)', async () => {
  const send = (model: string, thinking?: CompletionRequest['thinking']) =>
    captureOpenAi('https://openrouter.test/api/v1', 'openrouter', { model, messages: HI, ...(thinking ? { thinking } : {}) })
  clearReportedCapabilities()
  try {
    expect(await send('xpl/glm-5.3-flash-abliterated')).not.toHaveProperty('reasoning')
    expect(await send('xpl/glm-5.3-flash-abliterated', { effort: 'off' })).not.toHaveProperty('reasoning')
    reportModelCapability('openrouter', 'vendor/reasoner', { reasoning: { supported: true, canDisable: true, efforts: ['none', 'low', 'high'], offEffort: 'none' } })
    expect((await send('vendor/reasoner', { effort: 'off' })).reasoning).toEqual({ effort: 'none' })
    expect((await send('vendor/reasoner', { effort: 'high' })).reasoning).toEqual({ effort: 'high' })
    reportModelCapability('openrouter', 'vendor/levels', { reasoning: { supported: true, canDisable: true, efforts: ['low', 'high', 'max'] } })
    expect(await send('vendor/levels', { effort: 'off' })).not.toHaveProperty('reasoning')
  } finally { clearReportedCapabilities() }
})
