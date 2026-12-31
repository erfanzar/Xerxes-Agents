// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'

import { ProviderError, StreamTruncatedError } from '../src/core/errors.js'
import type { CompletionRequest, LlmDelta } from '../src/llms/client.js'
import { MistralClient, createMistralToolCallIdNormalizer, mistralMessages, mistralPayload } from '../src/llms/mistral.js'
import { clearReportedCapabilities, reportModelCapability } from '../src/llms/modelsDev.js'
import { detectProvider } from '../src/llms/providerRegistry.js'

afterEach(() => clearReportedCapabilities())

const normalize = createMistralToolCallIdNormalizer()
const MODEL = 'mistral/mistral-small-latest'
const HI: CompletionRequest = { model: MODEL, messages: [{ role: 'user', content: 'hi' }] }
const sseResp = (events: string[]) => new Response(new ReadableStream({
  start(c) { const enc = new TextEncoder(); for (const e of events) c.enqueue(enc.encode(e)); c.close() },
}), { headers: { 'Content-Type': 'text/event-stream' } })

test('the tool-call id normalizer yields distinct nine-character alphanumeric ids', () => {
  const first = normalize('call_abc.123-def')
  expect(first).toMatch(/^[a-zA-Z0-9]{9}$/)
  expect(normalize('call_abc.123-def')).toBe(first)
  const other = normalize('other-id')
  expect(other).toMatch(/^[a-zA-Z0-9]{9}$/)
  expect(other).not.toBe(first)
})

test('mistralMessages replays the Mistral dialect exactly', () => {
  const messages = mistralMessages({
    model: MODEL,
    messages: [
      { role: 'system', content: 'be brief' },
      { role: 'user', content: 'hi' },
      {
        role: 'assistant', content: 'working', thinking: 'internal plan',
        tool_calls: [{ id: 'call_abc.123-def', type: 'function', function: { name: 'deploy', arguments: { name: 'api' } } }],
      },
      { role: 'tool', tool_call_id: 'call_abc.123-def', content: '', is_error: true, name: 'deploy' },
    ],
  }, normalize)

  expect(messages[0]).toEqual({ content: 'be brief', role: 'system' })
  expect(messages[1]).toEqual({ content: 'hi', role: 'user' })
  const assistant = messages[2]!
  expect(assistant.role).toBe('assistant')
  expect(assistant.prefix).toBe(false)
  expect(assistant.content).toEqual([{ text: 'working', type: 'text' }, { thinking: [{ text: 'internal plan', type: 'text' }], type: 'thinking' }])
  expect(assistant.tool_calls?.[0]).toEqual({
    function: { arguments: '{"name":"api"}', name: 'deploy' }, id: normalize('call_abc.123-def'), index: 0, type: 'function',
  })
  const tool = messages[3]!
  expect(tool.role).toBe('tool')
  expect(tool.tool_call_id).toBe(normalize('call_abc.123-def'))
  expect(tool.name).toBe('deploy')
  expect(tool.content).toEqual([{ text: '[tool error] (no tool output)', type: 'text' }])
})

test('mistralPayload maps sampling, reasoning mode, and cache routing per model', () => {
  const base: CompletionRequest = {
    ...HI, maxTokens: 512, temperature: 0.4, thinking: { effort: 'high' }, sessionId: 'session-1', toolChoice: 'none', topP: 0.9,
    tools: [{ type: 'function', function: { name: 'deploy', description: 'd', parameters: { type: 'object', properties: {} } } }],
  }
  reportModelCapability('mistral', 'mistral-small-latest', { reasoning: { supported: true, canDisable: true, efforts: ['high'] } })
  const p = mistralPayload(base, { promptCaching: true })
  expect(p.model).toBe('mistral-small-latest')
  expect(p.stream).toBe(true)
  expect(p.max_tokens).toBe(512)
  expect(p.temperature).toBe(0.4)
  expect(p.top_p).toBe(0.9)
  expect(p.reasoning_effort).toBe('high')
  expect(p.prompt_cache_key).toBe('session-1')
  expect(p.tool_choice).toBe('none')
  expect(p.tools).toEqual([{ type: 'function', function: { name: 'deploy', description: 'd', parameters: { type: 'object', properties: {} }, strict: false } }])

  const magistral = mistralPayload({ ...base, model: 'mistral/magistral-medium-latest' }, { promptCaching: true })
  expect(magistral.prompt_mode).toBe('reasoning')
  expect(magistral.reasoning_effort).toBeUndefined()
  expect(mistralPayload(base, { promptCaching: false }).prompt_cache_key).toBeUndefined()
})

test('streaming assembles content, thinking, tool calls, usage, and finish reason', async () => {
  const requests: { url: string; init?: RequestInit }[] = []
  const client = new MistralClient({
    apiKey: 'k',
    fetchImplementation: async (input, init) => {
      requests.push({ url: String(input), ...(init === undefined ? {} : { init }) })
      return sseResp([
        'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":[{"type":"thinking","thinking":[{"text":"plan"}]}]}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"abc123456","function":{"name":"deploy","arguments":"{\\"na"}}]}}]}\n\n',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"me\\":\\"api\\"}"}}]}}]}\n\n',
        'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_tokens_details":{"cached_tokens":40}}}\n\n',
        'data: [DONE]\n\n',
      ])
    },
  })
  const deltas = []
  for await (const d of client.stream({ ...HI, sessionId: 'session-9' })) deltas.push(d)

  expect(requests[0]?.url).toBe('https://api.mistral.ai/v1/chat/completions')
  const headers = requests[0]?.init?.headers as Record<string, string>
  expect(headers.Authorization).toBe('Bearer k')
  expect(headers['x-affinity']).toBe('session-9')
  expect(headers.Accept).toBe('text/event-stream')
  expect(deltas).toEqual([
    { content: 'Hel' },
    { thinking: 'plan' },
    { content: 'lo' },
    { toolCalls: [{ id: 'abc123456', type: 'function', function: { name: 'deploy', arguments: { name: 'api' } } }] },
    { usage: { inputTokens: 60, outputTokens: 10, cacheReadTokens: 40 } },
    { finishReason: 'tool_calls' },
  ])
})

test.each(['missing body', 'early EOF'])('Mistral treats %s as an interruption and never releases unconfirmed calls', async stage => {
  const client = new MistralClient({ apiKey: 'k', fetchImplementation: async () => stage === 'missing body'
    ? new Response(null, { status: 204 }) : sseResp([
      'data: {"choices":[{"delta":{"content":"Working"}}]}\n\n',
      'data: {"choices":[{"delta":{"tool_calls":[{"id":"abc123456","function":{"name":"deploy","arguments":"{}"}}]}}]}\n\n',
    ]) })
  const deltas: LlmDelta[] = []
  await expect((async () => { for await (const d of client.stream(HI)) deltas.push(d) })()).rejects.toBeInstanceOf(StreamTruncatedError)
  expect(deltas).toEqual(stage === 'missing body' ? [] : [{ content: 'Working' }])
})

test('non-ok responses surface the Mistral error body with status', async () => {
  const client = new MistralClient({ apiKey: 'k', fetchImplementation: async () => new Response('{"message":"unauthorized"}', { status: 401, statusText: 'Unauthorized' }) })
  await expect(client.complete(HI)).rejects.toThrow(/Mistral API error \(401\)/)
})

test('finish reasons map and unknown reasons are fatal', async () => {
  const lengthClient = new MistralClient({ apiKey: 'k', fetchImplementation: async () => sseResp(['data: {"choices":[{"delta":{"content":"x"},"finish_reason":"model_length"}]}\n\n', 'data: [DONE]\n\n']) })
  const deltas = []
  for await (const d of lengthClient.stream(HI)) deltas.push(d)
  expect(deltas.at(-1)).toEqual({ finishReason: 'length' })

  const errorClient = new MistralClient({ apiKey: 'k', fetchImplementation: async () => sseResp(['data: {"choices":[{"delta":{},"finish_reason":"weird"}]}\n\n', 'data: [DONE]\n\n']) })
  await expect((async () => { for await (const _ of errorClient.stream(HI)) { /* consume */ } })()).rejects.toBeInstanceOf(ProviderError)
})

test('model routing recognizes mistral families', () => {
  expect(detectProvider(MODEL)).toBe('mistral')
  expect(detectProvider('codestral-latest')).toBe('openai')
})
