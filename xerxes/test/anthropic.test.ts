// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ProviderError } from '../src/core/errors.js'
import { AnthropicMessagesClient, messagesToAnthropic } from '../src/llms/anthropic.js'
import { collectLlmCompletion, type CompletionRequest, type FetchImplementation } from '../src/llms/client.js'
import { classifyError } from '../src/runtime/errorClassifier.js'
import { sseResponse } from './support/mockProvider.js'

const MODEL = 'claude-sonnet-4-6'
const HI: CompletionRequest = { model: MODEL, messages: [{ role: 'user', content: 'hi' }] }
const READ_TOOL = { type: 'function' as const, function: { name: 'ReadFile', description: 'Read one file.', parameters: { type: 'object', properties: {} } } }
const sseEvents = (events: readonly Record<string, unknown>[]) => sseResponse([...events.map(e => `data: ${JSON.stringify(e)}\n\n`), 'data: [DONE]\n\n'])
const mkClient = (fetchImplementation: FetchImplementation) => new AnthropicMessagesClient({ apiKey: 'test-key', fetchImplementation })
const sseClient = (events: readonly Record<string, unknown>[]) => mkClient(async () => sseEvents(events))

async function collect(stream: AsyncIterable<unknown>): Promise<unknown[]> {
  const events: unknown[] = []
  for await (const event of stream) events.push(event)
  return events
}

test('Anthropic conversion preserves signed thinking and error tool results', () => {
  expect(messagesToAnthropic([
    { role: 'system', content: 'Be concise.' },
    { role: 'assistant', content: 'I will inspect it.', thinking: 'Need a file read.', thinking_signature: 'signature-1', tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'README.md' } } }] },
    { role: 'tool', tool_call_id: 'call-1', name: 'ReadFile', content: 'permission denied', is_error: true },
  ], { thinkingEnabled: true })).toEqual({
    system: 'Be concise.',
    messages: [
      { role: 'assistant', content: [{ type: 'thinking', thinking: 'Need a file read.', signature: 'signature-1' }, { type: 'text', text: 'I will inspect it.' }, { type: 'tool_use', id: 'call-1', name: 'ReadFile', input: { path: 'README.md' } }] },
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'call-1', content: 'permission denied', is_error: true }] },
    ],
  })
})

test('Anthropic conversion sends data URL images natively and repairs orphaned tool calls', () => {
  expect(messagesToAnthropic([
    { role: 'user', content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,aGVsbG8=' } }] },
    { role: 'assistant', content: '', tool_calls: [{ id: 'call-orphan', type: 'function', function: { name: 'ReadFile', arguments: { path: 'README.md' } } }] },
  ]).messages).toEqual([
    { role: 'user', content: [{ type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'aGVsbG8=' } }, { type: 'text', text: '(see attached image)' }] },
    { role: 'assistant', content: [{ type: 'tool_use', id: 'call-orphan', name: 'ReadFile', input: { path: 'README.md' } }] },
    { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'call-orphan', content: 'No result provided', is_error: true }] },
  ])
})

test('Anthropic replays redacted thinking blocks without exposing their data as text', () => {
  const signature = JSON.stringify({ type: 'redacted_thinking', data: 'opaque-redaction' })
  expect(messagesToAnthropic([{ role: 'assistant', content: 'Continue.', thinking_signature: signature }], { thinkingEnabled: true }).messages).toEqual([
    { role: 'assistant', content: [{ type: 'redacted_thinking', data: 'opaque-redaction' }, { type: 'text', text: 'Continue.' }] },
  ])
})

test('Anthropic SSE adapter normalizes text, thinking, usage, and tool calls', async () => {
  const client = sseClient([
    { type: 'message_start', message: { usage: { input_tokens: 11 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'thinking', thinking: '' } },
    { type: 'content_block_delta', index: 0, delta: { type: 'thinking_delta', thinking: 'Inspect.' } },
    { type: 'content_block_delta', index: 0, delta: { type: 'signature_delta', signature: 'sig-1' } },
    { type: 'content_block_start', index: 1, content_block: { type: 'tool_use', id: 'tool-1', name: 'ReadFile', input: {} } },
    { type: 'content_block_delta', index: 1, delta: { type: 'input_json_delta', partial_json: '{"path":"README.md"}' } },
    { type: 'content_block_delta', index: 2, delta: { type: 'text_delta', text: 'Calling tool.' } },
    { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 7 } },
    { type: 'message_stop' },
  ])
  const events = await collect(client.stream({ model: MODEL, messages: [{ role: 'user', content: 'read file' }] }))
  expect(events).toContainEqual({ thinkingSignature: 'sig-1' })
  expect(events).toContainEqual({ thinking: 'Inspect.' })
  expect(events).toContainEqual({ content: 'Calling tool.' })
  expect(events).toContainEqual({ usage: { inputTokens: 11, outputTokens: 0 } })
  expect(events).toContainEqual({ finishReason: 'tool_calls', usage: { inputTokens: 11, outputTokens: 7 } })
  expect(events).toContainEqual({ toolCalls: [{ id: 'tool-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'README.md' } } }] })
})

test('Anthropic streaming ignores semantic deltas after message_stop', async () => {
  const client = sseClient([
    { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'before' } },
    { type: 'message_stop', usage: { output_tokens: 3 } },
    { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'after' } },
    { type: 'message_delta', delta: { stop_reason: 'max_tokens' }, usage: { output_tokens: 99 } },
  ])
  expect(await collect(client.stream(HI))).toEqual([
    { content: 'before' }, { usage: { inputTokens: 0, outputTokens: 3 } }, { usage: { inputTokens: 0, outputTokens: 99 } },
  ])
})

test('Anthropic requests cache stable prefixes and retain cache token usage', async () => {
  let payload: Record<string, unknown> | undefined
  const client = mkClient(async (_input, init) => {
    payload = JSON.parse(String(init?.body)) as Record<string, unknown>
    return sseEvents([
      { type: 'message_start', message: { usage: { cache_creation_input_tokens: 7, cache_read_input_tokens: 13, input_tokens: 21 } } },
      { type: 'message_delta', usage: { output_tokens: 5 } },
      { type: 'message_stop' },
    ])
  })
  const events = await collect(client.stream({
    model: MODEL, messages: [{ role: 'system', content: 'Stable instructions.' }, { role: 'user', content: 'Use a tool.' }], tools: [READ_TOOL],
  }))
  expect(payload?.system).toEqual([{ type: 'text', text: 'Stable instructions.', cache_control: { type: 'ephemeral' } }])
  expect(payload?.tools).toEqual([expect.objectContaining({ name: 'ReadFile', cache_control: { type: 'ephemeral' } })])
  expect(events).toContainEqual({ usage: { inputTokens: 21, outputTokens: 0, cacheReadTokens: 13, cacheCreationTokens: 7 } })
})

test('Anthropic native completion uses a non-streaming request and retains thinking, tools, and cache usage', async () => {
  let payload: Record<string, unknown> | undefined
  const client = mkClient(async (_input, init) => {
    payload = JSON.parse(String(init?.body)) as Record<string, unknown>
    return Response.json({
      content: [
        { type: 'thinking', thinking: 'Inspect source.', signature: 'sig-1' },
        { type: 'text', text: 'I will read it.' },
        { type: 'tool_use', id: 'tool-1', name: 'ReadFile', input: { path: 'README.md' } },
      ],
      stop_reason: 'tool_use',
      usage: { input_tokens: 15, output_tokens: 8, cache_read_input_tokens: 4, cache_creation_input_tokens: 2 },
    })
  })
  const completion = await client.complete({ model: MODEL, messages: [{ role: 'user', content: 'Read the README.' }] })
  expect(payload).toMatchObject({ model: MODEL, stream: false })
  expect(completion).toEqual({
    content: 'I will read it.', thinking: 'Inspect source.', thinkingSignature: 'sig-1', finishReason: 'tool_calls',
    usage: { inputTokens: 15, outputTokens: 8, cacheReadTokens: 4, cacheCreationTokens: 2 },
    toolCalls: [{ id: 'tool-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'README.md' } } }],
  })
})

test('Anthropic streaming rejects EOF without a message_stop terminal event', async () => {
  const client = sseClient([
    { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'partial' } },
    { type: 'message_delta', delta: { stop_reason: 'end_turn' } },
  ])
  await expect(collect(client.stream(HI))).rejects.toThrow('stream ended before message_stop')
})

test('Anthropic streaming throws on in-stream error events with the provider payload', async () => {
  const client = sseClient([
    { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'partial' } },
    { type: 'error', error: { type: 'overloaded_error', message: 'Overloaded' } },
  ])
  await expect(collect(client.stream({ model: MODEL, messages: [{ role: 'user', content: 'read file' }] })))
    .rejects.toThrow('stream returned API error (overloaded_error): Overloaded')
})

test('Anthropic streaming maps stop reasons onto the neutral finish vocabulary', async () => {
  for (const [stopReason, finishReason] of [
    ['end_turn', 'stop'], ['stop_sequence', 'stop'], ['max_tokens', 'length'],
    ['tool_use', 'tool_calls'], ['pause_turn', 'stop'],
  ] as const) {
    const events = await collect(sseClient([{ type: 'message_delta', delta: { stop_reason: stopReason }, usage: { output_tokens: 3 } }, { type: 'message_stop' }]).stream(HI))
    expect(events).toContainEqual({ finishReason, usage: { inputTokens: 0, outputTokens: 3 } })
  }
})

test('Anthropic refusal and sensitive stop reasons surface as errors', async () => {
  const client = sseClient([{ type: 'message_delta', delta: { stop_reason: 'refusal', stop_details: { explanation: 'Cannot help.' } } }, { type: 'message_stop' }])
  await expect(collect(client.stream(HI))).rejects.toThrow('Cannot help.')
})

test('Anthropic tool choice none disables tool use in the request payload', async () => {
  let payload: Record<string, unknown> | undefined
  const client = mkClient(async (_input, init) => { payload = JSON.parse(String(init?.body)) as Record<string, unknown>; return sseEvents([{ type: 'message_stop' }]) })
  await collect(client.stream({ model: MODEL, messages: [{ role: 'user', content: 'Do not use tools.' }], tools: [READ_TOOL], toolChoice: 'none' }))
  expect(payload?.tool_choice).toEqual({ type: 'none' })
})

test('Anthropic conversion drops non-replayable thinking and never sends empty assistant content', () => {
  expect(messagesToAnthropic([
    { role: 'user', content: 'hi' },
    { role: 'assistant', content: '', thinking: 'Need a file read.', thinking_signature: 'signature-1' },
    { role: 'assistant', content: 'answer', thinking: 'Kept only when thinking is enabled.', thinking_signature: 'signature-2' },
    { role: 'user', content: 'next' },
  ]).messages).toEqual([
    { role: 'user', content: 'hi' },
    { role: 'assistant', content: [{ type: 'text', text: 'answer' }] },
    { role: 'user', content: 'next' },
  ])
  expect(messagesToAnthropic([
    { role: 'user', content: 'hi' },
    { role: 'assistant', content: '', thinking: 'Need a file read.', thinking_signature: 'signature-1' },
  ], { thinkingEnabled: true }).messages).toEqual([
    { role: 'user', content: 'hi' },
    { role: 'assistant', content: [{ type: 'thinking', thinking: 'Need a file read.', signature: 'signature-1' }] },
  ])
})

test('Anthropic requests omit replayed thinking blocks unless the request enables thinking', async () => {
  const payloads: Record<string, unknown>[] = []
  const client = mkClient(async (_input, init) => { payloads.push(JSON.parse(String(init?.body)) as Record<string, unknown>); return sseEvents([{ type: 'message_stop' }]) })
  const messages: CompletionRequest['messages'] = [
    { role: 'user', content: 'hi' },
    { role: 'assistant', content: 'answer', thinking: 'trace', thinking_signature: 'sig-1' },
  ]
  await collect(client.stream({ model: MODEL, messages }))
  await collect(client.stream({ model: MODEL, messages, thinking: { budgetTokens: 2_048 } }))
  const CACHE = { type: 'ephemeral' }
  const HI = { role: 'user', content: [{ type: 'text', text: 'hi', cache_control: CACHE }] }
  expect(payloads[0]?.messages).toEqual([HI, { role: 'assistant', content: [{ type: 'text', text: 'answer', cache_control: CACHE }] }])
  expect(payloads[1]?.messages).toEqual([HI, { role: 'assistant', content: [{ type: 'thinking', thinking: 'trace', signature: 'sig-1' }, { type: 'text', text: 'answer', cache_control: CACHE }] }])
})

test('the conversation carries two cache breakpoints: its last block and where the previous request ended', async () => {
  const payloads: { messages: { content: unknown; role: string }[] }[] = []
  const client = mkClient(async (_url, init) => {
    payloads.push(JSON.parse(String(init?.body)) as never)
    return new Response('event: message_stop\ndata: {"type":"message_stop"}\n\n', { status: 200 })
  })
  await collect(client.stream({ model: MODEL, messages: [{ role: 'user', content: 'first' }, { role: 'assistant', content: 'second' }, { role: 'user', content: 'third' }] }))
  const messages = payloads[0]?.messages ?? []
  const marked = messages.filter(m => Array.isArray(m.content) && (m.content as { cache_control?: unknown }[]).some(b => b.cache_control !== undefined))
  expect(marked).toHaveLength(2)
  expect(messages.at(-1)?.content).toEqual([{ type: 'text', text: 'third', cache_control: { type: 'ephemeral' } }])
  expect(messages[0]?.content).toEqual([{ type: 'text', text: 'first', cache_control: { type: 'ephemeral' } }])
  expect(messages[1]?.content).toEqual([{ type: 'text', text: 'second' }])
})

test('Anthropic streamed tool arguments come from input_json_delta partials only', async () => {
  const client = sseClient([
    { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: 'tool-1', name: 'ReadFile', input: { path: 'README.md' } } },
    { type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: '{"path":"READ' } },
    { type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: 'ME.md"}' } },
    { type: 'message_stop' },
  ])
  expect(await collect(client.stream({ model: MODEL, messages: [{ role: 'user', content: 'read file' }] }))).toContainEqual({
    toolCalls: [{ id: 'tool-1', type: 'function', function: { name: 'ReadFile', arguments: { path: 'README.md' } } }],
  })
})

test('Anthropic collected completions keep message_start input tokens after message_delta', async () => {
  const client = sseClient([
    { type: 'message_start', message: { usage: { input_tokens: 123, cache_read_input_tokens: 40 } } },
    { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'done' } },
    { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 9 } },
    { type: 'message_stop' },
  ])
  expect((await collectLlmCompletion(client.stream(HI))).usage).toEqual({ inputTokens: 123, outputTokens: 9, cacheReadTokens: 40 })
})

test('Anthropic HTTP failures cap quoted provider error bodies', async () => {
  const failure = await mkClient(async () => new Response('x'.repeat(8_192), { status: 500 })).complete(HI).catch(e => e)
  expect(failure).toBeInstanceOf(ProviderError)
  expect(failure.message).toBe(`Client anthropic: completion request failed (500): ${'x'.repeat(4_096)}`)
})

test('Anthropic propagates Retry-After delta-seconds as structured classifier metadata', async () => {
  for (const operation of ['complete', 'stream'] as const) {
    const client = mkClient(async () => new Response('slow down', { status: 429, headers: { 'Retry-After': '2.5' } }))
    const failure = await (operation === 'complete' ? client.complete(HI) : collect(client.stream(HI))).catch(e => e as unknown)
    expect(failure).toBeInstanceOf(ProviderError)
    expect((failure as ProviderError).details).toMatchObject({ status: 429, retryAfterSeconds: 2.5 })
    expect(classifyError(failure)).toMatchObject({ kind: 'rate_limit', retryable: true, suggestedBackoffSeconds: 2.5 })
  }
})

test('Anthropic parses Retry-After HTTP dates and ignores malformed values', async () => {
  const retryAt = new Date(Date.now() + 30_000).toUTCString()
  const datedFailure = await mkClient(async () => new Response('unavailable', { status: 503, headers: { 'Retry-After': retryAt } }))
    .complete(HI).then(() => { throw new Error('expected request to fail') }, e => e as ProviderError)
  expect(datedFailure.details.status).toBe(503)
  expect(datedFailure.details.retryAfterSeconds).toBeGreaterThanOrEqual(28)
  expect(datedFailure.details.retryAfterSeconds).toBeLessThanOrEqual(30)

  const malformedFailure = await collect(mkClient(async () => new Response('slow down', { status: 429, headers: { 'Retry-After': 'next Tuesday-ish' } })).stream(HI))
    .then(() => { throw new Error('expected request to fail') }, e => e as ProviderError)
  expect(malformedFailure.details).toEqual({ status: 429 })
  expect(classifyError(malformedFailure).suggestedBackoffSeconds).toBeUndefined()
})
