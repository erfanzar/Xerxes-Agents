// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { createLlmClient, type CompletionRequest } from '../src/llms/client.js'
import { OllamaClient, messagesToOllama } from '../src/llms/ollama.js'

const READ_FILE = {
  type: 'function' as const,
  function: { name: 'ReadFile', description: 'Read one file.', parameters: { type: 'object', properties: { path: { type: 'string' } } } },
}
const CALL_READ = { function: { name: 'ReadFile', arguments: { path: 'README.md' } } }
const HI: CompletionRequest = { model: 'llama3.3', messages: [{ role: 'user', content: 'hello' }] }

async function collect(stream: AsyncIterable<unknown>): Promise<unknown[]> {
  const events: unknown[] = []
  for await (const e of stream) events.push(e)
  return events
}

function textResponse(text: string, chunkSizes: readonly number[] = []): Response {
  const encoded = new TextEncoder().encode(text)
  return new Response(new ReadableStream({
    start(c) {
      for (let off = 0, i = 0; off < encoded.byteLength; i++) {
        const size = chunkSizes[i] ?? encoded.byteLength
        c.enqueue(encoded.slice(off, off + size))
        off += size
      }
      c.close()
    },
  }), { headers: { 'Content-Type': 'application/x-ndjson' } })
}

const ndjsonResponse = (events: readonly Record<string, unknown>[], chunkSizes: readonly number[] = []) =>
  textResponse(`${events.map(e => JSON.stringify(e)).join('\n')}\n`, chunkSizes)

test('Ollama message conversion preserves text, thinking, and prior tool calls', () => {
  expect(messagesToOllama([
    { role: 'system', content: 'Be concise.' },
    { role: 'user', content: [{ type: 'text', text: 'Read ' }, { type: 'image_url', image_url: { url: 'https://image.test/a.png' } }] },
    { role: 'assistant', content: 'I will read it.', thinking: 'Need the source.', tool_calls: [{ id: 'call-1', type: 'function', ...CALL_READ }] },
    { role: 'tool', tool_call_id: 'call-1', name: 'ReadFile', content: '# Xerxes' },
  ])).toEqual([
    { role: 'system', content: 'Be concise.' },
    { role: 'user', content: 'Read [Image: https://image.test/a.png]' },
    { role: 'assistant', content: 'I will read it.', thinking: 'Need the source.', tool_calls: [CALL_READ] },
    { role: 'tool', content: '# Xerxes' },
  ])
})

test('Ollama receives attached images and tool screenshots as images, not base64 text', () => {
  const shot = JSON.stringify({ _multimodal: true, content: [{ type: 'image_url', image_url: { url: 'data:image/jpeg;base64,QUJDRA==' } }], text_summary: 'Screen capture: 10x10' })
  expect(messagesToOllama([
    { role: 'user', content: [{ type: 'text', text: 'Look' }, { type: 'image_url', image_url: { url: 'data:image/png;base64,QUJD' } }] },
    { role: 'assistant', content: '', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'computer_use', arguments: { action: 'capture' } } }] },
    { role: 'tool', tool_call_id: 'c1', name: 'computer_use', content: shot },
  ])).toEqual([
    { role: 'user', content: 'Look', images: ['QUJD'] },
    { role: 'assistant', content: '', tool_calls: [{ function: { name: 'computer_use', arguments: { action: 'capture' } } }] },
    { role: 'tool', content: 'Screen capture: 10x10' },
    { role: 'user', content: 'Screenshot attached by tool call c1:', images: ['QUJDRA=='] },
  ])
})

test('Ollama client posts direct chat NDJSON and normalizes content, tool, and final deltas', async () => {
  let endpoint: URL | undefined
  let payload: Record<string, unknown> | undefined
  const client = new OllamaClient({
    baseUrl: 'http://ollama.test/v1', topK: 42,
    fetchImplementation: async (input, init) => {
      endpoint = new URL(String(input))
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return ndjsonResponse([
        { message: { role: 'assistant', content: 'Hello ' } },
        { message: { role: 'assistant', content: 'world', thinking: 'Compose the answer.', tool_calls: [CALL_READ] } },
        { done: true, done_reason: 'stop', prompt_eval_count: 11, eval_count: 7 },
      ], [5, 11, 3])
    },
  })
  const events = await collect(client.stream({
    model: 'ollama/llama3.3',
    messages: [{ role: 'system', content: 'Be concise.' }, { role: 'user', content: 'Read the README.' }],
    temperature: 0.2, topK: 64, topP: 0.7, maxTokens: 99, stop: ['<stop>'], tools: [READ_FILE],
  }))

  expect(endpoint?.toString()).toBe('http://ollama.test/api/chat')
  expect(payload).toEqual({
    model: 'llama3.3',
    messages: [{ role: 'system', content: 'Be concise.' }, { role: 'user', content: 'Read the README.' }],
    stream: true,
    options: { temperature: 0.2, top_p: 0.7, num_predict: 99, stop: ['<stop>'], top_k: 64 },
    tools: [READ_FILE],
  })
  expect(events).toContainEqual({ content: 'Hello ' })
  expect(events).toContainEqual({
    content: 'world', thinking: 'Compose the answer.',
    toolCalls: [expect.objectContaining({ type: 'function', ...CALL_READ })],
  })
  expect(events).toContainEqual({ finishReason: 'stop', usage: { inputTokens: 11, outputTokens: 7 } })
})

test('Ollama stream ignores semantic deltas after done while retaining terminal metadata', async () => {
  const client = new OllamaClient({
    fetchImplementation: async () => ndjsonResponse([
      { done: true, done_reason: 'stop', message: { role: 'assistant', content: 'before' }, prompt_eval_count: 4, eval_count: 2 },
      { message: { role: 'assistant', content: 'after', thinking: 'late thought', tool_calls: [{ function: { name: 'ReadFile', arguments: { path: 'late' } } }] } },
    ]),
  })
  expect(await collect(client.stream({ model: 'llama3.3', messages: [{ role: 'user', content: 'hi' }] }))).toEqual([
    { content: 'before', finishReason: 'stop', usage: { inputTokens: 4, outputTokens: 2 } },
  ])
})

test('the native client factory selects direct Ollama unless the Responses API is explicitly requested', () => {
  expect(createLlmClient('llama3.3', {}, { baseUrl: 'http://localhost:11434/v1' })).toBeInstanceOf(OllamaClient)
})

test('Ollama native completion posts stream false and returns the complete response', async () => {
  let payload: Record<string, unknown> | undefined
  const client = new OllamaClient({
    baseUrl: 'http://ollama.test/v1',
    fetchImplementation: async (_i, init) => {
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return Response.json({
        message: { role: 'assistant', content: 'I will read it.', thinking: 'Inspect source.', tool_calls: [CALL_READ] },
        done: true, done_reason: 'stop', prompt_eval_count: 13, eval_count: 5,
      })
    },
  })
  const completion = await client.complete({ model: 'llama3.3', messages: [{ role: 'user', content: 'Read the README.' }] })
  expect(payload).toEqual({ model: 'llama3.3', messages: [{ role: 'user', content: 'Read the README.' }], stream: false })
  expect(completion).toEqual({
    content: 'I will read it.', thinking: 'Inspect source.', finishReason: 'tool_calls',
    usage: { inputTokens: 13, outputTokens: 5 }, toolCalls: [expect.objectContaining(CALL_READ)],
  })
})

test('Ollama completion assigns occurrence-stable unique IDs to repeated identical id-less tool calls', async () => {
  const client = new OllamaClient({
    fetchImplementation: async () => Response.json({ message: { role: 'assistant', content: '', tool_calls: [CALL_READ, CALL_READ] }, done: true }),
  })
  const completion = await client.complete({ model: 'llama3.3', messages: [{ role: 'user', content: 'Read it twice.' }] })
  expect(completion.toolCalls).toHaveLength(2)
  expect(completion.toolCalls[0]?.id).toMatch(/^call_[0-9a-f]{16}$/)
  expect(completion.toolCalls[1]?.id).toBe(`${completion.toolCalls[0]?.id}#2`)
})

test('Ollama stream assigns unique IDs by occurrence across tool-call chunks', async () => {
  const client = new OllamaClient({
    fetchImplementation: async () => ndjsonResponse([
      { message: { role: 'assistant', content: '', tool_calls: [CALL_READ] } },
      { message: { role: 'assistant', content: '', tool_calls: [CALL_READ] } },
      { done: true },
    ]),
  })
  const events = await collect(client.stream({ model: 'llama3.3', messages: [{ role: 'user', content: 'Read it twice.' }] })) as Array<{ toolCalls?: Array<{ id: string }> }>
  const ids = events.flatMap(e => e.toolCalls?.map(c => c.id) ?? [])
  expect(ids).toHaveLength(2)
  expect(ids[0]).toMatch(/^call_[0-9a-f]{16}$/)
  expect(ids[1]).toBe(`${ids[0]}#2`)
})

test('Ollama completion normalizes a tool-call finish reason', async () => {
  const client = new OllamaClient({
    fetchImplementation: async () => Response.json({ message: { role: 'assistant', content: '', tool_calls: [CALL_READ] }, done: true, done_reason: 'stop' }),
  })
  expect((await client.complete({ model: 'llama3.3', messages: [{ role: 'user', content: 'Read the README.' }] })).finishReason).toBe('tool_calls')
})

test('Ollama streaming rejects EOF without a done:true terminal record', async () => {
  const client = new OllamaClient({ fetchImplementation: async () => ndjsonResponse([{ message: { role: 'assistant', content: 'partial' } }]) })
  await expect(collect(client.stream(HI))).rejects.toThrow('chat stream ended before done:true')
})

test('Ollama completion rejects a response without done:true', async () => {
  const client = new OllamaClient({ fetchImplementation: async () => Response.json({ message: { role: 'assistant', content: 'partial' }, done: false }) })
  await expect(client.complete(HI)).rejects.toThrow('chat completion response missing done:true')
})

test('Ollama client reports direct HTTP failures without treating them as stream chunks', async () => {
  const client = new OllamaClient({ fetchImplementation: async () => new Response('daemon unavailable', { status: 503, statusText: 'Service Unavailable' }) })
  await expect(collect(client.stream(HI))).rejects.toThrow('chat stream request failed (503 Service Unavailable): daemon unavailable')
})

test('Ollama client rejects NDJSON records above the configured byte limit', async () => {
  const client = new OllamaClient({ maxLineBytes: 12, fetchImplementation: async () => ndjsonResponse([{ message: { role: 'assistant', content: 'too large' } }]) })
  await expect(collect(client.stream(HI))).rejects.toThrow('NDJSON line exceeded maximum size of 12 bytes')
})

test('Ollama client rejects malformed NDJSON instead of silently losing a delta', async () => {
  const client = new OllamaClient({ fetchImplementation: async () => textResponse('{bad json}\n') })
  await expect(collect(client.stream(HI))).rejects.toThrow('invalid NDJSON JSON: {bad json}')
})

test('Ollama client cancels the response body when the consumer exits early', async () => {
  let cancelled = false
  const body = new ReadableStream<Uint8Array>({
    start(c) { c.enqueue(new TextEncoder().encode('{"message":{"role":"assistant","content":"Hello"}}\n')) },
    cancel() { cancelled = true },
  })
  const client = new OllamaClient({ fetchImplementation: async () => new Response(body, { headers: { 'Content-Type': 'application/x-ndjson' } }) })
  for await (const e of client.stream(HI)) { void e; break }
  expect(cancelled).toBe(true)
})
