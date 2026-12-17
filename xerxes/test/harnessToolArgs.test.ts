// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { AzureOpenAiClient } from '../src/llms/azureOpenAi.js'
import { BedrockConverseClient, type BedrockConverseTransport } from '../src/llms/bedrock.js'
import { MistralClient } from '../src/llms/mistral.js'
import { OllamaClient } from '../src/llms/ollama.js'
import { GoogleVertexClient } from '../src/llms/vertex.js'
import { seedModelsDev } from './fixtures/modelsDev.js'
import { OpenAiCompatibleClient, ResponsesApiClient } from '../src/llms/client.js'
import { finalToolArguments, parseToolArgumentsStrict, toolArgumentsExcerpt } from '../src/llms/streamingJson.js'
import { messagesToOpenAi as streamingToOpenAi } from '../src/streaming/messages.js'
import { messagesToOpenAi } from '../src/types/messages.js'
import type { ChatMessage } from '../src/types/messages.js'
import type { ToolCall } from '../src/types/toolCalls.js'

const BAD = '{"path": "a.ts", "content": "x" "oops"}'

test('strict parse separates empty, valid, unparseable, and non-object argument text', () => {
  expect(parseToolArgumentsStrict(undefined)).toEqual({ arguments: {} })
  expect(parseToolArgumentsStrict('  ')).toEqual({ arguments: {} })
  expect(parseToolArgumentsStrict('{"a":1}')).toEqual({ arguments: { a: 1 } })
  // control-character repair still counts as valid
  expect(parseToolArgumentsStrict('{"a":"line1\nline2"}')).toEqual({ arguments: { a: 'line1\nline2' } })
  const bad = parseToolArgumentsStrict(BAD)
  expect(bad.error).toStartWith('invalid JSON: ')
  expect(bad.error).toContain(`Received: ${BAD}`)
  const truncated = parseToolArgumentsStrict('{"path":"a.ts","content":"unfinished')
  expect(truncated.error).toStartWith('invalid JSON: ')
  expect(truncated.arguments.path).toBe('a.ts')
  expect(parseToolArgumentsStrict('[1,2]').error).toStartWith('decoded to an array, not a JSON object')
  expect(parseToolArgumentsStrict('"str"').error).toStartWith('decoded to a string, not a JSON object')
  expect(finalToolArguments({ a: 1 })).toEqual({ arguments: { a: 1 } })
  expect(finalToolArguments([1]).error).toStartWith('decoded to an array')
  const long = toolArgumentsExcerpt(`{"x":"${'y'.repeat(500)}`)
  expect(long.length).toBe(120); expect(long.endsWith('…')).toBe(true)
})

const okSse = (frames: string[]): Response => new Response(frames.join(''), { headers: { 'Content-Type': 'text/event-stream' } })

test('Chat Completions (complete and stream) flags unparseable arguments instead of returning {}', async () => {
  const body = { choices: [{ message: { content: '', tool_calls: [
    { id: 'c1', type: 'function', function: { name: 'write', arguments: BAD } },
    { id: 'c2', type: 'function', function: { name: 'read', arguments: '{"path":"b"}' } },
    { id: 'c3', type: 'function', function: { name: 'list', arguments: '' } },
  ] }, finish_reason: 'tool_calls' }] }
  const client = new OpenAiCompatibleClient({ providerName: 'openai', apiKey: 'k', baseUrl: 'https://example.invalid/v1', fetchImplementation: async () => Response.json(body) })
  const done = await client.complete({ model: 'gpt-4o', messages: [{ role: 'user', content: 'go' }] })
  expect(done.toolCalls[0]?.argumentsError).toStartWith('invalid JSON: ')
  expect(done.toolCalls[1]).toEqual({ id: 'c2', type: 'function', function: { name: 'read', arguments: { path: 'b' } } })
  expect(done.toolCalls[2]).toEqual({ id: 'c3', type: 'function', function: { name: 'list', arguments: {} } })

  const streaming = new OpenAiCompatibleClient({
    providerName: 'openai', apiKey: 'k', baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async () => okSse([
      `data: ${JSON.stringify({ choices: [{ delta: { tool_calls: [{ index: 0, id: 's1', function: { name: 'write', arguments: '{"path":' } }] } }] })}\n\n`,
      `data: ${JSON.stringify({ choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: ' nope}' } }] }, finish_reason: 'tool_calls' }] })}\n\n`,
      'data: [DONE]\n\n',
    ]),
  })
  const calls: ToolCall[] = []
  for await (const d of streaming.stream({ model: 'gpt-4o', messages: [{ role: 'user', content: 'go' }] })) calls.push(...(d.toolCalls ?? []))
  expect(calls).toHaveLength(1)
  expect(calls[0]?.argumentsError).toContain('Received: {"path": nope}')
})

test('Responses and Azure completions flag unparseable arguments', async () => {
  const output = [{ type: 'function_call', call_id: 'r1', name: 'write', arguments: BAD }, { type: 'function_call', call_id: 'r2', name: 'read', arguments: '{"p":1}' }]
  const responses = new ResponsesApiClient({ providerName: 'openai', apiKey: 'k', baseUrl: 'https://example.invalid/v1', fetchImplementation: async () => Response.json({ status: 'completed', output }) })
  const r = await responses.complete({ model: 'openai/gpt-5.5', messages: [{ role: 'user', content: 'go' }] })
  expect(r.toolCalls[0]?.argumentsError).toStartWith('invalid JSON: ')
  expect(r.toolCalls[1]?.argumentsError).toBeUndefined()
  expect(r.toolCalls[1]).not.toHaveProperty('argumentsError')

  const azure = new AzureOpenAiClient({
    resourceName: 'res', apiKey: 'k', deploymentName: 'd',
    fetchImplementation: async () => okSse([
      ...output.map(item => `data: ${JSON.stringify({ type: 'response.output_item.done', item: { ...item, id: `item_${item.call_id}` } })}\n\n`),
      `data: ${JSON.stringify({ type: 'response.completed', response: { status: 'completed' } })}\n\n`,
    ]),
  }, {})
  const calls: ToolCall[] = []
  for await (const d of azure.stream({ model: 'gpt-4o', messages: [{ role: 'user', content: 'go' }] })) calls.push(...(d.toolCalls ?? []))
  expect(calls.find(c => c.id === 'r1')?.argumentsError).toStartWith('invalid JSON: ')
  expect(calls.find(c => c.id === 'r2')).not.toHaveProperty('argumentsError')
})

test('Bedrock, Mistral, Ollama, and Vertex flag unparseable arguments and keep good siblings clean', async () => {
  seedModelsDev()
  const events = [
    { messageStart: { role: 'assistant' } },
    { contentBlockStart: { contentBlockIndex: 0, start: { toolUse: { toolUseId: 'b1', name: 'write' } } } },
    { contentBlockDelta: { contentBlockIndex: 0, delta: { toolUse: { input: BAD } } } },
    { contentBlockStop: { contentBlockIndex: 0 } },
    { contentBlockStart: { contentBlockIndex: 1, start: { toolUse: { toolUseId: 'b2', name: 'read' } } } },
    { contentBlockDelta: { contentBlockIndex: 1, delta: { toolUse: { input: '{"p":1}' } } } },
    { contentBlockStop: { contentBlockIndex: 1 } },
    { messageStop: { stopReason: 'tool_use' } },
  ]
  const transport: BedrockConverseTransport = { async send() { return { stream: (async function* () { for (const e of events) yield e })() } } }
  const bedrockCalls: ToolCall[] = []
  for await (const d of new BedrockConverseClient({ env: {}, createClient: () => transport }).stream({ model: 'amazon-bedrock/anthropic.claude-opus-4-1-20250805-v1:0', messages: [{ role: 'user', content: 'go' }] })) bedrockCalls.push(...(d.toolCalls ?? []))
  expect(bedrockCalls.find(c => c.id === 'b1')?.argumentsError).toStartWith('invalid JSON: ')
  expect(bedrockCalls.find(c => c.id === 'b2')).toEqual({ id: 'b2', type: 'function', function: { name: 'read', arguments: { p: 1 } } })

  const mistral = new MistralClient({ apiKey: 'k', fetchImplementation: async () => Response.json({ choices: [{ finish_reason: 'tool_calls', message: { content: '', tool_calls: [
    { id: 'm1', function: { name: 'write', arguments: BAD } }, { id: 'm2', function: { name: 'read', arguments: '{"p":1}' } },
  ] } }] }) })
  const m = await mistral.complete({ model: 'mistral/mistral-small-latest', messages: [{ role: 'user', content: 'go' }] })
  expect(m.toolCalls[0]?.argumentsError).toStartWith('invalid JSON: ')
  expect(m.toolCalls[1]).not.toHaveProperty('argumentsError')
  expect(m.toolCalls[1]?.function.arguments).toEqual({ p: 1 })

  const ollama = new OllamaClient({ fetchImplementation: async () => Response.json({ done: true, message: { role: 'assistant', content: '', tool_calls: [
    { id: 'o1', function: { name: 'write', arguments: BAD } }, { id: 'o2', function: { name: 'read', arguments: { p: 1 } } },
  ] } }) })
  const o = await ollama.complete({ model: 'llama3.3', messages: [{ role: 'user', content: 'go' }] })
  expect(o.toolCalls[0]?.argumentsError).toStartWith('invalid JSON: ')
  expect(o.toolCalls[1]).toEqual({ id: 'o2', type: 'function', function: { name: 'read', arguments: { p: 1 } } })

  const vertex = new GoogleVertexClient({ apiKey: 'k', fetchImplementation: async () => Response.json({ candidates: [{ finishReason: 'STOP', content: { parts: [
    { functionCall: { id: 'v1', name: 'write', args: [1, 2] } }, { functionCall: { id: 'v2', name: 'read', args: { p: 1 } } },
  ] } }] }) })
  const v = await vertex.complete({ model: 'google-vertex/gemini-2.5-flash', messages: [{ role: 'user', content: 'go' }] })
  expect(v.toolCalls[0]?.argumentsError).toStartWith('decoded to an array, not a JSON object')
  expect(v.toolCalls[1]).toEqual({ id: 'v2', type: 'function', function: { name: 'read', arguments: { p: 1 } } })
})

test('argumentsError never reaches the wire on replay', async () => {
  const errored: ToolCall = { id: 'e1', type: 'function', function: { name: 'write', arguments: {} }, argumentsError: 'invalid JSON: x. Received: {' }
  const history: ChatMessage[] = [
    { role: 'user', content: 'go' },
    { role: 'assistant', content: '', tool_calls: [errored] },
    { role: 'tool', tool_call_id: 'e1', content: 'Arguments for write could not be parsed', is_error: true },
  ]
  expect(JSON.stringify(messagesToOpenAi(history))).not.toContain('argumentsError')
  expect(JSON.stringify(streamingToOpenAi(history))).not.toContain('argumentsError')
  const bodies: string[] = []
  const capture = async (_u: unknown, init?: RequestInit): Promise<Response> => { bodies.push(String(init?.body)); return Response.json({ status: 'completed', output: [], choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }] }) }
  await new OpenAiCompatibleClient({ providerName: 'openai', apiKey: 'k', baseUrl: 'https://example.invalid/v1', fetchImplementation: capture }).complete({ model: 'gpt-4o', messages: history })
  await new ResponsesApiClient({ providerName: 'openai', apiKey: 'k', baseUrl: 'https://example.invalid/v1', fetchImplementation: capture }).complete({ model: 'openai/gpt-5.5', messages: history })
  expect(bodies).toHaveLength(2)
  for (const b of bodies) { expect(b).not.toContain('argumentsError'); expect(b).not.toContain('invalid JSON') }
})
