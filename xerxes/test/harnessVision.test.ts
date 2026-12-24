// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'

import { AzureOpenAiClient } from '../src/llms/azureOpenAi.js'
import { OpenAiCompatibleClient, ResponsesApiClient, TEXT_ONLY_IMAGE_NOTE } from '../src/llms/client.js'
import { clearReportedCapabilities, reportImageInput, wireCapability } from '../src/llms/modelsDev.js'
import { messagesToOpenAi, splitScreenshotToolMessages } from '../src/streaming/messages.js'
import type { ChatMessage } from '../src/types/messages.js'
import type { JsonObject, ToolCall } from '../src/types/toolCalls.js'

afterEach(() => clearReportedCapabilities())

const B64 = 'iVBORw0KGgoAAAANSUhEUg=='
const URL = `data:image/png;base64,${B64}`
const envelope = (summary: string): string => JSON.stringify({
  _multimodal: true,
  content: [{ type: 'text', text: summary }, { type: 'image_url', image_url: { url: URL } }],
  text_summary: summary,
})
const tc = (name: string, args: JsonObject, id: string): ToolCall => ({ id, type: 'function', function: { name, arguments: args } })

const HISTORY: ChatMessage[] = [
  { role: 'user', content: 'look at the screen' },
  { role: 'assistant', content: '', tool_calls: [tc('computer', { action: 'screenshot' }, 'call_a'), tc('read_file', { path: 'x' }, 'call_b')] },
  { role: 'tool', tool_call_id: 'call_a', name: 'computer', content: envelope('Screen capture: 800 x 600') },
  { role: 'tool', tool_call_id: 'call_b', name: 'read_file', content: 'file body' },
  { role: 'assistant', content: 'I see it.' },
]

const noBase64InToolOutputs = (items: readonly Record<string, unknown>[]): void => {
  for (const item of items) {
    if (item.role === 'tool' || item.type === 'function_call_output' || item.type === 'custom_tool_call_output') {
      const text = String(item.content ?? item.output)
      expect(text).not.toContain(B64)
      expect(text).not.toContain('_multimodal')
    }
  }
}

test('Chat Completions splits a screenshot tool result into summary text plus a user image message after the tool run', async () => {
  let payload: Record<string, unknown> | undefined
  const client = new OpenAiCompatibleClient({
    providerName: 'openai', apiKey: 'k', baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async (_u, init) => {
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return Response.json({ choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }] })
    },
  })
  await client.complete({ model: 'gpt-4o', messages: HISTORY })
  const msgs = payload?.messages as Record<string, unknown>[]
  expect(msgs.map(m => m.role)).toEqual(['user', 'assistant', 'tool', 'tool', 'user', 'assistant'])
  expect(msgs[2]).toMatchObject({ role: 'tool', tool_call_id: 'call_a', content: 'Screen capture: 800 x 600' })
  expect(msgs[3]).toMatchObject({ role: 'tool', tool_call_id: 'call_b', content: 'file body' })
  expect(msgs[4]?.content).toEqual([
    { type: 'text', text: 'Screenshot attached by tool call call_a:' },
    { type: 'image_url', image_url: { url: URL } },
  ])
  noBase64InToolOutputs(msgs)
})

test('a server that reports text-only input gets a note instead of pixels; other servers still get the image', async () => {
  reportImageInput('http://127.0.0.1:8085/v1/', 'vlm', false)
  const send = async (baseUrl: string): Promise<string> => {
    let body = ''
    const client = new OpenAiCompatibleClient({
      providerName: 'openai', apiKey: 'k', baseUrl,
      fetchImplementation: async (_u, init) => {
        body = String(init?.body)
        return Response.json({ choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }] })
      },
    })
    await client.complete({ model: 'openai/vlm', messages: HISTORY })
    return body
  }
  const textOnly = await send('http://127.0.0.1:8085/v1')
  expect(textOnly).not.toContain(B64)
  expect(textOnly).toContain(JSON.stringify(TEXT_ONLY_IMAGE_NOTE))
  expect(textOnly).toContain('Screen capture: 800 x 600')
  expect(await send('http://127.0.0.1:1234/v1')).toContain(B64)
  expect(wireCapability({ provider: 'openai', model: 'openai/vlm', baseUrl: 'http://127.0.0.1:8085/v1' }).imageInput).toBe(false)
  reportImageInput('http://127.0.0.1:8085/v1', 'vlm', undefined)
  expect(await send('http://127.0.0.1:8085/v1')).toContain(B64)
})

test.each([false, true])('Responses API respects text-only input for screenshots and attachments (stream=%s)', async stream => {
  const baseUrl = 'http://127.0.0.1:8085/v1'
  reportImageInput(baseUrl, 'vlm', false)
  let body = ''
  const client = new ResponsesApiClient({
    providerName: 'openai', apiKey: 'k', baseUrl,
    fetchImplementation: async (_u, init) => {
      body = String(init?.body)
      const response = { status: 'completed', output: [] }
      return stream ? new Response(`data: ${JSON.stringify({ type: 'response.completed', response })}\n\n`, { headers: { 'Content-Type': 'text/event-stream' } }) : Response.json(response)
    },
  })
  const messages: ChatMessage[] = [...HISTORY, { role: 'user', content: [{ type: 'image_url', image_url: { url: URL } }] }]
  const request = { model: 'openai/vlm', messages }
  if (stream) { for await (const _ of client.stream(request)) { /* drain */ } }
  else await client.complete(request)
  expect(body).toContain('Screen capture: 800 x 600')
  expect(body).not.toContain(B64)
  expect(body.split(JSON.stringify(TEXT_ONLY_IMAGE_NOTE))).toHaveLength(3)
  expect(JSON.stringify(messages)).toContain(B64)
})

test('Responses API sends the summary as function_call_output and the image as an input_image user item', async () => {
  let payload: Record<string, unknown> | undefined
  const client = new ResponsesApiClient({
    providerName: 'openai', apiKey: 'k', baseUrl: 'https://example.invalid/v1',
    fetchImplementation: async (_u, init) => {
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return Response.json({ status: 'completed', output: [] })
    },
  })
  await client.complete({ model: 'openai/gpt-5.5', messages: HISTORY })
  const input = payload?.input as Record<string, unknown>[]
  expect(input.map(x => x.type ?? x.role)).toEqual(['user', 'function_call', 'function_call', 'function_call_output', 'function_call_output', 'user', 'assistant'])
  expect(input[3]).toEqual({ type: 'function_call_output', call_id: 'call_a', output: 'Screen capture: 800 x 600' })
  expect(input[5]).toEqual({ role: 'user', content: [
    { type: 'input_text', text: 'Screenshot attached by tool call call_a:' },
    { type: 'input_image', image_url: URL },
  ] })
  noBase64InToolOutputs(input)
})

test('Azure Responses sends the summary as function_call_output and the image as an input_image user item', async () => {
  let payload: Record<string, unknown> = {}
  const client = new AzureOpenAiClient({
    resourceName: 'my-res', apiKey: 'az-key', deploymentName: 'prod-gpt4o',
    fetchImplementation: async (_u, init) => {
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return new Response(`data: ${JSON.stringify({ type: 'response.completed', response: { status: 'completed' } })}\n\n`, { headers: { 'Content-Type': 'text/event-stream' } })
    },
  }, {})
  for await (const _ of client.stream({ model: 'gpt-4o', messages: HISTORY })) { /* drain */ }
  const input = payload.input as Record<string, unknown>[]
  expect(input.map(x => x.type ?? x.role)).toEqual(['user', 'function_call', 'function_call', 'function_call_output', 'function_call_output', 'user', 'assistant'])
  expect(input[3]).toEqual({ type: 'function_call_output', call_id: 'call_a', output: 'Screen capture: 800 x 600' })
  expect(input[5]).toEqual({ role: 'user', content: [
    { type: 'input_text', text: 'Screenshot attached by tool call call_a:' },
    { type: 'input_image', image_url: URL },
  ] })
  noBase64InToolOutputs(input)
})

test('trailing screenshot result still gets its image message, and plain tool results are untouched', () => {
  const tail = HISTORY.slice(0, 3)
  const wire = messagesToOpenAi(tail)
  expect(wire.map(m => m.role)).toEqual(['user', 'assistant', 'tool', 'user'])
  expect(wire[2]?.content).toBe('Screen capture: 800 x 600')
  const plain = [{ role: 'tool', tool_call_id: 'x', content: 'plain' }] as const
  expect(splitScreenshotToolMessages(plain)).toEqual([...plain])
  const superseded = [{ role: 'tool', tool_call_id: 'x', content: '[screenshot omitted: 10 bytes, 800x600]' }] as const
  expect(splitScreenshotToolMessages(superseded)).toEqual([...superseded])
})

test('Gemini and Vertex send a screenshot result as summary text in functionResponse plus an inlineData part after the responses', async () => {
  const { messagesToGemini } = await import('../src/llms/gemini.js')
  const { vertexContentsFromMessages } = await import('../src/llms/vertex.js')
  type Part = Record<string, unknown>
  const check = (contents: readonly { role: string; parts: readonly Part[] }[]): void => {
    expect(JSON.stringify(contents.flatMap(c => c.parts.filter(p => p.functionResponse !== undefined)))).not.toContain(B64)
    const turn = contents.find(c => c.parts.some(p => p.functionResponse !== undefined))!
    const kinds = turn.parts.map(p => (p.functionResponse ? 'fr' : p.inlineData ? 'img' : 'other'))
    expect(kinds).toEqual(['fr', 'fr', 'img'])
    expect(turn.parts[2]).toEqual({ inlineData: { mimeType: 'image/png', data: B64 } })
    const shot = turn.parts[0]!.functionResponse as { response: { output: string } }
    expect(shot.response.output).toContain('Screen capture: 800 x 600')
    expect((turn.parts[1]!.functionResponse as { response: { output: string } }).response.output).toBe('file body')
  }
  const gemini = messagesToGemini(HISTORY).contents as unknown as { role: string; parts: Part[] }[]
  check(gemini)
  expect(JSON.stringify(messagesToGemini(HISTORY))).toBe(JSON.stringify(messagesToGemini(HISTORY)))
  check(vertexContentsFromMessages(HISTORY, 'gemini-2.5-flash') as unknown as { role: string; parts: Part[] }[])
  // A trailing screenshot run still flushes its image.
  const trailing = vertexContentsFromMessages(HISTORY.slice(0, 4), 'gemini-2.5-flash') as unknown as { role: string; parts: Part[] }[]
  expect(trailing.at(-1)!.parts.at(-1)).toEqual({ inlineData: { mimeType: 'image/png', data: B64 } })
})


test('Bedrock sends a screenshot tool result as summary text plus a raw-bytes image block; plain results are unchanged', async () => {
  const { buildBedrockConverseInput, resolveBedrockModel } = await import('../src/llms/bedrock.js')
  const req = { model: 'amazon-bedrock/anthropic.claude-opus-4-1-20250805-v1:0', messages: HISTORY, maxTokens: 1024 }
  const build = () => buildBedrockConverseInput(req, { env: {}, model: resolveBedrockModel(req, {}) })
  const input = build()
  type Block = Record<string, unknown>
  const results = (input.messages as { content: Block[] }[]).flatMap(m => m.content).flatMap(b => (b.toolResult ? [b.toolResult as { toolUseId: string; content: Block[] }] : []))
  expect(results.map(r => r.toolUseId)).toEqual(['call_a', 'call_b'])
  const [shot, plain] = results
  expect(shot!.content).toHaveLength(2)
  expect(String(shot!.content[0]!.text)).toContain('Screen capture: 800 x 600')
  const image = shot!.content[1]!.image as { format: string; source: { bytes: Uint8Array } }
  expect(image.format).toBe('png')
  expect(Buffer.from(image.source.bytes).toString('base64')).toBe(B64)
  expect(plain!.content).toEqual([{ text: 'file body' }])
  for (const r of results) for (const b of r.content) if (typeof b.text === 'string') { expect(b.text).not.toContain(B64); expect(b.text).not.toContain('_multimodal') }
  expect(JSON.stringify(build())).toBe(JSON.stringify(input))
})

