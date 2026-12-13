// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import type { CompletionRequest } from '../src/llms/client.js'
import { GeminiClient } from '../src/llms/gemini.js'

const REQ: CompletionRequest = { model: 'gemini-2.5-flash', messages: [{ role: 'user', content: 'hello' }] }
const OK_EVENT = { candidates: [{ content: { parts: [{ text: 'answer' }] }, finishReason: 'STOP' }] }
const sseResp = (event: Record<string, unknown>) =>
  new Response(`data: ${JSON.stringify(event)}\n\ndata: [DONE]\n\n`, { headers: { 'Content-Type': 'text/event-stream' } })

async function captureBody(req: CompletionRequest, mode: 'complete' | 'stream' = 'complete') {
  let payload: Record<string, unknown> | undefined
  const client = new GeminiClient({
    apiKey: 'test-key', baseUrl: 'https://gemini.test/v1beta',
    fetchImplementation: async (_i, init) => {
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return mode === 'stream' ? sseResp(OK_EVENT) : Response.json(OK_EVENT)
    },
  })
  if (mode === 'stream') { for await (const _ of client.stream(req)) void _ }
  else await client.complete(req)
  return payload
}

test('Gemini maps a neutral thinking budget to native thinkingConfig for completion', async () => {
  expect(await captureBody({ ...REQ, thinking: { budgetTokens: 4_000, effort: 'medium' } })).toEqual({
    contents: [{ role: 'user', parts: [{ text: 'hello' }] }],
    generationConfig: { thinkingConfig: { thinkingBudget: 4_000, includeThoughts: true } },
  })
})

test('Gemini gives an effort-only neutral thinking request the project default budget', async () => {
  expect(await captureBody({ ...REQ, thinking: { effort: 'high' } }, 'stream')).toEqual({
    contents: [{ role: 'user', parts: [{ text: 'hello' }] }],
    generationConfig: { thinkingConfig: { thinkingBudget: 10_000, includeThoughts: true } },
  })
})

test('Gemini 3 uses thinkingLevel instead of the legacy token budget', async () => {
  expect(await captureBody({ ...REQ, model: 'gemini-3-pro', thinking: { effort: 'medium', budgetTokens: 4_000 } })).toEqual({
    contents: [{ role: 'user', parts: [{ text: 'hello' }] }],
    generationConfig: { thinkingConfig: { thinkingLevel: 'MEDIUM', includeThoughts: true } },
  })
})

test('Gemini omits thinkingConfig when neutral thinking is not requested', async () => {
  expect(await captureBody(REQ)).toEqual({ contents: [{ role: 'user', parts: [{ text: 'hello' }] }] })
})

test('Gemini legacy family maps an explicit off directive to a zero thinking budget', async () => {
  expect(await captureBody({ ...REQ, thinking: { effort: 'off' } })).toEqual({
    contents: [{ role: 'user', parts: [{ text: 'hello' }] }],
    generationConfig: { thinkingConfig: { thinkingBudget: 0, includeThoughts: false } },
  })
})

test.each(['SAFETY', 'RECITATION', 'BLOCKLIST', 'PROHIBITED_CONTENT', 'SPII', 'MALFORMED_FUNCTION_CALL', 'UNEXPECTED_TOOL_CALL', 'TOO_MANY_TOOL_CALLS', 'IMAGE_OTHER', 'UNRECOGNIZED_PROVIDER_FINISH'])(
  'Gemini blocked or unknown finish reason %s fails both completion and stream', async finishReason => {
    const event = { candidates: [{ content: { parts: [] }, finishReason }] }
    const complete = new GeminiClient({ apiKey: 'test-key', fetchImplementation: async () => Response.json(event) })
    await expect(complete.complete(REQ)).rejects.toThrow(`provider stopped with: ${finishReason}`)
    const stream = new GeminiClient({ apiKey: 'test-key', fetchImplementation: async () => sseResp(event) })
    await expect((async () => { for await (const _ of stream.stream(REQ)) void _ })()).rejects.toThrow(`provider stopped with: ${finishReason}`)
  },
)

test('Gemini output-limit finishes remain successful length deltas', async () => {
  const event = { candidates: [{ content: { parts: [{ text: 'partial' }] }, finishReason: 'MAX_TOKENS' }] }
  expect(await new GeminiClient({ apiKey: 'test-key', fetchImplementation: async () => Response.json(event) }).complete(REQ))
    .toMatchObject({ content: 'partial', finishReason: 'length' })
  const events = []
  for await (const d of new GeminiClient({ apiKey: 'test-key', fetchImplementation: async () => sseResp(event) }).stream(REQ)) events.push(d)
  expect(events).toEqual([{ content: 'partial', finishReason: 'length' }])
})

test('Gemini blocked prompt is refused even if a candidate is also present', async () => {
  const client = new GeminiClient({
    apiKey: 'test-key',
    fetchImplementation: async () => Response.json({
      promptFeedback: { blockReason: 'PROHIBITED_CONTENT' },
      candidates: [{ content: { parts: [{ text: 'blocked' }] }, finishReason: 'STOP' }],
    }),
  })
  await expect(client.complete(REQ)).rejects.toThrow('provider blocked prompt with: PROHIBITED_CONTENT')
})
