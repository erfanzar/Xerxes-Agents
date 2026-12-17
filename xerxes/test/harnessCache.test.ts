// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { AnthropicMessagesClient } from '../src/llms/anthropic.js'
import { ResponsesApiClient, type CompletionRequest, type FetchImplementation } from '../src/llms/client.js'
import type { ChatMessage } from '../src/types/messages.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'

const TOOLS: ToolDefinition[] = ['ReadFile', 'GrepTool', 'exec_command'].map(name => ({
  type: 'function', function: { name, description: `${name} tool`, parameters: { type: 'object', properties: { file_path: { type: 'string' } } } },
}))
const SEGMENTS = [{ name: 'bootstrap', text: 'You are Xerxes.' }, { name: 'agent', text: 'Be careful.' }]
const SYSTEM = SEGMENTS.map(s => s.text).join('\n\n')
const turnContext = (n: number) => `<turn-context>\nturn ${n}, date 2026-12-${10 + n}\n</turn-context>\n\n`

/** Three tool-using turns; turn N adds `width` parallel tool results. */
function transcript(turns: number, width = 1): ChatMessage[] {
  const out: ChatMessage[] = [{ role: 'system', content: SYSTEM }]
  for (let t = 1; t <= turns; t++) {
    out.push({ role: 'user', content: `${turnContext(t)}task ${t}` })
    const calls = Array.from({ length: t === turns ? width : 1 }, (_, i) => ({ id: `c${t}_${i}`, type: 'function' as const, function: { name: 'ReadFile', arguments: { file_path: `f${i}.ts` } } }))
    out.push({ role: 'assistant', content: '', tool_calls: calls })
    for (const c of calls) out.push({ role: 'tool', tool_call_id: c.id, name: 'ReadFile', content: `body of ${c.id}` })
  }
  return out
}

async function anthropicPayload(messages: ChatMessage[]): Promise<Record<string, unknown>> {
  let body: Record<string, unknown> = {}
  const fetchImplementation: FetchImplementation = async (_u, init) => {
    body = JSON.parse(String(init?.body)) as Record<string, unknown>
    return new Response('data: {"type":"message_stop"}\n\n', { headers: { 'content-type': 'text/event-stream' } })
  }
  const client = new AnthropicMessagesClient({ apiKey: 'k', baseUrl: 'https://anthropic.invalid', fetchImplementation })
  for await (const _ of client.stream({ model: 'claude-sonnet-4-20250514', messages, tools: TOOLS, systemSegments: SEGMENTS })) { /* drain */ }
  return body
}

type Block = Record<string, unknown>
const conversationBlocks = (payload: Record<string, unknown>): Block[] =>
  (payload.messages as { content: string | Block[] }[]).flatMap(m => typeof m.content === 'string' ? [{ type: 'text', text: m.content }] : m.content)
const marked = (blocks: readonly Block[]): number[] => blocks.flatMap((b, i) => b.cache_control ? [i] : [])

test('Anthropic: tools, system and the rolling conversation each carry one breakpoint; nothing per-turn sits in the cached prefix', async () => {
  const p = await anthropicPayload(transcript(3))
  const tools = p.tools as Block[]
  expect(marked(tools)).toEqual([tools.length - 1])
  const system = p.system as Block[]
  expect(system).toHaveLength(1)
  expect(system[0]?.cache_control).toBeDefined()
  expect(system[0]?.text).toBe(SYSTEM)
  // Per-turn context rides in the user message, never in tools or system.
  expect(JSON.stringify([p.tools, p.system])).not.toContain('turn-context')
  const blocks = conversationBlocks(p)
  // Two conversation marks: the rolling last block and the previous request's end.
  expect(marked(blocks)).toHaveLength(2)
  expect(marked(blocks).at(-1)).toBe(blocks.length - 1)
  // All 4 allowed breakpoints are used, never more.
  expect(JSON.stringify(p).split('"cache_control"').length - 1).toBe(4)
})

test('Anthropic: the system prefix is byte-identical across turns, and each turn only extends the conversation', async () => {
  const one = await anthropicPayload(transcript(1)), three = await anthropicPayload(transcript(3))
  expect(JSON.stringify(three.system)).toBe(JSON.stringify(one.system))
  expect(JSON.stringify(three.tools)).toBe(JSON.stringify(one.tools))
  const strip = (b: Block) => { const { cache_control: _c, ...rest } = b; return rest }
  const a = conversationBlocks(one).map(strip), b = conversationBlocks(three).map(strip)
  expect(b.slice(0, a.length)).toEqual(a)
})

test('Anthropic: a step wider than the 20-block lookback can still reach the previous request cache point', async () => {
  // Previous request ends after turn 2; the next request adds a user turn, one assistant turn and 25 tool results.
  const before = conversationBlocks(await anthropicPayload(transcript(2)))
  const after = conversationBlocks(await anthropicPayload(transcript(3, 25)))
  const prevEnd = before.length - 1
  // The rolling mark alone is more than 20 blocks past the previous end...
  expect(after.length - 1 - prevEnd).toBeGreaterThan(20)
  // ...but a second mark sits at or within 20 blocks after it, so the lookup reaches the cached prefix.
  expect(marked(after).some(i => i >= prevEnd && i - prevEnd <= 20)).toBe(true)
})

test('Anthropic: breakpoints never exceed 4, and a history with no assistant turn gets only the rolling mark', async () => {
  for (const [turns, width] of [[1, 1], [2, 1], [6, 30]] as const) {
    const p = await anthropicPayload(transcript(turns, width))
    expect(JSON.stringify(p).split('"cache_control"').length - 1).toBeLessThanOrEqual(4)
    expect(marked(conversationBlocks(p)).length).toBeLessThanOrEqual(2)
  }
  const first = await anthropicPayload([{ role: 'system', content: SYSTEM }, { role: 'user', content: 'hi' }])
  expect(marked(conversationBlocks(first))).toEqual([0])
})

test('OpenAI Responses: prompt_cache_key is stable across turns of one session and independent of per-turn text', async () => {
  const bodies: Record<string, unknown>[] = []
  const client = new ResponsesApiClient({
    providerName: 'openai', apiKey: 'k', baseUrl: 'https://openai.invalid/v1',
    fetchImplementation: async (_u, init) => {
      bodies.push(JSON.parse(String(init?.body)) as Record<string, unknown>)
      return new Response(`data: ${JSON.stringify({ type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 1, output_tokens: 1 } } })}\n\n`, { headers: { 'content-type': 'text/event-stream' } })
    },
  })
  const req = (messages: ChatMessage[], sessionId?: string): CompletionRequest => ({ model: 'gpt-4o', messages, tools: TOOLS, systemSegments: SEGMENTS, ...(sessionId ? { sessionId } : {}) })
  for (const r of [req(transcript(1)), req(transcript(3)), req(transcript(1), 's-1'), req(transcript(3), 's-1')]) {
    for await (const _ of client.stream(r)) { /* drain */ }
  }
  const keys = bodies.map(b => b.prompt_cache_key)
  expect(keys[0]).toBeString()
  expect(keys[1]).toBe(keys[0])
  expect(keys[2]).toBe('s-1')
  expect(keys[3]).toBe('s-1')
  expect(String(bodies[0]?.instructions)).not.toContain('turn-context')
})
