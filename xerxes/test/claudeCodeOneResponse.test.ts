// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ClaudeCodeClient, claudeCodeEnvironment, claudeCodeToolProtocol, FunctionCallExtractor, type ClaudeCodeLauncher } from '../src/llms/claudeCode.js'
import type { LlmDelta } from '../src/llms/client.js'

const ev = (inner: Record<string, unknown>) => JSON.stringify({ type: 'stream_event', event: inner })
const text = (v: string) => ev({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: v } })
const call = (offset: number) => `<function=read_file>{"path":"core.mm","offset":${offset}}</function>\n`
const response = (body: string[], stop_reason: string) => [
  ev({ type: 'message_start', message: { usage: { input_tokens: 2, cache_read_input_tokens: 400_000, output_tokens: 1 } } }),
  ...body.map(text),
  ev({ type: 'message_delta', delta: { stop_reason }, usage: { output_tokens: 32_000 } }),
  ev({ type: 'message_stop' }),
]

async function run(lines: string[]) {
  let killed = 0
  const launch: ClaudeCodeLauncher = () => ({
    lines: (async function* () { for (const l of lines) yield l })(),
    exited: Promise.resolve(0), stderr: Promise.resolve(''), kill: () => { killed += 1 },
  })
  const client = new ClaudeCodeClient({ executable: '/bin/claude', launch, workingDirectory: '/tmp', environment: { PATH: '/bin' } })
  const deltas: LlmDelta[] = []
  const tools = [{ type: 'function' as const, function: { name: 'read_file', description: 'Read', parameters: { type: 'object', properties: { path: { type: 'string' }, offset: { type: 'number' } } } } }]
  for await (const d of client.stream({ model: 'claude-code/opus', messages: [{ role: 'user', content: 'read it' }], tools })) deltas.push(d)
  return { deltas, killed }
}

test("a response cut at the output limit is not extended by Claude Code's automatic continuation", async () => {
  const first = response(['Reading the file.\n', call(0), call(40), '<function=read_file>{"path":"core.mm","off'], 'max_tokens')
  const continuation = response([call(80), call(120), call(160)], 'max_tokens')
  const { deltas, killed } = await run([...first, ...continuation, JSON.stringify({ type: 'result', is_error: false, usage: { input_tokens: 6, output_tokens: 135_461 } })])
  expect(deltas.flatMap(d => d.toolCalls ?? []).map(c => c.function.arguments)).toEqual([{ path: 'core.mm', offset: 0 }, { path: 'core.mm', offset: 40 }])
  expect(killed).toBeGreaterThan(0)
  expect(deltas.find(d => d.usage)?.usage?.outputTokens).toBe(32_000)
})

test('a single complete response is read to its end as before', async () => {
  const { deltas } = await run([...response(['Two reads.\n', call(0), call(40)], 'end_turn'), JSON.stringify({ type: 'result', is_error: false, usage: { input_tokens: 2, output_tokens: 90 } })])
  expect(deltas.flatMap(d => d.toolCalls ?? [])).toHaveLength(2)
  expect(deltas.find(d => d.usage)?.usage?.outputTokens).toBe(90)
})

test("the call block's close ends the reply, as the API's stop sequence would", () => {
  const extractor = new FunctionCallExtractor()
  const visible = extractor.push(`Pinning the dylib, then reading.\n<tool_calls>\n${call(0)}${call(40)}</tool_calls>\n${call(80)}${call(120)}`)
  expect(extractor.done).toBe(true)
  expect(extractor.calls.map(c => c.arguments)).toEqual([{ path: 'core.mm', offset: 0 }, { path: 'core.mm', offset: 40 }])
  expect(visible.trim()).toBe('Pinning the dylib, then reading.')
})

test('the block close stops a live run at once, and calls without a block still work', async () => {
  const res = JSON.stringify({ type: 'result', is_error: false, usage: { input_tokens: 2, output_tokens: 50 } })
  const { deltas, killed } = await run([...response(['Reading.\n<tool_calls>\n', call(0), '</tool_calls>\n', call(40), call(80)], 'end_turn'), res])
  expect(deltas.flatMap(d => d.toolCalls ?? []).map(c => c.function.arguments)).toEqual([{ path: 'core.mm', offset: 0 }])
  expect(killed).toBeGreaterThan(0)
  const plain = await run([...response(['Reading.\n', call(0), call(40)], 'end_turn'), res])
  expect(plain.deltas.flatMap(d => d.toolCalls ?? [])).toHaveLength(2)
})

test('the protocol asks for one closed block of calls', () => {
  const protocol = claudeCodeToolProtocol([{ type: 'function', function: { name: 'read_file', description: 'Read', parameters: { type: 'object', properties: {} } } }], 'auto')
  expect(protocol).toContain('<tool_calls>\n<function=TOOL_NAME>')
  expect(protocol).toContain('</tool_calls>\nThe arguments are one JSON object. Put every call this step needs in that one block; closing it ends your reply.')
})

test('with thinking on, a small reply cap does not starve the model: its own reported limit stands', () => {
  const cap = (maxTokens: number | undefined, thinkingOff: boolean, limit?: number) => claudeCodeEnvironment({}, maxTokens, thinkingOff, limit).CLAUDE_CODE_MAX_OUTPUT_TOKENS
  expect(cap(2_048, false, 32_000)).toBe('32000')
  expect(cap(2_048, false)).toBeUndefined()
  expect(cap(64_000, false, 32_000)).toBe('64000')
  expect(cap(2_048, true, 32_000)).toBe('2048')
  expect(cap(undefined, false, 32_000)).toBeUndefined()
})
