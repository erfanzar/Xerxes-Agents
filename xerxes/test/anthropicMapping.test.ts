// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { AnthropicMessagesClient } from '../src/llms/anthropic.js'
import { joinSystemSegments } from '../src/streaming/promptCaching.js'

const daemonSegments = (memory: string) => [
  { name: 'bootstrap', text: 'Bootstrap contract.' },
  { name: 'agent', text: 'Agent instructions.' },
  { name: 'memory', text: memory, volatile: true },
  { name: 'workspace-addendum', text: 'Workspace is trusted.' },
] as const

async function capturedSystem(systemPrompt: string, options: { readonly promptCaching?: boolean } = {}) {
  let payload: Record<string, unknown> | undefined
  const client = new AnthropicMessagesClient({
    apiKey: 'test-key',
    ...(options.promptCaching === undefined ? {} : { promptCaching: options.promptCaching }),
    fetchImplementation: async (_i, init) => {
      payload = JSON.parse(String(init?.body)) as Record<string, unknown>
      return new Response('data: {"type":"message_stop"}\n\ndata: [DONE]\n\n', { headers: { 'Content-Type': 'text/event-stream' } })
    },
  })
  for await (const _ of client.stream({ model: 'claude-sonnet-4-6', messages: [{ role: 'system', content: systemPrompt }, { role: 'user', content: 'Go.' }] })) void _
  return payload?.system
}

test('Anthropic puts the cache breakpoint after the stable sources of a segmented prompt', async () => {
  const first = await capturedSystem(joinSystemSegments(daemonSegments('Recalled: prefer bun test.')))
  const second = await capturedSystem(joinSystemSegments(daemonSegments('Recalled: prefer bun test.\nAnd more.')))
  expect(first).toEqual([
    { type: 'text', text: 'Bootstrap contract.\n\nAgent instructions.\n\nWorkspace is trusted.', cache_control: { type: 'ephemeral' } },
    { type: 'text', text: '\n\nRecalled: prefer bun test.' },
  ])
  if (!Array.isArray(first) || !Array.isArray(second)) throw new Error('expected system block arrays')
  expect(second[0]).toEqual(first[0])
})

test('Anthropic keeps the whole-string breakpoint for prompts assembled without segments', async () => {
  expect(await capturedSystem('Bootstrap contract.\n\nRecalled: prefer bun test.')).toEqual([
    { type: 'text', text: 'Bootstrap contract.\n\nRecalled: prefer bun test.', cache_control: { type: 'ephemeral' } },
  ])
})

test('Anthropic omits cache markers entirely when prompt caching is disabled', async () => {
  const system = joinSystemSegments(daemonSegments('Recalled: prefer bun test.'))
  expect(await capturedSystem(system, { promptCaching: false })).toBe(system)
})
