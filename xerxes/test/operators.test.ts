// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ValidationError } from '../src/core/errors.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import {
  BrowserManager, MAX_AGENT_TITLE_LENGTH, OperatorState, PlanStateManager, PtySessionManager,
  SpawnedAgentManager, UserPromptManager, createOperatorRuntimeConfig, type BrowserAdapter,
} from '../src/operators/index.js'
import type { JsonObject, ToolCall } from '../src/types/toolCalls.js'

const toolCall = (name: string, args: JsonObject): ToolCall => ({ id: crypto.randomUUID(), type: 'function', function: { name, arguments: args } })

test('plan manager snapshots revisions and retains a concise summary', () => {
  const mgr = new PlanStateManager({ now: () => new Date('2026-07-13T10:00:00.000Z') })
  expect(mgr.summary()).toBe('No plan')
  expect(mgr.update('Ship the port', [{ step: 'inventory', status: 'completed' }, { step: 'implement', status: 'in_progress' }])).toEqual({
    explanation: 'Ship the port', revision: 1, updatedAt: '2026-07-13T10:00:00.000Z',
    steps: [{ step: 'inventory', status: 'completed' }, { step: 'implement', status: 'in_progress' }],
  })
  expect(mgr.summary()).toBe('completed:inventory, in_progress:implement')
})

test('user prompt manager resolves numbered choices and rejects disallowed freeform input', async () => {
  const mgr = new UserPromptManager({ idFactory: () => 'question-1' })
  const res = mgr.request({ question: 'Pick one', options: ['first', 'second'], allowFreeform: false })
  expect(mgr.getPending()).toMatchObject({ requestId: 'question-1', question: 'Pick one' })
  expect(() => mgr.answer('other')).toThrow('Choose one of the listed options')
  expect(mgr.answer('2')).toEqual({
    requestId: 'question-1', question: 'Pick one', answer: 'second', rawInput: '2',
    selectedOption: { label: 'second', value: 'second' }, usedFreeform: false,
  })
  await expect(res).resolves.toMatchObject({ answer: 'second', selectedOption: { value: 'second' } })
  expect(mgr.hasPending()).toBeFalse()
})

test('spawned agents execute queued input sequentially and expose a stable lifecycle snapshot', async () => {
  const received: string[] = []
  const mgr = new SpawnedAgentManager({
    idFactory: () => 'worker',
    runner: async req => { received.push(req.input); await Bun.sleep(5); return { content: req.input.toUpperCase() } },
  })
  expect((await mgr.spawn({ message: 'first' })).status).toBe('running')
  await mgr.sendInput('worker', { message: 'second' })
  const settled = await mgr.wait(['worker'], 1_000)
  expect(received).toEqual(['first', 'second'])
  expect(settled.pending).toEqual([])
  expect(settled.completed[0]).toMatchObject({ id: 'worker', status: 'completed', lastInput: 'second', lastOutput: 'SECOND', queueSize: 0 })
})

test('spawned-agent titles normalize to one concise line and shorten oversized input', async () => {
  let nextId = 0
  const seen: Array<string | undefined> = []
  const mgr = new SpawnedAgentManager({
    idFactory: () => `worker-${++nextId}`,
    runner: async req => { seen.push(req.agent.title); return { content: 'done' } },
  })
  const spawned = await mgr.spawn({ message: 'inspect runtime', title: '  Inspect\n  runtime  ' })
  await mgr.wait([spawned.id], 1_000)
  expect(spawned.title).toBe('Inspect runtime')
  expect(seen).toEqual(['Inspect runtime'])
  const long = await mgr.spawn({ message: 'too long', title: 'Design: fold DeepSeek DSpark into modules/dspark and route attention' })
  await mgr.wait([long.id], 1_000)
  expect([...long.title]).toHaveLength(MAX_AGENT_TITLE_LENGTH)
  expect(long.title).toEndWith('…')
  expect(long.title).toStartWith('Design: fold DeepSeek DSpark')
})

test.skipIf(process.platform === 'win32')('Bun PTY sessions preserve terminal output across a bounded first read', async () => {
  const mgr = new PtySessionManager()
  const res = await mgr.createSession('printf terminal-ready', { shell: Bun.which('sh') ?? '/bin/sh', login: false, yieldTimeMs: 1_000, maxOutputChars: 1_000 })
  try {
    expect(res.stdout).toContain('terminal-ready')
    expect(mgr.listSessions()).toHaveLength(1)
  } finally { await mgr.close(res.sessionId) }
})

test('browser manager delegates only public navigation to its adapter and tracks links', async () => {
  const adapter: BrowserAdapter = {
    open: async r => ({ ...(r.refId === undefined ? {} : { refId: r.refId }), url: r.url ?? 'https://example.com/next', title: 'Example', contentPreview: 'example body', links: [{ url: 'https://example.com/next' }] }),
    click: async r => ({ refId: r.refId, url: 'https://example.com/clicked', title: 'Clicked' }),
    find: async (refId, pattern) => ({ refId, pattern, matchCount: 1, matches: [pattern] }),
    screenshot: async (refId, o) => ({ refId, path: o.path ?? '/tmp/page.png', fullPage: o.fullPage }),
  }
  const mgr = new BrowserManager({ adapter })
  const first = await mgr.open({ url: 'https://example.com' })
  expect(first.links).toEqual([{ id: 0, url: 'https://example.com/next' }])
  expect((await mgr.click(first.refId, { linkId: 0 })).url).toBe('https://example.com/next')
  await expect(mgr.open({ url: 'http://127.0.0.1/private' })).rejects.toBeInstanceOf(ValidationError)
})

test('operator state replaces provisional process tooling and exposes only configured capabilities', async () => {
  const reg = new ToolRegistry()
  reg.register({ type: 'function', function: { name: 'exec_command', description: 'provisional', parameters: { type: 'object' } } }, () => 'provisional')
  const state = new OperatorState({ config: createOperatorRuntimeConfig({ enabled: true, powerToolsEnabled: true }) })
  state.registerTools(reg)
  expect(JSON.parse(await reg.execute(toolCall('update_plan', { explanation: 'Port operators', plan: [{ step: 'implement', status: 'in_progress' }] }), { metadata: {} }))).toEqual({
    explanation: 'Port operators', revision: 1, updated_at: expect.any(String), steps: [{ step: 'implement', status: 'in_progress' }],
  })
  expect(reg.definitions().find(t => t.function.name === 'exec_command')?.function.description).toContain('persistent PTY')
  state.setPowerToolsEnabled(false)
  expect(state.toolDefinitions().map(t => t.function.name)).not.toContain('exec_command')
  expect(state.toolDefinitions().map(t => t.function.name)).toContain('update_plan')
  expect(reg.definitions().map(t => t.function.name)).not.toContain('exec_command')
  state.setPowerToolsEnabled(true)
  expect(reg.definitions().map(t => t.function.name)).toContain('exec_command')
  await state.close()
})
