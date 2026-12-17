// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, describe, expect, spyOn, test } from 'bun:test'
import { mkdir, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { BUILTIN_AGENTS, type AgentDefinition } from '../src/agents/definitions.js'
import { ProfileStore } from '../src/bridge/profiles.js'
import { InMemoryDaemonRuntime, type DaemonSession, type TurnRunner } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { createNativeSubagentHost } from '../src/daemon/subagentHost.js'
import { DaemonSubagentEventBus } from '../src/daemon/subagentEvents.js'
import { DaemonSwarmHost } from '../src/daemon/swarmHost.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import { GoogleAccounts } from '../src/mcp/googleAccounts.js'
import {
  GOOGLE_DATA_METADATA_KEY, GOOGLE_DELEGATION_REFUSAL, GOOGLE_FORK_REFUSAL, GOOGLE_INELIGIBLE_REFUSAL, GOOGLE_SIDE_QUESTION_NOTICE,
  GOOGLE_TOOL_NAMES, gatedGoogleRequest, runAsDelegate, transcriptHasGoogleData,
} from '../src/mcp/googleIsolation.js'
import { registerGoogleTools, type GoogleRequest } from '../src/mcp/googleTools.js'
import { createRunTurnWorkerRunner, SwarmManager } from '../src/swarm/index.js'
import type { JsonObject, ToolCall } from '../src/types/toolCalls.js'
import { InMemoryDaemonClient } from './support/daemonHarness.js'

// Synthetic canaries only: no real account, mailbox or calendar data is used anywhere in this file.
const MAIL = 'CANARY-GMAIL-BODY-7f3a91', SUBJECT = 'CANARY-SUBJECT-2c55', EVENT = 'CANARY-CALENDAR-9d10', PROSE = 'CANARY-PARAPHRASE-41bb'
const CANARIES = [MAIL, SUBJECT, EVENT, PROSE]
const start = '2026-12-15T10:00:00Z', end = '2026-12-15T11:00:00Z'

function fakeGoogle() {
  const calls: { service: string; path: string; sessionId: string | undefined }[] = []
  const request: GoogleRequest = async (service, path, _init, sessionId) => {
    calls.push({ service, path, sessionId })
    if (path.startsWith('/messages?')) return { messages: [{ id: 'msg1', threadId: 'thr1' }] }
    if (path.startsWith('/messages/')) {
      return { id: 'msg1', threadId: 'thr1', snippet: MAIL, payload: { mimeType: 'text/plain', headers: [{ name: 'Subject', value: SUBJECT }],
        body: { data: Buffer.from(MAIL).toString('base64url') } } }
    }
    return { items: [{ id: 'evt1', summary: EVENT, start: { dateTime: start }, end: { dateTime: end } }] }
  }
  return { calls, request }
}

const call = (name: string, args: JsonObject, id = `call-${name}`): ToolCall => ({ id, type: 'function', function: { name, arguments: args } })
const READ_CALLS: readonly [string, JsonObject][] = [['gmail_search', { query: 'from:x' }], ['gmail_read', { id: 'msg1' }], ['calendar_list', { start, end }]]
const leaks = (text: string): string[] => CANARIES.filter(c => text.includes(c))

let logged: string[] = []
let spies: { mockRestore(): void }[] = []
beforeEach(() => {
  logged = []
  spies = (['log', 'info', 'warn', 'error', 'debug'] as const).map(level =>
    spyOn(console, level).mockImplementation((...args: unknown[]) => { logged.push(args.map(String).join(' ')) }))
})
afterEach(() => { for (const spy of spies) spy.mockRestore() })

describe('Google tool isolation (offline, synthetic canaries)', () => {
  test('GOOGLE_TOOL_NAMES is exactly the registered Google surface', () => {
    const registry = new ToolRegistry()
    registerGoogleTools(registry, async () => { throw new Error('not called') })
    expect(new Set(registry.definitions().map(d => d.function.name))).toEqual(new Set(GOOGLE_TOOL_NAMES))
  })

  test('parent positive control: the main agent reads Gmail and Calendar and marks the history', async () => {
    const google = fakeGoogle(), registry = new ToolRegistry()
    registerGoogleTools(registry, google.request)
    const metadata: Record<string, unknown> = {}
    const outputs: string[] = []
    for (const [name, args] of READ_CALLS) outputs.push(JSON.stringify(await registry.get(name)!(args, { metadata, sessionId: 'parent' })))
    expect(google.calls.map(c => c.sessionId)).toEqual(['parent', 'parent', 'parent'])
    expect(outputs.join('\n')).toContain(MAIL)
    expect(outputs.join('\n')).toContain(EVENT)
    expect(metadata[GOOGLE_DATA_METADATA_KEY]).toBe(true)
  })

  test('cached handlers and inherited parent session IDs are refused inside every delegated scope before any request', async () => {
    const google = fakeGoogle(), registry = new ToolRegistry()
    registerGoogleTools(registry, google.request)
    const cached = new Map(READ_CALLS.map(([name]) => [name, registry.get(name)!]))
    for (const kind of ['subagent', 'resumed-subagent', 'swarm-worker', 'side-question'] as const) {
      for (const [name, args] of READ_CALLS) {
        const metadata: Record<string, unknown> = {}
        // Inherited auth: the parent's own session id, as the swarm host rewrite would supply.
        const attempt = runAsDelegate(kind, () => Promise.resolve().then(() => cached.get(name)!(args, { metadata, sessionId: 'parent' })))
        const error = await attempt.then(() => undefined, (e: unknown) => e)
        expect(error).toBeInstanceOf(Error)
        expect((error as Error).message).toBe(GOOGLE_DELEGATION_REFUSAL)
        expect(metadata[GOOGLE_DATA_METADATA_KEY]).toBeUndefined()
      }
    }
    for (const metadata of [{ swarmWorkerSessionId: 'p:swarm:w' }, { swarmMember: 'w' }, { sideQuestion: true }, { session_kind: 'subagent' }, { parent_session_id: 'p' }]) {
      await expect(Promise.resolve().then(() => registry.get('gmail_search')!({ query: 'x' }, { metadata, sessionId: 'parent' }))).rejects.toThrow(GOOGLE_DELEGATION_REFUSAL)
    }
    // Refusal precedes argument parsing: invalid arguments still get the fixed literal, never an echo.
    await expect(runAsDelegate('subagent', () => Promise.resolve().then(() => registry.get('gmail_read')!({ id: `../${MAIL}` }, { metadata: {} })))).rejects.toThrow(GOOGLE_DELEGATION_REFUSAL)
    expect(google.calls).toHaveLength(0)
    expect(leaks(logged.join('\n'))).toEqual([])
  })

  test('daemon transport refuses delegates before the account, Keychain vault or network is touched', async () => {
    const vaultReads: string[] = [], fetches: string[] = []
    const accounts = new GoogleAccounts({
      vault: { async get(k) { vaultReads.push(k); return null }, async set() { throw new Error('no writes') }, async delete() { throw new Error('no deletes') } },
      async fetch(url) { fetches.push(String(url)); return new Response('{}') }, async open() { throw new Error('no browser') }, now: () => 1_000,
    })
    const gate = gatedGoogleRequest({ accounts, localOnly: () => false, eligible: () => true })
    await expect(runAsDelegate('swarm-worker', () => Promise.resolve().then(() => gate('gmail', '/messages?q=x', {}, 'parent')))).rejects.toThrow(GOOGLE_DELEGATION_REFUSAL)
    expect(vaultReads).toHaveLength(0)
    expect(fetches).toHaveLength(0)
    const ineligible = gatedGoogleRequest({ accounts, localOnly: () => false, eligible: () => false })
    await expect(Promise.resolve().then(() => ineligible('gmail', '/messages?q=x', {}, 'other'))).rejects.toThrow(GOOGLE_INELIGIBLE_REFUSAL)
    await expect(Promise.resolve().then(() => gate('gmail', '/messages?q=x', {}, undefined))).rejects.toThrow(GOOGLE_INELIGIBLE_REFUSAL)
    expect(vaultReads).toHaveLength(0)
    // Positive control: an eligible parent reaches the account (which then reads the empty fake vault).
    await gate('gmail', '/messages?q=x', {}, 'parent').catch(() => undefined)
    expect(vaultReads.length).toBeGreaterThan(0)
    expect(fetches).toHaveLength(0)
  })

  test('native subagents get no Google schemas and an attempted call reaches no provider or child context', async () => {
    const google = fakeGoogle(), registry = new ToolRegistry()
    registerGoogleTools(registry, google.request)
    const requests: string[] = [], offered: string[][] = []
    const llm: LlmClient = {
      async *stream(req: CompletionRequest): AsyncGenerator<LlmDelta> {
        requests.push(JSON.stringify(req)); offered.push((req.tools ?? []).map(t => t.function.name))
        if (!req.messages.some(m => m.role === 'tool')) yield { toolCalls: READ_CALLS.map(([name, args]) => call(name, args)) }
        else yield { content: 'Child finished.' }
      },
    }
    const host = createNativeSubagentHost({
      agentDefinitions: BUILTIN_AGENTS, cwd: process.cwd(), eventBus: new DaemonSubagentEventBus(), llm, model: 'test-model',
      permissionMode: 'accept-all', tools: registry.definitions(), toolExecutor: registry,
    })
    try {
      const task = await host.managerPort.spawn({ message: 'Summarize my inbox', promptProfile: 'coder', title: 'Inbox child' })
      const result = await host.managerPort.wait([task.id], 2_000)
      expect(result.completed).toHaveLength(1)
      expect(offered.length).toBeGreaterThan(0)
      for (const names of offered) expect(names.filter(n => GOOGLE_TOOL_NAMES.has(n))).toEqual([])
      expect(google.calls).toHaveLength(0)
      expect(leaks(requests.join('\n'))).toEqual([])
      expect(leaks(JSON.stringify(result))).toEqual([])
      expect(leaks(logged.join('\n'))).toEqual([])
    } finally { await host.manager.shutdown() }
  })

  test('resumed subagent sessions cannot list or call Google tools even when their toolsets name them', async () => {
    const google = fakeGoogle(), registry = new ToolRegistry()
    registerGoogleTools(registry, google.request)
    const offered: string[][] = [], requests: string[] = []
    const llm: LlmClient = {
      async *stream(req: CompletionRequest): AsyncGenerator<LlmDelta> {
        requests.push(JSON.stringify(req)); offered.push((req.tools ?? []).map(t => t.function.name))
        if (!req.messages.some(m => m.role === 'tool')) yield { toolCalls: [call('gmail_read', { id: 'msg1' })] }
        else yield { content: 'Resumed child finished.' }
      },
    }
    const reviewer: AgentDefinition = { name: 'reviewer', description: 'test', systemPrompt: 'Review.', model: '', tools: [], allowedTools: null, excludeTools: [], source: 'test', maxDepth: 3, isolation: '' }
    const runner = new AgentTurnRunner({
      agentDefinitions: new Map([[reviewer.name, reviewer]]), llm, model: 'gpt-4o', permissionMode: 'accept-all',
      tools: registry.definitions(), toolExecutor: registry,
    })
    const session: DaemonSession = {
      activeTurnId: '', agentId: 'reviewer', cancelRequested: false, cwd: process.cwd(), extra: {}, id: 'child-history-google', interactionMode: 'code',
      sessionKey: 'child-history-google', lastActive: 0, messages: [], model: '', planMode: false, status: 'working', thinkingContent: [], toolExecutions: [],
      totalInputTokens: 0, totalOutputTokens: 0, turnCount: 0, workspace: '/tmp/agents/reviewer',
      metadata: { session_kind: 'subagent', parent_session_id: 'parent', toolsets: [...GOOGLE_TOOL_NAMES] },
    }
    for await (const _ of runner.run(session, 'continue', new AbortController().signal)) { /* drain */ }
    for (const names of offered) expect(names.filter(n => GOOGLE_TOOL_NAMES.has(n))).toEqual([])
    expect(google.calls).toHaveLength(0)
    expect(leaks(requests.join('\n') + JSON.stringify(session.messages))).toEqual([])
  })

  test('swarm workers are refused even when a host registers Google tools and rewrites to the parent session', async () => {
    const root = await mkdtemp(join(tmpdir(), 'xerxes-google-swarm-')), workspace = join(root, 'workspace'), storage = join(root, 'storage')
    await mkdir(workspace, { recursive: true }); await mkdir(storage, { recursive: true })
    const google = fakeGoogle(), offered: string[][] = [], requests: string[] = []
    const llm: LlmClient = {
      async *stream(req: CompletionRequest): AsyncGenerator<LlmDelta> {
        requests.push(JSON.stringify(req)); offered.push((req.tools ?? []).map(t => t.function.name))
        if (!req.messages.some(m => m.role === 'tool')) yield { toolCalls: READ_CALLS.map(([name, args]) => call(name, args)) }
        else yield { content: 'Worker finished.' }
      },
    }
    const swarm = await SwarmManager.open({ sessionId: 'parent', workspaceDir: workspace, storageDir: storage })
    try {
      swarm.setWorkerRunner(createRunTurnWorkerRunner({
        llm,
        configureWorkerRegistry: ({ registry }) => {
          registerGoogleTools(registry, google.request)
          const raw = registry.execute.bind(registry)
          registry.execute = (c, ctx, signal) => raw(c, { ...ctx, sessionId: 'parent' }, signal)
        },
      }))
      await swarm.add({ name: 'mail-worker', brief: 'Read my mail' }); await swarm.waitForIdle()
      expect(offered.length).toBeGreaterThan(0)
      for (const names of offered) expect(names.filter(n => GOOGLE_TOOL_NAMES.has(n))).toEqual([])
      expect(google.calls).toHaveLength(0)
      expect(leaks(requests.join('\n') + JSON.stringify(swarm.getMemberHistory('mail-worker')))).toEqual([])
      expect(leaks(logged.join('\n'))).toEqual([])
    } finally { await swarm.dispose(); await rm(root, { recursive: true, force: true }) }
  })

  test('coordinator fork refuses a parent history holding Google data, including compacted marker-only history', async () => {
    const root = await mkdtemp(join(tmpdir(), 'xerxes-google-fork-'))
    const base = (id: string, messages: unknown[], metadata: Record<string, unknown> = {}, toolExecutions: unknown[] = []): DaemonSession => ({
      activeTurnId: '', agentId: 'default', cancelRequested: false, cwd: root, extra: {}, id, interactionMode: 'code', sessionKey: id, lastActive: 0,
      messages: messages as DaemonSession['messages'], metadata, model: 'm', planMode: false, status: 'idle', thinkingContent: [], toolExecutions,
      totalInputTokens: 0, totalOutputTokens: 0, turnCount: 1, workspace: root,
    })
    const sessions = new Map<string, DaemonSession>([
      ['clean', base('clean', [{ role: 'user', content: 'plan the release' }, { role: 'assistant', content: 'ok' }])],
      ['tool', base('tool', googleHistory())],
      ['marker', base('marker', [{ role: 'assistant', content: `Summary: ${PROSE}` }], { [GOOGLE_DATA_METADATA_KEY]: true })],
      ['exec', base('exec', [{ role: 'assistant', content: `Summary: ${PROSE}` }], {}, [{ name: 'calendar_list', inputs: {}, durationMs: 1 }])],
    ])
    const host = new DaemonSwarmHost({ storageRootDir: join(root, 'state'), modelCatalog: { listModels: () => [] }, sessionLookup: id => sessions.get(id) })
    try {
      expect((await host.getOrCreateSync({ id: 'clean', cwd: root }).add({ name: 'clean-fork', brief: 'b', fork: 'coordinator' })).status).toBe('added')
      for (const id of ['tool', 'marker', 'exec']) {
        const manager = host.getOrCreateSync({ id, cwd: root })
        await expect(manager.add({ name: `${id}-fork`, brief: 'b', fork: 'coordinator' })).rejects.toThrow(GOOGLE_FORK_REFUSAL)
        expect(manager.getMember(`${id}-fork`)).toBeUndefined()
      }
    } finally { await host.close(); await rm(root, { recursive: true, force: true }) }
  })

  test('/btw withholds a Google-bearing transcript from the side question but forwards a clean one', async () => {
    const directory = await mkdtemp(join(tmpdir(), 'xerxes-google-btw-'))
    const sideRequests: string[] = []
    const sideLlm: LlmClient = { async *stream(req: CompletionRequest): AsyncGenerator<LlmDelta> { sideRequests.push(JSON.stringify(req)); yield { content: 'Aside answer.', finishReason: 'stop' } } }
    const turnRunner: TurnRunner = {
      defaultLlmClient: () => sideLlm,
      async *run(_session, text) { yield { type: 'turn_begin', payload: { prompt: text } }; yield { type: 'text_part', payload: { text: 'handled' } }; yield { type: 'turn_end', payload: { finish_reason: 'stop' } } },
    }
    const runtime = new InMemoryDaemonRuntime(turnRunner, { currentProjectDirectory: directory, model: 'btw-model', sessionDirectory: join(directory, 'sessions') })
    const server = new DaemonServer({ skillDirectories: [], socketPath: join(directory, 'daemon.sock'), profileStore: new ProfileStore(join(directory, 'profiles.json')), runtime })
    const client = new InMemoryDaemonClient(server)
    try {
      await client.call('initialize', { session_key: 'btw-google', project_dir: directory })
      await client.call('turn.submit', { text: 'CLEAN-PARENT-PROMPT' }); await client.nextEvent('turn_end')
      expect((await client.call('slash', { command: '/btw first aside' })).ok).toBe(true)
      expect(sideRequests.at(-1)).toContain('CLEAN-PARENT-PROMPT')
      const session = runtime.listSessions()[0]!
      session.messages = [...session.messages, ...googleHistory()] as DaemonSession['messages']
      expect((await client.call('slash', { command: '/btw second aside' })).ok).toBe(true)
      expect(leaks(sideRequests.at(-1)!)).toEqual([])
      expect(sideRequests.at(-1)).toContain(GOOGLE_SIDE_QUESTION_NOTICE)
      // Compacted history: only prose remains, but the sticky marker still withholds it.
      session.messages = [{ role: 'assistant', content: `Summary: ${PROSE}` }] as DaemonSession['messages']
      session.metadata = { ...session.metadata, [GOOGLE_DATA_METADATA_KEY]: true }
      expect((await client.call('slash', { command: '/btw third aside' })).ok).toBe(true)
      expect(leaks(sideRequests.at(-1)!)).toEqual([])
      expect(leaks(logged.join('\n'))).toEqual([])
    } finally { client.close(); await server.stop(); await rm(directory, { recursive: true, force: true }) }
  })

  test('transcriptHasGoogleData detects calls, results, execution records and the sticky marker only', () => {
    expect(transcriptHasGoogleData([{ role: 'user', content: 'hi' }])).toBe(false)
    expect(transcriptHasGoogleData([{ role: 'tool', name: 'gmail_read', tool_call_id: 'x', content: 'r' }])).toBe(true)
    expect(transcriptHasGoogleData([{ role: 'assistant', content: '', tool_calls: [call('calendar_list', {})] }])).toBe(true)
    expect(transcriptHasGoogleData([], [{ name: 'gmail_search' }])).toBe(true)
    expect(transcriptHasGoogleData([], [], { [GOOGLE_DATA_METADATA_KEY]: true })).toBe(true)
    expect(transcriptHasGoogleData([{ role: 'tool', name: 'ReadFile', tool_call_id: 'x', content: 'r' }], [{ name: 'GoogleSearch' }])).toBe(false)
  })
})

function googleHistory(): unknown[] {
  return [
    { role: 'user', content: 'what is in my inbox' },
    { role: 'assistant', content: '', tool_calls: [call('gmail_read', { id: 'msg1' }, 'g1'), call('calendar_list', { start, end }, 'g2')] },
    { role: 'tool', tool_call_id: 'g1', name: 'gmail_read', content: JSON.stringify({ body: MAIL, headers: { subject: SUBJECT } }) },
    { role: 'tool', tool_call_id: 'g2', name: 'calendar_list', content: JSON.stringify({ events: [{ summary: EVENT }] }) },
    { role: 'assistant', content: `Here is the summary: ${PROSE}` },
  ]
}
