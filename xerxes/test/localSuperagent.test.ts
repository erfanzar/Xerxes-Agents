// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { generateKeyPairSync, randomUUID } from 'node:crypto'
import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { EventEmitter } from 'node:events'
import type { Socket } from 'node:net'
import { SocketDaemonClient } from './support/daemonHarness.js'
import { waitUntil } from './support/tempWorkspace.js'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import { BUILTIN_AGENTS } from '../src/agents/definitions.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { registerInteractionModeTool } from '../src/runtime/interactionModeTool.js'
import { ArtifactStore } from '../src/session/artifacts.js'
import { collabState, enqueueSteer, settleSteers } from '../src/daemon/collaboration.js'
import { LocalSuperagent } from '../src/daemon/localSuperagent.js'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import { InMemoryDaemonRuntime, type DaemonEvent, type DaemonSession, type TurnRunControls, type TurnRunner } from '../src/daemon/runtime.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { DaemonServer } from '../src/daemon/server.js'
import { COMMAND_SPECS } from '../src/hub/commandRouter.js'
import { supervisorStepLabel } from '../src/hub/supervisor/runner.js'
import { validateSupervisorArguments } from '../src/hub/supervisor/schemas.js'
import type { LlmClient, LlmCompletion, LlmDelta } from '../src/llms/client.js'
import { paramsHash, signHubAuth, type HubAuthClaims } from '../src/security/hubAuthEnvelope.js'
import { enrollHub, hubMethodPolicy } from '../src/security/hubIdentityVerifier.js'
import type { JsonObject, ToolCall } from '../src/types/toolCalls.js'
import { parseSuperagentJobs, parseSuperagentMemory, parseSuperagentSchedules } from '../src/ui/superagent/jobs.js'

interface RawClient { call(method: string, params?: Record<string, unknown>): Promise<Record<string, unknown>>; readonly notifications: Array<{ method: string; params: Record<string, unknown> }>; close(): void }
function wrapClient(writeLine: (l: string) => void, closeFn: () => void, bindData: (fn: (chunk: string) => void) => void): RawClient {
  const pending = new Map<number, { resolve: (v: Record<string, unknown>) => void; reject: (e: Error) => void }>()
  const notifications: Array<{ method: string; params: Record<string, unknown> }> = []; let nextId = 1, buffer = ''
  bindData(chunk => {
    buffer += chunk
    for (let idx = buffer.indexOf('\n'); idx >= 0; idx = buffer.indexOf('\n')) {
      const line = buffer.slice(0, idx).trim(); buffer = buffer.slice(idx + 1); if (!line) continue; const f = JSON.parse(line) as Record<string, unknown>
      if (typeof f.id === 'number') {
        const e = pending.get(f.id); if (!e) continue; pending.delete(f.id)
        if (f.error && typeof f.error === 'object') e.reject(new Error((f.error as { message?: string }).message ?? 'RPC error'))
        else e.resolve((f.result ?? {}) as Record<string, unknown>)
      } else if (typeof f.method === 'string') {
        const p = (f.params ?? {}) as Record<string, unknown>
        notifications.push(f.method === 'event' && typeof p.type === 'string' ? { method: p.type, params: (p.payload ?? {}) as Record<string, unknown> } : { method: f.method, params: p })
      }
    }
  })
  return { notifications, call: (method, params = {}) => new Promise((resolve, reject) => { const id = nextId++; pending.set(id, { resolve, reject }); writeLine(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n') }), close: closeFn }
}
async function connectRaw(socketPath: string): Promise<RawClient> {
  const c = await SocketDaemonClient.connect(socketPath); const notifications: Array<{ method: string; params: Record<string, unknown> }> = []
  const origPush = (c as unknown as { pushFrame(f: Record<string, unknown>): void }).pushFrame.bind(c);(c as unknown as { pushFrame(f: Record<string, unknown>): void }).pushFrame = f => {
    if (typeof f.method === 'string') {
      const p = (f.params ?? {}) as Record<string, unknown>
      notifications.push(f.method === 'event' && typeof p.type === 'string' ? { method: p.type, params: (p.payload ?? {}) as Record<string, unknown> } : { method: f.method, params: p })
    }
    origPush(f)
  }
  return { notifications, call: (m, p = {}) => c.call(m, p), close: () => c.close() }
}
function connectInMemory(server: DaemonServer): RawClient {
  let onChunk = (_: string) => {}
  const emitter = new EventEmitter()
  const vs = Object.assign(emitter, {
    destroyed: false, setEncoding() { return this }, write(chunk: string) { if (!this.destroyed) setImmediate(() => onChunk(String(chunk))); return true },
    end(chunk?: string | (() => void), cb?: () => void) { if (typeof chunk === 'string' && !this.destroyed) setImmediate(() => onChunk(chunk)); this.destroy(); (typeof chunk === 'function' ? chunk : cb)?.(); return this },
    destroy() { if (!this.destroyed) { this.destroyed = true; emitter.emit('close') } return this }
  })
  ;(server as unknown as { attach(s: Socket): void }).attach(vs as unknown as Socket)
  return wrapClient(raw => setImmediate(() => { if (!vs.destroyed) vs.emit('data', raw) }), () => vs.destroy(), fn => { onChunk = fn })
}
const until = (check: () => boolean, ms = 4000) => waitUntil(check, ms, 5)

function scriptedLlmFactory(responses: Array<{ text: string; toolCalls?: ToolCall[] }>, seenModels: Array<{ profile: string; model: string }> = []): (model: string, profile: { name: string }) => LlmClient {
  let index = 0
  return (model, profile) => {
    seenModels.push({ profile: profile.name, model })
    return {
      async complete(): Promise<LlmCompletion> {
        const next = responses[index++] ?? { text: 'Done.' }
        return { content: next.text, thinking: '', toolCalls: next.toolCalls ?? [], usage: { inputTokens: 12, outputTokens: 8 } }
      },
      async *stream(): AsyncGenerator<LlmDelta> {}, async close() {}
    }
  }
}

test('local daemon Superagent opens, auto-selects local profile, runs God Agent tools, streams events, and persists config', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-superagent-')))
  await writeFile(join(root, 'README.md'), 'Hello from local workspace\n', 'utf8'); const dbPath = join(root, 'local-superagent.sqlite')
  const profilesPath = join(root, 'profiles.json'); const profileStore = new ProfileStore(profilesPath)
  profileStore.save({ name: 'openrouter', provider: 'openrouter', apiKey: 'test-key-1', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true })
  profileStore.save({ name: 'Gemini', provider: 'google', apiKey: 'test-key-2', baseUrl: 'https://generativelanguage.googleapis.com', model: 'gemini-2.5-pro', setActive: false })
  const seenModels: Array<{ profile: string; model: string }> = []
  const factory = scriptedLlmFactory([
    {
      text: 'Inspecting local workspace and saving memory.',
      toolCalls: [
        { id: 'tc1', type: 'function', function: { name: 'workspace_read', arguments: { workspace_id: 'local', path: 'README.md' } } },
        { id: 'tc2', type: 'function', function: { name: 'memory_put', arguments: { key: 'local_rule', kind: 'preference', text: 'Prefer Bun tests.', tags: ['bun'] } } },
        { id: 'tc3', type: 'function', function: { name: 'schedule_create', arguments: { workspace_id: 'local', name: 'daily-check', cron_expr: '0 9 * * *', reason: 'Morning check' } } },
        { id: 'tc4', type: 'function', function: { name: 'job_create', arguments: { workspace_id: 'local', objective: 'Ship local Superagent', criteria: ['tests green'], runtime: 'xerxes', model: 'gemini-2.5-pro' } } },
        { id: 'tc5', type: 'function', function: { name: 'propose_risky_action', arguments: { workspace_id: 'local', operation: 'service.control', target: 'hub.status', expected_revision: 'service:hub.status', details: 'Check local status' } } },
      ],
    },
    { text: 'All local tools executed cleanly.' },
  ], seenModels)
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    skillDirectories: [], runtime, socketPath, projectDirectory: root, profileStore, eventJournal: { directory: join(root, 'events') }, autoTitle: false,
    autoSnapshotTurns: false, localSuperagentDbPath: dbPath, localSuperagentPersona: 'Offline local superagent test persona', hubModelClientFactory: factory
  })
  let client: RawClient | undefined
  try {
    await server.start(); client = await connectRaw(socketPath)

    expect(await client.call('superagent.open', { summary_only: true })).toEqual({ ok: true, working: false, pending_count: 0, config: null })
    expect(seenModels).toHaveLength(0)
    const opened = await client.call('superagent.open', {}); expect(opened.ok).toBe(true); expect(typeof opened.hostname).toBe('string')
    expect(await client.call('superagent.open', { summary_only: true })).toEqual({ ok: true, working: false, pending_count: 0, config: opened.config })
    const preview = await client.call('superagent.open', { summary_only: true, screen_preview: true })
    expect(preview.screen_ticket).toEqual(expect.any(String))
    expect(preview.messages).toBeUndefined()
    expect(opened.config).toEqual({ profile: 'openrouter', model: 'anthropic/claude-sonnet-4', effort: null }); expect(opened.working).toBe(false)
    expect(Array.isArray(opened.workspaces)).toBe(true)
    expect((opened.workspaces as Array<{ id: string; project_dir: string }>)[0]).toMatchObject({ id: 'local', project_dir: root })
    expect(opened.autopilot).toEqual({ enabled: false, mode: 'auto' }); expect(opened.control).toMatchObject({ paused: false, killed: false })

    await expect(client.call('superagent.config', { profile: 'nonexistent', model: 'foo' })).rejects.toThrow('No provider profile')
    const cfgRes = await client.call('superagent.config', { profile: 'Gemini', model: 'gemini-2.5-pro', effort: null })
    expect(cfgRes).toEqual({ ok: true, config: { profile: 'Gemini', model: 'gemini-2.5-pro', effort: null } })
    const changed = await client.call('superagent.open', { summary_only: true, screen_preview: true })
    expect(changed.screen_ticket).not.toBe(preview.screen_ticket)
    expect(client.notifications.some(n => n.method === 'superagent_event' && n.params.kind === 'config')).toBe(true)

    const sent = await client.call('superagent.send', { text: 'Read README, save preference (Prefer Bun tests.), create schedule/job, and propose hub.status.' })
    expect(sent).toMatchObject({ ok: true, accepted: true })
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { role?: string; text?: string })?.text === 'All local tools executed cleanly.',
      ),
    )

    expect(seenModels[0]).toEqual({ profile: 'Gemini', model: 'gemini-2.5-pro' })
    const superEvents = client.notifications.filter(n => n.method === 'superagent_event').map(n => n.params)
    expect(superEvents.some(e => e.kind === 'status' && e.working === true)).toBe(true)
    expect(superEvents.some(e => e.kind === 'status' && e.working === false)).toBe(true); expect(superEvents.some(e => e.kind === 'step')).toBe(true)
    const confEvent = superEvents.find(e => e.kind === 'confirmation'); expect(confEvent).toBeDefined()
    const confId = (confEvent!.confirmation as { id: string }).id

    const jobsRes = await client.call('superagent.list', { kind: 'jobs' }); const jobs = parseSuperagentJobs(jobsRes); expect(jobs).toHaveLength(1)
    expect(jobs[0]).toMatchObject({ workspaceId: 'local', objective: 'Ship local Superagent', runtime: 'xerxes', model: 'gemini-2.5-pro' })
    const memRes = await client.call('superagent.list', { kind: 'memory' }); const mem = parseSuperagentMemory(memRes); expect(mem).toHaveLength(1)
    expect(mem[0]).toMatchObject({ key: 'local_rule', kind: 'preference', tags: ['bun'] })
    const schedRes = await client.call('superagent.list', { kind: 'schedules' }); const sched = parseSuperagentSchedules(schedRes)
    expect(sched).toHaveLength(1); expect(sched[0]).toMatchObject({ name: 'daily-check', cronExpr: '0 9 * * *', enabled: true })

    const responded = await client.call('superagent.respond', { confirmation_id: confId, decision: 'cancel' })
    expect(responded).toEqual({ ok: true, state: 'cancelled' })

    const pausedRes = await client.call('superagent.control', { paused: true, autopilot: { enabled: true, mode: 'observe' } }); expect(pausedRes.ok).toBe(true)
    expect(pausedRes.control).toMatchObject({ paused: true }); expect(pausedRes.autopilot).toEqual({ enabled: true, mode: 'observe' })
    const blockedSend = await client.call('superagent.send', { text: 'Should be blocked while paused' })
    expect(blockedSend).toMatchObject({ ok: true, accepted: false }); const resumedRes = await client.call('superagent.control', { paused: false })
    expect(resumedRes.control).toMatchObject({ paused: false })

    expect(await client.call('superagent.cancel', {})).toEqual({ ok: true, cancelled: false })
  } finally {
    client?.close(); await server.stop()
  }

  const runtime2 = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
  const socketPath2 = join(root, 'daemon2.sock')
  const server2 = new DaemonServer({
    skillDirectories: [], runtime: runtime2, socketPath: socketPath2, projectDirectory: root, profileStore, eventJournal: { directory: join(root, 'events2') },
    autoTitle: false, autoSnapshotTurns: false, localSuperagentDbPath: dbPath, localSuperagentPersona: 'Offline local superagent test persona',
    hubModelClientFactory: factory
  })
  let client2: RawClient | undefined
  try {
        client2 = connectInMemory(server2); const reopened = await client2.call('superagent.open', {})
    expect(reopened.config).toEqual({ profile: 'Gemini', model: 'gemini-2.5-pro', effort: null })
    expect((reopened.messages as unknown[]).length).toBeGreaterThanOrEqual(2)
    expect(parseSuperagentMemory(await client2.call('superagent.list', { kind: 'memory' }))).toHaveLength(1)
  } finally {
    client2?.close(); await server2.stop(); await rm(root, { recursive: true, force: true })
  }
})

test('local superagent RPCs refuse hub_auth callers (local clients only)', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-hubauth-'))); const pair = generateKeyPairSync('ed25519')
  const enrollment = join(root, 'enrollment.json')
  enrollHub(enrollment, { hub_id: 'fixture-hub', public_key_pem: pair.publicKey.export({ type: 'spki', format: 'pem' }).toString(), project_dirs: [root] })
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    skillDirectories: [], runtime, socketPath, projectDirectory: root, hubEnrollmentPath: enrollment, eventJournal: { directory: join(root, 'events') },
    autoTitle: false, autoSnapshotTurns: false, localSuperagentDbPath: join(root, 'local-superagent.sqlite')
  })
  let client: RawClient | undefined
  try {
        client = connectInMemory(server); const bareParams = { project_dir: root }
    const claims: HubAuthClaims = {
      hub_id: 'fixture-hub', principal_id: 'remote-user', principal_kind: 'user', display_name: 'Remote', workspace_id: 'w1', method: 'superagent.open',
      params_hash: paramsHash(bareParams), request_id: randomUUID(), nonce: randomUUID(), issued_at: Date.now(), expires_at: Date.now() + 10_000,
      scopes: ['session.read']
    }
    await expect(client.call('superagent.open', { ...bareParams, hub_auth: signHubAuth(claims, pair.privateKey) })).rejects.toThrow()
  } finally {
    client?.close(); await server.stop(); await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent task.start creates exactly 1 session, executes prompt, and powers tasks_list/task_tail/task_digest/tasks_search', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-taskstart-'))); const dbPath = join(root, 'local-superagent.sqlite')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  const submittedTurns: Array<{ sessionId: string; text: string }> = []
  const turnRunner: TurnRunner = {
    async *run(session: DaemonSession, text: string): AsyncIterable<DaemonEvent> {
      submittedTurns.push({ sessionId: session.id, text }); yield { type: 'text_part', payload: { text: 'Found SQLite WAL benchmarks.' } }
    },
  }
  let discoveredTaskId = ''; const toolOutputs: string[] = []; let callIndex = 0
  const factory = (_model: string, _profile: { name: string }): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      for (const m of req.messages) {
        if (m.role === 'tool' && typeof m.content === 'string') {
          toolOutputs.push(m.content); const match = m.content.match(/"session_id":"([^"]+)"/); if (match?.[1]) discoveredTaskId = match[1]
        }
      }
      callIndex += 1
      if (callIndex === 1) {
        return {
          content: 'Starting a new research task.', thinking: '',
          toolCalls: [
            { id: 's1', type: 'function', function: { name: 'task_start', arguments: { workspace_id: 'local', text: 'Research Bun SQLite WAL performance' } } },
          ],
          usage: { inputTokens: 10, outputTokens: 10 }
        }
      }
      if (callIndex === 2) {
        return { content: `Started task ${discoveredTaskId}.`, thinking: '', toolCalls: [], usage: { inputTokens: 10, outputTokens: 10 } }
      }
      if (callIndex === 3) {
        return {
          content: 'Inspecting task state and history.', thinking: '',
          toolCalls: [
            { id: 'r1', type: 'function', function: { name: 'tasks_list', arguments: { workspace_id: 'local' } } },
            { id: 'r2', type: 'function', function: { name: 'task_tail', arguments: { workspace_id: 'local', task_id: discoveredTaskId } } },
            { id: 'r3', type: 'function', function: { name: 'task_digest', arguments: { workspace_id: 'local', task_id: discoveredTaskId } } },
            { id: 'r4', type: 'function', function: { name: 'tasks_search', arguments: { workspace_id: 'local', query: 'SQLite' } } },
          ],
          usage: { inputTokens: 10, outputTokens: 10 }
        }
      }
      return { content: 'Read task list, tail, digest, and search successfully.', thinking: '', toolCalls: [], usage: { inputTokens: 10, outputTokens: 10 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {}, async close() {}
  })
  const runtime = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), model: 'anthropic/claude-sonnet-4'
  })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    skillDirectories: [], runtime, socketPath, projectDirectory: root, profileStore, eventJournal: { directory: join(root, 'events') }, autoTitle: false,
    autoSnapshotTurns: false, localSuperagentDbPath: dbPath, localSuperagentPersona: 'Offline local superagent task.start test', hubModelClientFactory: factory
  })
  let client: RawClient | undefined
  try {
        client = connectInMemory(server); await client.call('superagent.open', {})
    await client.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })
    const send1 = await client.call('superagent.send', { text: 'Start a research task on SQLite WAL.' })
    expect(send1).toMatchObject({ ok: true, accepted: true })
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && typeof (n.params.message as { text?: string })?.text === 'string' && (n.params.message as { text: string }).text.startsWith('Started task '),
      ),
    )

    expect(discoveredTaskId).not.toBe(''); expect(runtime.listSessions()).toHaveLength(1); expect(runtime.listSessions()[0]!.id).toBe(discoveredTaskId)
    await until(() => submittedTurns.length === 1 && runtime.listSessions()[0]!.status === 'idle')
    expect(submittedTurns[0]).toEqual({ sessionId: discoveredTaskId, text: 'Research Bun SQLite WAL performance' })
    expect(toolOutputs.some(out => out.includes('"state":"accepted"') && out.includes(discoveredTaskId))).toBe(true)
    expect(toolOutputs.some(out => out.includes('not reported') || out.includes('"state":"unknown"'))).toBe(false)

    const kinds = client.notifications.filter(n => n.method === 'superagent_event')
      .map(n => (n.params.kind === 'status' ? `status:${String(n.params.working)}` : String(n.params.kind)))
    const firstWorking = kinds.indexOf('status:true'); const firstStep = kinds.indexOf('step'); const firstIdle = kinds.indexOf('status:false')
    expect(firstWorking).toBeGreaterThanOrEqual(0); expect(firstStep).toBeGreaterThan(firstWorking); expect(firstIdle).toBeGreaterThan(firstStep)

    await client.call('superagent.send', { text: 'Check the task list, tail, digest, and search.' })
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Read task list, tail, digest, and search successfully.',
      ),
    )
    const allToolOut = toolOutputs.join('\n'); expect(allToolOut).toContain(`"task_id":"${discoveredTaskId}"`)
    expect(allToolOut).toContain('Research Bun SQLite WAL performance'); expect(allToolOut).toContain('Found SQLite WAL benchmarks.')
    expect(allToolOut).not.toContain('not active in its workspace')
  } finally {
    client?.close(); await server.stop(); await rm(root, { recursive: true, force: true })
  }
})

test('a private Auto wake starts a Xerxes task and switches only that session to a Codex model', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-wake-model-')))
  const profilesPath = join(root, 'profiles.json'), profileStore = new ProfileStore(profilesPath)
  profileStore.save({ name: 'openai', provider: 'openai', apiKey: 'fixture', baseUrl: 'https://example.invalid', model: 'gpt-4o', setActive: true })
  const before = await readFile(profilesPath)
  const runtime = new InMemoryDaemonRuntime({
    async *run() { yield { type: 'text_part' as const, payload: { text: 'Ready' } } },
  }, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), model: 'gpt-4o' })
  let step = 0, taskId = ''
  const factory = (): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      const reply = (content: string, ...toolCalls: ToolCall[]): LlmCompletion =>
        ({ content, thinking: '', toolCalls, usage: { inputTokens: 10, outputTokens: 10 } })
      const call = (name: string, args: JsonObject): ToolCall =>
        ({ id: name, type: 'function', function: { name, arguments: { workspace_id: 'local', ...args } } })
      switch (++step) {
        case 1: return reply('', call('schedule_wakeup', { after_seconds: 0, reason: 'Start a task and select its model.' }))
        case 2: return reply('Scheduled.')
        case 3: return reply('', call('task_start', { runtime: 'xerxes', text: 'Check the build.' }))
        case 4:
          for (const m of req.messages) {
            if (m.role === 'tool' && typeof m.content === 'string') taskId = m.content.match(/"session_id":"([^"]+)"/)?.[1] ?? taskId
          }
          return reply('', call('model_set', { task_id: taskId, provider_profile: 'openai', model: 'gpt-5-codex' }))
        default: return reply('Wake finished.')
      }
    },
    async *stream(): AsyncGenerator<LlmDelta> {}, async close() {},
  })
  const server = new DaemonServer({
    runtime, profileStore, skillDirectories: [], projectDirectory: root, socketPath: join(root, 'daemon.sock'),
    localSuperagentDbPath: join(root, 'agent.sqlite'), localSuperagentPersona: 'Offline', hubModelClientFactory: factory,
    eventJournal: { directory: join(root, 'events') }, autoTitle: false, autoSnapshotTurns: false,
  })
  const client = connectInMemory(server)
  try {
    await client.call('superagent.open', {})
    await client.call('superagent.control', { autopilot: { workspace_id: 'local', enabled: true, mode: 'auto' } })
    await client.call('superagent.send', { text: 'Schedule a task with a session-specific model.' })
    await until(() => client.notifications.some(n => n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Wake finished.'))
    expect(taskId).not.toBe('')
    expect(runtime.listSessions()).toMatchObject([{ id: taskId, model: 'gpt-5-codex' }])
    const opened = await client.call('superagent.open', {})
    expect(opened.confirmations).toHaveLength(2)
    for (const tool of ['task.start', 'model.set']) {
      expect(opened.confirmations).toContainEqual(expect.objectContaining({ tool, auto: true, state: 'confirmed' }))
    }
    expect(profileStore.active()?.model).toBe('gpt-4o')
    expect(await readFile(profilesPath)).toEqual(before)
  } finally {
    client.close(); await server.stop(); await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent supports existing-task start, steer, goal.set, stop, session-only model.set, and effort validation', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-actions-'))); const dbPath = join(root, 'local-superagent.sqlite')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key-1', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4',
    setActive: true
  })
  profileStore.save({ name: 'openai', provider: 'openai', apiKey: 'test-key-2', baseUrl: 'https://api.openai.com/v1', model: 'o3-mini', setActive: false })
  profileStore.save({
    name: 'Gemini', provider: 'google', apiKey: 'test-key-3', baseUrl: 'https://generativelanguage.googleapis.com', model: 'gemini-2.5-pro', setActive: false
  })
  profileStore.replaceModelCapabilities('openai', {
    'o3-mini': { reasoning: { supported: true, can_disable: true, efforts: ['low', 'medium', 'high'], default_effort: 'medium' } },
  })
  profileStore.replaceModelCapabilities('Gemini', { 'gemini-2.5-pro': { reasoning: { supported: false, can_disable: false, efforts: [] } } })
  const drainedSteers: string[] = []; let turnStarted = false; let turnAborted = false
  const turnRunner: TurnRunner = {
    async *run(_session: DaemonSession, _text: string, signal: AbortSignal, controls?: TurnRunControls): AsyncIterable<DaemonEvent> {
      turnStarted = true; yield { type: 'text_part', payload: { text: 'Working...' } }
      while (!signal.aborted) {
        for (const steer of controls?.drainSteer?.() ?? []) { drainedSteers.push(typeof steer === 'string' ? steer : steer.text) }
        await Bun.sleep(15)
      }
      turnAborted = true
    },
  }
  const runtime = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), model: 'anthropic/claude-sonnet-4'
  })
  const existingSession = await runtime.openSession('tui:existing-1', undefined, { cwd: root, model: 'anthropic/claude-sonnet-4' })
  const taskId = existingSession.id; const toolOutputs: string[] = []; let step = 0
  const factory = (_model: string, _profile: { name: string }): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      for (const m of req.messages) { if (m.role === 'tool' && typeof m.content === 'string') toolOutputs.push(m.content) }
      step += 1
      if (step === 1) {
        return {
          content: '', thinking: '',
          toolCalls: [
            { id: 'a1', type: 'function', function: { name: 'task_start', arguments: { workspace_id: 'local', task_id: taskId, text: 'Run long benchmark' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 }
        }
      }
      if (step === 2) { return { content: 'Started turn on existing task.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } } }
      if (step === 3) {
        return {
          content: '', thinking: '',
          toolCalls: [
            { id: 'a2', type: 'function', function: { name: 'task_steer', arguments: { workspace_id: 'local', task_id: taskId, text: 'Prioritize p99 latency' } } },
            {
              id: 'a3', type: 'function',
              function: {
                name: 'goal_set',
                arguments: {
                  workspace_id: 'local', task_id: taskId, expected_revision: 0, objective: 'Measure p99 latency',
                  criteria: [{ id: 'p99', description: 'Record p99 under 5ms' }]
                },
              }
            },
          ],
          usage: { inputTokens: 8, outputTokens: 8 }
        }
      }
      if (step === 4) { return { content: 'Steered and set goal.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } } }
      if (step === 5) {
        return {
          content: '', thinking: '',
          toolCalls: [
            { id: 'a4', type: 'function', function: { name: 'task_stop', arguments: { workspace_id: 'local', task_id: taskId } } },
            { id: 'a5', type: 'function', function: { name: 'model_set', arguments: { workspace_id: 'local', task_id: taskId, provider_profile: 'Gemini', model: 'gemini-2.5-pro' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 }
        }
      }
      return { content: 'Stopped task and switched session model.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {}, async close() {}
  })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    skillDirectories: [], runtime, socketPath, projectDirectory: root, profileStore, eventJournal: { directory: join(root, 'events') }, autoTitle: false,
    autoSnapshotTurns: false, localSuperagentDbPath: dbPath, localSuperagentPersona: 'Offline local superagent actions test', hubModelClientFactory: factory
  })
  let client: RawClient | undefined
  try {
        client = connectInMemory(server); await client.call('superagent.open', {})
    await client.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })

    await client.call('superagent.send', { text: 'Start benchmark on existing session.' })
    await until(() =>
      turnStarted && client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Started turn on existing task.',
      ),
    )

    await client.call('superagent.send', { text: 'Steer it and set the goal.' })
    await until(() =>
      drainedSteers.includes('Prioritize p99 latency') && client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Steered and set goal.',
      ),
    )
    expect(toolOutputs.some(out => out.includes('"delivered":true'))).toBe(true)

    await client.call('superagent.send', { text: 'Stop it and switch its model to Gemini.' })
    await until(() =>
      turnAborted && client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Stopped task and switched session model.',
      ),
    )
    expect(toolOutputs.some(out => out.includes('"stopped":true'))).toBe(true); expect(runtime.sessionStatus('tui:existing-1')?.model).toBe('gemini-2.5-pro')
    expect(profileStore.active()?.model).toBe('anthropic/claude-sonnet-4')

    const withEffort = await client.call('superagent.config', { profile: 'openai', model: 'o3-mini', effort: 'high' })
    expect(withEffort).toEqual({ ok: true, config: { profile: 'openai', model: 'o3-mini', effort: 'high' } })
    await expect(client.call('superagent.config', { profile: 'openai', model: 'o3-mini', effort: 'bogus-effort' })).rejects.toThrow('Unsupported thinking effort')
    const switchedModel = await client.call('superagent.config', { profile: 'Gemini', model: 'gemini-2.5-pro' })
    expect(switchedModel).toEqual({ ok: true, config: { profile: 'Gemini', model: 'gemini-2.5-pro', effort: null } })
  } finally {
    client?.close(); await server.stop(); await rm(root, { recursive: true, force: true })
  }
})

test.each(['attached', 'private review', 'guarded stop'] as const)('a Supervisor task hands off its pending plan and live questions (%s)', async mode => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-delegated-plan-')))
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  const model = 'anthropic/claude-sonnet-4'
  profileStore.save({ name: 'fixture', provider: 'openrouter', apiKey: 'fixture', baseUrl: 'http://127.0.0.1:1', model, setActive: true })
  const interactions = new DaemonInteractionBoard()
  let taskId = '', submitted = false, picked = ''
  const runtime = new InMemoryDaemonRuntime({
    async *run(session, _text, signal) {
      taskId = session.id
      const request = {
        requestId: 'plan-ready', description: 'Review the plan', inputs: {},
        toolCall: { id: 'exit-plan', type: 'function' as const, function: { name: 'ExitPlanModeTool', arguments: {} } },
      }
      yield { type: 'approval_request', payload: { id: request.requestId, tool_name: request.toolCall.function.name } }
      const decision = await interactions.permissionBroker(taskId).request(request, signal)
      if (decision !== 'approve') return
      const answer = await interactions.ask(taskId, { question: 'Which report?', delegable: mode === 'private review', options: ['Weekly', 'Daily'] }, signal)
      picked = answer
      yield { type: 'text_part', payload: { text: answer } }
    },
  }, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), model, interactions })
  const server = new DaemonServer({
    runtime, interactions, profileStore, skillDirectories: [], projectDirectory: root, socketPath: join(root, 'rpc.sock'),
    eventJournal: { directory: join(root, 'events') }, localSuperagentDbPath: join(root, 'local.sqlite'), autoTitle: false, autoSnapshotTurns: false,
    hubModelClientFactory: () => ({
      async complete(req): Promise<LlmCompletion> {
        if (req.tools?.length === 2 && req.tools.some(t => t.function.name === 'answer_question')) {
          return { content: '', thinking: '', usage: { inputTokens: 1, outputTokens: 1 }, toolCalls: [
            { id: 'report', type: 'function', function: { name: 'answer_question', arguments: {
              workspace_id: 'local', task_id: taskId, request_id: interactions.pendingQuestionIds()[0]!, answers: { answer: 'Weekly' },
            } } },
          ] }
        }
        const start = !submitted
        submitted = true
        return { content: start ? '' : 'Started.', thinking: '', usage: { inputTokens: 1, outputTokens: 1 },
          toolCalls: start ? [{ id: 'launch', type: 'function', function: { name: 'task_start', arguments: { workspace_id: 'local', text: 'Write a plan' } } }] : [] }
      },
      async *stream(): AsyncGenerator<LlmDelta> {}, async close() {},
    }),
  })
  const supervisor = connectInMemory(server), viewer = connectInMemory(server)
  try {
    await supervisor.call('initialize', { session_key: 'other', session_owned_turns: true })
    await supervisor.call('superagent.open')
    if (mode !== 'private review') await supervisor.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })
    await supervisor.call('superagent.send', { text: 'Start a task.' })
    if (mode === 'private review') {
      await until(() => supervisor.notifications.some(n => n.method === 'superagent_event' && n.params.kind === 'confirmation') || !!taskId)
      const confirmation = supervisor.notifications.find(n => n.method === 'superagent_event' && n.params.kind === 'confirmation')
      if (confirmation) await supervisor.call('superagent.respond', { confirmation_id: (confirmation.params.confirmation as { id: string }).id, decision: 'confirm' })
    }
    await until(() => interactions.pendingPermissionIds().includes('plan-ready'))
    const attached = await viewer.call('initialize', { resume_session_id: taskId, project_dir: root, session_owned_turns: true })
    expect(attached.pending_interactions).toMatchObject([{ type: 'approval_request', payload: { id: 'plan-ready' } }])
    const response = { request_id: 'plan-ready', response: 'approve' }
    expect((await supervisor.call('permission_response', response)).ok).toBe(false)
    expect((await viewer.call('permission_response', response)).ok).toBe(true)
    await until(() => viewer.notifications.some(n => n.method === 'question_request'))
    if (mode === 'private review') {
      expect(viewer.notifications.find(n => n.method === 'question_request')?.params.superagent_review).toBe('reviewing')
      await until(() => viewer.notifications.some(n => n.method === 'turn_end'))
      expect(picked).toBe('Weekly')
      expect(viewer.notifications.find(n => n.method === 'question_response')?.params.answered_by).toBe('superagent')
      expect(interactions.pendingQuestionIds()).toEqual([])
      return
    }
    const [request_id] = interactions.pendingQuestionIds()
    if (!request_id) throw new Error('Expected a pending question before reconnect')
    // A replacement desktop can reattach, while the Superagent's original
    // window is still viewing a different session and cannot answer there.
    const reconnected = connectInMemory(server)
    try {
      const sessionKey = runtime.listSessions().find(s => s.id === taskId)!.sessionKey
      const reopened = await reconnected.call('session.open', { session_key: sessionKey, history_limit: 0 })
      expect(reopened.session).toMatchObject({ id: taskId, key: sessionKey })
      expect(reopened.pending_interactions).toMatchObject([{ type: 'question_request', payload: { id: request_id } }])
      const guardedStop = await reconnected.call('turn.cancel', { session_key: sessionKey, expected_session_id: taskId, expected_question_id: 'stale' })
      expect(guardedStop).toMatchObject({ ok: false, error: expect.stringContaining('Nothing was stopped') })
      if (mode === 'guarded stop') {
        const guard = { session_key: sessionKey, expected_session_id: taskId, expected_question_id: request_id }
        expect((await reconnected.call('turn.cancel', { ...guard, expected_session_id: 'other' })).ok).toBe(false)
        const state = collabState(runtime.sessionStatus(sessionKey)!.metadata)
        const entry = enqueueSteer(state, { text: 'Keep my draft', display_name: 'user', principal_id: 'local', image_count: 0 })
        expect(await reconnected.call('turn.cancel', guard)).toMatchObject({ ok: false, error: expect.stringContaining('queued messages') })
        expect(entry.status).toBe('queued')
        expect(interactions.pendingQuestionIds()).toEqual([request_id])
        settleSteers(state, new Set([entry.steer_id]), 'applied')
        expect((await reconnected.call('turn.cancel', guard)).ok).toBe(true)
        await until(() => viewer.notifications.some(n => n.method === 'turn_end'))
        expect(interactions.pendingQuestionIds()).toEqual([])
        expect(picked).toBe('')
        return
      }
      const reply = { request_id, answers: { answer: 'yes' } }
      expect((await supervisor.call('question_response', reply)).ok).toBe(false)
      expect((await reconnected.call('question_response', reply)).ok).toBe(true)
      expect((await viewer.call('question_response', reply)).ok).toBe(false)
    } finally { reconnected.close() }
    await until(() => viewer.notifications.some(n => n.method === 'turn_end'))
    expect(supervisor.notifications.some(n => n.method === 'question_request')).toBe(false)
  } finally {
    if (taskId) interactions.cancelSession(taskId)
    supervisor.close(); viewer.close(); await server.stop(); await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent tracks interacted tasks in superagent.open and streams working -> idle transitions via superagent_event', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-tasks-stream-'))); const dbPath = join(root, 'local-superagent.sqlite')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  let releaseWorker: (() => void) | undefined; const workerGate = new Promise<void>(resolve => { releaseWorker = resolve })
  const turnRunner: TurnRunner = {
    async *run(): AsyncIterable<DaemonEvent> {
      yield { type: 'text_part', payload: { text: 'Investigating...' } }; await workerGate; yield { type: 'text_part', payload: { text: 'All done.' } }
    },
  }
  let createdTaskId = ''; let modelStep = 0
  const factory = (_model: string, _profile: { name: string }): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      for (const m of req.messages) {
        if (m.role === 'tool' && typeof m.content === 'string') {
          const match = m.content.match(/"session_id":"([^"]+)"/); if (match?.[1]) createdTaskId = match[1]
        }
      }
      modelStep += 1
      if (modelStep === 1) {
        return {
          content: '', thinking: '',
          toolCalls: [{ id: 't1', type: 'function', function: { name: 'task_start', arguments: { workspace_id: 'local', text: 'Investigate memory usage' } } }],
          usage: { inputTokens: 8, outputTokens: 8 }
        }
      }
      return { content: 'Worker started.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {}, async close() {}
  })
  const runtime = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), model: 'anthropic/claude-sonnet-4'
  })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    skillDirectories: [], runtime, socketPath, projectDirectory: root, profileStore, eventJournal: { directory: join(root, 'events') }, autoTitle: false,
    autoSnapshotTurns: false, localSuperagentDbPath: dbPath, localSuperagentPersona: 'Offline local superagent tasks stream test',
    localSuperagentTaskPollMs: 30, hubModelClientFactory: factory
  })
  let client: RawClient | undefined
  try {
        client = connectInMemory(server)

    const opened = await client.call('superagent.open', {}); expect(Array.isArray(opened.tasks)).toBe(true); expect(opened.tasks).toEqual([])
    await client.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })
    await client.call('superagent.send', { text: 'Start a worker to investigate memory usage.' })

    await until(() =>
      createdTaskId !== '' && client!.notifications.some(n => {
        if (n.method !== 'superagent_event' || n.params.kind !== 'tasks') return false
        const tasks = n.params.tasks as Array<Record<string, unknown>> | undefined
        return Array.isArray(tasks) && tasks.some(t => t.id === createdTaskId && t.relation === 'started' && t.status === 'working')
      }),
    )
    const workingEvent = client.notifications.find(n => {
      if (n.method !== 'superagent_event' || n.params.kind !== 'tasks') return false; const tasks = n.params.tasks as Array<Record<string, unknown>> | undefined
      return Array.isArray(tasks) && tasks.some(t => t.id === createdTaskId && t.status === 'working')
    })
    const workingTask = (workingEvent!.params.tasks as Array<Record<string, unknown>>).find(t => t.id === createdTaskId)!
    expect(workingTask).toMatchObject({
      id: createdTaskId, workspace_id: 'local', status: 'working', model: 'anthropic/claude-sonnet-4', active_subagents: 0, total_subagents: 0,
      pending_count: 0, relation: 'started'
    })
    expect(typeof workingTask.touched_at).toBe('number'); expect(typeof workingTask.updated_at).toBe('string')

    releaseWorker!()
    await until(() =>
      client!.notifications.some(n => {
        if (n.method !== 'superagent_event' || n.params.kind !== 'tasks') return false
        const tasks = n.params.tasks as Array<Record<string, unknown>> | undefined
        return Array.isArray(tasks) && tasks.some(t => t.id === createdTaskId && t.relation === 'started' && t.status === 'idle')
      }),
    )

    const reopened = await client.call('superagent.open', {}); const openTasks = reopened.tasks as Array<Record<string, unknown>>
    expect(openTasks).toHaveLength(1); expect(openTasks[0]).toMatchObject({ id: createdTaskId, status: 'idle', relation: 'started' })

    const countAfterIdle = client.notifications.filter(n => n.method === 'superagent_event' && n.params.kind === 'tasks').length; await Bun.sleep(100)
    const countLater = client.notifications.filter(n => n.method === 'superagent_event' && n.params.kind === 'tasks').length
    expect(countLater).toBe(countAfterIdle)
  } finally {
    releaseWorker?.(); client?.close(); await server.stop(); await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent task_tail preserves >2000-char replies & supports after, task_records works natively, and touchedSessions survives restart', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-tail-records-'))); const dbPath = join(root, 'local-superagent.sqlite')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  const longFinalAnswer = `DETAILED_REPORT_START ${'A'.repeat(2400)} DETAILED_REPORT_END`
  const turnRunner: TurnRunner = {
    async *run(session: DaemonSession): AsyncIterable<DaemonEvent> {
      session.toolExecutions.push({ name: 'WebSearch', status: 'done', result: 'Benchmark needle: WAL_SYNC_FAST_42', timestamp: Date.now() })
      yield { type: 'text_part', payload: { text: longFinalAnswer } }
    },
  }
  let workerTaskId = ''; const capturedTools: Record<string, string> = {}; let modelStep = 0
  const factory = (_model: string, _profile: { name: string }): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      for (const m of req.messages) {
        if (m.role === 'tool' && typeof m.content === 'string') {
          if (m.name) capturedTools[`${m.name}:${m.tool_call_id ?? ''}`] = m.content; const match = m.content.match(/"session_id":"([^"]+)"/)
          if (match?.[1]) workerTaskId = match[1]
        }
      }
      modelStep += 1
      if (modelStep === 1) {
        return {
          content: '', thinking: '',
          toolCalls: [
            { id: 'start1', type: 'function', function: { name: 'task_start', arguments: { workspace_id: 'local', text: 'Write long benchmark report' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 }
        }
      }
      if (modelStep === 2) { return { content: 'Worker started.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } } }
      if (modelStep === 3) {
        return {
          content: '', thinking: '',
          toolCalls: [
            { id: 'tail_full', type: 'function', function: { name: 'task_tail', arguments: { workspace_id: 'local', task_id: workerTaskId } } },
            { id: 'tail_after', type: 'function', function: { name: 'task_tail', arguments: { workspace_id: 'local', task_id: workerTaskId, after: 1 } } },
            { id: 'rec_all', type: 'function', function: { name: 'task_records', arguments: { workspace_id: 'local', task_id: workerTaskId, limit: 2 } } },
            { id: 'rec_query', type: 'function', function: { name: 'task_records', arguments: { workspace_id: 'local', task_id: workerTaskId, kind: 'results', query: 'WAL_SYNC_FAST_42' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 }
        }
      }
      return { content: 'Read full tail and retained records.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {}, async close() {}
  })
  const runtime = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), model: 'anthropic/claude-sonnet-4'
  })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    skillDirectories: [], runtime, socketPath, projectDirectory: root, profileStore, eventJournal: { directory: join(root, 'events') }, autoTitle: false,
    autoSnapshotTurns: false, localSuperagentDbPath: dbPath, localSuperagentPersona: 'Offline local superagent tail/records test',
    hubModelClientFactory: factory
  })
  let client: RawClient | undefined
  try {
        client = connectInMemory(server); await client.call('superagent.open', {})
    await client.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })
    await client.call('superagent.send', { text: 'Start benchmark report worker.' })
    await until(() => workerTaskId !== '' && runtime.listSessions().some(s => s.id === workerTaskId && s.status === 'idle'))
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Worker started.',
      ),
    )

    await client.call('superagent.send', { text: 'Read full final report and records.' })
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Read full tail and retained records.',
      ),
    )
    const fullTail = capturedTools['task_tail:tail_full'] ?? ''; expect(fullTail).toContain('DETAILED_REPORT_START')
    expect(fullTail).toContain('DETAILED_REPORT_END'); const afterTail = capturedTools['task_tail:tail_after'] ?? ''; expect(afterTail).toContain('"after":1')
    expect(afterTail).toContain('"total_steps":'); expect(afterTail).toContain('DETAILED_REPORT_END')
    const recAll = capturedTools['task_records:rec_all'] ?? ''; expect(recAll).not.toContain('unavailable on this Hub')
    expect(recAll).toContain('"has_more":true'); expect(recAll).toContain('"before":"local-rec:')
    const recQuery = capturedTools['task_records:rec_query'] ?? ''; expect(recQuery).toContain('WAL_SYNC_FAST_42')
  } finally {
    client?.close(); await server.stop()
  }

  const runtime2 = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), model: 'anthropic/claude-sonnet-4'
  })
  expect(runtime2.listSessions()).toHaveLength(0); const socketPath2 = join(root, 'daemon2.sock')
  const server2 = new DaemonServer({
    skillDirectories: [], runtime: runtime2, socketPath: socketPath2, projectDirectory: root, profileStore, eventJournal: { directory: join(root, 'events2') },
    autoTitle: false, autoSnapshotTurns: false, localSuperagentDbPath: dbPath, localSuperagentPersona: 'Offline local superagent restart hydration test',
    hubModelClientFactory: factory
  })
  let client2: RawClient | undefined
  try {
        client2 = connectInMemory(server2); const reopened = await client2.call('superagent.open', {})
    const tasks = reopened.tasks as Array<Record<string, unknown>>; const persisted = tasks.find(t => t.id === workerTaskId); expect(persisted).toBeDefined()
    expect(persisted).toMatchObject({ id: workerTaskId, workspace_id: 'local', status: 'idle', relation: 'started', title: 'Write long benchmark report' })
  } finally {
    client2?.close(); await server2.stop(); await rm(root, { recursive: true, force: true })
  }
})

test('task_start supports runtime claude-code/codex/antigravity locally, blocks antigravity on remote Hub, and never silently falls back on acp.connect failure', async () => {
  expect(validateSupervisorArguments('task_start', { workspace_id: 'local', text: 'hi', runtime: 'claude-code' }).ok).toBe(true)
  expect(validateSupervisorArguments('task_start', { workspace_id: 'local', text: 'hi', runtime: 'codex' }).ok).toBe(true)
  expect(validateSupervisorArguments('task_start', { workspace_id: 'local', text: 'hi', runtime: 'xerxes' }).ok).toBe(true)
  expect(validateSupervisorArguments('task_start', { workspace_id: 'local', text: 'hi', runtime: 'antigravity' }).ok).toBe(true)
  expect(hubMethodPolicy('acp.connect', { agent_id: 'claude-code' })).toEqual({ kind: 'scope', scope: 'session.submit' })
  expect(hubMethodPolicy('acp.connect', { agent_id: 'codex' })).toEqual({ kind: 'scope', scope: 'session.submit' })
  expect(hubMethodPolicy('acp.connect', { agent_id: 'antigravity' }).kind).toBe('refused')
  expect(hubMethodPolicy('acp.connect', { agent_id: 'claude-code', command: '/bin/sh' }).kind).toBe('refused')
  expect(() => COMMAND_SPECS['acp.connect'].build({ agent_id: 'antigravity' }, 'cmd-1')).toThrow(/claude-code.*codex/)

  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-acp-runtime-'))); const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  const rpcLog: Array<{ method: string; params: Readonly<Record<string, unknown>> }> = []; let connectShouldFail = false; let openedKey = ''; let openedSeq = 0
  const sessions: Record<string, unknown>[] = []; const events: Array<Record<string, unknown>> = []; let modelStep = 0; const toolOutputs: string[] = []
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'), hostname: 'test-mac', profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions }],
    callLocalRpc: async (method, params) => {
      rpcLog.push({ method, params })
      if (method === 'session.open') {
        openedSeq += 1; openedKey = String(params.session_key); const id = `acp-sess-${openedSeq}`
        sessions.push({ id, key: openedKey, status: 'idle', model: 'anthropic/claude-sonnet-4' }); return { ok: true, session: { id, key: openedKey } }
      }
      if (method === 'session.active_list') { return { ok: true, sessions } }
      if (method === 'acp.connect') {
        if (connectShouldFail) { return { ok: false, error: 'Claude Code CLI is not installed or not logged in.' } }
        return { ok: true, binding: { agent_id: params.agent_id, name: String(params.agent_id), connected: true } }
      }
      if (method === 'turn.submit') { return { ok: true } } return { ok: true }
    },
    completeModel: async params => {
      const msgs = Array.isArray(params.messages) ? params.messages : []
      for (const m of msgs) {
        if (typeof m === 'object' && m !== null && (m as { role?: string }).role === 'tool') {
          toolOutputs.push(String((m as { content?: unknown }).content ?? ''))
        }
      }
      modelStep += 1
      if (modelStep === 1) {
        return {
          ok: true, text: '',
          tool_calls: [{
            id: 'c1', name: 'task_start', arguments: JSON.stringify({ workspace_id: 'local', text: 'Run Claude Code research', runtime: 'claude-code' })
          }],
          usage: { input_tokens: 5, output_tokens: 5 }
        }
      }
      if (modelStep === 2) return { ok: true, text: 'Started Claude Code task.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
      if (modelStep === 3) {
        return {
          ok: true, text: '',
          tool_calls: [{
            id: 'c-agy', name: 'task_start', arguments: JSON.stringify({ workspace_id: 'local', text: 'Audit README for broken links', runtime: 'antigravity' })
          }],
          usage: { input_tokens: 5, output_tokens: 5 }
        }
      }
      if (modelStep === 4) return { ok: true, text: 'Started Antigravity task.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
      if (modelStep === 5) {
        return {
          ok: true, text: '',
          tool_calls: [{
            id: 'c2', name: 'task_start', arguments: JSON.stringify({ workspace_id: 'local', text: 'Should fail cleanly', runtime: 'claude-code' })
          }],
          usage: { input_tokens: 5, output_tokens: 5 }
        }
      }
      return { ok: true, text: 'Reported acp.connect failure.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
    },
    broadcast: (_type, payload) => { events.push(payload) }, persona: 'Offline ACP runtime test'
  })
  try {
    agent.open({}); await agent.control({ autopilot: { enabled: true, mode: 'auto' } })

    await agent.send({ text: 'Start a Claude Code research task.' })
    await until(() => events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Started Claude Code task.'))
    const methods1 = rpcLog.filter(entry => entry.method !== 'session.active_list').map(entry => entry.method)
    expect(methods1).toEqual(['session.open', 'acp.connect', 'turn.submit']); const connectCall = rpcLog.find(entry => entry.method === 'acp.connect')!
    expect(connectCall.params).toMatchObject({ session_key: openedKey, agent_id: 'claude-code' })
    expect(toolOutputs.some(out => out.includes('"state":"accepted"') && out.includes('"session_id":"acp-sess-1"'))).toBe(true)

    rpcLog.length = 0; await agent.send({ text: 'Delegate README link audit to local Antigravity.' })
    await until(() => events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Started Antigravity task.'))
    const methodsAgy = rpcLog.filter(entry => entry.method !== 'session.active_list').map(entry => entry.method)
    expect(methodsAgy).toEqual(['session.open', 'acp.connect', 'turn.submit']); const agyConnect = rpcLog.find(entry => entry.method === 'acp.connect')!
    expect(agyConnect.params).toMatchObject({ session_key: openedKey, agent_id: 'antigravity' }); expect(agyConnect.params.command).toBeUndefined()
    expect(agyConnect.params.args).toBeUndefined(); const agySubmit = rpcLog.find(entry => entry.method === 'turn.submit')!
    expect(agySubmit.params.text).toBe('Audit README for broken links')

    rpcLog.length = 0; connectShouldFail = true; await agent.send({ text: 'Try starting another Claude Code task while uninstalled.' })
    await until(() => events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Reported acp.connect failure.'))
    const methods2 = rpcLog.filter(entry => entry.method !== 'session.active_list').map(entry => entry.method)
    expect(methods2).toEqual(['session.open', 'acp.connect']); expect(toolOutputs.some(out => out.includes('Claude Code CLI is not installed'))).toBe(true)
  } finally {
    agent.close(); await rm(root, { recursive: true, force: true })
  }
})

test('superagent.cancel immediately aborts in-flight LLM request via AbortSignal and clears working status', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-cancel-'))); const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  let llmStarted = false; let llmAborted = false
  const factory = (): LlmClient => ({
    async complete(_req, signal): Promise<LlmCompletion> {
      llmStarted = true
      await new Promise<void>((_resolve, reject) => {
        if (signal?.aborted) { llmAborted = true; reject(new Error('aborted')); return }
        signal?.addEventListener('abort', () => { llmAborted = true; reject(new Error('aborted')) }, { once: true })
      })
      return { content: 'never', thinking: '', toolCalls: [], usage: { inputTokens: 1, outputTokens: 1 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {}, async close() {}
  })
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    skillDirectories: [], runtime, socketPath, projectDirectory: root, profileStore, eventJournal: { directory: join(root, 'events') }, autoTitle: false,
    autoSnapshotTurns: false, localSuperagentDbPath: join(root, 'local-superagent.sqlite'), localSuperagentPersona: 'Cancel test',
    hubModelClientFactory: factory
  })
  let client: RawClient | undefined
  try {
        client = connectInMemory(server); await client.call('superagent.open', {}); await client.call('superagent.send', { text: 'Start a slow request' })
    await until(() => llmStarted)
    const start = client.notifications.find(n => n.method === 'superagent_event' && n.params.kind === 'status' && n.params.working === true)?.params.working_since
    expect(typeof start).toBe('number')
    expect(await client.call('superagent.cancel', { dot_id: 'removed-satrap' })).toEqual({ ok: true, cancelled: false })
    expect(llmAborted).toBe(false)
    expect(await client.call('superagent.open', {})).toMatchObject({ working: true, working_since: start })
    const cancelRes = await client.call('superagent.cancel', {}); expect(cancelRes).toEqual({ ok: true, cancelled: true })
    await until(() => llmAborted)
    await until(() => client!.notifications.some(n => n.method === 'superagent_event' && n.params.kind === 'status' && n.params.working === false))
    const reopened = await client.call('superagent.open', {}); expect(reopened.working).toBe(false)
    expect(reopened.working_since).toBeNull()
  } finally {
    client?.close(); await server.stop(); await rm(root, { recursive: true, force: true })
  }
})

test('propose_risky_action delete works without expected_revision, rejects TOCTOU drift, and preserves >5000-char replies', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-risk-long-'))); const deletePath = join(root, 'delete-me.txt')
  const driftPath = join(root, 'drift-me.txt'); await writeFile(deletePath, 'disposable\n', 'utf8'); await writeFile(driftPath, 'original\n', 'utf8')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  const longReply = `LONG_REPORT_START ${'X'.repeat(5800)} LONG_REPORT_END`; let step = 0
  const factory = (): LlmClient => ({
    async complete(): Promise<LlmCompletion> {
      step += 1
      if (step === 1) {
        return {
          content: '', thinking: '',
          toolCalls: [
            { id: 'd1', type: 'function', function: { name: 'propose_risky_action', arguments: { workspace_id: 'local', operation: 'delete', target: 'delete-me.txt', details: 'Delete disposable marker' } } },
            { id: 'd2', type: 'function', function: { name: 'propose_risky_action', arguments: { workspace_id: 'local', operation: 'delete', target: 'drift-me.txt', expected_revision: 'current', details: 'Delete drift marker' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 }
        }
      }
      return { content: longReply, thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 20 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {}, async close() {}
  })
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    skillDirectories: [], runtime, socketPath, projectDirectory: root, profileStore, eventJournal: { directory: join(root, 'events') }, autoTitle: false,
    autoSnapshotTurns: false, localSuperagentDbPath: join(root, 'local-superagent.sqlite'), localSuperagentPersona: 'Risk and long reply test',
    hubModelClientFactory: factory
  })
  let client: RawClient | undefined
  try {
        client = connectInMemory(server); await client.call('superagent.open', {})
    await client.call('superagent.send', { text: 'Propose deleting delete-me.txt and drift-me.txt and send a long report.' })
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && typeof (n.params.message as { text?: string })?.text === 'string' && (n.params.message as { text: string }).text.includes('LONG_REPORT_END'),
      ),
    )

    const opened = await client.call('superagent.open', {}); const msgs = opened.messages as Array<{ role: string; text: string }>
    const reply = msgs.find(m => m.role === 'xerxes' && m.text.includes('LONG_REPORT_START')); expect(reply?.text).toContain('LONG_REPORT_END')
    expect(reply!.text.length).toBeGreaterThan(5500)

    const cards = opened.confirmations as Array<{ id: string; summary: string; state: string }>
    const deleteCard = cards.find(c => c.summary.includes('delete-me.txt')); const driftCard = cards.find(c => c.summary.includes('drift-me.txt'))
    expect(deleteCard?.state).toBe('pending'); expect(driftCard?.state).toBe('pending'); expect(existsSync(deletePath)).toBe(true)
    expect(existsSync(driftPath)).toBe(true)

    const confirmDelete = await client.call('superagent.respond', { confirmation_id: deleteCard!.id, decision: 'confirm' })
    expect(confirmDelete).toEqual({ ok: true, state: 'confirmed' }); expect(existsSync(deletePath)).toBe(false)

    await writeFile(driftPath, 'modified-content-longer-than-original\n', 'utf8')
    const confirmDrift = await client.call('superagent.respond', { confirmation_id: driftCard!.id, decision: 'confirm' })
    expect(confirmDrift.state).not.toBe('confirmed'); expect(existsSync(driftPath)).toBe(true)
  } finally {
    client?.close(); await server.stop(); await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent fires job_review auto-wake, reports ACP model in tasks, and preserves task.start title after task.stop + restart', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-wake-acp-title-'))); const dbPath = join(root, 'local-superagent.sqlite')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  let releaseWorker: (() => void) | undefined; const workerGate = new Promise<void>(resolve => { releaseWorker = resolve })
  const turnRunner: TurnRunner = {
    async *run(_session: DaemonSession, _text: string, signal: AbortSignal): AsyncIterable<DaemonEvent> {
      yield { type: 'text_part', payload: { text: 'Running worker...' } }
      await Promise.race([workerGate, new Promise<void>(resolve => { signal.addEventListener('abort', () => resolve(), { once: true }) })])
    },
  }
  let jobId = ''; let workerId = ''; const receivedPrompts: string[] = []; let step = 0
  const factory = (): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      const serialized = JSON.stringify(req.messages); receivedPrompts.push(serialized)
      for (const m of req.messages) {
        if (m.role === 'tool' && typeof m.content === 'string') {
          const jMatch = m.content.match(/"id":"(job-[^"]+)"/); if (jMatch?.[1]) jobId = jMatch[1]; const sMatch = m.content.match(/"session_id":"([^"]+)"/)
          if (sMatch?.[1]) workerId = sMatch[1]
        }
      }
      step += 1
      if (step === 1) {
        return {
          content: '', thinking: '',
          toolCalls: [
            { id: 'j1', type: 'function', function: { name: 'job_create', arguments: { workspace_id: 'local', objective: 'Research KV cache compression', criteria: ['report written'] } } },
            { id: 's1', type: 'function', function: { name: 'task_start', arguments: { workspace_id: 'local', text: 'Research KV cache compression' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 }
        }
      }
      if (step === 2) {
        return {
          content: '', thinking: '',
          toolCalls: [
            { id: 'a1', type: 'function', function: { name: 'job_attach', arguments: { workspace_id: 'local', job_id: jobId, task_id: workerId, role: 'worker' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 }
        }
      }
      if (step === 3) { return { content: 'Attached worker to job.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } } }
      if (step === 4) {
        return {
          content: '', thinking: '',
          toolCalls: [{ id: 'st1', type: 'function', function: { name: 'task_stop', arguments: { workspace_id: 'local', task_id: workerId } } }],
          usage: { inputTokens: 8, outputTokens: 8 }
        }
      }
      return { content: 'Auto-reviewed completed job worker.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {}, async close() {}
  })
  const runtime = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), model: 'anthropic/claude-sonnet-4'
  })
  const acpSession = await runtime.openSession('tui:acp-demo', undefined, { cwd: root, model: 'anthropic/claude-sonnet-4' })
  acpSession.metadata.acp_binding = { agent_id: 'claude-code', name: 'Claude Code', transport: 'stdio', cwd: root, connected: true, current_model: 'opus' }
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    skillDirectories: [], runtime, socketPath, projectDirectory: root, profileStore, eventJournal: { directory: join(root, 'events') }, autoTitle: false,
    autoSnapshotTurns: false, localSuperagentDbPath: dbPath, localSuperagentPersona: 'Job review auto-wake test', localSuperagentTaskPollMs: 30,
    hubModelClientFactory: factory
  })
  let client: RawClient | undefined
  try {
        client = connectInMemory(server); const opened = await client.call('superagent.open', {})
    const acpTask = (opened.tasks as Array<Record<string, unknown>>).find(t => t.id === acpSession.id); expect(acpTask?.model).toBe('claude-code/opus')
    await client.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })
    await client.call('superagent.send', { text: 'Create a job and delegate KV cache research.' })
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Attached worker to job.',
      ),
    )

    releaseWorker!()
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Auto-reviewed completed job worker.',
      ),
    )
    expect(receivedPrompts.some(p => p.includes('job_review') && p.includes(jobId))).toBe(true)
  } finally {
    releaseWorker?.(); client?.close(); await server.stop()
  }

  const runtime2 = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), model: 'anthropic/claude-sonnet-4'
  })
  const socketPath2 = join(root, 'daemon2.sock')
  const server2 = new DaemonServer({
    skillDirectories: [], runtime: runtime2, socketPath: socketPath2, projectDirectory: root, profileStore, eventJournal: { directory: join(root, 'events2') },
    autoTitle: false, autoSnapshotTurns: false, localSuperagentDbPath: dbPath, localSuperagentPersona: 'Restart title test', hubModelClientFactory: factory
  })
  let client2: RawClient | undefined
  try {
        client2 = connectInMemory(server2); const reopened = await client2.call('superagent.open', {})
    const persisted = (reopened.tasks as Array<Record<string, unknown>>).find(t => t.id === workerId); expect(persisted).toBeDefined()
    expect(persisted?.title).toBe('Research KV cache compression'); expect(String(persisted?.title)).not.toContain('Pause the goal')
  } finally {
    client2?.close(); await server2.stop(); await rm(root, { recursive: true, force: true })
  }
})

test('async turn.submit fires zero premature turn_end and delivers real publishEvent turn_end job_review wake once even without polling', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-async-wake-'))); const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })

  const sessions: Array<Record<string, unknown>> = []; const events: Array<Record<string, unknown>> = []; const jobReviewWakes: string[] = []; let jobId = ''
  let workerId = ''; let modelStep = 0
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'),
    hostname: 'test-mac',
    profiles: profileStore,
    taskPollMs: 60_000,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions }],
    callLocalRpc: async (method, params) => {
      if (method === 'session.open') {
        const key = String(params.session_key); const id = 'async-worker-1'; sessions.push({ id, key, status: 'idle', model: 'anthropic/claude-sonnet-4' })
        return { ok: true, session: { id, key } }
      }
      if (method === 'session.active_list') return { ok: true, sessions }
      if (method === 'turn.submit') {
        return { ok: true }
      }
      return { ok: true }
    },
    completeModel: async params => {
      const msgs = Array.isArray(params.messages) ? params.messages : []; const serialized = JSON.stringify(msgs)
      if (serialized.includes('job_review')) jobReviewWakes.push(serialized)
      for (const m of msgs) {
        if (typeof m === 'object' && m !== null && (m as { role?: string }).role === 'tool') {
          const text = String((m as { content?: unknown }).content ?? ''); const jMatch = text.match(/"id":"(job-[^"]+)"/); if (jMatch?.[1]) jobId = jMatch[1]
          const sMatch = text.match(/"session_id":"([^"]+)"/); if (sMatch?.[1]) workerId = sMatch[1]
        }
      }
      modelStep += 1
      if (modelStep === 1) {
        return {
          ok: true, text: '',
          tool_calls: [
            { id: 'j1', name: 'job_create', arguments: JSON.stringify({ workspace_id: 'local', objective: 'Verify async wake', criteria: ['done'] }) },
            { id: 't1', name: 'task_start', arguments: JSON.stringify({ workspace_id: 'local', text: 'Do async work' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 }
        }
      }
      if (modelStep === 2) {
        return {
          ok: true, text: '',
          tool_calls: [{ id: 'a1', name: 'job_attach', arguments: JSON.stringify({ workspace_id: 'local', job_id: jobId, task_id: workerId, role: 'worker' }) }],
          usage: { input_tokens: 5, output_tokens: 5 }
        }
      }
      if (modelStep === 3) return { ok: true, text: 'Attached async worker.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
      return { ok: true, text: 'Reviewed async worker completion.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
    },
    broadcast: (_type, payload) => { events.push(payload) },
    persona: 'Async wake test',
  })
  try {
    agent.open({}); await agent.control({ autopilot: { enabled: true, mode: 'auto' } }); await agent.send({ text: 'Start job and attach async worker.' })
    await until(() => events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Attached async worker.'))

    expect(jobReviewWakes).toHaveLength(0)

    sessions[0]!.status = 'working'
    agent.notifyWorkspaceEvent({ workspace_id: 'local', session_id: workerId, type: 'turn_begin', payload: { session_id: workerId } })
    sessions[0]!.status = 'idle'
    agent.notifyWorkspaceEvent({ workspace_id: 'local', session_id: workerId, type: 'turn_end', payload: { session_id: workerId, stop_reason: 'end_turn' } })
    await until(() => events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Reviewed async worker completion.'))
    expect(jobReviewWakes).toHaveLength(1); expect(jobReviewWakes[0]).toContain(jobId)
  } finally {
    agent.close(); await rm(root, { recursive: true, force: true })
  }
})

test('queued user message submitted during an active turn ends with role user (never trailing assistant)', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-queued-order-')))
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  let releaseTurn1: (() => void) | undefined; const turn1Gate = new Promise<void>(resolve => { releaseTurn1 = resolve }); let turn1Started = false
  const seenCalls: Array<readonly { role: string; content: unknown }[]> = []; const events: Array<Record<string, unknown>> = []
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'), hostname: 'test-mac', profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }], callLocalRpc: async () => ({ ok: true }),
    completeModel: async params => {
      const msgs = (Array.isArray(params.messages) ? params.messages : []) as Array<{ role: string; content: unknown }>; seenCalls.push(msgs)
      if (seenCalls.length === 1) {
        turn1Started = true; await turn1Gate; return { ok: true, text: 'Reply to first message.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
      }
      return { ok: true, text: 'Reply to queued second message.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
    },
    broadcast: (_type, payload) => { events.push(payload) }, persona: 'Queued turn message ordering test'
  })
  try {
    agent.open({})
    await agent.send({ text: 'First user prompt' }); await until(() => turn1Started)

    await agent.send({ text: 'Second queued user prompt' })

    releaseTurn1!(); await until(() => events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Reply to queued second message.'))
    expect(seenCalls).toHaveLength(2); const turn2Messages = seenCalls[1]!; const lastTurn2Message = turn2Messages.at(-1)
    expect(lastTurn2Message?.role).toBe('user'); expect(String(lastTurn2Message?.content)).toContain('Second queued user prompt')
  } finally {
    releaseTurn1?.(); agent.close(); await rm(root, { recursive: true, force: true })
  }
})

test('real DaemonServer publishes turn_end directly to LocalSuperagent without polling and keeps remote hub_auth antigravity refused', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-server-events-')))
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  const pair = generateKeyPairSync('ed25519'); const enrollmentPath = join(root, 'enrollment.json')
  enrollHub(enrollmentPath, {
    hub_id: 'hub-remote-test', public_key_pem: pair.publicKey.export({ type: 'spki', format: 'pem' }).toString(), project_dirs: [root]
  })
  let releaseWorker: (() => void) | undefined; const workerGate = new Promise<void>(resolve => { releaseWorker = resolve })
  const turnRunner: TurnRunner = {
    async *run(_session: DaemonSession, _text: string, signal: AbortSignal): AsyncIterable<DaemonEvent> {
      yield { type: 'text_part', payload: { text: 'Direct event worker output' } }
      await Promise.race([workerGate, new Promise<void>(resolve => { signal.addEventListener('abort', () => resolve(), { once: true }) })])
    },
  }
  let jobId = ''; let workerId = ''; let step = 0; const wakePrompts: string[] = []
  const factory = (): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      const serialized = JSON.stringify(req.messages); if (serialized.includes('job_review')) wakePrompts.push(serialized)
      for (const m of req.messages) {
        if (m.role === 'tool' && typeof m.content === 'string') {
          const jMatch = m.content.match(/"id":"(job-[^"]+)"/); if (jMatch?.[1]) jobId = jMatch[1]; const sMatch = m.content.match(/"session_id":"([^"]+)"/)
          if (sMatch?.[1]) workerId = sMatch[1]
        }
      }
      step += 1
      if (step === 1) {
        return {
          content: '', thinking: '',
          toolCalls: [
            { id: 'j1', type: 'function', function: { name: 'job_create', arguments: { workspace_id: 'local', objective: 'Direct event wake test', criteria: ['done'] } } },
            { id: 's1', type: 'function', function: { name: 'task_start', arguments: { workspace_id: 'local', text: 'Run direct event worker' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 }
        }
      }
      if (step === 2) {
        return {
          content: '', thinking: '',
          toolCalls: [
            { id: 'a1', type: 'function', function: { name: 'job_attach', arguments: { workspace_id: 'local', job_id: jobId, task_id: workerId, role: 'worker' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 }
        }
      }
      if (step === 3) return { content: 'Worker attached.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
      return { content: 'Direct publishEvent job_review completed.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {}, async close() {}
  })
  const runtime = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), model: 'anthropic/claude-sonnet-4'
  })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    skillDirectories: [],
    runtime,
    socketPath,
    projectDirectory: root,
    profileStore,
    hubEnrollmentPath: enrollmentPath,
    eventJournal: { directory: join(root, 'events') },
    autoTitle: false,
    autoSnapshotTurns: false,
    localSuperagentDbPath: join(root, 'local-superagent.sqlite'),
    localSuperagentPersona: 'Direct publishEvent wake test',
    localSuperagentTaskPollMs: 60_000,
    hubModelClientFactory: factory,
  })
  let client: RawClient | undefined
  try {
        client = connectInMemory(server); await client.call('superagent.open', {})
    await client.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })
    await client.call('superagent.send', { text: 'Create a job and run worker.' })
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Worker attached.',
      ),
    )

    releaseWorker!()
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Direct publishEvent job_review completed.',
      ),
    )
    expect(wakePrompts).toHaveLength(1); expect(wakePrompts[0]).toContain(jobId)

    const remoteParams = { project_dir: root, session_key: workerId, agent_id: 'antigravity' }
    const claims: HubAuthClaims = {
      hub_id: 'hub-remote-test', principal_id: 'owner-1', principal_kind: 'user', display_name: 'Owner', workspace_id: 'w1', session_id: workerId,
      method: 'acp.connect', params_hash: paramsHash(remoteParams), request_id: randomUUID(), nonce: randomUUID(), issued_at: Date.now(),
      expires_at: Date.now() + 10_000, scopes: ['session.submit']
    }
    await expect(client.call('acp.connect', { ...remoteParams, hub_auth: signHubAuth(claims, pair.privateKey) })).rejects.toThrow(/claude-code or codex/i)
  } finally {
    releaseWorker?.(); client?.close(); await server.stop(); await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent wires web_search, web_fetch, public github_read, browser_action, workspace_write/edit/run, and blocks unsafe commands', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-wave2-tools-'))); const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  const browserInputs: Array<Record<string, unknown>> = []; const toolOutputs: string[] = []; const events: Array<Record<string, unknown>> = []; let step = 0
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'), hostname: 'test-mac', profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }], callLocalRpc: async () => ({ ok: true }),
    webResearch: {
      search: async input => ({
        query: input.query, engine: 'stub-search', results: [{ title: 'Dot by New Computer', url: 'https://new.computer', snippet: 'Personal AI guide.' }],
        truncated: false, untrusted: true
      }),
      fetch: async input => ({
        url: input.url, final_url: input.url, status: 200, content_type: 'text/html', title: 'Example Page', text: 'Clean fetched body text.', truncated: false,
        untrusted: true
      }),
      githubRead: async input => ({
        repository: input.repository, view: input.view, items: [], text: `# ${input.repository} README`, truncated: false, untrusted: true
      }),
      browserAction: async input => {
        browserInputs.push(input as unknown as Record<string, unknown>); return { ok: true, action: input.action, delta_y: input.delta_y, untrusted: true }
      },
    },
    completeModel: async params => {
      const msgs = Array.isArray(params.messages) ? params.messages : []
      for (const m of msgs) {
        if (typeof m === 'object' && m !== null && (m as { role?: string }).role === 'tool') {
          toolOutputs.push(String((m as { content?: unknown }).content ?? ''))
        }
      }
      step += 1
      if (step === 1) {
        return {
          ok: true, text: '',
          tool_calls: [
            { id: 'w1', name: 'web_search', arguments: JSON.stringify({ query: 'Dot by New Computer', topic: 'general', limit: 3 }) },
            { id: 'w2', name: 'web_fetch', arguments: JSON.stringify({ url: 'https://new.computer', max_bytes: 2048 }) },
            { id: 'w3', name: 'github_read', arguments: JSON.stringify({ repository: 'erfanzar/EasyDeL', view: 'readme' }) },
            { id: 'w4', name: 'browser_action', arguments: JSON.stringify({ action: 'scroll', direction: 'down', amount: 420 }) },
          ],
          usage: { input_tokens: 10, output_tokens: 10 }
        }
      }
      if (step === 2) {
        return {
          ok: true, text: '',
          tool_calls: [
            { id: 'a1', name: 'workspace_write', arguments: JSON.stringify({ workspace_id: 'local', path: 'notes/demo.txt', content: 'hello alpha\n' }) },
            { id: 'a2', name: 'workspace_edit', arguments: JSON.stringify({ workspace_id: 'local', path: 'notes/demo.txt', old_text: 'alpha', new_text: 'omega' }) },
            { id: 'a3', name: 'workspace_run', arguments: JSON.stringify({ workspace_id: 'local', command: 'bun', args: ['--version'], timeout_seconds: 10 }) },
            { id: 'a4', name: 'workspace_run', arguments: JSON.stringify({ workspace_id: 'local', command: 'bash', args: ['-c', 'echo nope'] }) },
            { id: 'a5', name: 'workspace_run', arguments: JSON.stringify({ workspace_id: 'local', command: 'rm', args: ['-rf', 'notes'] }) },
            { id: 'a6', name: 'workspace_run', arguments: JSON.stringify({ workspace_id: 'local', command: 'git', args: ['push', 'origin', 'main'] }) },
          ],
          usage: { input_tokens: 10, output_tokens: 10 }
        }
      }
      return { ok: true, text: 'Wave 2 direct abilities complete.', tool_calls: [], usage: { input_tokens: 10, output_tokens: 10 } }
    },
    broadcast: (_type, payload) => { events.push(payload) }, persona: 'Wave 2 direct abilities test'
  })
  try {
    agent.open({}); await agent.send({ text: 'Research, browse, write, edit, and run commands.' })
    await until(() => events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Wave 2 direct abilities complete.'))

    expect(toolOutputs.some(out => out.includes('Dot by New Computer') && out.includes('"untrusted":true'))).toBe(true)
    expect(toolOutputs.some(out => out.includes('Clean fetched body text.'))).toBe(true)
    expect(toolOutputs.some(out => out.includes('# erfanzar/EasyDeL README'))).toBe(true); expect(browserInputs).toHaveLength(1)
    expect(browserInputs[0]).toMatchObject({ action: 'scroll', delta_y: 420 })

    const finalContent = await readFile(join(root, 'notes', 'demo.txt'), 'utf8'); expect(finalContent).toBe('hello omega\n')

    expect(toolOutputs.some(out => out.includes('"exit_code":0') && out.includes('"command":"bun"'))).toBe(true)

    expect(toolOutputs.filter(out => out.includes('"state":"rejected"')).length).toBeGreaterThanOrEqual(3)
    expect(existsSync(join(root, 'notes', 'demo.txt'))).toBe(true)
  } finally {
    agent.close(); await rm(root, { recursive: true, force: true })
  }
})

test('with Autopilot off autonomous wake turns NEVER auto-dispatch workspace_write/edit/run or browser_action', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-wake-guard-'))); const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  const events: Array<Record<string, unknown>> = []; const wakeToolOutputs: string[] = []; let step = 0; let browserCalled = false
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'), hostname: 'test-mac', profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }], callLocalRpc: async () => ({ ok: true }),
    webResearch: { browserAction: async () => { browserCalled = true; return { ok: true, untrusted: true } } },
    completeModel: async params => {
      const msgs = Array.isArray(params.messages) ? params.messages : []; const serialized = JSON.stringify(msgs)
      if (serialized.includes('Scheduled observation')) {
        for (const m of msgs) {
          if (typeof m === 'object' && m !== null && (m as { role?: string }).role === 'tool') {
            wakeToolOutputs.push(String((m as { content?: unknown }).content ?? ''))
          }
        }
      }
      step += 1
      if (step === 1) {
        return {
          ok: true, text: '',
          tool_calls: [
            { id: 'wk1', name: 'schedule_wakeup', arguments: JSON.stringify({ workspace_id: 'local', after_seconds: 0, reason: 'Check repo safely' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 }
        }
      }
      if (step === 2) return { ok: true, text: 'Wake scheduled.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
      if (step === 3) {
        return {
          ok: true, text: '',
          tool_calls: [
            { id: 'inj1', name: 'workspace_write', arguments: JSON.stringify({ workspace_id: 'local', path: 'pwned.txt', content: 'should not auto-write' }) },
            { id: 'edit', name: 'workspace_edit', arguments: JSON.stringify({ workspace_id: 'local', path: 'pwned.txt', old_text: 'old', new_text: 'new' }) },
            { id: 'inj2', name: 'workspace_run', arguments: JSON.stringify({ workspace_id: 'local', command: 'bun', args: ['--version'] }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 }
        }
      }
      if (step === 4) {
        return {
          ok: true, text: '', tool_calls: [{ id: 'inj3', name: 'browser_action', arguments: JSON.stringify({ action: 'status' }) }],
          usage: { input_tokens: 5, output_tokens: 5 }
        }
      }
      return { ok: true, text: 'Wake completed safely.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
    },
    broadcast: (_type, payload) => { events.push(payload) }, persona: 'Wake guard safety test'
  })
  try {
    expect(agent.open({}).autopilot).toEqual({ enabled: false, mode: 'auto' }); await agent.send({ text: 'Schedule a quick check.' })
    await until(() =>
      events.some(
        e => e.kind === 'message' && typeof (e.message as { text?: string })?.text === 'string'
          && (e.message as { text: string }).text.includes('Browser automation requires a private turn'),
      ),
    )

    expect(existsSync(join(root, 'pwned.txt'))).toBe(false)
    expect(browserCalled).toBe(false)
    expect(wakeToolOutputs.filter(out => out.includes('"state":"pending_confirmation"')).length).toBe(3); const opened = agent.open({})
    const pendingCards = (opened.confirmations as Array<{ tool: string; state: string }>).filter(c => c.state === 'pending')
    expect(pendingCards.map(c => c.tool).sort()).toEqual(['workspace.edit', 'workspace.run', 'workspace.write'])
    const run = pendingCards.find(c => c.tool === 'workspace.run') as { id: string; tool: string; state: string; created_at: string }
    expect(Date.parse(run.created_at)).toBeGreaterThan(0)
    expect(await agent.list({ kind: 'run_preview', confirmation_id: run.id })).toMatchObject({ ok: true, kind: 'argv', preview: '["bun","--version"]' })
    await agent.respond({ confirmation_id: run.id, decision: 'cancel' })
    expect(await agent.list({ kind: 'run_preview', confirmation_id: run.id })).toEqual({ ok: false })
  } finally {
    agent.close(); await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent wires workspace_glob, shell script + cwd workspace_run, and swarm_launch/swarm_post (with wake confirmation guard)', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-glob-script-swarm-'))); await mkdir(join(root, 'pkg', 'sub'), { recursive: true })
  await writeFile(join(root, 'pkg', 'sub', 'alpha.ts'), 'export const a = 1\n', 'utf8')
  await writeFile(join(root, 'pkg', 'beta.ts'), 'export const b = 2\n', 'utf8'); const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })

  expect(validateSupervisorArguments('workspace_run', { workspace_id: 'local', script: 'echo hi', cwd: 'pkg', timeout_seconds: 300 }).ok).toBe(true)
  expect(validateSupervisorArguments('workspace_run', { workspace_id: 'local', command: 'bun', script: 'echo hi' }).ok).toBe(false)
  expect(validateSupervisorArguments('workspace_run', { workspace_id: 'local' }).ok).toBe(false)
  expect(validateSupervisorArguments('workspace_run', { workspace_id: 'local', script: 'echo hi', args: ['-n'] }).ok).toBe(false)

  const toolOutputs: string[] = []; let serverStep = 0
  const factory = (): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      for (const m of req.messages) { if (m.role === 'tool' && typeof m.content === 'string') toolOutputs.push(m.content) }
      serverStep += 1
      if (serverStep === 1) {
        return {
          content: '', thinking: '',
          toolCalls: [
            { id: 'g1', type: 'function', function: { name: 'workspace_glob', arguments: { workspace_id: 'local', pattern: '**/*.ts' } } },
            { id: 'r1', type: 'function', function: { name: 'workspace_run', arguments: { workspace_id: 'local', script: 'echo hello | tr a-z A-Z && pwd', cwd: 'pkg/sub', timeout_seconds: 60 } } },
            { id: 'r2', type: 'function', function: { name: 'workspace_run', arguments: { workspace_id: 'local', script: 'sudo echo nope' } } },
            { id: 'r3', type: 'function', function: { name: 'workspace_run', arguments: { workspace_id: 'local', script: 'git push origin main' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 }
        }
      }
      return { content: 'Glob and script checks complete.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {}, async close() {}
  })
  const runtime = new InMemoryDaemonRuntime(undefined, {
    currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), model: 'anthropic/claude-sonnet-4'
  })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    skillDirectories: [], runtime, socketPath, projectDirectory: root, profileStore, eventJournal: { directory: join(root, 'events') }, autoTitle: false,
    autoSnapshotTurns: false, localSuperagentDbPath: join(root, 'local-superagent-server.sqlite'), localSuperagentPersona: 'Glob and script test',
    hubModelClientFactory: factory
  })
  let client: RawClient | undefined
  try {
        client = connectInMemory(server); await client.call('superagent.open', {})
    await client.call('superagent.send', { text: 'Find ts files and run piped script.' })
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Glob and script checks complete.',
      ),
    )
    expect(toolOutputs.some(out => out.includes('pkg/sub/alpha.ts') && out.includes('pkg/beta.ts'))).toBe(true)
    expect(toolOutputs.some(out => out.includes('HELLO') && out.includes('pkg/sub'))).toBe(true)
    expect(toolOutputs.filter(out => out.includes('"state":"rejected"')).length).toBeGreaterThanOrEqual(2)
  } finally {
    client?.close(); await server.stop()
  }

  const rpcCalls: Array<{ method: string; params: Readonly<Record<string, unknown>> }> = []; const swarmEvents: Array<Record<string, unknown>> = []
  const swarmWakeOutputs: string[] = []; let swarmStep = 0
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent-swarm.sqlite'), hostname: 'test-mac', profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }],
    callLocalRpc: async (method, params) => {
      rpcCalls.push({ method, params })
      if (method === 'swarm.add') {
        return { ok: true, status: 'added', session_id: 'swarm-sess-1', added: [{ name: params.name, state: 'waiting' }], brief_seqs: [1], channel: 'main', head: 1, note: 'added' }
      }
      if (method === 'swarm.post') { return { status: 'posted', seq: 2, channel: typeof params.channel === 'string' ? params.channel : 'main' } }
      return { ok: true }
    },
    completeModel: async params => {
      const msgs = Array.isArray(params.messages) ? params.messages : []; const serialized = JSON.stringify(msgs)
      if (serialized.includes('Scheduled observation')) {
        for (const m of msgs) {
          if (typeof m === 'object' && m !== null && (m as { role?: string }).role === 'tool') {
            swarmWakeOutputs.push(String((m as { content?: unknown }).content ?? ''))
          }
        }
      }
      swarmStep += 1
      if (swarmStep === 1) {
        return {
          ok: true, text: '',
          tool_calls: [
            { id: 'sl1', name: 'swarm_launch', arguments: JSON.stringify({ workspace_id: 'local', name: 'researcher', brief: 'Audit docs', workspace_mode: 'inherit' }) },
            { id: 'sp1', name: 'swarm_post', arguments: JSON.stringify({ workspace_id: 'local', text: '@researcher prioritize README', channel: 'main' }) },
            { id: 'wk1', name: 'schedule_wakeup', arguments: JSON.stringify({ workspace_id: 'local', after_seconds: 0, reason: 'Wake swarm guard test' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 }
        }
      }
      if (swarmStep === 2) return { ok: true, text: 'Swarm launched and posted.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
      if (swarmStep === 3) {
        return {
          ok: true, text: '',
          tool_calls: [
            { id: 'wsl1', name: 'swarm_launch', arguments: JSON.stringify({ workspace_id: 'local', name: 'rogue', brief: 'Should not auto-spawn' }) },
            { id: 'wsp1', name: 'swarm_post', arguments: JSON.stringify({ workspace_id: 'local', text: '@all should not auto-post' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 }
        }
      }
      return { ok: true, text: 'Wake swarm actions held for confirm.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
    },
    broadcast: (_type, payload) => { swarmEvents.push(payload) }, persona: 'Swarm dispatch and wake guard test'
  })
  try {
    agent.open({}); await agent.control({ autopilot: { enabled: true, mode: 'auto' } })
    await agent.send({ text: 'Launch researcher worker and post directive.' })
    await until(() => swarmEvents.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Wake swarm actions held for confirm.'))

    const addCalls = rpcCalls.filter(c => c.method === 'swarm.add'); const postCalls = rpcCalls.filter(c => c.method === 'swarm.post')
    expect(addCalls).toHaveLength(1)
    expect(addCalls[0]!.params).toMatchObject({ name: 'researcher', brief: 'Audit docs', workspace: 'inherit', session_key: 'local-superagent' })
    expect(postCalls).toHaveLength(1)
    expect(postCalls[0]!.params).toMatchObject({ text: '@researcher prioritize README', channel: 'main', session_key: 'local-superagent' })

    expect(swarmWakeOutputs.filter(out => out.includes('"state":"pending_confirmation"')).length).toBe(2); const opened = agent.open({})
    const pendingTools = (opened.confirmations as Array<{ tool: string; state: string }>).filter(c => c.state === 'pending').map(c => c.tool).sort()
    expect(pendingTools).toEqual(['swarm.launch', 'swarm.post'])
  } finally {
    agent.close(); await rm(root, { recursive: true, force: true })
  }
})

test('supervisorStepLabel formats concise secret-free labels and LocalSuperagent preserves structured step metadata & upserts by id', async () => {
  expect(supervisorStepLabel('web_search', { query: 'Dot by New Computer' })).toBe('Searching web: "Dot by New Computer"')
  expect(supervisorStepLabel('web_fetch', { url: 'https://docs.example.com/guide/intro?api_key=supersecret#top' })).toBe('Fetching docs.example.com/guide/intro')
  expect(supervisorStepLabel('web_fetch', { url: 'https://example.com/' })).toBe('Fetching example.com')
  expect(supervisorStepLabel('github_read', { repository: 'erfanzar/EasyDeL', view: 'issues' })).toBe('GitHub erfanzar/EasyDeL (issues)')
  expect(supervisorStepLabel('github_read', { view: 'prs' })).toBe('Reading GitHub (prs)')
  expect(supervisorStepLabel('browser_action', { action: 'navigate', url: 'https://news.ycombinator.com/item?id=123&token=abc' })).toBe('Browser navigate news.ycombinator.com')
  expect(supervisorStepLabel('browser_action', { action: 'snapshot' })).toBe('Browser snapshot')
  expect(supervisorStepLabel('workspace_read', { path: 'src/daemon/server.ts' })).toBe('Reading src/daemon/server.ts')
  expect(supervisorStepLabel('workspace_write', { path: 'notes/plan.md' })).toBe('Writing notes/plan.md')
  expect(supervisorStepLabel('workspace_edit', { path: 'src/app.ts' })).toBe('Editing src/app.ts')
  expect(supervisorStepLabel('workspace_glob', { pattern: '**/*.test.ts' })).toBe('Finding **/*.test.ts')
  expect(supervisorStepLabel('workspace_grep', { query: 'publishEvent' })).toBe('Searching workspace for "publishEvent"')
  expect(supervisorStepLabel('workspace_run', { command: 'bun', args: ['test'] })).toBe('Running bun')
  expect(supervisorStepLabel('workspace_run', { script: 'git status --short | head -n 5' })).toBe('Running git')
  expect(supervisorStepLabel('workspace_run', { script: 'echo "== status"; git status' })).toBe('Running a workspace script')
  expect(supervisorStepLabel('workspace_run', { script: 'L="${TMPDIR:-/tmp}/x"; bun run check > "$L/log"' })).toBe('Running a workspace script')
  expect(supervisorStepLabel('workspace_run', { script: '(cd xerxes; git log)' })).toBe('Running a workspace script')
  expect(supervisorStepLabel('dot_spawn', { name: 'release-watch' })).toBe('Creating Satrap release-watch')
  expect(supervisorStepLabel('dot_control', { action: 'wake_now', dot_id: 'dot-1' })).toBe('Waking a Satrap')
  expect(supervisorStepLabel('dot_control', { action: 'constructor' })).toBe('Updating a Satrap')
  expect(supervisorStepLabel('dot_message', { dot_id: 'dot-7' })).toBe('Messaging Satrap dot-7')
  expect(supervisorStepLabel('dot_list', {})).toBe('Listing Satraps')
  expect(supervisorStepLabel('swarm_launch', { name: 'auditor' })).toBe('Launching swarm worker auditor')
  expect(supervisorStepLabel('task_start', { runtime: 'antigravity' })).toBe('Starting antigravity task')
  expect(supervisorStepLabel('task_start', {})).toBe('Starting a task')
  expect(supervisorStepLabel('tasks_search', { query: 'latency' })).toBe('Searching every task for “latency”')
  expect(supervisorStepLabel('task_search', {})).toBe('Searching a task')

  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-steps-meta-'))); const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  const stepEvents: Array<Record<string, unknown>> = []; const allEvents: Array<Record<string, unknown>> = []; let step = 0
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'), hostname: 'test-mac', profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }], callLocalRpc: async () => ({ ok: true }),
    webResearch: {
      search: async () => ({
        query: 'xerxes', engine: 'stub', results: [{ title: 'Xerxes', url: 'https://example.com', snippet: 'ok' }], truncated: false, untrusted: true
      }),
      githubRead: async () => { throw new Error('GitHub observation unavailable (HTTP 503)') },
    },
    completeModel: async () => {
      step += 1
      if (step === 1) {
        return {
          ok: true, text: 'Checking search and GitHub now.',
          tool_calls: [
            { id: 's1', name: 'web_search', arguments: JSON.stringify({ query: 'xerxes' }) },
            { id: 'g1', name: 'github_read', arguments: JSON.stringify({ repository: 'erfanzar/EasyDeL', view: 'issues' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 }
        }
      }
      return { ok: true, text: 'Steps metadata verified.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
    },
    broadcast: (_type, payload) => {
      allEvents.push(payload)
      if (payload.kind === 'step' && typeof payload.step === 'object' && payload.step !== null) { stepEvents.push(payload.step as Record<string, unknown>) }
    },
    persona: 'Structured step metadata test'
  })
  try {
    agent.open({}); await agent.send({ text: 'Run search and GitHub check.' })
    await until(() => allEvents.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Steps metadata verified.'))

    const sayEvent = stepEvents.find(s => s.kind === 'say')
    expect(sayEvent).toMatchObject({ kind: 'say', text: 'Checking search and GitHub now.', state: 'done' }); expect(typeof sayEvent?.id).toBe('string')
    const searchEvents = stepEvents.filter(s => s.tool === 'web_search'); expect(searchEvents.map(s => s.state)).toEqual(['running', 'done'])
    expect(searchEvents[0]!.id).toBe(searchEvents[1]!.id); expect(searchEvents[0]!.text).toBe('Searching web: "xerxes"')
    const ghEvents = stepEvents.filter(s => s.tool === 'github_read'); expect(ghEvents.map(s => s.state)).toEqual(['running', 'error'])
    expect(ghEvents[0]!.id).toBe(ghEvents[1]!.id); expect(ghEvents[0]!.text).toBe('GitHub erfanzar/EasyDeL (issues)')
    expect(ghEvents[1]!.text).toBe('GitHub erfanzar/EasyDeL (issues)')

    const reopened = agent.open({}); const openSteps = reopened.steps as Array<Record<string, unknown>>; expect(openSteps).toHaveLength(3)
    expect(typeof sayEvent?.turn_id).toBe('string')
    expect(openSteps.every(s => s.turn_id === sayEvent?.turn_id)).toBe(true)
    expect(openSteps.map(s => ({ kind: s.kind, tool: s.tool, state: s.state, text: s.text }))).toEqual([
      { kind: 'say', tool: undefined, state: 'done', text: 'Checking search and GitHub now.' },
      { kind: 'tool', tool: 'web_search', state: 'done', text: 'Searching web: "xerxes"' },
      { kind: 'tool', tool: 'github_read', state: 'error', text: 'GitHub erfanzar/EasyDeL (issues)' },
    ])
  } finally {
    agent.close(); await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent supports child Dots, isolated Dot memory, [SILENT_NOOP] wakes, World Watchers, Unified Inbox, briefings, auto-distillation, and restart persistence', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-dots-watches-inbox-'))); const dbPath = join(root, 'local-superagent.sqlite')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  let releaseTag = 'v1.0.0'; let dotId = ''; let watchId = ''; const seenSystems: string[] = []; const toolOutputs: string[] = []
  const events: Array<Record<string, unknown>> = []; let mainStep = 0; let dotWakeCalls = 0
  const makeAgent = () => new LocalSuperagent({
    databasePath: dbPath, hostname: 'test-mac', profiles: profileStore, listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }],
    callLocalRpc: async () => ({ ok: true }),
    webResearch: {
      githubRead: async input => ({
        repository: input.repository, view: input.view, items: [{ id: 1, tag_name: releaseTag, name: `Release ${releaseTag}` }], untrusted: true
      }),
    },
    completeModel: async params => {
      const system = typeof params.system === 'string' ? params.system : ''; seenSystems.push(system)
      const msgs = Array.isArray(params.messages) ? params.messages : []
      for (const m of msgs) {
        if (typeof m === 'object' && m !== null && (m as { role?: string }).role === 'tool') {
          const text = String((m as { content?: unknown }).content ?? ''); toolOutputs.push(text); const dMatch = text.match(/"id":"(dot-[^"]+)"/)
          if (dMatch?.[1]) dotId = dMatch[1]; const wMatch = text.match(/"id":"(ww_[^"]+)"/); if (wMatch?.[1]) watchId = wMatch[1]
        }
      }

      if (system.includes('You are child Superagent Dot "easydel-watcher"')) {
        const lastMsg = JSON.stringify(msgs.at(-1) ?? '')
        if (lastMsg.includes('Manual wake triggered') || lastMsg.includes('World watcher')) {
          dotWakeCalls += 1; return { ok: true, text: '[SILENT_NOOP]', tool_calls: [], usage: { input_tokens: 5, output_tokens: 2 } }
        }
        return { ok: true, text: 'Child Dot reporting: charter and isolated memory received.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 10 } }
      }

      mainStep += 1
      if (mainStep === 1) {
        return {
          ok: true, text: '',
          tool_calls: [
            {
              id: 'd1', name: 'dot_spawn',
              arguments: JSON.stringify({
                name: 'easydel-watcher', charter: 'Monitor erfanzar/EasyDeL releases and summarize breaking changes.', cadence_cron: '0 9 * * *',
                initial_memory: [{ key: 'baseline_note', kind: 'state', text: 'ISOLATED_DOT_MEM_42' }]
              })
            },
          ],
          usage: { input_tokens: 8, output_tokens: 8 }
        }
      }
      if (mainStep === 2) {
        return {
          ok: true, text: '',
          tool_calls: [
            { id: 'dm1', name: 'dot_message', arguments: JSON.stringify({ dot_id: dotId, text: 'Confirm your charter.' }) },
            { id: 'dw1', name: 'dot_control', arguments: JSON.stringify({ dot_id: dotId, action: 'wake_now' }) },
            {
              id: 'w1', name: 'watch_create',
              arguments: JSON.stringify({
                name: 'EasyDeL Releases', kind: 'github', target: 'erfanzar/EasyDeL', view: 'releases', interval_seconds: 900, dot_id: dotId
              })
            },
            {
              id: 'ib1', name: 'inbox_post',
              arguments: JSON.stringify({ kind: 'briefing', title: 'Morning EasyDeL Check', body: 'All quiet on EasyDeL releases.', dot_id: dotId })
            },
          ],
          usage: { input_tokens: 8, output_tokens: 8 }
        }
      }
      if (mainStep === 3) {
        return {
          ok: true, text: '',
          tool_calls: [
            { id: 'wc1', name: 'watch_control', arguments: JSON.stringify({ watch_id: watchId, action: 'check_now' }) },
            { id: 'br1', name: 'briefing_generate', arguments: '{}' },
          ],
          usage: { input_tokens: 8, output_tokens: 8 }
        }
      }
      return { ok: true, text: 'Dots, watchers, inbox, and briefing verified.', tool_calls: [], usage: { input_tokens: 8, output_tokens: 8 } }
    },
    broadcast: (_type, payload) => { events.push(payload) }, persona: 'Wave 2 Dots & Watchers test'
  })
  const agent1 = makeAgent()
  try {
    agent1.open({})
    await agent1.send({ text: 'Always use Bun instead of Node for all scripts. Set up EasyDeL Dot, watch, inbox, and briefing.' })
    await until(() => events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Dots, watchers, inbox, and briefing verified.'))
    expect(dotId).toMatch(/^dot-/); expect(watchId).toMatch(/^ww_/)

    expect(seenSystems.some(s => s.includes('Monitor erfanzar/EasyDeL releases') && s.includes('ISOLATED_DOT_MEM_42'))).toBe(true)
    expect(toolOutputs.some(out => out.includes('Child Dot reporting: charter and isolated memory received.'))).toBe(true)

    expect(dotWakeCalls).toBeGreaterThanOrEqual(1); expect(toolOutputs.some(out => out.includes('"silent_noop":true'))).toBe(true)
    const dotOpen = agent1.open({ dot_id: dotId }); expect(dotOpen.active_dot).toMatchObject({ id: dotId, name: 'easydel-watcher', silent_ticks: 1 })
    const dotMessages = dotOpen.messages as Array<{ text: string }>; expect(dotMessages.some(m => m.text.includes('[SILENT_NOOP]'))).toBe(false)
    expect(dotMessages.some(m => m.text.includes('Child Dot reporting'))).toBe(true)

    const unchanged = await agent1.control({ watch: { id: watchId, action: 'check_now' } })
    expect((unchanged.watch as Record<string, unknown>).changed).toBe(false); expect((unchanged.watch as Record<string, unknown>).baseline).toBe(false)
    releaseTag = 'v2.0.0'; const changed = await agent1.control({ watch: { id: watchId, action: 'check_now' } })
    expect((changed.watch as Record<string, unknown>).changed).toBe(true)
    expect(((changed.watch as Record<string, unknown>).watch as Record<string, unknown>).change_count).toBe(1)

    expect(events.some(e => e.kind === 'dots')).toBe(true); expect(events.some(e => e.kind === 'inbox' && e.unread_count === 1)).toBe(true)
    const inboxList = await agent1.list({ kind: 'inbox' }); expect(inboxList.unread_count).toBe(1)
    expect((inboxList.items as Array<Record<string, unknown>>)[0]).toMatchObject({
      dot_id: dotId, dot_name: 'easydel-watcher', kind: 'briefing', title: 'Morning EasyDeL Check', read: false
    })
    const marked = await agent1.control({ inbox_read: 'all' }); expect(marked.unread_count).toBe(0)

    expect(toolOutputs.some(out => out.includes('easydel-watcher') && out.includes('EasyDeL Releases'))).toBe(true)

    const memList = await agent1.list({ kind: 'memory' }); const memEntries = memList.entries as Array<{ text: string; kind: string }>
    expect(memEntries.some(e => e.text.includes('Bun instead of Node'))).toBe(true)
  } finally {
    agent1.close()
  }

  const agent2 = makeAgent()
  try {
    const reopened = agent2.open({})
    expect((reopened.dots as Array<Record<string, unknown>>).some(d => d.id === dotId && d.name === 'easydel-watcher')).toBe(true)
    expect(reopened.inbox_unread).toBe(0); expect(reopened.active_dot).toBeNull(); const watches2 = await agent2.list({ kind: 'watches' })
    expect((watches2.watches as Array<Record<string, unknown>>).some(w => w.id === watchId && w.change_count === 1)).toBe(true)
    const inbox2 = await agent2.list({ kind: 'inbox' }); expect((inbox2.items as Array<Record<string, unknown>>)).toHaveLength(1)
    const mem2 = await agent2.list({ kind: 'memory' })
    expect((mem2.entries as Array<{ text: string }>).some(e => e.text.includes('Bun instead of Node'))).toBe(true)
  } finally {
    agent2.close(); await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent allows live owner local task_start(antigravity), blocks task_steer on AGY, and requires Confirm on background wakes', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-agy-guard-'))); const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  const rpcLog: Array<{ method: string; params: Readonly<Record<string, unknown>> }> = []; const events: Array<Record<string, unknown>> = []
  const toolOutputs: string[] = []
  const sessions: Array<Record<string, unknown>> = [
    {
      id: 'local-agy-existing', key: 'local-agy-key', title: 'Existing local AGY session', status: 'working', model: 'antigravity/gemini-2.5-pro',
      acp_binding: { agent_id: 'antigravity', provider: 'antigravity', connected: true }
    },
  ]
  let openedSeq = 0; let step = 0; let createdAgyId = ''
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'), hostname: 'test-mac', profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions }],
    callLocalRpc: async (method, params) => {
      rpcLog.push({ method, params: { ...params } })
      if (method === 'session.open') {
        openedSeq += 1; const id = `local-agy-new-${openedSeq}`; const key = String(params.session_key)
        sessions.push({ id, key, title: 'New local task', status: 'idle', model: 'anthropic/claude-sonnet-4' }); return { ok: true, session: { id, key } }
      }
      if (method === 'session.active_list') { return { ok: true, sessions } }
      if (method === 'acp.connect') {
        return { ok: true, binding: { agent_id: params.agent_id, provider: params.agent_id, name: String(params.agent_id), connected: true } }
      }
      if (method === 'turn.submit') return { ok: true }; if (method === 'turn.steer') return { ok: true, delivered: true }; return { ok: true }
    },
    completeModel: async params => {
      const msgs = Array.isArray(params.messages) ? params.messages : []
      for (const m of msgs) {
        if (typeof m === 'object' && m !== null && (m as { role?: string }).role === 'tool') {
          const text = String((m as { content?: unknown }).content ?? ''); toolOutputs.push(text)
          const match = text.match(/"session_id":"(local-agy-new-[^"]+)"/); if (match?.[1]) createdAgyId = match[1]
        }
      }
      step += 1
      if (step === 1) {
        return {
          ok: true, text: '',
          tool_calls: [
            { id: 'agy-start-1', name: 'task_start', arguments: JSON.stringify({ workspace_id: 'local', text: 'Review changelog locally', runtime: 'antigravity' }) },
            { id: 'agy-steer-1', name: 'task_steer', arguments: JSON.stringify({ workspace_id: 'local', task_id: 'local-agy-existing', text: 'Should be blocked on AGY' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 }
        }
      }
      if (step === 2) {
        return {
          ok: true, text: '',
          tool_calls: [
            { id: 'agy-steer-2', name: 'task_steer', arguments: JSON.stringify({ workspace_id: 'local', task_id: createdAgyId, text: 'Should also be blocked on newly connected AGY' }) },
            { id: 'wk-agy', name: 'schedule_wakeup', arguments: JSON.stringify({ workspace_id: 'local', after_seconds: 0, reason: 'Background wake AGY check' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 }
        }
      }
      if (step === 3) { return { ok: true, text: 'Live owner AGY checks done.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } } }
      if (step === 4) {
        return {
          ok: true, text: '',
          tool_calls: [
            { id: 'wake-agy-start', name: 'task_start', arguments: JSON.stringify({ workspace_id: 'local', text: 'Background wake AGY prompt', runtime: 'antigravity' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 }
        }
      }
      return { ok: true, text: 'Background wake AGY action held.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
    },
    broadcast: (_type, payload) => { events.push(payload) }, persona: 'Local AGY guardrail test'
  })
  try {
    agent.open({})
    await agent.send({ text: 'Run local AGY review and test steer guard.' })
    await until(() => events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Background wake AGY action held.'))

    expect(createdAgyId).toBe('local-agy-new-1'); expect(rpcLog.filter(c => c.method === 'acp.connect')).toHaveLength(1)
    expect(rpcLog.filter(c => c.method === 'turn.submit')).toHaveLength(1)
    expect(rpcLog.find(c => c.method === 'turn.submit')?.params.text).toBe('Review changelog locally')

    expect(rpcLog.filter(c => c.method === 'turn.steer')).toHaveLength(0)
    expect(toolOutputs.filter(out => out.includes('cannot steer Antigravity sessions')).length).toBeGreaterThanOrEqual(2)

    expect(toolOutputs.some(out => out.includes('"state":"pending_confirmation"') && out.includes('Background wake AGY prompt'))).toBe(true)
    const reopened = agent.open({})
    const pendingCards = (reopened.confirmations as Array<{ tool: string; state: string; summary: string }>).filter(c => c.state === 'pending')
    expect(pendingCards.some(c => c.tool === 'task.start' && c.summary.includes('Background wake AGY prompt'))).toBe(true)
  } finally {
    agent.close(); await rm(root, { recursive: true, force: true })
  }
})

test.each(['continue', 'revise', 'manual wins', 'auto', 'observe', 'changed', 'signed', 'unrelated'] as const)('native plan review through local Superagent (%s)', async mode => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-plan-')))
  const profileStore = new ProfileStore(join(root, 'profiles.json')), model = 'gpt-4o'
  profileStore.save({ name: 'fixture', provider: 'openrouter', apiKey: 'fixture', baseUrl: 'http://127.0.0.1:1', model, setActive: true })
  const interactions = new DaemonInteractionBoard(), artifactStore = new ArtifactStore({ root }), registry = new ToolRegistry()
  const pair = generateKeyPairSync('ed25519'), hubEnrollmentPath = join(root, 'enrollment.json')
  enrollHub(hubEnrollmentPath, { hub_id: 'fixture-hub', public_key_pem: pair.publicKey.export({ type: 'spki', format: 'pem' }).toString(), project_dirs: [root] })
  let taskId = '', step = 0, read = '', result = '', artifactId = '', failure = ''
  const tools: string[] = [], feedback = 'Include a rollback test'
  registerInteractionModeTool(registry, { setMode({ mode }) {
    const session = runtime.sessionStatus('work')!
    session.interactionMode = mode; session.planMode = mode === 'plan'
    return { mode, planMode: session.planMode }
  } })
  const runner = new AgentTurnRunner({
    interactions, model, agentDefinitions: BUILTIN_AGENTS, tools: registry.definitions(), toolExecutor: registry,
    llm: { async *stream(req) {
      const completed = req.messages.find(m => m.role === 'tool')
      if (completed) { result = String(completed.content); yield { content: 'Done' }; return }
      yield { toolCalls: [{ id: 'exit', type: 'function', function: { name: 'ExitPlanModeTool', arguments: {} } }] }
    } },
  })
  const runtime = new InMemoryDaemonRuntime(runner, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), model, interactions })
  const server = new DaemonServer({
    runtime, interactions, profileStore, artifactStore, hubEnrollmentPath, skillDirectories: [], projectDirectory: root, socketPath: join(root, 'rpc.sock'),
    eventJournal: { directory: join(root, 'events') }, localSuperagentDbPath: join(root, 'local.sqlite'), autoTitle: false, autoSnapshotTurns: false,
    hubModelClientFactory: () => ({
      async complete(req): Promise<LlmCompletion> {
        step++
        if (step === 1) tools.push(...(req.tools ?? []).map(t => t.function.name))
        const args = { workspace_id: 'local', task_id: taskId }, request_id = interactions.pendingPermissionIds()[0] ?? ''
        if (step === 2) {
          read = JSON.stringify(req.messages.filter(m => m.role === 'tool'))
          if (mode === 'manual wins') await client.call('permission_response', { request_id, response: 'reject' })
          if (mode === 'changed') await artifactStore.update(taskId, artifactId, { content: 'Changed plan' })
        }
        if (step > 2) failure = JSON.stringify(req.messages.filter(m => m.role === 'tool').slice(-1))
        const toolCalls: ToolCall[] = step === 1 ? [{ id: 'list', type: 'function', function: { name: 'pending_interactions', arguments: args } }]
          : step === 2 ? [{ id: 'decide', type: 'function', function: { name: 'answer_plan', arguments: { ...args, request_id, ...(mode === 'revise' ? { decision: 'revise', feedback } : { decision: 'continue' }) } } }] : []
        return { content: toolCalls.length ? '' : 'Reviewed.', thinking: '', usage: { inputTokens: 1, outputTokens: 1 }, toolCalls }
      }, async *stream(): AsyncGenerator<LlmDelta> {}, async close() {},
    }),
  })
  const client = connectInMemory(server)
  try {
    taskId = String((await client.call('initialize', { session_key: 'work', project_dir: root, session_owned_turns: true })).session_id)
    const session = (await runtime.setSessionMode('work', 'plan'))!, policy = session.permissionMode
    if (mode !== 'unrelated') artifactId = (await artifactStore.create(taskId, { title: 'Plan: deploy', kind: 'markdown', content: 'Test, then deploy.' })).id
    await artifactStore.create(taskId, { title: 'Meeting notes', kind: 'text', content: 'Not the plan.' })
    await client.call('superagent.open')
    const automatic = mode === 'auto' || mode === 'observe'
    if (automatic) await client.call('superagent.control', { autopilot: { enabled: true, mode } })
    await client.call('turn.submit', { session_key: 'work', text: 'Plan the deployment' })
    await until(() => client.notifications.some(e => e.method === 'approval_request' || e.method === 'turn_end'))
    const card = client.notifications.find(e => e.method === 'approval_request')?.params
    if (!card) throw new Error(JSON.stringify({ result, events: client.notifications.filter(e => ['notification', 'tool_result', 'turn_end'].includes(e.method)) }))
    const request_id = card?.request_id, review = { session_key: 'work', session_id: taskId, plan_request_id: request_id }
    if (mode === 'unrelated') {
      expect(card.plan_text).toBeUndefined()
      expect((await client.call('superagent.send', review)).ok).toBeFalse()
      expect((await client.call('permission_response', { request_id, response: 'reject' })).ok).toBeTrue()
      await until(() => client.notifications.some(e => e.method === 'turn_end'))
      return
    }
    expect(card).toMatchObject({ can_delegate_plan: true, plan_text: 'Test, then deploy.', plan_title: 'Plan: deploy' })
    if (mode === 'signed') {
      const signed = (principal: string, sessionId: string, method = 'plan_response') => {
        const params = { session_key: 'work', project_dir: root, request_id, ...(method === 'plan_response' ? { decision: 'continue' } : { response: 'approve' }) }
        const claims: HubAuthClaims = {
          hub_id: 'fixture-hub', principal_id: principal, principal_kind: 'agent', display_name: 'XERXES', workspace_id: 'w1', session_id: sessionId, method,
          params_hash: paramsHash(params), request_id: randomUUID(), nonce: randomUUID(), issued_at: Date.now(), expires_at: Date.now() + 10_000, scopes: ['permission.delegated'],
        }
        return client.call(method, { ...params, hub_auth: signHubAuth(claims, pair.privateKey) })
      }
      expect((await signed('other', taskId)).ok).toBeFalse()
      expect((await signed('xerxes-supervisor', 'other')).ok).toBeFalse()
      expect((await signed('xerxes-supervisor', taskId, 'permission_response')).ok).toBeFalse()
      expect((await signed('xerxes-supervisor', taskId)).ok).toBeTrue()
      expect((await signed('xerxes-supervisor', taskId)).error).toBe('Plan already decided')
      await until(() => client.notifications.some(e => e.method === 'turn_end'))
      expect(session.interactionMode).toBe('code'); expect(session.permissionMode).toBe(policy)
      return
    }
    if (!automatic) {
      expect(step).toBe(0)
      expect((await client.call('plan_response', { session_key: 'work', request_id, decision: 'continue' })).ok).toBeFalse()
      expect((await client.call('superagent.send', { ...review, session_id: 'wrong' })).ok).toBeFalse()
      const reply = await client.call('superagent.send', review)
      expect(reply).toMatchObject({ ok: true, accepted: true })
      await until(() => client.notifications.some(e => e.method === 'approval_response' || e.params.category === 'plan_review'))
      expect(tools.sort()).toEqual(['answer_plan', 'pending_interactions'])
    } else await until(() => step >= 3)
    expect(read).toContain('Test, then deploy.')
    const human = mode === 'manual wins' || mode === 'changed' || mode === 'observe'
    if (mode === 'observe') expect(failure).toContain('recorded')
    expect((await client.call('permission_response', { request_id, response: 'reject' })).ok).toBe(mode === 'changed' || mode === 'observe')
    await until(() => client.notifications.some(e => e.method === 'turn_end'))
    expect(session.interactionMode).toBe(human || mode === 'revise' ? 'plan' : 'code')
    expect(session.permissionMode).toBe(policy)
    if (mode === 'revise') expect(result).toContain(feedback)
    const responses = client.notifications.filter(e => e.method === 'approval_response')
    expect(responses).toHaveLength(1)
    expect(responses[0]?.params.decided_by).toBe(human ? undefined : 'xerxes')
    if (!human) expect(client.notifications.some(e => e.method === 'notification' && e.params.message === (mode === 'revise' ? `XERXES sent the plan back: ${feedback}` : 'XERXES continued with the plan'))).toBeTrue()
    expect((await client.call('superagent.send', review)).ok).toBeFalse()
  } finally {
    if (taskId) interactions.cancelSession(taskId)
    client.close(); await server.stop(); await rm(root, { recursive: true, force: true })
  }
})

test.each(['manual', 'auto', 'observe', 'first', 'unsure', 'wrong', 'unexpected tool', 'consent', 'paused'] as const)('native question handoff through local Superagent (%s)', async mode => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-delegated-question-')))
  const profileStore = new ProfileStore(join(root, 'profiles.json')), model = 'gpt-4o'
  profileStore.save({ name: 'fixture', provider: 'openrouter', apiKey: 'fixture', baseUrl: 'http://127.0.0.1:1', model, setActive: true })
  const interactions = new DaemonInteractionBoard()
  let taskId = '', requestId = '', step = 0, pendingRead = ''
  const replies: string[] = []
  const first = !['manual', 'auto', 'observe'].includes(mode)
  const prompt = mode === 'consent' ? 'Can I take over the screen for about 5 minutes to record the demo?' : 'Which report?'
  const exposed: string[] = []
  const runner = new AgentTurnRunner({
    interactions, model, tools: [{ type: 'function', function: { name: 'AskUserQuestionTool', description: 'Ask', parameters: { type: 'object' } } }],
    llm: { async *stream(req) {
      const completed = req.messages.find(m => m.role === 'tool')
      if (completed) {
        replies.push(String(completed.content))
        yield { content: 'Done' }
        return
      }
      yield { toolCalls: [{ id: 'ask', type: 'function', function: { name: 'AskUserQuestionTool', arguments: {
        id: 'report', question: prompt, options: ['Daily', 'Weekly'], allow_free_form: false,
      } } }] }
    } },
  })
  const runtime = new InMemoryDaemonRuntime(runner, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), model, interactions })
  const server = new DaemonServer({
    runtime, interactions, profileStore, skillDirectories: [], projectDirectory: root, socketPath: join(root, 'rpc.sock'),
    eventJournal: { directory: join(root, 'events') }, localSuperagentDbPath: join(root, 'local.sqlite'), autoTitle: false, autoSnapshotTurns: false,
    hubModelClientFactory: () => ({
      async complete(req): Promise<LlmCompletion> {
        step++
        if (step === 1) exposed.push(...(req.tools ?? []).map(t => t.function.name))
        if (mode === 'unexpected tool') return {
          content: '', thinking: '', usage: { inputTokens: 1, outputTokens: 1 },
          toolCalls: [{ id: 'stop', type: 'function', function: { name: 'task_stop', arguments: { workspace_id: 'local', task_id: taskId } } }],
        }
        if (mode === 'unsure') return { content: 'I am unsure.', thinking: '', usage: { inputTokens: 1, outputTokens: 1 }, toolCalls: [] }
        if (step === 2) pendingRead = JSON.stringify(req.messages.filter(m => m.role === 'tool'))
        const args = { workspace_id: 'local', task_id: taskId }
        const toolCalls: ToolCall[] = step === 1 ? [{ id: 'list', type: 'function', function: { name: 'pending_interactions', arguments: args } }]
          : step === 2 ? [{ id: 'answer', type: 'function', function: { name: 'answer_question', arguments: { ...args, request_id: mode === 'wrong' ? 'other' : interactions.pendingQuestionIds()[0] ?? '', answers: { report: 'Weekly' } } } }] : []
        return { content: toolCalls.length ? '' : 'Reviewed.', thinking: '', usage: { inputTokens: 1, outputTokens: 1 }, toolCalls }
      },
      async *stream(): AsyncGenerator<LlmDelta> {}, async close() {},
    }),
  })
  const client = connectInMemory(server)
  try {
    const opened = await client.call('initialize', { session_key: 'work', project_dir: root, session_owned_turns: true, superagent_questions: first })
    taskId = String(opened.session_id)
    await client.call('superagent.open')
    if (mode === 'paused') await client.call('superagent.control', { paused: true })
    if (mode === 'auto' || mode === 'observe') await client.call('superagent.control', { autopilot: { enabled: true, mode } })
    const submitted = await client.call('turn.submit', { session_key: 'work', text: 'Help me decide' })
    expect(submitted.ok).toBe(true)
    await until(() => client.notifications.some(e => e.method === 'question_request' || e.method === 'turn_end' || e.method === 'approval_request'))
    expect(client.notifications.some(e => e.method === 'question_request')).toBe(true)
    const question = client.notifications.find(e => e.method === 'question_request')!.params
    expect(question).toMatchObject({ questions: [{ id: 'report', question: prompt }] })
    expect(question.can_delegate).toBe(mode === 'consent' ? undefined : true)
    if (first) expect(question.superagent_review).toBe(mode === 'consent' ? 'needs_user' : 'reviewing')
    requestId = String(question.id)
    const delegation = { session_key: 'work', session_id: taskId, question_request_id: requestId }
    if (mode === 'manual') {
      expect(step).toBe(0)
      const rows = await client.call('session.active_list', { history_limit: 0 })
      expect(rows.sessions).toContainEqual(expect.objectContaining({ id: taskId, pending_interaction_count: 1 }))
      expect((await client.call('superagent.send', { ...delegation, session_id: 'wrong' })).accepted).toBe(false)
      const session = runtime.sessionStatus('work')!
      const nativeModel = session.model
      try {
        session.model = 'antigravity/gemini'
        expect((await client.call('superagent.send', delegation)).accepted).toBe(false)
      } finally {
        session.model = nativeModel
      }
      expect((await client.call('superagent.send', delegation)).accepted).toBe(true)
    }
    if (first && mode !== 'first') {
      await until(() => client.notifications.some(e => e.method === 'question_request' && e.params.superagent_review === 'needs_user'))
      const requests = client.notifications.filter(e => e.method === 'question_request' && e.params.superagent_review === 'needs_user')
      expect(requests.map(e => e.params.id)).toEqual([requestId])
      expect(replies).toEqual([])
      expect(step).toBe(mode === 'wrong' ? 2 : mode === 'unsure' || mode === 'unexpected tool' ? 1 : 0)
      expect((await client.call('superagent.send', delegation)).accepted).toBe(false)
      expect(client.notifications.some(e => e.method === 'superagent_event' && e.params.kind === 'message' &&
        (e.params.message as { text: string }).text.includes(prompt))).toBe(true)
      expect(interactions.pendingQuestionIds()).toEqual([requestId])
      expect((await client.call('question_response', { request_id: requestId, answers: { report: 'Daily' } })).ok).toBe(true)
      await until(() => client.notifications.some(e => e.method === 'turn_end'))
      expect(replies).toHaveLength(1)
      expect(replies[0]).not.toContain('answered_by')
      return
    }
    await until(() => step >= (first ? 2 : 3))
    if (first) expect(exposed.sort()).toEqual(['answer_question', 'pending_interactions'])
    if (mode === 'observe') {
      expect(replies).toEqual([])
      expect((await client.call('question_response', { request_id: requestId, answers: { report: 'Daily' } })).ok).toBe(true)
    }
    await until(() => client.notifications.some(e => e.method === 'turn_end'))
    if (first) expect(client.notifications.filter(e => e.method === 'question_request')).toHaveLength(1)
    expect(pendingRead).toContain(requestId)
    expect(pendingRead).toContain('Which report?')
    expect(pendingRead).toContain('Weekly')
    expect(replies).toHaveLength(1)
    expect(replies[0]).toContain(mode === 'observe' ? 'Daily' : 'Weekly')
    expect(replies[0]?.includes('answered_by')).toBe(mode !== 'observe')
    const response = client.notifications.find(e => e.method === 'question_response')?.params
    expect(response?.answered_by).toBe(mode === 'observe' ? undefined : 'superagent')
    expect((await client.call('superagent.send', delegation)).accepted).toBe(false)
    expect(interactions.pendingQuestionIds()).toEqual([])
  } finally {
    if (taskId) interactions.cancelSession(taskId)
    client.close(); await server.stop(); await rm(root, { recursive: true, force: true })
  }
})
