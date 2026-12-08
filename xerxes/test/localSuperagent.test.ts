// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { generateKeyPairSync, randomUUID } from 'node:crypto'
import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { createConnection, type Socket } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import { LocalSuperagent } from '../src/daemon/localSuperagent.js'
import { InMemoryDaemonRuntime, type DaemonEvent, type DaemonSession, type TurnRunControls, type TurnRunner } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { COMMAND_SPECS } from '../src/hub/commandRouter.js'
import { supervisorStepLabel } from '../src/hub/supervisor/runner.js'
import { validateSupervisorArguments } from '../src/hub/supervisor/schemas.js'
import type { LlmClient, LlmCompletion, LlmDelta } from '../src/llms/client.js'
import { paramsHash, signHubAuth, type HubAuthClaims } from '../src/security/hubAuthEnvelope.js'
import { enrollHub, hubMethodPolicy } from '../src/security/hubIdentityVerifier.js'
import type { ToolCall } from '../src/types/toolCalls.js'
import { parseSuperagentJobs, parseSuperagentMemory, parseSuperagentSchedules } from '../src/ui/superagent/jobs.js'

interface RawClient {
  call(method: string, params?: Record<string, unknown>): Promise<Record<string, unknown>>
  readonly notifications: Array<{ method: string; params: Record<string, unknown> }>
  close(): void
}

async function connectRaw(socketPath: string): Promise<RawClient> {
  const socket: Socket = createConnection(socketPath)
  await new Promise<void>((resolve, reject) => {
    socket.once('connect', resolve)
    socket.once('error', reject)
  })
  socket.setEncoding('utf8')
  const pending = new Map<number, { resolve: (v: Record<string, unknown>) => void; reject: (e: Error) => void }>()
  const notifications: Array<{ method: string; params: Record<string, unknown> }> = []
  let nextId = 1
  let buffer = ''
  socket.on('data', chunk => {
    buffer += chunk
    for (;;) {
      const idx = buffer.indexOf('\n')
      if (idx === -1) break
      const line = buffer.slice(0, idx).trim()
      buffer = buffer.slice(idx + 1)
      if (!line) continue
      const frame = JSON.parse(line) as Record<string, unknown>
      if (typeof frame.id === 'number') {
        const entry = pending.get(frame.id)
        if (!entry) continue
        pending.delete(frame.id)
        if (frame.error && typeof frame.error === 'object') {
          const err = frame.error as { message?: string }
          entry.reject(new Error(err.message ?? 'RPC error'))
        } else {
          entry.resolve((frame.result ?? {}) as Record<string, unknown>)
        }
      } else if (typeof frame.method === 'string') {
        const params = (frame.params ?? {}) as Record<string, unknown>
        if (frame.method === 'event' && typeof params.type === 'string') {
          notifications.push({
            method: params.type,
            params: ((params.payload ?? {}) as Record<string, unknown>),
          })
        } else {
          notifications.push({ method: frame.method, params })
        }
      }
    }
  })
  return {
    notifications,
    call(method: string, params: Record<string, unknown> = {}) {
      const id = nextId++
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject })
        socket.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`)
      })
    },
    close() {
      socket.destroy()
    },
  }
}

async function until(check: () => boolean, ms = 4000): Promise<void> {
  const deadline = Date.now() + ms
  while (!check()) {
    if (Date.now() > deadline) throw new Error('condition not reached')
    await Bun.sleep(15)
  }
}

function scriptedLlmFactory(
  responses: Array<{ text: string; toolCalls?: ToolCall[] }>,
  seenModels: Array<{ profile: string; model: string }> = [],
): (model: string, profile: { name: string }) => LlmClient {
  let index = 0
  return (model, profile) => {
    seenModels.push({ profile: profile.name, model })
    return {
      async complete(): Promise<LlmCompletion> {
        const next = responses[index++] ?? { text: 'Done.' }
        return {
          content: next.text,
          thinking: '',
          toolCalls: next.toolCalls ?? [],
          usage: { inputTokens: 12, outputTokens: 8 },
        }
      },
      async *stream(): AsyncGenerator<LlmDelta> {},
      async close() {},
    }
  }
}

test('local daemon Superagent opens, auto-selects local profile, runs God Agent tools, streams events, and persists config', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-superagent-')))
  await writeFile(join(root, 'README.md'), 'Hello from local workspace\n', 'utf8')
  const dbPath = join(root, 'local-superagent.sqlite')
  const profilesPath = join(root, 'profiles.json')
  const profileStore = new ProfileStore(profilesPath)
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
    runtime,
    socketPath,
    projectDirectory: root,
    profileStore,
    eventJournal: { directory: join(root, 'events') },
    autoTitle: false,
    autoSnapshotTurns: false,
    localSuperagentDbPath: dbPath,
    localSuperagentPersona: 'Offline local superagent test persona',
    hubModelClientFactory: factory,
  })
  let client: RawClient | undefined
  try {
    await server.start()
    client = await connectRaw(socketPath)

    // 1. superagent.open auto-selects the active local profile
    const opened = await client.call('superagent.open', {})
    expect(opened.ok).toBe(true)
    expect(typeof opened.hostname).toBe('string')
    expect(opened.config).toEqual({ profile: 'openrouter', model: 'anthropic/claude-sonnet-4', effort: null })
    expect(opened.working).toBe(false)
    expect(Array.isArray(opened.workspaces)).toBe(true)
    expect((opened.workspaces as Array<{ id: string; project_dir: string }>)[0]).toMatchObject({ id: 'local', project_dir: root })
    expect(opened.autopilot).toEqual({ enabled: false, mode: 'auto' })
    expect(opened.control).toMatchObject({ paused: false, killed: false })

    // 2. superagent.config switches to another local profile, validates against profileStore, and emits config event
    await expect(client.call('superagent.config', { profile: 'nonexistent', model: 'foo' })).rejects.toThrow('No provider profile')
    const cfgRes = await client.call('superagent.config', { profile: 'Gemini', model: 'gemini-2.5-pro', effort: null })
    expect(cfgRes).toEqual({ ok: true, config: { profile: 'Gemini', model: 'gemini-2.5-pro', effort: null } })
    expect(client.notifications.some(n => n.method === 'superagent_event' && n.params.kind === 'config')).toBe(true)

    // 3. superagent.send runs a full turn with local God Agent tools & streams superagent_event updates
    const sent = await client.call('superagent.send', { text: 'Read README, save preference, create schedule/job, and propose hub.status.' })
    expect(sent).toMatchObject({ ok: true, accepted: true })

    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { role?: string; text?: string })?.text === 'All local tools executed cleanly.',
      ),
    )

    // Model port used the swapped local profile/model
    expect(seenModels[0]).toEqual({ profile: 'Gemini', model: 'gemini-2.5-pro' })

    const superEvents = client.notifications.filter(n => n.method === 'superagent_event').map(n => n.params)
    expect(superEvents.some(e => e.kind === 'status' && e.working === true)).toBe(true)
    expect(superEvents.some(e => e.kind === 'status' && e.working === false)).toBe(true)
    expect(superEvents.some(e => e.kind === 'step')).toBe(true)
    const confEvent = superEvents.find(e => e.kind === 'confirmation')
    expect(confEvent).toBeDefined()
    const confId = (confEvent!.confirmation as { id: string }).id

    // 4. superagent.list returns jobs, memory, schedules matching TUI parsers
    const jobsRes = await client.call('superagent.list', { kind: 'jobs' })
    const jobs = parseSuperagentJobs(jobsRes)
    expect(jobs).toHaveLength(1)
    expect(jobs[0]).toMatchObject({ workspaceId: 'local', objective: 'Ship local Superagent', runtime: 'xerxes', model: 'gemini-2.5-pro' })

    const memRes = await client.call('superagent.list', { kind: 'memory' })
    const mem = parseSuperagentMemory(memRes)
    expect(mem).toHaveLength(1)
    expect(mem[0]).toMatchObject({ key: 'local_rule', kind: 'preference', tags: ['bun'] })

    const schedRes = await client.call('superagent.list', { kind: 'schedules' })
    const sched = parseSuperagentSchedules(schedRes)
    expect(sched).toHaveLength(1)
    expect(sched[0]).toMatchObject({ name: 'daily-check', cronExpr: '0 9 * * *', enabled: true })

    // 5. superagent.respond cancels pending risky action card cleanly
    const responded = await client.call('superagent.respond', { confirmation_id: confId, decision: 'cancel' })
    expect(responded).toEqual({ ok: true, state: 'cancelled' })

    // 6. superagent.control toggles pause + autopilot; paused refuses new sends
    const pausedRes = await client.call('superagent.control', {
      paused: true,
      autopilot: { enabled: true, mode: 'observe' },
    })
    expect(pausedRes.ok).toBe(true)
    expect(pausedRes.control).toMatchObject({ paused: true })
    expect(pausedRes.autopilot).toEqual({ enabled: true, mode: 'observe' })

    const blockedSend = await client.call('superagent.send', { text: 'Should be blocked while paused' })
    expect(blockedSend).toMatchObject({ ok: true, accepted: false })

    const resumedRes = await client.call('superagent.control', { paused: false })
    expect(resumedRes.control).toMatchObject({ paused: false })

    // 7. superagent.cancel returns cleanly when idle
    expect(await client.call('superagent.cancel', {})).toEqual({ ok: true, cancelled: false })
  } finally {
    client?.close()
    await server.stop()
  }

  // 8. Reopening a fresh DaemonServer preserves persisted config, memory, jobs, and schedules!
  const runtime2 = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
  const socketPath2 = join(root, 'daemon2.sock')
  const server2 = new DaemonServer({
    runtime: runtime2,
    socketPath: socketPath2,
    projectDirectory: root,
    profileStore,
    eventJournal: { directory: join(root, 'events2') },
    autoTitle: false,
    autoSnapshotTurns: false,
    localSuperagentDbPath: dbPath,
    localSuperagentPersona: 'Offline local superagent test persona',
    hubModelClientFactory: factory,
  })
  let client2: RawClient | undefined
  try {
    await server2.start()
    client2 = await connectRaw(socketPath2)
    const reopened = await client2.call('superagent.open', {})
    expect(reopened.config).toEqual({ profile: 'Gemini', model: 'gemini-2.5-pro', effort: null })
    expect((reopened.messages as unknown[]).length).toBeGreaterThanOrEqual(2)
    expect(parseSuperagentMemory(await client2.call('superagent.list', { kind: 'memory' }))).toHaveLength(1)
  } finally {
    client2?.close()
    await server2.stop()
    await rm(root, { recursive: true, force: true })
  }
})

test('local superagent RPCs refuse hub_auth callers (local clients only)', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-hubauth-')))
  const pair = generateKeyPairSync('ed25519')
  const enrollment = join(root, 'enrollment.json')
  enrollHub(enrollment, {
    hub_id: 'fixture-hub',
    public_key_pem: pair.publicKey.export({ type: 'spki', format: 'pem' }).toString(),
    project_dirs: [root],
  })
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    runtime,
    socketPath,
    projectDirectory: root,
    hubEnrollmentPath: enrollment,
    eventJournal: { directory: join(root, 'events') },
    autoTitle: false,
    autoSnapshotTurns: false,
    localSuperagentDbPath: join(root, 'local-superagent.sqlite'),
  })
  let client: RawClient | undefined
  try {
    await server.start()
    client = await connectRaw(socketPath)
    const bareParams = { project_dir: root }
    const claims: HubAuthClaims = {
      hub_id: 'fixture-hub',
      principal_id: 'remote-user',
      principal_kind: 'user',
      display_name: 'Remote',
      workspace_id: 'w1',
      method: 'superagent.open',
      params_hash: paramsHash(bareParams),
      request_id: randomUUID(),
      nonce: randomUUID(),
      issued_at: Date.now(),
      expires_at: Date.now() + 10_000,
      scopes: ['session.read'],
    }
    await expect(
      client.call('superagent.open', { ...bareParams, hub_auth: signHubAuth(claims, pair.privateKey) }),
    ).rejects.toThrow()
  } finally {
    client?.close()
    await server.stop()
    await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent task.start creates exactly 1 session, executes prompt, and powers tasks_list/task_tail/task_digest/tasks_search', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-taskstart-')))
  const dbPath = join(root, 'local-superagent.sqlite')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  const submittedTurns: Array<{ sessionId: string; text: string }> = []
  const turnRunner: TurnRunner = {
    async *run(session: DaemonSession, text: string): AsyncIterable<DaemonEvent> {
      submittedTurns.push({ sessionId: session.id, text })
      yield { type: 'text_part', payload: { text: 'Found SQLite WAL benchmarks.' } }
    },
  }

  let discoveredTaskId = ''
  const toolOutputs: string[] = []
  let callIndex = 0
  const factory = (_model: string, _profile: { name: string }): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      for (const m of req.messages) {
        if (m.role === 'tool' && typeof m.content === 'string') {
          toolOutputs.push(m.content)
          const match = m.content.match(/"session_id":"([^"]+)"/)
          if (match?.[1]) discoveredTaskId = match[1]
        }
      }
      callIndex += 1
      if (callIndex === 1) {
        return {
          content: 'Starting a new research task.',
          thinking: '',
          toolCalls: [
            {
              id: 's1',
              type: 'function',
              function: {
                name: 'task_start',
                arguments: { workspace_id: 'local', text: 'Research Bun SQLite WAL performance' },
              },
            },
          ],
          usage: { inputTokens: 10, outputTokens: 10 },
        }
      }
      if (callIndex === 2) {
        return {
          content: `Started task ${discoveredTaskId}.`,
          thinking: '',
          toolCalls: [],
          usage: { inputTokens: 10, outputTokens: 10 },
        }
      }
      if (callIndex === 3) {
        return {
          content: 'Inspecting task state and history.',
          thinking: '',
          toolCalls: [
            { id: 'r1', type: 'function', function: { name: 'tasks_list', arguments: { workspace_id: 'local' } } },
            { id: 'r2', type: 'function', function: { name: 'task_tail', arguments: { workspace_id: 'local', task_id: discoveredTaskId } } },
            { id: 'r3', type: 'function', function: { name: 'task_digest', arguments: { workspace_id: 'local', task_id: discoveredTaskId } } },
            { id: 'r4', type: 'function', function: { name: 'tasks_search', arguments: { workspace_id: 'local', query: 'SQLite' } } },
          ],
          usage: { inputTokens: 10, outputTokens: 10 },
        }
      }
      return {
        content: 'Read task list, tail, digest, and search successfully.',
        thinking: '',
        toolCalls: [],
        usage: { inputTokens: 10, outputTokens: 10 },
      }
    },
    async *stream(): AsyncGenerator<LlmDelta> {},
    async close() {},
  })

  const runtime = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root,
    sessionDirectory: join(root, 'sessions'),
    model: 'anthropic/claude-sonnet-4',
  })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    runtime,
    socketPath,
    projectDirectory: root,
    profileStore,
    eventJournal: { directory: join(root, 'events') },
    autoTitle: false,
    autoSnapshotTurns: false,
    localSuperagentDbPath: dbPath,
    localSuperagentPersona: 'Offline local superagent task.start test',
    hubModelClientFactory: factory,
  })

  let client: RawClient | undefined
  try {
    await server.start()
    client = await connectRaw(socketPath)
    await client.call('superagent.open', {})
    // Enable Autopilot so task_start auto-dispatches (exact scenario from live bug report!)
    await client.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })

    const send1 = await client.call('superagent.send', { text: 'Start a research task on SQLite WAL.' })
    expect(send1).toMatchObject({ ok: true, accepted: true })

    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && typeof (n.params.message as { text?: string })?.text === 'string' && (n.params.message as { text: string }).text.startsWith('Started task '),
      ),
    )

    // CRITICAL INVARIANT: exactly 1 worker session created, prompt actually delivered & executed, NEVER unknown!
    expect(discoveredTaskId).not.toBe('')
    expect(runtime.listSessions()).toHaveLength(1)
    expect(runtime.listSessions()[0]!.id).toBe(discoveredTaskId)
    await until(() => submittedTurns.length === 1 && runtime.listSessions()[0]!.status === 'idle')
    expect(submittedTurns[0]).toEqual({ sessionId: discoveredTaskId, text: 'Research Bun SQLite WAL performance' })
    expect(toolOutputs.some(out => out.includes('"state":"accepted"') && out.includes(discoveredTaskId))).toBe(true)
    expect(toolOutputs.some(out => out.includes('not reported') || out.includes('"state":"unknown"'))).toBe(false)

    // Verify superagent_event ordering: status(true) -> step -> message -> status(false)
    const kinds = client.notifications
      .filter(n => n.method === 'superagent_event')
      .map(n => (n.params.kind === 'status' ? `status:${String(n.params.working)}` : String(n.params.kind)))
    const firstWorking = kinds.indexOf('status:true')
    const firstStep = kinds.indexOf('step')
    const firstIdle = kinds.indexOf('status:false')
    expect(firstWorking).toBeGreaterThanOrEqual(0)
    expect(firstStep).toBeGreaterThan(firstWorking)
    expect(firstIdle).toBeGreaterThan(firstStep)

    // Turn 2: inspect tasks_list, task_tail, task_digest, tasks_search against the real local session
    await client.call('superagent.send', { text: 'Check the task list, tail, digest, and search.' })
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Read task list, tail, digest, and search successfully.',
      ),
    )

    const allToolOut = toolOutputs.join('\n')
    expect(allToolOut).toContain(`"task_id":"${discoveredTaskId}"`)
    expect(allToolOut).toContain('Research Bun SQLite WAL performance')
    expect(allToolOut).toContain('Found SQLite WAL benchmarks.')
    expect(allToolOut).not.toContain('not active in its workspace')
  } finally {
    client?.close()
    await server.stop()
    await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent supports existing-task start, steer, goal.set, stop, session-only model.set, and effort validation', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-actions-')))
  const dbPath = join(root, 'local-superagent.sqlite')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key-1',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })
  profileStore.save({
    name: 'openai',
    provider: 'openai',
    apiKey: 'test-key-2',
    baseUrl: 'https://api.openai.com/v1',
    model: 'o3-mini',
    setActive: false,
  })
  profileStore.save({
    name: 'Gemini',
    provider: 'google',
    apiKey: 'test-key-3',
    baseUrl: 'https://generativelanguage.googleapis.com',
    model: 'gemini-2.5-pro',
    setActive: false,
  })
  profileStore.replaceModelCapabilities('openai', {
    'o3-mini': {
      reasoning: { supported: true, can_disable: true, efforts: ['low', 'medium', 'high'], default_effort: 'medium' },
    },
  })
  profileStore.replaceModelCapabilities('Gemini', {
    'gemini-2.5-pro': {
      reasoning: { supported: false, can_disable: false, efforts: [] },
    },
  })

  const drainedSteers: string[] = []
  let turnStarted = false
  let turnAborted = false
  const turnRunner: TurnRunner = {
    async *run(_session: DaemonSession, _text: string, signal: AbortSignal, controls?: TurnRunControls): AsyncIterable<DaemonEvent> {
      turnStarted = true
      yield { type: 'text_part', payload: { text: 'Working...' } }
      while (!signal.aborted) {
        for (const steer of controls?.drainSteer?.() ?? []) {
          drainedSteers.push(typeof steer === 'string' ? steer : steer.text)
        }
        await Bun.sleep(15)
      }
      turnAborted = true
    },
  }

  const runtime = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root,
    sessionDirectory: join(root, 'sessions'),
    model: 'anthropic/claude-sonnet-4',
  })
  const existingSession = await runtime.openSession('tui:existing-1', undefined, {
    cwd: root,
    model: 'anthropic/claude-sonnet-4',
  })
  const taskId = existingSession.id

  const toolOutputs: string[] = []
  let step = 0
  const factory = (_model: string, _profile: { name: string }): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      for (const m of req.messages) {
        if (m.role === 'tool' && typeof m.content === 'string') toolOutputs.push(m.content)
      }
      step += 1
      if (step === 1) {
        return {
          content: '',
          thinking: '',
          toolCalls: [
            { id: 'a1', type: 'function', function: { name: 'task_start', arguments: { workspace_id: 'local', task_id: taskId, text: 'Run long benchmark' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 },
        }
      }
      if (step === 2) {
        return { content: 'Started turn on existing task.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
      }
      if (step === 3) {
        return {
          content: '',
          thinking: '',
          toolCalls: [
            { id: 'a2', type: 'function', function: { name: 'task_steer', arguments: { workspace_id: 'local', task_id: taskId, text: 'Prioritize p99 latency' } } },
            {
              id: 'a3',
              type: 'function',
              function: {
                name: 'goal_set',
                arguments: {
                  workspace_id: 'local',
                  task_id: taskId,
                  expected_revision: 0,
                  objective: 'Measure p99 latency',
                  criteria: [{ id: 'p99', description: 'Record p99 under 5ms' }],
                },
              },
            },
          ],
          usage: { inputTokens: 8, outputTokens: 8 },
        }
      }
      if (step === 4) {
        return { content: 'Steered and set goal.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
      }
      if (step === 5) {
        return {
          content: '',
          thinking: '',
          toolCalls: [
            { id: 'a4', type: 'function', function: { name: 'task_stop', arguments: { workspace_id: 'local', task_id: taskId } } },
            { id: 'a5', type: 'function', function: { name: 'model_set', arguments: { workspace_id: 'local', task_id: taskId, provider_profile: 'Gemini', model: 'gemini-2.5-pro' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 },
        }
      }
      return { content: 'Stopped task and switched session model.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {},
    async close() {},
  })

  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    runtime,
    socketPath,
    projectDirectory: root,
    profileStore,
    eventJournal: { directory: join(root, 'events') },
    autoTitle: false,
    autoSnapshotTurns: false,
    localSuperagentDbPath: dbPath,
    localSuperagentPersona: 'Offline local superagent actions test',
    hubModelClientFactory: factory,
  })

  let client: RawClient | undefined
  try {
    await server.start()
    client = await connectRaw(socketPath)
    await client.call('superagent.open', {})
    await client.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })

    // 1. Start turn on existing idle task
    await client.call('superagent.send', { text: 'Start benchmark on existing session.' })
    await until(() =>
      turnStarted && client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Started turn on existing task.',
      ),
    )

    // 2. Steer running task + set goal
    await client.call('superagent.send', { text: 'Steer it and set the goal.' })
    await until(() =>
      drainedSteers.includes('Prioritize p99 latency') && client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Steered and set goal.',
      ),
    )
    expect(toolOutputs.some(out => out.includes('"delivered":true'))).toBe(true)

    // 3. Stop running task + change session model (session-only!)
    await client.call('superagent.send', { text: 'Stop it and switch its model to Gemini.' })
    await until(() =>
      turnAborted && client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Stopped task and switched session model.',
      ),
    )
    expect(toolOutputs.some(out => out.includes('"stopped":true'))).toBe(true)
    expect(runtime.sessionStatus('tui:existing-1')?.model).toBe('gemini-2.5-pro')
    // Default active profile model was NOT mutated!
    expect(profileStore.active()?.model).toBe('anthropic/claude-sonnet-4')

    // 4. superagent.config validates reasoning effort and clears unsupported effort on model switch
    const withEffort = await client.call('superagent.config', { profile: 'openai', model: 'o3-mini', effort: 'high' })
    expect(withEffort).toEqual({ ok: true, config: { profile: 'openai', model: 'o3-mini', effort: 'high' } })
    await expect(
      client.call('superagent.config', { profile: 'openai', model: 'o3-mini', effort: 'bogus-effort' }),
    ).rejects.toThrow('Unsupported thinking effort')
    // Switching to a model that does not support 'high' automatically resets stale effort to null!
    const switchedModel = await client.call('superagent.config', { profile: 'Gemini', model: 'gemini-2.5-pro' })
    expect(switchedModel).toEqual({ ok: true, config: { profile: 'Gemini', model: 'gemini-2.5-pro', effort: null } })
  } finally {
    client?.close()
    await server.stop()
    await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent tracks interacted tasks in superagent.open and streams working -> idle transitions via superagent_event', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-tasks-stream-')))
  const dbPath = join(root, 'local-superagent.sqlite')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  let releaseWorker: (() => void) | undefined
  const workerGate = new Promise<void>(resolve => {
    releaseWorker = resolve
  })
  const turnRunner: TurnRunner = {
    async *run(): AsyncIterable<DaemonEvent> {
      yield { type: 'text_part', payload: { text: 'Investigating...' } }
      await workerGate
      yield { type: 'text_part', payload: { text: 'All done.' } }
    },
  }

  let createdTaskId = ''
  let modelStep = 0
  const factory = (_model: string, _profile: { name: string }): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      for (const m of req.messages) {
        if (m.role === 'tool' && typeof m.content === 'string') {
          const match = m.content.match(/"session_id":"([^"]+)"/)
          if (match?.[1]) createdTaskId = match[1]
        }
      }
      modelStep += 1
      if (modelStep === 1) {
        return {
          content: '',
          thinking: '',
          toolCalls: [
            { id: 't1', type: 'function', function: { name: 'task_start', arguments: { workspace_id: 'local', text: 'Investigate memory usage' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 },
        }
      }
      return { content: 'Worker started.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {},
    async close() {},
  })

  const runtime = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root,
    sessionDirectory: join(root, 'sessions'),
    model: 'anthropic/claude-sonnet-4',
  })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    runtime,
    socketPath,
    projectDirectory: root,
    profileStore,
    eventJournal: { directory: join(root, 'events') },
    autoTitle: false,
    autoSnapshotTurns: false,
    localSuperagentDbPath: dbPath,
    localSuperagentPersona: 'Offline local superagent tasks stream test',
    localSuperagentTaskPollMs: 30,
    hubModelClientFactory: factory,
  })

  let client: RawClient | undefined
  try {
    await server.start()
    client = await connectRaw(socketPath)

    // 1. superagent.open includes `tasks`
    const opened = await client.call('superagent.open', {})
    expect(Array.isArray(opened.tasks)).toBe(true)
    expect(opened.tasks).toEqual([])

    await client.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })
    await client.call('superagent.send', { text: 'Start a worker to investigate memory usage.' })

    // 2. task_start tags the session relation='started' and streams superagent_event { kind: 'tasks' } while working
    await until(() =>
      createdTaskId !== '' && client!.notifications.some(n => {
        if (n.method !== 'superagent_event' || n.params.kind !== 'tasks') return false
        const tasks = n.params.tasks as Array<Record<string, unknown>> | undefined
        return Array.isArray(tasks) && tasks.some(t => t.id === createdTaskId && t.relation === 'started' && t.status === 'working')
      }),
    )

    const workingEvent = client.notifications.find(n => {
      if (n.method !== 'superagent_event' || n.params.kind !== 'tasks') return false
      const tasks = n.params.tasks as Array<Record<string, unknown>> | undefined
      return Array.isArray(tasks) && tasks.some(t => t.id === createdTaskId && t.status === 'working')
    })
    const workingTask = (workingEvent!.params.tasks as Array<Record<string, unknown>>).find(t => t.id === createdTaskId)!
    expect(workingTask).toMatchObject({
      id: createdTaskId,
      workspace_id: 'local',
      status: 'working',
      model: 'anthropic/claude-sonnet-4',
      active_subagents: 0,
      total_subagents: 0,
      pending_count: 0,
      relation: 'started',
    })
    expect(typeof workingTask.touched_at).toBe('number')
    expect(typeof workingTask.updated_at).toBe('string')

    // 3. Release worker -> watcher streams working -> idle transition automatically
    releaseWorker!()
    await until(() =>
      client!.notifications.some(n => {
        if (n.method !== 'superagent_event' || n.params.kind !== 'tasks') return false
        const tasks = n.params.tasks as Array<Record<string, unknown>> | undefined
        return Array.isArray(tasks) && tasks.some(t => t.id === createdTaskId && t.relation === 'started' && t.status === 'idle')
      }),
    )

    // 4. Subsequent superagent.open reflects settled idle task with relation='started'
    const reopened = await client.call('superagent.open', {})
    const openTasks = reopened.tasks as Array<Record<string, unknown>>
    expect(openTasks).toHaveLength(1)
    expect(openTasks[0]).toMatchObject({ id: createdTaskId, status: 'idle', relation: 'started' })

    // 5. Once settled, watcher stops and emits no duplicate tasks frames
    const countAfterIdle = client.notifications.filter(n => n.method === 'superagent_event' && n.params.kind === 'tasks').length
    await Bun.sleep(100)
    const countLater = client.notifications.filter(n => n.method === 'superagent_event' && n.params.kind === 'tasks').length
    expect(countLater).toBe(countAfterIdle)
  } finally {
    releaseWorker?.()
    client?.close()
    await server.stop()
    await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent task_tail preserves >2000-char replies & supports after, task_records works natively, and touchedSessions survives restart', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-tail-records-')))
  const dbPath = join(root, 'local-superagent.sqlite')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  const longFinalAnswer = `DETAILED_REPORT_START ${'A'.repeat(2400)} DETAILED_REPORT_END`
  const turnRunner: TurnRunner = {
    async *run(session: DaemonSession): AsyncIterable<DaemonEvent> {
      session.toolExecutions.push({
        name: 'WebSearch',
        status: 'done',
        result: 'Benchmark needle: WAL_SYNC_FAST_42',
        timestamp: Date.now(),
      })
      yield { type: 'text_part', payload: { text: longFinalAnswer } }
    },
  }

  let workerTaskId = ''
  const capturedTools: Record<string, string> = {}
  let modelStep = 0
  const factory = (_model: string, _profile: { name: string }): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      for (const m of req.messages) {
        if (m.role === 'tool' && typeof m.content === 'string') {
          if (m.name) capturedTools[`${m.name}:${m.tool_call_id ?? ''}`] = m.content
          const match = m.content.match(/"session_id":"([^"]+)"/)
          if (match?.[1]) workerTaskId = match[1]
        }
      }
      modelStep += 1
      if (modelStep === 1) {
        return {
          content: '',
          thinking: '',
          toolCalls: [
            { id: 'start1', type: 'function', function: { name: 'task_start', arguments: { workspace_id: 'local', text: 'Write long benchmark report' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 },
        }
      }
      if (modelStep === 2) {
        return { content: 'Worker started.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
      }
      if (modelStep === 3) {
        return {
          content: '',
          thinking: '',
          toolCalls: [
            { id: 'tail_full', type: 'function', function: { name: 'task_tail', arguments: { workspace_id: 'local', task_id: workerTaskId } } },
            { id: 'tail_after', type: 'function', function: { name: 'task_tail', arguments: { workspace_id: 'local', task_id: workerTaskId, after: 1 } } },
            { id: 'rec_all', type: 'function', function: { name: 'task_records', arguments: { workspace_id: 'local', task_id: workerTaskId, limit: 2 } } },
            { id: 'rec_query', type: 'function', function: { name: 'task_records', arguments: { workspace_id: 'local', task_id: workerTaskId, kind: 'results', query: 'WAL_SYNC_FAST_42' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 },
        }
      }
      return { content: 'Read full tail and retained records.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {},
    async close() {},
  })

  const runtime = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root,
    sessionDirectory: join(root, 'sessions'),
    model: 'anthropic/claude-sonnet-4',
  })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    runtime,
    socketPath,
    projectDirectory: root,
    profileStore,
    eventJournal: { directory: join(root, 'events') },
    autoTitle: false,
    autoSnapshotTurns: false,
    localSuperagentDbPath: dbPath,
    localSuperagentPersona: 'Offline local superagent tail/records test',
    hubModelClientFactory: factory,
  })

  let client: RawClient | undefined
  try {
    await server.start()
    client = await connectRaw(socketPath)
    await client.call('superagent.open', {})
    await client.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })
    await client.call('superagent.send', { text: 'Start benchmark report worker.' })

    await until(() =>
      workerTaskId !== '' && runtime.listSessions().some(s => s.id === workerTaskId && s.status === 'idle'),
    )
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Worker started.',
      ),
    )

    // Turn 2: call task_tail (full + after:1) and task_records (paginated + query filtered)
    await client.call('superagent.send', { text: 'Read full final report and records.' })
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Read full tail and retained records.',
      ),
    )

    const fullTail = capturedTools['task_tail:tail_full'] ?? ''
    expect(fullTail).toContain('DETAILED_REPORT_START')
    expect(fullTail).toContain('DETAILED_REPORT_END')

    const afterTail = capturedTools['task_tail:tail_after'] ?? ''
    expect(afterTail).toContain('"after":1')
    expect(afterTail).toContain('"total_steps":')
    expect(afterTail).toContain('DETAILED_REPORT_END')

    const recAll = capturedTools['task_records:rec_all'] ?? ''
    expect(recAll).not.toContain('unavailable on this Hub')
    expect(recAll).toContain('"has_more":true')
    expect(recAll).toContain('"before":"local-rec:')

    const recQuery = capturedTools['task_records:rec_query'] ?? ''
    expect(recQuery).toContain('WAL_SYNC_FAST_42')
  } finally {
    client?.close()
    await server.stop()
  }

  // Restart a fresh DaemonServer sharing the same local-superagent.sqlite DB WITH ZERO sessions open in memory:
  // `touchedSessions` MUST hydrate from `hub_supervisor_actions` AND `tasksSnapshot()` MUST include it even when `ws.sessions` is empty!
  const runtime2 = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root,
    sessionDirectory: join(root, 'sessions'),
    model: 'anthropic/claude-sonnet-4',
  })
  expect(runtime2.listSessions()).toHaveLength(0)
  const socketPath2 = join(root, 'daemon2.sock')
  const server2 = new DaemonServer({
    runtime: runtime2,
    socketPath: socketPath2,
    projectDirectory: root,
    profileStore,
    eventJournal: { directory: join(root, 'events2') },
    autoTitle: false,
    autoSnapshotTurns: false,
    localSuperagentDbPath: dbPath,
    localSuperagentPersona: 'Offline local superagent restart hydration test',
    hubModelClientFactory: factory,
  })
  let client2: RawClient | undefined
  try {
    await server2.start()
    client2 = await connectRaw(socketPath2)
    const reopened = await client2.call('superagent.open', {})
    const tasks = reopened.tasks as Array<Record<string, unknown>>
    const persisted = tasks.find(t => t.id === workerTaskId)
    expect(persisted).toBeDefined()
    expect(persisted).toMatchObject({
      id: workerTaskId,
      workspace_id: 'local',
      status: 'idle',
      relation: 'started',
      title: 'Write long benchmark report',
    })
  } finally {
    client2?.close()
    await server2.stop()
    await rm(root, { recursive: true, force: true })
  }
})

test('task_start supports runtime claude-code/codex/antigravity locally, blocks antigravity on remote Hub, and never silently falls back on acp.connect failure', async () => {
  // 1. Schema allows claude-code/codex/antigravity, while remote Hub policy & COMMAND_SPECS stay fail-closed on antigravity
  expect(validateSupervisorArguments('task_start', { workspace_id: 'local', text: 'hi', runtime: 'claude-code' }).ok).toBe(true)
  expect(validateSupervisorArguments('task_start', { workspace_id: 'local', text: 'hi', runtime: 'codex' }).ok).toBe(true)
  expect(validateSupervisorArguments('task_start', { workspace_id: 'local', text: 'hi', runtime: 'xerxes' }).ok).toBe(true)
  expect(validateSupervisorArguments('task_start', { workspace_id: 'local', text: 'hi', runtime: 'antigravity' }).ok).toBe(true)

  expect(hubMethodPolicy('acp.connect', { agent_id: 'claude-code' })).toEqual({ kind: 'scope', scope: 'session.submit' })
  expect(hubMethodPolicy('acp.connect', { agent_id: 'codex' })).toEqual({ kind: 'scope', scope: 'session.submit' })
  expect(hubMethodPolicy('acp.connect', { agent_id: 'antigravity' }).kind).toBe('refused')
  expect(hubMethodPolicy('acp.connect', { agent_id: 'claude-code', command: '/bin/sh' }).kind).toBe('refused')
  expect(() => COMMAND_SPECS['acp.connect'].build({ agent_id: 'antigravity' }, 'cmd-1')).toThrow(/claude-code.*codex/)

  // 2. End-to-end LocalSuperagent execution: claude-code, antigravity (plain prompt only), and acp.connect failure
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-acp-runtime-')))
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  const rpcLog: Array<{ method: string; params: Readonly<Record<string, unknown>> }> = []
  let connectShouldFail = false
  let openedKey = ''
  let openedSeq = 0
  const sessions: Record<string, unknown>[] = []
  const events: Array<Record<string, unknown>> = []
  let modelStep = 0
  const toolOutputs: string[] = []

  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'),
    hostname: 'test-mac',
    profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions }],
    callLocalRpc: async (method, params) => {
      rpcLog.push({ method, params })
      if (method === 'session.open') {
        openedSeq += 1
        openedKey = String(params.session_key)
        const id = `acp-sess-${openedSeq}`
        sessions.push({ id, key: openedKey, status: 'idle', model: 'anthropic/claude-sonnet-4' })
        return { ok: true, session: { id, key: openedKey } }
      }
      if (method === 'session.active_list') {
        return { ok: true, sessions }
      }
      if (method === 'acp.connect') {
        if (connectShouldFail) {
          return { ok: false, error: 'Claude Code CLI is not installed or not logged in.' }
        }
        return { ok: true, binding: { agent_id: params.agent_id, name: String(params.agent_id), connected: true } }
      }
      if (method === 'turn.submit') {
        return { ok: true }
      }
      return { ok: true }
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
          ok: true,
          text: '',
          tool_calls: [{
            id: 'c1',
            name: 'task_start',
            arguments: JSON.stringify({ workspace_id: 'local', text: 'Run Claude Code research', runtime: 'claude-code' }),
          }],
          usage: { input_tokens: 5, output_tokens: 5 },
        }
      }
      if (modelStep === 2) return { ok: true, text: 'Started Claude Code task.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
      if (modelStep === 3) {
        return {
          ok: true,
          text: '',
          tool_calls: [{
            id: 'c-agy',
            name: 'task_start',
            arguments: JSON.stringify({ workspace_id: 'local', text: 'Audit README for broken links', runtime: 'antigravity' }),
          }],
          usage: { input_tokens: 5, output_tokens: 5 },
        }
      }
      if (modelStep === 4) return { ok: true, text: 'Started Antigravity task.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
      if (modelStep === 5) {
        return {
          ok: true,
          text: '',
          tool_calls: [{
            id: 'c2',
            name: 'task_start',
            arguments: JSON.stringify({ workspace_id: 'local', text: 'Should fail cleanly', runtime: 'claude-code' }),
          }],
          usage: { input_tokens: 5, output_tokens: 5 },
        }
      }
      return { ok: true, text: 'Reported acp.connect failure.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
    },
    broadcast: (_type, payload) => {
      events.push(payload)
    },
    persona: 'Offline ACP runtime test',
  })

  try {
    agent.open({})
    await agent.control({ autopilot: { enabled: true, mode: 'auto' } })

    // Success path 1: session.open -> acp.connect(agent_id='claude-code') -> turn.submit
    await agent.send({ text: 'Start a Claude Code research task.' })
    await until(() =>
      events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Started Claude Code task.'),
    )

    const methods1 = rpcLog.filter(entry => entry.method !== 'session.active_list').map(entry => entry.method)
    expect(methods1).toEqual(['session.open', 'acp.connect', 'turn.submit'])
    const connectCall = rpcLog.find(entry => entry.method === 'acp.connect')!
    expect(connectCall.params).toMatchObject({ session_key: openedKey, agent_id: 'claude-code' })
    expect(toolOutputs.some(out => out.includes('"state":"accepted"') && out.includes('"session_id":"acp-sess-1"'))).toBe(true)

    // Success path 2: Local owner Antigravity delegation -> session.open -> acp.connect(agent_id='antigravity') -> plain prompt turn.submit
    rpcLog.length = 0
    await agent.send({ text: 'Delegate README link audit to local Antigravity.' })
    await until(() =>
      events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Started Antigravity task.'),
    )
    const methodsAgy = rpcLog.filter(entry => entry.method !== 'session.active_list').map(entry => entry.method)
    expect(methodsAgy).toEqual(['session.open', 'acp.connect', 'turn.submit'])
    const agyConnect = rpcLog.find(entry => entry.method === 'acp.connect')!
    expect(agyConnect.params).toMatchObject({ session_key: openedKey, agent_id: 'antigravity' })
    expect(agyConnect.params.command).toBeUndefined()
    expect(agyConnect.params.args).toBeUndefined()
    const agySubmit = rpcLog.find(entry => entry.method === 'turn.submit')!
    expect(agySubmit.params.text).toBe('Audit README for broken links')

    // Failure path: acp.connect fails -> MUST NOT call turn.submit or silently fall back to xerxes!
    rpcLog.length = 0
    connectShouldFail = true
    await agent.send({ text: 'Try starting another Claude Code task while uninstalled.' })
    await until(() =>
      events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Reported acp.connect failure.'),
    )
    const methods2 = rpcLog.filter(entry => entry.method !== 'session.active_list').map(entry => entry.method)
    expect(methods2).toEqual(['session.open', 'acp.connect'])
    expect(toolOutputs.some(out => out.includes('Claude Code CLI is not installed'))).toBe(true)
  } finally {
    agent.close()
    await rm(root, { recursive: true, force: true })
  }
})

test('superagent.cancel immediately aborts in-flight LLM request via AbortSignal and clears working status', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-cancel-')))
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  let llmStarted = false
  let llmAborted = false
  const factory = (): LlmClient => ({
    async complete(_req, signal): Promise<LlmCompletion> {
      llmStarted = true
      await new Promise<void>((_resolve, reject) => {
        if (signal?.aborted) {
          llmAborted = true
          reject(new Error('aborted'))
          return
        }
        signal?.addEventListener('abort', () => {
          llmAborted = true
          reject(new Error('aborted'))
        }, { once: true })
      })
      return { content: 'never', thinking: '', toolCalls: [], usage: { inputTokens: 1, outputTokens: 1 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {},
    async close() {},
  })

  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    runtime,
    socketPath,
    projectDirectory: root,
    profileStore,
    eventJournal: { directory: join(root, 'events') },
    autoTitle: false,
    autoSnapshotTurns: false,
    localSuperagentDbPath: join(root, 'local-superagent.sqlite'),
    localSuperagentPersona: 'Cancel test',
    hubModelClientFactory: factory,
  })
  let client: RawClient | undefined
  try {
    await server.start()
    client = await connectRaw(socketPath)
    await client.call('superagent.open', {})
    await client.call('superagent.send', { text: 'Start a slow request' })
    await until(() => llmStarted)

    const cancelRes = await client.call('superagent.cancel', {})
    expect(cancelRes).toEqual({ ok: true, cancelled: true })
    await until(() => llmAborted)
    await until(() =>
      client!.notifications.some(n => n.method === 'superagent_event' && n.params.kind === 'status' && n.params.working === false),
    )
    const reopened = await client.call('superagent.open', {})
    expect(reopened.working).toBe(false)
  } finally {
    client?.close()
    await server.stop()
    await rm(root, { recursive: true, force: true })
  }
})

test('propose_risky_action delete works without expected_revision, rejects TOCTOU drift, and preserves >5000-char replies', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-risk-long-')))
  const deletePath = join(root, 'delete-me.txt')
  const driftPath = join(root, 'drift-me.txt')
  await writeFile(deletePath, 'disposable\n', 'utf8')
  await writeFile(driftPath, 'original\n', 'utf8')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  const longReply = `LONG_REPORT_START ${'X'.repeat(5800)} LONG_REPORT_END`
  let step = 0
  const factory = (): LlmClient => ({
    async complete(): Promise<LlmCompletion> {
      step += 1
      if (step === 1) {
        return {
          content: '',
          thinking: '',
          toolCalls: [
            { id: 'd1', type: 'function', function: { name: 'propose_risky_action', arguments: { workspace_id: 'local', operation: 'delete', target: 'delete-me.txt', details: 'Delete disposable marker' } } },
            { id: 'd2', type: 'function', function: { name: 'propose_risky_action', arguments: { workspace_id: 'local', operation: 'delete', target: 'drift-me.txt', expected_revision: 'current', details: 'Delete drift marker' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 },
        }
      }
      return { content: longReply, thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 20 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {},
    async close() {},
  })

  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    runtime,
    socketPath,
    projectDirectory: root,
    profileStore,
    eventJournal: { directory: join(root, 'events') },
    autoTitle: false,
    autoSnapshotTurns: false,
    localSuperagentDbPath: join(root, 'local-superagent.sqlite'),
    localSuperagentPersona: 'Risk and long reply test',
    hubModelClientFactory: factory,
  })
  let client: RawClient | undefined
  try {
    await server.start()
    client = await connectRaw(socketPath)
    await client.call('superagent.open', {})
    await client.call('superagent.send', { text: 'Propose deleting delete-me.txt and drift-me.txt and send a long report.' })
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && typeof (n.params.message as { text?: string })?.text === 'string' && (n.params.message as { text: string }).text.includes('LONG_REPORT_END'),
      ),
    )

    // Long >5,000-char reply was NOT clipped at 4,000 chars
    const opened = await client.call('superagent.open', {})
    const msgs = opened.messages as Array<{ role: string; text: string }>
    const reply = msgs.find(m => m.role === 'xerxes' && m.text.includes('LONG_REPORT_START'))
    expect(reply?.text).toContain('LONG_REPORT_END')
    expect(reply!.text.length).toBeGreaterThan(5500)

    // Both confirmation cards were created with live stamped revisions; files still exist before Confirm
    const cards = opened.confirmations as Array<{ id: string; summary: string; state: string }>
    const deleteCard = cards.find(c => c.summary.includes('delete-me.txt'))
    const driftCard = cards.find(c => c.summary.includes('drift-me.txt'))
    expect(deleteCard?.state).toBe('pending')
    expect(driftCard?.state).toBe('pending')
    expect(existsSync(deletePath)).toBe(true)
    expect(existsSync(driftPath)).toBe(true)

    // Confirm delete-me.txt -> actually deletes file on disk!
    const confirmDelete = await client.call('superagent.respond', { confirmation_id: deleteCard!.id, decision: 'confirm' })
    expect(confirmDelete).toEqual({ ok: true, state: 'confirmed' })
    expect(existsSync(deletePath)).toBe(false)

    // Mutate drift-me.txt BEFORE confirming -> TOCTOU drift MUST refuse deletion!
    await writeFile(driftPath, 'modified-content-longer-than-original\n', 'utf8')
    const confirmDrift = await client.call('superagent.respond', { confirmation_id: driftCard!.id, decision: 'confirm' })
    expect(confirmDrift.state).not.toBe('confirmed')
    expect(existsSync(driftPath)).toBe(true)
  } finally {
    client?.close()
    await server.stop()
    await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent fires job_review auto-wake, reports ACP model in tasks, and preserves task.start title after task.stop + restart', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-wake-acp-title-')))
  const dbPath = join(root, 'local-superagent.sqlite')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  let releaseWorker: (() => void) | undefined
  const workerGate = new Promise<void>(resolve => { releaseWorker = resolve })
  const turnRunner: TurnRunner = {
    async *run(_session: DaemonSession, _text: string, signal: AbortSignal): AsyncIterable<DaemonEvent> {
      yield { type: 'text_part', payload: { text: 'Running worker...' } }
      await Promise.race([
        workerGate,
        new Promise<void>(resolve => { signal.addEventListener('abort', () => resolve(), { once: true }) }),
      ])
    },
  }

  let jobId = ''
  let workerId = ''
  const receivedPrompts: string[] = []
  let step = 0
  const factory = (): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      const serialized = JSON.stringify(req.messages)
      receivedPrompts.push(serialized)
      for (const m of req.messages) {
        if (m.role === 'tool' && typeof m.content === 'string') {
          const jMatch = m.content.match(/"id":"(job-[^"]+)"/)
          if (jMatch?.[1]) jobId = jMatch[1]
          const sMatch = m.content.match(/"session_id":"([^"]+)"/)
          if (sMatch?.[1]) workerId = sMatch[1]
        }
      }
      step += 1
      if (step === 1) {
        return {
          content: '',
          thinking: '',
          toolCalls: [
            { id: 'j1', type: 'function', function: { name: 'job_create', arguments: { workspace_id: 'local', objective: 'Research KV cache compression', criteria: ['report written'] } } },
            { id: 's1', type: 'function', function: { name: 'task_start', arguments: { workspace_id: 'local', text: 'Research KV cache compression' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 },
        }
      }
      if (step === 2) {
        return {
          content: '',
          thinking: '',
          toolCalls: [
            { id: 'a1', type: 'function', function: { name: 'job_attach', arguments: { workspace_id: 'local', job_id: jobId, task_id: workerId, role: 'worker' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 },
        }
      }
      if (step === 3) {
        return { content: 'Attached worker to job.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
      }
      if (step === 4) {
        // Triggered automatically by job_review wake! Also call task_stop to test title preservation across restart.
        return {
          content: '',
          thinking: '',
          toolCalls: [
            { id: 'st1', type: 'function', function: { name: 'task_stop', arguments: { workspace_id: 'local', task_id: workerId } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 },
        }
      }
      return { content: 'Auto-reviewed completed job worker.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {},
    async close() {},
  })

  const runtime = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root,
    sessionDirectory: join(root, 'sessions'),
    model: 'anthropic/claude-sonnet-4',
  })
  // Also open a session with a saved external ACP binding to verify Bug #7 (ACP model reported in open.tasks)
  const acpSession = await runtime.openSession('tui:acp-demo', undefined, { cwd: root, model: 'anthropic/claude-sonnet-4' })
  acpSession.metadata.acp_binding = {
    agent_id: 'claude-code',
    name: 'Claude Code',
    transport: 'stdio',
    cwd: root,
    connected: true,
    current_model: 'opus',
  }

  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    runtime,
    socketPath,
    projectDirectory: root,
    profileStore,
    eventJournal: { directory: join(root, 'events') },
    autoTitle: false,
    autoSnapshotTurns: false,
    localSuperagentDbPath: dbPath,
    localSuperagentPersona: 'Job review auto-wake test',
    localSuperagentTaskPollMs: 30,
    hubModelClientFactory: factory,
  })
  let client: RawClient | undefined
  try {
    await server.start()
    client = await connectRaw(socketPath)
    const opened = await client.call('superagent.open', {})
    const acpTask = (opened.tasks as Array<Record<string, unknown>>).find(t => t.id === acpSession.id)
    expect(acpTask?.model).toBe('claude-code/opus')

    await client.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })
    await client.call('superagent.send', { text: 'Create a job and delegate KV cache research.' })
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Attached worker to job.',
      ),
    )

    // Release the worker -> local lifecycle watcher MUST emit turn_end -> triggers job_review auto-wake automatically!
    releaseWorker!()
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Auto-reviewed completed job worker.',
      ),
    )
    expect(receivedPrompts.some(p => p.includes('job_review') && p.includes(jobId))).toBe(true)
  } finally {
    releaseWorker?.()
    client?.close()
    await server.stop()
  }

  // Restart a fresh DaemonServer (zero live sessions) -> stopped worker MUST keep its original task.start title!
  const runtime2 = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root,
    sessionDirectory: join(root, 'sessions'),
    model: 'anthropic/claude-sonnet-4',
  })
  const socketPath2 = join(root, 'daemon2.sock')
  const server2 = new DaemonServer({
    runtime: runtime2,
    socketPath: socketPath2,
    projectDirectory: root,
    profileStore,
    eventJournal: { directory: join(root, 'events2') },
    autoTitle: false,
    autoSnapshotTurns: false,
    localSuperagentDbPath: dbPath,
    localSuperagentPersona: 'Restart title test',
    hubModelClientFactory: factory,
  })
  let client2: RawClient | undefined
  try {
    await server2.start()
    client2 = await connectRaw(socketPath2)
    const reopened = await client2.call('superagent.open', {})
    const persisted = (reopened.tasks as Array<Record<string, unknown>>).find(t => t.id === workerId)
    expect(persisted).toBeDefined()
    expect(persisted?.title).toBe('Research KV cache compression')
    expect(String(persisted?.title)).not.toContain('Pause the goal')
  } finally {
    client2?.close()
    await server2.stop()
    await rm(root, { recursive: true, force: true })
  }
})

test('async turn.submit fires zero premature turn_end and delivers real publishEvent turn_end job_review wake once even without polling', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-async-wake-')))
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  // Simulate real DaemonServer async turn.submit: turn.submit returns { ok: true }
  // while session.status is STILL 'idle' synchronously; only after job_attach runs
  // does the worker flip to 'working', emit turn_begin, finish, flip to 'idle', and emit turn_end.
  const sessions: Array<Record<string, unknown>> = []
  const events: Array<Record<string, unknown>> = []
  const jobReviewWakes: string[] = []
  let jobId = ''
  let workerId = ''
  let modelStep = 0

  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'),
    hostname: 'test-mac',
    profiles: profileStore,
    // Effectively disable polling so this test proves direct event forwarding (not timer luck) fires the wake.
    taskPollMs: 60_000,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions }],
    callLocalRpc: async (method, params) => {
      if (method === 'session.open') {
        const key = String(params.session_key)
        const id = 'async-worker-1'
        sessions.push({ id, key, status: 'idle', model: 'anthropic/claude-sonnet-4' })
        return { ok: true, session: { id, key } }
      }
      if (method === 'session.active_list') return { ok: true, sessions }
      if (method === 'turn.submit') {
        // Deliberately leave sessions[0].status === 'idle' synchronously (just like real server.ts:4648)!
        return { ok: true }
      }
      return { ok: true }
    },
    completeModel: async params => {
      const msgs = Array.isArray(params.messages) ? params.messages : []
      const serialized = JSON.stringify(msgs)
      if (serialized.includes('job_review')) jobReviewWakes.push(serialized)
      for (const m of msgs) {
        if (typeof m === 'object' && m !== null && (m as { role?: string }).role === 'tool') {
          const text = String((m as { content?: unknown }).content ?? '')
          const jMatch = text.match(/"id":"(job-[^"]+)"/)
          if (jMatch?.[1]) jobId = jMatch[1]
          const sMatch = text.match(/"session_id":"([^"]+)"/)
          if (sMatch?.[1]) workerId = sMatch[1]
        }
      }
      modelStep += 1
      if (modelStep === 1) {
        return {
          ok: true,
          text: '',
          tool_calls: [
            { id: 'j1', name: 'job_create', arguments: JSON.stringify({ workspace_id: 'local', objective: 'Verify async wake', criteria: ['done'] }) },
            { id: 't1', name: 'task_start', arguments: JSON.stringify({ workspace_id: 'local', text: 'Do async work' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 },
        }
      }
      if (modelStep === 2) {
        return {
          ok: true,
          text: '',
          tool_calls: [
            { id: 'a1', name: 'job_attach', arguments: JSON.stringify({ workspace_id: 'local', job_id: jobId, task_id: workerId, role: 'worker' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 },
        }
      }
      if (modelStep === 3) return { ok: true, text: 'Attached async worker.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
      return { ok: true, text: 'Reviewed async worker completion.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
    },
    broadcast: (_type, payload) => {
      events.push(payload)
    },
    persona: 'Async wake test',
  })

  try {
    agent.open({})
    await agent.control({ autopilot: { enabled: true, mode: 'auto' } })
    await agent.send({ text: 'Start job and attach async worker.' })
    await until(() =>
      events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Attached async worker.'),
    )

    // Before the worker actually starts/finishes, ZERO premature job_review wakes may have fired!
    expect(jobReviewWakes).toHaveLength(0)

    // Now simulate real DaemonServer.publishEvent forwarding turn_begin -> turn_end:
    sessions[0]!.status = 'working'
    agent.notifyWorkspaceEvent({
      workspace_id: 'local',
      session_id: workerId,
      type: 'turn_begin',
      payload: { session_id: workerId },
    })
    sessions[0]!.status = 'idle'
    agent.notifyWorkspaceEvent({
      workspace_id: 'local',
      session_id: workerId,
      type: 'turn_end',
      payload: { session_id: workerId, stop_reason: 'end_turn' },
    })

    await until(() =>
      events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Reviewed async worker completion.'),
    )
    expect(jobReviewWakes).toHaveLength(1)
    expect(jobReviewWakes[0]).toContain(jobId)
  } finally {
    agent.close()
    await rm(root, { recursive: true, force: true })
  }
})

test('queued user message submitted during an active turn ends with role user (never trailing assistant)', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-queued-order-')))
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  let releaseTurn1: (() => void) | undefined
  const turn1Gate = new Promise<void>(resolve => { releaseTurn1 = resolve })
  let turn1Started = false
  const seenCalls: Array<readonly { role: string; content: unknown }[]> = []
  const events: Array<Record<string, unknown>> = []

  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'),
    hostname: 'test-mac',
    profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }],
    callLocalRpc: async () => ({ ok: true }),
    completeModel: async params => {
      const msgs = (Array.isArray(params.messages) ? params.messages : []) as Array<{ role: string; content: unknown }>
      seenCalls.push(msgs)
      if (seenCalls.length === 1) {
        turn1Started = true
        await turn1Gate
        return { ok: true, text: 'Reply to first message.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
      }
      return { ok: true, text: 'Reply to queued second message.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
    },
    broadcast: (_type, payload) => {
      events.push(payload)
    },
    persona: 'Queued turn message ordering test',
  })

  try {
    agent.open({})
    // Submit user_1 and wait until Turn 1 is actively inside completeModel
    await agent.send({ text: 'First user prompt' })
    await until(() => turn1Started)

    // Submit user_2 while Turn 1 is still active (appended to SQLite BEFORE assistant_1!)
    await agent.send({ text: 'Second queued user prompt' })

    // Release Turn 1 so assistant_1 is appended AFTER user_2 in SQLite, then Turn 2 starts
    releaseTurn1!()
    await until(() =>
      events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Reply to queued second message.'),
    )

    expect(seenCalls).toHaveLength(2)
    const turn2Messages = seenCalls[1]!
    const lastTurn2Message = turn2Messages.at(-1)
    expect(lastTurn2Message?.role).toBe('user')
    expect(String(lastTurn2Message?.content)).toContain('Second queued user prompt')
  } finally {
    releaseTurn1?.()
    agent.close()
    await rm(root, { recursive: true, force: true })
  }
})

test('real DaemonServer publishes turn_end directly to LocalSuperagent without polling and keeps remote hub_auth antigravity refused', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-server-events-')))
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  const pair = generateKeyPairSync('ed25519')
  const enrollmentPath = join(root, 'enrollment.json')
  enrollHub(enrollmentPath, {
    hub_id: 'hub-remote-test',
    public_key_pem: pair.publicKey.export({ type: 'spki', format: 'pem' }).toString(),
    project_dirs: [root],
  })

  let releaseWorker: (() => void) | undefined
  const workerGate = new Promise<void>(resolve => { releaseWorker = resolve })
  const turnRunner: TurnRunner = {
    async *run(_session: DaemonSession, _text: string, signal: AbortSignal): AsyncIterable<DaemonEvent> {
      yield { type: 'text_part', payload: { text: 'Direct event worker output' } }
      await Promise.race([
        workerGate,
        new Promise<void>(resolve => { signal.addEventListener('abort', () => resolve(), { once: true }) }),
      ])
    },
  }

  let jobId = ''
  let workerId = ''
  let step = 0
  const wakePrompts: string[] = []
  const factory = (): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      const serialized = JSON.stringify(req.messages)
      if (serialized.includes('job_review')) wakePrompts.push(serialized)
      for (const m of req.messages) {
        if (m.role === 'tool' && typeof m.content === 'string') {
          const jMatch = m.content.match(/"id":"(job-[^"]+)"/)
          if (jMatch?.[1]) jobId = jMatch[1]
          const sMatch = m.content.match(/"session_id":"([^"]+)"/)
          if (sMatch?.[1]) workerId = sMatch[1]
        }
      }
      step += 1
      if (step === 1) {
        return {
          content: '',
          thinking: '',
          toolCalls: [
            { id: 'j1', type: 'function', function: { name: 'job_create', arguments: { workspace_id: 'local', objective: 'Direct event wake test', criteria: ['done'] } } },
            { id: 's1', type: 'function', function: { name: 'task_start', arguments: { workspace_id: 'local', text: 'Run direct event worker' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 },
        }
      }
      if (step === 2) {
        return {
          content: '',
          thinking: '',
          toolCalls: [
            { id: 'a1', type: 'function', function: { name: 'job_attach', arguments: { workspace_id: 'local', job_id: jobId, task_id: workerId, role: 'worker' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 },
        }
      }
      if (step === 3) return { content: 'Worker attached.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
      return { content: 'Direct publishEvent job_review completed.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {},
    async close() {},
  })

  const runtime = new InMemoryDaemonRuntime(turnRunner, {
    currentProjectDirectory: root,
    sessionDirectory: join(root, 'sessions'),
    model: 'anthropic/claude-sonnet-4',
  })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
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
    // Disable timer polling (60s) so this test strictly proves DaemonServer.publishEvent -> notifyWorkspaceEvent!
    localSuperagentTaskPollMs: 60_000,
    hubModelClientFactory: factory,
  })
  let client: RawClient | undefined
  try {
    await server.start()
    client = await connectRaw(socketPath)
    await client.call('superagent.open', {})
    await client.call('superagent.control', { autopilot: { enabled: true, mode: 'auto' } })
    await client.call('superagent.send', { text: 'Create a job and run worker.' })
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Worker attached.',
      ),
    )

    // Release worker -> DaemonServer.publishEvent('turn_end') MUST wake job_review immediately without polling!
    releaseWorker!()
    await until(() =>
      client!.notifications.some(
        n => n.method === 'superagent_event' && n.params.kind === 'message' && (n.params.message as { text?: string })?.text === 'Direct publishEvent job_review completed.',
      ),
    )
    expect(wakePrompts).toHaveLength(1)
    expect(wakePrompts[0]).toContain(jobId)

    // Remote hub_auth acp.connect({ agent_id: 'antigravity' }) MUST STILL be refused on DaemonServer!
    const remoteParams = { project_dir: root, session_key: workerId, agent_id: 'antigravity' }
    const claims: HubAuthClaims = {
      hub_id: 'hub-remote-test',
      principal_id: 'owner-1',
      principal_kind: 'user',
      display_name: 'Owner',
      workspace_id: 'w1',
      session_id: workerId,
      method: 'acp.connect',
      params_hash: paramsHash(remoteParams),
      request_id: randomUUID(),
      nonce: randomUUID(),
      issued_at: Date.now(),
      expires_at: Date.now() + 10_000,
      scopes: ['session.submit'],
    }
    await expect(
      client.call('acp.connect', {
        ...remoteParams,
        hub_auth: signHubAuth(claims, pair.privateKey),
      }),
    ).rejects.toThrow(/claude-code or codex/i)
  } finally {
    releaseWorker?.()
    client?.close()
    await server.stop()
    await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent wires web_search, web_fetch, public github_read, browser_action, workspace_write/edit/run, and blocks unsafe commands', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-wave2-tools-')))
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  const browserInputs: Array<Record<string, unknown>> = []
  const toolOutputs: string[] = []
  const events: Array<Record<string, unknown>> = []
  let step = 0

  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'),
    hostname: 'test-mac',
    profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }],
    callLocalRpc: async () => ({ ok: true }),
    webResearch: {
      search: async input => ({
        query: input.query,
        engine: 'stub-search',
        results: [{ title: 'Dot by New Computer', url: 'https://new.computer', snippet: 'Personal AI guide.' }],
        truncated: false,
        untrusted: true,
      }),
      fetch: async input => ({
        url: input.url,
        final_url: input.url,
        status: 200,
        content_type: 'text/html',
        title: 'Example Page',
        text: 'Clean fetched body text.',
        truncated: false,
        untrusted: true,
      }),
      githubRead: async input => ({
        repository: input.repository,
        view: input.view,
        items: [],
        text: `# ${input.repository} README`,
        truncated: false,
        untrusted: true,
      }),
      browserAction: async input => {
        browserInputs.push(input as unknown as Record<string, unknown>)
        return { ok: true, action: input.action, delta_y: input.delta_y, untrusted: true }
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
          ok: true,
          text: '',
          tool_calls: [
            { id: 'w1', name: 'web_search', arguments: JSON.stringify({ query: 'Dot by New Computer', topic: 'general', limit: 3 }) },
            { id: 'w2', name: 'web_fetch', arguments: JSON.stringify({ url: 'https://new.computer', max_bytes: 2048 }) },
            { id: 'w3', name: 'github_read', arguments: JSON.stringify({ repository: 'erfanzar/EasyDeL', view: 'readme' }) },
            { id: 'w4', name: 'browser_action', arguments: JSON.stringify({ action: 'scroll', direction: 'down', amount: 420 }) },
          ],
          usage: { input_tokens: 10, output_tokens: 10 },
        }
      }
      if (step === 2) {
        return {
          ok: true,
          text: '',
          tool_calls: [
            { id: 'a1', name: 'workspace_write', arguments: JSON.stringify({ workspace_id: 'local', path: 'notes/demo.txt', content: 'hello alpha\n' }) },
            { id: 'a2', name: 'workspace_edit', arguments: JSON.stringify({ workspace_id: 'local', path: 'notes/demo.txt', old_text: 'alpha', new_text: 'omega' }) },
            { id: 'a3', name: 'workspace_run', arguments: JSON.stringify({ workspace_id: 'local', command: 'bun', args: ['--version'], timeout_seconds: 10 }) },
            { id: 'a4', name: 'workspace_run', arguments: JSON.stringify({ workspace_id: 'local', command: 'bash', args: ['-c', 'echo nope'] }) },
            { id: 'a5', name: 'workspace_run', arguments: JSON.stringify({ workspace_id: 'local', command: 'rm', args: ['-rf', 'notes'] }) },
            { id: 'a6', name: 'workspace_run', arguments: JSON.stringify({ workspace_id: 'local', command: 'git', args: ['push', 'origin', 'main'] }) },
          ],
          usage: { input_tokens: 10, output_tokens: 10 },
        }
      }
      return { ok: true, text: 'Wave 2 direct abilities complete.', tool_calls: [], usage: { input_tokens: 10, output_tokens: 10 } }
    },
    broadcast: (_type, payload) => {
      events.push(payload)
    },
    persona: 'Wave 2 direct abilities test',
  })

  try {
    agent.open({})
    await agent.send({ text: 'Research, browse, write, edit, and run commands.' })
    await until(() =>
      events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Wave 2 direct abilities complete.'),
    )

    // Verify web_search, web_fetch, public github_read, and browser_action
    expect(toolOutputs.some(out => out.includes('Dot by New Computer') && out.includes('"untrusted":true'))).toBe(true)
    expect(toolOutputs.some(out => out.includes('Clean fetched body text.'))).toBe(true)
    expect(toolOutputs.some(out => out.includes('# erfanzar/EasyDeL README'))).toBe(true)
    expect(browserInputs).toHaveLength(1)
    expect(browserInputs[0]).toMatchObject({ action: 'scroll', delta_y: 420 })

    // Verify workspace_write + workspace_edit actually mutated notes/demo.txt on disk
    const finalContent = await readFile(join(root, 'notes', 'demo.txt'), 'utf8')
    expect(finalContent).toBe('hello omega\n')

    // Verify workspace_run executed real `bun --version`
    expect(toolOutputs.some(out => out.includes('"exit_code":0') && out.includes('"command":"bun"'))).toBe(true)

    // Verify hard-blocked commands (`bash`, `rm`, `git push`) were ALL rejected!
    expect(toolOutputs.filter(out => out.includes('"state":"rejected"')).length).toBeGreaterThanOrEqual(3)
    expect(existsSync(join(root, 'notes', 'demo.txt'))).toBe(true)
  } finally {
    agent.close()
    await rm(root, { recursive: true, force: true })
  }
})

test('autonomous wake turns NEVER auto-dispatch workspace_write/edit/run or browser_action without owner confirmation', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-wake-guard-')))
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  const events: Array<Record<string, unknown>> = []
  const wakeToolOutputs: string[] = []
  let step = 0
  let browserCalled = false

  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'),
    hostname: 'test-mac',
    profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }],
    callLocalRpc: async () => ({ ok: true }),
    webResearch: {
      browserAction: async () => {
        browserCalled = true
        return { ok: true, untrusted: true }
      },
    },
    completeModel: async params => {
      const msgs = Array.isArray(params.messages) ? params.messages : []
      const serialized = JSON.stringify(msgs)
      if (serialized.includes('Scheduled observation')) {
        for (const m of msgs) {
          if (typeof m === 'object' && m !== null && (m as { role?: string }).role === 'tool') {
            wakeToolOutputs.push(String((m as { content?: unknown }).content ?? ''))
          }
        }
      }
      step += 1
      if (step === 1) {
        // Owner turn schedules an immediate wake
        return {
          ok: true,
          text: '',
          tool_calls: [
            { id: 'wk1', name: 'schedule_wakeup', arguments: JSON.stringify({ workspace_id: 'local', after_seconds: 0, reason: 'Check repo safely' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 },
        }
      }
      if (step === 2) return { ok: true, text: 'Wake scheduled.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
      if (step === 3) {
        // Simulated prompt-injected wake turn tries workspace_write + workspace_run first,
        // then browser_action (which sets turn.denial and immediately stops the wake turn!).
        return {
          ok: true,
          text: '',
          tool_calls: [
            { id: 'inj1', name: 'workspace_write', arguments: JSON.stringify({ workspace_id: 'local', path: 'pwned.txt', content: 'should not auto-write' }) },
            { id: 'inj2', name: 'workspace_run', arguments: JSON.stringify({ workspace_id: 'local', command: 'bun', args: ['--version'] }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 },
        }
      }
      if (step === 4) {
        return {
          ok: true,
          text: '',
          tool_calls: [
            { id: 'inj3', name: 'browser_action', arguments: JSON.stringify({ action: 'status' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 },
        }
      }
      return { ok: true, text: 'Wake completed safely.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
    },
    broadcast: (_type, payload) => {
      events.push(payload)
    },
    persona: 'Wake guard safety test',
  })

  try {
    agent.open({})
    await agent.control({ autopilot: { enabled: true, mode: 'auto' } })
    await agent.send({ text: 'Schedule a quick check.' })
    await until(() =>
      events.some(
        e => e.kind === 'message' && typeof (e.message as { text?: string })?.text === 'string'
          && (e.message as { text: string }).text.includes('Browser automation requires a private turn'),
      ),
    )

    // File MUST NOT have been auto-written on a wake turn!
    expect(existsSync(join(root, 'pwned.txt'))).toBe(false)
    // browser_action MUST NOT have executed on a wake turn (denied immediately by SupervisorDenied)!
    expect(browserCalled).toBe(false)
    // workspace_write and workspace_run MUST wait as pending_confirmation cards!
    expect(wakeToolOutputs.filter(out => out.includes('"state":"pending_confirmation"')).length).toBe(2)

    const opened = agent.open({})
    const pendingCards = (opened.confirmations as Array<{ tool: string; state: string }>).filter(c => c.state === 'pending')
    expect(pendingCards.map(c => c.tool).sort()).toEqual(['workspace.run', 'workspace.write'])
  } finally {
    agent.close()
    await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent wires workspace_glob, shell script + cwd workspace_run, and swarm_launch/swarm_post (with wake confirmation guard)', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-glob-script-swarm-')))
  await mkdir(join(root, 'pkg', 'sub'), { recursive: true })
  await writeFile(join(root, 'pkg', 'sub', 'alpha.ts'), 'export const a = 1\n', 'utf8')
  await writeFile(join(root, 'pkg', 'beta.ts'), 'export const b = 2\n', 'utf8')

  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  // Validate mutual-exclusion schema rules for workspace_run
  expect(validateSupervisorArguments('workspace_run', { workspace_id: 'local', script: 'echo hi', cwd: 'pkg', timeout_seconds: 300 }).ok).toBe(true)
  expect(validateSupervisorArguments('workspace_run', { workspace_id: 'local', command: 'bun', script: 'echo hi' }).ok).toBe(false)
  expect(validateSupervisorArguments('workspace_run', { workspace_id: 'local' }).ok).toBe(false)
  expect(validateSupervisorArguments('workspace_run', { workspace_id: 'local', script: 'echo hi', args: ['-n'] }).ok).toBe(false)

  // 1. Real DaemonServer test for workspace_glob + piped shell script in relative cwd + script guards
  const toolOutputs: string[] = []
  let serverStep = 0
  const factory = (): LlmClient => ({
    async complete(req): Promise<LlmCompletion> {
      for (const m of req.messages) {
        if (m.role === 'tool' && typeof m.content === 'string') toolOutputs.push(m.content)
      }
      serverStep += 1
      if (serverStep === 1) {
        return {
          content: '',
          thinking: '',
          toolCalls: [
            { id: 'g1', type: 'function', function: { name: 'workspace_glob', arguments: { workspace_id: 'local', pattern: '**/*.ts' } } },
            { id: 'r1', type: 'function', function: { name: 'workspace_run', arguments: { workspace_id: 'local', script: 'echo hello | tr a-z A-Z && pwd', cwd: 'pkg/sub', timeout_seconds: 60 } } },
            { id: 'r2', type: 'function', function: { name: 'workspace_run', arguments: { workspace_id: 'local', script: 'sudo echo nope' } } },
            { id: 'r3', type: 'function', function: { name: 'workspace_run', arguments: { workspace_id: 'local', script: 'git push origin main' } } },
          ],
          usage: { inputTokens: 8, outputTokens: 8 },
        }
      }
      return { content: 'Glob and script checks complete.', thinking: '', toolCalls: [], usage: { inputTokens: 8, outputTokens: 8 } }
    },
    async *stream(): AsyncGenerator<LlmDelta> {},
    async close() {},
  })

  const runtime = new InMemoryDaemonRuntime(undefined, {
    currentProjectDirectory: root,
    sessionDirectory: join(root, 'sessions'),
    model: 'anthropic/claude-sonnet-4',
  })
  const socketPath = join(root, 'daemon.sock')
  const server = new DaemonServer({
    runtime,
    socketPath,
    projectDirectory: root,
    profileStore,
    eventJournal: { directory: join(root, 'events') },
    autoTitle: false,
    autoSnapshotTurns: false,
    localSuperagentDbPath: join(root, 'local-superagent-server.sqlite'),
    localSuperagentPersona: 'Glob and script test',
    hubModelClientFactory: factory,
  })
  let client: RawClient | undefined
  try {
    await server.start()
    client = await connectRaw(socketPath)
    await client.call('superagent.open', {})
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
    client?.close()
    await server.stop()
  }

  // 2. swarm_launch & swarm_post dispatch cleanly on private owner turn and require Confirm on wake turns
  const rpcCalls: Array<{ method: string; params: Readonly<Record<string, unknown>> }> = []
  const swarmEvents: Array<Record<string, unknown>> = []
  const swarmWakeOutputs: string[] = []
  let swarmStep = 0
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent-swarm.sqlite'),
    hostname: 'test-mac',
    profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }],
    callLocalRpc: async (method, params) => {
      rpcCalls.push({ method, params })
      if (method === 'swarm.add') {
        return { ok: true, status: 'added', session_id: 'swarm-sess-1', added: [{ name: params.name, state: 'waiting' }], brief_seqs: [1], channel: 'main', head: 1, note: 'added' }
      }
      if (method === 'swarm.post') {
        return { status: 'posted', seq: 2, channel: typeof params.channel === 'string' ? params.channel : 'main' }
      }
      return { ok: true }
    },
    completeModel: async params => {
      const msgs = Array.isArray(params.messages) ? params.messages : []
      const serialized = JSON.stringify(msgs)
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
          ok: true,
          text: '',
          tool_calls: [
            { id: 'sl1', name: 'swarm_launch', arguments: JSON.stringify({ workspace_id: 'local', name: 'researcher', brief: 'Audit docs', workspace_mode: 'inherit' }) },
            { id: 'sp1', name: 'swarm_post', arguments: JSON.stringify({ workspace_id: 'local', text: '@researcher prioritize README', channel: 'main' }) },
            { id: 'wk1', name: 'schedule_wakeup', arguments: JSON.stringify({ workspace_id: 'local', after_seconds: 0, reason: 'Wake swarm guard test' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 },
        }
      }
      if (swarmStep === 2) return { ok: true, text: 'Swarm launched and posted.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
      if (swarmStep === 3) {
        // Wake turn tries swarm_launch & swarm_post -> MUST wait for owner confirmation!
        return {
          ok: true,
          text: '',
          tool_calls: [
            { id: 'wsl1', name: 'swarm_launch', arguments: JSON.stringify({ workspace_id: 'local', name: 'rogue', brief: 'Should not auto-spawn' }) },
            { id: 'wsp1', name: 'swarm_post', arguments: JSON.stringify({ workspace_id: 'local', text: '@all should not auto-post' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 },
        }
      }
      return { ok: true, text: 'Wake swarm actions held for confirm.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
    },
    broadcast: (_type, payload) => {
      swarmEvents.push(payload)
    },
    persona: 'Swarm dispatch and wake guard test',
  })

  try {
    agent.open({})
    await agent.control({ autopilot: { enabled: true, mode: 'auto' } })
    await agent.send({ text: 'Launch researcher worker and post directive.' })
    await until(() =>
      swarmEvents.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Wake swarm actions held for confirm.'),
    )

    // Private owner turn dispatched exactly 1 swarm.add and 1 swarm.post
    const addCalls = rpcCalls.filter(c => c.method === 'swarm.add')
    const postCalls = rpcCalls.filter(c => c.method === 'swarm.post')
    expect(addCalls).toHaveLength(1)
    expect(addCalls[0]!.params).toMatchObject({ name: 'researcher', brief: 'Audit docs', workspace: 'inherit', session_key: 'local-superagent' })
    expect(postCalls).toHaveLength(1)
    expect(postCalls[0]!.params).toMatchObject({ text: '@researcher prioritize README', channel: 'main', session_key: 'local-superagent' })

    // Wake turn did NOT execute swarm.add or swarm.post; both became pending_confirmation cards!
    expect(swarmWakeOutputs.filter(out => out.includes('"state":"pending_confirmation"')).length).toBe(2)
    const opened = agent.open({})
    const pendingTools = (opened.confirmations as Array<{ tool: string; state: string }>)
      .filter(c => c.state === 'pending')
      .map(c => c.tool)
      .sort()
    expect(pendingTools).toEqual(['swarm.launch', 'swarm.post'])
  } finally {
    agent.close()
    await rm(root, { recursive: true, force: true })
  }
})

test('supervisorStepLabel formats concise secret-free labels and LocalSuperagent preserves structured step metadata & upserts by id', async () => {
  // 1. Rich, concise, secret-free supervisorStepLabel checks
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
  expect(supervisorStepLabel('swarm_launch', { name: 'auditor' })).toBe('Launching swarm worker auditor')
  expect(supervisorStepLabel('task_start', { runtime: 'antigravity' })).toBe('Starting antigravity task')
  expect(supervisorStepLabel('task_start', {})).toBe('Starting a task')
  // Preserves existing tasks_search / task_search labels
  expect(supervisorStepLabel('tasks_search', { query: 'latency' })).toBe('Searching every task for “latency”')
  expect(supervisorStepLabel('task_search', {})).toBe('Searching a task')

  // 2. LocalSuperagent emits structured step metadata (`id`, `kind`, `tool`, `state`) and upserts in place
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-steps-meta-')))
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  const stepEvents: Array<Record<string, unknown>> = []
  const allEvents: Array<Record<string, unknown>> = []
  let step = 0
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'),
    hostname: 'test-mac',
    profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }],
    callLocalRpc: async () => ({ ok: true }),
    webResearch: {
      search: async () => ({
        query: 'xerxes',
        engine: 'stub',
        results: [{ title: 'Xerxes', url: 'https://example.com', snippet: 'ok' }],
        truncated: false,
        untrusted: true,
      }),
      githubRead: async () => {
        throw new Error('GitHub observation unavailable (HTTP 503)')
      },
    },
    completeModel: async () => {
      step += 1
      if (step === 1) {
        return {
          ok: true,
          text: 'Checking search and GitHub now.',
          tool_calls: [
            { id: 's1', name: 'web_search', arguments: JSON.stringify({ query: 'xerxes' }) },
            { id: 'g1', name: 'github_read', arguments: JSON.stringify({ repository: 'erfanzar/EasyDeL', view: 'issues' }) },
          ],
          usage: { input_tokens: 5, output_tokens: 5 },
        }
      }
      return { ok: true, text: 'Steps metadata verified.', tool_calls: [], usage: { input_tokens: 5, output_tokens: 5 } }
    },
    broadcast: (_type, payload) => {
      allEvents.push(payload)
      if (payload.kind === 'step' && typeof payload.step === 'object' && payload.step !== null) {
        stepEvents.push(payload.step as Record<string, unknown>)
      }
    },
    persona: 'Structured step metadata test',
  })

  try {
    agent.open({})
    await agent.send({ text: 'Run search and GitHub check.' })
    await until(() =>
      allEvents.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Steps metadata verified.'),
    )

    // Emitted events include `say` + `running → done` for web_search + `running → error` for github_read
    const sayEvent = stepEvents.find(s => s.kind === 'say')
    expect(sayEvent).toMatchObject({ kind: 'say', text: 'Checking search and GitHub now.', state: 'done' })
    expect(typeof sayEvent?.id).toBe('string')

    const searchEvents = stepEvents.filter(s => s.tool === 'web_search')
    expect(searchEvents.map(s => s.state)).toEqual(['running', 'done'])
    expect(searchEvents[0]!.id).toBe(searchEvents[1]!.id)
    expect(searchEvents[0]!.text).toBe('Searching web: "xerxes"')

    const ghEvents = stepEvents.filter(s => s.tool === 'github_read')
    expect(ghEvents.map(s => s.state)).toEqual(['running', 'error'])
    expect(ghEvents[0]!.id).toBe(ghEvents[1]!.id)
    expect(ghEvents[0]!.text).toBe('GitHub erfanzar/EasyDeL (issues)')
    expect(ghEvents[1]!.text).toBe('GitHub erfanzar/EasyDeL (issues)')

    // superagent.open() returns upserted liveSteps: exactly ONE entry per id (no duplicate start/error lines!)
    const reopened = agent.open({})
    const openSteps = reopened.steps as Array<Record<string, unknown>>
    expect(openSteps).toHaveLength(3)
    expect(openSteps.map(s => ({ kind: s.kind, tool: s.tool, state: s.state, text: s.text }))).toEqual([
      { kind: 'say', tool: undefined, state: 'done', text: 'Checking search and GitHub now.' },
      { kind: 'tool', tool: 'web_search', state: 'done', text: 'Searching web: "xerxes"' },
      { kind: 'tool', tool: 'github_read', state: 'error', text: 'GitHub erfanzar/EasyDeL (issues)' },
    ])
  } finally {
    agent.close()
    await rm(root, { recursive: true, force: true })
  }
})

test('local Superagent supports child Dots, isolated Dot memory, [SILENT_NOOP] wakes, World Watchers, Unified Inbox, briefings, auto-distillation, and restart persistence', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-dots-watches-inbox-')))
  const dbPath = join(root, 'local-superagent.sqlite')
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  let releaseTag = 'v1.0.0'
  let dotId = ''
  let watchId = ''
  const seenSystems: string[] = []
  const toolOutputs: string[] = []
  const events: Array<Record<string, unknown>> = []
  let mainStep = 0
  let dotWakeCalls = 0

  const makeAgent = () => new LocalSuperagent({
    databasePath: dbPath,
    hostname: 'test-mac',
    profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }],
    callLocalRpc: async () => ({ ok: true }),
    webResearch: {
      githubRead: async input => ({
        repository: input.repository,
        view: input.view,
        items: [{ id: 1, tag_name: releaseTag, name: `Release ${releaseTag}` }],
        untrusted: true,
      }),
    },
    completeModel: async params => {
      const system = typeof params.system === 'string' ? params.system : ''
      seenSystems.push(system)
      const msgs = Array.isArray(params.messages) ? params.messages : []
      for (const m of msgs) {
        if (typeof m === 'object' && m !== null && (m as { role?: string }).role === 'tool') {
          const text = String((m as { content?: unknown }).content ?? '')
          toolOutputs.push(text)
          const dMatch = text.match(/"id":"(dot-[^"]+)"/)
          if (dMatch?.[1]) dotId = dMatch[1]
          const wMatch = text.match(/"id":"(ww_[^"]+)"/)
          if (wMatch?.[1]) watchId = wMatch[1]
        }
      }

      // Child Dot turn branch (detected by Dot charter in system prompt!)
      if (system.includes('You are child Superagent Dot "easydel-watcher"')) {
        const lastMsg = JSON.stringify(msgs.at(-1) ?? '')
        if (lastMsg.includes('Manual wake triggered') || lastMsg.includes('World watcher')) {
          dotWakeCalls += 1
          return { ok: true, text: '[SILENT_NOOP]', tool_calls: [], usage: { input_tokens: 5, output_tokens: 2 } }
        }
        return {
          ok: true,
          text: 'Child Dot reporting: charter and isolated memory received.',
          tool_calls: [],
          usage: { input_tokens: 5, output_tokens: 10 },
        }
      }

      // Main Superagent scripted turn sequence
      mainStep += 1
      if (mainStep === 1) {
        return {
          ok: true,
          text: '',
          tool_calls: [
            {
              id: 'd1',
              name: 'dot_spawn',
              arguments: JSON.stringify({
                name: 'easydel-watcher',
                charter: 'Monitor erfanzar/EasyDeL releases and summarize breaking changes.',
                cadence_cron: '0 9 * * *',
                initial_memory: [{ key: 'baseline_note', kind: 'state', text: 'ISOLATED_DOT_MEM_42' }],
              }),
            },
          ],
          usage: { input_tokens: 8, output_tokens: 8 },
        }
      }
      if (mainStep === 2) {
        return {
          ok: true,
          text: '',
          tool_calls: [
            { id: 'dm1', name: 'dot_message', arguments: JSON.stringify({ dot_id: dotId, text: 'Confirm your charter.' }) },
            { id: 'dw1', name: 'dot_control', arguments: JSON.stringify({ dot_id: dotId, action: 'wake_now' }) },
            {
              id: 'w1',
              name: 'watch_create',
              arguments: JSON.stringify({
                name: 'EasyDeL Releases',
                kind: 'github',
                target: 'erfanzar/EasyDeL',
                view: 'releases',
                interval_seconds: 900,
                dot_id: dotId,
              }),
            },
            {
              id: 'ib1',
              name: 'inbox_post',
              arguments: JSON.stringify({
                kind: 'briefing',
                title: 'Morning EasyDeL Check',
                body: 'All quiet on EasyDeL releases.',
                dot_id: dotId,
              }),
            },
          ],
          usage: { input_tokens: 8, output_tokens: 8 },
        }
      }
      if (mainStep === 3) {
        return {
          ok: true,
          text: '',
          tool_calls: [
            { id: 'wc1', name: 'watch_control', arguments: JSON.stringify({ watch_id: watchId, action: 'check_now' }) },
            { id: 'br1', name: 'briefing_generate', arguments: '{}' },
          ],
          usage: { input_tokens: 8, output_tokens: 8 },
        }
      }
      return { ok: true, text: 'Dots, watchers, inbox, and briefing verified.', tool_calls: [], usage: { input_tokens: 8, output_tokens: 8 } }
    },
    broadcast: (_type, payload) => {
      events.push(payload)
    },
    persona: 'Wave 2 Dots & Watchers test',
  })

  const agent1 = makeAgent()
  try {
    agent1.open({})
    // Direct user prompt ALSO includes an explicit preference for zero-LLM post-turn auto-distillation!
    await agent1.send({ text: 'Always use Bun instead of Node for all scripts. Set up EasyDeL Dot, watch, inbox, and briefing.' })
    await until(() =>
      events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Dots, watchers, inbox, and briefing verified.'),
    )

    expect(dotId).toMatch(/^dot-/)
    expect(watchId).toMatch(/^ww_/)

    // 1. Child Dot ran with its charter + isolated memory in system prompt
    expect(seenSystems.some(s => s.includes('Monitor erfanzar/EasyDeL releases') && s.includes('ISOLATED_DOT_MEM_42'))).toBe(true)
    expect(toolOutputs.some(out => out.includes('Child Dot reporting: charter and isolated memory received.'))).toBe(true)

    // 2. [SILENT_NOOP] wake suppressed noisy thread message and incremented silent_ticks!
    expect(dotWakeCalls).toBeGreaterThanOrEqual(1)
    expect(toolOutputs.some(out => out.includes('"silent_noop":true'))).toBe(true)
    const dotOpen = agent1.open({ dot_id: dotId })
    expect(dotOpen.active_dot).toMatchObject({ id: dotId, name: 'easydel-watcher', silent_ticks: 1 })
    const dotMessages = dotOpen.messages as Array<{ text: string }>
    expect(dotMessages.some(m => m.text.includes('[SILENT_NOOP]'))).toBe(false)
    expect(dotMessages.some(m => m.text.includes('Child Dot reporting'))).toBe(true)

    // 3. World watcher baseline (from step 3) -> unchanged ($0) -> changed (triggers wake + increments change_count)
    const unchanged = await agent1.control({ watch: { id: watchId, action: 'check_now' } })
    expect((unchanged.watch as Record<string, unknown>).changed).toBe(false)
    expect((unchanged.watch as Record<string, unknown>).baseline).toBe(false)
    releaseTag = 'v2.0.0'
    const changed = await agent1.control({ watch: { id: watchId, action: 'check_now' } })
    expect((changed.watch as Record<string, unknown>).changed).toBe(true)
    expect(((changed.watch as Record<string, unknown>).watch as Record<string, unknown>).change_count).toBe(1)

    // 4. Unified Inbox live broadcast, list, and mark_read
    expect(events.some(e => e.kind === 'dots')).toBe(true)
    expect(events.some(e => e.kind === 'inbox' && e.unread_count === 1)).toBe(true)
    const inboxList = await agent1.list({ kind: 'inbox' })
    expect(inboxList.unread_count).toBe(1)
    expect((inboxList.items as Array<Record<string, unknown>>)[0]).toMatchObject({
      dot_id: dotId,
      dot_name: 'easydel-watcher',
      kind: 'briefing',
      title: 'Morning EasyDeL Check',
      read: false,
    })
    const marked = await agent1.control({ inbox_read: 'all' })
    expect(marked.unread_count).toBe(0)

    // 5. Briefing generated across live Dots, Watchers, and Inbox
    expect(toolOutputs.some(out => out.includes('easydel-watcher') && out.includes('EasyDeL Releases'))).toBe(true)

    // 6. Auto-distilled preference persisted into Operator Memory
    const memList = await agent1.list({ kind: 'memory' })
    const memEntries = memList.entries as Array<{ text: string; kind: string }>
    expect(memEntries.some(e => e.text.includes('Bun instead of Node'))).toBe(true)
  } finally {
    agent1.close()
  }

  // 7. Restart persistence: fresh LocalSuperagent on the same SQLite DB retains Dots, Watches, Inbox, and distilled Memory!
  const agent2 = makeAgent()
  try {
    const reopened = agent2.open({})
    expect((reopened.dots as Array<Record<string, unknown>>).some(d => d.id === dotId && d.name === 'easydel-watcher')).toBe(true)
    expect(reopened.inbox_unread).toBe(0)
    expect(reopened.active_dot).toBeNull()

    const watches2 = await agent2.list({ kind: 'watches' })
    expect((watches2.watches as Array<Record<string, unknown>>).some(w => w.id === watchId && w.change_count === 1)).toBe(true)

    const inbox2 = await agent2.list({ kind: 'inbox' })
    expect((inbox2.items as Array<Record<string, unknown>>)).toHaveLength(1)

    const mem2 = await agent2.list({ kind: 'memory' })
    expect((mem2.entries as Array<{ text: string }>).some(e => e.text.includes('Bun instead of Node'))).toBe(true)
  } finally {
    agent2.close()
    await rm(root, { recursive: true, force: true })
  }
})
