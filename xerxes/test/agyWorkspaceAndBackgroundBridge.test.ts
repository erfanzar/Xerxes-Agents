// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { generateKeyPairSync, randomUUID, type KeyObject } from 'node:crypto'
import { mkdir, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { AcpStdioClient } from '../src/acp/client.js'
import type { AcpExternalAgentInfo } from '../src/acp/externalAgents.js'
import { JobStore } from '../src/cron/jobs.js'
import { DaemonAcpBridgeHost } from '../src/daemon/acpBridgeHost.js'
import { AGY_TASK_ID_PREFIX, AgyBrainBridge } from '../src/daemon/agyBrainBridge.js'
import { InMemoryDaemonRuntime, inflightToolContext } from '../src/daemon/runtime.js'
import { DaemonServer, type DaemonServerOptions } from '../src/daemon/server.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { transcriptContent } from '../src/desktop/renderer/transcriptContent.js'
import type { JsonRpcPayload } from '../src/protocol/jsonRpc.js'
import { paramsHash, signHubAuth, type HubAuthClaims } from '../src/security/hubAuthEnvelope.js'
import { enrollHub } from '../src/security/hubIdentityVerifier.js'
import {
  createInMemoryAcpTransport,
  SAMPLE_PNG_BASE64,
  type InMemoryAcpHarness,
} from './support/acpHarness.js'
import { eventFrame, InMemoryDaemonClient } from './support/daemonHarness.js'
import { unusedLlm } from './support/mockProvider.js'
import { waitUntil, withTempDir } from './support/tempWorkspace.js'

const AGY_STUB: AcpExternalAgentInfo = {
  id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp',
  available: true, command: 'agy', args: ['acp'], binaryPath: '/usr/local/bin/agy', description: 'Mock Antigravity ACP',
}
const CLAUDE_STUB: AcpExternalAgentInfo = {
  id: 'claude-code', name: 'Claude Code', provider: 'claude-code', transport: 'acp',
  available: true, command: 'claude-code-acp', args: [], binaryPath: '/usr/local/bin/claude-code-acp', description: 'Claude Code ACP test stub',
}

const rpcOk = (h: InMemoryAcpHarness, id: unknown, result: unknown) => h.pushAgentFrame({ jsonrpc: '2.0', id, result })
const pushUpd = (h: InMemoryAcpHarness, sessionId: string, update: Record<string, unknown>) =>
  h.pushAgentFrame({ jsonrpc: '2.0', method: 'session/update', params: { sessionId, update } })

async function wFile(path: string, content: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true })
  await writeFile(path, content, 'utf8')
}

interface HubSignOpts {
  readonly kind?: 'user' | 'agent'
  readonly owner?: boolean
  readonly id?: string
  readonly name?: string
  readonly deviceId?: string
  readonly scopes?: readonly string[]
}

function makeHubCaller(client: InMemoryDaemonClient, privateKey: KeyObject, sessionId: string) {
  return (method: string, params: JsonRpcPayload, opts: HubSignOpts = {}) => {
    const kind = opts.kind ?? 'user'
    const isOwner = opts.owner === true
    const id = opts.id ?? (kind === 'agent' ? 'xerxes' : isOwner ? 'erfan' : 'bob')
    const claims: HubAuthClaims = {
      hub_id: 'hub-1',
      principal_id: id,
      principal_kind: kind,
      ...(kind === 'user' ? { user_id: `user-${id}`, device_id: opts.deviceId ?? `${id}-phone` } : {}),
      ...(opts.owner !== undefined ? { hub_owner: opts.owner } : {}),
      display_name: opts.name ?? (kind === 'agent' ? 'Xerxes' : isOwner ? 'Erfan' : 'Bob'),
      workspace_id: 'ws-1',
      session_id: sessionId,
      method,
      params_hash: paramsHash(params),
      request_id: randomUUID(),
      nonce: randomUUID(),
      issued_at: Date.now(),
      expires_at: Date.now() + 60_000,
      scopes: opts.scopes ?? ['session.read', 'session.submit', 'session.steer', 'session.cancel', 'permission.respond', 'question.respond'],
    }
    return client.call(method, { ...params, hub_auth: signHubAuth(claims, privateKey) as unknown as JsonRpcPayload })
  }
}

async function withHubAcpDaemon<T>(
  opts: {
    prefix: string
    agent?: AcpExternalAgentInfo
    onFrame: (frame: Record<string, unknown>, h: InMemoryAcpHarness, dirs: { root: string; fakeHome: string }) => void
    serverExtra?: (dirs: { root: string; fakeHome: string }) => Partial<DaemonServerOptions>
  },
  body: (ctx: {
    root: string
    fakeHome: string
    client: InMemoryDaemonClient
    runtime: InMemoryDaemonRuntime
    bridgeHost: DaemonAcpBridgeHost
    hubKeys: ReturnType<typeof generateKeyPairSync>
    getHarness: () => InMemoryAcpHarness | undefined
  }) => Promise<T>,
): Promise<T> {
  return withTempDir(async base => {
    const root = join(base, 'ws')
    const fakeHome = join(base, 'home')
    await Promise.all([mkdir(root, { recursive: true }), mkdir(fakeHome, { recursive: true })])

    let activeHarness: InMemoryAcpHarness | undefined
    const agent = opts.agent ?? AGY_STUB
    const bridgeHost = new DaemonAcpBridgeHost({
      homeDir: fakeHome,
      discoverAgents: () => [agent],
      createAcpClient: clientOpts => {
        activeHarness = createInMemoryAcpTransport((frame, h) => opts.onFrame(frame, h, { root, fakeHome }))
        return new AcpStdioClient({ ...clientOpts, transport: activeHarness.transport })
      },
    })

    const runtime = new InMemoryDaemonRuntime(
      new AgentTurnRunner({ llm: unusedLlm('Native LLM must not be invoked when connected to external ACP'), model: '' }),
      { currentProjectDirectory: root, model: '', sessionDirectory: join(root, 'sessions') },
    )
    const hubKeys = generateKeyPairSync('ed25519')
    const hubEnrollPath = join(root, 'hub-enrollments.json')
    enrollHub(hubEnrollPath, {
      hub_id: 'hub-1',
      public_key_pem: hubKeys.publicKey.export({ type: 'spki', format: 'pem' }).toString(),
      project_dirs: [root],
      workspace_ids: ['ws-1'],
    })

    const extra = opts.serverExtra?.({ root, fakeHome })
    const server = new DaemonServer({
      socketPath: join(root, 'daemon.sock'),
      projectDirectory: root,
      runtime,
      acpBridgeHost: bridgeHost,
      agyBrainBridge: new AgyBrainBridge({ homeDir: fakeHome }),
      hubEnrollmentPath: hubEnrollPath,
      autoTitle: false,
      autoSnapshotTurns: false,
      eventJournal: { directory: join(root, 'events') },
      ...extra,
    })
    if (extra?.cronStoreFactory) {
      ;(server as unknown as { startCronSchedulerIfOwned(): void }).startCronSchedulerIfOwned()
    }
    const client = new InMemoryDaemonClient(server)
    try {
      return await body({ root, fakeHome, client, runtime, bridgeHost, hubKeys, getHarness: () => activeHarness })
    } finally {
      client.close()
      await server.stop()
    }
  }, opts.prefix)
}

describe('Antigravity background tasks & inflight tool context', () => {
  test('inflightToolContext extracts AGY PascalCase tool parameters cleanly', () => {
    expect(inflightToolContext('run_command', { CommandLine: 'eray tpu job status esurge-qwen38', toolSummary: 'Check TPU job' }))
      .toBe('eray tpu job status esurge-qwen38')
    expect(inflightToolContext('schedule', { DurationSeconds: 720, Prompt: 'Check esurge compilation progress' }))
      .toBe('in 720s · Check esurge compilation progress')
    expect(inflightToolContext('manage_task', { Action: 'kill', TaskId: 'conv/task-4' }))
      .toBe('kill · conv/task-4')
  })

  test('AgyBrainBridge lists background commands & schedules from transcript.jsonl and inspects live task-*.log safely', async () => {
    await withTempDir(async fakeHome => {
      const convId = 'conv-bg-1234'
      const sessionDir = join(fakeHome, '.gemini', 'antigravity', 'brain', convId)
      const nowIso = new Date().toISOString()
      const taskLogPath = join(sessionDir, '.system_generated', 'tasks', 'task-1.log')
      await wFile(taskLogPath, 'Compiling replica 1/4...\nCompiled 2/9 buckets\n')
      await wFile(join(sessionDir, '.system_generated', 'logs', 'transcript.jsonl'), [
        {
          step_index: 1, type: 'PLANNER_RESPONSE', status: 'DONE', created_at: nowIso,
          tool_calls: [
            { name: 'run_command', args: { CommandLine: 'eray tpu job logs esurge-qwen38', toolSummary: 'Tail eSurge TPU logs' } },
            { name: 'schedule', args: { DurationSeconds: 720, Prompt: 'Check esurge-qwen38 compilation progress and report metrics' } },
            { name: 'run_command', args: { CommandLine: 'echo done', toolSummary: 'Quick echo' } },
          ],
        },
        { step_index: 2, type: 'GENERIC', status: 'DONE', created_at: nowIso, content: `Tool is running as a background task with task id: ${convId}/task-1\nTask logs are available at: file://${taskLogPath}\nLog output:\nStarting...` },
        { step_index: 3, type: 'GENERIC', status: 'DONE', created_at: nowIso, content: `Tool is running as a background task with task id: ${convId}/task-2` },
        { step_index: 4, type: 'GENERIC', status: 'DONE', created_at: nowIso, content: `Tool is running as a background task with task id: ${convId}/task-3` },
        { step_index: 5, type: 'SYSTEM_MESSAGE', status: 'DONE', created_at: nowIso, content: `[Message] timestamp=${nowIso} sender=${convId}/task-3 priority=MESSAGE_PRIORITY_HIGH content=Task id "${convId}/task-3" finished with result:\nCommand exited with code 0.` },
      ].map(r => JSON.stringify(r)).join('\n') + '\n')

      const bridge = new AgyBrainBridge({ homeDir: fakeHome })
      const loc = bridge.resolveLocation({ externalSessionId: convId })
      expect(loc).toBeDefined()
      const tasks = bridge.listBackgroundTasksSync(loc!)
      expect(tasks).toHaveLength(3)

      expect(tasks.find(t => t.rawTaskId === `${convId}/task-1`)).toMatchObject({
        id: `${AGY_TASK_ID_PREFIX}${convId}/task-1`, kind: 'shell', label: 'Tail eSurge TPU logs', state: 'running', logFileName: 'task-1.log',
      })
      const activeSched = tasks.find(t => t.rawTaskId === `${convId}/task-2`)
      expect(activeSched).toMatchObject({ id: `${AGY_TASK_ID_PREFIX}${convId}/task-2`, kind: 'schedule', state: 'scheduled', durationSeconds: 720 })
      expect(activeSched!.nextRunAt).toBeTruthy()
      expect(tasks.find(t => t.rawTaskId === `${convId}/task-3`)).toMatchObject({ kind: 'shell', state: 'completed', exitCode: 0 })

      const inspected = bridge.inspectBackgroundTask(loc!, `${AGY_TASK_ID_PREFIX}${convId}/task-1`, 4096)
      expect(inspected).not.toBeNull()
      expect(inspected!.running).toBe(true)
      expect(inspected!.canInterrupt).toBe(true)
      expect(inspected!.output).toContain('Compiled 2/9 buckets')
    }, 'agy-brain-bg-')
  })

  test('a timer keeps its length when a command is still pending and arguments are stored as JSON text', async () => {
    await withTempDir(async home => {
      const convId = 'conv-timer-1', createdAt = '2026-12-29T15:49:57.000Z'
      const confirmed = (step: number, task: number, description: string) => ({ step_index: step, type: 'GENERIC', status: 'DONE', created_at: createdAt, content: `Tool is running as a background task with task id: ${convId}/task-${task}\nTask Description: ${description}` })
      await wFile(join(home, '.gemini', 'antigravity', 'brain', convId, '.system_generated', 'logs', 'transcript.jsonl'), [
        { step_index: 1, type: 'PLANNER_RESPONSE', status: 'DONE', created_at: createdAt, tool_calls: [
          { name: 'run_command', args: { CommandLine: '"echo \\"hi\\" \\\\\n<truncated 370 bytes>', toolSummary: '"Say hi"' } },
          { name: 'schedule', args: { DurationSeconds: '90', Prompt: '"Check \\"job\\" 7"' } },
        ] },
        confirmed(2, 1, 'Timer: 1m 30s, Prompt: Check "job" 7'), confirmed(3, 2, 'echo "hi"'),
        { step_index: 4, type: 'PLANNER_RESPONSE', status: 'DONE', created_at: createdAt, tool_calls: [{ name: 'schedule', args: { DurationSeconds: '60', Prompt: '"Second"' } }] },
        confirmed(5, 3, 'Timer: 1m, Prompt: Second'),
        { step_index: 6, type: 'PLANNER_RESPONSE', status: 'DONE', created_at: createdAt, tool_calls: [{ name: 'manage_task', args: { Action: '"kill"', TaskId: `"${convId}/task-3"` } }] },
      ].map(r => JSON.stringify(r)).join('\n') + '\n')
      const bridge = new AgyBrainBridge({ homeDir: home }), tasks = bridge.listBackgroundTasksSync(bridge.resolveLocation({ externalSessionId: convId })!)
      const task = (n: number) => tasks.find(t => t.rawTaskId === `${convId}/task-${n}`)
      expect(task(1)).toMatchObject({ kind: 'schedule', title: 'Check "job" 7', durationSeconds: 90, nextRunAt: '2026-12-29T15:51:27.000Z' })
      expect(task(2)).toMatchObject({ kind: 'shell', label: 'Say hi' })
      expect(task(2)!.title.startsWith('echo "hi"')).toBe(true)
      expect(task(3)).toMatchObject({ kind: 'schedule', durationSeconds: 60, state: 'cancelled' })
    }, 'agy-timer-')
  })

  test('DaemonServer shows AGY background tasks and logs, sends agy only what the user typed, and refuses Xerxes-composed prompts E2E', async () => {
    const extSessionId = 'agy-bg-sess-1'
    const receivedPromptFrames: Array<Record<string, unknown>> = []
    let turnNumber = 0
    let logPath = ''

    await withHubAcpDaemon({
      prefix: 'xerxes-agy-e2e-',
      serverExtra: ({ root }) => ({
        skillDirectory: join(root, 'bundled-xerxes-skills'),
        cronStoreFactory: () => new JobStore(join(root, 'jobs.json')),
        cronLeasePath: join(root, 'cron.lease'),
        cronArchiveDirectory: join(root, 'cron-archive'),
      }),
      onFrame: (frame, h) => {
        if (frame.method === 'initialize') {
          rpcOk(h, frame.id, { protocolVersion: 1, agentInfo: { name: 'Antigravity ACP', version: '1.5.15' }, agentCapabilities: { promptCapabilities: { image: true, embeddedContext: true } } })
        } else if (frame.method === 'session/new') {
          pushUpd(h, extSessionId, { sessionUpdate: 'available_commands_update', availableCommands: [{ name: 'compact', description: 'Compact conversation' }] })
          rpcOk(h, frame.id, { sessionId: extSessionId, configOptions: [] })
        } else if (frame.method === 'session/prompt') {
          turnNumber += 1
          receivedPromptFrames.push(frame.params as Record<string, unknown>)
          if (turnNumber === 1) {
            pushUpd(h, extSessionId, { sessionUpdate: 'tool_call', toolCallId: 'tc-bg-cmd', title: 'Run command', status: 'in_progress', rawInput: { CommandLine: 'eray tpu job logs esurge-qwen38 --follow', toolSummary: 'Follow eSurge compilation logs' } })
            pushUpd(h, extSessionId, { sessionUpdate: 'tool_call_update', toolCallId: 'tc-bg-cmd', status: 'completed', rawOutput: `Tool is running as a background task with task id: ${extSessionId}/task-42\nTask logs are available at: file://${logPath}` })
            pushUpd(h, extSessionId, { sessionUpdate: 'tool_call', toolCallId: 'tc-bg-sched', title: 'Schedule', status: 'in_progress', rawInput: { DurationSeconds: 720, Prompt: 'Check esurge-qwen38 compilation progress' } })
            pushUpd(h, extSessionId, { sessionUpdate: 'tool_call_update', toolCallId: 'tc-bg-sched', status: 'completed', rawOutput: `Tool is running as a background task with task id: ${extSessionId}/task-43` })
          }
          pushUpd(h, extSessionId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `Handled turn ${turnNumber}` } })
          rpcOk(h, frame.id, { stopReason: 'end_turn' })
        } else if (frame.method === 'session/close') rpcOk(h, frame.id, {})
      },
    }, async ({ root, fakeHome, client, bridgeHost, hubKeys }) => {
      logPath = join(fakeHome, '.gemini', 'antigravity', 'brain', extSessionId, '.system_generated', 'tasks', 'task-42.log')
      await Promise.all([
        wFile(join(root, 'bundled-xerxes-skills', 'immortals-coordinator', 'SKILL.md'), '---\nname: immortals-coordinator\ndescription: Native Xerxes skill\n---\nNative only.'),
        wFile(join(root, 'XERXES.md'), '# Workspace Policy\nAlways benchmark at 32k input / 1k output.'),
        wFile(join(root, '.xerxes', 'commands', 'deploy.md'), '---\ndescription: Deploy eSurge model\n---\nDeploy `$ARGUMENTS` across TPU hosts.'),
        wFile(join(root, '.xerxes', 'skills', 'tpu-bench', 'SKILL.md'), '---\nname: tpu-bench\ndescription: Run TPU throughput benchmark\n---\nRun decode TPS test.'),
        wFile(logPath, '[replica-0] compiled 4/9 buckets\n[replica-1] compiled 4/9 buckets\n'),
      ])

      const init = await client.call('initialize', { session_key: 'bg-s1', project_dir: root })
      const sessionId = String(init.session_id)
      expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity' })).ok).toBe(true)

      const promptDump = () => JSON.stringify(receivedPromptFrames)
      const xerxesOnlyMarkers = ['Always benchmark at 32k input / 1k output.', 'xerxes://workspace-context', 'xerxes_workspace_context', 'Deploy `', 'Run decode TPS test.', '[Xerxes']

      const labels = ((await client.call('complete', { text: '/', session_key: 'bg-s1' })).completions as Array<{ label: string }>).map(c => c.label)
      expect(labels).not.toContain('deploy')
      expect(labels).not.toContain('tpu-bench')
      expect(labels).not.toContain('immortals-coordinator')

      const catalog = await client.call('acp.catalog', { session_id: sessionId })
      expect((catalog.commands as Array<{ name: string }>).map(c => c.name)).not.toContain('deploy')
      expect((catalog.skills as Array<{ name: string }>).map(s => s.name)).not.toContain('tpu-bench')

      await client.call('turn.submit', { session_key: 'bg-s1', text: '/deploy qwen38-v5p' })
      await client.next(eventFrame('turn_end'))
      await waitUntil(() => !bridgeHost.hasActiveTurn(sessionId))
      expect(receivedPromptFrames).toHaveLength(1)
      expect(receivedPromptFrames[0]!.prompt).toEqual([{ type: 'text', text: '/deploy qwen38-v5p' }])

      expect(await client.call('background.status', { session_key: 'bg-s1' })).toMatchObject({ ok: true, shells: 1, watchers: 0, schedules: 1 })
      const rows = (await client.call('background.activity', { session_key: 'bg-s1' })).rows as Array<Record<string, unknown>>
      expect(rows.some(r => r.id === `${AGY_TASK_ID_PREFIX}${extSessionId}/task-42` && r.kind === 'shell' && r.state === 'running')).toBe(true)
      expect(rows.some(r => r.id === `${AGY_TASK_ID_PREFIX}${extSessionId}/task-43` && r.kind === 'schedule' && r.state === 'scheduled')).toBe(true)

      const inspected = await client.call('terminal.inspect', { session_key: 'bg-s1', terminal_id: `${AGY_TASK_ID_PREFIX}${extSessionId}/task-42` })
      expect(inspected.ok).toBe(true)
      expect((inspected.terminal as Record<string, unknown>).output).toContain('[replica-1] compiled 4/9 buckets')
      expect((inspected.terminal as Record<string, unknown>).canInterrupt).toBe(true)

      const jobs = (await client.call('schedule.list', { session_key: 'bg-s1' })).jobs as Array<Record<string, unknown>>
      expect(jobs.some(j => j.id === `${AGY_TASK_ID_PREFIX}${extSessionId}/task-43` && j.source === 'antigravity')).toBe(true)

      await wFile(join(fakeHome, '.xerxes', 'XERXES.md'), '# Global Policy\nAlways prefer Bun over Node.')
      await wFile(join(root, 'XERXES.md'), '# Workspace Policy\nAlways benchmark at 32k input / 1k output and report ITL p99.')
      client.frames.length = 0
      await client.call('turn.submit', { session_key: 'bg-s1', text: 'Report final TPS' })
      await client.next(eventFrame('turn_end'))
      await waitUntil(() => !bridgeHost.hasActiveTurn(sessionId))
      expect(receivedPromptFrames).toHaveLength(2)
      expect(receivedPromptFrames[1]!.prompt).toEqual([{ type: 'text', text: 'Report final TPS' }])

      const cancelRes = await client.call('schedule.cancel', { session_key: 'bg-s1', schedule_id: `${AGY_TASK_ID_PREFIX}${extSessionId}/task-43` })
      expect(cancelRes.ok).toBe(false)
      expect(String(cancelRes.error)).toContain('written by Xerxes')
      const postRes = await client.call('swarm.post', { session_key: 'bg-s1', text: '@worker-1 status?' })
      expect(postRes.ok).toBe(false)
      expect(String(postRes.error)).toContain('written by Xerxes')
      const killRes = await client.call('swarm.kill', { session_key: 'bg-s1', name: 'all' })
      expect(killRes.ok).toBe(false)
      expect(String(killRes.error)).toContain('written by Xerxes')

      client.frames.length = 0
      await client.call('slash', { command: '/init' })
      const refused = await client.next(
        f => eventFrame('notification')(f) && String((f.params?.payload as Record<string, unknown> | undefined)?.message ?? '').includes('only receives messages you type'),
      )
      expect(refused).toBeDefined()
      await Bun.sleep(40)
      expect(receivedPromptFrames).toHaveLength(2)
      for (const marker of xerxesOnlyMarkers) expect(promptDump()).not.toContain(marker)

      const goalRes = await client.call('session.goal', { session_key: 'bg-s1', input: 'Ship the TPU benchmark report' })
      expect(goalRes.ok).toBe(false)
      expect(String(goalRes.error)).toContain('own goal mode')
      expect((await client.call('session.goal', { session_key: 'bg-s1', input: '' })).ok).not.toBe(false)
      await Bun.sleep(25)
      expect(receivedPromptFrames).toHaveLength(2)

      const hubCall = makeHubCaller(client, hubKeys.privateKey, sessionId)
      const guestScopes = ['session.read', 'session.submit', 'session.steer', 'session.cancel']
      expect(await hubCall('turn.submit', { session_key: 'bg-s1', text: 'run the benchmark for me' }, { id: 'bob', name: 'Bob', scopes: guestScopes })).toMatchObject({ ok: false, code: 'antigravity-local-only' })
      expect(await hubCall('turn.steer', { session_key: 'bg-s1', content: 'also check p99' }, { id: 'bob', name: 'Bob', scopes: guestScopes })).toMatchObject({ ok: false, code: 'antigravity-local-only' })
      expect(await hubCall('turn.cancel', { session_key: 'bg-s1' }, { id: 'bob', name: 'Bob', scopes: guestScopes })).toMatchObject({ ok: false, code: 'antigravity-local-only' })

      const created = await client.call('schedule.create', {
        session_key: 'bg-s1', target: 'session', prompt: 'Report TPS', schedule: '0 9 * * *', paused: true,
        max_runs: 3, expires_at: new Date(Date.now() + 86_400_000).toISOString(),
      })
      expect((created.job as { target_session_id: string | null }).target_session_id).toBe(sessionId)
      const scheduleId = String((created.job as { id: string }).id)
      await expect(client.call('schedule.run', { session_key: 'bg-s1', schedule_id: scheduleId })).rejects.toThrow('only receives messages you type')
      await Bun.sleep(25)
      expect(receivedPromptFrames).toHaveLength(2)
    })
  })

  test('refuses Hub Autopilot/remote answers on Antigravity permission & question prompts and keeps steered @mentions verbatim', async () => {
    const extSessionId = 'agy-guard-sess-1'
    const receivedPromptFrames: Array<Record<string, unknown>> = []
    const agentReceivedResponses: Array<Record<string, unknown>> = []
    let turnNumber = 0
    let pendingPromptId: number | undefined

    await withHubAcpDaemon({
      prefix: 'xerxes-agy-hub-guard-',
      onFrame: (frame, h) => {
        if (frame.method === 'initialize') {
          rpcOk(h, frame.id, { protocolVersion: 1, agentInfo: { name: 'Antigravity ACP', version: '1.5.15' }, agentCapabilities: { promptCapabilities: { image: false, embeddedContext: false } } })
        } else if (frame.method === 'session/new') {
          rpcOk(h, frame.id, { sessionId: extSessionId, modes: { currentModeId: 'default', availableModes: [{ id: 'default', name: 'Default' }] } })
        } else if (frame.method === 'session/set_mode' || frame.method === 'session/set_config_option') {
          rpcOk(h, frame.id, {})
        } else if (frame.method === 'session/prompt') {
          turnNumber += 1
          receivedPromptFrames.push(frame.params as Record<string, unknown>)
          if (turnNumber === 1) {
            pendingPromptId = frame.id as number
            h.pushAgentFrame({
              jsonrpc: '2.0', id: 'perm-1', method: 'session/request_permission',
              params: {
                sessionId: extSessionId, toolCall: { toolCallId: 'tc-perm', title: 'Run shell command', kind: 'execute' },
                options: [{ optionId: 'allow', name: 'Allow once', kind: 'allow_once' }, { optionId: 'deny', name: 'Deny', kind: 'reject_once' }],
              },
            })
            return
          }
          pushUpd(h, extSessionId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `Turn ${turnNumber} ok` } })
          rpcOk(h, frame.id, { stopReason: 'end_turn' })
        } else if (frame.id === 'perm-1') {
          agentReceivedResponses.push(frame)
          h.pushAgentFrame({
            jsonrpc: '2.0', id: 'elicit-1', method: 'elicitation/create',
            params: {
              sessionId: extSessionId, toolCallId: 'tc-ask', mode: 'form', message: 'Pick an option',
              requestedSchema: { type: 'object', required: ['choice'], properties: { choice: { type: 'string', title: 'Choice', enum: ['a', 'b'] } } },
            },
          })
        } else if (frame.id === 'elicit-1') {
          agentReceivedResponses.push(frame)
          if (pendingPromptId !== undefined) {
            const id = pendingPromptId
            pendingPromptId = undefined
            pushUpd(h, extSessionId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Turn 1 ok' } })
            rpcOk(h, id, { stopReason: 'end_turn' })
          }
        }
      },
    }, async ({ root, client, hubKeys, getHarness }) => {
      await wFile(join(root, 'notes.txt'), 'secret-note-content\n')
      const init = await client.call('initialize', { session_key: 'hg-s1', project_dir: root })
      const sessionId = String(init.session_id)
      expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity', mode_id: 'default' })).ok).toBe(true)

      const signCall = makeHubCaller(client, hubKeys.privateKey, sessionId)
      await client.call('turn.submit', { session_key: 'hg-s1', text: 'Start task' })

      const approvalId = String((await client.next(eventFrame('approval_request'))).params?.payload?.request_id)
      expect(await signCall('permission_response', { request_id: approvalId, response: 'approve' }, { kind: 'agent', id: 'xerxes-supervisor', name: 'Xerxes Supervisor', scopes: ['permission.delegated'] }))
        .toMatchObject({ ok: false, code: 'antigravity-local-only' })
      expect(await signCall('permission_response', { request_id: approvalId, response: 'approve' }, { kind: 'user', id: 'bob', name: 'Bob', scopes: ['permission.respond'] }))
        .toMatchObject({ ok: false, code: 'antigravity-local-only' })
      expect(agentReceivedResponses).toHaveLength(0)

      expect((await client.call('turn.steer', { session_key: 'hg-s1', content: 'Inspect @notes.txt' })).ok).toBe(true)
      expect((await client.call('permission_response', { request_id: approvalId, response: 'approve' })).ok).toBe(true)

      const questionId = String((await client.next(eventFrame('question_request'))).params?.payload?.id)
      expect(await signCall('question_response', { request_id: questionId, answers: { choice: 'a' } }, { kind: 'agent', id: 'xerxes-supervisor', name: 'Xerxes Supervisor', scopes: ['question.delegated'] }))
        .toMatchObject({ ok: false, code: 'antigravity-local-only' })
      expect(await signCall('question_response', { request_id: questionId, answers: { choice: 'a' } }, { kind: 'user', id: 'bob', name: 'Bob', scopes: ['question.respond'] }))
        .toMatchObject({ ok: false, code: 'antigravity-local-only' })
      expect(agentReceivedResponses).toHaveLength(1)

      expect((await client.call('question_response', { request_id: questionId, answers: { choice: 'a' } })).ok).toBe(true)
      await waitUntil(() => receivedPromptFrames.length >= 2)
      expect(receivedPromptFrames).toHaveLength(2)
      expect(receivedPromptFrames[1]!.prompt).toEqual([{ type: 'text', text: 'Inspect @notes.txt' }])
      expect(JSON.stringify(receivedPromptFrames[1])).not.toContain('<attached_files>')
      expect(JSON.stringify(receivedPromptFrames[1])).not.toContain('secret-note-content')
      expect(getHarness()).toBeDefined()
    })
  })

  test('allows Hub owner human full pure-vanilla phone control on Antigravity (submit, live steer, queued steer, permission, question, cancel) while refusing non-owners and agents', async () => {
    const extSessionId = 'agy-owner-sess-1'
    const receivedPromptFrames: Array<Record<string, unknown>> = []
    const agentReceivedResponses: Array<Record<string, unknown>> = []
    let turnNumber = 0
    let pendingPromptId: number | undefined

    await withHubAcpDaemon({
      prefix: 'xerxes-agy-owner-phone-',
      onFrame: (frame, h) => {
        if (frame.method === 'initialize') {
          rpcOk(h, frame.id, { protocolVersion: 1, agentInfo: { name: 'antigravity', version: '1.5.0' }, agentCapabilities: { loadSession: true, promptCapabilities: { image: false, embeddedContext: false } } })
        } else if (frame.method === 'session/new') {
          rpcOk(h, frame.id, {
            sessionId: extSessionId,
            modes: { currentModeId: 'default', availableModes: [{ id: 'default', name: 'Default' }] },
            models: { currentModelId: 'gemini-3-pro', availableModels: [{ modelId: 'gemini-3-pro', name: 'Gemini 3 Pro' }] },
          })
        } else if (frame.method === 'session/set_mode' || frame.method === 'session/set_config_option') {
          rpcOk(h, frame.id, {})
        } else if (frame.method === 'session/prompt') {
          receivedPromptFrames.push((frame.params ?? {}) as Record<string, unknown>)
          turnNumber += 1
          if (turnNumber === 1) {
            pendingPromptId = frame.id as number
            pushUpd(h, extSessionId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Working on it…' } })
          } else if (turnNumber === 2) {
            const livePromptId = frame.id as number
            h.pushAgentFrame({
              jsonrpc: '2.0', id: 710, method: 'session/request_permission',
              params: {
                sessionId: extSessionId, toolCall: { toolCallId: 'tc-owner-perm-1', title: 'Run tests', kind: 'execute' },
                options: [{ optionId: 'allow_once', name: 'Allow once', kind: 'allow_once' }, { optionId: 'reject_once', name: 'Reject', kind: 'reject_once' }],
              },
            })
            if (pendingPromptId !== undefined) rpcOk(h, pendingPromptId, { stopReason: 'cancelled' })
            pendingPromptId = livePromptId
          } else if (turnNumber === 3) {
            pushUpd(h, extSessionId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Queued follow-up done.' } })
            rpcOk(h, frame.id, { stopReason: 'end_turn' })
          } else {
            pendingPromptId = frame.id as number
          }
        } else if (frame.method === 'session/cancel') {
          if (pendingPromptId !== undefined) { const id = pendingPromptId; pendingPromptId = undefined; rpcOk(h, id, { stopReason: 'cancelled' }) }
        } else if (frame.id === 710 && frame.result !== undefined) {
          agentReceivedResponses.push({ id: 710, result: frame.result })
          h.pushAgentFrame({
            jsonrpc: '2.0', id: 711, method: 'elicitation/create',
            params: { sessionId: extSessionId, mode: 'form', message: 'Pick rollout strategy', requestedSchema: { type: 'object', properties: { strategy: { type: 'string', enum: ['canary', 'full'] } } } },
          })
        } else if (frame.id === 711 && frame.result !== undefined) {
          agentReceivedResponses.push({ id: 711, result: frame.result })
          if (pendingPromptId !== undefined) { const id = pendingPromptId; pendingPromptId = undefined; rpcOk(h, id, { stopReason: 'end_turn' }) }
        }
      },
    }, async ({ root, client, runtime, bridgeHost, hubKeys }) => {
      await wFile(join(root, 'notes.txt'), 'secret-owner-note\n')
      const init = await client.call('initialize', { session_key: 'op-s1', project_dir: root })
      const sessionId = String(init.session_id)
      expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity', mode_id: 'default' })).ok).toBe(true)

      const signCall = makeHubCaller(client, hubKeys.privateKey, sessionId)
      expect(await signCall('turn.submit', { session_key: 'op-s1', text: 'forged agent turn' }, { kind: 'agent', owner: true, scopes: ['session.read', 'session.submit'] }))
        .toMatchObject({ ok: false, code: 'antigravity-local-only' })

      expect(await signCall('turn.submit', { session_key: 'op-s1', text: 'Refactor the retry loop', submission_id: 'phone-1' }, { owner: true }))
        .toMatchObject({ ok: true, disposition: 'started', submission_id: 'phone-1' })

      const turn1Begin = await client.next(eventFrame('turn_begin'))
      expect(turn1Begin.params?.payload?.user_input).toBe('Refactor the retry loop')
      expect(turn1Begin.params?.payload?.author).toBeUndefined()
      expect(receivedPromptFrames).toHaveLength(1)
      expect(receivedPromptFrames[0]!.prompt).toEqual([{ type: 'text', text: 'Refactor the retry loop' }])

      expect(await signCall('turn.steer', { session_key: 'op-s1', text: 'Check @notes.txt too' }, { owner: true }))
        .toMatchObject({ ok: true, disposition: 'live_steer' })
      expect(receivedPromptFrames).toHaveLength(2)
      expect(receivedPromptFrames[1]!.prompt).toEqual([{ type: 'text', text: 'Check @notes.txt too' }])
      expect(JSON.stringify(receivedPromptFrames[1])).not.toContain('<attached_files>')
      expect(JSON.stringify(receivedPromptFrames[1])).not.toContain('[steer from')

      const approvalId = String((await client.next(eventFrame('approval_request'))).params?.payload?.request_id)
      expect(await signCall('permission_response', { request_id: approvalId, response: 'approve' }, { id: 'bob', name: 'Bob', owner: false, scopes: ['permission.respond'] }))
        .toMatchObject({ ok: false, code: 'antigravity-local-only' })

      expect(await signCall('turn.steer', { session_key: 'op-s1', text: 'Follow up after done' }, { owner: true }))
        .toMatchObject({ ok: true, disposition: 'queued_steer' })

      expect(await signCall('permission_response', { request_id: approvalId, response: 'approve' }, { owner: true, scopes: ['permission.respond'] })).toMatchObject({ ok: true })
      expect(agentReceivedResponses).toHaveLength(1)

      const questionId = String((await client.next(eventFrame('question_request'))).params?.payload?.id)
      client.frames.length = 0
      expect(await signCall('question_response', { request_id: questionId, answers: { strategy: 'canary' } }, { owner: true, scopes: ['question.respond'] })).toMatchObject({ ok: true })
      expect(agentReceivedResponses).toHaveLength(2)

      await waitUntil(() => receivedPromptFrames.length >= 3)
      expect(receivedPromptFrames).toHaveLength(3)
      expect(receivedPromptFrames[2]!.prompt).toEqual([{ type: 'text', text: 'Follow up after done' }])
      expect(JSON.stringify(receivedPromptFrames[2])).not.toContain('[steer from')
      expect(JSON.stringify(receivedPromptFrames[2])).not.toContain('Erfan')
      expect((await client.next(eventFrame('turn_begin'))).params?.payload?.user_input).toBe('Follow up after done')
      await client.next(eventFrame('turn_end'))
      await waitUntil(() => !bridgeHost.hasActiveTurn(sessionId))

      expect(await signCall('turn.submit', { session_key: 'op-s1', text: 'Long running task' }, { owner: true })).toMatchObject({ ok: true, disposition: 'started' })
      await waitUntil(() => receivedPromptFrames.length >= 4)
      expect(await signCall('turn.cancel', { session_key: 'op-s1' }, { owner: true })).toMatchObject({ ok: true })

      const sharedNotices = client.frames.filter(
        f => eventFrame('notification')(f) && String((f.params?.payload as Record<string, unknown> | undefined)?.message ?? '').includes('shared with another participant'),
      )
      expect(sharedNotices).toHaveLength(0)
      expect((runtime.sessionStatus('op-s1')?.metadata.xerxes_collaboration as { shared?: boolean } | undefined)?.shared).toBe(false)

      expect(await signCall('turn.submit', { session_key: 'op-s1', text: 'guest trying to drive agy' }, { id: 'bob', name: 'Bob', owner: false, scopes: ['session.submit'] }))
        .toMatchObject({ ok: false, code: 'antigravity-local-only' })
      expect((runtime.sessionStatus('op-s1')?.metadata.xerxes_collaboration as { shared?: boolean } | undefined)?.shared).toBe(false)
    })
  })

  test('keeps non-Antigravity external ACP (Claude Code) phone submits and steers 100% pure vanilla without [steer from ...] or display prefixes', async () => {
    const extSessionId = 'cc-phone-sess-1'
    const receivedPromptFrames: Array<Record<string, unknown>> = []
    let turnNumber = 0
    let releaseTurn1: (() => void) | undefined

    await withHubAcpDaemon({
      prefix: 'xerxes-cc-phone-',
      agent: CLAUDE_STUB,
      onFrame: (frame, h) => {
        if (frame.method === 'initialize') {
          rpcOk(h, frame.id, { protocolVersion: 1, agentInfo: { name: 'claude-code', version: '1.0.0' }, agentCapabilities: { promptCapabilities: { image: false, embeddedContext: false } } })
        } else if (frame.method === 'session/new') {
          rpcOk(h, frame.id, { sessionId: extSessionId })
        } else if (frame.method === 'session/prompt') {
          receivedPromptFrames.push((frame.params ?? {}) as Record<string, unknown>)
          turnNumber += 1
          if (turnNumber === 1) {
            const id = frame.id
            releaseTurn1 = () => {
              pushUpd(h, extSessionId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Turn 1 done.' } })
              rpcOk(h, id, { stopReason: 'end_turn' })
            }
            return
          }
          pushUpd(h, extSessionId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `Turn ${turnNumber} done.` } })
          rpcOk(h, frame.id, { stopReason: 'end_turn' })
        }
      },
    }, async ({ root, client, runtime, bridgeHost, hubKeys }) => {
      await wFile(join(root, 'notes.txt'), 'secret-cc-note\n')
      const init = await client.call('initialize', { session_key: 'cc-s1', project_dir: root })
      const sessionId = String(init.session_id)
      expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'claude-code' })).ok).toBe(true)

      const signCall = makeHubCaller(client, hubKeys.privateKey, sessionId)
      const ownerOpts: HubSignOpts = { owner: true, scopes: ['session.read', 'session.submit', 'session.steer', 'session.cancel'] }

      expect(await signCall('turn.submit', { session_key: 'cc-s1', text: 'Fix login flow' }, ownerOpts)).toMatchObject({ ok: true, disposition: 'started' })
      await waitUntil(() => receivedPromptFrames.length >= 1)
      expect(receivedPromptFrames[0]!.prompt).toEqual([{ type: 'text', text: 'Fix login flow' }])

      expect(await signCall('turn.steer', { session_key: 'cc-s1', text: 'Keep @notes.txt untouched' }, ownerOpts)).toMatchObject({ ok: true, disposition: 'queued_steer' })
      client.frames.length = 0
      releaseTurn1?.()

      await waitUntil(() => receivedPromptFrames.length >= 2)
      expect(receivedPromptFrames).toHaveLength(2)
      expect(receivedPromptFrames[1]!.prompt).toEqual([{ type: 'text', text: 'Keep @notes.txt untouched' }])
      expect(JSON.stringify(receivedPromptFrames[1])).not.toContain('[steer from')
      expect(JSON.stringify(receivedPromptFrames[1])).not.toContain('<attached_files>')
      expect(JSON.stringify(receivedPromptFrames[1])).not.toContain('Erfan')
      expect((await client.next(eventFrame('turn_begin'))).params?.payload?.user_input).toBe('Keep @notes.txt untouched')
      await client.next(eventFrame('turn_end'))
      await waitUntil(() => !bridgeHost.hasActiveTurn(sessionId))
      await Bun.sleep(20)

      expect((await signCall('turn.steer', { session_key: 'cc-s1', text: 'must not start' }, { owner: true, deviceId: 'erfan-steer-only-watch', scopes: ['session.steer'] })).ok).toBe(false)
      expect(receivedPromptFrames).toHaveLength(2)

      expect(await signCall('turn.steer', { session_key: 'cc-s1', text: 'Run the smoke test', submission_id: 'idle-steer-1' }, ownerOpts))
        .toMatchObject({ ok: true, disposition: 'started', submission_id: 'idle-steer-1' })
      expect(await signCall('turn.steer', { session_key: 'cc-s1', text: 'Run the smoke test', submission_id: 'idle-steer-1' }, ownerOpts))
        .toMatchObject({ ok: true, duplicate: true, submission_id: 'idle-steer-1' })
      await waitUntil(() => receivedPromptFrames.length >= 3)
      expect(receivedPromptFrames).toHaveLength(3)
      expect(receivedPromptFrames[2]!.prompt).toEqual([{ type: 'text', text: 'Run the smoke test' }])
      await waitUntil(() => !bridgeHost.hasActiveTurn(sessionId))
      await Bun.sleep(20)

      expect((runtime.sessionStatus('cc-s1')?.metadata.xerxes_collaboration as { shared?: boolean } | undefined)?.shared).toBe(false)
      expect(await signCall('turn.submit', { session_key: 'cc-s1', text: 'Guest follow-up' }, { id: 'bob', name: 'Bob', scopes: ['session.submit'] }))
        .toMatchObject({ ok: true, disposition: 'started' })
      expect((runtime.sessionStatus('cc-s1')?.metadata.xerxes_collaboration as { shared?: boolean } | undefined)?.shared).toBe(true)
    })
  })

  test('supports Hub-owner acp.reconnect resume on disconnected Antigravity sessions, exposes acp status in session.history, and preserves user images on turn_begin, history, and transcriptContent', async () => {
    const preserved = transcriptContent({
      role: 'user',
      displayText: 'Check this screenshot',
      content: [
        { type: 'text', text: 'Check this screenshot' },
        { type: 'image_url', image_url: { url: `data:image/png;base64,${SAMPLE_PNG_BASE64}` } },
      ],
    })
    expect(Array.isArray(preserved)).toBe(true)
    expect(preserved).toEqual([
      { type: 'text', text: 'Check this screenshot' },
      { type: 'image_url', image_url: { url: `data:image/png;base64,${SAMPLE_PNG_BASE64}` } },
    ])

    let connectCount = 0
    const resumedSessionIds: string[] = []
    const extSessionId = 'agy-resume-sess-99'

    await withHubAcpDaemon({
      prefix: 'xerxes-agy-reconnect-img-',
      onFrame: (frame, h) => {
        if (frame.method === 'initialize') {
          rpcOk(h, frame.id, { protocolVersion: 1, agentInfo: { name: 'antigravity', version: '1.5.0' }, agentCapabilities: { loadSession: true, promptCapabilities: { image: true, embeddedContext: false } } })
        } else if (frame.method === 'session/load') {
          connectCount += 1
          const loadedId = String((frame.params as Record<string, unknown>)?.sessionId ?? '')
          resumedSessionIds.push(loadedId)
          rpcOk(h, frame.id, { sessionId: loadedId })
        } else if (frame.method === 'session/new') {
          connectCount += 1
          rpcOk(h, frame.id, { sessionId: extSessionId })
        } else if (frame.method === 'session/prompt') {
          pushUpd(h, extSessionId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Saw your photo!' } })
          rpcOk(h, frame.id, { stopReason: 'end_turn' })
        }
      },
    }, async ({ root, client, runtime, bridgeHost, hubKeys }) => {
      const init = await client.call('initialize', { session_key: 'rec-s1', project_dir: root })
      const sessionId = String(init.session_id)
      runtime.sessionStatus('rec-s1')!.metadata.acp_binding = {
        agent_id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp',
        cwd: root, external_session_id: extSessionId, connected: false,
      }

      expect((await client.call('session.history', { session_key: 'rec-s1', history_limit: 5 })).acp)
        .toEqual({ agent_id: 'antigravity', name: 'Antigravity', connected: false })

      const signCall = makeHubCaller(client, hubKeys.privateKey, sessionId)
      const scopes = ['session.read', 'session.submit']
      expect(await signCall('acp.reconnect', { session_key: 'rec-s1' }, { owner: false, scopes })).toMatchObject({ ok: false, code: 'antigravity-local-only' })
      expect(await signCall('acp.reconnect', { session_key: 'rec-s1' }, { kind: 'agent', owner: true, scopes })).toMatchObject({ ok: false, code: 'antigravity-local-only' })

      expect(await signCall('acp.reconnect', { session_key: 'rec-s1' }, { owner: true, scopes }))
        .toMatchObject({ ok: true, connected: true, agent_id: 'antigravity', name: 'Antigravity' })
      expect(connectCount).toBe(1)
      expect(resumedSessionIds).toEqual([extSessionId])
      expect((await client.call('session.history', { session_key: 'rec-s1', history_limit: 5 })).acp)
        .toEqual({ agent_id: 'antigravity', name: 'Antigravity', connected: true })

      client.frames.length = 0
      expect(await signCall('turn.submit', {
        session_key: 'rec-s1', text: 'Look at this image', images: [{ media_type: 'image/png', data: SAMPLE_PNG_BASE64 }],
      }, { owner: true, scopes })).toMatchObject({ ok: true, disposition: 'started' })

      const beginPayload = (await client.next(eventFrame('turn_begin'))).params?.payload as Record<string, unknown>
      expect(beginPayload.image_count).toBe(1)
      expect(beginPayload.images).toEqual([`data:image/png;base64,${SAMPLE_PNG_BASE64}`])

      await client.next(eventFrame('turn_end'))
      await waitUntil(() => !bridgeHost.hasActiveTurn(sessionId))
      const actions = ((await client.call('session.history', { session_key: 'rec-s1', history_limit: 5 })).history as { actions: Array<{ messages: Array<Record<string, unknown>> }> }).actions
      const userMsg = actions.flatMap(a => a.messages).find(m => m.role === 'user')!
      expect(Array.isArray(userMsg.content)).toBe(true)
      expect(JSON.stringify(userMsg.content)).toContain(`data:image/png;base64,${SAMPLE_PNG_BASE64}`)
    })
  })
})
