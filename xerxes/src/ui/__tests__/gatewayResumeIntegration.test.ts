// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { mkdir, mkdtemp, realpath, rm } from 'node:fs/promises'
import { connect, type Socket } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { describe, expect, it, vi } from 'vitest'

import { InMemoryDaemonRuntime } from '../../daemon/runtime.js'
import { DaemonServer } from '../../daemon/server.js'
import { DaemonSwarmHost } from '../../daemon/swarmHost.js'
import { createGoal } from '../../runtime/goalDomain.js'
import { DaemonTranscriptStore } from '../../session/daemonTranscript.js'
import { $swarmStore, getSwarmSliceForSession, resetSwarmStore } from '../app/swarmStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { hydrateSwarmSession } from '../app/useSwarmSync.js'
import { toTranscriptMessages } from '../domain/messages.js'
import { GatewayClient } from '../gatewayClient.js'
import type { SessionResumeResponse } from '../gatewayTypes.js'

const connectSocket = (path: string) => new Promise<Socket>((resolve, reject) => { const s = connect({ path }); s.once('connect', () => resolve(s)); s.once('error', reject) })
const saveTranscript = (dir: string, sessionDirectory: string, workspaceRoot: string, sessionId: string, overrides: Partial<Parameters<DaemonTranscriptStore['save']>[0]>) =>
  new DaemonTranscriptStore({ currentProjectDirectory: dir, directory: sessionDirectory, workspaceRoot }).save({
    agentId: 'default', cwd: dir, extra: {}, format: 'bun-v2', interactionMode: 'code', key: sessionId, messages: [], metadata: {},
    pendingResumeReplays: [], planMode: false, schemaVersion: undefined, sessionId, thinkingContent: [], toolExecutions: [],
    totalInputTokens: 12, totalOutputTokens: 8, turnCount: 1, updatedAt: '2026-07-16T00:00:00.000Z', workspace: join(workspaceRoot, 'default'), ...overrides
  })

async function withResumedSocketClient(prefix: string, sessionId: string, sessionKey: string, transcript: Partial<Parameters<DaemonTranscriptStore['save']>[0]>, run: (client: GatewayClient) => Promise<void>) {
  const dir = await realpath(await mkdtemp(join(tmpdir(), prefix))), sessionDirectory = join(dir, 'sessions'), socketPath = join(dir, 'daemon.sock'), workspaceRoot = join(dir, 'agents')
  await saveTranscript(dir, sessionDirectory, workspaceRoot, sessionId, transcript)
  const server = new DaemonServer({ runtime: new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, model: 'gpt-4o', sessionDirectory, workspaceRoot }), socketPath })
  const client = new GatewayClient({ projectDir: dir, sessionKey })
  await server.start()
  try {
    ;(client as unknown as { attachSocket: (s: Socket) => void }).attachSocket(await connectSocket(socketPath))
    await run(client)
  } finally { client.close(); await server.stop(); await rm(dir, { force: true, recursive: true }) }
}

describe('GatewayClient resumed transcript integration', () => {
  it('reattaches running work by public ID and rejects a different workspace before changing its connection', async () => {
    const dir = await realpath(await mkdtemp(join(tmpdir(), 'xr-live-id-'))), otherProject = join(dir, 'other'); await mkdir(otherProject)
    let calls = 0
    const runtime = new InMemoryDaemonRuntime({
      async *run(_s, _t, signal) {
        calls++; yield { type: 'text_part', payload: { text: 'Work remains running' } }
        await new Promise<void>(r => { if (signal.aborted) r(); else signal.addEventListener('abort', () => r(), { once: true }) })
      }
    }, { model: 'gpt-4o', currentProjectDirectory: dir, sessionDirectory: join(dir, 'sessions') })
    const socketPath = join(dir, 'rpc.sock'), server = new DaemonServer({ runtime, socketPath, projectDirectory: dir })
    const owner = new GatewayClient({ externalSocketPath: socketPath, projectDir: dir })
    const visitor = new GatewayClient({ externalSocketPath: socketPath, projectDir: dir })
    const other = new GatewayClient({ externalSocketPath: socketPath, projectDir: otherProject })
    try {
      await server.start(); await owner.start(); await visitor.start(); await other.start()
      const created = await owner.request<{ session_id: string }>('session.create')
      await owner.request('turn.submit', { text: 'Keep working while another window opens' })
      await vi.waitFor(() => expect(calls).toBe(1))
      const live = runtime.listSessions().find(s => s.id === created.session_id)!, turn = live.activeTurnId
      const otherCreated = await other.request<{ session_id: string }>('session.create')
      await expect(other.request('session.resume', { session_id: created.session_id })).rejects.toThrow('another workspace')
      expect(await other.request('session.status', { structured: true, history_limit: 0 })).toMatchObject({ session: { id: otherCreated.session_id } })
      expect(await visitor.request('session.resume', { session_id: created.session_id })).toMatchObject({ session_id: created.session_id })
      expect(await visitor.request('session.status', { structured: true, history_limit: 0 })).toMatchObject({ session: { id: created.session_id, key: live.sessionKey } })
      expect(live.activeTurnId).toBe(turn); expect(calls).toBe(1); expect(runtime.listSessions().filter(s => s.id === created.session_id)).toEqual([live])
      await visitor.request('turn.cancel'); await vi.waitFor(() => expect(live.activeTurnId).toBe(''))
    } finally { owner.close(); visitor.close(); other.close(); await server.stop(); await runtime.shutdown(); await rm(dir, { recursive: true, force: true }) }
  })

  it('hydrates persisted daemon history once through the real socket protocol', () =>
    withResumedSocketClient('xerxes-gateway-resume-', 'c1d2e3f4', 'test:resume-integration', {
      messages: [
        { content: 'inspect the resume path', role: 'user' },
        { content: 'The persisted answer is visible.', role: 'assistant', turn_outcome: { version: 1, reason: 'aborted', turn_id: 'abcdef01' } }
      ]
    }, async client => {
      const forwarded: string[] = []
      client.on('event', e => { if ((e as { type?: string }).type === 'transcript.append') forwarded.push('transcript.append') })
      const resumed = await client.request<SessionResumeResponse>('session.resume', { session_id: 'c1d2e3f4' })
      expect(resumed).toMatchObject({ message_count: 2, resumed: 'c1d2e3f4', session_id: 'c1d2e3f4' })
      expect(resumed.messages).toEqual([
        { role: 'user', text: 'inspect the resume path' }, { role: 'assistant', text: 'The persisted answer is visible.' }, { role: 'assistant', text: 'interrupted', outcome: 'aborted' }
      ])
      expect(forwarded).toEqual([])
      const page = await client.request<{ history: { actions: { messages: Record<string, unknown>[] }[] } }>('session.history', { history_limit: 1 })
      expect(page.history.actions[0]?.messages[0]?.turn_outcome).toEqual({ version: 1, reason: 'aborted', turn_id: 'abcdef01' })
    }))

  it('hydrates persisted thinking traces and tool rows on resume', () =>
    withResumedSocketClient('xerxes-gateway-resume-tools-', 'd5e6f7a8', 'test:resume-tools', {
      messages: [
        { content: 'inspect auth', role: 'user' },
        { content: 'Let me read the file.', role: 'assistant', thinking: 'reasoning trace', tool_calls: [{ function: { arguments: { path: 'src/auth.ts' }, name: 'ReadFile' }, id: 'call_1', type: 'function' }] },
        { content: 'file body', name: 'ReadFile', role: 'tool', tool_call_id: 'call_1' },
        { content: 'The flow starts in auth.ts.', role: 'assistant' }
      ],
      thinkingContent: ['reasoning trace'],
      toolExecutions: [{ display_blocks: [], duration_ms: 200, name: 'ReadFile', permitted: true, result: 'file body', return_value: 'file body', tool_call_id: 'call_1' }]
    }, async client => {
      const resumed = await client.request<SessionResumeResponse>('session.resume', { session_id: 'd5e6f7a8' })
      expect(resumed).toMatchObject({ resumed: 'd5e6f7a8', session_id: 'd5e6f7a8' })
      expect(resumed.messages).toEqual([
        { role: 'user', text: 'inspect auth' }, { role: 'assistant', text: 'Let me read the file.', thinking: 'reasoning trace' },
        { context: 'src/auth.ts', duration_s: 0.2, name: 'ReadFile', role: 'tool' }, { role: 'assistant', text: 'The flow starts in auth.ts.' }
      ])
      const hydrated = toTranscriptMessages(resumed.messages)
      expect(hydrated).toHaveLength(3)
      expect(hydrated[0]).toEqual({ role: 'user', text: 'inspect auth' })
      expect(hydrated[1]).toEqual({ role: 'assistant', text: 'Let me read the file.', thinking: 'reasoning trace' })
      expect(hydrated[2]).toMatchObject({ role: 'assistant', text: 'The flow starts in auth.ts.' })
      expect(hydrated[2]?.tools).toHaveLength(1); expect(hydrated[2]?.tools?.[0]).toContain('Read File("src/auth.ts")'); expect(hydrated[2]?.tools?.[0]).toMatch(/✓$/)
    }))

  it('restores Immortals swarm board/overview/members, todos, goal, subagents, title, and session state across daemon restart', async () => {
    const dir = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-gateway-resume-swarm-')))
    const [sessionDirectory, swarmStorageRoot, socketPath, workspaceRoot] = ['sessions', 'swarms', 'daemon.sock', 'agents'].map(p => join(dir, p)) as [string, string, string, string]
    const sessionId = 'a1b2c3d4e5f6'
    const seedHost = new DaemonSwarmHost({ storageRootDir: swarmStorageRoot, defaultModel: () => 'gpt-4o' })
    const seedMgr = await seedHost.ensureSession({ id: sessionId, cwd: dir, model: 'gpt-4o' })
    await seedMgr.activate(true); await seedMgr.setTitle({ caller: 'coordinator', title: 'Full Resume Verification' })
    await seedMgr.add({ caller: 'coordinator', name: 'worker-a', brief: 'Inspect resume state', model: 'gpt-4o' })
    await seedMgr.add({ caller: 'coordinator', name: 'narrator', brief: 'Maintain overview', model: 'gpt-4o' })
    await seedMgr.postMessage({ caller: 'worker-a', text: '@coordinator [done] Board persisted cleanly.' })
    await seedMgr.updateOverview({ caller: 'narrator', summary: 'Worker A finished', markdown: '### Status\nAll persisted.' })
    await seedHost.close()
    const meta: Record<string, unknown> = {
      title: 'Resumed Swarm Session', model: 'gpt-4o', reasoning_effort: 'high',
      xerxes_todos_v1: [{ id: 'todo-1', content: 'Verify swarm restore', status: 'completed' }, { id: 'todo-2', content: 'Verify UI hydration', status: 'in_progress' }],
      xerxes_subagent_snapshots_v1: [{ id: 'sub-99', name: 'inspector', title: 'Inspect state', status: 'completed', summary: 'Clean' }]
    }
    createGoal(meta, sessionId, { objective: 'Restore all session and swarm state' }, Date.now())
    await saveTranscript(dir, sessionDirectory, workspaceRoot, sessionId, {
      interactionMode: 'plan', messages: [{ content: 'restore everything', role: 'user' }, { content: 'State saved.', role: 'assistant' }],
      metadata: meta, planMode: true, totalInputTokens: 512, totalOutputTokens: 128, turnCount: 3, updatedAt: '2026-12-06T00:02:00.000Z'
    })
    const server = new DaemonServer({
      runtime: new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: dir, model: 'default-model', sessionDirectory, workspaceRoot }),
      swarmHost: new DaemonSwarmHost({ storageRootDir: swarmStorageRoot, defaultModel: () => 'default-model' }), socketPath, projectDirectory: dir
    })
    const client = new GatewayClient({ externalSocketPath: socketPath, projectDir: dir })
    resetSwarmStore(); resetUiState(); await server.start()
    try {
      await client.start()
      const resumed = await client.request<SessionResumeResponse>('session.resume', { session_id: sessionId })
      expect(resumed).toMatchObject({
        session_id: sessionId, resumed: sessionId, title: 'Resumed Swarm Session',
        todos: [{ id: 'todo-1', content: 'Verify swarm restore', status: 'completed' }, { id: 'todo-2', content: 'Verify UI hydration', status: 'in_progress' }]
      })
      expect(resumed.subagent_snapshots).toEqual([expect.objectContaining({ id: 'sub-99', name: 'inspector', status: 'completed' })])
      expect(resumed.info).toMatchObject({ model: 'gpt-4o', mode: 'plan', reasoning_effort: 'high', goal: 'Restore all session and swarm state', goal_phase: 'active' })
      expect(resumed.info?.usage).toMatchObject({ input: 512, output: 128, turns: 3 })
      patchUiState({ sid: sessionId }); await hydrateSwarmSession(client, sessionId)
      const slice = getSwarmSliceForSession($swarmStore.get(), sessionId)
      expect(slice.status?.active).toBe(true); expect(slice.status?.title).toBe('Full Resume Verification')
      expect(slice.status?.overview?.summary).toBe('Worker A finished')
      expect(slice.status?.members.some(m => m.name === 'worker-a' && m.state === 'stopped')).toBe(true)
      expect(slice.messages.length).toBeGreaterThanOrEqual(3)
      expect(slice.messages.some(m => m.agent === 'worker-a' && m.text.includes('Board persisted cleanly.'))).toBe(true)
    } finally { resetSwarmStore(); resetUiState(); client.close(); await server.stop(); await rm(dir, { force: true, recursive: true }) }
  })
})
