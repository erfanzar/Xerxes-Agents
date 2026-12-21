// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import { LocalSuperagent } from '../src/daemon/localSuperagent.js'
import { createBridge, SUPERAGENT_CALL_CHANNEL, SUPERAGENT_EVENT_CHANNEL } from '../src/desktop/bridgeApi.js'

test('LocalSuperagent federates Desktop SSH remote workspaces, routes remote commands over socket, and keeps Antigravity Mac-only', async () => {
  const root = await mkdtemp(join(tmpdir(), 'xerxes-sa-remote-fed-')); const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  const localCalls: Array<{ method: string; params: Record<string, unknown> }> = []
  const remoteCalls: Array<{ socketPath: string; method: string; params: Record<string, unknown> }> = []; let modelStep = 0
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'), hostname: 'demo-host', profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'MacRepo', projectDir: root, sessions: [] }],
    callLocalRpc: async (method, params) => { localCalls.push({ method, params: { ...params } }); return { ok: true } },
    callRemoteRpc: async (socketPath, method, params) => {
      remoteCalls.push({ socketPath, method, params: { ...params } })
      if (method === 'session.active_list' || method === 'session.list') {
        return {
          ok: true,
          sessions: [
            {
              id: 'rem-sess-1', key: 'rem-key-1', title: 'Train TPU shader kernel', status: 'working', model: 'claude-sonnet-4-6',
              updated_at: '2026-12-08T23:55:00.000Z'
            },
          ],
        }
      }
      if (method === 'turn.steer') { return { ok: true, delivered: true } } return { ok: true }
    },
    completeModel: async () => {
      modelStep += 1
      if (modelStep === 1) {
        return {
          ok: true, text: '',
          tool_calls: [
            {
              id: 'tc-steer', name: 'task_steer',
              arguments: JSON.stringify({ workspace_id: 'ssh:demo-remote:abc123', task_id: 'rem-sess-1', text: 'Switch batch size to 64' })
            },
          ]
        }
      }
      return { ok: true, text: 'Steered remote TPU session.', tool_calls: [] }
    },
    broadcast: () => undefined
  })
  try {
    const syncRes = agent.syncRemoteWorkspaces({
      workspaces: [
        { id: 'ssh:demo-remote:abc123', label: 'DemoProject (ssh: demo-remote)', host: 'demo-remote', project_dir: '/srv/remote/project', socket_path: '/tmp/xerxes-ssh-demo-remote.sock' },
      ],
    })
    expect(syncRes).toEqual({ ok: true, count: 1 }); await agent.refreshRemoteSessions(); const opened = agent.open({})
    const workspaces = opened.workspaces as Array<Record<string, unknown>>; const tasks = opened.tasks as Array<Record<string, unknown>>
    expect(workspaces.some(w => w.id === 'ssh:demo-remote:abc123' && w.label === 'DemoProject (ssh: demo-remote)')).toBe(true)
    expect(tasks.some(t => t.id === 'rem-sess-1' && t.workspace_id === 'ssh:demo-remote:abc123' && t.title === 'Train TPU shader kernel')).toBe(true)
    await agent.control({ autopilot: { enabled: true, mode: 'auto' } }); await agent.send({ text: 'Tell the remote DemoProject task to switch batch size to 64.' })

    const deadline = Date.now() + 5000
    while (Date.now() < deadline && !remoteCalls.some(c => c.method === 'turn.steer')) { await Bun.sleep(20) }
    const steerCall = remoteCalls.find(c => c.method === 'turn.steer'); expect(steerCall).toBeDefined()
    expect(steerCall?.socketPath).toBe('/tmp/xerxes-ssh-demo-remote.sock')
    expect(steerCall?.params).toMatchObject({ project_dir: '/srv/remote/project', session_key: 'rem-key-1', text: 'Switch batch size to 64' })
    expect(localCalls.some(c => c.method === 'turn.steer')).toBe(false)

    expect(agent.syncRemoteWorkspaces({ workspaces: [] })).toEqual({ ok: true, count: 0 }); const afterClear = agent.open({})
    expect((afterClear.workspaces as Array<Record<string, unknown>>).some(w => w.id === 'ssh:demo-remote:abc123')).toBe(false)
  } finally {
    agent.close(); await rm(root, { recursive: true, force: true })
  }
})

test('createBridge enforces Mac-local superagentCall allowlist and isolates superagent:event', async () => {
  const invoked: Array<{ channel: string; args: unknown[] }> = []; const listeners = new Map<string, (value: unknown) => void>()
  const bridge = createBridge({
    async invoke(channel, ...args) { invoked.push({ channel, args }); return { ok: true } },
    on(channel, listener) { listeners.set(channel, listener); return () => { listeners.delete(channel) } }, setZoomFactor() {}
  })
  await bridge.superagentCall('superagent.open', { dot_id: 'd1' })
  expect(invoked.at(-1)).toEqual({ channel: SUPERAGENT_CALL_CHANNEL, args: ['superagent.open', { dot_id: 'd1' }] })
  await expect(bridge.superagentCall('turn.submit', {})).rejects.toThrow('invalid superagent rpc method')
  await expect(bridge.superagentCall('superagent.remotes.sync', {})).rejects.toThrow('invalid superagent rpc method')
  const received: Array<{ type: string; payload: Record<string, unknown> }> = []; const unsub = bridge.onSuperagentEvent(ev => received.push(ev))
  listeners.get(SUPERAGENT_EVENT_CHANNEL)?.({ type: 'superagent_event', payload: { kind: 'working', working: true } })
  listeners.get(SUPERAGENT_EVENT_CHANNEL)?.({ type: 'text_part', payload: { text: 'ignored non-superagent event' } })
  expect(received).toEqual([{ type: 'superagent_event', payload: { kind: 'working', working: true } }]); unsub()
})

test('LocalSuperagent blocks driving open or saved Antigravity sessions on remote SSH workspaces while allowing non-AGY remote tasks', async () => {
  const root = await mkdtemp(join(tmpdir(), 'xerxes-sa-remote-agy-block-')); const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true
  })
  const remoteCalls: Array<{ socketPath: string; method: string; params: Record<string, unknown> }> = []; const toolOutputs: string[] = []
  const events: Array<Record<string, unknown>> = []; let modelStep = 0; let refreshedOnce = false
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'), hostname: 'test-macbook', profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'MacRepo', projectDir: root, sessions: [] }], callLocalRpc: async () => ({ ok: true }),
    callRemoteRpc: async (socketPath, method, params) => {
      remoteCalls.push({ socketPath, method, params: { ...params } })
      if (method === 'session.active_list' || method === 'session.list') {
        const activeRows: Record<string, unknown>[] = [
          {
            id: 'rem-agy-open', key: 'rem-agy-key', title: 'Remote AGY Session', status: 'working', model: 'antigravity/gemini-2.5-pro',
            acp_binding: { agent_id: 'antigravity', provider: 'antigravity', connected: true }, updated_at: '2026-12-08T23:55:00.000Z'
          },
          {
            id: 'rem-claude-1', key: 'rem-claude-key', title: 'Remote Claude Session', status: 'working', model: 'claude-sonnet-4-6',
            updated_at: '2026-12-08T23:54:00.000Z'
          },
        ]
        if (!refreshedOnce) {
          refreshedOnce = true
          activeRows.push({
            id: 'rem-agy-saved', title: 'Saved Remote AGY Session', status: 'idle', model: 'gemini-2.5-pro', updated_at: '2026-12-08T23:50:00.000Z'
          })
        }
        return { ok: true, sessions: activeRows }
      }
      if (method === 'session.open' && params.session_key === 'rem-agy-saved') {
        return {
          ok: true,
          session: { id: 'rem-agy-saved', key: 'rem-agy-saved-key', saved_acp_binding: { agent_id: 'antigravity', provider: 'antigravity', connected: false } },
        }
      }
      if (method === 'session.open') { return { ok: true, session: { id: 'rem-new-1', key: String(params.session_key) } } } return { ok: true, delivered: true }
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
          tool_calls: [
            { id: 'r1', name: 'task_start', arguments: JSON.stringify({ workspace_id: 'ssh:demo-remote:agy1', task_id: 'rem-agy-open', text: 'Drive open remote AGY' }) },
            { id: 'r2', name: 'task_steer', arguments: JSON.stringify({ workspace_id: 'ssh:demo-remote:agy1', task_id: 'rem-agy-open', text: 'Steer open remote AGY' }) },
            { id: 'r3', name: 'model_set', arguments: JSON.stringify({ workspace_id: 'ssh:demo-remote:agy1', task_id: 'rem-agy-open', provider_profile: 'openrouter', model: 'anthropic/claude-sonnet-4' }) },
            { id: 'r3b', name: 'task_start', arguments: JSON.stringify({ workspace_id: 'ssh:demo-remote:agy1', task_id: 'rem-agy-saved', text: 'Drive saved remote AGY' }) },
            { id: 'r4', name: 'task_start', arguments: JSON.stringify({ workspace_id: 'ssh:demo-remote:agy1', text: 'Spawn new remote AGY', runtime: 'antigravity' }) },
            { id: 'r5', name: 'task_steer', arguments: JSON.stringify({ workspace_id: 'ssh:demo-remote:agy1', task_id: 'rem-claude-1', text: 'Steer normal remote Claude task' }) },
          ]
        }
      }
      return { ok: true, text: 'Remote AGY blocks verified.', tool_calls: [] }
    },
    broadcast: (_type, payload) => { events.push(payload) }
  })
  try {
    agent.syncRemoteWorkspaces({
      workspaces: [
        { id: 'ssh:demo-remote:agy1', label: 'Remote (ssh: demo-remote)', host: 'demo-remote', project_dir: '/srv/repo', socket_path: '/tmp/xerxes-ssh-demo-remote-agy.sock' },
      ],
    })
    await agent.refreshRemoteSessions(); agent.open({}); await agent.control({ autopilot: { enabled: true, mode: 'auto' } })
    await agent.send({ text: 'Test remote SSH Antigravity isolation.' }); const deadline = Date.now() + 5000
    while (
      Date.now() < deadline && !events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Remote AGY blocks verified.')
    ) {
      await Bun.sleep(20)
    }

    const remoteDrivingOnAgy = remoteCalls.filter(
      c =>
        (c.params.session_key === 'rem-agy-key' || c.params.agent_id === 'antigravity') &&
        ['turn.submit', 'turn.steer', 'acp.connect', 'acp.reconnect', 'set_model', 'set_mode'].includes(c.method),
    )
    expect(remoteDrivingOnAgy).toEqual([]); expect(remoteCalls.some(c => c.method === 'acp.connect')).toBe(false)
    expect(remoteCalls.some(c => c.method === 'turn.submit')).toBe(false); expect(remoteCalls.some(c => c.method === 'set_model')).toBe(false)

    const claudeSteer = remoteCalls.find(c => c.method === 'turn.steer' && c.params.session_key === 'rem-claude-key'); expect(claudeSteer).toBeDefined()
    expect(claudeSteer?.params.text).toBe('Steer normal remote Claude task')

    expect(toolOutputs.filter(out => out.includes('remote SSH workspaces') || out.includes('cannot steer Antigravity')).length).toBeGreaterThanOrEqual(5)

    const internal = agent as unknown as {
      callWorkspaceRpc(
        ws: { id: string; label: string; projectDir: string; sessions: readonly Record<string, unknown>[]; isRemote: boolean; socketPath: string },
        method: string,
        params: Readonly<Record<string, unknown>>,
      ): Promise<Record<string, unknown>>
      knownAntigravitySessions: Set<string>
    }
    const remoteWs = {
      id: 'ssh:demo-remote:agy1', label: 'Remote (ssh: demo-remote)', projectDir: '/srv/repo', sessions: [], isRemote: true, socketPath: '/tmp/xerxes-ssh-demo-remote-agy.sock'
    }
    for (const method of ['turn.submit', 'turn.steer', 'acp.reconnect', 'set_model', 'set_mode']) {
      const res = await internal.callWorkspaceRpc(remoteWs, method, { session_key: 'rem-agy-key' }); expect(res).toMatchObject({ ok: false, code: 'forbidden' })
    }
    expect(remoteCalls.some(c => c.method === 'acp.reconnect' || c.method === 'set_mode')).toBe(false)

    expect([...internal.knownAntigravitySessions].some(k => k.startsWith('ssh:demo-remote:agy1\0'))).toBe(true); agent.syncRemoteWorkspaces({ workspaces: [] })
    expect([...internal.knownAntigravitySessions].some(k => k.startsWith('ssh:demo-remote:agy1\0'))).toBe(false)
  } finally {
    agent.close(); await rm(root, { recursive: true, force: true })
  }
})
