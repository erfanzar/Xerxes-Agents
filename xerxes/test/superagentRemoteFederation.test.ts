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
  const root = await mkdtemp(join(tmpdir(), 'xerxes-sa-remote-fed-'))
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({
    name: 'openrouter',
    provider: 'openrouter',
    apiKey: 'test-key',
    baseUrl: 'https://openrouter.ai/api/v1',
    model: 'anthropic/claude-sonnet-4',
    setActive: true,
  })

  const localCalls: Array<{ method: string; params: Record<string, unknown> }> = []
  const remoteCalls: Array<{ socketPath: string; method: string; params: Record<string, unknown> }> = []
  let modelStep = 0

  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'),
    hostname: 'erfans-macbook',
    profiles: profileStore,
    listWorkspaces: () => [{ id: 'local', label: 'MacRepo', projectDir: root, sessions: [] }],
    callLocalRpc: async (method, params) => {
      localCalls.push({ method, params: { ...params } })
      return { ok: true }
    },
    callRemoteRpc: async (socketPath, method, params) => {
      remoteCalls.push({ socketPath, method, params: { ...params } })
      if (method === 'session.active_list' || method === 'session.list') {
        return {
          ok: true,
          sessions: [
            {
              id: 'rem-sess-1',
              key: 'rem-key-1',
              title: 'Train TPU shader kernel',
              status: 'working',
              model: 'claude-sonnet-4-6',
              updated_at: '2026-12-08T23:55:00.000Z',
            },
          ],
        }
      }
      if (method === 'turn.steer') {
        return { ok: true, delivered: true }
      }
      return { ok: true }
    },
    completeModel: async () => {
      modelStep += 1
      if (modelStep === 1) {
        return {
          ok: true,
          text: '',
          tool_calls: [
            {
              id: 'tc-steer',
              name: 'task_steer',
              arguments: JSON.stringify({
                workspace_id: 'ssh:prism:abc123',
                task_id: 'rem-sess-1',
                text: 'Switch batch size to 64',
              }),
            },
          ],
        }
      }
      return { ok: true, text: 'Steered remote TPU session.', tool_calls: [] }
    },
    broadcast: () => undefined,
  })

  try {
    const syncRes = agent.syncRemoteWorkspaces({
      workspaces: [
        {
          id: 'ssh:prism:abc123',
          label: 'EasyDeL (ssh: prism)',
          host: 'prism',
          project_dir: '/home/erfan/EasyDeL',
          socket_path: '/tmp/xerxes-ssh-prism.sock',
        },
      ],
    })
    expect(syncRes).toEqual({ ok: true, count: 1 })
    await agent.refreshRemoteSessions()

    const opened = agent.open({})
    const workspaces = opened.workspaces as Array<Record<string, unknown>>
    const tasks = opened.tasks as Array<Record<string, unknown>>
    expect(workspaces.some(w => w.id === 'ssh:prism:abc123' && w.label === 'EasyDeL (ssh: prism)')).toBe(true)
    expect(tasks.some(t => t.id === 'rem-sess-1' && t.workspace_id === 'ssh:prism:abc123' && t.title === 'Train TPU shader kernel')).toBe(true)

    await agent.control({ autopilot: { enabled: true, mode: 'auto' } })
    await agent.send({ text: 'Tell the remote EasyDeL task to switch batch size to 64.' })

    // Wait for remote turn.steer call to land on the remote SSH socket (NOT local daemon!).
    const deadline = Date.now() + 5000
    while (Date.now() < deadline && !remoteCalls.some(c => c.method === 'turn.steer')) {
      await Bun.sleep(20)
    }

    const steerCall = remoteCalls.find(c => c.method === 'turn.steer')
    expect(steerCall).toBeDefined()
    expect(steerCall?.socketPath).toBe('/tmp/xerxes-ssh-prism.sock')
    expect(steerCall?.params).toMatchObject({
      project_dir: '/home/erfan/EasyDeL',
      session_key: 'rem-key-1',
      text: 'Switch batch size to 64',
    })
    expect(localCalls.some(c => c.method === 'turn.steer')).toBe(false)

    // Removing the remote workspace cleans it out of subsequent open() responses.
    expect(agent.syncRemoteWorkspaces({ workspaces: [] })).toEqual({ ok: true, count: 0 })
    const afterClear = agent.open({})
    expect((afterClear.workspaces as Array<Record<string, unknown>>).some(w => w.id === 'ssh:prism:abc123')).toBe(false)
  } finally {
    agent.close()
    await rm(root, { recursive: true, force: true })
  }
})

test('createBridge enforces Mac-local superagentCall allowlist and isolates superagent:event', async () => {
  const invoked: Array<{ channel: string; args: unknown[] }> = []
  const listeners = new Map<string, (value: unknown) => void>()
  const bridge = createBridge({
    async invoke(channel, ...args) {
      invoked.push({ channel, args })
      return { ok: true }
    },
    on(channel, listener) {
      listeners.set(channel, listener)
      return () => { listeners.delete(channel) }
    },
    setZoomFactor() {},
  })

  await bridge.superagentCall('superagent.open', { dot_id: 'd1' })
  expect(invoked.at(-1)).toEqual({
    channel: SUPERAGENT_CALL_CHANNEL,
    args: ['superagent.open', { dot_id: 'd1' }],
  })

  await expect(bridge.superagentCall('turn.submit', {})).rejects.toThrow('invalid superagent rpc method')
  await expect(bridge.superagentCall('superagent.remotes.sync', {})).rejects.toThrow('invalid superagent rpc method')

  const received: Array<{ type: string; payload: Record<string, unknown> }> = []
  const unsub = bridge.onSuperagentEvent(ev => received.push(ev))
  listeners.get(SUPERAGENT_EVENT_CHANNEL)?.({ type: 'superagent_event', payload: { kind: 'working', working: true } })
  listeners.get(SUPERAGENT_EVENT_CHANNEL)?.({ type: 'text_part', payload: { text: 'ignored non-superagent event' } })
  expect(received).toEqual([{ type: 'superagent_event', payload: { kind: 'working', working: true } }])
  unsub()
})
