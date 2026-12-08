// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { join } from 'node:path'

import { HUB_METHODS } from '../src/hub/protocol.js'
import { HUB_DAEMON_METHODS } from '../src/hub/runtimePool.js'
import type { ApprovedChannelDestination, ChannelDispatchPort } from '../src/hub/supervisor/abilities/channelsBridge.js'
import { createProductionRiskHost } from '../src/hub/supervisor/abilities/riskHost.js'
import { createHubSupervisor } from '../src/hub/supervisor/index.js'
import { SUPERVISOR_TOOLS } from '../src/hub/supervisor/schemas.js'
import { parseSuperagentJobs, parseSuperagentMemory, parseSuperagentSchedules } from '../src/ui/superagent/jobs.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { disposeAll, registerCleanup, tempDir } from './hubHarness.js'
import { makeWorld, scriptedModel } from './hubSupervisorHarness.js'

afterEach(disposeAll)

function call(id: string, name: string, args: JsonObject) {
  return { id, type: 'function' as const, function: { name, arguments: args } }
}

async function until(check: () => boolean, ms = 3000): Promise<void> {
  const deadline = Date.now() + ms
  while (!check()) {
    if (Date.now() > deadline) throw new Error('condition not reached')
    await Bun.sleep(10)
  }
}

test('God Agent wires operator memory, cron schedules, and context injection end-to-end', async () => {
  const world = makeWorld()
  let now = Date.UTC(2026, 3, 15, 10, 0, 0)
  const dir = await tempDir('superagent-god-memory-cron-')
  const databasePath = join(dir, 'hub.sqlite')
  const fake = scriptedModel([
    // Turn 1: store operator memory + search + create recurring cron schedule
    {
      text: '',
      toolCalls: [
        call('c1', 'memory_put', {
          key: 'deploy_policy',
          kind: 'playbook',
          text: 'Always run bun run verify before tagging releases.',
          tags: ['release', 'ops'],
          workspace_hint: 'w1',
        }),
        call('c2', 'memory_search', { query: 'verify', kind: 'playbook' }),
        call('c3', 'schedule_create', {
          workspace_id: 'w1',
          name: 'hourly-health',
          cron_expr: '*/5 * * * *',
          timezone: 'UTC',
          reason: 'Check workspace w1 test health',
        }),
      ],
      usage: { inputTokens: 10, outputTokens: 10 },
    },
    { text: 'Saved playbook and created hourly-health schedule.', toolCalls: [], usage: { inputTokens: 10, outputTokens: 10 } },
    // Turn 2: triggered by cron schedule tick -> must receive operator_memory in context
    { text: 'Checked health on schedule.', toolCalls: [], usage: { inputTokens: 10, outputTokens: 10 } },
    // Turn 3: remove memory entry
    {
      text: '',
      toolCalls: [call('c4', 'memory_remove', { key: 'deploy_policy' })],
      usage: { inputTokens: 10, outputTokens: 10 },
    },
    { text: 'Removed deploy_policy.', toolCalls: [], usage: { inputTokens: 10, outputTokens: 10 } },
  ])

  const supervisor = createHubSupervisor({
    identity: world.identity,
    overlay: world.overlay,
    workspaces: world.workspaces,
    backend: world.backend,
    clock: () => now,
    databasePath,
    model: fake.model,
    persona: 'Offline God Agent test',
    execute: async () => ({ ok: true as const, command_id: 'c', state: 'accepted' as const, result: {} }),
    isHubOwner: id => id === 'owner',
    autopilot: { checkInMs: 0 },
  })
  registerCleanup(() => supervisor.close())

  const ownerCtx = { context: world.identity.context('owner'), grants: world.identity.grantsFor('owner') }
  const aliceCtx = { context: world.identity.context('alice'), grants: world.identity.grantsFor('alice') }
  const thread = supervisor.threads.privateFor(world.user('owner'))

  await supervisor.handlers['supervisor.message.submit']!(ownerCtx, {
    thread_id: thread.id,
    text: 'Remember our release playbook and schedule health checks.',
    message_id: 'msg-1',
  })
  await until(() => fake.requests.length === 2)

  // Wire formats match TUI parsers and enforce owner-only access
  await expect(Promise.resolve().then(() => supervisor.handlers['supervisor.memory.list']!(aliceCtx, {}))).rejects.toThrow('Hub owner')
  await expect(Promise.resolve().then(() => supervisor.handlers['supervisor.schedules.list']!(aliceCtx, {}))).rejects.toThrow('Hub owner')

  const rawMemory = await supervisor.handlers['supervisor.memory.list']!(ownerCtx, {})
  const parsedMemory = parseSuperagentMemory(rawMemory)
  expect(parsedMemory).toHaveLength(1)
  expect(parsedMemory[0]).toMatchObject({
    key: 'deploy_policy',
    kind: 'playbook',
    workspaceHint: 'w1',
    source: 'owner',
    tags: ['release', 'ops'],
  })

  const rawSchedules = await supervisor.handlers['supervisor.schedules.list']!(ownerCtx, {})
  const parsedSchedules = parseSuperagentSchedules(rawSchedules)
  expect(parsedSchedules).toHaveLength(1)
  expect(parsedSchedules[0]).toMatchObject({
    name: 'hourly-health',
    workspace: 'w1',
    cronExpr: '*/5 * * * *',
    enabled: true,
  })

  // Advance clock past nextRunAt and tick scheduler -> wakes owner thread with operator memory injected
  now += 6 * 60_000
  const fired = await supervisor.abilities.schedules.tick(now)
  expect(fired).toHaveLength(1)
  expect(fired[0]?.lastStatus).toBe('delivered')
  await until(() => fake.requests.length === 3)
  const wakeRequest = JSON.stringify(fake.requests[2])
  expect(wakeRequest).toContain('operator_memory')
  expect(wakeRequest).toContain('deploy_policy')
  expect(wakeRequest).toContain('hourly-health')

  // Toggle + remove schedule and verify memory removal
  const scheduleId = parsedSchedules[0]!.id
  expect(supervisor.abilities.schedules.toggle({ owner: 'owner', thread: thread.id, workspace: 'w1' }, scheduleId, false).enabled).toBe(false)
  expect(supervisor.abilities.schedules.remove({ owner: 'owner', thread: thread.id, workspace: 'w1' }, scheduleId)).toBe(true)
  expect(parseSuperagentSchedules(await supervisor.handlers['supervisor.schedules.list']!(ownerCtx, {}))).toEqual([])

  await supervisor.handlers['supervisor.message.submit']!(ownerCtx, {
    thread_id: thread.id,
    text: 'Forget deploy_policy.',
    message_id: 'msg-2',
  })
  await until(() => fake.requests.length === 5)
  expect(parseSuperagentMemory(await supervisor.handlers['supervisor.memory.list']!(ownerCtx, {}))).toEqual([])
})

test('God Agent wires multi-workspace job DAGs, handoff artifacts, and automatic downstream unblock wakes', async () => {
  const world = makeWorld()
  let now = Date.UTC(2026, 3, 15, 11, 0, 0)
  const dir = await tempDir('superagent-god-dag-')
  const databasePath = join(dir, 'hub.sqlite')
  let upstreamId = ''
  let downstreamId = ''

  const modelPort = {
    id: 'test/dag',
    reportsCost: false,
    step: 0,
    async complete(req: Parameters<ReturnType<typeof scriptedModel>['model']['complete']>[0]) {
      this.step += 1
      if (this.step === 1) {
        return {
          text: '',
          toolCalls: [
            call('j1', 'job_create', {
              workspace_id: 'w1',
              objective: 'Build API schema',
              criteria: ['schema exported'],
              runtime: 'claude-code',
              model: 'claude-opus-4',
            }),
          ],
          usage: { inputTokens: 5, outputTokens: 5 },
        }
      }
      if (this.step === 2) {
        const lastTool = req.messages.filter(m => m.role === 'tool').at(-1)
        const match = typeof lastTool?.content === 'string' ? lastTool.content.match(/"id":"(job-[^"]+)"/) : null
        upstreamId = match?.[1] ?? ''
        return {
          text: '',
          toolCalls: [
            call('j2', 'job_create', {
              workspace_id: 'w2',
              objective: 'Consume API schema in frontend',
              criteria: ['client compiles'],
              depends_on: [upstreamId],
              runtime: 'codex',
              model: 'gpt-5-codex',
            }),
          ],
          usage: { inputTokens: 5, outputTokens: 5 },
        }
      }
      if (this.step === 3) {
        const lastTool = req.messages.filter(m => m.role === 'tool').at(-1)
        const match = typeof lastTool?.content === 'string' ? lastTool.content.match(/"id":"(job-[^"]+)"/) : null
        downstreamId = match?.[1] ?? ''
        return { text: `Created DAG ${upstreamId} -> ${downstreamId}`, toolCalls: [], usage: { inputTokens: 5, outputTokens: 5 } }
      }
      if (this.step === 4) {
        return {
          text: '',
          toolCalls: [
            call('j3', 'job_artifact', {
              workspace_id: 'w1',
              job_id: upstreamId,
              label: 'openapi-spec',
              summary: 'Generated v2 OpenAPI contract',
              path: 'docs/openapi.json',
            }),
            call('j4', 'job_judge', {
              workspace_id: 'w1',
              job_id: upstreamId,
              verdict: 'done',
              evidence: 'Schema tests passed',
              artifacts: [{ label: 'schema-sha', summary: 'abc123' }],
            }),
          ],
          usage: { inputTokens: 5, outputTokens: 5 },
        }
      }
      return { text: 'Completed upstream job and noticed downstream wake.', toolCalls: [], usage: { inputTokens: 5, outputTokens: 5 } }
    },
  }

  const supervisor = createHubSupervisor({
    identity: world.identity,
    overlay: world.overlay,
    workspaces: world.workspaces,
    backend: world.backend,
    clock: () => now,
    databasePath,
    model: modelPort,
    persona: 'Offline DAG test',
    execute: async () => ({ ok: true as const, command_id: 'c', state: 'accepted' as const, result: {} }),
    isHubOwner: id => id === 'owner',
    autopilot: { checkInMs: 0 },
  })
  registerCleanup(() => supervisor.close())

  const ownerCtx = { context: world.identity.context('owner'), grants: world.identity.grantsFor('owner') }
  const thread = supervisor.threads.privateFor(world.user('owner'))

  await supervisor.handlers['supervisor.message.submit']!(ownerCtx, {
    thread_id: thread.id,
    text: 'Plan API then frontend across w1 and w2.',
    message_id: 'dag-1',
  })
  await until(() => modelPort.step >= 3 && downstreamId !== '')

  const before = parseSuperagentJobs(await supervisor.handlers['supervisor.jobs.list']!(ownerCtx, {}))
  const jobA = before.find(j => j.id === upstreamId)
  const jobB = before.find(j => j.id === downstreamId)
  expect(jobA).toMatchObject({ workspaceId: 'w1', runtime: 'claude-code', model: 'claude-opus-4' })
  expect(jobB).toMatchObject({ workspaceId: 'w2', runtime: 'codex', model: 'gpt-5-codex', dependsOn: [upstreamId], blockedBy: [upstreamId] })

  // Complete upstream job with artifacts -> unblocks jobB and schedules an unblock wake
  await supervisor.handlers['supervisor.message.submit']!(ownerCtx, {
    thread_id: thread.id,
    text: 'Attach spec artifact and close job A.',
    message_id: 'dag-2',
  })
  await until(() => modelPort.step >= 5)

  const after = parseSuperagentJobs(await supervisor.handlers['supervisor.jobs.list']!(ownerCtx, {}))
  const jobAAfter = after.find(j => j.id === upstreamId)
  const jobBAfter = after.find(j => j.id === downstreamId)
  expect(jobAAfter?.status).toBe('done')
  expect(jobAAfter?.artifacts?.map(a => a.label)).toEqual(['openapi-spec', 'schema-sha'])
  expect(jobBAfter?.blockedBy).toBeUndefined()

  // Verify the unblock wake was queued for w2 carrying the upstream artifact summary
  const w2Wakes = supervisor.abilities.wakes.list({ owner: 'owner', thread: thread.id, workspace: 'w2' })
  expect(w2Wakes.some(w => w.reason.includes('job_unblocked') && w.reason.includes('openapi-spec'))).toBe(true)
})

test('God Agent wires runtime/swarm inspection, workspace diff/artifacts, channels, envelopes, and preserves safety invariants', async () => {
  const world = makeWorld()
  const dir = await tempDir('superagent-god-senses-actuators-')
  const databasePath = join(dir, 'hub.sqlite')
  const backendCalls: Array<{ workspaceId: string; method: string; params: Readonly<Record<string, unknown>> }> = []
  const backend = {
    async call(workspaceId: string, method: string, params: Readonly<Record<string, unknown>> = {}) {
      backendCalls.push({ workspaceId, method, params })
      if (method === 'runtime.status') {
        return {
          state: 'accepted' as const,
          result: { protocol_version: 35, runtime_ready: true, model: 'gpt-5', provider: 'openai', active_subagents: 2 },
        }
      }
      if (method === 'acp.agents') {
        return {
          state: 'accepted' as const,
          result: {
            agents: [
              { id: 'claude-code', name: 'Claude Code', installed: true, connected: false },
              { id: 'antigravity', name: 'Antigravity', installed: true, connected: false },
            ],
          },
        }
      }
      if (method === 'swarm.status') {
        return {
          state: 'accepted' as const,
          result: {
            active: true,
            session_id: 's-swarm',
            title: 'God Agent Swarm',
            head: 3,
            members: [{ name: 'daemon-fix', state: 'working', model: 'gemini' }],
          },
        }
      }
      if (method === 'swarm.board') {
        return {
          state: 'accepted' as const,
          result: {
            head: 3,
            messages: [{ seq: 3, agent: 'daemon-fix', channel: 'board', text: 'Wave 2 running', time: '2026-04-15T10:00:00Z' }],
          },
        }
      }
      if (method === 'superagent.observe') {
        if (params.ability === 'workspace.diff') return { state: 'accepted' as const, result: { scope: params.scope ?? 'working', stat: '1 file changed', patch: '+ok' } }
        if (params.ability === 'workspace.artifacts') return { state: 'accepted' as const, result: { items: [{ path: 'dist/report.json', size: 42 }] } }
        if (params.ability === 'machine.health') return { state: 'accepted' as const, result: { accelerators: { available: true, accelerators: [{ vendor: 'apple', kind: 'gpu', name: 'Apple M4' }] } } }
      }
      return { state: 'accepted' as const, result: {} }
    },
  }

  const sentChannels: Array<{ ownerId: string; destId: string; text: string; key: string }> = []
  const approvedDestinations: readonly ApprovedChannelDestination[] = [
    { id: 'tg-owner', channel: 'telegram', label: 'Owner Telegram', mode: 'auto', target: 'chat_id_secret_999' },
  ]
  const channels: ChannelDispatchPort = {
    listApproved: ownerId => (ownerId === 'owner' ? approvedDestinations : []),
    async send(ownerId, destId, text, key) {
      sentChannels.push({ ownerId, destId, text, key })
      return { state: 'sent', deliveryId: 'deliv-1' }
    },
  }

  const fake = scriptedModel([
    // Turn 1: exercise senses + approved channel dispatch + risky action + forbidden permission answer
    {
      text: '',
      toolCalls: [
        call('t1', 'runtime_inventory', { workspace_id: 'w1' }),
        call('t2', 'swarm_inspect', { workspace_id: 'w1', limit: 10 }),
        call('t3', 'workspace_diff', { workspace_id: 'w1', scope: 'staged' }),
        call('t4', 'workspace_artifacts', { workspace_id: 'w1', limit: 5 }),
        call('t5', 'machine_health', { workspace_id: 'w1' }),
        call('t6', 'channel_list', {}),
        call('t7', 'channel_send', { destination_id: 'tg-owner', text: 'Build green; secret sk-123456789012345678901234567890' }),
        call('t8', 'propose_risky_action', {
          workspace_id: 'w1',
          operation: 'service.control',
          target: 'hub.status',
          expected_revision: 'rev-1',
          details: 'Check hub status',
        }),
      ],
      usage: { inputTokens: 10, outputTokens: 10 },
    },
    { text: 'Inspected all senses, sent channel update, and queued risky confirmation card.', toolCalls: [], usage: { inputTokens: 10, outputTokens: 10 } },
    // Turn 2: verify answer_permission STILL refuses
    {
      text: '',
      toolCalls: [
        call('t9', 'answer_permission', { workspace_id: 'w1', task_id: 't1', request_id: 'perm-1', response: 'approve' }),
      ],
      usage: { inputTokens: 5, outputTokens: 5 },
    },
    { text: 'Permission refused.', toolCalls: [], usage: { inputTokens: 5, outputTokens: 5 } },
  ])

  const supervisor = createHubSupervisor({
    identity: world.identity,
    overlay: world.overlay,
    workspaces: world.workspaces,
    backend,
    channels,
    risk: createProductionRiskHost({
      resolveWorkspaceRoot: () => dir,
      revision: () => 'rev-1',
      serviceControl: {
        hubStatus: async () => ({ state: 'running', listening: true }),
      },
    }),
    clock: world.clock,
    databasePath,
    model: fake.model,
    persona: 'Offline senses+actuators test',
    execute: async () => ({ ok: true as const, command_id: 'c', state: 'accepted' as const, result: {} }),
    isHubOwner: id => id === 'owner',
    autopilot: { checkInMs: 0 },
  })
  registerCleanup(() => supervisor.close())

  // Protocol & allow-list contracts
  for (const method of ['acp.agents', 'acp.list', 'swarm.status', 'swarm.board', 'swarm.read'] as const) {
    expect((HUB_DAEMON_METHODS as readonly string[]).includes(method)).toBe(true)
  }
  for (const method of ['supervisor.memory.list', 'supervisor.schedules.list', 'supervisor.envelopes.list', 'supervisor.envelopes.grant', 'supervisor.envelopes.revoke'] as const) {
    expect((HUB_METHODS as readonly string[]).includes(method)).toBe(true)
  }
  // Capability envelopes are NEVER model tools
  expect([...SUPERVISOR_TOOLS.keys()].some(name => name.includes('envelope'))).toBe(false)

  const ownerCtx = { context: world.identity.context('owner'), grants: world.identity.grantsFor('owner') }
  const aliceCtx = { context: world.identity.context('alice'), grants: world.identity.grantsFor('alice') }
  const thread = supervisor.threads.privateFor(world.user('owner'))

  await supervisor.handlers['supervisor.message.submit']!(ownerCtx, {
    thread_id: thread.id,
    text: 'Check runtime, swarm, diff, artifacts, accelerators, send telegram summary, and propose status check.',
    message_id: 'act-1',
  })
  await until(() => fake.requests.length === 2)

  // Verify backend received all new read RPCs
  expect(backendCalls.map(c => c.method)).toContain('runtime.status')
  expect(backendCalls.map(c => c.method)).toContain('acp.agents')
  expect(backendCalls.map(c => c.method)).toContain('swarm.status')
  expect(backendCalls.map(c => c.method)).toContain('swarm.board')
  expect(backendCalls.some(c => c.method === 'superagent.observe' && c.params.ability === 'workspace.diff')).toBe(true)
  expect(backendCalls.some(c => c.method === 'superagent.observe' && c.params.ability === 'workspace.artifacts')).toBe(true)

  // Channel list never leaks raw target, channel_send redacts secrets
  const toolMessages = fake.requests[1]!.messages.filter(m => m.role === 'tool').map(m => String(m.content)).join('\n')
  expect(toolMessages).not.toContain('chat_id_secret_999')
  expect(toolMessages).toContain('God Agent Swarm')
  expect(toolMessages).toContain('Apple M4')
  expect(toolMessages).toContain('pending_confirmation')
  expect(sentChannels).toHaveLength(1)
  expect(sentChannels[0]!.text).not.toContain('sk-123456789012345678901234567890')

  // Verify answer_permission still refuses and stops the turn
  await supervisor.handlers['supervisor.message.submit']!(ownerCtx, {
    thread_id: thread.id,
    text: 'Approve perm-1.',
    message_id: 'act-2',
  })
  await until(() => fake.requests.length === 3)
  await Bun.sleep(40)
  expect(fake.requests.length).toBe(3) // Stopped on denial before second model call

  // Owner-only Capability Envelopes RPCs
  await expect(Promise.resolve().then(() => supervisor.handlers['supervisor.envelopes.list']!(aliceCtx, {}))).rejects.toThrow('Hub owner')
  await expect(supervisor.handlers['supervisor.envelopes.grant']!(aliceCtx, { workspace_id: 'w1' })).rejects.toThrow('Hub owner')
  await expect(supervisor.handlers['supervisor.envelopes.grant']!(ownerCtx, { workspace_id: 'w1', allow_network: true })).rejects.toThrow('allow_network')
  await expect(supervisor.handlers['supervisor.envelopes.grant']!(ownerCtx, { workspace_id: 'w1', allow_push: true })).rejects.toThrow('allow_push')

  const granted = await supervisor.handlers['supervisor.envelopes.grant']!(ownerCtx, {
    workspace_id: 'w1',
    allowed_paths: ['src'],
    allowed_commands: ['bun test'],
    ttl_ms: 3_600_000,
  }) as { envelope: { id: string; allow_network: false; allow_push: false; isolated_worktree: boolean } }
  expect(granted.envelope.allow_network).toBe(false)
  expect(granted.envelope.allow_push).toBe(false)
  expect(granted.envelope.isolated_worktree).toBe(true)

  const listed = await supervisor.handlers['supervisor.envelopes.list']!(ownerCtx, { workspace_id: 'w1' }) as { envelopes: unknown[] }
  expect(listed.envelopes).toHaveLength(1)

  const revoked = await supervisor.handlers['supervisor.envelopes.revoke']!(ownerCtx, { id: granted.envelope.id }) as { revoked: boolean }
  expect(revoked.revoked).toBe(true)
})
