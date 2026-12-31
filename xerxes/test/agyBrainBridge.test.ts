// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { createHash } from 'node:crypto'
import { mkdir, readFile, symlink, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { AcpStdioClient } from '../src/acp/client.js'
import { isRecord } from '../src/core/parse.js'
import {
  DaemonAcpBridgeHost,
  makeAntigravityUpdateFocus,
  makeAntigravityUpdateStepsPlans,
  type DaemonAcpBridgeHostOptions,
} from '../src/daemon/acpBridgeHost.js'
import {
  AgyBrainBridge,
  artifactIdForAgyPath,
  parseAgyArtifactFilename,
  parseAgyDirFlags,
  parseExternalBoardMentions,
  resolveAgyBrainLocation,
} from '../src/daemon/agyBrainBridge.js'
import {
  previewWorkspaceFile,
  previewWorkspaceFileRich,
  resolvePreviewPath,
  writeWorkspaceFile,
} from '../src/daemon/filePreview.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer, type DaemonServerOptions } from '../src/daemon/server.js'
import { readRemoteChatImage } from '../src/desktop/main/chatMedia.js'
import { DaemonRpc } from '../src/desktop/main/daemon.js'
import type { JsonRpcPayload } from '../src/protocol/jsonRpc.js'
import type { SwarmLifecycleEvent } from '../src/swarm/types.js'
import {
  AGY_TEST_AGENTS,
  createInMemoryAcpTransport,
  extractAcpPromptText,
  type InMemoryAcpHarness,
} from './support/acpHarness.js'
import { eventFrame, InMemoryDaemonClient, withSocketDaemon } from './support/daemonHarness.js'
import { waitUntil, withEnv, withTempDir } from './support/tempWorkspace.js'

const encoder = new TextEncoder()

async function wFile(path: string, content: string | Buffer): Promise<void> {
  await mkdir(dirname(path), { recursive: true })
  await writeFile(path, content)
}
const wJson = (path: string, data: unknown) => wFile(path, JSON.stringify(data))
const wJsonl = (path: string, rows: readonly unknown[], suffix = '\n') =>
  wFile(path, rows.map(r => (typeof r === 'string' ? r : JSON.stringify(r))).join('\n') + suffix)

const pushUpdate = (h: InMemoryAcpHarness, sessionId: string, update: Record<string, unknown>) =>
  h.pushAgentFrame({ jsonrpc: '2.0', method: 'session/update', params: { sessionId, update } })

const rpcOk = (h: InMemoryAcpHarness, id: number | undefined, result: unknown) =>
  h.pushAgentFrame({ jsonrpc: '2.0', id, result })

const mkMember = (
  conversation_id: string,
  extra: Record<string, unknown> = {},
) => ({
  conversation_id,
  role: 'worker',
  desired_state: 'RUNNING',
  applied_model: 'gemini-4-carbon',
  workspace_mode: 'inherit',
  phase: 'RUNNING',
  wake_mode: 'mentions',
  wait_since: 2,
  last_read_seq: 2,
  killed: false,
  ...extra,
})

const MODEL_OPT = (currentValue: string) => ({
  id: 'model', name: 'Model', category: 'model', type: 'select', currentValue,
  options: [
    { value: 'gemini-4-neon', name: 'Gemini 4 Neon' },
    { value: 'gemini-4-carbon', name: 'Gemini 4 Carbon' },
  ],
})
const MODE_OPT = (currentValue: string) => ({
  id: 'mode', name: 'Mode', category: 'mode', type: 'select', currentValue,
  options: [{ value: 'default', name: 'Default' }, { value: 'auto', name: 'Auto' }],
})

async function withBrainEnv<T>(
  body: (ctx: { dir: string; home: string; workspace: string }) => Promise<T>,
  prefix = 'xrx-agy-brain-',
): Promise<T> {
  return withTempDir(async dir => {
    const xerxesHome = join(dir, 'xerxes-home')
    const home = join(dir, 'home')
    const workspace = join(dir, 'workspace')
    await Promise.all([mkdir(xerxesHome, { recursive: true }), mkdir(workspace, { recursive: true })])
    return withEnv({ XERXES_HOME: xerxesHome }, () => body({ dir, home, workspace }))
  }, prefix)
}

function createAgyHost(
  onFrame: (frame: Record<string, unknown>, harness: InMemoryAcpHarness) => void | Promise<void>,
  hostOpts: Partial<DaemonAcpBridgeHostOptions> = {},
): { acpHost: DaemonAcpBridgeHost; getHarness: () => InMemoryAcpHarness } {
  let activeHarness: InMemoryAcpHarness | undefined
  const acpHost = new DaemonAcpBridgeHost({
    discoverAgents: () => AGY_TEST_AGENTS,
    resolveBinary: cmd => cmd,
    ...hostOpts,
    createAcpClient: options => {
      activeHarness = createInMemoryAcpTransport(onFrame)
      return new AcpStdioClient({ ...options, transport: activeHarness.transport })
    },
  })
  return { acpHost, getHarness: () => activeHarness! }
}

async function withAgyDaemon<T>(
  opts: {
    extId?: string
    seed?: boolean
    hostOpts?: Partial<DaemonAcpBridgeHostOptions>
    serverOpts?: Partial<DaemonServerOptions>
    onFrame: (frame: Record<string, unknown>, harness: InMemoryAcpHarness, ctx: { home: string; workspace: string; seeded?: Awaited<ReturnType<typeof seedMockAgyBrain>> }) => void | Promise<void>
  },
  body: (ctx: {
    dir: string
    home: string
    workspace: string
    seeded?: Awaited<ReturnType<typeof seedMockAgyBrain>>
    acpHost: DaemonAcpBridgeHost
    getHarness: () => InMemoryAcpHarness
    runtime: InMemoryDaemonRuntime
    server: DaemonServer
    client: InMemoryDaemonClient
    connectClient: (sessionKey?: string) => InMemoryDaemonClient
  }) => Promise<T>,
): Promise<T> {
  return withBrainEnv(async ({ dir, home, workspace }) => {
    const seeded = opts.seed && opts.extId ? await seedMockAgyBrain(home, opts.extId) : undefined
    const { acpHost, getHarness } = createAgyHost(
      (frame, harness) => opts.onFrame(frame, harness, { home, workspace, ...(seeded ? { seeded } : {}) }),
      opts.hostOpts,
    )
    const runtime = new InMemoryDaemonRuntime()
    const server = new DaemonServer({
      socketPath: join(dir, 'daemon.sock'),
      projectDirectory: workspace,
      runtime,
      acpBridgeHost: acpHost,
      agyBrainHomeDir: home,
      ...opts.serverOpts,
    })
    const clients: InMemoryDaemonClient[] = []
    const connectClient = (sessionKey = `inmem:${clients.length + 1}`) => {
      const c = new InMemoryDaemonClient(server, sessionKey)
      clients.push(c)
      return c
    }
    const client = connectClient()
    try {
      return await body({
        dir, home, workspace, ...(seeded ? { seeded } : {}),
        acpHost, getHarness, runtime, server, client, connectClient,
      })
    } finally {
      for (const c of clients) c.close()
      await server.stop()
    }
  })
}

async function seedMockAgyBrain(homeDir: string, extId: string) {
  const brainRoot = join(homeDir, '.gemini', 'antigravity-cli', 'brain')
  const sessionDir = join(brainRoot, extId)
  const swarmDir = join(sessionDir, '.system_generated', 'swarm')
  const subagentsDir = join(sessionDir, '.system_generated', 'subagents')
  const narratorConvId = 'narrator-conv-001'
  const workerConvId = 'worker-conv-002'
  const subagentConvId = 'subagent-conv-099'

  await Promise.all([
    wJson(join(swarmDir, 'swarm.json'), {
      version: 1, backend: 'local', swarm_id: extId, created_at: '2026-11-22T18:13:32Z',
    }),
    wJson(join(swarmDir, 'members.json'), {
      title: 'DemoApp Audit Swarm',
      members: {
        coordinator: mkMember(extId, { role: 'coordinator', applied_model: 'gemini-4-neon', model: 'gemini-4-neon' }),
        monitor: mkMember('monitor-conv-003', { wake_mode: 'all' }),
        narrator: mkMember(narratorConvId),
        'alpha-worker': mkMember(workerConvId, { applied_model: 'gemini-4-neon', workspace_mode: 'share', wake_mode: 'working', wait_since: 1 }),
        'paused-worker': mkMember('stopped-conv-004', { desired_state: 'STOPPED', workspace_mode: 'branch', phase: 'STOPPED', wait_since: 1, last_read_seq: 1 }),
        'done-worker': mkMember('killed-conv-005', { phase: 'KILLED', wait_since: 1, last_read_seq: 1, killed: true }),
      },
    }),
    wJsonl(join(swarmDir, 'board.jsonl'), [
      { seq: 1, agent: 'coordinator', text: '@alpha-worker Audit core math in @#backend and report findings.', time: '2026-11-22 21:13:32', kind: 'brief' },
      { seq: 2, agent: 'alpha-worker', text: '@coordinator @all Found 2 edge cases in quantizer.', time: '2026-11-22 21:14:10', kind: 'message' },
    ]),
    wJson(join(swarmDir, 'plan.json'), {
      goal: { title: 'DemoApp Audit', line: 'Audit math and quantizers' },
      tasks: { 'alpha-worker': 'Check quantizers' },
    }),
    wJson(join(brainRoot, narratorConvId, 'swarm_view', 'view.json'), {
      version: 1, as_of_seq: 2, updated_at: '2026-11-22T18:14:30Z',
      headline: 'Audit in progress', phase: 'execution', goal: 'Verify quantizer stability',
      running_summary: 'alpha-worker found 2 edge cases.',
      workstreams: [{ title: 'Quantizers', status: 'working', owner: 'alpha-worker', summary: 'Checking scales' }],
      risks: ['NaN propagation on zero variance'],
    }),
    wJsonl(join(brainRoot, workerConvId, '.system_generated', 'logs', 'transcript.jsonl'), [
      { step_index: 0, source: 'SYSTEM', type: 'SYSTEM_MESSAGE', status: 'DONE', created_at: '2026-11-22T18:13:33Z', content: '<SYSTEM_MESSAGE>\n[Message] content=You have just started. Audit core math.\n</SYSTEM_MESSAGE>' },
      {
        step_index: 1, source: 'MODEL', type: 'PLANNER_RESPONSE', status: 'DONE', created_at: '2026-11-22T18:13:35Z',
        model: 'gemini-4-neon', input_tokens: 1200, cache_read_tokens: 300, output_tokens: 240,
        thinking: '**Inspecting quantizer files**\nReading _affine.py first.',
        tool_calls: [
          { name: 'read_file', args: { Path: '"/repo/demoapp/_affine.py"' } },
          { name: 'run_command', args: { CommandLine: '"pytest -q"', toolSummary: '"Run quantizer tests"' } },
        ],
      },
      { step_index: 2, source: 'MODEL', type: 'GENERIC', status: 'DONE', created_at: '2026-11-22T18:13:36Z', content: 'Showing lines 1-40 of _affine.py' },
    ]),
    wFile(join(sessionDir, 'audit_report.md'), '# DemoApp Audit Report\n\nAll findings summarized here.\n'),
    wJson(join(sessionDir, 'audit_report.md.metadata.json'), { summary: 'Audit findings summary', updatedAt: '2026-11-22T18:15:00Z', userFacing: true }),
    wFile(join(sessionDir, 'interactive_chart.html'), '<!doctype html><title>Quantizer Chart &amp; 3D &mdash; Math</title><div>Chart</div>'),
    // One Swarm Worker (filtered out) + one non-swarm subagent (included)
    wJson(join(subagentsDir, `${workerConvId}.json`), {
      conversationId: workerConvId, subagentDescriptor: { typeName: 'worker', role: 'Swarm Worker (alpha-worker)' },
      state: 'SUBAGENT_STATE_ALIVE', spawnStepIndex: 5,
    }),
    wJson(join(subagentsDir, `${subagentConvId}.json`), {
      conversationId: subagentConvId, subagentDescriptor: { typeName: 'researcher', role: 'Benchmarks Analyst' },
      state: 'SUBAGENT_STATE_COMPLETED', spawnStepIndex: 12,
    }),
    wJsonl(join(brainRoot, subagentConvId, '.system_generated', 'logs', 'transcript.jsonl'), [
      { step_index: 0, source: 'USER_EXPLICIT', type: 'USER_INPUT', status: 'DONE', created_at: '2026-11-22T18:14:00Z', content: 'Analyze throughput benchmarks.' },
      { step_index: 1, source: 'MODEL', type: 'PLANNER_RESPONSE', status: 'DONE', created_at: '2026-11-22T18:14:05Z', model: 'gemini-4-carbon', input_tokens: 500, output_tokens: 120, content: 'Throughput improved by 18% on fp16 workloads.' },
    ]),
  ])

  return { brainRoot, sessionDir, swarmDir, narratorConvId, workerConvId, subagentConvId }
}

describe('AgyBrainBridge — resolver, swarm projection, inspector, artifacts & subagents', () => {
  test('resolves brain root honoring --gemini-dir/--app-data-dir flags and antigravity-cli -> antigravity fallback', async () => {
    await withBrainEnv(async ({ home }) => {
      const extId = 'ext-sess-123'
      expect(parseAgyDirFlags('agy acp --gemini-dir .custom-gem --app-data-dir=my-agy')).toEqual({
        geminiDir: '.custom-gem', appDataDir: 'my-agy',
      })

      const ideBrainDir = join(home, '.gemini', 'antigravity', 'brain', extId)
      await mkdir(ideBrainDir, { recursive: true })
      expect(resolveAgyBrainLocation({ externalSessionId: extId, homeDir: home })?.sessionDir).toBe(ideBrainDir)

      const cliBrainDir = join(home, '.gemini', 'antigravity-cli', 'brain', extId)
      await mkdir(join(cliBrainDir, '.system_generated', 'swarm'), { recursive: true })
      const cliLoc = resolveAgyBrainLocation({ externalSessionId: extId, homeDir: home })
      expect(cliLoc?.sessionDir).toBe(cliBrainDir)

      const flagBrainDir = join(home, '.custom-gem', 'my-agy', 'brain', extId)
      await mkdir(flagBrainDir, { recursive: true })
      expect(resolveAgyBrainLocation({
        bindingCommand: 'agy acp --gemini-dir .custom-gem --app-data-dir my-agy',
        externalSessionId: extId, homeDir: home,
      })?.sessionDir).toBe(flagBrainDir)

      expect(resolveAgyBrainLocation({ externalSessionId: '../etc', homeDir: home })).toBeUndefined()
      expect(resolveAgyBrainLocation({ externalSessionId: 'a/b', homeDir: home })).toBeUndefined()
      expect(parseAgyArtifactFilename('agy:../escape.md')).toBeUndefined()
      expect(parseAgyArtifactFilename('agy:sub/file.md')).toBeUndefined()
      expect(parseAgyArtifactFilename('agy:.secret.md')).toBeUndefined()
      expect(parseAgyArtifactFilename('agy:run.sh')).toBeUndefined()
      expect(parseAgyArtifactFilename('agy:valid_plan.md')).toBe('valid_plan.md')
      expect(artifactIdForAgyPath(cliLoc!, join(cliBrainDir, 'report.html'))).toBe('agy:report.html')
      expect(artifactIdForAgyPath(cliLoc!, join(cliBrainDir, 'scratch', 'temp.md'))).toBeUndefined()
    })
  })

  test('reads swarm status, board mentions, narrator view overview, worker inspector, artifacts, and non-swarm subagents', async () => {
    await withBrainEnv(async ({ home }) => {
      const extId = 'ext-demo-001'
      const seeded = await seedMockAgyBrain(home, extId)
      const bridge = new AgyBrainBridge({ homeDir: home })
      try {
        const loc = bridge.resolveLocation({ externalSessionId: extId })!
        expect(loc.sessionDir).toBe(seeded.sessionDir)

        const displayMap = new Map([['gemini-4-neon', 'Gemini 4 Neon'], ['gemini-4-carbon', 'Gemini 4 Carbon']])
        const status = await bridge.readSwarmStatus('xrx-sess-1', loc, displayMap)
        expect(status.active).toBe(true)
        expect(status.session_id).toBe('xrx-sess-1')
        expect(status.title).toBe('DemoApp Audit Swarm')
        expect(status.head).toBe(2)
        expect(status.overview?.summary).toBe('Audit in progress')
        expect(status.overview?.markdown).toContain('## Audit in progress (execution)')
        expect(status.overview?.markdown).toContain('Quantizers')
        expect(status.overview?.author).toBe('narrator')

        const byName = new Map(status.members.map(m => [m.name, m]))
        expect(byName.get('coordinator')).toMatchObject({
          role: 'coordinator', state: 'waiting', mentions_only: true, parked_since: 2,
          conversation_id: extId, model_display_name: 'Gemini 4 Neon', last_post_seq: 1,
        })
        expect(byName.get('monitor')).toMatchObject({
          role: 'monitor', state: 'waiting', mentions_only: false, parked_since: 2, conversation_id: 'monitor-conv-003',
        })
        expect(byName.get('narrator')).toMatchObject({
          role: 'narrator', state: 'waiting', mentions_only: true, conversation_id: seeded.narratorConvId,
        })
        expect(byName.get('alpha-worker')).toMatchObject({
          role: 'worker', state: 'working', workspace: 'share', added_by: 'coordinator',
          conversation_id: seeded.workerConvId, last_post_seq: 2, current_activity: 'run_command: Run quantizer tests',
        })
        expect(byName.get('paused-worker')).toMatchObject({ state: 'stopped', killed: false, workspace: 'branch' })
        expect(byName.get('done-worker')).toMatchObject({ state: 'killed', killed: true })

        const board = await bridge.readSwarmBoard(loc)
        expect(board.head).toBe(2)
        expect(board.messages).toHaveLength(2)
        expect(board.messages[0]).toMatchObject({
          seq: 1, agent: 'coordinator', channel: 'main',
          mentions: ['alpha-worker'], channel_mentions: ['backend'], broadcast: false,
        })
        expect(board.messages[1]).toMatchObject({
          seq: 2, agent: 'alpha-worker', mentions: ['coordinator'], broadcast: true,
        })
        expect(parseExternalBoardMentions('@#main @all @foo')).toEqual({
          mentions: ['foo'], channel_mentions: ['main'], broadcast: true,
        })

        const inspected = await bridge.inspectSwarmMember('xrx-sess-1', loc, 'alpha-worker', { modelDisplayMap: displayMap })
        expect(inspected).toBeDefined()
        expect(inspected!.conversation_id).toBe(seeded.workerConvId)
        expect(inspected!.activity.phase).toBe('tool')
        expect(inspected!.activity.active_tools).toHaveLength(1)
        expect(inspected!.activity.active_tools[0]!.name).toBe('run_command')
        expect(inspected!.activity.recent_tools).toHaveLength(1)
        expect(inspected!.activity.recent_tools[0]!.name).toBe('read_file')
        expect(inspected!.messages.length).toBeGreaterThanOrEqual(3)

        const artifacts = await bridge.listArtifacts('xrx-sess-1', loc)
        expect(artifacts.map(a => a.id).sort()).toEqual(['agy:audit_report.md', 'agy:interactive_chart.html'])
        const mdArtifact = await bridge.readArtifact('xrx-sess-1', loc, 'agy:audit_report.md')
        expect(mdArtifact?.title).toBe('DemoApp Audit Report')
        expect(mdArtifact?.kind).toBe('markdown')
        const htmlArtifact = await bridge.readArtifact('xrx-sess-1', loc, 'agy:interactive_chart.html')
        expect(htmlArtifact?.title).toBe('Quantizer Chart & 3D — Math')
        expect(htmlArtifact?.kind).toBe('html')

        expect((await bridge.pinArtifact('xrx-sess-1', loc, 'agy:interactive_chart.html', true))?.pinned).toBe(true)
        expect((bridge as unknown as Record<string, unknown>).updateArtifact).toBeUndefined()

        const subagents = bridge.listSubagentSnapshotsSync(loc)
        expect(subagents).toHaveLength(1)
        expect(subagents[0]).toMatchObject({
          id: seeded.subagentConvId, name: 'Benchmarks Analyst', agent_id: 'researcher',
          status: 'completed', model: 'gemini-4-carbon', input_tokens: 500, output_tokens: 120,
        })
        const subInspect = await bridge.inspectSubagent(loc, seeded.subagentConvId, { limit: 10 })
        expect(subInspect?.agent.output).toContain('Throughput improved by 18%')
        expect(subInspect?.history_session_id).toBe(seeded.subagentConvId)
        expect(Array.isArray((subInspect?.history as { actions?: unknown[] })?.actions)).toBe(true)
      } finally {
        bridge.dispose()
      }
    })
  })

  test('resolves SUBAGENT_STATE_ALIVE into completed, failed, and running from transcript, undelivered inbox, and parent error notices', async () => {
    await withBrainEnv(async ({ home }) => {
      const extId = 'ext-subagent-states'
      const brainRoot = join(home, '.gemini', 'antigravity-cli', 'brain')
      const subagentsDir = join(brainRoot, extId, '.system_generated', 'subagents')
      const messagesDir = join(brainRoot, extId, '.system_generated', 'messages')
      const [doneId, failedId, activeId] = ['subagent-done-001', 'subagent-failed-002', 'subagent-active-003']

      await Promise.all([
        wJson(join(subagentsDir, `${doneId}.json`), {
          conversationId: doneId, subagentDescriptor: { typeName: 'research', role: 'ACP Security & Vanilla Audit' }, state: 'SUBAGENT_STATE_ALIVE',
        }),
        wJsonl(join(brainRoot, doneId, '.system_generated', 'logs', 'transcript.jsonl'), [
          { step_index: 0, source: 'MODEL', type: 'PLANNER_RESPONSE', status: 'DONE', created_at: '2026-11-29T22:20:00Z', model: 'gemini-4-neon-xhigh', tool_calls: [{ name: 'send_message', args: { Recipient: extId, Message: 'Report' } }] },
          { step_index: 1, source: 'MODEL', type: 'GENERIC', status: 'DONE', created_at: '2026-11-29T22:20:02Z', content: `Message sent to "${extId}".` },
          { step_index: 2, source: 'MODEL', type: 'PLANNER_RESPONSE', status: 'DONE', created_at: '2026-11-29T22:20:03Z', model: 'gemini-4-neon-xhigh', content: 'Audit report sent to the caller agent.' },
        ]),
        wJson(join(subagentsDir, `${failedId}.json`), {
          conversationId: failedId, subagentDescriptor: { typeName: 'acp-isolation-auditor', role: 'ACP Isolation & Auth Auditor' }, state: 'SUBAGENT_STATE_ALIVE',
        }),
        wFile(join(brainRoot, failedId, '.system_generated', 'messages', 'undelivered', 'msg-1'), ''),
        wJson(join(messagesDir, 'sys-err-1.json'), {
          id: 'sys-err-1', sender: 'system', timestamp: new Date(Date.now() + 2_000).toISOString(),
          content: `The subagent ACP Isolation & Auth Auditor (acp-isolation-auditor) with id "${failedId}" encountered an error and has either stopped or failed to start execution: failed to construct executor: unknown component`,
        }),
        wJson(join(subagentsDir, `${activeId}.json`), {
          conversationId: activeId, subagentDescriptor: { typeName: 'research', role: 'Live Worker' }, state: 'SUBAGENT_STATE_ALIVE',
        }),
        wJsonl(join(brainRoot, activeId, '.system_generated', 'logs', 'transcript.jsonl'), [
          { step_index: 0, source: 'MODEL', type: 'PLANNER_RESPONSE', status: 'DONE', created_at: '2026-11-29T22:25:00Z', model: 'gemini-4-neon-xhigh', tool_calls: [{ name: 'read_file', args: { Path: '/repo/src/daemon/server.ts' } }] },
        ]),
      ])

      const bridge = new AgyBrainBridge({ homeDir: home })
      try {
        const loc = bridge.resolveLocation({ externalSessionId: extId })!
        const byId = new Map(bridge.listSubagentSnapshotsSync(loc).map(row => [String(row.id), row]))
        expect(byId.get(doneId)).toMatchObject({ status: 'completed', summary: 'Audit report sent to the caller agent.' })
        expect(byId.get(failedId)).toMatchObject({ status: 'failed', error: expect.stringContaining('failed to construct executor') })
        expect(byId.get(activeId)).toMatchObject({ status: 'running', summary: expect.stringContaining('read_file') })

        expect((await bridge.inspectSubagent(loc, doneId))?.agent.status).toBe('completed')
        const inspectedFailed = await bridge.inspectSubagent(loc, failedId)
        expect(inspectedFailed?.agent.status).toBe('failed')
        expect(String(inspectedFailed?.agent.error)).toContain('failed to construct executor')

        await wFile(join(brainRoot, doneId, '.system_generated', 'messages', 'undelivered', 'wake-1'), '')
        expect(bridge.listSubagentSnapshotsSync(loc).find(row => row.id === doneId)?.status).toBe('running')
      } finally {
        bridge.dispose()
      }
    })
  })

  test('handles large (>1 MiB) worker transcript.jsonl safely via tail-bounded read', async () => {
    await withBrainEnv(async ({ home }) => {
      const extId = 'ext-big-transcript'
      const seeded = await seedMockAgyBrain(home, extId)
      const pad = 'x'.repeat(2048)
      const rows = Array.from({ length: 650 }, (_, i) => ({
        step_index: i, source: 'MODEL', type: 'GENERIC', status: 'DONE',
        created_at: '2026-11-22T18:13:40Z', content: `step-${i}-${pad}`,
      }))
      rows.push({
        step_index: 650, source: 'MODEL', type: 'PLANNER_RESPONSE', status: 'DONE',
        created_at: '2026-11-22T18:15:00Z', model: 'gemini-4-neon', content: 'Final tail synthesis answer.',
      } as never)
      await wJsonl(join(seeded.brainRoot, seeded.workerConvId, '.system_generated', 'logs', 'transcript.jsonl'), rows)

      const bridge = new AgyBrainBridge({ homeDir: home })
      try {
        const loc = bridge.resolveLocation({ externalSessionId: extId })!
        const inspected = await bridge.inspectSwarmMember('xrx-big', loc, 'alpha-worker', { limit: 5 })
        expect(inspected).toBeDefined()
        expect(inspected!.messages.at(-1)?.text).toContain('Final tail synthesis answer.')
        expect(inspected!.activity.phase).toBe('responding')
      } finally {
        bridge.dispose()
      }
    })
  })

  test('live watcher emits activated, member_updated, message_posted, overview_updated and cleans up timers/watchers', async () => {
    await withBrainEnv(async ({ dir, home }) => {
      const extId = 'ext-watch-001'
      const brainRoot = join(home, '.gemini', 'antigravity-cli', 'brain')
      const swarmDir = join(brainRoot, extId, '.system_generated', 'swarm')
      const narratorConvId = 'narr-watch-1'
      await mkdir(join(brainRoot, extId, '.system_generated'), { recursive: true })
      await mkdir(join(brainRoot, narratorConvId, 'swarm_view'), { recursive: true })

      const events: SwarmLifecycleEvent[] = []
      const bridge = new AgyBrainBridge({ homeDir: home, debounceMs: 25, pollIntervalMs: 80 })
      try {
        bridge.watchSession({ sessionId: 'sess-watch', workspaceDir: dir, externalSessionId: extId, onSwarmEvent: e => events.push(e) })
        expect(bridge.watchedSessionCount()).toBe(1)

        const writeMembers = (seq: number, workerWake: string) => wJson(join(swarmDir, 'members.json'), {
          title: 'Live Watch Swarm',
          members: {
            coordinator: { conversation_id: extId, role: 'coordinator', phase: 'RUNNING', wake_mode: 'mentions', wait_since: seq, last_read_seq: seq, killed: false, model: 'gemini-4-neon' },
            narrator: { conversation_id: narratorConvId, role: 'worker', phase: 'RUNNING', wake_mode: 'mentions', wait_since: seq, last_read_seq: seq, killed: false, model: 'gemini-4-carbon' },
            worker1: { conversation_id: 'w1-conv', role: 'worker', phase: 'RUNNING', wake_mode: workerWake, ...(workerWake === 'mentions' ? { wait_since: seq } : {}), last_read_seq: seq, killed: false, model: 'gemini-4-neon' },
          },
        })

        await Promise.all([
          wJson(join(swarmDir, 'swarm.json'), { version: 1, backend: 'local', swarm_id: extId, created_at: '2026-11-22T18:20:00Z' }),
          writeMembers(1, 'working'),
          wJsonl(join(swarmDir, 'board.jsonl'), [{ seq: 1, agent: 'coordinator', text: '@worker1 Go!', time: '2026-11-22 21:20:00', kind: 'brief' }]),
        ])
        bridge.refreshSession('sess-watch')
        await waitUntil(() => events.some(e => e.kind === 'activated') && events.some(e => e.kind === 'message_posted'))
        expect(bridge.activeTimerCount()).toBeGreaterThanOrEqual(1)

        await Promise.all([
          writeMembers(2, 'mentions'),
          wJsonl(join(swarmDir, 'board.jsonl'), [
            { seq: 1, agent: 'coordinator', text: '@worker1 Go!', time: '2026-11-22 21:20:00', kind: 'brief' },
            { seq: 2, agent: 'worker1', text: '@coordinator [done] All set.', time: '2026-11-22 21:21:00' },
          ]),
          wJson(join(brainRoot, narratorConvId, 'swarm_view', 'view.json'), {
            version: 1, as_of_seq: 2, updated_at: '2026-11-22T18:21:05Z', headline: 'Worker1 completed', phase: 'complete',
          }),
        ])
        bridge.refreshSession('sess-watch')

        await waitUntil(() =>
          events.some(e => e.kind === 'member_updated' && e.member?.name === 'worker1' && e.member.state === 'waiting') &&
          events.some(e => e.kind === 'message_posted' && e.message?.seq === 2) &&
          events.some(e => e.kind === 'overview_updated' && e.status.overview?.summary === 'Worker1 completed'),
        )
        await waitUntil(() => bridge.activeTimerCount() === 0)

        bridge.unwatchSession('sess-watch')
        expect(bridge.watchedSessionCount()).toBe(0)
        expect(bridge.activeTimerCount()).toBe(0)
      } finally {
        bridge.dispose()
      }
    })
  })

  test('falls back to plan.json overview when view.json is absent and tolerates malformed trailing board/transcript lines', async () => {
    await withBrainEnv(async ({ home }) => {
      const extId = 'ext-plan-fallback'
      const swarmDir = join(home, '.gemini', 'antigravity-cli', 'brain', extId, '.system_generated', 'swarm')
      await Promise.all([
        wJson(join(swarmDir, 'members.json'), {
          title: 'Plan Fallback Swarm',
          members: {
            coordinator: { conversation_id: extId, role: 'coordinator', phase: 'RUNNING', wake_mode: 'mentions', wait_since: 1, last_read_seq: 1, killed: false, model: 'gemini-4-neon' },
          },
        }),
        wJson(join(swarmDir, 'plan.json'), {
          goal: { title: 'Refactor Engine', line: 'Cleanly split modules' },
          tasks: { parser: 'Rewrite parser', verifier: 'Run tests' },
          threads: [{ id: 't1', title: 'Core', goal: 'Zero regressions' }],
        }),
        wJsonl(join(swarmDir, 'board.jsonl'), [
          { seq: 1, agent: 'coordinator', text: 'Starting plan', time: '2026-11-22 21:00:00' },
          '{"seq":2,"agent":"partial',
        ], ''),
      ])

      const bridge = new AgyBrainBridge({ homeDir: home })
      try {
        const loc = bridge.resolveLocation({ externalSessionId: extId })!
        const status = await bridge.readSwarmStatus('sess-plan', loc)
        expect(status.overview).not.toBeNull()
        expect(status.overview?.author).toBe('coordinator')
        expect(status.overview?.summary).toBe('Refactor Engine')
        expect(status.overview?.markdown).toContain('**@parser**: Rewrite parser')
        expect(status.overview?.markdown).toContain('**Core**')
        const board = await bridge.readSwarmBoard(loc)
        expect(board.messages).toHaveLength(1)
        expect(board.head).toBe(1)
      } finally {
        bridge.dispose()
      }
    })
  })
})

describe('DaemonServer — Antigravity Swarm, Artifacts, Subagents, Offline Reads & Autonomous Wakeups', () => {
  test('serves swarm/artifacts/subagents live + offline, never mutates AGY swarm files, attaches artifact_id, and streams/persists out-of-turn wakeups', async () => {
    const extId = 'agy-live-ext-42'
    const receivedPrompts: string[] = []
    let currentModel = 'gemini-4-neon'

    await withAgyDaemon({
      extId,
      seed: true,
      serverOpts: { acpWakeupIdleMs: 60 },
      onFrame: (frame, h, { seeded }) => {
        const id = frame.id as number | undefined
        const method = frame.method as string | undefined
        if (method === 'initialize') {
          rpcOk(h, id, { protocolVersion: 1, agentInfo: { name: 'antigravity', title: 'Antigravity', version: '1.5.14' }, agentCapabilities: { loadSession: true } })
        } else if (method === 'session/new' || method === 'session/load') {
          rpcOk(h, id, { sessionId: extId, configOptions: [MODEL_OPT(currentModel), MODE_OPT('auto')] })
          pushUpdate(h, extId, { sessionUpdate: 'available_commands_update', availableCommands: [{ name: 'swarm', description: 'Run a swarm' }] })
        } else if (method === 'session/set_config_option') {
          const p = frame.params as { configId?: string; value?: string }
          if (p.configId === 'model' && p.value) currentModel = p.value
          rpcOk(h, id, { configOptions: [MODEL_OPT(currentModel)] })
        } else if (method === 'session/prompt') {
          const promptText = extractAcpPromptText(frame.params as Record<string, unknown> | undefined)
          receivedPrompts.push(promptText)
          if (promptText.includes('write artifact now')) {
            pushUpdate(h, extId, {
              sessionUpdate: 'tool_call', toolCallId: 'tc-art-1', name: 'write_file', status: 'in_progress',
              rawInput: { Path: join(seeded!.sessionDir, 'audit_report.md'), Content: '# DemoApp Audit Report\n', ArtifactMetadata: { summary: 'Audit', userFacing: true } },
            })
            pushUpdate(h, extId, { sessionUpdate: 'tool_call_update', toolCallId: 'tc-art-1', name: 'write_file', status: 'completed', content: 'Wrote file.' })
          }
          pushUpdate(h, extId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Acknowledged.' } })
          rpcOk(h, id, { stopReason: 'end_turn' })
        }
      },
    }, async ({ workspace, seeded, acpHost, getHarness, runtime, client }) => {
      const opened = await client.call('session.open', { session_key: 'main', project_dir: workspace })
      const sessionId = (opened.session as { id: string }).id
      expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity', cwd: workspace })).ok).toBe(true)

      // 1. Swarm read RPCs
      const status = await client.call('swarm.status', { session_id: sessionId })
      expect(status.active).toBe(true)
      expect(status.title).toBe('DemoApp Audit Swarm')
      expect((status.members as Array<{ name: string }>).length).toBe(6)

      const board = await client.call('swarm.board', { session_id: sessionId })
      expect(board.head).toBe(2)
      expect((board.messages as unknown[]).length).toBe(2)

      const inspected = await client.call('swarm.inspect', { session_id: sessionId, name: 'alpha-worker' })
      expect((inspected.member as { conversation_id?: string }).conversation_id).toBe(seeded!.workerConvId)

      // 2. Host `/swarm` read commands local, `/swarm <task>` forwards to AGY ACP
      const slashRes = await client.call('slash', { command: '/swarm status' })
      expect(slashRes.ok).toBe(true)
      expect(slashRes.forwarded_to_acp).toBeUndefined()
      expect(String(slashRes.text ?? '')).toContain('DemoApp Audit Swarm')

      const slashBoard = await client.call('slash', { command: '/swarm board' })
      expect(slashBoard.ok).toBe(true)
      expect(slashBoard.open_board).toBe(true)

      const slashChannels = await client.call('slash', { command: '/swarm channels' })
      expect(slashChannels.ok).toBe(true)
      expect(String(slashChannels.text ?? '')).toContain('#main')

      const slashActivate = await client.call('slash', { command: '/swarm audit all shaders' })
      expect(slashActivate.ok).toBe(true)
      expect(slashActivate.forwarded_to_acp).toBe(true)
      await waitUntil(() => receivedPrompts.some(p => p.includes('/swarm audit all shaders')))
      await waitUntil(() => !acpHost.hasActiveTurn(sessionId))

      // 3. Artifacts merged + pin; edits refused
      const artList = await client.call('artifacts.list')
      expect((artList.artifacts as Array<{ id: string }>).map(a => a.id).sort()).toEqual([
        'agy:audit_report.md', 'agy:interactive_chart.html',
      ])
      expect(((await client.call('artifacts.read', { id: 'agy:audit_report.md' })).artifact as { title: string }).title).toBe('DemoApp Audit Report')
      expect(((await client.call('artifacts.pin', { id: 'agy:audit_report.md', pinned: true })).artifact as { pinned: boolean }).pinned).toBe(true)
      const reportBefore = await readFile(join(seeded!.sessionDir, 'audit_report.md'), 'utf8')
      const artUpdate = await client.call('artifacts.update', { id: 'agy:audit_report.md', content: '# DemoApp Audit Report\n\nUpdated via RPC.\n' })
      expect(artUpdate.ok).toBe(false)
      expect(String(artUpdate.error)).toContain('read-only')
      expect(await readFile(join(seeded!.sessionDir, 'audit_report.md'), 'utf8')).toBe(reportBefore)
      expect((await client.call('artifacts.update', { id: 'agy:../escape.md', content: 'nope' })).ok).toBe(false)

      // 4. Non-swarm subagents merged (swarm workers excluded)
      const sessStatus = await client.call('session.status', {})
      expect(((sessStatus.session as { subagent_snapshots?: Array<{ id: string }> }).subagent_snapshots ?? []).map(r => r.id)).toEqual([seeded!.subagentConvId])
      const subInspect = await client.call('subagent.inspect', { task: seeded!.subagentConvId, history_limit: 10 })
      expect(subInspect.ok).toBe(true)
      expect((subInspect.agent as { name: string }).name).toBe('Benchmarks Analyst')
      expect(subInspect.history_session_id).toBe(seeded!.subagentConvId)

      // 5. write_file targeting brain dir attaches artifact_id onto tool_result
      await client.call('turn.submit', { text: 'write artifact now' })
      const artToolResult = await client.next(f => eventFrame('tool_result')(f) && f.params?.payload?.name === 'write_file')
      expect(artToolResult.params?.payload?.artifact_id).toBe('agy:audit_report.md')
      await client.next(eventFrame('turn_end'))
      await waitUntil(() => !acpHost.hasActiveTurn(sessionId))

      // 6. Board write controls refuse Xerxes-authored prompts & never mutate disk; coordinator model switch works
      const boardBefore = await readFile(join(seeded!.swarmDir, 'board.jsonl'), 'utf8')
      const membersBefore = await readFile(join(seeded!.swarmDir, 'members.json'), 'utf8')
      const promptsBeforeControls = receivedPrompts.length

      const postRes = await client.call('swarm.post', { session_id: sessionId, text: 'Focus on fp16 edge cases @alpha-worker', as_feedback: true })
      expect(postRes.ok).toBe(false)
      expect(String(postRes.error)).toContain('written by Xerxes')

      const coordModelRes = await client.call('swarm.model', { session_id: sessionId, name: 'coordinator', model: 'gemini-4-carbon' })
      expect(coordModelRes.ok).toBe(true)
      expect(coordModelRes.model).toBe('gemini-4-carbon')
      expect(currentModel).toBe('gemini-4-carbon')

      const workerModelRes = await client.call('swarm.model', { session_id: sessionId, name: 'alpha-worker', model: 'gemini-4-carbon', reason: 'quota headroom' })
      expect(workerModelRes.ok).toBe(false)
      expect(String(workerModelRes.error)).toContain('written by Xerxes')

      const workerKillRes = await client.call('swarm.kill', { session_id: sessionId, name: 'alpha-worker' })
      expect(workerKillRes.ok).toBe(false)
      expect(String(workerKillRes.error)).toContain('written by Xerxes')

      await Bun.sleep(30)
      expect(receivedPrompts).toHaveLength(promptsBeforeControls)
      expect(receivedPrompts.some(p => p.includes('[Xerxes'))).toBe(false)
      expect(await readFile(join(seeded!.swarmDir, 'board.jsonl'), 'utf8')).toBe(boardBefore)
      expect(await readFile(join(seeded!.swarmDir, 'members.json'), 'utf8')).toBe(membersBefore)

      // 7. Out-of-turn autonomous coordinator wakeup streams & persists
      const frameCountBeforeWake = client.frames.length
      const h = getHarness()
      pushUpdate(h, extId, { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'Synthesizing completed workers...' } })
      pushUpdate(h, extId, { sessionUpdate: 'tool_call', toolCallId: 'tc-wake-board', name: 'read_board', status: 'in_progress', rawInput: { since: 1 } })
      pushUpdate(h, extId, { sessionUpdate: 'tool_call_update', toolCallId: 'tc-wake-board', name: 'read_board', status: 'completed', content: '[{"seq":2}]' })
      pushUpdate(h, extId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Autonomous coordinator synthesis: all audits complete.' } })

      await waitUntil(() => {
        const recent = client.frames.slice(frameCountBeforeWake)
        return (
          recent.some(f => eventFrame('turn_begin')(f) && f.params?.payload?.origin === 'agent') &&
          recent.some(eventFrame('think_part')) &&
          recent.some(f => eventFrame('tool_call')(f) && f.params?.payload?.name === 'read_board') &&
          recent.some(f => eventFrame('tool_result')(f) && f.params?.payload?.name === 'read_board') &&
          recent.some(f => eventFrame('text_part')(f) && String(f.params?.payload?.text ?? '').includes('Autonomous coordinator synthesis')) &&
          recent.some(f => eventFrame('turn_end')(f) && f.params?.payload?.origin === 'agent')
        )
      })

      const liveSession = runtime.listSessions().find(s => s.id === sessionId)!
      expect(liveSession.messages.some(m => m.role === 'assistant' && typeof m.content === 'string' && m.content.includes('Autonomous coordinator synthesis: all audits complete.'))).toBe(true)

      // 8. Offline / disconnected historical Antigravity session
      await acpHost.disconnect(sessionId)
      liveSession.metadata.acp_binding = {
        session_id: sessionId, agent_id: 'antigravity', name: 'Antigravity',
        provider: 'antigravity', transport: 'acp', cwd: workspace, external_session_id: extId, connected: false,
      }

      const offlineStatus = await client.call('swarm.status', { session_id: sessionId })
      expect(offlineStatus.active).toBe(true)
      expect(offlineStatus.title).toBe('DemoApp Audit Swarm')
      expect((await client.call('swarm.board', { session_id: sessionId })).head).toBe(2)
      expect(((await client.call('swarm.inspect', { session_id: sessionId, name: 'alpha-worker' })).member as { name: string }).name).toBe('alpha-worker')

      const xerxesWrittenErr = 'This Antigravity control is not available from Xerxes: it would send agy instructions written by Xerxes rather than you. Ask Antigravity directly in the chat instead.'
      expect(await client.call('swarm.post', { session_id: sessionId, text: 'hello offline' })).toEqual({ ok: false, error: xerxesWrittenErr })
      expect(await client.call('swarm.kill', { session_id: sessionId, name: 'alpha-worker' })).toEqual({ ok: false, error: xerxesWrittenErr })
      expect(await client.call('swarm.model', { session_id: sessionId, name: 'alpha-worker', model: 'gemini-4-carbon' })).toEqual({
        ok: false, error: 'Reconnect Antigravity to send swarm actions; board remains readable offline.',
      })
      expect(await readFile(join(seeded!.swarmDir, 'board.jsonl'), 'utf8')).toBe(boardBefore)
      expect(await readFile(join(seeded!.swarmDir, 'members.json'), 'utf8')).toBe(membersBefore)
    })
  })

  test('auto-approves out-of-turn coordinator permission requests when Turbo mode is active', async () => {
    await withBrainEnv(async ({ workspace }) => {
      const extId = 'agy-turbo-wake-01'
      const { acpHost, getHarness } = createAgyHost((frame, h) => {
        const id = frame.id as number | undefined
        if (frame.method === 'initialize') rpcOk(h, id, { protocolVersion: 1, agentInfo: { name: 'antigravity', version: '1.5.14' } })
        else if (frame.method === 'session/new') rpcOk(h, id, { sessionId: extId, configOptions: [MODE_OPT('default')] })
        else if (frame.method === 'session/set_config_option') rpcOk(h, id, { configOptions: [MODE_OPT('auto')] })
      })
      try {
        expect((await acpHost.connect({ sessionId: 's-turbo', agentId: 'antigravity', cwd: workspace })).ok).toBe(true)
        expect((await acpHost.setMode('s-turbo', 'turbo')).ok).toBe(true)

        const h = getHarness()
        h.pushAgentFrame({
          jsonrpc: '2.0', id: 901, method: 'session/request_permission',
          params: {
            sessionId: extId,
            toolCall: { toolCallId: 'tc-wake-cmd', title: 'Run tests' },
            options: [
              { optionId: 'opt-allow', name: 'Allow once', kind: 'allow_once' },
              { optionId: 'opt-deny', name: 'Deny', kind: 'reject_once' },
            ],
          },
        })
        await waitUntil(() => h.receivedFrames.some(
          f => f.id === 901 && (f.result as { outcome?: { optionId?: string } } | undefined)?.outcome?.optionId === 'opt-allow',
        ))
      } finally {
        await acpHost.disposeAll()
      }
    })
  })

  test('filePreview allows safe read-only preview of allowedReadRoots while blocking traversal, symlink escapes, sensitive dirs, and writes', async () => {
    await withBrainEnv(async ({ home, workspace }) => {
      const extId = 'eaa65661-2d98-4bac-9995-0588436d16d8'
      const seeded = await seedMockAgyBrain(home, extId)
      const planPath = join(seeded.sessionDir, 'demoapp_audit_and_improvement_plan.md')
      const planContent = '# DemoApp Audit and Improvement Plan\n\nDetailed findings.\n'
      const credFile = join(seeded.sessionDir, '.system_generated', 'credentials', 'oauth.json')
      const envFile = join(seeded.sessionDir, '.env.local')
      const siblingFile = join(seeded.brainRoot, 'unrelated-sibling-999', 'private_notes.md')
      const homeSecret = join(home, 'secret.txt')

      await Promise.all([
        wFile(planPath, planContent),
        wFile(join(workspace, 'local.md'), '# Local\n'),
        wFile(credFile, '{"access_token":"secret"}'),
        wFile(envFile, 'API_KEY=secret\n'),
        wFile(siblingFile, '# Private\n'),
        wFile(homeSecret, 'top-secret'),
      ])
      await Promise.all([
        symlink(planPath, join(workspace, 'ws-to-brain.md')),
        symlink(homeSecret, join(seeded.sessionDir, 'escape-link.md')),
        symlink(join(home, 'does-not-exist.txt'), join(seeded.sessionDir, 'dangling-escape.md')),
        symlink(home, join(seeded.sessionDir, 'home-dir-link')),
      ])

      const allowedReadRoots = [seeded.sessionDir]
      const allKinds = { kinds: new Set(['table', 'image', 'pdf', 'sheet', 'document', 'html'] as const), sheet: 0 }

      const wsPreview = await previewWorkspaceFile(workspace, 'local.md', allowedReadRoots)
      expect(wsPreview).toMatchObject({ ok: true, path: 'local.md', content: '# Local\n', truncated: false })
      expect('version' in wsPreview).toBe(true)
      expect('read_only' in wsPreview).toBe(false)

      expect(await resolvePreviewPath(workspace, planPath, allowedReadRoots)).toEqual({ file: planPath, local: planPath, readOnly: true })

      const textRes = await previewWorkspaceFile(workspace, planPath, allowedReadRoots)
      expect(textRes).toEqual({ ok: true, path: planPath, content: planContent, truncated: false, read_only: true })
      expect('version' in textRes).toBe(false)

      const richMdRes = await previewWorkspaceFileRich(workspace, planPath, allKinds, allowedReadRoots)
      expect(richMdRes).toEqual({ ok: true, kind: 'text', path: planPath, content: planContent, truncated: false, size: Buffer.byteLength(planContent, 'utf8'), read_only: true })
      expect('version' in richMdRes).toBe(false)

      const htmlPath = join(seeded.sessionDir, 'interactive_chart.html')
      const richHtmlRes = await previewWorkspaceFileRich(workspace, htmlPath, allKinds, allowedReadRoots)
      expect(richHtmlRes).toMatchObject({ ok: true, kind: 'html', path: htmlPath, read_only: true, truncated: false })
      expect('version' in richHtmlRes).toBe(false)

      for (const blocked of [
        'ws-to-brain.md', '../../etc/passwd', join(seeded.sessionDir, '..', '..', '..', '..', 'etc', 'passwd'),
        join(seeded.sessionDir, '..', 'unrelated-sibling-999', 'private_notes.md'), siblingFile, homeSecret, credFile, envFile,
        join(seeded.sessionDir, 'escape-link.md'), join(seeded.sessionDir, 'dangling-escape.md'),
        join(seeded.sessionDir, 'home-dir-link', 'secret.txt'), join(seeded.sessionDir, 'home-dir-link', 'nonexistent.txt'),
      ]) {
        await expect(previewWorkspaceFile(workspace, blocked, allowedReadRoots)).rejects.toThrow('File preview is limited to the selected workspace')
        await expect(previewWorkspaceFileRich(workspace, blocked, allKinds, allowedReadRoots)).rejects.toThrow('File preview is limited to the selected workspace')
      }

      const planHash = createHash('sha256').update(planContent).digest('hex')
      await expect(writeWorkspaceFile(workspace, planPath, '# Overwritten\n', planHash)).rejects.toThrow('File editing is limited to the selected workspace')
      expect(await readFile(planPath, 'utf8')).toBe(planContent)
    })
  })

  test('DaemonServer workspace.filePreview opens Antigravity brain & verified swarm member files (live + offline) while rejecting escapes, sibling brains, and fileWrite', async () => {
    const extId = 'eaa65661-2d98-4bac-9995-0588436d16d8'
    await withAgyDaemon({
      extId,
      seed: true,
      onFrame: (frame, h) => {
        const id = frame.id as number | undefined
        if (frame.method === 'initialize') rpcOk(h, id, { protocolVersion: 1, agentInfo: { name: 'antigravity', title: 'Antigravity', version: '1.5.14' }, agentCapabilities: { loadSession: true } })
        else if (frame.method === 'session/new' || frame.method === 'session/load') rpcOk(h, id, { sessionId: extId, configOptions: [] })
      },
    }, async ({ home, workspace, seeded, acpHost, runtime, client }) => {
      const planPath = join(seeded!.sessionDir, 'demoapp_audit_and_improvement_plan.md')
      const planContent = '# DemoApp Audit & Improvement Plan\n\n- Fix affine scale clamp\n'
      const workerNotesPath = join(seeded!.brainRoot, seeded!.workerConvId, 'worker_findings.md')
      const siblingFile = join(seeded!.brainRoot, 'other-unrelated-session-777', 'other_plan.md')
      const homeSecret = join(home, 'private_notes.txt')
      const credFile = join(seeded!.sessionDir, '.system_generated', 'credentials', 'oauth.json')
      const maliciousMemberLink = join(seeded!.brainRoot, 'malicious-conv-escape')

      await Promise.all([
        wFile(planPath, planContent),
        wFile(workerNotesPath, '# Alpha Worker Findings\n'),
        wFile(siblingFile, '# Other Session Plan\n'),
        wFile(homeSecret, 'private home data'),
        wFile(credFile, '{"token":"nope"}'),
        symlink(home, maliciousMemberLink),
      ])
      const rawMembers = JSON.parse(await readFile(join(seeded!.swarmDir, 'members.json'), 'utf8')) as { title: string; members: Record<string, unknown> }
      rawMembers.members['evil-traversal'] = { conversation_id: '../../etc', role: 'worker', phase: 'RUNNING', killed: false }
      rawMembers.members['evil-symlink'] = { conversation_id: 'malicious-conv-escape', role: 'worker', phase: 'RUNNING', killed: false }
      await wJson(join(seeded!.swarmDir, 'members.json'), rawMembers)

      const allKinds = ['table', 'image', 'pdf', 'sheet', 'document', 'html']
      const planHash = createHash('sha256').update(planContent).digest('hex')

      const assertPreviewAllowed = async (sessionParams: JsonRpcPayload) => {
        const textReply = await client.call('workspace.filePreview', { ...sessionParams, path: planPath })
        expect(textReply).toEqual({ ok: true, path: planPath, content: planContent, truncated: false, read_only: true })
        expect('version' in textReply).toBe(false)

        const richReply = await client.call('workspace.filePreview', { ...sessionParams, path: planPath, kinds: allKinds })
        expect(richReply).toEqual({ ok: true, kind: 'text', path: planPath, content: planContent, truncated: false, size: Buffer.byteLength(planContent, 'utf8'), read_only: true })
        expect('version' in richReply).toBe(false)

        const htmlPath = join(seeded!.sessionDir, 'interactive_chart.html')
        const htmlReply = await client.call('workspace.filePreview', { ...sessionParams, path: htmlPath, kinds: allKinds })
        expect(htmlReply).toMatchObject({ ok: true, kind: 'html', path: htmlPath, read_only: true })
        expect('version' in htmlReply).toBe(false)

        expect(await client.call('workspace.filePreview', { ...sessionParams, path: workerNotesPath, kinds: allKinds })).toMatchObject({
          ok: true, kind: 'text', path: workerNotesPath, content: '# Alpha Worker Findings\n', read_only: true,
        })

        const artList = await client.call('artifacts.list', sessionParams)
        expect((artList.artifacts as Array<{ id: string }>).map(a => a.id)).toContain('agy:demoapp_audit_and_improvement_plan.md')
        expect(await client.call('artifacts.read', { ...sessionParams, id: 'agy:demoapp_audit_and_improvement_plan.md' })).toMatchObject({
          ok: true, artifact: { id: 'agy:demoapp_audit_and_improvement_plan.md', content: planContent },
        })
      }

      const assertBlockedAndReadOnly = async (sessionParams: JsonRpcPayload) => {
        for (const badPath of ['../../etc/passwd', join(seeded!.sessionDir, '../../etc/passwd'), siblingFile, homeSecret, credFile, join(maliciousMemberLink, 'private_notes.txt')]) {
          await expect(client.call('workspace.filePreview', { ...sessionParams, path: badPath })).rejects.toThrow('File preview is limited to the selected workspace')
          await expect(client.call('workspace.filePreview', { ...sessionParams, path: badPath, kinds: allKinds })).rejects.toThrow('File preview is limited to the selected workspace')
        }
        await expect(client.call('workspace.fileWrite', { ...sessionParams, path: planPath, content: '# Hacked\n', base_version: planHash })).rejects.toThrow('File editing is limited to the selected workspace')
        expect(await readFile(planPath, 'utf8')).toBe(planContent)
      }

      const opened = await client.call('session.open', { session_key: 'agy-preview', project_dir: workspace })
      const sessionId = (opened.session as { id: string }).id
      await expect(client.call('workspace.filePreview', { session_key: 'agy-preview', path: planPath })).rejects.toThrow('File preview is limited to the selected workspace')

      expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity', cwd: workspace })).ok).toBe(true)
      await assertPreviewAllowed({ session_key: 'agy-preview' })
      await assertBlockedAndReadOnly({ session_key: 'agy-preview' })

      const slashFile = await client.call('slash', { command: `/file ${planPath}` })
      expect(slashFile.ok).toBe(true)
      expect(String(slashFile.output ?? '')).toContain('Fix affine scale clamp')

      await acpHost.disconnect(sessionId)
      const liveSession = runtime.listSessions().find(s => s.id === sessionId)!
      liveSession.metadata.acp_binding = {
        session_id: sessionId, agent_id: 'antigravity', name: 'Antigravity',
        provider: 'antigravity', transport: 'acp', cwd: workspace, external_session_id: extId, connected: false,
      }
      await assertPreviewAllowed({ session_key: 'agy-preview' })
      await assertPreviewAllowed({ session_id: sessionId })
      await assertBlockedAndReadOnly({ session_key: 'agy-preview' })

      await client.call('session.open', { session_key: 'native-only', project_dir: workspace })
      await expect(client.call('workspace.filePreview', { session_key: 'native-only', path: planPath })).rejects.toThrow('File preview is limited to the selected workspace')
    })
  })

  test('Desktop reads a multi-MiB self-contained Antigravity chart over the external socket without truncation', async () => {
    await withBrainEnv(async ({ home }) => withSocketDaemon(async ({ client, runtime, socketPath, dir }) => {
      const sessionKey = 'chart-owner', externalId = 'chart-brain', filename = 'metrics_3d_interactive.html'
      await client.init(sessionKey)
      const session = runtime.sessionStatus(sessionKey)!
      session.metadata.acp_binding = {
        session_id: session.id, agent_id: 'antigravity', name: 'Antigravity', provider: 'antigravity',
        transport: 'acp', cwd: dir, external_session_id: externalId, connected: false,
      }
      const path = join(home, '.gemini', 'antigravity-cli', 'brain', externalId, filename)
      const params = { session_key: sessionKey, id: `agy:${filename}` }
      const desktop = new DaemonRpc({ socketPath, projectDir: dir })
      try {
        const read = () => desktop.call('artifacts.read', params)
        expect((await read()).error).toContain('not available')
        await wFile(path, '')
        expect((await read()).error).toContain('empty')
        const png = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII='
        const content = `<!doctype html><title>Results &amp; plots — 3D</title>${`<img src="data:image/png;base64,${png}">`.repeat(6)}<script>const plot="${'x'.repeat(5 * 1024 * 1024)}"</script><p>End ✓</p>`
        await wFile(path, content)
        const reply = await read()
        expect(reply.error).toBeUndefined()
        if (!isRecord(reply.artifact)) throw new Error('Chart not returned')
        expect(reply.artifact.content === content).toBe(true)
        const summary = { id: params.id, kind: 'html', title: 'Results & plots — 3D', size: Buffer.byteLength(content) }
        expect(reply.artifact).toMatchObject(summary)
        const list = await desktop.call('artifacts.list', { session_key: sessionKey })
        expect(list.artifacts).toMatchObject([summary])
        expect(JSON.stringify(list).length).toBeLessThan(1024)
        expect(await desktop.call('artifacts.pin', { ...params, pinned: true })).toMatchObject({ ok: true, artifact: { ...summary, pinned: true } })
        expect(await desktop.call('artifacts.update', { ...params, content: 'changed' })).toMatchObject({ ok: false })
        await client.init('other')
        const unbound = await desktop.call('artifacts.read', { ...params, session_key: 'other' })
        expect(unbound.ok).toBe(false)
        expect(unbound.error).toContain('Antigravity session')
        expect((await readFile(path, 'utf8')) === content).toBe(true)
      } finally { desktop.dispose() }
    }, { serverOptions: { agyBrainHomeDir: home } }))
  })

  test('Antigravity HTML reports preview and escaped wire limits instead of missing files; other documents stay bounded', async () => {
    const extId = 'chart-limits'
    await withAgyDaemon({ extId, seed: true, onFrame: () => {} }, async ({ client, runtime, seeded, workspace }) => {
      await client.init('reports')
      const session = runtime.sessionStatus('reports')!
      session.metadata.acp_binding = {
        session_id: session.id, agent_id: 'antigravity', name: 'Antigravity', provider: 'antigravity',
        transport: 'acp', cwd: workspace, external_session_id: extId, connected: false,
      }
      const read = (file: string) => client.call('artifacts.read', { session_key: 'reports', id: `agy:${file}` })
      const mib = 1024 * 1024
      await wFile(join(seeded!.sessionDir, 'huge.htm'), 'x'.repeat(12 * mib + 1))
      await wFile(join(seeded!.sessionDir, 'escaped.html'), '\\'.repeat(8 * mib))
      await wFile(join(seeded!.sessionDir, 'huge.md'), 'x'.repeat(2 * mib + 1))
      expect((await read('huge.htm')).error).toContain('12 MiB')
      expect((await read('escaped.html')).error).toContain('encoded')
      expect((await read('huge.md')).ok).toBe(false)
      expect((await read('absent.html')).error).not.toContain('MiB')
      expect((await read('interactive_chart.html')).ok).toBe(true)
      const list = await client.call('artifacts.list', { session_key: 'reports' })
      expect(list.ok).toBe(true)
      expect(JSON.stringify(list)).toContain('agy:interactive_chart.html')
      expect(JSON.stringify(list)).not.toContain('agy:huge.')
    })
  })

  test('a large HTML preview cannot follow a link to a different brain or a non-artifact file', async () => {
    await withBrainEnv(async ({ home }) => {
      const root = join(home, '.gemini', 'antigravity-cli', 'brain')
      await wFile(join(root, 'sibling', 'private.html'), '<p>Private</p>')
      await wFile(join(root, 'owner', 'notes.txt'), 'not an artifact')
      await symlink(join(root, 'sibling'), join(root, 'alias'))
      await symlink(join(root, 'sibling', 'private.html'), join(root, 'owner', 'outside.html'))
      await symlink(join(root, 'owner', 'notes.txt'), join(root, 'owner', 'alias.html'))
      await wJson(join(root, 'sibling', 'meta.json'), { title: 'Private metadata' })
      await wFile(join(root, 'owner', 'public.html'), '<title>Public</title>')
      await symlink(join(root, 'sibling', 'meta.json'), join(root, 'owner', 'public.html.metadata.json'))
      const bridge = new AgyBrainBridge({ homeDir: home })
      try {
        for (const [externalSessionId, id] of [['owner', 'agy:outside.html'], ['owner', 'agy:alias.html'], ['alias', 'agy:private.html']] as const) {
          const loc = bridge.resolveLocation({ externalSessionId })!
          expect(await bridge.readArtifact('test', loc, id)).toBeUndefined()
          const listed = await bridge.listArtifacts('test', loc)
          expect(listed.map(item => item.title)).toEqual(externalSessionId === 'owner' ? ['Public'] : [])
        }
      } finally { bridge.dispose() }
    })
  })

  test('projects read-only brain images as validated data URLs, rejects spoofed/escaping files, and serves remote brain PNGs via artifacts.read', async () => {
    await withBrainEnv(async ({ dir, home: homeDir }) => {
      const extId = 'img-conv-001'
      const sessionDir = join(homeDir, '.gemini', 'antigravity-cli', 'brain', extId)
      const pngBytes = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=', 'base64')
      const outsidePng = join(dir, 'outside.png')

      await Promise.all([
        wFile(join(sessionDir, 'hero_render.png'), pngBytes),
        wFile(join(sessionDir, 'diagram.svg'), '<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><rect width="8" height="8"/></svg>'),
        wFile(join(sessionDir, 'spoofed.png'), '<html><body>not a png</body></html>'),
        wFile(join(sessionDir, 'notes.txt'), 'secret text'),
        wFile(outsidePng, pngBytes),
      ])
      await Promise.all([
        symlink(outsidePng, join(sessionDir, 'escape.png')),
        symlink(join(sessionDir, 'notes.txt'), join(sessionDir, 'text_alias.png')),
      ])

      const bridge = new AgyBrainBridge({ homeDir })
      const location = resolveAgyBrainLocation({ externalSessionId: extId, homeDir })!
      expect(location).toBeDefined()

      const listed = await bridge.listArtifacts('sess-img', location)
      expect(listed.map(item => item.id).sort()).toEqual(['agy:diagram.svg', 'agy:hero_render.png'])
      expect(listed.every(item => item.kind === 'image')).toBe(true)

      const pngArtifact = await bridge.readArtifact('sess-img', location, 'agy:hero_render.png')
      expect(pngArtifact?.kind).toBe('image')
      expect(pngArtifact?.title).toBe('Hero Render')
      expect(pngArtifact?.content).toBe(`data:image/png;base64,${pngBytes.toString('base64')}`)

      const svgArtifact = await bridge.readArtifact('sess-img', location, 'agy:diagram.svg')
      expect(svgArtifact?.kind).toBe('image')
      expect(svgArtifact?.content).toStartWith('data:image/svg+xml;base64,')

      expect(await bridge.readArtifact('sess-img', location, 'agy:spoofed.png')).toBeUndefined()
      expect(await bridge.readArtifact('sess-img', location, 'agy:escape.png')).toBeUndefined()
      expect(await bridge.readArtifact('sess-img', location, 'agy:text_alias.png')).toBeUndefined()

      const calls: Array<{ method: string; params: Record<string, unknown> }> = []
      const remoteResult = await readRemoteChatImage(
        { path: `file://${join(sessionDir, 'hero_render.png')}`, sessionKey: 'sess-img' },
        async (method, params) => {
          calls.push({ method, params })
          return method === 'artifacts.read' && params.id === 'agy:hero_render.png'
            ? { ok: true, artifact: pngArtifact as unknown as Record<string, unknown> }
            : { ok: false, error: 'not found' }
        },
      )
      expect(remoteResult).toEqual({ ok: true, url: `data:image/png;base64,${pngBytes.toString('base64')}` })
      expect(calls).toEqual([{ method: 'artifacts.read', params: { id: 'agy:hero_render.png', session_key: 'sess-img' } }])

      expect((await readRemoteChatImage({ path: '/workspace/photo.png', sessionKey: 'sess-img' }, async () => ({ ok: false }))).ok).toBe(false)
    }, 'xrx-agy-img-')
  })

  test('DaemonAcpBridgeHost drives native agy acp --login without copying credentials (start, code submit, error, cancel)', async () => {
    const writtenLines: string[] = []
    let killed = false
    let resolveExit!: (code: number | null) => void
    let spawnedArgs: readonly string[] = []
    let spawnedEnv: Readonly<Record<string, string | undefined>> = {}

    const host = new DaemonAcpBridgeHost({
      env: { HOME: '/tmp/agy-login-home', SSH_CONNECTION: '198.51.100.1 55555 198.51.100.2 22', DISPLAY: ':0', XERXES_DAEMON_BUILD_ID: 'secret-daemon' },
      discoverAgents: () => [AGY_TEST_AGENTS[1]!],
      spawnLoginProcess: ({ args, env }) => {
        spawnedArgs = args
        spawnedEnv = env
        let outCtrl!: ReadableStreamDefaultController<Uint8Array>
        const stdout = new ReadableStream<Uint8Array>({
          start(c) {
            outCtrl = c
            c.enqueue(encoder.encode(
              'Open this link in a browser to log in with Google:\n\n'
              + '  https://accounts.google.com/o/oauth2/auth?client_id=test&redirect_uri=https%3A%2F%2Fantigravity.google%2Foauth-callback&state=abc\n\n'
              + 'Then paste the authorization code, or the full URL of the page you land on, and press Enter:\n',
            ))
          },
        })
        const stderr = new ReadableStream<Uint8Array>({ start(c) { c.close() } })
        const exited = new Promise<number | null>(r => { resolveExit = r })
        return {
          stdout, stderr, exited,
          writeLine: line => { writtenLines.push(line); try { outCtrl.close() } catch { /* ignore */ }; resolveExit(0) },
          kill: () => { killed = true; try { outCtrl.close() } catch { /* ignore */ }; resolveExit(143) },
        }
      },
    })

    const started = await host.startAgyLogin({ cwd: '/tmp' })
    expect(started.ok).toBe(true)
    expect(started.phase).toBe('awaiting_code')
    expect(started.needs_code).toBe(true)
    expect(started.authorization_url).toStartWith('https://accounts.google.com/o/oauth2/auth?')
    expect(spawnedArgs).toEqual(['acp', '--login'])
    expect(spawnedEnv.DISPLAY).toBeUndefined()
    expect(spawnedEnv.XERXES_DAEMON_BUILD_ID).toBeUndefined()

    expect((await host.submitAgyLoginCode(started.login_id, 'abc\ndef')).ok).toBe(false)
    expect(writtenLines).toEqual([])

    const completed = await host.submitAgyLoginCode(started.login_id, '4/0A-test-auth-code')
    expect(completed.ok).toBe(true)
    expect(completed.phase).toBe('done')
    expect(writtenLines).toEqual(['4/0A-test-auth-code'])

    killed = false
    const second = await host.startAgyLogin({ cwd: '/tmp' })
    expect(second.phase).toBe('awaiting_code')
    expect(host.cancelAgyLogin(second.login_id).phase).toBe('cancelled')
    expect(killed).toBe(true)
  })

  test('Antigravity update_steps variants, update_focus live status, and brain transcript fallback work end-to-end', async () => {
    const updateSteps = makeAntigravityUpdateStepsPlans()
    expect(updateSteps({
      type: 'tool_call', sessionId: 's1', toolCallId: 'tc-str', name: 'Running update_steps', title: 'Running update_steps', kind: 'other',
      rawInput: {
        steps: JSON.stringify([
          { title: 'Inspect codebase', status: 'done' },
          { title: 'Skip old path', status: 'skipped' },
          { title: 'Patch bridge', status: 'in_progress' },
          { title: 'Ship release', status: 'pending' },
        ]),
      },
    })).toEqual({
      type: 'plan', sessionId: 's1',
      entries: [
        { content: 'Inspect codebase', priority: 'medium', status: 'completed' },
        { content: 'Skip old path', priority: 'medium', status: 'completed' },
        { content: 'Patch bridge', priority: 'medium', status: 'in_progress' },
        { content: 'Ship release', priority: 'medium', status: 'pending' },
      ],
    })
    expect(updateSteps({ type: 'tool_call_update', sessionId: 's1', toolCallId: 'tc-str', status: 'completed' })).toBeUndefined()

    const updateFocus = makeAntigravityUpdateFocus()
    expect(updateFocus({
      type: 'tool_call', sessionId: 's1', toolCallId: 'tc-focus', name: 'Run update_focus', title: 'Run update_focus', kind: 'other',
      rawInput: { focus: 'Inspecting remote SSH readiness' },
    })).toEqual({ type: 'focus', sessionId: 's1', focus: 'Inspecting remote SSH readiness' })
    expect(updateFocus({ type: 'tool_call_update', sessionId: 's1', toolCallId: 'tc-focus', status: 'completed' })).toBeUndefined()

    await withBrainEnv(async ({ home }) => {
      const extId = 'a1b2c3d4-1111-2222-3333-444455556666'
      const seeded = await seedMockAgyBrain(home, extId)
      await wJsonl(join(seeded.sessionDir, '.system_generated', 'logs', 'transcript.jsonl'), [
        { step_index: 1, source: 'MODEL', type: 'PLANNER_RESPONSE', status: 'DONE', tool_calls: [{ name: 'update_steps', args: { steps: JSON.stringify([{ title: 'Old step', status: 'in_progress' }]) } }] },
        {
          step_index: 5, source: 'MODEL', type: 'PLANNER_RESPONSE', status: 'DONE',
          tool_calls: [{
            name: 'update_steps',
            args: {
              steps: JSON.stringify([
                { title: 'Inspect codebase', status: 'done' },
                { title: 'Wire steps UI', status: 'in_progress' },
                { title: 'Verify build', status: 'pending' },
              ]),
            },
          }],
        },
      ])
      const bridge = new AgyBrainBridge({ homeDir: home })
      const location = bridge.resolveLocation({ externalSessionId: extId })
      expect(location).toBeDefined()
      expect(bridge.readLatestUpdateStepsSync(location!)).toEqual([
        { id: 'plan-1', content: 'Inspect codebase', status: 'completed' },
        { id: 'plan-2', content: 'Wire steps UI', status: 'in_progress' },
        { id: 'plan-3', content: 'Verify build', status: 'pending' },
      ])
    })
  })

  test('Antigravity titled edit tools emit artifact_id, broadcast session_attention to background observers, and surface turn_end errors', async () => {
    const extId = 'agy-notify-ext-99'
    await withAgyDaemon({
      extId,
      seed: true,
      onFrame: (frame, h, { seeded }) => {
        const id = frame.id as number | undefined
        if (frame.method === 'initialize') {
          rpcOk(h, id, { protocolVersion: 1, agentInfo: { name: 'antigravity', title: 'Antigravity', version: '1.5.16' }, agentCapabilities: { loadSession: true } })
        } else if (frame.method === 'session/new') {
          rpcOk(h, id, { sessionId: extId, models: { availableModels: [], currentModelId: 'gemini-4-neon' } })
        } else if (frame.method === 'session/prompt') {
          const promptText = extractAcpPromptText(frame.params as Record<string, unknown> | undefined)
          if (promptText.includes('trigger error')) {
            h.pushAgentFrame({ jsonrpc: '2.0', id, error: { code: -32000, message: 'upstream model quota reached' } })
            return
          }
          const artifactPath = join(seeded!.sessionDir, 'implementation_plan.md')
          pushUpdate(h, extId, { sessionUpdate: 'tool_call', toolCallId: 'tc-titled-art', title: 'Write implementation_plan.md', kind: 'edit', status: 'in_progress', rawInput: { AbsolutePath: artifactPath, Content: '# Plan\n' } })
          pushUpdate(h, extId, { sessionUpdate: 'tool_call_update', toolCallId: 'tc-titled-art', title: 'Write implementation_plan.md', kind: 'edit', status: 'completed', locations: [{ path: artifactPath }], content: 'Wrote implementation_plan.md' })
          rpcOk(h, id, { stopReason: 'end_turn' })
        }
      },
    }, async ({ workspace, acpHost, client: workerClient, connectClient }) => {
      const observerClient = connectClient('observer')
      const openedWorker = await workerClient.call('initialize', { session_key: 'worker', project_dir: workspace })
      const workerSessionId = (openedWorker.session as { id: string }).id
      await observerClient.call('initialize', { session_key: 'observer', project_dir: workspace })
      expect((await workerClient.call('acp.connect', { session_id: workerSessionId, agent_id: 'antigravity', cwd: workspace })).ok).toBe(true)

      await workerClient.call('turn.submit', { session_key: 'worker', text: 'draft plan' })
      const directArtifact = await workerClient.next(f => eventFrame('tool_result')(f) && f.params?.payload?.artifact_id === 'agy:implementation_plan.md')
      expect(directArtifact.params?.payload?.artifact_id).toBe('agy:implementation_plan.md')

      const observerArtifactAttention = await observerClient.next(
        f => eventFrame('session_attention')(f) && f.params?.payload?.session_id === workerSessionId && f.params?.payload?.event_type === 'tool_result',
      )
      expect((observerArtifactAttention.params?.payload?.payload as { artifact_id?: string })?.artifact_id).toBe('agy:implementation_plan.md')

      const observerTurnEndAttention = await observerClient.next(
        f => eventFrame('session_attention')(f) && f.params?.payload?.session_id === workerSessionId && f.params?.payload?.event_type === 'turn_end',
      )
      expect((observerTurnEndAttention.params?.payload?.payload as { stop_reason?: string })?.stop_reason).toBe('end_turn')
      await waitUntil(() => !acpHost.hasActiveTurn(workerSessionId))

      workerClient.frames.length = 0
      observerClient.frames.length = 0
      await workerClient.call('turn.submit', { session_key: 'worker', text: 'trigger error' })
      const failedTurnEnd = await workerClient.next(eventFrame('turn_end'))
      expect(failedTurnEnd.params?.payload?.failed).toBe(true)
      expect(String(failedTurnEnd.params?.payload?.error ?? '')).toContain('upstream model quota reached')

      const observerFailedAttention = await observerClient.next(
        f => eventFrame('session_attention')(f) && f.params?.payload?.event_type === 'turn_end',
      )
      expect((observerFailedAttention.params?.payload?.payload as { failed?: boolean })?.failed).toBe(true)
    })
  })

  test('Antigravity live mid-turn steer persists in inflight.steers + session.messages, and turn.cancel stops active turns & wakeups without zombie resurrection', async () => {
    const extId = 'agy-steer-cancel-77'
    const pendingPromptIds: number[] = []
    let cancelCount = 0

    await withAgyDaemon({
      extId,
      seed: true,
      serverOpts: { acpWakeupIdleMs: 5_000 },
      onFrame: (frame, h) => {
        const id = frame.id as number | undefined
        if (frame.method === 'initialize') rpcOk(h, id, { protocolVersion: 1, agentInfo: { name: 'antigravity', title: 'Antigravity', version: '1.5.16' }, agentCapabilities: { loadSession: true } })
        else if (frame.method === 'session/new') rpcOk(h, id, { sessionId: extId, models: { availableModels: [], currentModelId: 'gemini-4-neon' } })
        else if (frame.method === 'session/cancel') {
          cancelCount += 1
          while (pendingPromptIds.length > 0) rpcOk(h, pendingPromptIds.shift()!, { stopReason: 'cancelled' })
        } else if (frame.method === 'session/prompt' && id !== undefined) {
          pendingPromptIds.push(id)
          pushUpdate(h, extId, { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'Working...' } })
        }
      },
    }, async ({ workspace, acpHost, getHarness, client }) => {
      const opened = await client.call('initialize', { session_key: 'main', project_dir: workspace })
      const sessionId = (opened.session as { id: string }).id
      expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity', cwd: workspace })).ok).toBe(true)

      await client.call('turn.submit', { session_key: 'main', text: 'continue' })
      await client.next(eventFrame('think_part'))

      const steerRes = await client.call('turn.steer', { session_key: 'main', content: 'pivot to 32K normalizer' })
      expect(steerRes.ok).toBe(true)
      expect(steerRes.disposition).toBe('live_steer')

      const inflight = ((await client.call('session.status', { session_key: 'main' })).session as { inflight?: { user?: string; steers?: string[] } })?.inflight
      expect(inflight?.user).toBe('continue')
      expect(inflight?.steers).toEqual(['pivot to 32K normalizer'])

      while (pendingPromptIds.length > 0) rpcOk(getHarness(), pendingPromptIds.shift()!, { stopReason: 'end_turn' })
      await client.next(eventFrame('turn_end'))
      await waitUntil(() => !acpHost.hasActiveTurn(sessionId))

      const transcript = ((await client.call('session.status', { session_key: 'main' })).session as { transcript?: Array<{ role: string; content: unknown }> })?.transcript ?? []
      const userTexts = transcript.filter(m => m.role === 'user').map(m => String(m.content))
      expect(userTexts).toContain('continue')
      expect(userTexts).toContain('pivot to 32K normalizer')

      client.frames.length = 0
      await client.call('turn.submit', { session_key: 'main', text: 'long task' })
      await client.next(eventFrame('think_part'))
      const cancelBefore = cancelCount
      expect((await client.call('turn.cancel', { session_key: 'main' })).ok).toBe(true)
      await client.next(eventFrame('turn_end'))
      await waitUntil(() => !acpHost.hasActiveTurn(sessionId))
      expect(cancelCount).toBeGreaterThan(cancelBefore)

      client.frames.length = 0
      pushUpdate(getHarness(), extId, { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'stale trailing thought after cancel' } })
      await Bun.sleep(60)
      expect(client.frames.some(eventFrame('turn_begin'))).toBe(false)
    })
  })

  test('Antigravity P1 resolving immediately on live steer keeps turn alive, streams P2 text/tools, and side question retries read-only after tool denial', async () => {
    const extId = 'agy-handover-88'
    const sideExtId = 'agy-side-88'
    let sessionCount = 0
    let mainPrompt1Id: number | undefined
    let sidePromptAttempt = 0

    await withAgyDaemon({
      extId,
      seed: true,
      onFrame: (frame, h) => {
        const id = frame.id as number | undefined
        const method = frame.method as string | undefined
        if (method === 'initialize') rpcOk(h, id, { protocolVersion: 1, agentInfo: { name: 'antigravity', title: 'Antigravity', version: '1.5.16' }, agentCapabilities: { loadSession: true } })
        else if (method === 'session/new') {
          sessionCount += 1
          rpcOk(h, id, { sessionId: sessionCount === 1 ? extId : sideExtId, models: { availableModels: [], currentModelId: 'gemini-4-neon' } })
        } else if (method === 'session/close' || method === 'session/set_model' || method === 'session/set_config_option') {
          rpcOk(h, id, {})
        } else if (method === 'session/prompt' && id !== undefined) {
          const params = frame.params as { sessionId?: string } & Record<string, unknown>
          const promptText = extractAcpPromptText(params)
          if (params.sessionId === sideExtId) {
            sidePromptAttempt += 1
            if (sidePromptAttempt === 1) {
              pushUpdate(h, sideExtId, { sessionUpdate: 'tool_call', toolCallId: 'side-rc-1', name: 'run_command', kind: 'execute', status: 'in_progress', rawInput: { CommandLine: 'ps aux' } })
              pushUpdate(h, sideExtId, { sessionUpdate: 'tool_call_update', toolCallId: 'side-rc-1', name: 'run_command', status: 'failed', content: 'Permission denied' })
            } else {
              pushUpdate(h, sideExtId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Main turn is running step 1 cleanly.' } })
            }
            rpcOk(h, id, { stopReason: 'end_turn' })
            return
          }
          if (promptText.includes('INITIAL_TURN')) {
            mainPrompt1Id = id
            pushUpdate(h, extId, { sessionUpdate: 'tool_call', toolCallId: 'tc-handover', name: 'run_command', status: 'in_progress', rawInput: { CommandLine: 'sleep 3' } })
          } else if (promptText.includes('STEER_HANDOVER')) {
            const p1 = mainPrompt1Id
            mainPrompt1Id = undefined
            if (p1 !== undefined) setTimeout(() => rpcOk(h, p1, { stopReason: 'end_turn' }), 5)
            setTimeout(() => {
              pushUpdate(h, extId, { sessionUpdate: 'tool_call_update', toolCallId: 'tc-handover', name: 'run_command', status: 'completed', content: 'done' })
              pushUpdate(h, extId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'HANDOVER_TEXT_DELIVERED' } })
              rpcOk(h, id, { stopReason: 'end_turn' })
            }, 180)
          }
        }
      },
    }, async ({ workspace, acpHost, client }) => {
      const opened = await client.call('initialize', { session_key: 'main', project_dir: workspace })
      const sessionId = (opened.session as { id: string }).id
      expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity', cwd: workspace })).ok).toBe(true)

      await client.call('turn.submit', { session_key: 'main', text: 'INITIAL_TURN' })
      await client.next(eventFrame('tool_call'))

      expect(await client.call('turn.steer', { session_key: 'main', content: 'STEER_HANDOVER', live: true })).toMatchObject({ ok: true, disposition: 'live_steer' })
      await client.next(eventFrame('turn_end'))
      await waitUntil(() => !acpHost.hasActiveTurn(sessionId))

      const steerIdx = client.frames.findIndex(eventFrame('steer_applied'))
      const textIdx = client.frames.findIndex(f => eventFrame('text_part')(f) && f.params?.payload?.text === 'HANDOVER_TEXT_DELIVERED')
      const endIdx = client.frames.findIndex(eventFrame('turn_end'))
      expect(steerIdx).toBeGreaterThanOrEqual(0)
      expect(textIdx).toBeGreaterThan(steerIdx)
      expect(endIdx).toBeGreaterThan(textIdx)

      const btwRes = await client.call('session.side_question', { session_key: 'main', question: 'status?' })
      expect(btwRes.ok).toBe(true)
      expect(btwRes.answer).toBe('Main turn is running step 1 cleanly.')
      expect(sidePromptAttempt).toBe(2)
    })
  })

  test('ACP preserves chronological multi-step order, enriches late tool_call_update outputs/diffs, keeps partial turn on crash, and auto-refreshes newly created skills', async () => {
    const extId = 'agy-content-skills-99'
    await withBrainEnv(async ({ dir, home, workspace }) => {
      await seedMockAgyBrain(home, extId)
      const { acpHost } = createAgyHost((frame, h) => {
        const id = frame.id as number | undefined
        if (frame.method === 'initialize') {
          rpcOk(h, id, { protocolVersion: 1, agentInfo: { name: 'antigravity', title: 'Antigravity', version: '1.5.16' }, agentCapabilities: { loadSession: true } })
        } else if (frame.method === 'session/new') {
          rpcOk(h, id, { sessionId: extId, models: { availableModels: [], currentModelId: 'gemini-4-neon' } })
          pushUpdate(h, extId, { sessionUpdate: 'available_commands_update', availableCommands: [{ name: 'plan', description: 'Plan carefully' }] })
        } else if (frame.method === 'session/set_mode') {
          rpcOk(h, id, {})
        } else if (frame.method === 'session/prompt' && id !== undefined) {
          const promptText = extractAcpPromptText(frame.params as Record<string, unknown> | undefined)
          if (promptText === 'MULTI_STEP_TURN') {
            const appFile = join(workspace, 'src/app.ts')
            pushUpdate(h, extId, { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'STEP_1_THINK' } })
            pushUpdate(h, extId, { sessionUpdate: 'tool_call', toolCallId: 'tc-1', title: 'Edit src/app.ts', kind: 'edit', status: 'in_progress', rawInput: { path: appFile } })
            pushUpdate(h, extId, { sessionUpdate: 'tool_call_update', toolCallId: 'tc-1', status: 'completed' })
            pushUpdate(h, extId, {
              sessionUpdate: 'tool_call_update', toolCallId: 'tc-1', status: 'completed',
              content: [
                { type: 'content', content: { type: 'text', text: 'LATE_TOOL_OUTPUT_TEXT' } },
                { type: 'diff', path: appFile, oldText: 'const a = 1\n', newText: 'const a = 2\n' },
              ],
              locations: [{ path: appFile, line: 1 }],
            })
            pushUpdate(h, extId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'INTERMEDIATE_STEP_REPLY' } })
            pushUpdate(h, extId, { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'STEP_2_THINK' } })
            pushUpdate(h, extId, { sessionUpdate: 'tool_call', toolCallId: 'tc-2', title: 'Run tests', kind: 'execute', status: 'in_progress', rawInput: { command: 'bun test' } })
            pushUpdate(h, extId, { sessionUpdate: 'tool_call_update', toolCallId: 'tc-2', status: 'completed', content: '2 passed' })
            pushUpdate(h, extId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'FINAL_BOTTOM_ANSWER' } })
            rpcOk(h, id, { stopReason: 'end_turn' })
          } else if (promptText === 'CRASH_MID_TURN') {
            pushUpdate(h, extId, { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'PRE_CRASH_THINK' } })
            pushUpdate(h, extId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'PARTIAL_BEFORE_CRASH' } })
            h.pushAgentFrame({ jsonrpc: '2.0', id, error: { code: -32000, message: 'simulated transport crash' } })
          }
        }
      }, { homeDir: home })

      const runtime = new InMemoryDaemonRuntime()
      const server = new DaemonServer({ socketPath: join(dir, 'daemon.sock'), projectDirectory: workspace, runtime, acpBridgeHost: acpHost, agyBrainHomeDir: home })
      const client = new InMemoryDaemonClient(server, 'main')
      try {
        const opened = await client.call('initialize', { session_key: 'main', project_dir: workspace })
        const sessionId = (opened.session as { id: string }).id
        expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity', cwd: workspace })).ok).toBe(true)

        await client.call('turn.submit', { session_key: 'main', text: 'MULTI_STEP_TURN' })
        await client.next(eventFrame('turn_end'))
        await waitUntil(() => !acpHost.hasActiveTurn(sessionId))

        const liveSession = runtime.listSessions().find(s => s.id === sessionId)!
        const rolesAndContent = liveSession.messages.map(m => ({
          role: m.role,
          content: typeof m.content === 'string' ? m.content : '',
          thinking: typeof (m as Record<string, unknown>).thinking === 'string' ? (m as Record<string, unknown>).thinking : undefined,
          toolCalls: Array.isArray((m as Record<string, unknown>).tool_calls)
            ? ((m as Record<string, unknown>).tool_calls as Array<{ id: string }>).map(tc => tc.id) : undefined,
        }))
        expect(rolesAndContent.map(r => r.role)).toEqual(['user', 'assistant', 'tool', 'assistant', 'assistant', 'tool', 'assistant'])
        expect(rolesAndContent[1]).toMatchObject({ thinking: 'STEP_1_THINK', toolCalls: ['tc-1'] })
        expect(rolesAndContent[2]?.content).toContain('LATE_TOOL_OUTPUT_TEXT')
        expect(rolesAndContent[3]?.content).toBe('INTERMEDIATE_STEP_REPLY')
        expect(rolesAndContent[4]).toMatchObject({ thinking: 'STEP_2_THINK', toolCalls: ['tc-2'] })
        expect(rolesAndContent[6]?.content).toBe('FINAL_BOTTOM_ANSWER')

        const tc1Exec = liveSession.toolExecutions.find(e => typeof e === 'object' && e !== null && (e as Record<string, unknown>).toolCallId === 'tc-1')
        expect(tc1Exec).toMatchObject({
          toolCallId: 'tc-1', title: 'Edit src/app.ts', kind: 'edit', result: 'LATE_TOOL_OUTPUT_TEXT',
          diff: { path: join(workspace, 'src/app.ts'), old_text: 'const a = 1\n', new_text: 'const a = 2\n' },
        })

        client.frames.length = 0
        await client.call('turn.submit', { session_key: 'main', text: 'CRASH_MID_TURN' })
        await client.next(eventFrame('turn_end'))
        await waitUntil(() => !acpHost.hasActiveTurn(sessionId))
        expect(liveSession.messages.some(m => m.role === 'user' && m.content === 'CRASH_MID_TURN')).toBe(true)
        expect(liveSession.messages.some(m => m.role === 'assistant' && m.content === 'PARTIAL_BEFORE_CRASH')).toBe(true)

        const beforeLabels = (((await client.call('complete', { session_key: 'main', text: '/' })).completions as Array<{ label?: string }>) ?? []).map(c => c.label)
        expect(beforeLabels).not.toContain('custom-auto-skill')

        await wFile(
          join(workspace, '.agents', 'skills', 'custom-auto-skill', 'SKILL.md'),
          '---\nname: custom-auto-skill\ndescription: Dynamically added skill for testing auto-refresh\n---\n\n# Custom Auto Skill\n',
        )

        const afterLabels = (((await client.call('complete', { session_key: 'main', text: '/' })).completions as Array<{ label?: string }>) ?? []).map(c => c.label)
        expect(afterLabels).toContain('custom-auto-skill')

        const catalogSkillNames = (((await client.call('acp.catalog', { session_id: sessionId })).skills as Array<{ name?: string }>) ?? []).map(s => s.name)
        expect(catalogSkillNames).toContain('custom-auto-skill')
      } finally {
        client.close()
        await server.stop()
      }
    })
  })
})
