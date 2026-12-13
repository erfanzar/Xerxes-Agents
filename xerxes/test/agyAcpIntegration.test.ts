// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { AcpStdioClient, normalizeAcpSessionUpdate, parseElicitationRequest } from '../src/acp/client.js'
import {
  bridgeEventFromAcpClientEvent, buildElicitationResponseFromAnswers, elicitationToQuestionItems,
  formatElicitationAnswersSummary, type AcpToolMetaSnapshot,
} from '../src/acp/externalAgents.js'
import { resolveCommand } from '../src/bridge/commands.js'
import { augmentModesWithHostTurbo, DaemonAcpBridgeHost } from '../src/daemon/acpBridgeHost.js'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import { InMemoryDaemonRuntime, type InMemoryDaemonRuntimeOptions } from '../src/daemon/runtime.js'
import { DaemonServer, type DaemonServerOptions } from '../src/daemon/server.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { adaptDaemonEvent, sessionInfoFromInit } from '../src/ui/gatewayAdapter.js'
import { GatewayClient } from '../src/ui/gatewayClient.js'
import {
  AGY_TEST_AGENTS, createInMemoryAcpTransport, extractAcpPromptText, makeAgyConfigOptions,
  SAMPLE_PNG_BASE64, type InMemoryAcpHarness,
} from './support/acpHarness.js'
import {
  eventFrame, SocketDaemonClient, withInMemoryDaemon, type DaemonRpcFrame, type InMemoryDaemonContext,
} from './support/daemonHarness.js'
import { unusedLlm } from './support/mockProvider.js'
import { waitUntil, withTempDir } from './support/tempWorkspace.js'

const rpcOk = (h: InMemoryAcpHarness, id: unknown, result: unknown): void => h.pushAgentFrame({ jsonrpc: '2.0', id, result })
const rpcErr = (h: InMemoryAcpHarness, id: unknown, code: number, message: string): void =>
  h.pushAgentFrame({ jsonrpc: '2.0', id, error: { code, message } })
const sessUpdate = (h: InMemoryAcpHarness, sessionId: string, update: Record<string, unknown>): void =>
  h.pushAgentFrame({ jsonrpc: '2.0', method: 'session/update', params: { sessionId, update } })

const originalXerxesHome = process.env.XERXES_HOME
afterEach(() => {
  if (originalXerxesHome === undefined) delete process.env.XERXES_HOME
  else process.env.XERXES_HOME = originalXerxesHome
})

async function withHomeTempDir<T>(prefix: string, body: (dir: string) => Promise<T>): Promise<T> {
  return withTempDir(async dir => {
    process.env.XERXES_HOME = join(dir, 'home')
    await mkdir(process.env.XERXES_HOME, { recursive: true })
    return body(dir)
  }, prefix)
}

async function withSocketDaemon(
  prefix: string,
  opts: {
    readonly bridgeHost: DaemonAcpBridgeHost
    readonly runtimeOptions?: Partial<Omit<InMemoryDaemonRuntimeOptions, 'currentProjectDirectory' | 'sessionDirectory'>>
    readonly serverOptions?: Partial<Omit<DaemonServerOptions, 'socketPath' | 'runtime' | 'projectDirectory' | 'acpBridgeHost'>>
    readonly beforeStart?: (dir: string) => Promise<Partial<Omit<DaemonServerOptions, 'socketPath' | 'runtime' | 'projectDirectory' | 'acpBridgeHost'>> | void>
  },
  body: (ctx: {
    readonly dir: string
    readonly socketPath: string
    readonly runtime: InMemoryDaemonRuntime
    readonly server: DaemonServer
    readonly client: SocketDaemonClient
  }) => Promise<void>,
): Promise<void> {
  await withHomeTempDir(prefix, async dir => {
    const extraServer = (await opts.beforeStart?.(dir)) ?? {}
    const runtime = new InMemoryDaemonRuntime(new AgentTurnRunner({ llm: unusedLlm(), model: '' }), {
      currentProjectDirectory: dir,
      model: '',
      sessionDirectory: join(dir, 'sessions'),
      ...opts.runtimeOptions,
    })
    const socketPath = join(dir, 'daemon.sock')
    const server = new DaemonServer({
      socketPath,
      projectDirectory: dir,
      runtime,
      acpBridgeHost: opts.bridgeHost,
      autoTitle: false,
      autoSnapshotTurns: false,
      eventJournal: { directory: join(dir, 'events') },
      ...opts.serverOptions,
      ...extraServer,
    })
    await server.start()
    const client = await SocketDaemonClient.connect(socketPath)
    try { await body({ dir, socketPath, runtime, server, client }) } finally { client.close(); await server.stop() }
  })
}

async function withInMemAgyDaemon(
  prefix: string,
  opts: {
    readonly bridgeHost: DaemonAcpBridgeHost
    readonly model?: string
    readonly runtimeOptions?: Partial<Omit<InMemoryDaemonRuntimeOptions, 'currentProjectDirectory' | 'sessionDirectory'>>
    readonly serverOptions?: Partial<Omit<DaemonServerOptions, 'socketPath' | 'runtime' | 'projectDirectory' | 'acpBridgeHost'>>
  },
  body: (ctx: InMemoryDaemonContext) => Promise<void>,
): Promise<void> {
  await withHomeTempDir(prefix, async dir => {
    const model = opts.model ?? ''
    await withInMemoryDaemon(body, {
      runner: new AgentTurnRunner({ llm: unusedLlm(), model }),
      runtimeOptions: { model, ...opts.runtimeOptions },
      serverOptions: { acpBridgeHost: opts.bridgeHost, eventJournal: { directory: join(dir, 'events') }, ...opts.serverOptions },
    })
  })
}

const afterIdx = (frames: readonly DaemonRpcFrame[], startIdx: number, pred: (f: DaemonRpcFrame) => boolean) =>
  (f: DaemonRpcFrame) => frames.indexOf(f) >= startIdx && pred(f)

describe('Antigravity ACP client & event normalization (Fixes 3, 6, 9, 10, 11, 13)', () => {
  test('normalizes usage_update, session_info_update, available_commands_update, structured diffs, and strict terminal-only tool settlement', () => {
    expect(normalizeAcpSessionUpdate('s1', {
      sessionUpdate: 'available_commands_update',
      availableCommands: [{ name: 'goal', description: 'Set goal' }, { name: 'compact', description: 'Compact context' }],
    })).toEqual([{ type: 'available_commands', sessionId: 's1', commands: [{ name: 'goal', description: 'Set goal' }, { name: 'compact', description: 'Compact context' }] }])

    expect(normalizeAcpSessionUpdate('s1', { sessionUpdate: 'usage_update', used: 9140, size: 1048576 }))
      .toEqual([{ type: 'usage_update', sessionId: 's1', contextUsed: 9140, contextSize: 1048576 }])
    expect(normalizeAcpSessionUpdate('s1', { sessionUpdate: 'session_info_update', title: 'Bat and Ball Riddle Solution' }))
      .toEqual([{ type: 'session_info', sessionId: 's1', title: 'Bat and Ball Riddle Solution' }])
    expect(normalizeAcpSessionUpdate('s1', { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'replayed prompt' } }))
      .toEqual([{ type: 'user_message_chunk', sessionId: 's1', text: 'replayed prompt' }])

    const toolNames = new Map<string, string>()
    const toolMeta = new Map<string, AcpToolMetaSnapshot>()
    const settled = new Set<string>()
    const diff = { type: 'diff', path: '/repo/a.ts', oldText: 'const a = 1\n', newText: 'const a = 2\n' }

    const startEvents = normalizeAcpSessionUpdate('s1', {
      sessionUpdate: 'tool_call', toolCallId: 'tc-edit', name: 'edit_file', kind: 'edit', status: 'in_progress',
      locations: [{ path: '/repo/a.ts', line: 4 }], rawInput: { Path: '/repo/a.ts', Target: 'old', Replacement: 'new' },
    })
    expect(bridgeEventFromAcpClientEvent(startEvents[0]!, toolNames, toolMeta, settled)).toMatchObject({
      type: 'tool_call', toolCallId: 'tc-edit', name: 'edit_file', locations: [{ path: '/repo/a.ts', line: 4 }],
    })

    for (const status of ['pending', 'in_progress'] as const) {
      const upd = normalizeAcpSessionUpdate('s1', { sessionUpdate: 'tool_call_update', toolCallId: 'tc-edit', status, content: [diff] })
      expect(bridgeEventFromAcpClientEvent(upd[0]!, toolNames, toolMeta, settled)).toMatchObject({
        type: 'tool_update', toolCallId: 'tc-edit', status, diff: { path: '/repo/a.ts', old_text: 'const a = 1\n', new_text: 'const a = 2\n' },
      })
    }

    const completed = normalizeAcpSessionUpdate('s1', { sessionUpdate: 'tool_call_update', toolCallId: 'tc-edit', status: 'completed', content: [diff] })
    expect(completed[0]).toMatchObject({ type: 'tool_call_update', diff: { path: '/repo/a.ts', oldText: 'const a = 1\n', newText: 'const a = 2\n' } })
    expect(bridgeEventFromAcpClientEvent(completed[0]!, toolNames, toolMeta, settled)).toMatchObject({
      type: 'tool_result', toolCallId: 'tc-edit', name: 'edit_file',
      diff: { path: '/repo/a.ts', old_text: 'const a = 1\n', new_text: 'const a = 2\n' },
      locations: [{ path: '/repo/a.ts', line: 4 }],
    })
    expect(bridgeEventFromAcpClientEvent(completed[0]!, toolNames, toolMeta, settled)).toBeUndefined()
  })

  test('advertises honest terminal: false, handles cancel grace cleanly, calls session/close on disconnect, and surfaces actionable auth error', async () => {
    const unauthHost = new DaemonAcpBridgeHost({
      discoverAgents: () => AGY_TEST_AGENTS,
      createAcpClient: opts => {
        const h = createInMemoryAcpTransport((f, harness) => {
          if (f.method === 'initialize') rpcOk(harness, f.id, {
            protocolVersion: 1, agentInfo: { name: 'Antigravity ACP Server', version: '1.5.14' },
            agentCapabilities: { promptCapabilities: { image: true, audio: false, embeddedContext: true }, sessionCapabilities: { resume: {}, close: {}, load: {}, list: {} } },
            authMethods: [{ id: 'oauth-personal', name: 'Log in with Google' }],
          })
          else if (f.method === 'session/new') rpcErr(harness, f.id, -32000, 'Authentication required')
        })
        return new AcpStdioClient({ ...opts, transport: h.transport })
      },
    })
    const authFail = await unauthHost.connect({ sessionId: 'unauth-1', agentId: 'antigravity', cwd: '/tmp' })
    expect(authFail.ok).toBe(false)
    if (!authFail.ok) {
      expect(authFail.error).toBe('Antigravity is not signed in. Click Login with Antigravity (or run `agy acp --login`), then retry.')
      expect(authFail.install_hint).toBeUndefined()
    }

    let harnessRef: InMemoryAcpHarness | undefined
    const host = new DaemonAcpBridgeHost({
      discoverAgents: () => AGY_TEST_AGENTS,
      createAcpClient: opts => {
        let promptRpcId: unknown
        harnessRef = createInMemoryAcpTransport((f, h) => {
          if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1, agentCapabilities: { promptCapabilities: { image: true, embeddedContext: true }, sessionCapabilities: { resume: {}, close: {} } } })
          else if (f.method === 'session/new') rpcOk(h, f.id, { sessionId: 'agy-clean-1' })
          else if (f.method === 'session/prompt') promptRpcId = f.id
          else if (f.method === 'session/cancel') setTimeout(() => rpcOk(h, promptRpcId, { stopReason: 'cancelled' }), 10)
          else if (f.method === 'session/close') rpcOk(h, f.id, {})
        })
        // Omit closeStdin so dispose() invokes kill() immediately without waiting 600ms
        const { closeStdin: _omit, ...noCloseStdinTransport } = harnessRef.transport
        return new AcpStdioClient({ ...opts, transport: noCloseStdinTransport })
      },
    })

    const conn = await host.connect({ sessionId: 'clean-1', agentId: 'antigravity', cwd: '/tmp' })
    expect(conn.ok).toBe(true)
    expect(harnessRef!.receivedFrames[0]).toMatchObject({
      method: 'initialize',
      params: {
        protocolVersion: 2,
        clientInfo: { name: 'xerxes-agents', title: 'Xerxes Agents' },
        clientCapabilities: { fs: { readTextFile: true, writeTextFile: false }, terminal: false, session: { configOptions: { boolean: {} }, notices: {}, compaction: {} }, elicitation: { form: {}, url: {} } },
      },
    })

    const ac = new AbortController()
    const run = host.runPrompt({ sessionId: 'clean-1', text: 'Long task', signal: ac.signal, onEvent: () => undefined })
    await waitUntil(() => harnessRef!.receivedFrames.some(f => f.method === 'session/prompt'))
    ac.abort()
    const promptRes = await run
    expect(promptRes.cancelled).toBe(true)
    expect(promptRes.stopReason).toBe('cancelled')

    await host.disconnect('clean-1')
    expect(harnessRef!.receivedFrames.some(f => f.method === 'session/close')).toBe(true)
    expect(harnessRef!.killed()).toBe(true)
  })
})

describe('End-to-end DaemonServer Antigravity ACP integration (Fixes 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)', () => {
  test('supports providerless turns, rich approvals respecting AGY mode, multimodal images & @files, mid-turn steer, dynamic thought_level, usage_update, session_info title, plan todos, persistence, session/resume, unexpected crash, cancel_all, completions, and /btw hint', async () => {
    let rootDir = ''
    let activeModel = 'gemini-4-carbon', activeThought = 'medium', activeMode = 'default', spawnCount = 0
    const harnesses: InMemoryAcpHarness[] = []
    const receivedPrompts: Array<Record<string, unknown>> = []
    const receivedMethods: string[] = []
    let releaseSlowTurn: (() => void) | undefined

    const bridgeHost = new DaemonAcpBridgeHost({
      discoverAgents: () => AGY_TEST_AGENTS,
      createAcpClient: opts => {
        spawnCount += 1
        let pendingPromptId: unknown, slowTurnActive = false, permCount = 0, newSessionCount = 0
        const h = createInMemoryAcpTransport((f, harness) => {
          if (typeof f.method === 'string') receivedMethods.push(f.method)
          if (f.method === 'initialize') rpcOk(harness, f.id, {
            protocolVersion: 1, agentInfo: { name: 'Antigravity ACP Server', version: '1.5.14' },
            agentCapabilities: { loadSession: true, promptCapabilities: { image: true, audio: false, embeddedContext: true }, sessionCapabilities: { resume: {}, close: {}, load: {}, list: {} } },
            authMethods: [{ id: 'oauth-personal', name: 'Log in with Google' }],
          })
          else if (f.method === 'session/new' || f.method === 'session/resume') {
            newSessionCount += 1
            const sid = f.method === 'session/resume'
              ? String((f.params as Record<string, unknown>).sessionId)
              : newSessionCount === 1 ? `agy-ext-${spawnCount}` : `agy-ext-${spawnCount}-side-${newSessionCount}`
            sessUpdate(harness, sid, { sessionUpdate: 'available_commands_update', availableCommands: [{ name: 'goal', description: 'Long-running goal' }, { name: 'compact', description: 'Compact AGY context' }] })
            sessUpdate(harness, sid, { sessionUpdate: 'usage_update', used: 4096, size: 1048576 })
            rpcOk(harness, f.id, { sessionId: sid, configOptions: makeAgyConfigOptions(activeModel, activeThought, activeMode) })
          } else if (f.method === 'session/set_config_option') {
            const p = f.params as Record<string, unknown>
            if (p.configId === 'model' && typeof p.value === 'string') activeModel = p.value
            else if (p.configId === 'thought_level' && typeof p.value === 'string') activeThought = p.value
            else if (p.configId === 'mode' && typeof p.value === 'string') activeMode = p.value
            const nextCfg = makeAgyConfigOptions(activeModel, activeThought, activeMode)
            const thoughtEntry = nextCfg.find(i => i.id === 'thought_level')
            if (thoughtEntry) activeThought = thoughtEntry.currentValue
            rpcOk(harness, f.id, { configOptions: nextCfg })
          } else if (f.method === 'session/close') rpcOk(harness, f.id, {})
          else if (f.method === 'session/prompt') {
            const params = f.params as Record<string, unknown>
            if (slowTurnActive) { rpcErr(harness, f.id, -32002, 'session prompt already in progress'); return }
            pendingPromptId = f.id
            receivedPrompts.push(params)
            const sid = String(params.sessionId), text = extractAcpPromptText(params)
            if (text.includes('Quick question?')) {
              sessUpdate(harness, sid, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Prelude, loop, and coda answered on Antigravity.' } })
              rpcOk(harness, f.id, { stopReason: 'end_turn' })
              return
            }
            if (text.includes('SLOW_STEER_TURN')) {
              slowTurnActive = true
              const slowPromptId = f.id
              sessUpdate(harness, sid, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Working on slow turn.' } })
              releaseSlowTurn = () => { slowTurnActive = false; rpcOk(harness, slowPromptId, { stopReason: 'end_turn' }) }
              return
            }
            if (text.includes('HANG_FOR_CANCEL_ALL')) return
            if (text === 'Also check edge cases') {
              sessUpdate(harness, sid, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Applied follow-up steer.' } })
              rpcOk(harness, pendingPromptId, { stopReason: 'end_turn' })
              return
            }
            const notesPath = join(rootDir, 'notes.ts')
            const diffObj = { type: 'diff', path: notesPath, oldText: 'export const answer = 42\n', newText: 'export const answer = 99\n' }
            sessUpdate(harness, sid, { sessionUpdate: 'session_info_update', title: 'Notes Refactor Plan' })
            sessUpdate(harness, sid, { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'Inspecting notes.ts carefully.' } })
            sessUpdate(harness, sid, { sessionUpdate: 'plan', entries: [{ content: 'Edit notes.ts', status: 'completed', priority: 'high' }, { content: 'Verify build', status: 'in_progress', priority: 'medium' }] })
            sessUpdate(harness, sid, { sessionUpdate: 'tool_call', toolCallId: 'tc-edit-1', name: 'edit_file', kind: 'edit', status: 'in_progress', locations: [{ path: notesPath, line: 1 }], rawInput: { Path: notesPath, Target: '42', Replacement: '99' } })
            sessUpdate(harness, sid, { sessionUpdate: 'tool_call_update', toolCallId: 'tc-edit-1', status: 'pending', content: [diffObj] })
            permCount += 1
            harness.pushAgentFrame({
              jsonrpc: '2.0', id: `perm-${permCount}`, method: 'session/request_permission',
              params: {
                sessionId: sid,
                toolCall: { toolCallId: 'tc-edit-1', name: 'edit_file', title: 'Edit notes.ts', kind: 'edit', locations: [{ path: notesPath, line: 1 }], rawInput: { Path: notesPath, Target: '42', Replacement: '99' }, content: [diffObj] },
                options: [{ optionId: 'opt-allow-once', name: 'Allow', kind: 'allow_once' }, { optionId: 'opt-deny-once', name: 'Deny', kind: 'reject_once' }],
              },
            })
          } else if (typeof f.id === 'string' && f.id.startsWith('perm-')) {
            const sid = `agy-ext-${spawnCount}`
            const outcome = (f.result as Record<string, unknown> | undefined)?.outcome as Record<string, unknown> | undefined
            expect(outcome?.optionId).toBe('opt-allow-once')
            sessUpdate(harness, sid, { sessionUpdate: 'tool_call_update', toolCallId: 'tc-edit-1', status: 'completed', content: [{ type: 'diff', path: join(rootDir, 'notes.ts'), oldText: 'export const answer = 42\n', newText: 'export const answer = 99\n' }] })
            sessUpdate(harness, sid, { sessionUpdate: 'tool_call', toolCallId: 'tc-cmd-1', name: 'run_command', kind: 'execute', rawInput: { CommandLine: 'exit 1' } })
            sessUpdate(harness, sid, { sessionUpdate: 'tool_call_update', toolCallId: 'tc-cmd-1', status: 'failed', rawOutput: { output: 'command exited 1', exit_code: 1 } })
            sessUpdate(harness, sid, { sessionUpdate: 'usage_update', used: 9140, size: 1048576 })
            sessUpdate(harness, sid, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Updated notes.ts.' } })
            rpcOk(harness, pendingPromptId, { stopReason: 'end_turn', usage: { inputTokens: 8663, outputTokens: 114, cachedReadTokens: 18164, cachedWriteTokens: 0, thoughtTokens: 190, totalTokens: 26941 } })
          }
        })
        harnesses.push(h)
        return new AcpStdioClient({ ...opts, transport: h.transport })
      },
    })

    await withSocketDaemon('xrx-agy-e2e-', {
      bridgeHost,
      runtimeOptions: { permissionMode: 'accept-all' },
      serverOptions: { autoTitle: true },
      beforeStart: async dir => { rootDir = dir; await writeFile(join(dir, 'notes.ts'), 'export const answer = 42\n', 'utf8') },
    }, async ({ dir, socketPath, runtime, client }) => {
      const init = await client.call('initialize', { session_key: 'agy-s1', project_dir: dir })
      const sessionId = String(init.session_id)

      const conn = await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity' })
      expect(conn.ok).toBe(true)
      expect(conn.binding).toMatchObject({
        agent_id: 'antigravity', external_session_id: 'agy-ext-1', current_model: 'gemini-4-carbon',
        current_mode: 'turbo', current_mode_name: 'Turbo', thought_level: 'medium', thought_level_config_id: 'thought_level',
        thought_levels: [{ id: 'low', name: 'Low' }, { id: 'medium', name: 'Medium' }, { id: 'high', name: 'High' }],
        available_commands: [{ name: 'goal', description: 'Long-running goal' }, { name: 'compact', description: 'Compact AGY context' }],
      })

      const openLive = (await client.call('session.open', { session_key: 'agy-s1', project_dir: dir })).session as Record<string, unknown>
      expect(openLive.acp_binding).toMatchObject({ agent_id: 'antigravity', connected: true, thought_level: 'medium' })
      expect(openLive.saved_acp_binding).toBeUndefined()
      expect(openLive.context_tokens).toBe(4096)
      expect(openLive.max_context).toBe(1048576)

      expect(await client.call('acp.set_config_option', { session_id: sessionId, config_id: 'thought_level', value: 'high' })).toMatchObject({ ok: true, binding: { thought_level: 'high' } })
      expect(await client.call('acp.set_model', { session_id: sessionId, model_id: 'gemini-4-neon' })).toMatchObject({
        ok: true, binding: { current_model: 'gemini-4-neon', thought_levels: [{ id: 'low', name: 'Low' }, { id: 'medium', name: 'Medium' }, { id: 'high', name: 'High' }, { id: 'xhigh', name: 'Extra' }] },
      })
      const slashThinking = await client.call('slash', { command: '/acp thinking xhigh' })
      expect(slashThinking.ok).toBe(true)
      expect(String(slashThinking.text)).toContain('Extra')
      expect(await client.call('acp.set_config_option', { session_id: sessionId, config_id: 'model', value: 'gemini-3.1-pro' })).toMatchObject({
        ok: true, binding: { current_model: 'gemini-3.1-pro', thought_levels: [{ id: 'low', name: 'Low' }, { id: 'high', name: 'High' }] },
      })

      expect((await client.call('complete', { text: '/acp th', session_key: 'agy-s1' })).completions).toEqual([expect.objectContaining({ label: 'thinking', value: '/acp thinking ' })])
      expect(((await client.call('complete', { text: '/acp thinking ', session_key: 'agy-s1' })).completions as Array<{ label: string }>).map(c => c.label)).toEqual(['low', 'high'])
      expect(((await client.call('complete', { text: '/acp config mode pl', session_key: 'agy-s1' })).completions as Array<{ label: string }>).map(c => c.label)).toEqual(['plan'])

      expect(await client.call('acp.set_mode', { session_id: sessionId, mode_id: 'default' })).toMatchObject({ ok: true, binding: { current_mode: 'default', current_mode_name: 'Default' } })
      expect((await client.call('turn.submit', { session_key: 'agy-s1', text: 'Inspect @notes.ts and image', images: [{ media_type: 'image/png', data: SAMPLE_PNG_BASE64 }] })).ok).toBe(true)

      const approvalPayload = (await client.next(eventFrame('approval_request'))).params!.payload!
      expect(approvalPayload).toMatchObject({
        action: 'edit_file', cwd: dir, allow_permanent: false,
        inputs: { Path: join(dir, 'notes.ts'), Target: '42', Replacement: '99' },
        diff: { path: join(dir, 'notes.ts'), old_text: 'export const answer = 42\n', new_text: 'export const answer = 99\n' },
        options: [{ option_id: 'opt-allow-once', name: 'Allow', kind: 'allow_once' }, { option_id: 'opt-deny-once', name: 'Deny', kind: 'reject_once' }],
      })

      const firstPromptBlocks = receivedPrompts[0]!.prompt as Array<Record<string, unknown>>
      expect(firstPromptBlocks.some(b => b.type === 'text')).toBe(true)
      expect(firstPromptBlocks.some(b => b.type === 'resource' && String((b.resource as Record<string, unknown>).uri).endsWith('notes.ts'))).toBe(true)
      expect(firstPromptBlocks.some(b => b.type === 'image' && b.mimeType === 'image/png' && b.data === SAMPLE_PNG_BASE64)).toBe(true)

      expect((await client.call('permission_response', { request_id: String(approvalPayload.request_id), response: 'approve', option_id: 'opt-allow-once' })).ok).toBe(true)
      await client.next(eventFrame('turn_end'))

      const editResults = client.frames.filter(f => eventFrame('tool_result')(f) && f.params?.payload?.tool_call_id === 'tc-edit-1')
      expect(editResults).toHaveLength(1)
      expect(editResults[0]!.params!.payload).toMatchObject({
        permitted: true, diff: { path: join(dir, 'notes.ts'), old_text: 'export const answer = 42\n', new_text: 'export const answer = 99\n' }, locations: [{ path: join(dir, 'notes.ts'), line: 1 }],
      })
      const cmdResults = client.frames.filter(f => eventFrame('tool_result')(f) && f.params?.payload?.tool_call_id === 'tc-cmd-1')
      expect(cmdResults).toHaveLength(1)
      expect(cmdResults[0]!.params!.payload).toMatchObject({ permitted: true, error: expect.stringContaining('command exited 1') })
      expect(client.frames.some(f => eventFrame('session_title')(f) && f.params?.payload?.title === 'Notes Refactor Plan')).toBe(true)

      const liveSession = runtime.listSessions().find(s => s.id === sessionId)!
      expect(liveSession.totalInputTokens).toBe(8663)
      expect(liveSession.totalOutputTokens).toBe(114)
      expect(client.frames.some(f => eventFrame('status_update')(f) && f.params?.payload?.context_tokens === 9140 && f.params?.payload?.max_context === 1048576)).toBe(true)
      expect(liveSession.thinkingContent).toContain('Inspecting notes.ts carefully.')
      expect(liveSession.toolExecutions.some(e => typeof e === 'object' && e !== null && (e as Record<string, unknown>).toolCallId === 'tc-edit-1' && ((e as Record<string, unknown>).diff as Record<string, unknown> | undefined)?.new_text === 'export const answer = 99\n')).toBe(true)
      expect(((await client.call('session.open', { session_key: 'agy-s1', project_dir: dir })).session as Record<string, unknown>).todos).toEqual([
        { id: 'todo-1', content: 'Edit notes.ts', status: 'completed' }, { id: 'todo-2', content: 'Verify build', status: 'in_progress' },
      ])

      const beforeSteerIdx = client.frames.length
      await client.call('turn.submit', { session_key: 'agy-s1', text: 'SLOW_STEER_TURN' })
      await client.next(afterIdx(client.frames, beforeSteerIdx, eventFrame('turn_begin')))
      expect(await client.call('turn.steer', { session_key: 'agy-s1', content: 'Also check edge cases' })).toMatchObject({ ok: true, disposition: 'queued_steer' })
      releaseSlowTurn?.()
      await client.next(afterIdx(client.frames, beforeSteerIdx, f => eventFrame('text_part')(f) && f.params?.payload?.text === 'Applied follow-up steer.'))
      await client.next(afterIdx(client.frames, beforeSteerIdx, f => eventFrame('turn_end')(f) && client.frames.filter((c, i) => i >= beforeSteerIdx && eventFrame('turn_end')(c)).length >= 2))

      const promptsBeforeBtw = receivedPrompts.length
      expect(await client.call('session.side_question', { session_id: sessionId, question: 'Quick question?', model: 'claude-haiku-4-5' }))
        .toMatchObject({ ok: true, answer: 'Prelude, loop, and coda answered on Antigravity.', model: 'gemini-3.1-pro' })
      expect(receivedPrompts).toHaveLength(promptsBeforeBtw + 1)
      const btwPromptText = extractAcpPromptText(receivedPrompts[promptsBeforeBtw]!)
      expect(btwPromptText).toContain('Quick question?')
      expect(btwPromptText).not.toContain('Xerxes')
      expect(receivedMethods).toContain('session/close')

      const beforeCancelAllIdx = client.frames.length
      await client.call('turn.submit', { session_key: 'agy-s1', text: 'HANG_FOR_CANCEL_ALL' })
      await client.next(afterIdx(client.frames, beforeCancelAllIdx, eventFrame('turn_begin')))
      const cancelAllRes = await client.call('cancel_all', {})
      expect(cancelAllRes.ok).toBe(true)
      expect(Number(cancelAllRes.cancelled)).toBeGreaterThanOrEqual(1)
      await client.next(afterIdx(client.frames, beforeCancelAllIdx, f => eventFrame('turn_end')(f) && f.params?.payload?.cancelled === true))

      const beforeCrashIdx = client.frames.length
      harnesses[0]!.pushStderr('fatal: auth token revoked\n')
      harnesses[0]!.terminate(1)
      const crashStatus = await client.next(afterIdx(client.frames, beforeCrashIdx, f => eventFrame('acp_status')(f) && (f.params?.payload?.binding as Record<string, unknown> | undefined)?.connected === false))
      expect(String((crashStatus.params!.payload!.binding as Record<string, unknown>).error)).toContain('fatal: auth token revoked')
      expect(bridgeHost.hasActiveBridge(sessionId)).toBe(false)

      const openDisc = (await client.call('session.open', { session_key: 'agy-s1', project_dir: dir })).session as Record<string, unknown>
      expect(openDisc.acp_binding).toBeUndefined()
      expect(openDisc.saved_acp_binding).toMatchObject({ agent_id: 'antigravity', external_session_id: 'agy-ext-1', connected: false })

      expect(await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity' }))
        .toMatchObject({ ok: true, binding: { agent_id: 'antigravity', external_session_id: 'agy-ext-1', connected: true } })
      expect(receivedMethods).toContain('session/resume')

      const gw = new GatewayClient({ projectDir: dir, externalSocketPath: socketPath, sessionKey: 'agy-s1' })
      await gw.start()
      try { expect(await gw.acpSetConfigOption({ session_id: sessionId, config_id: 'thought_level', value: 'low' })).toMatchObject({ ok: true, binding: { thought_level: 'low' } }) }
      finally { gw.close() }
    })
  })

  test('falls back cleanly when agent lacks embeddedContext/image capabilities and adapts TUI acp_status + /acp command metadata (Fixes 4, 14)', async () => {
    const receivedPrompts: Array<Record<string, unknown>> = []
    const host = new DaemonAcpBridgeHost({
      discoverAgents: () => AGY_TEST_AGENTS,
      createAcpClient: opts => {
        const h = createInMemoryAcpTransport((f, harness) => {
          if (f.method === 'initialize') rpcOk(harness, f.id, { protocolVersion: 1, agentCapabilities: { promptCapabilities: { image: false, embeddedContext: false } } })
          else if (f.method === 'session/new') rpcOk(harness, f.id, { sessionId: 'no-mm-1' })
          else if (f.method === 'session/prompt') { receivedPrompts.push(f.params as Record<string, unknown>); rpcOk(harness, f.id, { stopReason: 'end_turn' }) }
        })
        return new AcpStdioClient({ ...opts, transport: h.transport })
      },
    })
    await host.connect({ sessionId: 's-no-mm', agentId: 'antigravity', cwd: '/tmp' })
    await host.runPrompt({
      sessionId: 's-no-mm', text: 'Check @a.ts',
      fallbackInlineText: '<attached_files>\n<file path="/tmp/a.ts">\nconst x = 1\n</file>\n</attached_files>\n\nCheck @a.ts',
      resources: [{ path: '/tmp/a.ts', uri: 'file:///tmp/a.ts', mimeType: 'text/typescript', text: 'const x = 1' }],
      images: [{ data: SAMPLE_PNG_BASE64, mediaType: 'image/png' }],
      onEvent: () => undefined,
    })
    const promptBlocks = receivedPrompts[0]!.prompt as Array<Record<string, unknown>>
    expect(promptBlocks).toHaveLength(1)
    expect(promptBlocks[0]!.type).toBe('text')
    expect(String(promptBlocks[0]!.text)).toContain('<attached_files>')
    expect(String(promptBlocks[0]!.text)).not.toContain('image attachment')
    await host.disposeAll()

    const acpDef = resolveCommand('/acp')
    for (const part of ['model <id>', 'mode <id>', 'thinking <level>', 'config <id> <value>']) expect(acpDef?.argsHint).toContain(part)

    const connectedEvents = adaptDaemonEvent('acp_status', {
      session_id: 's1',
      binding: { session_id: 's1', agent_id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', cwd: '/tmp', connected: true, current_model: 'gemini-4-carbon', current_model_name: 'Gemini 4 Carbon', thought_level: 'high', current_mode: 'default', current_mode_name: 'Default' },
    })
    expect(connectedEvents.some(e => e.type === 'acp_status')).toBe(true)
    expect(connectedEvents.find(e => e.type === 'session.info')?.payload).toMatchObject({ model: 'Antigravity: Gemini 4 Carbon', profile_name: 'Antigravity', mode: 'Default', reasoning_effort: 'high' })
    expect(connectedEvents.find(e => e.type === 'status.update')?.payload).toMatchObject({ text: 'Antigravity · Gemini 4 Carbon · thinking: high · mode: Default' })

    const errorEvents = adaptDaemonEvent('acp_status', {
      session_id: 's1',
      binding: { session_id: 's1', agent_id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', cwd: '/tmp', connected: false, error: 'Antigravity ACP process exited unexpectedly (code 1)' },
    })
    expect(errorEvents.find(e => e.type === 'notification.show')?.payload).toMatchObject({ level: 'error', text: 'Antigravity ACP process exited unexpectedly (code 1)' })

    expect(sessionInfoFromInit({
      cwd: '/tmp',
      acp_binding: { agent_id: 'antigravity', name: 'Antigravity', transport: 'acp', connected: true, current_model_name: 'Gemini 4 Neon', thought_level: 'xhigh', current_mode_name: 'Plan' },
    })).toMatchObject({ model: 'Antigravity: Gemini 4 Neon', profile_name: 'Antigravity', mode: 'Plan', reasoning_effort: 'xhigh' })
  })

  test('enforces strict ACP runtime discovery, acp.catalog RPC, zero Xerxes native command/skill leaks, colliding slash routing, live updates, and clean native restoration on disconnect', async () => {
    const receivedAcpPrompts: string[] = []
    let activeHarness: InMemoryAcpHarness | undefined
    let fakeHome = ''

    const groundingOpt = { id: 'grounding', name: 'Web Grounding', type: 'boolean', currentValue: true, options: [{ value: 'true', name: 'On' }, { value: 'false', name: 'Off' }] }
    const makeHost = (homeDir: string) => new DaemonAcpBridgeHost({
      homeDir,
      discoverAgents: () => AGY_TEST_AGENTS,
      createAcpClient: opts => {
        activeHarness = createInMemoryAcpTransport((f, h) => {
          if (f.method === 'initialize') rpcOk(h, f.id, {
            protocolVersion: 1, agentInfo: { name: 'Antigravity ACP Server', version: '1.5.14' },
            agentCapabilities: { loadSession: true, promptCapabilities: { image: true, audio: false, embeddedContext: true }, sessionCapabilities: { resume: {}, close: {}, load: {}, list: {}, additionalDirectories: {} }, mcpCapabilities: { http: false, sse: false }, _meta: { antigravity: { tier: true } } },
            authMethods: [{ id: 'oauth-personal', name: 'Log in with Google', description: 'Google sign-in' }],
          })
          else if (f.method === 'session/new') {
            sessUpdate(h, 'agy-iso-1', {
              sessionUpdate: 'available_commands_update',
              availableCommands: [
                { name: 'goal', description: 'Run until goal finishes', input: { hint: '<goal>' } },
                { name: 'compact', description: 'Compact AGY conversation' },
                { name: 'plan', description: 'Plan carefully before executing' },
                { name: 'swarm', description: 'Run an Antigravity swarm' },
                { name: 'boost', description: 'Invoke Boost orchestrator' },
                { name: 'academic-cv-builder', description: 'Format academic CVs with publications and grants' },
                { name: 'antigravity-guide', description: 'Guide for Google Antigravity CLI and customizations' },
              ],
            })
            rpcOk(h, f.id, { sessionId: 'agy-iso-1', configOptions: [...makeAgyConfigOptions('gemini-4-carbon', 'medium', 'default'), groundingOpt] })
          } else if (f.method === 'session/set_config_option') {
            const p = f.params as Record<string, unknown>
            const nextMode = p.configId === 'mode' && typeof p.value === 'string' ? p.value : 'default'
            rpcOk(h, f.id, { configOptions: [...makeAgyConfigOptions('gemini-4-carbon', 'medium', nextMode), groundingOpt] })
          } else if (f.method === 'session/prompt') {
            const promptText = extractAcpPromptText(f.params as Record<string, unknown>)
            receivedAcpPrompts.push(promptText)
            sessUpdate(h, 'agy-iso-1', { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `AGY handled: ${promptText}` } })
            rpcOk(h, f.id, { stopReason: 'end_turn' })
          } else if (f.method === 'session/close') rpcOk(h, f.id, {})
        })
        return new AcpStdioClient({ ...opts, transport: activeHarness.transport })
      },
    })

    await withHomeTempDir('xrx-agy-isolation-', async root => {
      fakeHome = join(root, 'fake-home')
      const xerxesSkillsDir = join(root, 'xerxes-native-skills')
      for (const [rel, body] of [
        [join(root, '.agents', 'skills', 'academic-cv-builder', 'SKILL.md'), '---\nname: academic-cv-builder\ndescription: Format academic CVs with publications and grants\n---\n# Academic CV Builder\n'],
        [join(fakeHome, '.gemini', 'antigravity', 'builtin', 'skills', 'antigravity_guide', 'SKILL.md'), '---\nname: antigravity-guide\ndescription: Guide for Google Antigravity CLI and customizations\n---\n'],
        [join(xerxesSkillsDir, 'immortals-coordinator', 'SKILL.md'), '---\nname: immortals-coordinator\ndescription: Xerxes native Immortals coordinator\n---\n# Immortals Coordinator\n'],
        [join(xerxesSkillsDir, 'immortals-monitor', 'SKILL.md'), '---\nname: immortals-monitor\ndescription: Xerxes native Immortals monitor\n---\n# Immortals Monitor\n'],
      ] as const) {
        await mkdir(join(rel, '..'), { recursive: true })
        await writeFile(rel, body, 'utf8')
      }

      const runtime = new InMemoryDaemonRuntime(new AgentTurnRunner({ llm: unusedLlm(), model: '' }), { currentProjectDirectory: root, model: '', sessionDirectory: join(root, 'sessions') })
      const socketPath = join(root, 'agy-iso.sock')
      const server = new DaemonServer({ socketPath, projectDirectory: root, skillDirectory: xerxesSkillsDir, runtime, acpBridgeHost: makeHost(fakeHome), autoTitle: false, autoSnapshotTurns: false, eventJournal: { directory: join(root, 'events') } })
      await server.start()
      const client = await SocketDaemonClient.connect(socketPath)
      try {
        const sessionId = String((await client.call('initialize', { session_key: 'iso-s1', project_dir: root })).session_id)
        expect(await client.call('acp.catalog', { session_id: sessionId })).toEqual({ ok: true, connected: false, commands: [], skills: [], config_options: [] })
        const nativeLabelsBefore = ((await client.call('complete', { text: '/', session_key: 'iso-s1' })).completions as Array<{ label: string }>).map(c => c.label)
        for (const l of ['immortals', 'provider', 'immortals-coordinator']) expect(nativeLabelsBefore).toContain(l)

        expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity' })).ok).toBe(true)
        const acpCatalog = await client.call('acp.catalog', { session_id: sessionId })
        expect(acpCatalog).toMatchObject({
          ok: true, connected: true,
          binding: { agent_id: 'antigravity', agent_title: 'Antigravity ACP Server', agent_version: '1.5.14' },
          capabilities: {
            prompt: { image: true, audio: false, embedded_context: true },
            session: { load: true, resume: true, list: true, close: true, additional_directories: true },
            mcp: { http: false, sse: false },
            auth_methods: [{ id: 'oauth-personal', name: 'Log in with Google', description: 'Google sign-in' }],
            meta: { antigravity: { tier: true } },
          },
        })
        const catalogCommands = acpCatalog.commands as Array<Record<string, unknown>>
        const catalogSkills = acpCatalog.skills as Array<Record<string, unknown>>
        const catalogConfig = acpCatalog.config_options as Array<Record<string, unknown>>
        expect(catalogCommands.map(c => c.name)).toEqual(['goal', 'compact', 'plan', 'swarm', 'boost'])
        expect(catalogCommands.find(c => c.name === 'goal')?.input_hint).toBe('<goal>')
        expect(catalogSkills).toEqual([
          { name: 'academic-cv-builder', description: 'Format academic CVs with publications and grants', source: 'Workspace', path: join(root, '.agents', 'skills', 'academic-cv-builder', 'SKILL.md'), slash_command: '/academic-cv-builder' },
          { name: 'antigravity-guide', description: 'Guide for Google Antigravity CLI and customizations', source: 'Antigravity', path: join(fakeHome, '.gemini', 'antigravity', 'builtin', 'skills', 'antigravity_guide', 'SKILL.md'), slash_command: '/antigravity-guide' },
        ])
        expect(catalogConfig.some(o => o.id === 'grounding' && o.type === 'boolean' && o.current_value === true)).toBe(true)
        expect(catalogSkills.some(s => String(s.name).startsWith('immortals'))).toBe(false)

        const acpItems = (await client.call('complete', { text: '/', session_key: 'iso-s1' })).completions as Array<Record<string, unknown>>
        const acpLabels = acpItems.map(i => String(i.label))
        for (const allowed of ['goal', 'compact', 'plan', 'swarm', 'boost', 'academic-cv-builder', 'antigravity-guide', 'acp', 'new', 'clear', 'export']) expect(acpLabels).toContain(allowed)
        expect(acpItems.find(i => i.label === 'academic-cv-builder')).toMatchObject({ value: '/academic-cv-builder', kind: 'skill', source: 'Workspace' })
        expect(acpItems.find(i => i.label === 'swarm')).toMatchObject({ value: '/swarm', kind: 'command', source: 'Antigravity' })
        expect(acpItems.find(i => i.label === 'acp')).toMatchObject({ value: '/acp', kind: 'command', source: 'Xerxes host' })
        for (const forbidden of ['immortals', 'immortals-coordinator', 'immortals-monitor', 'provider', 'model', 'agents', 'memory', 'worktree', 'skills', 'skill', 'mcp', 'hooks', 'plugins', 'budget', 'channels', 'voice', 'btw', 'xerxes', 'forge']) {
          expect(acpLabels).not.toContain(forbidden)
        }
        expect((await client.call('complete', { text: '/skill ', session_key: 'iso-s1' })).completions).toEqual([])
        expect((await client.call('complete', { text: '/immortals', session_key: 'iso-s1' })).completions).toEqual([])

        const beforeUpdateIdx = client.frames.length
        sessUpdate(activeHarness!, 'agy-iso-1', {
          sessionUpdate: 'available_commands_update',
          availableCommands: [
            { name: 'goal', description: 'Run until goal finishes' }, { name: 'compact', description: 'Compact AGY conversation' },
            { name: 'plan', description: 'Plan carefully before executing' }, { name: 'swarm', description: 'Run an Antigravity swarm' },
            { name: 'boost', description: 'Invoke Boost orchestrator' }, { name: 'new', description: 'AGY native new command' },
            { name: 'academic-cv-builder', description: 'Format academic CVs with publications and grants' },
            { name: 'antigravity-guide', description: 'Guide for Google Antigravity CLI and customizations' },
          ],
        })
        await client.next(afterIdx(client.frames, beforeUpdateIdx, f => eventFrame('acp_status')(f) && Array.isArray((f.params?.payload?.binding as Record<string, unknown> | undefined)?.available_commands) && ((f.params?.payload?.binding as Record<string, unknown>).available_commands as Array<{ name: string }>).some(c => c.name === 'new')))
        const newMatches = ((await client.call('complete', { text: '/new', session_key: 'iso-s1' })).completions as Array<Record<string, unknown>>).filter(c => c.label === 'new')
        expect(newMatches).toHaveLength(1)
        expect(newMatches[0]?.source).toBe('Antigravity')

        const cmds = ['/compact', '/goal finish tests', '/swarm audit modules', '/plan design auth', '/boost speed up build', '/academic-cv-builder draft my CV']
        for (const cmd of cmds) {
          const beforeIdx = client.frames.length
          expect(await client.call('slash', { command: cmd })).toMatchObject({ ok: true, forwarded_to_acp: true, agent_id: 'antigravity', command: cmd })
          await client.next(afterIdx(client.frames, beforeIdx, eventFrame('turn_end')))
        }
        expect(receivedAcpPrompts).toEqual(cmds)

        const blockedNativeSkill = await client.call('slash', { command: '/immortals-coordinator run' })
        expect(blockedNativeSkill.ok).toBe(false)
        expect(String(blockedNativeSkill.error)).toContain('not available in Antigravity')

        const acpStatusSlash = await client.call('slash', { command: '/acp status' })
        expect(acpStatusSlash.ok).toBe(true)
        for (const s of ['Antigravity v1.5.14', '6 commands · 2 skills · 4 config options', 'Capabilities: prompt[images, embedded-context]']) expect(String(acpStatusSlash.text)).toContain(s)
        const acpCatalogSlash = await client.call('slash', { command: '/acp catalog' })
        expect(acpCatalogSlash.ok).toBe(true)
        expect(String(acpCatalogSlash.text)).toContain('/academic-cv-builder [Workspace]')
        expect(String(acpCatalogSlash.text)).toContain('/antigravity-guide [Antigravity]')

        const gw = new GatewayClient({ projectDir: root, externalSocketPath: socketPath, sessionKey: 'iso-s1' })
        await gw.start()
        try {
          const gwCatalog = await gw.acpCatalog({ session_id: sessionId })
          expect(gwCatalog.ok).toBe(true)
          expect(gwCatalog.connected).toBe(true)
          expect(gwCatalog.skills.map(s => s.name)).toEqual(['academic-cv-builder', 'antigravity-guide'])
          expect(gwCatalog.commands.map(c => c.name)).toContain('swarm')
          expect(gwCatalog.capabilities?.session.additional_directories).toBe(true)
        } finally { gw.close() }

        const adaptedStatus = adaptDaemonEvent('acp_status', { session_id: sessionId, binding: acpCatalog.binding as Record<string, unknown> })
        expect(adaptedStatus.find(e => e.type === 'session.info')?.payload).toMatchObject({ skills: { Antigravity: ['academic-cv-builder', 'antigravity-guide'] } })
        expect(String((adaptedStatus.find(e => e.type === 'status.update')?.payload as Record<string, unknown>).text)).toContain('2 skills · 5 cmds')

        expect(await client.call('acp.disconnect', { session_id: sessionId })).toMatchObject({ ok: true, disconnected: true, binding: null })
        expect(await client.call('acp.catalog', { session_id: sessionId })).toEqual({ ok: true, connected: false, commands: [], skills: [], config_options: [] })
        const restoredLabels = ((await client.call('complete', { text: '/', session_key: 'iso-s1' })).completions as Array<{ label: string }>).map(c => c.label)
        for (const l of ['immortals', 'provider', 'skills', 'immortals-coordinator', 'immortals-monitor']) expect(restoredLabels).toContain(l)
        expect(restoredLabels).not.toContain('antigravity-guide')
        expect(((await client.call('complete', { text: '/skill ', session_key: 'iso-s1' })).completions as Array<{ label: string }>).map(c => c.label)).toContain('immortals-coordinator')
      } finally { client.close(); await server.stop() }
    })
  })
})

describe('Antigravity ACP elicitation/create (ask_question) end-to-end', () => {
  test('parses single-select, multi-select, companion _other fields, comma-containing titles, Skip decline, and generic JSON Schema types', () => {
    const req = parseElicitationRequest({
      sessionId: 'agy-elicit-1', toolCallId: 'call_ask_1', mode: 'form', message: 'The agent has 3 questions.',
      requestedSchema: {
        type: 'object',
        properties: {
          q1: { type: 'string', title: 'Which Xerxes agents should I design?', oneOf: [{ const: '1', title: '(Recommended) Core roster: Xerxes, Coder, Reviewer' }, { const: '2', title: 'Preview roster only' }] },
          q1_other: { type: 'string', title: 'Other', description: 'Optional free-form answer to: Which Xerxes agents should I design?' },
          q2: { type: 'array', title: 'Languages?', items: { anyOf: [{ const: '1', title: 'TypeScript' }, { const: '2', title: 'Rust' }, { const: '3', title: 'Go' }] } },
          q2_other: { type: 'string', title: 'Other', description: 'Optional free-form answer to: Languages?' },
          q3: { type: 'string', title: 'Theme?', oneOf: [{ const: '1', title: 'Dark' }, { const: '2', title: 'Light' }] },
          q3_other: { type: 'string', title: 'Other', description: 'Optional free-form answer to: Theme?' },
          confirm: { type: 'boolean', title: 'Proceed with edits?' },
          retries: { type: 'integer', title: 'Retry count' },
          strict_env: { type: 'string', title: 'Environment', enum: ['dev', 'prod'], enumNames: ['Development', 'Production'] },
        },
      },
    })
    const specs = elicitationToQuestionItems(req)
    expect(specs.map(s => s.id)).toEqual(['q1', 'q2', 'q3', 'confirm', 'retries', 'strict_env'])
    expect(specs[0]).toMatchObject({ id: 'q1', question: 'Which Xerxes agents should I design?', options: ['(Recommended) Core roster: Xerxes, Coder, Reviewer', 'Preview roster only'], allowFreeform: true, multiSelect: false, otherFieldKey: 'q1_other' })
    expect(specs[1]).toMatchObject({ id: 'q2', question: 'Languages?', options: ['TypeScript', 'Rust', 'Go'], allowFreeform: true, multiSelect: true, otherFieldKey: 'q2_other' })
    expect(specs[3]).toMatchObject({ id: 'confirm', options: ['Yes', 'No'], allowFreeform: false })
    expect(specs[4]).toMatchObject({ id: 'retries', options: [], allowFreeform: true })
    expect(specs[5]).toMatchObject({ id: 'strict_env', options: ['Development', 'Production'], allowFreeform: false })

    const accepted = buildElicitationResponseFromAnswers(specs, { q1: '(Recommended) Core roster: Xerxes, Coder, Reviewer', q2: 'TypeScript\nGo\nZig', q3: 'Custom magenta', confirm: 'Yes', retries: '3', strict_env: 'Production' })
    expect(accepted).toEqual({ action: 'accept', content: { q1: '1', q2: ['1', '3'], q2_other: 'Zig', q3_other: 'Custom magenta', confirm: true, retries: 3, strict_env: 'prod' } })
    expect(formatElicitationAnswersSummary(specs, accepted)).toContain('Languages? -> TypeScript, Go, Zig')
    expect(formatElicitationAnswersSummary(specs, accepted)).toContain('Theme? -> Custom magenta')
    expect(buildElicitationResponseFromAnswers(specs, { q2: ['Rust', 'Go'] })).toEqual({ action: 'accept', content: { q2: ['2', '3'] } })

    const skipped = buildElicitationResponseFromAnswers(specs.slice(0, 3), { q1: 'Skipped', q2: 'Skipped', q3: 'Skipped' })
    expect(skipped).toEqual({ action: 'decline' })
    expect(formatElicitationAnswersSummary(specs.slice(0, 3), skipped)).toBe('User skipped.')
    expect(elicitationToQuestionItems(parseElicitationRequest({ sessionId: 'agy-elicit-1', mode: 'url', url: 'https://example.com/auth', message: 'Sign in' }))).toEqual([])
  })

  test('AcpStdioClient advertises elicitation.form only when configured and answers elicitation/create JSON-RPC requests', async () => {
    const noHandlerHarness = createInMemoryAcpTransport((f, h) => { if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1 }) })
    const noHandlerClient = new AcpStdioClient({ command: 'fake-agy', transport: noHandlerHarness.transport })
    await noHandlerClient.initialize()
    expect(((noHandlerHarness.receivedFrames[0] as Record<string, Record<string, unknown>>).params?.clientCapabilities as Record<string, unknown>)?.elicitation).toBeUndefined()
    noHandlerHarness.pushAgentFrame({ jsonrpc: '2.0', id: 'elicit-err-1', method: 'elicitation/create', params: { sessionId: 's1', mode: 'form', message: 'Q?', requestedSchema: { type: 'object', properties: {} } } })
    await waitUntil(() => noHandlerHarness.receivedFrames.some(f => f.id === 'elicit-err-1'))
    expect(noHandlerHarness.receivedFrames.find(f => f.id === 'elicit-err-1')).toMatchObject({ error: { code: -32601 } })
    await noHandlerClient.dispose()

    const withHandlerHarness = createInMemoryAcpTransport((f, h) => { if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1 }) })
    const withHandlerClient = new AcpStdioClient({
      command: 'fake-agy', transport: withHandlerHarness.transport,
      handlers: { createElicitation: req => ({ action: 'accept', content: { q1: req.fields[0]?.oneOf?.[1]?.const ?? '1' } }) },
    })
    await withHandlerClient.initialize()
    expect(withHandlerHarness.receivedFrames[0]).toMatchObject({ method: 'initialize', params: { clientCapabilities: { elicitation: { form: {} } } } })
    withHandlerHarness.pushAgentFrame({
      jsonrpc: '2.0', id: 'elicit-ok-1', method: 'elicitation/create',
      params: { sessionId: 's1', toolCallId: 'tc-ask-1', mode: 'form', message: 'The agent has a question.', requestedSchema: { type: 'object', properties: { q1: { type: 'string', title: 'Favorite color?', oneOf: [{ const: '1', title: '(Recommended) Blue' }, { const: '2', title: 'Green' }] } } } },
    })
    await waitUntil(() => withHandlerHarness.receivedFrames.some(f => f.id === 'elicit-ok-1'))
    expect(withHandlerHarness.receivedFrames.find(f => f.id === 'elicit-ok-1')).toEqual({ jsonrpc: '2.0', id: 'elicit-ok-1', result: { action: 'accept', content: { q1: '2' } } })
    await withHandlerClient.dispose()
  })

  test('DaemonServer bridges ACP ask_question elicitation/create to question_request/question_response (multi-question, multi-select, Other, Skip, and cancel)', async () => {
    const elicitationResults: Array<Record<string, unknown>> = []
    let activePromptId: unknown, activeToolCallId = ''
    const activeSid = 'agy-elicit-sess'

    const bridgeHost = new DaemonAcpBridgeHost({
      discoverAgents: () => AGY_TEST_AGENTS,
      createAcpClient: opts => {
        const harness = createInMemoryAcpTransport((f, h) => {
          if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1, agentInfo: { name: 'Antigravity ACP Server', version: '1.5.14' }, agentCapabilities: { promptCapabilities: { image: true, embeddedContext: true }, sessionCapabilities: { close: {} } } })
          else if (f.method === 'session/new') rpcOk(h, f.id, { sessionId: activeSid })
          else if (f.method === 'session/close') rpcOk(h, f.id, {})
          else if (f.method === 'session/cancel') setTimeout(() => rpcOk(h, activePromptId, { stopReason: 'cancelled' }), 10)
          else if (f.method === 'session/prompt') {
            activePromptId = f.id
            const text = extractAcpPromptText(f.params as Record<string, unknown>)
            if (text.includes('MULTI_Q')) {
              activeToolCallId = 'call_ask_multi'
              sessUpdate(h, activeSid, { sessionUpdate: 'tool_call', toolCallId: activeToolCallId, name: 'ask_question', status: 'in_progress', kind: 'other', title: 'Run ask_question', rawInput: { questions: [{ question: 'Favorite color?' }] } })
              sessUpdate(h, activeSid, { sessionUpdate: 'tool_call_update', toolCallId: activeToolCallId, name: 'ask_question', status: 'pending' })
              h.pushAgentFrame({
                jsonrpc: '2.0', id: 'elicit-multi', method: 'elicitation/create',
                params: {
                  sessionId: activeSid, toolCallId: activeToolCallId, mode: 'form', message: 'The agent has 3 questions.',
                  requestedSchema: {
                    type: 'object',
                    properties: {
                      q1: { type: 'string', title: 'Which roster?', oneOf: [{ const: '1', title: '(Recommended) Core roster: Xerxes, Coder, Reviewer' }, { const: '2', title: 'Preview only' }] },
                      q1_other: { type: 'string', title: 'Other' },
                      q2: { type: 'array', title: 'Languages?', items: { anyOf: [{ const: '1', title: 'TypeScript' }, { const: '2', title: 'Rust' }, { const: '3', title: 'Go' }] } },
                      q2_other: { type: 'string', title: 'Other' },
                      q3: { type: 'string', title: 'Theme?', oneOf: [{ const: '1', title: 'Dark' }, { const: '2', title: 'Light' }] },
                      q3_other: { type: 'string', title: 'Other' },
                    },
                  },
                },
              })
            } else if (text.includes('SKIP_Q') || text.includes('CANCEL_Q')) {
              activeToolCallId = text.includes('SKIP_Q') ? 'call_ask_skip' : 'call_ask_cancel'
              sessUpdate(h, activeSid, { sessionUpdate: 'tool_call', toolCallId: activeToolCallId, name: 'ask_question', status: 'in_progress' })
              h.pushAgentFrame({
                jsonrpc: '2.0', id: text.includes('SKIP_Q') ? 'elicit-skip' : 'elicit-cancel', method: 'elicitation/create',
                params: { sessionId: activeSid, toolCallId: activeToolCallId, mode: 'form', message: 'The agent has a question.', requestedSchema: { type: 'object', properties: { q1: { type: 'string', title: 'Pick A or B?', oneOf: [{ const: '1', title: 'A' }, { const: '2', title: 'B' }] }, q1_other: { type: 'string', title: 'Other' } } } },
              })
            }
          } else if (typeof f.id === 'string' && f.id.startsWith('elicit-')) {
            const res = (f.result ?? {}) as Record<string, unknown>
            elicitationResults.push({ id: f.id, ...res })
            if (f.id === 'elicit-cancel') return
            sessUpdate(h, activeSid, { sessionUpdate: 'tool_call_update', toolCallId: activeToolCallId, name: 'ask_question', status: 'completed' })
            sessUpdate(h, activeSid, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: res.action === 'decline' ? 'Skipped noted.' : `Received ${JSON.stringify(res.content)}` } })
            rpcOk(h, activePromptId, { stopReason: 'end_turn' })
          }
        })
        return new AcpStdioClient({ ...opts, transport: harness.transport })
      },
    })

    await withInMemAgyDaemon('xrx-agy-elicit-e2e-', { bridgeHost, runtimeOptions: { permissionMode: 'accept-all' } }, async ({ client, dir, connectClient }) => {
      const sessionId = String((await client.call('initialize', { session_key: 'elicit-s1', project_dir: dir, session_owned_turns: true })).session_id)
      expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity', cwd: dir })).ok).toBe(true)

      await client.call('turn.submit', { text: 'MULTI_Q', session_key: 'elicit-s1' })
      const qPayload = (await client.next(eventFrame('question_request'))).params!.payload!
      const qRequestId = String(qPayload.id)
      expect(qPayload.tool_call_id).toBe('call_ask_multi')
      expect(qPayload.questions).toEqual([
        { id: 'q1', question: 'Which roster?', options: ['(Recommended) Core roster: Xerxes, Coder, Reviewer', 'Preview only'], allow_free_form: true, placeholder: 'Other' },
        { id: 'q2', question: 'Languages?', options: ['TypeScript', 'Rust', 'Go'], allow_free_form: true, multi_select: true, placeholder: 'Other' },
        { id: 'q3', question: 'Theme?', options: ['Dark', 'Light'], allow_free_form: true, placeholder: 'Other' },
      ])

      const observer = connectClient('elicit-obs')
      const obsInit = await observer.call('initialize', { session_key: 'elicit-s1', project_dir: dir, session_owned_turns: true })
      expect((obsInit.pending_interactions as Array<{ type: string; payload: { id: string } }>).some(i => i.type === 'question_request' && i.payload.id === qRequestId)).toBe(true)
      observer.close()

      expect((await client.call('question_response', { request_id: qRequestId, answers: {} })).ok).toBe(false)
      expect((await client.call('question_response', { request_id: qRequestId, answers: { q1: '(Recommended) Core roster: Xerxes, Coder, Reviewer', q2: 'TypeScript\nGo', q3: 'Custom magenta' } })).ok).toBe(true)
      await client.next(eventFrame('turn_end'))
      await waitUntil(() => !bridgeHost.hasActiveTurn(sessionId))
      expect(elicitationResults[0]).toEqual({ id: 'elicit-multi', action: 'accept', content: { q1: '1', q2: ['1', '3'], q3_other: 'Custom magenta' } })

      const askToolResult = client.frames.find(f => eventFrame('tool_result')(f) && f.params?.payload?.tool_call_id === 'call_ask_multi')
      expect(askToolResult?.params?.payload).toMatchObject({ name: 'ask_question', permitted: true })
      expect(askToolResult?.params?.payload?.error).toBeUndefined()
      expect(String(askToolResult?.params?.payload?.return_value)).toContain('Languages? -> TypeScript, Go')
      expect(String(askToolResult?.params?.payload?.return_value)).toContain('Theme? -> Custom magenta')

      const beforeSkipIdx = client.frames.length
      await client.call('turn.submit', { text: 'SKIP_Q', session_key: 'elicit-s1' })
      const skipReq = await client.next(afterIdx(client.frames, beforeSkipIdx, eventFrame('question_request')))
      expect((await client.call('question_response', { request_id: String(skipReq.params!.payload!.id), answers: { q1: 'Skipped' } })).ok).toBe(true)
      await client.next(afterIdx(client.frames, beforeSkipIdx, eventFrame('turn_end')))
      await waitUntil(() => !bridgeHost.hasActiveTurn(sessionId))
      expect(elicitationResults[1]).toEqual({ id: 'elicit-skip', action: 'decline' })

      const beforeCancelIdx = client.frames.length
      await client.call('turn.submit', { text: 'CANCEL_Q', session_key: 'elicit-s1' })
      await client.next(afterIdx(client.frames, beforeCancelIdx, eventFrame('question_request')))
      await client.call('cancel', { session_key: 'elicit-s1' })
      const cancelEnd = await client.next(afterIdx(client.frames, beforeCancelIdx, eventFrame('turn_end')))
      expect(cancelEnd.params?.payload?.cancelled).toBe(true)
      expect(elicitationResults[2]).toEqual({ id: 'elicit-cancel', action: 'cancel' })
    })
  })
})

describe('Antigravity ACP Turbo mode, Auto sync, resume restoration & mid-turn unlock', () => {
  test('augmentModesWithHostTurbo places Turbo right after Auto, skips agents with native bypass/turbo, and preserves empty lists', () => {
    expect(augmentModesWithHostTurbo([])).toEqual([])
    const agyModes = augmentModesWithHostTurbo([{ id: 'default', name: 'Default' }, { id: 'accept-edits', name: 'Accept edits' }, { id: 'auto', name: 'Auto' }, { id: 'plan', name: 'Plan' }])
    expect(agyModes.map(m => m.id)).toEqual(['default', 'accept-edits', 'auto', 'turbo', 'plan'])
    expect(agyModes[3]).toEqual({ id: 'turbo', name: 'Turbo', description: 'Run all commands without restrictions.' })
    expect(augmentModesWithHostTurbo([{ id: 'default', name: 'Default' }, { id: 'bypassPermissions', name: 'Bypass permissions' }]).map(m => m.id)).toEqual(['default', 'bypassPermissions'])
  })

  test('exposes Turbo after Auto, maps Turbo->auto on AGY, survives live auto updates & model switches, auto-approves immediately (including mid-turn), restores mode across session/resume, and restores prompts when leaving Turbo', async () => {
    let spawnCount = 0, activeModel = 'gemini-4-carbon', activeThought = 'medium', activeMode = 'default'
    let activeHarness: InMemoryAcpHarness | undefined
    const setConfigCalls: Array<{ configId: string; value: string }> = []
    const permissionOutcomes: Array<{ id: string; optionId?: string; outcome?: string }> = []

    const bridgeHost = new DaemonAcpBridgeHost({
      discoverAgents: () => AGY_TEST_AGENTS,
      createAcpClient: opts => {
        spawnCount += 1
        let pendingPromptId: unknown, activeSid = `agy-turbo-${spawnCount}`, step = 0
        const harness = createInMemoryAcpTransport((f, h) => {
          if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1, agentInfo: { name: 'Antigravity ACP Server', version: '1.5.14' }, agentCapabilities: { loadSession: true, promptCapabilities: { image: true, embeddedContext: true }, sessionCapabilities: { resume: {}, close: {}, load: {} } } })
          else if (f.method === 'session/new' || f.method === 'session/resume') {
            activeSid = f.method === 'session/resume' ? String((f.params as Record<string, unknown>).sessionId) : `agy-turbo-${spawnCount}`
            activeMode = 'default'
            rpcOk(h, f.id, {
              sessionId: activeSid,
              modes: { currentModeId: activeMode, availableModes: [{ id: 'default', name: 'Default' }, { id: 'accept-edits', name: 'Accept edits' }, { id: 'auto', name: 'Auto' }, { id: 'plan', name: 'Plan' }] },
              configOptions: makeAgyConfigOptions(activeModel, activeThought, activeMode),
            })
          } else if (f.method === 'session/set_config_option') {
            const p = f.params as Record<string, unknown>, configId = String(p.configId ?? ''), value = String(p.value ?? '')
            setConfigCalls.push({ configId, value })
            if (configId === 'mode' && value === 'turbo') { rpcErr(h, f.id, -32602, 'Unknown mode: turbo'); return }
            if (configId === 'model') activeModel = value
            else if (configId === 'thought_level') activeThought = value
            else if (configId === 'mode') activeMode = value
            rpcOk(h, f.id, { configOptions: makeAgyConfigOptions(activeModel, activeThought, activeMode) })
          } else if (f.method === 'session/close') rpcOk(h, f.id, {})
          else if (f.method === 'session/prompt') {
            pendingPromptId = f.id
            const text = extractAcpPromptText(f.params as Record<string, unknown>)
            sessUpdate(h, activeSid, { sessionUpdate: 'current_mode_update', currentModeId: activeMode })
            sessUpdate(h, activeSid, { sessionUpdate: 'config_option_update', configOptions: makeAgyConfigOptions(activeModel, activeThought, activeMode) })
            step = 1
            const permId = text.includes('MIDTURN_UNLOCK') ? 'perm-mid-1' : `perm-run-${spawnCount}-${text.slice(0, 8)}`
            h.pushAgentFrame({
              jsonrpc: '2.0', id: permId, method: 'session/request_permission',
              params: {
                sessionId: activeSid,
                toolCall: { toolCallId: `tc-${permId}`, name: 'run_command', title: 'wc -l README.md | sort -rn', kind: 'execute', rawInput: { CommandLine: 'wc -l README.md | sort -rn', WaitMsBeforeAsync: 5000, toolSummary: 'Count README lines' } },
                options: [{ optionId: 'allow', name: 'Allow', kind: 'allow_once' }, { optionId: 'deny', name: 'Deny', kind: 'reject_once' }],
              },
            })
          } else if (typeof f.id === 'string' && f.id.startsWith('perm-')) {
            const outcome = (f.result as Record<string, unknown> | undefined)?.outcome as Record<string, unknown> | undefined
            permissionOutcomes.push({ id: f.id, ...(typeof outcome?.outcome === 'string' ? { outcome: outcome.outcome } : {}), ...(typeof outcome?.optionId === 'string' ? { optionId: outcome.optionId } : {}) })
            if (f.id === 'perm-mid-1' && step === 1) {
              step = 2
              h.pushAgentFrame({
                jsonrpc: '2.0', id: 'perm-mid-2', method: 'session/request_permission',
                params: { sessionId: activeSid, toolCall: { toolCallId: 'tc-mid-2', name: 'run_command', title: 'echo step2', kind: 'execute', rawInput: { CommandLine: 'echo step2' } }, options: [{ optionId: 'allow', name: 'Allow', kind: 'allow_once' }, { optionId: 'deny', name: 'Deny', kind: 'reject_once' }] },
              })
              return
            }
            sessUpdate(h, activeSid, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'DONE' } })
            rpcOk(h, pendingPromptId, { stopReason: 'end_turn' })
          }
        })
        activeHarness = harness
        return new AcpStdioClient({ ...opts, transport: harness.transport })
      },
    })

    await withInMemAgyDaemon('xrx-agy-turbo-', { bridgeHost, runtimeOptions: { permissionMode: 'accept-all' } }, async ({ client, dir }) => {
      const sessionId = String((await client.call('initialize', { session_key: 'turbo-s1', project_dir: dir, session_owned_turns: true })).session_id)
      setConfigCalls.length = 0
      const conn = await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity', cwd: dir })
      expect(conn.ok).toBe(true)
      const initialBinding = conn.binding as Record<string, unknown>
      expect(initialBinding).toMatchObject({ current_mode: 'turbo', current_mode_name: 'Turbo' })
      expect(setConfigCalls).toEqual([{ configId: 'mode', value: 'auto' }])
      expect((initialBinding.modes as Array<{ id: string }>).map(m => m.id)).toEqual(['default', 'accept-edits', 'auto', 'turbo', 'plan'])
      const modeConfig = (initialBinding.config_options as Array<{ id: string; current_value: string; options: Array<{ value: string }> }>).find(o => o.id === 'mode')
      expect(modeConfig?.current_value).toBe('turbo')
      expect(modeConfig?.options.map(o => o.value)).toEqual(['default', 'accept-edits', 'auto', 'turbo', 'plan'])
      expect(((await client.call('complete', { text: '/acp mode tu', session_key: 'turbo-s1' })).completions as Array<{ label: string }>).map(c => c.label)).toEqual(['turbo'])

      await client.call('acp.set_mode', { session_id: sessionId, mode_id: 'default' })
      setConfigCalls.length = 0
      const setTurbo = await client.call('acp.set_mode', { session_id: sessionId, mode_id: 'turbo' })
      expect(setTurbo).toMatchObject({ ok: true, binding: { current_mode: 'turbo', current_mode_name: 'Turbo' } })
      expect(setConfigCalls).toEqual([{ configId: 'mode', value: 'auto' }])
      expect(((setTurbo.binding as Record<string, unknown>).config_options as Array<{ id: string; current_value: string }>).find(o => o.id === 'mode')?.current_value).toBe('turbo')

      expect(await client.call('acp.set_model', { session_id: sessionId, model_id: 'gemini-4-neon' })).toMatchObject({ ok: true, binding: { current_model: 'gemini-4-neon', current_mode: 'turbo', current_mode_name: 'Turbo' } })

      const beforeTurboTurnIdx = client.frames.length
      await client.call('turn.submit', { session_key: 'turbo-s1', text: 'TURBO_RUN' })
      await client.next(afterIdx(client.frames, beforeTurboTurnIdx, eventFrame('turn_end')))
      expect(client.frames.slice(beforeTurboTurnIdx).filter(eventFrame('approval_request'))).toHaveLength(0)
      expect(permissionOutcomes.at(-1)).toMatchObject({ outcome: 'selected', optionId: 'allow' })
      expect(bridgeHost.getBinding(sessionId)?.current_mode).toBe('turbo')

      const beforeCrashIdx = client.frames.length
      activeHarness!.terminate(1)
      await client.next(afterIdx(client.frames, beforeCrashIdx, f => eventFrame('acp_status')(f) && (f.params?.payload?.binding as Record<string, unknown> | undefined)?.connected === false))
      setConfigCalls.length = 0
      expect(await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity', resume_session_id: 'agy-turbo-1' })).toMatchObject({ ok: true, binding: { external_session_id: 'agy-turbo-1', current_mode: 'turbo', current_mode_name: 'Turbo' } })
      expect(setConfigCalls).toEqual([{ configId: 'mode', value: 'auto' }])

      setConfigCalls.length = 0
      expect(await client.call('acp.set_config_option', { session_id: sessionId, config_id: 'mode', value: 'auto' })).toMatchObject({ ok: true, binding: { current_mode: 'auto', current_mode_name: 'Auto' } })
      expect(setConfigCalls).toEqual([{ configId: 'mode', value: 'auto' }])

      const beforeAutoTurnIdx = client.frames.length
      await client.call('turn.submit', { session_key: 'turbo-s1', text: 'AUTO_PROMPT_CHECK' })
      const autoAppr = await client.next(afterIdx(client.frames, beforeAutoTurnIdx, eventFrame('approval_request')))
      await client.call('permission_response', { request_id: String(autoAppr.params!.payload!.request_id), response: 'approve' })
      await client.next(afterIdx(client.frames, beforeAutoTurnIdx, eventFrame('turn_end')))

      const beforeCrash2Idx = client.frames.length
      activeHarness!.terminate(1)
      await client.next(afterIdx(client.frames, beforeCrash2Idx, f => eventFrame('acp_status')(f) && (f.params?.payload?.binding as Record<string, unknown> | undefined)?.connected === false))
      setConfigCalls.length = 0
      expect(await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity', resume_session_id: 'agy-turbo-1' })).toMatchObject({ ok: true, binding: { current_mode: 'auto', current_mode_name: 'Auto' } })
      expect(setConfigCalls).toEqual([{ configId: 'mode', value: 'auto' }])

      await client.call('acp.set_mode', { session_id: sessionId, mode_id: 'default' })
      const beforeMidIdx = client.frames.length
      await client.call('turn.submit', { session_key: 'turbo-s1', text: 'MIDTURN_UNLOCK' })
      await client.next(afterIdx(client.frames, beforeMidIdx, eventFrame('approval_request')))
      const slashTurbo = await client.call('slash', { command: '/acp mode turbo' })
      expect(slashTurbo.ok).toBe(true)
      expect(String(slashTurbo.text)).toContain('Turbo')
      await client.next(afterIdx(client.frames, beforeMidIdx, eventFrame('turn_end')))
      expect(client.frames.slice(beforeMidIdx).filter(eventFrame('approval_request'))).toHaveLength(1)
      expect(client.frames.slice(beforeMidIdx).some(eventFrame('approval_response'))).toBe(true)
    })
  })

  test('Antigravity subprocess env strips private vars of a parent agy sandbox but never touches SSH session vars or retries sign-in', async () => {
    const seenOuterEnvs: Array<Readonly<Record<string, string | undefined>> | undefined> = []
    const outerHost = new DaemonAcpBridgeHost({
      discoverAgents: () => AGY_TEST_AGENTS,
      env: { PATH: '/usr/bin:/bin', SSH_CONNECTION: '127.0.0.1 12345 127.0.0.1 22', SSH_AUTH_SOCK: '/tmp/ssh-agent.sock', AGY_ACP_FORCE_FILE_STORAGE: '1', ANTIGRAVITY_APP_DATA_DIR: '/tmp/outer-host/antigravity-acp', ANTIGRAVITY_CSRF_TOKEN: 'outer-csrf', GEMINI_HOME: '/tmp/outer-host', GEMINI_API_KEY: 'test-gemini-key' },
      createAcpClient: opts => {
        seenOuterEnvs.push(opts.env)
        const h = createInMemoryAcpTransport((f, harness) => {
          if (f.method === 'initialize') rpcOk(harness, f.id, { protocolVersion: 1 })
          else if (f.method === 'session/new') rpcOk(harness, f.id, { sessionId: 'agy-outer-1' })
        })
        return new AcpStdioClient({ ...opts, transport: h.transport })
      },
    })
    expect((await outerHost.connect({ sessionId: 'outer-1', agentId: 'antigravity', cwd: '/tmp' })).ok).toBe(true)
    expect(seenOuterEnvs).toHaveLength(1)
    for (const k of ['AGY_ACP_FORCE_FILE_STORAGE', 'ANTIGRAVITY_APP_DATA_DIR', 'ANTIGRAVITY_CSRF_TOKEN', 'GEMINI_HOME']) expect(seenOuterEnvs[0]?.[k]).toBeUndefined()
    expect(seenOuterEnvs[0]?.SSH_CONNECTION).toBe('127.0.0.1 12345 127.0.0.1 22')
    expect(seenOuterEnvs[0]?.SSH_AUTH_SOCK).toBe('/tmp/ssh-agent.sock')
    expect(seenOuterEnvs[0]?.GEMINI_API_KEY).toBe('test-gemini-key')
    await outerHost.disposeAll()

    const sshEnvs: Array<Readonly<Record<string, string | undefined>> | undefined> = []
    const sshHost = new DaemonAcpBridgeHost({
      discoverAgents: () => AGY_TEST_AGENTS,
      env: { PATH: '/usr/bin:/bin', SSH_CONNECTION: '10.0.0.1 54321 10.0.0.2 22' },
      createAcpClient: opts => {
        sshEnvs.push(opts.env)
        const h = createInMemoryAcpTransport((f, harness) => {
          if (f.method === 'initialize') rpcOk(harness, f.id, { protocolVersion: 1 })
          else if (f.method === 'session/new') rpcErr(harness, f.id, -32000, 'Authentication required')
        })
        return new AcpStdioClient({ ...opts, transport: h.transport })
      },
    })
    const sshRes = await sshHost.connect({ sessionId: 'ssh-no-retry-1', agentId: 'antigravity', cwd: '/tmp' })
    expect(sshRes.ok).toBe(false)
    expect(sshEnvs).toHaveLength(1)
    expect(sshEnvs[0]?.SSH_CONNECTION).toBe('10.0.0.1 54321 10.0.0.2 22')
    if (!sshRes.ok) { expect(sshRes.error).toContain('agy acp --login'); expect(sshRes.install_hint).toBeUndefined() }
  })
})

describe('Disconnect & SSH survival for external ACP (agy) and leased turns', () => {
  test('external ACP (agy) survives probe disconnects, client drops, lease expiry, pending approvals, and headless completion; refuses idle restart; reattaches via session.open and initialize', async () => {
    const acpPid = 424242
    let harnessRef: InMemoryAcpHarness | undefined
    let releaseHeadlessTurn: (() => void) | undefined
    let approvalPromptId: unknown, approvalSessionId = '', rootDir = ''

    const bridgeHost = new DaemonAcpBridgeHost({
      discoverAgents: () => AGY_TEST_AGENTS,
      createAcpClient: opts => {
        harnessRef = createInMemoryAcpTransport((f, h) => {
          if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1, agentInfo: { name: 'Antigravity ACP Server', version: '1.5.14' }, agentCapabilities: { promptCapabilities: { image: true, embeddedContext: true }, sessionCapabilities: { resume: {}, close: {} } } })
          else if (f.method === 'session/new') rpcOk(h, f.id, { sessionId: 'agy-survive-1', configOptions: makeAgyConfigOptions('gemini-4-carbon', 'medium', 'default') })
          else if (f.method === 'session/set_config_option') {
            const p = f.params as Record<string, unknown>
            rpcOk(h, f.id, { configOptions: makeAgyConfigOptions('gemini-4-carbon', 'medium', p.configId === 'mode' && typeof p.value === 'string' ? p.value : 'default') })
          } else if (f.method === 'session/close') rpcOk(h, f.id, {})
          else if (f.method === 'session/prompt') {
            const params = f.params as Record<string, unknown>, sid = String(params.sessionId), text = extractAcpPromptText(params)
            if (text.includes('APPROVAL_ACROSS_DISCONNECT')) {
              approvalPromptId = f.id; approvalSessionId = sid
              sessUpdate(h, sid, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Preparing edit...' } })
              h.pushAgentFrame({
                jsonrpc: '2.0', id: 'perm-disconnect-1', method: 'session/request_permission',
                params: { sessionId: sid, toolCall: { toolCallId: 'tc-perm-disconnect', title: 'Edit notes.ts', kind: 'edit', rawInput: { Path: join(rootDir, 'notes.ts') } }, options: [{ optionId: 'allow_once', name: 'Allow once', kind: 'allow_once' }, { optionId: 'reject_once', name: 'Reject', kind: 'reject_once' }] },
              })
            } else if (text.includes('HEADLESS_COMPLETE')) {
              const headlessPromptId = f.id
              sessUpdate(h, sid, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Started headless work...' } })
              releaseHeadlessTurn = () => {
                sessUpdate(h, sid, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: ' Finished completely headless!' } })
                rpcOk(h, headlessPromptId, { stopReason: 'end_turn' })
              }
            }
          } else if (f.id === 'perm-disconnect-1' && f.result) {
            sessUpdate(h, approvalSessionId, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: ' Edit approved and applied!' } })
            rpcOk(h, approvalPromptId, { stopReason: 'end_turn' })
          }
        })
        return new AcpStdioClient({ ...opts, transport: { ...harnessRef.transport, pid: acpPid } })
      },
    })

    await withInMemAgyDaemon('xrx-agy-disconnect-', { bridgeHost, model: 'unused-native', serverOptions: { connectionLeaseGraceMs: 30 } }, async ({ dir, server, connectClient }) => {
      rootDir = dir
      const client1 = connectClient('desktop-slot-1')
      const sessionId = String((await client1.call('initialize', { session_key: 'desktop-slot-1', project_dir: dir })).session_id)
      expect((await client1.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity', cwd: dir, mode_id: 'default' })).ok).toBe(true)
      expect(server.activeAcpProcessPids().has(acpPid)).toBe(true)

      const probe = connectClient('probe-1')
      expect((await probe.call('runtime.status')).ok).toBe(true)
      probe.close()
      await Bun.sleep(40)
      expect(bridgeHost.hasActiveBridge(sessionId)).toBe(true)
      expect(harnessRef!.killed()).toBe(false)

      client1.close()
      await Bun.sleep(40)
      expect(bridgeHost.hasActiveBridge(sessionId)).toBe(true)
      expect(harnessRef!.killed()).toBe(false)

      const client2 = connectClient('client-2')
      await client2.call('initialize', { resume_session_id: sessionId, project_dir: dir, session_owned_turns: true })
      await client2.call('connection.lease', {})
      expect((await client2.call('turn.submit', { text: 'APPROVAL_ACROSS_DISCONNECT' })).ok).toBe(true)
      const approvalId = String(((await client2.next(eventFrame('approval_request'), 5_000, 'client2 approval_request')).params?.payload as Record<string, unknown>).id)
      expect(approvalId).toBeTruthy()

      client2.close()
      await Bun.sleep(80)
      expect(bridgeHost.hasActiveBridge(sessionId)).toBe(true)
      expect(bridgeHost.hasActiveTurn(sessionId)).toBe(true)
      expect(harnessRef!.killed()).toBe(false)

      const probe2 = connectClient('probe-2')
      expect(await probe2.call('runtime.restart_if_idle', {})).toMatchObject({ ok: false, busy: true })
      probe2.close()

      const client3 = connectClient('client-3')
      const reopened = await client3.call('session.open', { session_key: sessionId, project_dir: dir })
      expect(reopened.ok).toBe(true)
      expect((reopened.session as Record<string, unknown>).acp_binding).toMatchObject({ connected: true })
      expect((reopened.pending_interactions as Array<{ type: string; payload: Record<string, unknown> }>).some(i => i.type === 'approval_request' && i.payload.id === approvalId)).toBe(true)

      expect((await client3.call('permission_response', { request_id: approvalId, response: 'approve' })).ok).toBe(true)
      expect(await client3.next(f => eventFrame('text_part')(f) && String((f.params?.payload as Record<string, unknown>).text ?? '').includes('Edit approved and applied!'), 5_000, 'client3 appliedChunk')).toBeDefined()
      await client3.next(eventFrame('turn_end'), 5_000, 'client3 turn_end')
      await waitUntil(() => !bridgeHost.hasActiveTurn(sessionId))

      expect((await client3.call('turn.submit', { text: 'HEADLESS_COMPLETE' })).ok).toBe(true)
      await client3.next(f => eventFrame('text_part')(f) && String((f.params?.payload as Record<string, unknown>).text ?? '').includes('Started headless work'), 5_000, 'client3 headless start')
      client3.close()
      await Bun.sleep(80)
      expect(bridgeHost.hasActiveTurn(sessionId)).toBe(true)

      releaseHeadlessTurn?.()
      await waitUntil(() => !bridgeHost.hasActiveTurn(sessionId))
      expect(bridgeHost.hasActiveTurn(sessionId)).toBe(false)
      expect(bridgeHost.hasActiveBridge(sessionId)).toBe(true)

      const client4 = connectClient('client-4')
      const hydrated = await client4.call('initialize', { resume_session_id: sessionId, project_dir: dir, history_limit: 100, session_owned_turns: true })
      expect(hydrated.ok).toBe(true)
      expect((hydrated.session as Record<string, unknown>).acp_binding).toMatchObject({ connected: true })
      expect(JSON.stringify(hydrated.session)).toContain('Finished completely headless!')
    })
  }, 15_000)

  test('leased client waiting on native approval across lease expiry promotes to session-owned, answers on reconnect, and releases turnOwners', async () => {
    const interactions = new DaemonInteractionBoard()
    let turnNumber = 0
    await withHomeTempDir('xrx-leased-approval-', async root => {
      await withInMemoryDaemon(async ({ runtime, connectClient }) => {
        const client1 = connectClient('leased-native')
        const sessionId = String((await client1.call('initialize', { session_key: 'leased-native', project_dir: root })).session_id)
        expect((await client1.call('connection.lease', {})).ok).toBe(true)
        expect((await client1.call('turn.submit', { text: 'Need approval' })).ok).toBe(true)
        const requestId = String(((await client1.next(eventFrame('approval_request'))).params?.payload as Record<string, unknown>).id)
        expect(requestId).toBe('leased-native-approval-1')

        client1.close()
        await Bun.sleep(60)
        expect(runtime.sessionStatus('leased-native')?.activeTurnId).not.toBe('')
        expect(runtime.sessionStatus('leased-native')?.cancelRequested).toBe(false)

        const client2 = connectClient('leased-native-2')
        const resumed = await client2.call('initialize', { resume_session_id: sessionId, project_dir: root, session_owned_turns: true })
        expect((resumed.pending_interactions as Array<{ type: string; payload: Record<string, unknown> }>).some(i => i.type === 'approval_request' && i.payload.id === requestId)).toBe(true)
        expect((await client2.call('permission_response', { request_id: requestId, response: 'approve' })).ok).toBe(true)
        await waitUntil(async () => {
          const st = await client2.call('session.status', { history_limit: 0 })
          return st.provider_binding_busy === false && (st.session as { status?: string } | undefined)?.status === 'idle'
        })
        expect(runtime.sessionStatus('leased-native')?.messages.at(-1)?.content).toContain('Approved after lease expiry')

        client2.frames.length = 0
        expect((await client2.call('turn.submit', { text: 'Follow up turn' })).ok).toBe(true)
        await client2.next(eventFrame('turn_end'), 5_000, 'client2 followUp turn_end')
        expect(runtime.sessionStatus('leased-native')?.messages.at(-1)?.content).toContain('Second turn succeeded cleanly')
      }, {
        runner: {
          async *run(session, _text, signal) {
            turnNumber += 1
            if (turnNumber === 1) {
              const requestId = 'leased-native-approval-1'
              yield { type: 'approval_request', payload: { id: requestId, request_id: requestId, session_id: session.id, tool_call_id: 'tc-leased-1', tool_name: 'exec', arguments: { cmd: 'echo ok' }, description: 'Confirm command after reconnect' } }
              const decision = await interactions.permissionBroker(session.id).request({ requestId, description: 'Confirm command after reconnect', inputs: { cmd: 'echo ok' }, toolCall: { id: 'tc-leased-1', type: 'function', function: { name: 'exec', arguments: { cmd: 'echo ok' } } } }, signal)
              yield { type: 'text_part', payload: { session_id: session.id, text: decision === 'approve' ? 'Approved after lease expiry' : 'Denied' } }
              return
            }
            yield { type: 'text_part', payload: { session_id: session.id, text: 'Second turn succeeded cleanly' } }
          },
        },
        runtimeOptions: { interactions, model: 'test-model' },
        serverOptions: { interactions, connectionLeaseGraceMs: 25 },
      })
    })
  }, 15_000)

  test.skipIf(process.platform === 'win32')('real daemon subprocess ignores POSIX SIGHUP and continues serving RPCs', async () => {
    await withHomeTempDir('xrx-daemon-sighup-', async root => {
      const socketPath = join(root, 'daemon.sock')
      const child = Bun.spawn(
        [process.execPath, join(import.meta.dir, '..', 'src', 'cli.ts'), 'daemon', '--project-dir', root, '--socket', socketPath, '--pid-file', join(root, 'daemon.pid')],
        { cwd: root, env: { ...process.env, XERXES_HOME: join(root, 'xerxes-home') }, stdin: 'ignore', stdout: 'ignore', stderr: 'pipe' },
      )
      let client: SocketDaemonClient | undefined
      try {
        await waitUntil(async () => { try { client = await SocketDaemonClient.connect(socketPath); return true } catch { return false } }, 5_000, 20, 'daemon socket')
        expect(client).toBeDefined()
        const before = await client!.call('runtime.status', {})
        expect(before.ok).toBe(true)
        expect(before.pid).toBe(child.pid)
        client!.close()
        client = undefined

        process.kill(child.pid, 'SIGHUP')
        await Bun.sleep(100)

        client = await SocketDaemonClient.connect(socketPath)
        const after = await client.call('runtime.status', {})
        expect(after.ok).toBe(true)
        expect(after.pid).toBe(child.pid)

        await client.call('shutdown', {})
        client.close()
        client = undefined
        expect(await Promise.race([child.exited, Bun.sleep(5_000).then(() => 'timeout' as const)])).toBe(0)
      } finally {
        client?.close()
        try { child.kill('SIGKILL') } catch { /* Already exited. */ }
      }
    })
  }, 15_000)
})
