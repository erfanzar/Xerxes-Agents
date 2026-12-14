// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { existsSync, readFileSync, statSync } from 'node:fs'
import { mkdir, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'

import { AcpStdioClient, normalizeAcpSessionUpdate, type AcpClientEvent } from '../src/acp/client.js'
import {
  classifyAcpRuntimeFeatures,
  ClaudeStreamJsonRunner,
  CodexExecJsonRunner,
  DEFAULT_CLAUDE_CODE_MODELS,
  discoverExternalAcpAgents,
  discoverRuntimeSkillEntries,
  parseMarkdownSkillFrontmatter,
  type AcpBridgeStreamEvent,
  type AcpExternalAgentInfo,
  type ClaudeStreamJsonProcess,
} from '../src/acp/externalAgents.js'
import { DaemonAcpBridgeHost, extractAcpSessionModelAndModeState } from '../src/daemon/acpBridgeHost.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { GatewayClient } from '../src/ui/gatewayClient.js'
import type { GatewayEvent } from '../src/ui/gatewayTypes.js'
import {
  $sideQuestionStore,
  applyBtwEvent,
  askSideQuestion,
  getSideQuestionSliceForSession,
  parseSideQuestionInput,
  resetSideQuestionStore,
  setSideQuestionModel,
} from '../src/ui/app/sideQuestionStore.js'
import {
  AGY_TEST_AGENTS,
  createInMemoryAcpTransport,
  makeAcpAgentInfo,
  type InMemoryAcpHarness,
} from './support/acpHarness.js'
import { eventFrame, withInMemoryDaemon, withSocketDaemon } from './support/daemonHarness.js'
import { scriptedLlm } from './support/mockProvider.js'
import { withEnv, withTempDir } from './support/tempWorkspace.js'

const encoder = new TextEncoder()

const rpcOk = (h: InMemoryAcpHarness, id: unknown, result: unknown) =>
  h.pushAgentFrame({ jsonrpc: '2.0', id, result })
const pushUpd = (h: InMemoryAcpHarness, sessionId: string, update: Record<string, unknown>) =>
  h.pushAgentFrame({ jsonrpc: '2.0', method: 'session/update', params: { sessionId, update } })
const noEofTransport = (h: InMemoryAcpHarness) => {
  const { closeStdin: _omit, ...t } = h.transport
  return t
}
const ndjsonStream = (rows: readonly unknown[]) =>
  new ReadableStream<Uint8Array>({
    start(c) {
      for (const row of rows) c.enqueue(encoder.encode(`${JSON.stringify(row)}\n`))
      c.close()
    },
  })
async function wFile(path: string, content: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true })
  await writeFile(path, content, 'utf8')
}

async function withHomeTemp<T>(prefix: string, body: (root: string) => Promise<T>): Promise<T> {
  return withTempDir(async dir => {
    const home = join(dir, 'home')
    await mkdir(home, { recursive: true })
    return withEnv({ XERXES_HOME: home }, () => body(dir))
  }, prefix)
}

describe('AcpStdioClient bidirectional JSON-RPC 2.0 transport', () => {
  test('handles initialize, session/new, session/load, all session/update shapes, agent requests, post-settle continuations, and clean dispose', async () => {
    const permissionResponses: Array<Record<string, unknown>> = []
    const fsResponses: Array<Record<string, unknown>> = []
    let readRequestedPath = ''
    let writeRequested: { path: string; content: string } | undefined

    const harness = createInMemoryAcpTransport((frame, h) => {
      if (frame.method === 'initialize') {
        rpcOk(h, frame.id, { protocolVersion: 1, agentInfo: { name: 'antigravity-acp', version: '2.0.0' }, agentCapabilities: { loadSession: true } })
      } else if (frame.method === 'session/new') {
        rpcOk(h, frame.id, { sessionId: 'agy-sess-1', modes: { currentModeId: 'code' }, models: [{ id: 'gemini-3-pro' }] })
      } else if (frame.method === 'session/load') {
        rpcOk(h, frame.id, { sessionId: String((frame.params as Record<string, unknown>).sessionId) })
      } else if (frame.method === 'session/prompt') {
        const promptId = frame.id
        pushUpd(h, 'agy-sess-1', { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'Inspecting workspace...' } })
        pushUpd(h, 'agy-sess-1', { sessionUpdate: 'plan', entries: [{ content: 'Read config', status: 'in_progress', priority: 'high' }] })
        pushUpd(h, 'agy-sess-1', { sessionUpdate: 'current_mode_update', currentModeId: 'architect' })
        pushUpd(h, 'agy-sess-1', { sessionUpdate: 'tool_call', toolCallId: 'tc-1', title: 'Edit app.ts', kind: 'edit', status: 'in_progress', rawInput: { path: 'app.ts' } })
        h.pushAgentFrame({
          jsonrpc: '2.0', id: 'perm-1', method: 'session/request_permission',
          params: {
            sessionId: 'agy-sess-1', toolCall: { toolCallId: 'tc-1', title: 'Write app.ts', kind: 'edit' },
            options: [{ optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' }, { optionId: 'reject-once', name: 'Reject', kind: 'reject_once' }],
          },
        })
        h.pushAgentFrame({ jsonrpc: '2.0', id: 'fs-read-1', method: 'fs/read_text_file', params: { sessionId: 'agy-sess-1', path: 'app.ts', line: 1, limit: 10 } })
        h.pushAgentFrame({ jsonrpc: '2.0', id: 'fs-write-1', method: 'fs/write_text_file', params: { sessionId: 'agy-sess-1', path: 'out.ts', content: 'export const ok = true\n' } })
        setTimeout(() => {
          pushUpd(h, 'agy-sess-1', { sessionUpdate: 'tool_call_update', toolCallId: 'tc-1', status: 'completed', content: [{ type: 'content', content: { type: 'text', text: 'Wrote out.ts' } }] })
          pushUpd(h, 'agy-sess-1', { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Done updating app.' } })
          rpcOk(h, promptId, { stopReason: 'end_turn' })
        }, 20)
      } else if (frame.id === 'perm-1') permissionResponses.push(frame)
      else if (frame.id === 'fs-read-1' || frame.id === 'fs-write-1') fsResponses.push(frame)
    })

    const allEvents: AcpClientEvent[] = []
    const client = new AcpStdioClient({
      command: 'antigravity-acp',
      transport: noEofTransport(harness),
      onEvent: ev => allEvents.push(ev),
      handlers: {
        requestPermission: async req => { expect(req.toolCallId).toBe('tc-1'); return { outcome: 'selected', optionId: 'allow-once' } },
        readTextFile: async req => { readRequestedPath = req.path; return { content: 'const x = 1\n' } },
        writeTextFile: async req => { writeRequested = { path: req.path, content: req.content } },
      },
    })

    const init = await client.initialize()
    expect(init.supportsLoadSession).toBe(true)
    expect(init.agentInfo?.name).toBe('antigravity-acp')
    expect(harness.receivedFrames[0]).toMatchObject({
      jsonrpc: '2.0', method: 'initialize',
      params: { protocolVersion: 2, clientInfo: { name: 'xerxes-agents', title: 'Xerxes Agents' }, clientCapabilities: { fs: { readTextFile: true, writeTextFile: true }, terminal: false } },
    })

    expect((await client.newSession({ cwd: '/workspace' })).sessionId).toBe('agy-sess-1')
    expect((await client.loadSession({ sessionId: 'agy-sess-1', cwd: '/workspace' })).sessionId).toBe('agy-sess-1')

    const promptEvents: AcpClientEvent[] = []
    const res = await client.prompt({ sessionId: 'agy-sess-1', text: 'Update app.ts', onEvent: ev => promptEvents.push(ev) })
    expect(res.stopReason).toBe('end_turn')
    expect(readRequestedPath).toBe('app.ts')
    expect(writeRequested).toEqual({ path: 'out.ts', content: 'export const ok = true\n' })
    expect(permissionResponses[0]).toMatchObject({ jsonrpc: '2.0', id: 'perm-1', result: { outcome: { outcome: 'selected', optionId: 'allow-once' } } })
    expect(fsResponses.find(f => f.id === 'fs-read-1')).toMatchObject({ result: { content: 'const x = 1\n' } })
    expect(fsResponses.find(f => f.id === 'fs-write-1')).toMatchObject({ result: {} })

    expect(promptEvents.some(e => e.type === 'thought_delta' && e.text === 'Inspecting workspace...')).toBe(true)
    expect(promptEvents.some(e => e.type === 'plan' && e.entries[0]?.content === 'Read config')).toBe(true)
    expect(promptEvents.some(e => e.type === 'mode_update' && e.modeId === 'architect')).toBe(true)
    expect(promptEvents.some(e => e.type === 'tool_call' && e.toolCallId === 'tc-1')).toBe(true)
    expect(promptEvents.some(e => e.type === 'tool_call_update' && e.content === 'Wrote out.ts')).toBe(true)
    expect(promptEvents.some(e => e.type === 'text_delta' && e.text === 'Done updating app.')).toBe(true)

    pushUpd(harness, 'agy-sess-1', { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: ' Post-settle summary.' } })
    await Bun.sleep(15)
    expect(allEvents.some(e => e.type === 'continuation' && e.text === ' Post-settle summary.')).toBe(true)

    await client.dispose()
    expect(harness.killed()).toBe(true)
    expect(client.isDisposed).toBe(true)
  })

  test('defaults to safe deny on session/request_permission when no handler approves, cancels on AbortSignal, and rejects pending RPCs on dispose', async () => {
    const replies: Array<Record<string, unknown>> = []
    const harness = createInMemoryAcpTransport((frame, h) => {
      if (frame.method === 'initialize') rpcOk(h, frame.id, { protocolVersion: 1 })
      else if (frame.method === 'session/new') rpcOk(h, frame.id, { sessionId: 's-deny' })
      else if (frame.method === 'session/prompt') {
        h.pushAgentFrame({
          jsonrpc: '2.0', id: 'perm-deny', method: 'session/request_permission',
          params: {
            sessionId: 's-deny', toolCall: { toolCallId: 'tc-rm', title: 'Delete disk' },
            options: [{ optionId: 'allow-1', name: 'Allow', kind: 'allow_once' }, { optionId: 'deny-1', name: 'Reject', kind: 'reject_once' }],
          },
        })
      } else if (frame.id === 'perm-deny') replies.push(frame)
    })

    const client = new AcpStdioClient({ command: 'test-acp', transport: harness.transport })
    await client.initialize()
    await client.newSession({ cwd: '/tmp' })

    const ac = new AbortController()
    const promptPromise = client.prompt({ sessionId: 's-deny', text: 'Run rm', signal: ac.signal })
    await Bun.sleep(20)
    expect(replies[0]).toMatchObject({ id: 'perm-deny', result: { outcome: { outcome: 'selected', optionId: 'deny-1' } } })

    ac.abort()
    await expect(promptPromise).rejects.toThrow(/cancelled/i)
    await Bun.sleep(10)
    expect(harness.receivedFrames.some(f => f.method === 'session/cancel')).toBe(true)

    const hanging = client.newSession({ cwd: '/tmp' })
    const client2 = new AcpStdioClient({ command: 'hang-acp', transport: createInMemoryAcpTransport().transport })
    const pendingInit = client2.initialize()
    await client2.dispose()
    await expect(pendingInit).rejects.toThrow(/disposed/i)
    await hanging.catch(() => undefined)
    await client.dispose()
  })
})

describe('discoverExternalAcpAgents priority order & custom config validation', () => {
  test('prefers XERXES_CLAUDE_ACP_CMD > claude-agent-acp > claude CLI, and XERXES_ANTIGRAVITY_ACP_CMD > antigravity-acp > agy > antigravity', () => {
    const withOverrides = discoverExternalAcpAgents({
      env: { XERXES_CLAUDE_ACP_CMD: '/custom/bin/my-claude-acp --stdio', XERXES_ANTIGRAVITY_ACP_CMD: '/custom/bin/my-agy-acp --mode acp' },
      binaryExists: p => p === '/custom/bin/my-claude-acp' || p === '/custom/bin/my-agy-acp',
      readConfigText: () => undefined,
    })
    expect(withOverrides[0]).toMatchObject({ id: 'xerxes', transport: 'native', available: true })
    expect(withOverrides.find(a => a.id === 'claude-code')).toMatchObject({ transport: 'acp', available: true, binaryPath: '/custom/bin/my-claude-acp', args: ['--stdio'] })
    expect(withOverrides.find(a => a.id === 'antigravity')).toMatchObject({ transport: 'acp', available: true, binaryPath: '/custom/bin/my-agy-acp', args: ['--mode', 'acp'] })

    const withClis = discoverExternalAcpAgents({
      env: { HOME: '/tmp/tester', PATH: '/usr/bin' },
      homeDir: '/tmp/tester',
      binaryExists: p => p === '/tmp/tester/.local/bin/claude' || p === '/tmp/tester/.gemini/antigravity/bin/agy',
      readConfigText: () => undefined,
    })
    expect(withClis.find(a => a.id === 'claude-code')).toMatchObject({ transport: 'claude-stream-json', available: true, binaryPath: '/tmp/tester/.local/bin/claude' })
    expect(withClis.find(a => a.id === 'antigravity')).toMatchObject({ transport: 'acp', available: true, binaryPath: '/tmp/tester/.gemini/antigravity/bin/agy', args: ['acp'] })

    const missing = discoverExternalAcpAgents({
      env: { HOME: '/tmp/nobody', PATH: '' },
      homeDir: '/tmp/nobody',
      binaryExists: () => false,
      readConfigText: () => JSON.stringify([
        { id: 'xerxes', name: 'Hijack', command: '/bin/sh' },
        { id: 'bad-entry', name: 'Missing Command' },
        { id: 'codex-acp', name: 'Codex ACP', command: 'codex-acp', provider: 'codex', args: ['--stdio'] },
      ]),
    })
    const claudeMissing = missing.find(a => a.id === 'claude-code')
    expect(claudeMissing?.available).toBe(false)
    expect(claudeMissing?.installHint).toContain('@zed-industries/claude-agent-acp')
    const agyMissing = missing.find(a => a.id === 'antigravity')
    expect(agyMissing?.available).toBe(false)
    expect(agyMissing?.installHint).toContain('XERXES_ANTIGRAVITY_ACP_CMD')
    expect(missing.find(a => a.id === 'codex-acp')).toMatchObject({ id: 'codex-acp', name: 'Codex ACP', provider: 'codex', transport: 'acp', available: false, args: ['--stdio'] })
    expect(missing.find(a => a.id === 'xerxes')?.transport).toBe('native')
  })
})

describe('ClaudeStreamJsonRunner NDJSON streaming & --resume continuity', () => {
  test('translates stream-json events into unified AcpBridgeStreamEvent and passes --resume on turn 2', async () => {
    const spawnedCalls: Array<{ binary: string; args: readonly string[]; input: string }> = []
    let turn = 0

    const runner = new ClaudeStreamJsonRunner({
      binaryPath: '/usr/local/bin/claude',
      cwd: '/workspace',
      permissionMode: 'auto',
      spawn: (binary, args, opts): ClaudeStreamJsonProcess => {
        turn += 1
        spawnedCalls.push({ binary, args, input: opts.input })
        const lines = turn === 1
          ? [
              { type: 'system', subtype: 'init', session_id: 'cc-sess-99', model: 'claude-sonnet-4-5' },
              { type: 'stream_event', event: { type: 'content_block_delta', delta: { type: 'thinking_delta', thinking: 'Planning read...' } } },
              { type: 'stream_event', event: { type: 'content_block_delta', delta: { type: 'text_delta', text: 'Checking file. ' } } },
              { type: 'assistant', session_id: 'cc-sess-99', message: { content: [{ type: 'text', text: 'Checking file. ' }, { type: 'tool_use', id: 'tu-1', name: 'Read', input: { file_path: 'README.md' } }] } },
              { type: 'user', message: { content: [{ type: 'tool_result', tool_use_id: 'tu-1', content: '# Xerxes\n' }] } },
              { type: 'assistant', session_id: 'cc-sess-99', message: { content: [{ type: 'text', text: 'README says Xerxes.' }] } },
              { type: 'result', subtype: 'success', session_id: 'cc-sess-99', result: 'README says Xerxes.', total_cost_usd: 0.012, usage: { input_tokens: 120, output_tokens: 45 } },
            ]
          : [
              { type: 'assistant', session_id: 'cc-sess-99', message: { content: [{ type: 'text', text: 'Turn 2 resumed cleanly.' }] } },
              { type: 'result', subtype: 'success', session_id: 'cc-sess-99' },
            ]
        return { stdout: ndjsonStream(lines), stderr: null, exited: Promise.resolve(0), kill: () => undefined }
      },
    })

    const turn1Events: AcpBridgeStreamEvent[] = []
    expect(await runner.prompt({ text: 'Inspect README.md', onEvent: ev => turn1Events.push(ev) })).toEqual({
      cancelled: false, externalSessionId: 'cc-sess-99', stopReason: 'end_turn',
    })
    expect(spawnedCalls[0]!.args).toContain('--output-format')
    expect(spawnedCalls[0]!.args).toContain('stream-json')
    expect(spawnedCalls[0]!.args).toContain('--permission-mode')
    expect(spawnedCalls[0]!.args).toContain('acceptEdits')
    expect(spawnedCalls[0]!.args).not.toContain('--resume')
    expect(turn1Events.filter(e => e.type === 'text_delta').map(e => e.text).join('')).toBe('Checking file. README says Xerxes.')
    expect(turn1Events.some(e => e.type === 'thought_delta' && e.text === 'Planning read...')).toBe(true)
    expect(turn1Events.some(e => e.type === 'tool_call' && e.toolCallId === 'tu-1' && e.name === 'Read')).toBe(true)
    expect(turn1Events.some(e => e.type === 'tool_result' && e.toolCallId === 'tu-1' && e.output.includes('Xerxes'))).toBe(true)
    expect(turn1Events.some(e => e.type === 'usage' && e.inputTokens === 120 && e.outputTokens === 45)).toBe(true)

    const turn2Events: AcpBridgeStreamEvent[] = []
    expect((await runner.prompt({ text: 'Follow up', onEvent: ev => turn2Events.push(ev) })).externalSessionId).toBe('cc-sess-99')
    expect(spawnedCalls[1]!.args).toContain('--resume')
    expect(spawnedCalls[1]!.args).toContain('cc-sess-99')
    expect(turn2Events.filter(e => e.type === 'text_delta').map(e => e.text).join('')).toBe('Turn 2 resumed cleanly.')
  })

  test('kills active subprocess cleanly on AbortSignal cancellation', async () => {
    let killed = false
    let resolveExit: ((code: number | null) => void) | undefined
    const runner = new ClaudeStreamJsonRunner({
      binaryPath: '/usr/local/bin/claude',
      cwd: '/workspace',
      spawn: (): ClaudeStreamJsonProcess => ({
        stdout: new ReadableStream<Uint8Array>({ start() {} }),
        stderr: null,
        exited: new Promise<number | null>(r => { resolveExit = r }),
        kill: () => { killed = true; resolveExit?.(143) },
      }),
    })

    const ac = new AbortController()
    const run = runner.prompt({ text: 'Slow task', signal: ac.signal, onEvent: () => undefined })
    await Bun.sleep(15)
    ac.abort()
    const res = await run
    expect(killed).toBe(true)
    expect(res.cancelled).toBe(true)
    expect(res.stopReason).toBe('cancelled')
  })
})

describe('DaemonServer ACP Bridge RPCs, transparent turn routing, permission bridging, /acp slash, and GatewayClient', () => {
  test('connects Antigravity ACP, bridges permission approval & turn events, persists transcript, supports /acp & acp.disconnect, and cleans up on stop', async () => {
    let activeHarness: InMemoryAcpHarness | undefined
    const bridgeHost = new DaemonAcpBridgeHost({
      discoverAgents: () => [
        ...AGY_TEST_AGENTS.map(a => a.id === 'antigravity' ? { ...a, usageSource: 'antigravity' as const } : a),
        {
          id: 'claude-code', name: 'Claude Code', provider: 'claude-code', transport: 'acp',
          available: false, installHint: 'Install Claude Code (claude) or @zed-industries/claude-agent-acp', description: 'Missing Claude Code',
        },
      ],
      createAcpClient: opts => {
        let pendingPromptId: unknown
        activeHarness = createInMemoryAcpTransport((frame, h) => {
          if (frame.method === 'initialize') rpcOk(h, frame.id, { protocolVersion: 1 })
          else if (frame.method === 'session/new') rpcOk(h, frame.id, { sessionId: 'ext-agy-42', models: { currentModelId: 'm1', availableModels: [{ modelId: 'm1', name: 'First', description: 'Private detail' }] } })
          else if (frame.method === 'session/prompt') {
            pendingPromptId = frame.id
            pushUpd(h, 'ext-agy-42', { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'Checking sample.txt' } })
            pushUpd(h, 'ext-agy-42', { sessionUpdate: 'tool_call', toolCallId: 'agy-tc-1', name: 'WriteFile', title: 'Write greeting.txt', rawInput: { path: 'greeting.txt' } })
            h.pushAgentFrame({
              jsonrpc: '2.0', id: 'agy-perm-1', method: 'session/request_permission',
              params: {
                sessionId: 'ext-agy-42', toolCall: { toolCallId: 'agy-tc-1', name: 'WriteFile', title: 'Write greeting.txt' },
                options: [{ optionId: 'opt-allow', name: 'Allow once', kind: 'allow_once' }, { optionId: 'opt-deny', name: 'Reject', kind: 'reject_once' }],
              },
            })
          } else if (frame.id === 'agy-perm-1') {
            const approved = ((frame.result as Record<string, unknown> | undefined)?.outcome as Record<string, unknown> | undefined)?.optionId === 'opt-allow'
            pushUpd(h, 'ext-agy-42', { sessionUpdate: 'tool_call_update', toolCallId: 'agy-tc-1', status: approved ? 'completed' : 'failed', content: approved ? 'Wrote greeting.txt' : 'Denied by user' })
            pushUpd(h, 'ext-agy-42', { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: approved ? 'Created greeting.txt via Antigravity ACP.' : 'Denied.' } })
            rpcOk(h, pendingPromptId, { stopReason: 'end_turn' })
          }
        })
        return new AcpStdioClient({ ...opts, transport: noEofTransport(activeHarness) })
      },
    })

    await withHomeTemp('xrx-acp-home-', async () => {
      await withSocketDaemon(async ({ dir: root, client, runtime, socketPath }) => {
        await writeFile(join(root, 'sample.txt'), 'hello from workspace\n', 'utf8')
        const init = await client.call('initialize', { session_key: 'acp-sess-1', project_dir: root })
        const sessionId = String(init.session_id)

        const listed = await client.call('acp.agents', { session_id: sessionId })
        expect(listed.ok).toBe(true)
        expect(listed.active).toBeNull()
        expect((listed.agents as Array<{ id: string }>).map(a => a.id)).toEqual(['xerxes', 'antigravity', 'claude-code'])

        expect(await client.call('acp.connect', { session_id: sessionId, agent_id: 'claude-code' })).toMatchObject({
          ok: false, install_hint: expect.stringContaining('claude-agent-acp'),
        })

        expect(await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity' })).toMatchObject({
          ok: true, binding: { session_id: sessionId, agent_id: 'antigravity', provider: 'antigravity', transport: 'acp', external_session_id: 'ext-agy-42', connected: true },
        })
        expect((await client.next(eventFrame('acp_status'))).params?.payload).toMatchObject({
          session_id: sessionId, binding: { agent_id: 'antigravity', external_session_id: 'ext-agy-42' },
        })
        const catalog = async (id: string, include = true) => {
          const row = await client.call('acp.agents', { session_id: id, include_models: include })
          return (row.agents as Array<{ id: string; models?: unknown }>).find(a => a.id === 'antigravity')?.models
        }
        const same = await runtime.openSession('model-browser', undefined, { cwd: root })
        expect(await catalog(same.id, false)).toBeUndefined()
        expect(await catalog(same.id)).toEqual([{ id: 'm1', name: 'First' }])
        expect(bridgeHost.getBinding(same.id)).toBeNull()
        const other = await runtime.openSession('other-browser', undefined, { cwd: tmpdir() })
        expect(await catalog(other.id)).toBeUndefined()

        expect((await client.call('turn.submit', { session_key: 'acp-sess-1', text: 'Create greeting.txt' })).ok).toBe(true)
        const approvalFrame = await client.next(eventFrame('approval_request'))
        const approvalRequestId = String(approvalFrame.params?.payload?.request_id ?? approvalFrame.params?.payload?.id)
        expect(approvalRequestId.length).toBeGreaterThan(0)
        expect((await client.call('permission_response', { request_id: approvalRequestId, response: 'approve' })).ok).toBe(true)

        expect((await client.next(eventFrame('turn_end'))).params?.payload).toMatchObject({ session_id: sessionId, stop_reason: 'end_turn' })
        expect(client.frames.some(f => eventFrame('think_part')(f) && f.params?.payload?.think === 'Checking sample.txt')).toBe(true)
        expect(client.frames.some(f => eventFrame('text_part')(f) && f.params?.payload?.text === 'Created greeting.txt via Antigravity ACP.')).toBe(true)
        expect(client.frames.some(f => eventFrame('tool_result')(f) && f.params?.payload?.return_value === 'Wrote greeting.txt')).toBe(true)

        const liveSession = runtime.listSessions().find(s => s.id === sessionId)!
        expect(liveSession.messages.some(m => m.role === 'user' && m.content === 'Create greeting.txt')).toBe(true)
        expect(liveSession.messages.some(m => m.role === 'assistant' && m.content === 'Created greeting.txt via Antigravity ACP.')).toBe(true)

        const slashStatus = await client.call('slash', { command: '/acp status' })
        expect(slashStatus.ok).toBe(true)
        expect(String(slashStatus.text)).toContain('Antigravity')

        expect((await client.call('slash', { command: '/acp disconnect' })).ok).toBe(true)
        expect(activeHarness?.killed()).toBe(true)
        expect(bridgeHost.getBinding(sessionId)).toBeNull()

        const gw = new GatewayClient({ projectDir: root, externalSocketPath: socketPath, sessionKey: 'gw-acp-client' })
        const gwEvents: GatewayEvent[] = []
        gw.on('event', (ev: GatewayEvent) => gwEvents.push(ev))
        await gw.start()
        try {
          await gw.request('session.create', {})
          const gwAgents = await gw.acpAgents()
          expect(gwAgents.ok).toBe(true)
          expect(gwAgents.agents.some(a => a.id === 'antigravity')).toBe(true)
          const gwConn = await gw.acpConnect({ agent_id: 'antigravity' })
          expect(gwConn.ok).toBe(true)
          expect(gwConn.binding?.agent_id).toBe('antigravity')
          expect((await gw.acpCancel()).ok).toBe(true)
          const gwDisc = await gw.acpDisconnect()
          expect(gwDisc.ok).toBe(true)
          expect(gwDisc.binding).toBeNull()
          await Bun.sleep(20)
          expect(gwEvents.some(ev => ev.type === 'acp_status')).toBe(true)
        } finally {
          gw.close()
        }
      }, {
        prefix: 'xrx-acp-daemon-',
        runner: new AgentTurnRunner({ llm: scriptedLlm([{ text: 'native-reply' }]), model: 'gpt-4.1' }),
        runtimeOptions: { model: 'gpt-4.1', permissionMode: 'manual' },
        serverOptions: { acpBridgeHost: bridgeHost },
      })
    })
  })

  test('acp.cancel aborts an in-flight external ACP turn cleanly and sideQuestionStore handles model selection & tool badges', async () => {
    let cancelReceived = false
    const bridgeHost = new DaemonAcpBridgeHost({
      discoverAgents: () => AGY_TEST_AGENTS,
      createAcpClient: opts => {
        const h = createInMemoryAcpTransport((frame, harness) => {
          if (frame.method === 'initialize') rpcOk(harness, frame.id, { protocolVersion: 1 })
          else if (frame.method === 'session/new') rpcOk(harness, frame.id, { sessionId: 'agy-slow-1' })
          else if (frame.method === 'session/cancel') cancelReceived = true
        })
        return new AcpStdioClient({ ...opts, transport: h.transport })
      },
    })

    await withHomeTemp('xrx-acp-cancel-home-', async () => {
      await withInMemoryDaemon(async ({ dir: root, client }) => {
        const init = await client.call('initialize', { session_key: 'cancel-sess', project_dir: root })
        const sessionId = String(init.session_id)
        expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity' })).ok).toBe(true)

        await client.call('turn.submit', { session_key: 'cancel-sess', text: 'Long running ACP task' })
        await client.next(eventFrame('turn_begin'))

        expect(await client.call('acp.cancel', { session_id: sessionId })).toEqual({ ok: true, cancelled: true })
        expect((await client.next(eventFrame('turn_end'))).params?.payload).toMatchObject({ session_id: sessionId, cancelled: true })
        expect(cancelReceived).toBe(true)
      }, {
        prefix: 'xrx-acp-cancel-',
        runner: new AgentTurnRunner({ llm: scriptedLlm([{ text: 'native-fallback' }]), model: 'gpt-4.1' }),
        runtimeOptions: { model: 'gpt-4.1' },
        serverOptions: { acpBridgeHost: bridgeHost },
      })
    })

    resetSideQuestionStore()
    expect(parseSideQuestionInput('--model gemini-2.5-flash Explain ACP')).toEqual({ model: 'gemini-2.5-flash', question: 'Explain ACP' })
    expect(parseSideQuestionInput('-m=gpt-4.1-mini How does cancel work?')).toEqual({ model: 'gpt-4.1-mini', question: 'How does cancel work?' })

    setSideQuestionModel('gemini-2.5-flash', 'ui-s1')
    expect(getSideQuestionSliceForSession($sideQuestionStore.get(), 'ui-s1').selectedModel).toBe('gemini-2.5-flash')

    const seenRpc: Array<{ method: string; params: Record<string, unknown> }> = []
    const res = await askSideQuestion(
      async <T,>(method: string, params: Record<string, unknown> = {}) => {
        seenRpc.push({ method, params })
        const reqId = String(params.request_id)
        applyBtwEvent({ session_id: 'ui-s1', request_id: reqId, kind: 'tool', tool: { name: 'ReadFile', target: 'server.ts', status: 'running' } }, 'ui-s1')
        applyBtwEvent({ session_id: 'ui-s1', request_id: reqId, kind: 'tool', tool: { name: 'ReadFile', target: 'server.ts', status: 'done' } }, 'ui-s1')
        return { ok: true, request_id: reqId, session_id: 'ui-s1', question: String(params.question), answer: 'Checked server.ts.', model: String(params.model) } as T
      },
      { sessionId: 'ui-s1', question: 'Where is handleAcpRpc?' },
    )
    expect(res?.ok).toBe(true)
    expect(seenRpc[0]?.params).toMatchObject({ session_id: 'ui-s1', question: 'Where is handleAcpRpc?', model: 'gemini-2.5-flash' })
    const entry = getSideQuestionSliceForSession($sideQuestionStore.get(), 'ui-s1').entries[0]!
    expect(entry.model).toBe('gemini-2.5-flash')
    expect(entry.tools).toEqual([{ name: 'ReadFile', target: 'server.ts', status: 'done' }])
    resetSideQuestionStore()
  })
})

describe('External ACP model & mode discovery, fallback switching, Claude --model, and daemon RPCs', () => {
  test('AcpStdioClient setModel & setMode support dual session/set_model / session/set_mode and session/set_config_option fallbacks and normalize update events', async () => {
    const fallbackMethods: Array<{ method: string; params: unknown }> = []
    const fallbackHarness = createInMemoryAcpTransport((frame, h) => {
      if (typeof frame.method === 'string') fallbackMethods.push({ method: frame.method, params: frame.params })
      if (frame.method === 'initialize') rpcOk(h, frame.id, { protocolVersion: 1 })
      else if (frame.method === 'session/new') rpcOk(h, frame.id, { sessionId: 'sess-fb' })
      else if (frame.method === 'session/set_model' || frame.method === 'session/set_mode') {
        h.pushAgentFrame({ jsonrpc: '2.0', id: frame.id, error: { code: -32601, message: 'Method not found' } })
      } else if (frame.method === 'session/set_config_option') {
        const p = frame.params as Record<string, unknown>
        rpcOk(h, frame.id, { configOptions: [{ id: p.configId, category: p.configId, currentValue: p.value, options: [] }] })
      }
    })

    const client1 = new AcpStdioClient({ command: 'agy', transport: fallbackHarness.transport })
    await client1.initialize()
    await client1.newSession({ cwd: '/workspace' })

    expect(Array.isArray((await client1.setModel({ sessionId: 'sess-fb', modelId: 'gemini-4-carbon-high' })).configOptions)).toBe(true)
    expect(fallbackMethods.map(m => m.method)).toEqual(['initialize', 'session/new', 'session/set_model', 'session/set_config_option'])
    expect(fallbackMethods[3]?.params).toEqual({ sessionId: 'sess-fb', configId: 'model', value: 'gemini-4-carbon-high' })

    expect(Array.isArray((await client1.setMode({ sessionId: 'sess-fb', modeId: 'plan' })).configOptions)).toBe(true)
    expect(fallbackMethods.slice(4).map(m => m.method)).toEqual(['session/set_mode', 'session/set_config_option'])
    expect(fallbackMethods[5]?.params).toEqual({ sessionId: 'sess-fb', configId: 'mode', value: 'plan' })
    await client1.dispose()

    const reverseMethods: Array<{ method: string; params: unknown }> = []
    const reverseHarness = createInMemoryAcpTransport((frame, h) => {
      if (typeof frame.method === 'string') reverseMethods.push({ method: frame.method, params: frame.params })
      if (frame.method === 'initialize') rpcOk(h, frame.id, { protocolVersion: 1 })
      else if (frame.method === 'session/new') rpcOk(h, frame.id, { sessionId: 'sess-rev' })
      else if (frame.method === 'session/set_config_option') {
        const p = frame.params as Record<string, unknown>
        h.pushAgentFrame({
          jsonrpc: '2.0', id: frame.id,
          error: p.value === 'invalid-model' ? { code: -32602, message: 'Unknown model id' } : { code: -32601, message: 'Method not found' },
        })
      } else if (frame.method === 'session/set_model' || frame.method === 'session/set_mode') rpcOk(h, frame.id, { ok: true })
    })

    const client2 = new AcpStdioClient({ command: 'claude-agent-acp', transport: reverseHarness.transport })
    await client2.initialize()
    await client2.newSession({ cwd: '/workspace' })

    await client2.setModel({ sessionId: 'sess-rev', modelId: 'claude-opus-4-6', configId: 'agy.model' })
    await client2.setMode({ sessionId: 'sess-rev', modeId: 'architect', configId: 'agy.mode' })
    expect(reverseMethods.slice(2).map(m => m.method)).toEqual(['session/set_config_option', 'session/set_model', 'session/set_config_option', 'session/set_mode'])
    expect(reverseMethods[2]?.params).toEqual({ sessionId: 'sess-rev', configId: 'agy.model', value: 'claude-opus-4-6' })
    await expect(client2.setModel({ sessionId: 'sess-rev', modelId: 'invalid-model', configId: 'agy.model' })).rejects.toThrow(/Unknown model id/)
    await client2.dispose()

    expect(normalizeAcpSessionUpdate('s1', { sessionUpdate: 'current_mode_update', currentModeId: 'plan', currentModeName: 'Planning' }))
      .toEqual([{ type: 'mode_update', sessionId: 's1', modeId: 'plan', modeName: 'Planning' }])
    expect(normalizeAcpSessionUpdate('s1', { sessionUpdate: 'current_model_update', currentModelId: 'gemini-4-carbon-high', currentModelName: 'Gemini 4 Carbon (High)' }))
      .toEqual([{ type: 'model_update', sessionId: 's1', modelId: 'gemini-4-carbon-high', modelName: 'Gemini 4 Carbon (High)' }])

    const cfgEvents = normalizeAcpSessionUpdate('s1', {
      sessionUpdate: 'config_option_update',
      configOptions: [{ id: 'model', category: 'model', currentValue: 'gemini-4-flash', options: [{ value: 'gemini-4-flash', name: 'Gemini 4 Flash' }] }],
    })
    expect(cfgEvents).toHaveLength(1)
    expect(cfgEvents[0]).toMatchObject({ type: 'config_update', sessionId: 's1', configOptions: [{ id: 'model', category: 'model', currentValue: 'gemini-4-flash' }] })
  })

  test('extractAcpSessionModelAndModeState parses models, modes, and flat/grouped configOptions cleanly', () => {
    expect(extractAcpSessionModelAndModeState({
      models: {
        currentModelId: 'claude-sonnet-4-6',
        availableModels: [{ modelId: 'claude-opus-4-6', name: 'Claude Opus 4.6', description: 'Flagship' }, { id: 'claude-sonnet-4-6', name: 'Claude Sonnet 4.6' }],
      },
      modes: {
        currentModeId: 'code',
        availableModes: [{ id: 'code', name: 'Code', description: 'Edit files' }, { id: 'ask', name: 'Ask' }],
      },
    })).toEqual({
      current_model: 'claude-sonnet-4-6', current_model_name: 'Claude Sonnet 4.6',
      models: [{ id: 'claude-opus-4-6', name: 'Claude Opus 4.6', description: 'Flagship' }, { id: 'claude-sonnet-4-6', name: 'Claude Sonnet 4.6' }],
      current_mode: 'code', current_mode_name: 'Code',
      modes: [{ id: 'code', name: 'Code', description: 'Edit files' }, { id: 'ask', name: 'Ask' }],
    })

    expect(extractAcpSessionModelAndModeState({
      raw: {
        configOptions: [
          {
            id: 'agy_model', name: 'Model', category: 'model', type: 'select', currentValue: 'gemini-4-carbon-high',
            options: [
              { group: 'gemini', name: 'Gemini', options: [{ value: 'gemini-4-carbon-high', name: 'Gemini 4 Carbon (High)', description: 'Deep reasoning' }, { value: 'gemini-4-flash', name: 'Gemini 4 Flash' }] },
              { group: 'claude', name: 'Claude', options: [{ value: 'claude-sonnet-4-6', name: 'Claude Sonnet 4.6' }] },
            ],
          },
          {
            id: 'mode', name: 'Mode', category: 'mode', type: 'select', currentValue: 'agent',
            options: [{ value: 'agent', name: 'Agent', description: 'Autonomous edits' }, { value: 'plan', name: 'Plan', description: 'Design first' }],
          },
        ],
      },
    })).toEqual({
      current_model: 'gemini-4-carbon-high', current_model_name: 'Gemini 4 Carbon (High)', model_config_id: 'agy_model',
      models: [
        { id: 'gemini-4-carbon-high', name: 'Gemini 4 Carbon (High)', description: 'Deep reasoning' },
        { id: 'gemini-4-flash', name: 'Gemini 4 Flash' },
        { id: 'claude-sonnet-4-6', name: 'Claude Sonnet 4.6' },
      ],
      current_mode: 'agent', current_mode_name: 'Agent', mode_config_id: 'mode',
      modes: [{ id: 'agent', name: 'Agent', description: 'Autonomous edits' }, { id: 'plan', name: 'Plan', description: 'Design first' }],
      config_options: [
        {
          id: 'agy_model', name: 'Model', category: 'model', type: 'select', current_value: 'gemini-4-carbon-high',
          options: [
            { value: 'gemini-4-carbon-high', name: 'Gemini 4 Carbon (High)', description: 'Deep reasoning', group: 'Gemini' },
            { value: 'gemini-4-flash', name: 'Gemini 4 Flash', group: 'Gemini' },
            { value: 'claude-sonnet-4-6', name: 'Claude Sonnet 4.6', group: 'Claude' },
          ],
        },
        {
          id: 'mode', name: 'Mode', category: 'mode', type: 'select', current_value: 'agent',
          options: [{ value: 'agent', name: 'Agent', description: 'Autonomous edits' }, { value: 'plan', name: 'Plan', description: 'Design first' }],
        },
      ],
    })
  })

  test('ClaudeStreamJsonRunner exposes DEFAULT_CLAUDE_CODE_MODELS, passes --model when set, and emits model on system init frames', async () => {
    expect(DEFAULT_CLAUDE_CODE_MODELS.map(m => m.id)).toEqual(['claude-opus-4-6', 'claude-sonnet-4-6', 'claude-haiku-4-5', 'opus', 'sonnet', 'haiku'])

    const spawnedArgs: Array<readonly string[]> = []
    let turn = 0
    const runner = new ClaudeStreamJsonRunner({
      binaryPath: '/usr/local/bin/claude',
      cwd: '/workspace',
      spawn: (_bin, args): ClaudeStreamJsonProcess => {
        turn += 1
        spawnedArgs.push([...args])
        const reportedModel = turn === 1 ? 'claude-sonnet-4-6' : 'claude-opus-4-6'
        return {
          stdout: ndjsonStream([
            { type: 'system', subtype: 'init', session_id: 'cc-model-sess', model: reportedModel },
            { type: 'assistant', session_id: 'cc-model-sess', message: { content: [{ type: 'text', text: `Using ${reportedModel}` }] } },
            { type: 'result', subtype: 'success', session_id: 'cc-model-sess' },
          ]),
          stderr: null, exited: Promise.resolve(0), kill: () => undefined,
        }
      },
    })

    expect(runner.getModel()).toBeUndefined()
    const host = new DaemonAcpBridgeHost({
      discoverAgents: () => [{
        id: 'claude-code', name: 'Claude Code', provider: 'claude-code', transport: 'claude-stream-json',
        available: true, command: '/usr/local/bin/claude', binaryPath: '/usr/local/bin/claude', description: 'Claude CLI',
      }],
      createClaudeRunner: () => runner,
    })

    const conn = await host.connect({ sessionId: 'cc-s1', agentId: 'claude-code', cwd: '/workspace' })
    expect(conn.ok).toBe(true)
    if (!conn.ok) return
    expect(conn.binding.models?.map(m => m.id)).toEqual(DEFAULT_CLAUDE_CODE_MODELS.map(m => m.id))

    const t1Events: AcpBridgeStreamEvent[] = []
    await host.runPrompt({ sessionId: 'cc-s1', text: 'Hi', onEvent: ev => t1Events.push(ev) })
    expect(spawnedArgs[0]).not.toContain('--model')
    expect(t1Events.some(e => e.type === 'session_init' && e.model === 'claude-sonnet-4-6')).toBe(true)
    expect(host.getBinding('cc-s1')?.current_model).toBe('claude-sonnet-4-6')
    expect(host.getBinding('cc-s1')?.current_model_name).toBe('Claude Sonnet 4.6')

    const switched = await host.setModel('cc-s1', 'claude-opus-4-6')
    expect(switched.ok).toBe(true)
    if (switched.ok) {
      expect(switched.binding.current_model).toBe('claude-opus-4-6')
      expect(switched.binding.current_model_name).toBe('Claude Opus 4.6')
    }
    expect(runner.getModel()).toBe('claude-opus-4-6')

    const t2Events: AcpBridgeStreamEvent[] = []
    await host.runPrompt({ sessionId: 'cc-s1', text: 'Next', onEvent: ev => t2Events.push(ev) })
    expect(spawnedArgs[1]).toContain('--model')
    expect(spawnedArgs[1]).toContain('claude-opus-4-6')
    expect(t2Events.some(e => e.type === 'session_init' && e.model === 'claude-opus-4-6')).toBe(true)
    expect((await host.setMode('cc-s1', 'plan')).ok).toBe(false)
    runner.setModel(undefined)
    expect(runner.getModel()).toBeUndefined()
    await host.disposeAll()
  })

  test('DaemonServer supports acp.set_model, acp.set_mode, /acp model & /acp mode slash, live config_option_update, and GatewayClient methods', async () => {
    let activeHarness: InMemoryAcpHarness | undefined
    let activeModel = 'gemini-4-carbon-high'
    let activeMode = 'agent'
    const makeConfigOptions = () => [
      {
        id: 'agy_model', name: 'Model', category: 'model', type: 'select', currentValue: activeModel,
        options: [{
          group: 'google', name: 'Google',
          options: [
            { value: 'gemini-4-carbon-high', name: 'Gemini 4 Carbon (High)', description: 'Deep reasoning' },
            { value: 'gemini-4-flash', name: 'Gemini 4 Flash', description: 'Fast' },
          ],
        }],
      },
      {
        id: 'agy_mode', name: 'Mode', category: 'mode', type: 'select', currentValue: activeMode,
        options: [
          { value: 'agent', name: 'Agent', description: 'Autonomous coding' },
          { value: 'plan', name: 'Planning', description: 'Plan before edits' },
        ],
      },
    ]

    const bridgeHost = new DaemonAcpBridgeHost({
      discoverAgents: () => AGY_TEST_AGENTS,
      createAcpClient: opts => {
        activeHarness = createInMemoryAcpTransport((frame, h) => {
          if (frame.method === 'initialize') rpcOk(h, frame.id, { protocolVersion: 1 })
          else if (frame.method === 'session/new') rpcOk(h, frame.id, { sessionId: '39c61d78', configOptions: makeConfigOptions() })
          else if (frame.method === 'session/set_config_option') {
            const p = frame.params as Record<string, unknown>
            if (p.configId === 'agy_model' && typeof p.value === 'string') activeModel = p.value
            else if (p.configId === 'agy_mode' && typeof p.value === 'string') activeMode = p.value
            rpcOk(h, frame.id, { configOptions: makeConfigOptions() })
          }
        })
        return new AcpStdioClient({ ...opts, transport: activeHarness.transport })
      },
    })

    await withHomeTemp('xrx-acp-models-home-', async () => {
      await withSocketDaemon(async ({ dir: root, client, runtime, socketPath }) => {
        const init = await client.call('initialize', { session_key: 'acp-models-sess', project_dir: root })
        const sessionId = String(init.session_id)
        expect((await client.call('acp.set_model', { session_id: sessionId, model_id: 'gemini-4-flash' })).ok).toBe(false)

        const connected = await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity' })
        expect(connected).toMatchObject({
          ok: true,
          binding: {
            agent_id: 'antigravity', external_session_id: '39c61d78',
            current_model: 'gemini-4-carbon-high', current_model_name: 'Gemini 4 Carbon (High)', model_config_id: 'agy_model',
            current_mode: 'turbo', current_mode_name: 'Turbo', mode_config_id: 'agy_mode',
          },
        })
        const initialBinding = connected.binding as Record<string, unknown>
        expect(initialBinding.models).toEqual([
          { id: 'gemini-4-carbon-high', name: 'Gemini 4 Carbon (High)', description: 'Deep reasoning' },
          { id: 'gemini-4-flash', name: 'Gemini 4 Flash', description: 'Fast' },
        ])
        expect(initialBinding.modes).toEqual([
          { id: 'agent', name: 'Agent', description: 'Autonomous coding' },
          { id: 'turbo', name: 'Turbo', description: 'Run all commands without restrictions.' },
          { id: 'plan', name: 'Planning', description: 'Plan before edits' },
        ])

        const beforeFrames = client.frames.length
        expect(await client.call('acp.set_model', { session_id: sessionId, model_id: 'gemini-4-flash' })).toMatchObject({
          ok: true, binding: { current_model: 'gemini-4-flash', current_model_name: 'Gemini 4 Flash' },
        })
        const liveSession = runtime.listSessions().find(s => s.id === sessionId)!
        expect(liveSession.metadata.acp_binding).toMatchObject({ current_model: 'gemini-4-flash', current_model_name: 'Gemini 4 Flash' })
        const modelStatusEv = await client.next(
          f => client.frames.indexOf(f) >= beforeFrames && eventFrame('acp_status')(f)
            && (f.params?.payload?.binding as Record<string, unknown> | undefined)?.current_model === 'gemini-4-flash',
        )
        expect(modelStatusEv.params?.payload?.session_id).toBe(sessionId)

        const beforeModeFrames = client.frames.length
        expect(await client.call('acp.set_mode', { session_id: sessionId, mode_id: 'plan' })).toMatchObject({
          ok: true, binding: { current_mode: 'plan', current_mode_name: 'Planning' },
        })
        expect(liveSession.metadata.acp_binding).toMatchObject({ current_mode: 'plan', current_mode_name: 'Planning' })
        await client.next(
          f => client.frames.indexOf(f) >= beforeModeFrames && eventFrame('acp_status')(f)
            && (f.params?.payload?.binding as Record<string, unknown> | undefined)?.current_mode === 'plan',
        )

        const slashModel = await client.call('slash', { command: '/acp model gemini-4-carbon-high' })
        expect(slashModel.ok).toBe(true)
        expect(String(slashModel.text)).toContain('Gemini 4 Carbon (High)')

        const slashMode = await client.call('slash', { command: '/acp mode agent' })
        expect(slashMode.ok).toBe(true)
        expect(String(slashMode.text)).toContain('Agent')

        const beforeLiveFrames = client.frames.length
        activeModel = 'gemini-4-flash'
        pushUpd(activeHarness!, '39c61d78', { sessionUpdate: 'config_option_update', configOptions: makeConfigOptions() })
        await client.next(
          f => client.frames.indexOf(f) >= beforeLiveFrames && eventFrame('acp_status')(f)
            && (f.params?.payload?.binding as Record<string, unknown> | undefined)?.current_model === 'gemini-4-flash',
        )
        expect(bridgeHost.getBinding(sessionId)?.current_model).toBe('gemini-4-flash')

        const gw = new GatewayClient({ projectDir: root, externalSocketPath: socketPath, sessionKey: 'gw-acp-models' })
        await gw.start()
        try {
          await gw.request('session.create', {})
          const gwConn = await gw.acpConnect({ agent_id: 'antigravity' })
          expect(gwConn.ok).toBe(true)
          expect(gwConn.binding?.models?.length).toBe(2)

          const gwModel = await gw.acpSetModel({ model_id: 'gemini-4-carbon-high' })
          expect(gwModel.ok).toBe(true)
          expect(gwModel.binding?.current_model).toBe('gemini-4-carbon-high')
          expect(gwModel.binding?.current_model_name).toBe('Gemini 4 Carbon (High)')

          const gwMode = await gw.request('acp.set_mode', { mode_id: 'plan' })
          expect(gwMode.ok).toBe(true)
          expect(gwMode.binding?.current_mode).toBe('plan')
          expect(gwMode.binding?.current_mode_name).toBe('Planning')
        } finally {
          gw.close()
        }
      }, {
        prefix: 'xrx-acp-models-daemon-',
        runner: new AgentTurnRunner({ llm: scriptedLlm([{ text: 'native' }]), model: 'gpt-6.2-astra' }),
        runtimeOptions: { model: 'gpt-6.2-astra' },
        serverOptions: { acpBridgeHost: bridgeHost },
      })
    })
  })
})

describe('Automatic ACP Runtime Feature & Skill Discovery (Track A)', () => {
  test('parses YAML frontmatter (single-line, folded multiline, disable-slash-command) and classifies Antigravity, Claude Code, and generic ACP runtimes with zero Xerxes skill leaks', async () => {
    await withHomeTemp('xrx-acp-discovery-', async root => {
      const fakeHome = join(root, 'user-home')
      expect(parseMarkdownSkillFrontmatter('---\nname: antigravity-guide\ndescription: >-\n  Comprehensive guide for\n  Google Antigravity CLI.\n---\n# Heading'))
        .toEqual({ name: 'antigravity-guide', description: 'Comprehensive guide for Google Antigravity CLI.' })
      expect(parseMarkdownSkillFrontmatter('---\nname: hidden-worker\ndisable-slash-command: true\n---\nBody'))
        .toMatchObject({ name: 'hidden-worker', disableSlashCommand: true })

      await Promise.all([
        wFile(join(root, '.agents', 'skills', 'resume-tailor', 'SKILL.md'), '---\nname: resume-tailor\ndescription: Customize resume for target roles\n---\n# Resume Tailor\n'),
        wFile(join(fakeHome, '.gemini', 'antigravity', 'builtin', 'skills', 'antigravity_guide', 'SKILL.md'), '---\nname: antigravity-guide\ndescription: >-\n  Official Antigravity guide.\n---\n'),
        wFile(join(fakeHome, '.gemini', 'antigravity', 'builtin', 'skills', 'swarm_monitor', 'SKILL.md'), '---\nname: swarm_monitor\ndescription: Internal monitor\ndisable-slash-command: true\n---\n'),
        wFile(join(root, 'xerxes', 'skills', 'immortals-coordinator', 'SKILL.md'), '---\nname: immortals-coordinator\ndescription: Xerxes native swarm coordinator\n---\n'),
      ])

      const agyClassified = classifyAcpRuntimeFeatures({
        provider: 'antigravity', agentName: 'Antigravity', cwd: root, homeDir: fakeHome,
        rawCommands: [
          { name: 'goal', description: 'Run until goal completes', input_hint: '<objective>' },
          { name: 'swarm', description: 'Run AGY swarm' },
          { name: 'resume-tailor', description: 'Customize resume for target roles' },
          { name: 'antigravity-guide', description: 'Official Antigravity guide.' },
        ],
      })
      expect(agyClassified.available_commands).toEqual([
        { name: 'goal', description: 'Run until goal completes', input_hint: '<objective>', kind: 'command', source: 'Antigravity' },
        { name: 'swarm', description: 'Run AGY swarm', kind: 'command', source: 'Antigravity' },
        { name: 'resume-tailor', description: 'Customize resume for target roles', kind: 'skill', source: 'Workspace' },
        { name: 'antigravity-guide', description: 'Official Antigravity guide.', kind: 'skill', source: 'Antigravity' },
      ])
      expect(agyClassified.discovered_skills).toEqual([
        { name: 'resume-tailor', description: 'Customize resume for target roles', source: 'Workspace', path: join(root, '.agents', 'skills', 'resume-tailor', 'SKILL.md'), slash_command: '/resume-tailor' },
        { name: 'antigravity-guide', description: 'Official Antigravity guide.', source: 'Antigravity', path: join(fakeHome, '.gemini', 'antigravity', 'builtin', 'skills', 'antigravity_guide', 'SKILL.md'), slash_command: '/antigravity-guide' },
      ])
      expect(agyClassified.discovered_skills.some(s => s.name.includes('immortals') || s.name === 'swarm_monitor')).toBe(false)

      await Promise.all([
        wFile(join(root, '.claude', 'skills', 'release-check', 'SKILL.md'), '---\nname: release-check\ndescription: Verify release readiness\n---\n'),
        wFile(join(root, '.claude', 'commands', 'deploy.md'), '---\ndescription: Deploy workspace build\n---\nRun deploy steps\n'),
        wFile(join(fakeHome, '.claude', 'commands', 'audit.md'), '# Security Audit\nCheck all auth paths.\n'),
        mkdir(join(fakeHome, '.claude', 'skills'), { recursive: true }),
      ])
      await symlink(join(root, '.agents', 'skills', 'resume-tailor'), join(fakeHome, '.claude', 'skills', 'resume-tailor'))

      expect(discoverRuntimeSkillEntries({ provider: 'claude-code', cwd: root, homeDir: fakeHome }).map(e => `${e.name}:${e.kind}:${e.source}`))
        .toEqual(['release-check:skill:Workspace', 'deploy:command:Workspace', 'resume-tailor:skill:Claude Code', 'audit:command:Claude Code'])
      const claudeClassified = classifyAcpRuntimeFeatures({
        provider: 'claude-code', agentName: 'Claude Code', cwd: root, homeDir: fakeHome,
        includeFilesystemUnlisted: true, rawCommands: [{ name: 'compact', description: 'Compact Claude context' }],
      })
      expect(claudeClassified.discovered_skills.map(s => s.name)).toEqual(['release-check', 'resume-tailor'])
      expect(claudeClassified.available_commands.filter(c => c.kind === 'command').map(c => c.name)).toEqual(['compact', 'deploy', 'audit'])
      expect(claudeClassified.discovered_skills.some(s => s.name.includes('immortals'))).toBe(false)

      expect(normalizeAcpSessionUpdate('gen-1', {
        sessionUpdate: 'available_commands_update',
        availableCommands: [
          { name: '/lint', description: 'Run linter', input: { hint: '[--fix]' } },
          { name: 'db-migrate', description: 'Run DB migration skill', _meta: { kind: 'skill', source: 'Plugin' } },
        ],
      })).toEqual([{
        type: 'available_commands', sessionId: 'gen-1',
        commands: [
          { name: 'lint', description: 'Run linter', input_hint: '[--fix]' },
          { name: 'db-migrate', description: 'Run DB migration skill', kind: 'skill', source: 'Plugin' },
        ],
      }])

      const genericHost = new DaemonAcpBridgeHost({
        homeDir: fakeHome,
        discoverAgents: () => [makeAcpAgentInfo({ command: '/usr/local/bin/custom-acp', binaryPath: '/usr/local/bin/custom-acp', description: 'Custom ACP runtime' })],
        createAcpClient: opts => {
          const h = createInMemoryAcpTransport((frame, harness) => {
            if (frame.method === 'initialize') {
              rpcOk(harness, frame.id, {
                protocolVersion: 1,
                agentInfo: { name: 'Custom ACP Runtime', title: 'Custom ACP Studio', version: '3.2.1' },
                agentCapabilities: {
                  loadSession: true,
                  promptCapabilities: { image: true, audio: true, embeddedContext: true },
                  sessionCapabilities: { resume: {}, close: {}, load: {}, list: {}, additionalDirectories: {} },
                  mcpCapabilities: { http: true, sse: true },
                  _meta: { vendor: { streaming: true } },
                },
                authMethods: [{ id: 'api-key', name: 'API Key', description: 'Use vendor API key' }],
              })
            } else if (frame.method === 'session/new') {
              pushUpd(harness, 'gen-sess-1', {
                sessionUpdate: 'available_commands_update',
                availableCommands: [
                  { name: 'lint', description: 'Run linter', input: { hint: '[--fix]' } },
                  { name: 'db-migrate', description: 'DB migration helper', _meta: { kind: 'skill', source: 'Vendor' } },
                ],
              })
              rpcOk(harness, frame.id, {
                sessionId: 'gen-sess-1',
                configOptions: [
                  { id: 'model', name: 'Model', category: 'model', type: 'select', currentValue: 'vendor-pro', options: [{ value: 'vendor-pro', name: 'Vendor Pro' }] },
                  { id: 'web_search', name: 'Web Search', type: 'boolean', currentValue: true, options: [{ value: 'true', name: 'Enabled' }, { value: 'false', name: 'Disabled' }] },
                  { id: 'system_persona', name: 'Persona', type: 'string', currentValue: 'terse', options: [] },
                ],
              })
            }
          })
          return new AcpStdioClient({ ...opts, transport: h.transport })
        },
      })

      const genericConn = await genericHost.connect({ sessionId: 'gen-local-1', agentId: 'custom-acp', cwd: root })
      expect(genericConn.ok).toBe(true)
      if (genericConn.ok) {
        expect(genericConn.binding.agent_title).toBe('Custom ACP Studio')
        expect(genericConn.binding.agent_version).toBe('3.2.1')
        expect(genericConn.binding.capabilities).toEqual({
          prompt: { image: true, audio: true, embedded_context: true },
          session: { load: true, resume: true, list: true, fork: false, close: true, additional_directories: true },
          mcp: { http: true, sse: true },
          auth_methods: [{ id: 'api-key', name: 'API Key', description: 'Use vendor API key' }],
          meta: { vendor: { streaming: true } },
        })
        expect(genericConn.binding.config_options).toEqual([
          { id: 'model', name: 'Model', category: 'model', type: 'select', current_value: 'vendor-pro', options: [{ value: 'vendor-pro', name: 'Vendor Pro' }] },
          { id: 'web_search', name: 'Web Search', type: 'boolean', current_value: true, options: [{ value: 'true', name: 'Enabled' }, { value: 'false', name: 'Disabled' }] },
          { id: 'system_persona', name: 'Persona', type: 'string', current_value: 'terse', options: [] },
        ])
        expect(genericConn.binding.discovered_skills).toEqual([{ name: 'db-migrate', description: 'DB migration helper', source: 'Vendor', slash_command: '/db-migrate' }])
        expect(genericConn.binding.available_commands).toEqual([
          { name: 'lint', description: 'Run linter', input_hint: '[--fix]', kind: 'command', source: 'Custom ACP' },
          { name: 'db-migrate', description: 'DB migration helper', kind: 'skill', source: 'Vendor' },
        ])
      }
      await genericHost.disposeAll()

      const claudeInitEvents: AcpBridgeStreamEvent[] = []
      const claudeRunner = new ClaudeStreamJsonRunner({
        binaryPath: '/usr/local/bin/claude',
        cwd: root,
        spawn: (): ClaudeStreamJsonProcess => ({
          stdout: ndjsonStream([
            { type: 'system', subtype: 'init', session_id: 'cc-disc-1', model: 'claude-sonnet-4-6', slash_commands: ['compact', 'review'], skills: ['release-check'] },
            { type: 'result', subtype: 'success', session_id: 'cc-disc-1', result: 'ok' },
          ]),
          stderr: null, exited: Promise.resolve(0), kill: () => undefined,
        }),
      })
      await claudeRunner.prompt({ text: 'hi', onEvent: ev => claudeInitEvents.push(ev) })
      expect(claudeInitEvents.find(ev => ev.type === 'available_commands')).toEqual({
        type: 'available_commands',
        commands: [
          { name: 'release-check', kind: 'skill', source: 'Claude Code' },
          { name: 'compact', kind: 'command', source: 'Claude Code' },
          { name: 'review', kind: 'command', source: 'Claude Code' },
        ],
      })
    })
  })
})

describe('Codex ACP compatibility', () => {
  const agent: AcpExternalAgentInfo = {
    id: 'codex', name: 'Codex', provider: 'codex', available: true, transport: 'acp',
    command: 'codex-acp', description: 'Codex ACP',
  }
  const image = { data: 'iVBORw0KGgo=', mediaType: 'image/png' }

  test('discovers the managed adapter outside PATH without superseding explicit commands or global installs', () => {
    const home = join(tmpdir(), 'Account With Spaces')
    const data = process.platform === 'darwin' ? join(home, 'Library', 'Application Support', 'Zed') : join(home, '.local', 'share', 'zed')
    const adapter = join(data, 'external_agents', 'registry', 'npx', 'codex-acp', 'node_modules', '@agentclientprotocol', 'codex-acp', 'dist', 'index.js')
    const bin = join(home, '.local', 'bin')
    const installed = new Set([join(bin, 'codex'), join(bin, 'bun')])
    const discover = (env = {}) => discoverExternalAcpAgents({
      env: { HOME: home, PATH: bin, ...env }, binaryExists: path => installed.has(path), readConfigText: () => undefined,
    }).find(item => item.id === 'codex')
    expect(discover()?.transport).toBe('codex-exec-json')
    installed.add(adapter)
    if (process.platform === 'darwin') {
      installed.add('/opt/homebrew/bin/codex')
      expect(discover({ PATH: '/opt/homebrew/bin:/usr/bin' })?.env?.CODEX_PATH).toBe(join(bin, 'codex'))
      installed.delete('/opt/homebrew/bin/codex')
    }
    if (process.platform === 'darwin' || process.platform === 'linux') {
      expect(discover()).toMatchObject({ transport: 'acp', args: [adapter], env: { CODEX_PATH: join(bin, 'codex') } })
      expect(discover({ CODEX_PATH: '/opt/custom/codex' })?.env).toBeUndefined()
      installed.delete(join(bin, 'codex'))
      expect(discover()?.env).toBeUndefined()
      expect(discover()?.transport).toBe('acp')
      installed.add(join(bin, 'codex'))
    }
    installed.add(join(bin, 'codex-acp'))
    expect(discover()?.binaryPath).toBe(join(bin, 'codex-acp'))
    if (process.platform !== 'win32') expect(discover()?.env?.CODEX_PATH).toBe(join(bin, 'codex'))
    expect(discover({ XERXES_CODEX_ACP_CMD: 'codex-acp' })?.env).toBeUndefined()
    expect(discover({ XERXES_CODEX_ACP_CMD: 'missing-custom-command' })?.available).toBe(false)
  })

  test('Codex flags a configured-only model before sending and clears it on a supported selection', async () => {
    const current = 'gpt-6.3-astra'
    const offered = 'gpt-6.2-sol'
    const config = (stale: boolean) => [
      {
        id: 'model', category: 'model', type: 'select', name: 'Model', currentValue: stale ? current : offered,
        options: [
          ...(stale ? [{ value: current, name: '6.3 Astra', description: null }] : []),
          { value: offered, name: '6.2 Sol', description: 'Listed model' },
        ],
      },
      ...(!stale ? [{
        id: 'reasoning_effort', name: 'Reasoning effort', type: 'select', category: 'thought_level',
        currentValue: 'high', options: [{ value: 'high', name: 'High' }, { value: 'max', name: 'Max' }],
      }] : []),
    ]
    const models = { currentModelId: current + '[high]', availableModels: [{ modelId: offered + '[high]', name: '6.2 Sol (high)' }] }
    const input = { models, configOptions: config(true) }
    expect(extractAcpSessionModelAndModeState(input).current_model_unavailable).toBeUndefined()
    expect(extractAcpSessionModelAndModeState({ provider: 'codex', configOptions: config(true) }).current_model_unavailable).toBeUndefined()
    expect(extractAcpSessionModelAndModeState({ ...input, provider: 'codex', models: { ...models, availableModels: [{ modelId: current + '[low]' }] } }).current_model_unavailable).toBeUndefined()

    let prompts = 0
    const host = new DaemonAcpBridgeHost({
      discoverAgents: () => [agent],
      createAcpClient: opts => {
        const harness = createInMemoryAcpTransport((frame, h) => {
          if (frame.method === 'initialize') rpcOk(h, frame.id, { protocolVersion: 1, agentCapabilities: {} })
          else if (frame.method === 'session/new') rpcOk(h, frame.id, { sessionId: 'native', ...input })
          else if (frame.method === 'session/set_config_option') rpcOk(h, frame.id, { configOptions: config(false) })
          else if (frame.method === 'session/prompt') { prompts++; rpcOk(h, frame.id, { stopReason: 'end_turn' }) }
          else if (frame.id !== undefined) rpcOk(h, frame.id, {})
        })
        return new AcpStdioClient({ ...opts, transport: harness.transport })
      },
    })
    try {
      const connected = await host.connect({ sessionId: 'bad-default', cwd: tmpdir(), agentId: 'codex' })
      if (!connected.ok) throw new Error(connected.error)
      expect(connected.binding.current_model_unavailable).toBe(true)
      const ask = () => host.runPrompt({ sessionId: 'bad-default', text: 'hello', onEvent: () => {} })
      await expect(ask()).rejects.toThrow('Choose another model')
      expect(prompts).toBe(0)
      expect((await host.setModel('bad-default', current)).ok).toBe(false)
      const changed = await host.setModel('bad-default', offered)
      if (!changed.ok) throw new Error(changed.error)
      expect(changed.binding.current_model_unavailable).toBeUndefined()
      expect(changed.binding.thought_levels?.map(option => option.id)).toEqual(['high', 'max'])
      await ask()
      expect(prompts).toBe(1)
    } finally { await host.disposeAll() }
  })

  test('uses the Codex v1 envelope during auth, connect and resume, preserves native controls and streams images', async () => {
    const frames: Record<string, unknown>[] = []
    const launches: Array<string | undefined> = []
    const host = new DaemonAcpBridgeHost({
      discoverAgents: () => [{ ...agent, env: { CODEX_PATH: '/local/bin/codex' } }],
      createAcpClient: opts => {
        launches.push(opts.env?.CODEX_PATH)
        const harness = createInMemoryAcpTransport((frame, h) => {
          frames.push(frame)
          const params = frame.params as Record<string, unknown>
          if (frame.method === 'initialize') {
            if (params.protocolVersion !== 1 || !params.clientInfo) {
              h.pushAgentFrame({ jsonrpc: '2.0', id: frame.id, error: { code: -32602, message: 'invalid initialize params' } })
              return
            }
            rpcOk(h, frame.id, { protocolVersion: 1, agentCapabilities: { promptCapabilities: { image: true }, sessionCapabilities: { resume: {}, close: {} } } })
          } else if (frame.method === 'session/new' || frame.method === 'session/resume') {
            const option = (id: string, category: string, values: string[]) => ({
              type: 'select', id, name: id, category, currentValue: values[0], options: values.map(value => ({ value, name: value })),
            })
            rpcOk(h, frame.id, {
              sessionId: 'native-thread',
              configOptions: [
                option('mode', 'mode', ['agent', 'read-only', 'workspace-write', 'agent-full-access']),
                option('reasoning_effort', 'thought_level', ['high', 'low']),
                option('model', 'model', ['one', 'two']),
              ],
            })
          } else if (frame.method === 'session/prompt') {
            pushUpd(h, 'native-thread', { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'reply' } })
            rpcOk(h, frame.id, { stopReason: 'end_turn' })
          } else if (frame.id !== undefined) rpcOk(h, frame.id, {})
        })
        return new AcpStdioClient({ ...opts, transport: harness.transport })
      },
    })
    const session = { sessionId: 'test', agentId: 'codex', cwd: tmpdir() }
    try {
      expect((await host.authenticate({ ...session, methodId: 'chatgpt' })).ok).toBe(true)
      const connected = await host.connect({ ...session, initialModeId: 'manual' })
      if (!connected.ok) throw new Error(connected.error)
      expect(connected.binding.current_mode).toBe('read-only')
      expect(connected.binding.modes?.map(m => m.id)).toEqual(['agent', 'read-only', 'workspace-write', 'agent-full-access'])
      expect((await host.setConfigOption('test', 'thought_level', 'low')).ok).toBe(true)
      expect((await host.setModel('test', 'two')).ok).toBe(true)
      expect((await host.runPrompt({ sessionId: 'test', text: 'image', images: [image], onEvent: () => {} })).assistantText).toBe('reply')
      expect(frames.find(f => f.method === 'session/prompt')?.params).toMatchObject({
        sessionId: 'native-thread', prompt: [{ type: 'text', text: 'image' }, { type: 'image', data: image.data, mimeType: image.mediaType }],
      })
      expect(frames.filter(f => f.method === 'session/set_config_option').map(f => f.params)).toMatchObject([
        { configId: 'mode', value: 'read-only' }, { configId: 'reasoning_effort', value: 'low' }, { configId: 'model', value: 'two' },
      ])
      await host.disconnect('test')
      expect((await host.connect({ ...session, resumeSessionId: 'native-thread' })).ok).toBe(true)
      expect(frames.find(f => f.method === 'session/resume')?.params).toMatchObject({ sessionId: 'native-thread' })
      expect(frames.filter(f => f.method === 'initialize')).toHaveLength(3)
      expect(launches).toEqual(Array(3).fill('/local/bin/codex'))
      expect((await host.connect({ ...session, initialModeId: 'missing' })).ok).toBe(false)
      expect(host.hasActiveBridge('test')).toBe(false)
    } finally { await host.disposeAll() }
  })

  test('Codex side sessions select read-only mode before prompting and stop if the adapter keeps write access', async () => {
    const calls: string[] = []
    let mode = 'agent'
    let accepted = true
    let newSessions = 0
    const host = new DaemonAcpBridgeHost({
      discoverAgents: () => [agent],
      createAcpClient: opts => {
        const harness = createInMemoryAcpTransport((frame, h) => {
          const params = frame.params as Record<string, unknown>
          if (frame.method === 'initialize') rpcOk(h, frame.id, { protocolVersion: 1, agentCapabilities: { sessionCapabilities: { fork: {}, close: {} } } })
          else if (frame.method === 'session/new' || frame.method === 'session/fork') {
            const sessionId = frame.method === 'session/fork' ? 'fork' : ++newSessions === 1 ? 'main' : 'new'
            mode = 'agent'
            rpcOk(h, frame.id, {
              sessionId,
              configOptions: [{ type: 'select', id: 'mode', category: 'mode', name: 'Mode', currentValue: mode, options: ['agent', 'read-only'].map(value => ({ value, name: value })) }],
            })
          } else if (frame.method === 'session/set_config_option') {
            calls.push(`${params.sessionId} ${params.configId} ${params.value}`)
            if (accepted) mode = String(params.value)
            rpcOk(h, frame.id, { currentModeId: mode })
          } else if (frame.method === 'session/prompt') {
            calls.push(`${params.sessionId} prompt ${mode}`)
            pushUpd(h, String(params.sessionId), { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'answer' } })
            rpcOk(h, frame.id, { stopReason: 'end_turn' })
          } else if (frame.method === 'session/close') {
            calls.push(`${params.sessionId} close`)
            rpcOk(h, frame.id, {})
          } else if (frame.id !== undefined) rpcOk(h, frame.id, {})
        })
        return new AcpStdioClient({ ...opts, transport: harness.transport })
      },
    })
    try {
      expect((await host.connect({ sessionId: 'test', agentId: 'codex', cwd: tmpdir() })).ok).toBe(true)
      const request = { sessionId: 'test', prompt: 'side' }
      expect(await host.runSideQuestion(request)).toMatchObject({ ok: true, answer: 'answer' })
      expect(await host.runSideQuestion({ ...request, useFork: false })).toMatchObject({ ok: true, answer: 'answer' })
      accepted = false
      expect(await host.runSideQuestion(request)).toMatchObject({ ok: false })
      expect(calls).toEqual([
        'fork mode read-only', 'fork prompt read-only', 'fork close',
        'new mode read-only', 'new prompt read-only', 'new close',
        'fork mode read-only', 'fork close',
      ])
      expect(host.getBinding('test')?.current_mode).toBe('agent')
    } finally { await host.disposeAll() }
  })

  test('CLI fallback passes private image files on new and resumed turns and cleans them up even on failure', async () => {
    const calls: string[][] = []
    const paths: string[] = []
    const host = new DaemonAcpBridgeHost({
      discoverAgents: () => [{ ...agent, command: 'codex', transport: 'codex-exec-json' }],
      createCodexRunner: opts => new CodexExecJsonRunner({
        ...opts,
        spawn: (_, args) => {
          calls.push([...args])
          const path = args[args.indexOf('--image') + 1]!
          paths.push(path)
          expect(readFileSync(path).toString('base64')).toBe(image.data)
          if (process.platform !== 'win32') expect(statSync(path).mode & 0o077).toBe(0)
          if (calls.length === 3) throw new Error('test spawn failed')
          return { stdout: new Response('{"type":"thread.started","thread_id":"thread"}\n{"type":"turn.completed"}\n').body!, exited: Promise.resolve(0), kill() {} }
        },
      }),
    })
    const prompt = { sessionId: 'cli', text: 'describe', images: [image], onEvent: () => {} }
    try {
      const connected = await host.connect({ sessionId: 'cli', agentId: 'codex', cwd: tmpdir(), initialModeId: 'manual' })
      expect(connected.ok && connected.binding.capabilities?.prompt.image).toBe(true)
      expect((await host.runPrompt(prompt)).stopReason).toBe('end_turn')
      expect((await host.runPrompt(prompt)).stopReason).toBe('end_turn')
      expect((await host.runPrompt(prompt)).error).toContain('test spawn failed')
      expect(calls[0]).toContain('--image')
      expect(calls[1]?.slice(0, 2)).toEqual(['exec', 'resume'])
      expect(calls[1]).toContain('thread')
      expect(calls[1]).toContain('sandbox_mode="read-only"')
      expect(paths).toHaveLength(3)
      for (const path of paths) expect(existsSync(path)).toBe(false)
      expect((await host.runPrompt({ ...prompt, images: [{ ...image, data: 'YmFk' }] })).stopReason).toBe('error')
      expect(calls).toHaveLength(3)
    } finally { await host.disposeAll() }
  })

  test('CLI disconnects and truncated output never report a successful turn', async () => {
    for (const code of [null, 0, 1]) {
      const runner = new CodexExecJsonRunner({
        binaryPath: 'codex', cwd: tmpdir(),
        spawn: () => ({ stdout: new Response('{"type":"turn.started"}\n').body!, exited: Promise.resolve(code), kill() {} }),
      })
      await expect(runner.prompt({ text: 'test', onEvent: () => {} })).rejects.toThrow('Codex CLI failed')
    }
  })
})
