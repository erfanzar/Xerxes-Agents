// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { mkdir, symlink, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { AcpStdioClient } from '../src/acp/client.js'
import { DaemonAcpBridgeHost } from '../src/daemon/acpBridgeHost.js'
import { previewWorkspaceFile, previewWorkspaceFileRich } from '../src/daemon/filePreview.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import type { DaemonTransportConnection } from '../src/daemon/transport.js'
import { DaemonWebSocketGateway, isLoopbackHost } from '../src/daemon/websocketGateway.js'
import type { JsonRpcPayload } from '../src/protocol/jsonRpc.js'
import {
  AGY_TEST_AGENTS,
  createInMemoryAcpTransport,
  makeAcpAgentInfo,
  SAMPLE_PNG_BASE64,
  type InMemoryAcpHarness,
} from './support/acpHarness.js'
import { InMemoryDaemonClient } from './support/daemonHarness.js'
import { scriptedLlm } from './support/mockProvider.js'
import { runTestGit, waitUntil, withEnv, withTempDir } from './support/tempWorkspace.js'

const PNG_1X1 = Buffer.from(SAMPLE_PNG_BASE64, 'base64')
const ALL_PREVIEW_KINDS = { kinds: new Set(['table', 'image', 'pdf', 'sheet', 'document', 'html'] as const), sheet: 0 }
const AGENTS = [
  ...AGY_TEST_AGENTS,
  makeAcpAgentInfo({ command: '/usr/local/bin/custom-acp', binaryPath: '/usr/local/bin/custom-acp', description: 'Generic ACP agent' }),
]

const rpcOk = (h: InMemoryAcpHarness, id: unknown, result: unknown) => h.pushAgentFrame({ jsonrpc: '2.0', id, result })
const wFile = async (path: string, content: string | Buffer) => {
  await mkdir(dirname(path), { recursive: true })
  await writeFile(path, content)
}

async function withComplianceEnv<T>(prefix: string, body: (ctx: { tmp: string; workspace: string; home: string; xHome: string }) => Promise<T>): Promise<T> {
  return withTempDir(async tmp => {
    const workspace = join(tmp, 'workspace')
    const home = join(tmp, 'home')
    const xHome = join(tmp, 'xerxes-home')
    await Promise.all([mkdir(workspace, { recursive: true }), mkdir(xHome, { recursive: true })])
    return withEnv({ XERXES_HOME: xHome }, () => body({ tmp, workspace, home, xHome }))
  }, prefix)
}

type InternalDaemonDispatch = {
  localSuperagentConnections: WeakSet<DaemonTransportConnection>
  dispatch(
    connection: DaemonTransportConnection,
    request: { readonly jsonrpc: '2.0'; readonly id: string; readonly method: string; readonly params: JsonRpcPayload },
  ): Promise<JsonRpcPayload>
}

describe('Antigravity Terms §6(b)/(c) & Daemon Security Compliance', () => {
  test('V1: runAcpAuxiliaryPrompt blocks Antigravity for git.commitMessage and agentPreset.projectGenerate while preserving native fallback and non-AGY ACP', async () => {
    await withComplianceEnv('xrx-agy-v1-', async ({ tmp, workspace }) => {
      await wFile(join(workspace, 'app.ts'), 'export const value = 1\n')
      await runTestGit(workspace, ['init'])
      await runTestGit(workspace, ['add', 'app.ts'])
      await runTestGit(workspace, ['commit', '-m', 'chore: initial commit'])
      await wFile(join(workspace, 'app.ts'), 'export const value = 2\n')

      const agyFrames: Array<Record<string, unknown>> = []
      const customFrames: Array<Record<string, unknown>> = []
      const acpHost = new DaemonAcpBridgeHost({
        discoverAgents: () => AGENTS,
        resolveBinary: cmd => cmd,
        createAcpClient: options => {
          const isAgy = options.command.endsWith('/agy') || options.command === 'agy'
          const harness = createInMemoryAcpTransport((frame, h) => {
            const log = isAgy ? agyFrames : customFrames
            log.push(frame)
            if (frame.method === 'initialize') {
              rpcOk(h, frame.id, {
                protocolVersion: 1,
                agentInfo: isAgy ? { name: 'antigravity', title: 'Antigravity', version: '2.40.0' } : { name: 'custom-acp', title: 'Custom ACP', version: '1.0.0' },
                agentCapabilities: { loadSession: true },
              })
            } else if (frame.method === 'session/new') {
              const count = log.filter(f => f.method === 'session/new').length
              rpcOk(h, frame.id, { sessionId: isAgy ? `agy-ext-${count}` : `custom-ext-${count}`, configOptions: [] })
            } else if (frame.method === 'session/prompt') {
              const sessionId = (frame.params as { sessionId?: string } | undefined)?.sessionId ?? 'custom-ext-1'
              h.pushAgentFrame({
                jsonrpc: '2.0', method: 'session/update',
                params: { sessionId, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: '---\nname: acp-reviewer\ndescription: Custom ACP generated agent\n---\nReview carefully.' } } },
              })
              rpcOk(h, frame.id, { stopReason: 'end_turn' })
            }
          })
          return new AcpStdioClient({ ...options, transport: harness.transport })
        },
      })

      // 1. No native model configured
      const server1 = new DaemonServer({
        socketPath: join(tmp, 'daemon-no-model.sock'),
        projectDirectory: workspace,
        runtime: new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: workspace, sessionDirectory: join(tmp, 'sessions-1') }),
        acpBridgeHost: acpHost,
        autoTitle: false,
        autoSnapshotTurns: false,
      })
      const client1 = new InMemoryDaemonClient(server1)
      try {
        const opened = await client1.call('session.open', { session_key: 'agy-only', project_dir: workspace })
        expect((await client1.call('acp.connect', { session_id: (opened.session as { id: string }).id, agent_id: 'antigravity', cwd: workspace })).ok).toBe(true)

        const newBefore = agyFrames.filter(f => f.method === 'session/new').length
        const promptBefore = agyFrames.filter(f => f.method === 'session/prompt').length
        expect(await client1.call('git.commitMessage', { session_key: 'agy-only' })).toMatchObject({
          ok: false, error: expect.stringContaining('Select a model before generating a commit message'),
        })
        expect(await client1.call('agentPreset.projectGenerate', { session_key: 'agy-only', description: 'Review code for bugs' })).toMatchObject({
          ok: false, error: expect.stringContaining('Select a model before generating an agent'),
        })
        expect(agyFrames.filter(f => f.method === 'session/new').length).toBe(newBefore)
        expect(agyFrames.filter(f => f.method === 'session/prompt').length).toBe(promptBefore)

        const customOpened = await client1.call('session.open', { session_key: 'custom-sess', project_dir: workspace })
        expect((await client1.call('acp.connect', { session_id: (customOpened.session as { id: string }).id, agent_id: 'custom-acp', cwd: workspace })).ok).toBe(true)
        expect(await client1.call('agentPreset.projectGenerate', { session_key: 'custom-sess', description: 'Generate custom reviewer' })).toMatchObject({ ok: true, id: 'acp-reviewer' })
        expect(customFrames.filter(f => f.method === 'session/prompt').length).toBeGreaterThanOrEqual(1)
      } finally {
        client1.close()
        await server1.stop()
      }

      // 2. Native model + client factory fallback while AGY is connected
      let nativeGenerateCalls = 0
      const agyFramesFallback: Array<Record<string, unknown>> = []
      const acpHostFallback = new DaemonAcpBridgeHost({
        discoverAgents: () => AGENTS,
        resolveBinary: cmd => cmd,
        createAcpClient: options => {
          const harness = createInMemoryAcpTransport((frame, h) => {
            agyFramesFallback.push(frame)
            if (frame.method === 'initialize') rpcOk(h, frame.id, { protocolVersion: 1, agentInfo: { name: 'antigravity', title: 'Antigravity', version: '2.40.0' }, agentCapabilities: { loadSession: true } })
            else if (frame.method === 'session/new') rpcOk(h, frame.id, { sessionId: 'agy-fallback-1', configOptions: [] })
          })
          return new AcpStdioClient({ ...options, transport: harness.transport })
        },
      })
      const nativeFallbackLlm = scriptedLlm([{ text: '---\nname: native-reviewer\ndescription: Native fallback agent\n---\nInspect code.' }])
      const server2 = new DaemonServer({
        socketPath: join(tmp, 'daemon-fallback.sock'),
        projectDirectory: workspace,
        runtime: new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: workspace, sessionDirectory: join(tmp, 'sessions-2'), model: 'native-fallback-model' }),
        acpBridgeHost: acpHostFallback,
        autoTitle: false,
        autoSnapshotTurns: false,
        projectAgentClientFactory: () => ({
          ...nativeFallbackLlm,
          async complete(req) { nativeGenerateCalls += 1; return nativeFallbackLlm.complete!(req) },
        }),
      })
      const client2 = new InMemoryDaemonClient(server2)
      try {
        const opened = await client2.call('session.open', { session_key: 'agy-native-fallback', project_dir: workspace, model: 'native-fallback-model' })
        expect((await client2.call('acp.connect', { session_id: (opened.session as { id: string }).id, agent_id: 'antigravity', cwd: workspace })).ok).toBe(true)

        const newBefore = agyFramesFallback.filter(f => f.method === 'session/new').length
        expect(await client2.call('agentPreset.projectGenerate', { session_key: 'agy-native-fallback', description: 'Fallback to native provider' })).toMatchObject({ ok: true, id: 'native-reviewer' })
        expect(nativeGenerateCalls).toBe(1)
        expect(agyFramesFallback.filter(f => f.method === 'session/new').length).toBe(newBefore)
        expect(agyFramesFallback.filter(f => f.method === 'session/prompt').length).toBe(0)
      } finally {
        client2.close()
        await server2.stop()
      }
    })
  })

  test('V3a: filePreview blocks credential files, provider-accounts, and ~/.gemini/antigravity(-cli) globally while allowing workspace files and explicit AGY brain roots', async () => {
    await withComplianceEnv('xrx-agy-v3a-unit-', async ({ workspace, home }) => {
      const agyCliDir = join(home, '.gemini', 'antigravity-cli')
      const agyDir = join(home, '.gemini', 'antigravity')
      const ownedBrain = join(agyCliDir, 'brain', 'owned-session-1')
      const otherBrain = join(agyCliDir, 'brain', 'other-session-2')
      const providerAccountsAgy = join(home, '.xerxes', 'provider-accounts', 'agy')

      const cliOauthToken = join(agyCliDir, 'antigravity-oauth-token')
      const agyOauthToken = join(agyDir, 'antigravity-oauth-token')
      const cliSettings = join(agyCliDir, 'settings.json')
      const agyEnvJson = join(providerAccountsAgy, 'env.json')
      const agyProviderNote = join(providerAccountsAgy, 'notes.txt')
      const profilesJson = join(home, '.xerxes', 'profiles.json')
      const codexAuthJson = join(home, '.codex', 'auth.json')
      const claudeCredsJson = join(home, '.claude', '.credentials.json')
      const otherBrainPlan = join(otherBrain, 'secret_plan.md')
      const ownedPlan = join(ownedBrain, 'implementation_plan.md')
      const ownedImg = join(ownedBrain, 'render.png')
      const geminiRule = join(home, '.gemini', 'config', 'GEMINI.md')

      await Promise.all([
        wFile(cliOauthToken, 'synthetic-oauth-token-1'),
        wFile(agyOauthToken, 'synthetic-oauth-token-2'),
        wFile(cliSettings, '{"modelProvider":"gemini"}'),
        wFile(agyEnvJson, '{"GEMINI_API_KEY":"synthetic-key"}'),
        wFile(agyProviderNote, 'account-secret-note'),
        wFile(profilesJson, '{"profiles":{"test":{"api_key":"synthetic"}}}'),
        wFile(codexAuthJson, '{"tokens":{"access_token":"synthetic"}}'),
        wFile(claudeCredsJson, '{"claudeAiOauth":{"accessToken":"synthetic"}}'),
        wFile(otherBrainPlan, '# Other Session Private Plan\n'),
        wFile(ownedPlan, '# Owned Plan\n'),
        wFile(ownedImg, PNG_1X1),
        wFile(geminiRule, '# Global Rules\n'),
        wFile(join(workspace, 'env.json'), '{"local":"ok"}'),
      ])
      const brainEscapeLink = join(ownedBrain, 'token_link.txt')
      await symlink(cliOauthToken, brainEscapeLink)

      const policy = { allowGlobalRead: true, blockedExternalRoots: [agyCliDir, agyDir, join(home, '.xerxes', 'provider-accounts')] }
      const bareGlobalPolicy = { allowGlobalRead: true }

      for (const blocked of [
        cliOauthToken, agyOauthToken, cliSettings, agyEnvJson, agyProviderNote, profilesJson,
        codexAuthJson, claudeCredsJson, otherBrainPlan, brainEscapeLink, join(agyCliDir, 'antigravity-oauth-token.missing'),
      ]) {
        await expect(previewWorkspaceFile(workspace, blocked, [ownedBrain], policy)).rejects.toThrow('File preview is limited to the selected workspace')
        await expect(previewWorkspaceFileRich(workspace, blocked, ALL_PREVIEW_KINDS, [ownedBrain], policy)).rejects.toThrow('File preview is limited to the selected workspace')
        await expect(previewWorkspaceFile(workspace, blocked, [ownedBrain], bareGlobalPolicy)).rejects.toThrow('File preview is limited to the selected workspace')
      }

      expect(await previewWorkspaceFile(workspace, ownedPlan, [ownedBrain], policy)).toMatchObject({ ok: true, read_only: true, content: '# Owned Plan\n' })
      expect(await previewWorkspaceFileRich(workspace, ownedImg, ALL_PREVIEW_KINDS, [ownedBrain], policy)).toMatchObject({ ok: true, kind: 'image', media_type: 'image/png', read_only: true })
      expect(await previewWorkspaceFile(workspace, 'env.json', [ownedBrain], policy)).toMatchObject({ ok: true, path: 'env.json', content: '{"local":"ok"}' })
      expect(await previewWorkspaceFile(workspace, geminiRule, [ownedBrain], policy)).toMatchObject({ ok: true, read_only: true, content: '# Global Rules\n' })
    })
  })

  test('V3a: DaemonServer workspace.filePreview and /file block AGY OAuth tokens & Xerxes secrets while serving owned AGY brain previews & safe skill subdirs', async () => {
    await withComplianceEnv('xrx-agy-v3a-server-', async ({ tmp, workspace, home: fakeHome, xHome }) => {
      const extId = 'a1b2c3d4-0000-4000-8000-000000000001'
      const agyCliDir = join(fakeHome, '.gemini', 'antigravity-cli')
      const agyDir = join(fakeHome, '.gemini', 'antigravity')
      const ownedBrain = join(agyCliDir, 'brain', extId)
      const cliOauthToken = join(agyCliDir, 'antigravity-oauth-token')
      const agyOauthToken = join(agyDir, 'antigravity-oauth-token')
      const cliSettings = join(agyCliDir, 'settings.json')
      const otherPlan = join(agyCliDir, 'brain', 'other-conv-999', 'plan.md')
      const agyEnvJson = join(xHome, 'provider-accounts', 'agy', 'env.json')
      const profilesJson = join(xHome, 'profiles.json')
      const ownedPlan = join(ownedBrain, 'plan.md')
      const ownedImg = join(ownedBrain, 'shot.png')
      const safeSkill = join(xHome, 'skills', 'demo', 'SKILL.md')

      await Promise.all([
        wFile(cliOauthToken, 'synthetic-agy-cli-token'),
        wFile(agyOauthToken, 'synthetic-agy-token'),
        wFile(cliSettings, '{"modelProvider":"gemini"}'),
        wFile(otherPlan, '# Unrelated Brain\n'),
        wFile(agyEnvJson, '{"GEMINI_API_KEY":"synthetic-api-key"}'),
        wFile(profilesJson, '{"active":"demo","profiles":{}}'),
        wFile(ownedPlan, '# Owned Brain Plan\n'),
        wFile(ownedImg, PNG_1X1),
        wFile(safeSkill, '---\nname: demo\ndescription: Demo skill\n---\nInstructions.\n'),
      ])

      const acpHost = new DaemonAcpBridgeHost({
        discoverAgents: () => AGENTS,
        resolveBinary: cmd => cmd,
        createAcpClient: options => {
          const harness = createInMemoryAcpTransport((frame, h) => {
            if (frame.method === 'initialize') rpcOk(h, frame.id, { protocolVersion: 1, agentInfo: { name: 'antigravity', title: 'Antigravity', version: '2.40.0' }, agentCapabilities: { loadSession: true } })
            else if (frame.method === 'session/new') rpcOk(h, frame.id, { sessionId: extId, configOptions: [] })
          })
          return new AcpStdioClient({ ...options, transport: harness.transport })
        },
      })

      const server = new DaemonServer({
        socketPath: join(tmp, 'daemon-v3a.sock'),
        projectDirectory: workspace,
        runtime: new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: workspace, sessionDirectory: join(tmp, 'sessions') }),
        acpBridgeHost: acpHost,
        agyBrainHomeDir: fakeHome,
        autoTitle: false,
        autoSnapshotTurns: false,
      })
      const client = new InMemoryDaemonClient(server)
      try {
        const opened = await client.call('session.open', { session_key: 'v3a-sess', project_dir: workspace })
        expect((await client.call('acp.connect', { session_id: (opened.session as { id: string }).id, agent_id: 'antigravity', cwd: workspace })).ok).toBe(true)

        for (const secretPath of [cliOauthToken, agyOauthToken, cliSettings, otherPlan, agyEnvJson, profilesJson]) {
          await expect(client.call('workspace.filePreview', { session_key: 'v3a-sess', path: secretPath })).rejects.toThrow('File preview is limited to the selected workspace')
          await expect(client.call('workspace.filePreview', { session_key: 'v3a-sess', path: secretPath, allow_global: true })).rejects.toThrow('File preview is limited to the selected workspace')
          await expect(client.call('slash', { session_key: 'v3a-sess', command: `/file ${secretPath}` })).rejects.toThrow('File preview is limited to the selected workspace')
        }

        expect(await client.call('workspace.filePreview', { session_key: 'v3a-sess', path: ownedPlan, allow_global: true })).toMatchObject({ ok: true, read_only: true, content: '# Owned Brain Plan\n' })
        expect(await client.call('workspace.filePreview', { session_key: 'v3a-sess', path: ownedImg, kinds: ['image'], allow_global: true })).toMatchObject({ ok: true, kind: 'image', media_type: 'image/png', read_only: true })
        expect(await client.call('workspace.filePreview', { session_key: 'v3a-sess', path: safeSkill })).toMatchObject({ ok: true, read_only: true, content: expect.stringContaining('Demo skill') })
      } finally {
        client.close()
        await server.stop()
      }
    })
  })

  test('V3b: DaemonWebSocketGateway fails closed on non-loopback hosts without authToken while keeping loopback working', async () => {
    for (const host of ['127.0.0.1', '127.0.0.2', '127.255.255.254', 'localhost', 'LOCALHOST', '::1', '[::1]', '0:0:0:0:0:0:0:1', '[0:0:0:0:0:0:0:1]', ' 127.0.0.1 ']) {
      expect(isLoopbackHost(host)).toBe(true)
    }
    for (const host of ['0.0.0.0', '::', '[::]', '192.0.2.1', '198.51.100.10', '203.0.113.5', '127.999.0.1', 'localhost.example.com', 'example.com', '']) {
      expect(isLoopbackHost(host)).toBe(false)
    }

    const noopHandler = async () => {}
    for (const host of ['0.0.0.0', '::', '192.0.2.1']) {
      expect(() => new DaemonWebSocketGateway({ host, port: 0 }, noopHandler)).toThrow(/non-loopback WebSocket listeners require authToken/)
      expect(() => new DaemonWebSocketGateway({ host, port: 0, authToken: '   ' }, noopHandler)).toThrow(/non-loopback WebSocket listeners require authToken/)
    }
    expect(() => new DaemonWebSocketGateway({ host: '0.0.0.0', port: 0, authToken: 'synthetic-ws-token' }, noopHandler)).not.toThrow()

    const loopback = new DaemonWebSocketGateway({ host: '127.0.0.1', port: 0 }, noopHandler)
    loopback.start()
    try {
      expect(loopback.url?.hostname).toBe('127.0.0.1')
    } finally {
      await loopback.stop()
    }

    await withComplianceEnv('xrx-agy-v3b-', async ({ tmp }) => {
      const daemon = new DaemonServer({
        socketPath: join(tmp, 'daemon-v3b.sock'),
        runtime: new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: tmp, sessionDirectory: join(tmp, 'sessions') }),
        websocket: { host: '0.0.0.0', port: 0 },
      })
      await expect(daemon.start()).rejects.toThrow(/non-loopback WebSocket listeners require authToken/)
      expect(daemon.websocketUrl).toBeUndefined()
    })
  })

  test('G2: Local Superagent if_busy turn.submit cannot spoof userAuthored=true and turn.steer is blocked on Antigravity sessions', async () => {
    await withComplianceEnv('xrx-agy-g2-', async ({ tmp, workspace }) => {
      await wFile(join(workspace, 'notes.txt'), 'Confidential workspace note for @mention check\n')
      const agyPromptFrames: Array<{ readonly id: number; readonly params: Record<string, unknown> }> = []
      let releaseActivePrompt: (() => void) | undefined
      const activePromptSessionId = 'agy-g2-ext-1'

      const acpHost = new DaemonAcpBridgeHost({
        discoverAgents: () => AGENTS,
        resolveBinary: cmd => cmd,
        createAcpClient: options => {
          const harness = createInMemoryAcpTransport((frame, h) => {
            const id = frame.id as number | undefined
            if (frame.method === 'initialize') {
              rpcOk(h, id, {
                protocolVersion: 1,
                agentInfo: { name: 'antigravity', title: 'Antigravity', version: '2.40.0' },
                agentCapabilities: { loadSession: true, promptCapabilities: { embeddedContext: true } },
              })
            } else if (frame.method === 'session/new') {
              rpcOk(h, id, { sessionId: activePromptSessionId, configOptions: [] })
            } else if (frame.method === 'session/prompt' && id !== undefined) {
              agyPromptFrames.push({ id, params: (frame.params as Record<string, unknown> | undefined) ?? {} })
              if (agyPromptFrames.length === 1) {
                releaseActivePrompt = () => {
                  h.pushAgentFrame({
                    jsonrpc: '2.0', method: 'session/update',
                    params: { sessionId: activePromptSessionId, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'First turn completed.' } } },
                  })
                  rpcOk(h, id, { stopReason: 'end_turn' })
                }
              } else {
                rpcOk(h, id, { stopReason: 'end_turn' })
              }
            }
          })
          return new AcpStdioClient({ ...options, transport: harness.transport })
        },
      })

      const server = new DaemonServer({
        socketPath: join(tmp, 'daemon-g2.sock'),
        projectDirectory: workspace,
        runtime: new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: workspace, sessionDirectory: join(tmp, 'sessions') }),
        acpBridgeHost: acpHost,
        autoTitle: false,
        autoSnapshotTurns: false,
      })
      const humanClient = new InMemoryDaemonClient(server, 'agy-g2')
      const internal = server as unknown as InternalDaemonDispatch
      try {
        const opened = await humanClient.call('session.open', { session_key: 'agy-g2', project_dir: workspace })
        const sessionId = (opened.session as { id: string }).id
        expect((await humanClient.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity', cwd: workspace })).ok).toBe(true)

        const saConn: DaemonTransportConnection = { activeSessionKey: 'agy-g2', send: () => {} }
        internal.localSuperagentConnections.add(saConn)
        const saCall = (id: string, method: string, params: JsonRpcPayload) =>
          internal.dispatch(saConn, { jsonrpc: '2.0', id, method, params })

        expect(await saCall('sa-idle-steer', 'turn.steer', { session_key: 'agy-g2', text: 'Steer while idle' })).toMatchObject({
          ok: false, code: 'antigravity-local-only', error: expect.stringContaining('Antigravity only receives messages you type'),
        })

        expect(await saCall('sa-submit-if-busy', 'turn.submit', { session_key: 'agy-g2', text: 'Inspect @notes.txt plainly', if_busy: 'refuse' })).toMatchObject({ ok: true })
        await waitUntil(() => agyPromptFrames.length === 1)

        const firstPromptBlocks = (agyPromptFrames[0]?.params.prompt as Array<{ type?: string; text?: string }>) ?? []
        expect(firstPromptBlocks).toEqual([{ type: 'text', text: 'Inspect @notes.txt plainly' }])
        expect(firstPromptBlocks.some(b => b.type === 'resource')).toBe(false)

        expect(await saCall('sa-busy-steer', 'turn.steer', { session_key: 'agy-g2', text: 'Autonomous steer attempt' })).toMatchObject({
          ok: false, code: 'antigravity-local-only', error: expect.stringContaining('Antigravity only receives messages you type'),
        })
        expect(await saCall('sa-busy-steer-alias', 'steer', { session_key: 'agy-g2', text: 'Autonomous steer alias attempt' })).toMatchObject({
          ok: false, code: 'antigravity-local-only',
        })
        expect(await saCall('sa-if-busy-steer', 'turn.submit', { session_key: 'agy-g2', text: 'Sneaky if_busy steer on AGY', if_busy: 'steer' })).toMatchObject({
          ok: false, code: 'antigravity-local-only', error: expect.stringContaining('Antigravity only receives messages you type'),
        })
        expect(await saCall('sa-if-busy-refuse', 'turn.submit', { session_key: 'agy-g2', text: 'Second task while busy', if_busy: 'refuse' })).toMatchObject({
          ok: false, code: 'turn-active',
        })
        expect(agyPromptFrames.length).toBe(1)

        expect((await humanClient.call('turn.steer', { session_key: 'agy-g2', text: 'Human live steer' })).ok).toBe(true)

        releaseActivePrompt?.()
        await waitUntil(() => !acpHost.hasActiveTurn(sessionId))
      } finally {
        releaseActivePrompt?.()
        humanClient.close()
        await server.stop()
      }
    })
  })
})
