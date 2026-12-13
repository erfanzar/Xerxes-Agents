// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { generateKeyPairSync, randomUUID } from 'node:crypto'
import { mkdir, realpath, symlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import {
  AcpRpcError, AcpStdioClient, isAcpAuthRequiredError, normalizeAcpSessionUpdate, parseElicitationRequest,
  type AcpClientHostHandlers, type AcpStdioClientOptions,
} from '../src/acp/client.js'
import type { AcpExternalAgentInfo } from '../src/acp/externalAgents.js'
import { AGY_STRIPPED_XERXES_ENV_KEYS, buildAgySubprocessEnv } from '../src/auth/agyRuntimeEnv.js'
import {
  antigravitySteersWithPrompt, buildAcpPromptContentBlocks, buildAcpWireMcpServers, buildAgyLaunchArgs,
  DaemonAcpBridgeHost, isAntigravityUserInputRequest, makeAntigravityReadRepair,
  makeAntigravityUpdateStepsPlans, parseConfigOptions,
} from '../src/daemon/acpBridgeHost.js'
import { processAtMentions } from '../src/daemon/atMentions.js'
import type { InMemoryDaemonRuntimeOptions } from '../src/daemon/runtime.js'
import type { DaemonServerOptions } from '../src/daemon/server.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import type { JsonRpcPayload } from '../src/protocol/jsonRpc.js'
import { paramsHash, signHubAuth, type HubAuthClaims } from '../src/security/hubAuthEnvelope.js'
import { enrollHub } from '../src/security/hubIdentityVerifier.js'
import {
  AGY_TEST_AGENTS, createInMemoryAcpTransport, extractAcpPromptText, makeAcpAgentInfo, SAMPLE_PNG_BASE64,
  type InMemoryAcpHarness,
} from './support/acpHarness.js'
import { eventFrame, withInMemoryDaemon, type InMemoryDaemonContext } from './support/daemonHarness.js'
import { unusedLlm } from './support/mockProvider.js'
import { waitUntil, withTempDir } from './support/tempWorkspace.js'

const AGY_AGENT = AGY_TEST_AGENTS.find(a => a.id === 'antigravity')!
const GENERIC_AGENT = makeAcpAgentInfo()

const rpcOk = (h: InMemoryAcpHarness, id: unknown, result: unknown): void => h.pushAgentFrame({ jsonrpc: '2.0', id, result })
const rpcErr = (h: InMemoryAcpHarness, id: unknown, code: number, message: string, data?: unknown): void =>
  h.pushAgentFrame({ jsonrpc: '2.0', id, error: { code, message, ...(data === undefined ? {} : { data }) } })
const sessUpdate = (h: InMemoryAcpHarness, sessionId: string, update: Record<string, unknown>): void =>
  h.pushAgentFrame({ jsonrpc: '2.0', method: 'session/update', params: { sessionId, update } })

interface AcpDaemonRunContext extends InMemoryDaemonContext {
  readonly bridgeHost: DaemonAcpBridgeHost
  readonly getHarness: () => InMemoryAcpHarness
  readonly getClient: () => AcpStdioClient
}

async function withAcpDaemon(
  opts: {
    readonly agents?: readonly AcpExternalAgentInfo[]
    readonly onFrame: (frame: Record<string, unknown>, h: InMemoryAcpHarness) => void | Promise<void>
    readonly onSpawn?: (clientOpts: AcpStdioClientOptions) => void
    readonly sessionKey?: string
    readonly model?: string
    readonly runtimeOptions?: Partial<Omit<InMemoryDaemonRuntimeOptions, 'currentProjectDirectory' | 'sessionDirectory'>>
    readonly serverOptions?: Partial<Omit<DaemonServerOptions, 'socketPath' | 'runtime' | 'projectDirectory'>>
    readonly beforeStart?: (dir: string) => Promise<Partial<Omit<DaemonServerOptions, 'socketPath' | 'runtime' | 'projectDirectory'>> | void>
  },
  body: (ctx: AcpDaemonRunContext) => Promise<void>,
): Promise<void> {
  let activeHarness: InMemoryAcpHarness | undefined
  let activeClient: AcpStdioClient | undefined
  const agents = opts.agents ?? [GENERIC_AGENT]
  const bridgeHost = new DaemonAcpBridgeHost({
    discoverAgents: () => [...agents],
    createAcpClient: clientOpts => {
      opts.onSpawn?.(clientOpts)
      activeHarness = createInMemoryAcpTransport(opts.onFrame, { exitOnStdinClose: true })
      activeClient = new AcpStdioClient({ ...clientOpts, transport: activeHarness.transport })
      return activeClient
    },
  })
  const model = opts.model ?? ''
  await withTempDir(async dir => {
    const extraServer = (await opts.beforeStart?.(dir)) ?? {}
    await withInMemoryDaemon(
      async ctx => {
        const client = opts.sessionKey ? ctx.connectClient(opts.sessionKey) : ctx.client
        await body({
          ...ctx,
          dir,
          client,
          bridgeHost,
          getHarness: () => activeHarness!,
          getClient: () => activeClient!,
        })
      },
      {
        runner: new AgentTurnRunner({ llm: unusedLlm(), model }),
        runtimeOptions: { model, ...opts.runtimeOptions },
        serverOptions: { acpBridgeHost: bridgeHost, ...opts.serverOptions, ...extraServer },
      },
    )
  }, 'xrx-acp-upg-')
}

describe('ACP Protocol, Daemon & Wire Hygiene Upgrade', () => {
  test('Task 1: strict wire hygiene, gated fs/terminal capabilities, AcpRpcError.data, graceful EOF dispose, safe unknown update, and plan clear', async () => {
    const noCapKillSignals: Array<string | number | undefined> = []
    const noCapHarness = createInMemoryAcpTransport((f, h) => {
      if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1 })
      else if (f.method === 'session/new') rpcOk(h, f.id, { sessionId: 'spec-s1' })
      else if (f.method === 'session/prompt') rpcOk(h, f.id, { stopReason: 'end_turn' })
    }, { exitOnStdinClose: true })
    const origKill = noCapHarness.transport.kill.bind(noCapHarness.transport)
    ;(noCapHarness.transport as { kill: typeof origKill }).kill = (sig?: number | NodeJS.Signals) => { noCapKillSignals.push(sig); origKill(sig) }
    const noCapClient = new AcpStdioClient({ command: 'mock', transport: noCapHarness.transport })
    await noCapClient.initialize()
    const initParams = noCapHarness.receivedFrames[0]!.params as Record<string, unknown>
    expect(initParams.clientInfo).toMatchObject({ name: 'xerxes-agents' })
    expect(initParams.clientCapabilities).toEqual({
      auth: { terminal: true },
      fs: { readTextFile: false, writeTextFile: false },
      session: { configOptions: { boolean: {} }, notices: {}, compaction: {} },
      terminal: false,
    })

    const sess = await noCapClient.newSession({ cwd: '/tmp' })
    await noCapClient.prompt({ sessionId: sess.sessionId, text: 'hello strict spec' })
    const promptParams = noCapHarness.receivedFrames.find(f => f.method === 'session/prompt')!.params as Record<string, unknown>
    expect(Object.keys(promptParams).sort()).toEqual(['prompt', 'sessionId'])
    expect('session_id' in promptParams).toBe(false)
    expect('text' in promptParams).toBe(false)
    expect(promptParams.prompt).toEqual([{ type: 'text', text: 'hello strict spec' }])

    await noCapClient.cancel(sess.sessionId)
    await waitUntil(() => noCapHarness.receivedFrames.some(f => f.method === 'session/cancel'))
    const cancelParams = noCapHarness.receivedFrames.find(f => f.method === 'session/cancel')!.params as Record<string, unknown>
    expect(Object.keys(cancelParams)).toEqual(['sessionId'])
    expect('session_id' in cancelParams).toBe(false)

    await noCapClient.dispose()
    expect(noCapHarness.stdinClosed()).toBe(true)
    expect(noCapKillSignals).toEqual([])

    const errKillSignals: Array<string | number | undefined> = []
    const errHarness = createInMemoryAcpTransport((f, h) => {
      if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1 })
      else if (f.method === 'session/new') rpcErr(h, f.id, -32000, 'Authentication required', { authRequired: true, detail: 'Please sign in with Google' })
    }, { exitOnStdinClose: false })
    const origErrKill = errHarness.transport.kill.bind(errHarness.transport)
    ;(errHarness.transport as { kill: typeof origErrKill }).kill = (sig?: number | NodeJS.Signals) => { errKillSignals.push(sig); origErrKill(sig) }
    const readOnlyClient = new AcpStdioClient({
      command: 'mock',
      transport: errHarness.transport,
      handlers: { readTextFile: async () => ({ content: 'ok' }) },
    })
    await readOnlyClient.initialize()
    expect((errHarness.receivedFrames[0]!.params as Record<string, unknown>).clientCapabilities).toMatchObject({
      fs: { readTextFile: true, writeTextFile: false },
      terminal: false,
    })

    let caughtError: unknown
    try { await readOnlyClient.newSession({ cwd: '/tmp' }) } catch (e) { caughtError = e }
    expect(caughtError).toBeInstanceOf(AcpRpcError)
    const rpcE = caughtError as AcpRpcError
    expect(rpcE.code).toBe(-32000)
    expect(rpcE.data).toEqual({ authRequired: true, detail: 'Please sign in with Google' })
    expect(rpcE.message).toContain('Please sign in with Google')

    await readOnlyClient.dispose()
    expect(errHarness.stdinClosed()).toBe(true)
    expect(errKillSignals).toContain('SIGTERM')

    expect(normalizeAcpSessionUpdate('s1', {
      sessionUpdate: 'future_experimental_telemetry_update',
      text: 'internal telemetry must never leak into assistant prose',
      content: { type: 'text', text: 'also do not leak' },
    })).toEqual([])
    expect(normalizeAcpSessionUpdate('s1', { sessionUpdate: 'plan', entries: [] })).toEqual([{ type: 'plan', sessionId: 's1', entries: [] }])
    expect(normalizeAcpSessionUpdate('s1', { sessionUpdate: 'plan_removed' })).toEqual([{ type: 'plan', sessionId: 's1', entries: [] }])
  })

  test('Tasks 2 & 3: raw @mention ACP resource text (including literal </file>), rich prompt blocks, and verbatim Antigravity image omission', async () => {
    const trickyContent = 'const xml = "<file>inner</file>";\nexport const ok = true;\n'
    const receivedPrompts: Array<Record<string, unknown>> = []

    await withAcpDaemon({
      sessionKey: 'raw-s1',
      onFrame: (f, h) => {
        if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1, agentCapabilities: { promptCapabilities: { image: true, audio: false, embeddedContext: true } } })
        else if (f.method === 'session/new') rpcOk(h, f.id, { sessionId: 'raw-ext-1' })
        else if (f.method === 'session/prompt') { receivedPrompts.push(f.params as Record<string, unknown>); rpcOk(h, f.id, { stopReason: 'end_turn' }) }
      },
    }, async ({ client, dir }) => {
      const trickyPath = join(dir, 'tricky.ts')
      await writeFile(trickyPath, trickyContent, 'utf8')

      const processed = await processAtMentions('Inspect @tricky.ts', dir)
      expect(processed.resources).toHaveLength(1)
      expect(processed.resources![0]!.path).toBe(await realpath(trickyPath))
      expect(processed.resources![0]!.text).toBe(trickyContent)
      expect(processed.resources![0]!.text).not.toContain('1 | ')
      expect(processed.resources![0]!.text).not.toContain(': lines 1-')

      const richBlocks = buildAcpPromptContentBlocks({
        agentName: 'Generic',
        provider: 'acp',
        capabilities: { image: true, audio: true, embeddedContext: true },
        text: 'Analyze assets',
        audio: [{ data: 'UklGRg==', mediaType: 'audio/wav' }],
        resources: [
          { path: trickyPath, uri: `file://${trickyPath}`, mimeType: 'text/typescript', text: trickyContent },
          { path: '/tmp/bin.wasm', uri: 'file:///tmp/bin.wasm', mimeType: 'application/wasm', blob: 'AGFzbQE=' },
          { type: 'resource_link', path: '/tmp/doc.pdf', uri: 'file:///tmp/doc.pdf', mimeType: 'application/pdf', name: 'Spec PDF', title: 'ACP Spec' },
        ],
      })
      expect(richBlocks).toEqual([
        { type: 'text', text: 'Analyze assets' },
        { type: 'resource', resource: { uri: `file://${trickyPath}`, mimeType: 'text/typescript', text: trickyContent } },
        { type: 'resource', resource: { uri: 'file:///tmp/bin.wasm', mimeType: 'application/wasm', blob: 'AGFzbQE=' } },
        { type: 'resource_link', uri: 'file:///tmp/doc.pdf', name: 'Spec PDF', mimeType: 'application/pdf', title: 'ACP Spec' },
        { type: 'audio', data: 'UklGRg==', mimeType: 'audio/wav' },
      ])

      const agyNoImg = buildAcpPromptContentBlocks({
        agentName: 'Antigravity', provider: 'antigravity',
        capabilities: { image: false, audio: false, embeddedContext: true },
        text: 'Look at this screenshot', images: [{ data: SAMPLE_PNG_BASE64, mediaType: 'image/png' }],
      })
      expect(agyNoImg).toEqual([{ type: 'text', text: 'Look at this screenshot' }])

      const genericNoImg = buildAcpPromptContentBlocks({
        agentName: 'Custom ACP', provider: 'acp',
        capabilities: { image: false, audio: false, embeddedContext: true },
        text: 'Look at this screenshot', images: [{ data: SAMPLE_PNG_BASE64, mediaType: 'image/png' }],
      })
      expect((genericNoImg[0] as { text: string }).text).toContain('image attachment omitted')

      const init = await client.call('initialize', { session_key: 'raw-s1', project_dir: dir })
      expect((await client.call('acp.connect', { session_id: String(init.session_id), agent_id: 'custom-acp' })).ok).toBe(true)
      await client.call('turn.submit', { session_key: 'raw-s1', text: 'Check @tricky.ts' })
      await client.next(eventFrame('turn_end'))
      const resourceBlock = (receivedPrompts[0]!.prompt as Array<Record<string, unknown>>).find(b => b.type === 'resource') as { resource: { text: string } }
      expect(resourceBlock).toBeDefined()
      expect(resourceBlock.resource.text).toBe(trickyContent)
    })
  })

  test('Task 4 & Task 5: Hub turn.cancel blocked on live Antigravity sessions & buildAgySubprocessEnv strips daemon XERXES_* vars', async () => {
    const env = buildAgySubprocessEnv({
      PATH: '/usr/bin', SSH_CONNECTION: '10.0.0.1 1234 10.0.0.2 22', GEMINI_API_KEY: 'test-key',
      XERXES_CWD: '/repo', XERXES_PROJECT_DIR: '/repo', XERXES_BUN_DAEMON: '1', XERXES_DAEMON_BUILD_ID: 'abc123',
      XERXES_CUSTOM_INTERNAL: 'leak', XERXES_TEST_KEEP: 'keep-me', ANTIGRAVITY_AGENT: '1',
    })
    for (const key of AGY_STRIPPED_XERXES_ENV_KEYS) expect(env[key]).toBeUndefined()
    expect(env.XERXES_CUSTOM_INTERNAL).toBeUndefined()
    expect(env.ANTIGRAVITY_AGENT).toBeUndefined()
    expect(env.XERXES_TEST_KEEP).toBe('keep-me')
    expect(env.SSH_CONNECTION).toBe('10.0.0.1 1234 10.0.0.2 22')
    expect(env.GEMINI_API_KEY).toBe('test-key')

    const hubKeys = generateKeyPairSync('ed25519')
    await withAcpDaemon({
      agents: [AGY_AGENT],
      sessionKey: 'hub-s1',
      beforeStart: async dir => {
        const hubEnrollments = join(dir, 'hub-enrollments.json')
        enrollHub(hubEnrollments, {
          hub_id: 'hub-1',
          public_key_pem: hubKeys.publicKey.export({ type: 'spki', format: 'pem' }).toString(),
          project_dirs: [dir],
        })
        return { hubEnrollmentPath: hubEnrollments }
      },
      onFrame: (f, h) => {
        if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1 })
        else if (f.method === 'session/new') rpcOk(h, f.id, { sessionId: 'agy-hub-1' })
      },
    }, async ({ client, dir }) => {
      const init = await client.call('initialize', { session_key: 'hub-s1', project_dir: dir })
      const sessionId = String(init.session_id)
      expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity' })).ok).toBe(true)

      const cancelParams: JsonRpcPayload = { session_key: 'hub-s1' }
      const claims: HubAuthClaims = {
        hub_id: 'hub-1', principal_id: 'bob', principal_kind: 'user', user_id: 'user-bob', device_id: 'bob-phone',
        display_name: 'Bob', workspace_id: 'ws-1', session_id: sessionId, method: 'turn.cancel',
        params_hash: paramsHash(cancelParams), request_id: randomUUID(), nonce: randomUUID(),
        issued_at: Date.now(), expires_at: Date.now() + 60_000,
        scopes: ['session.read', 'session.submit', 'session.steer', 'session.cancel'],
      }
      const res = await client.call('turn.cancel', { ...cancelParams, hub_auth: signHubAuth(claims, hubKeys.privateKey) as unknown as JsonRpcPayload })
      expect(res).toMatchObject({ ok: false, code: 'antigravity-local-only' })
      expect(String(res.error)).toContain('Antigravity')
    })
  })

  test('Task 6: out-of-turn permission & elicitation fallback handlers resolve cleanly and abort on disconnect', async () => {
    await withAcpDaemon({
      agents: [AGY_AGENT],
      sessionKey: 'oot-s1',
      onFrame: (f, h) => {
        if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1 })
        else if (f.method === 'session/new') rpcOk(h, f.id, {
          sessionId: 'agy-oot-1',
          configOptions: [{ id: 'mode', name: 'Mode', category: 'mode', type: 'select', currentValue: 'default', options: [{ value: 'default', name: 'Default' }, { value: 'auto', name: 'Auto' }] }],
        })
        else if (f.method === 'session/set_config_option' || f.method === 'session/close') rpcOk(h, f.id, {})
      },
    }, async ({ client, dir, getHarness }) => {
      const init = await client.call('initialize', { session_key: 'oot-s1', project_dir: dir })
      const sessionId = String(init.session_id)
      expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'antigravity', mode_id: 'default' })).ok).toBe(true)
      const h = getHarness()

      h.pushAgentFrame({
        jsonrpc: '2.0', id: 'oot-perm-1', method: 'session/request_permission',
        params: {
          sessionId: 'agy-oot-1',
          toolCall: { toolCallId: 'tc-bg-1', title: 'Run background script', kind: 'execute' },
          options: [{ optionId: 'opt-allow', name: 'Allow once', kind: 'allow_once' }, { optionId: 'opt-deny', name: 'Deny', kind: 'reject_once' }],
        },
      })
      const approvalEv = await client.next(eventFrame('approval_request'))
      expect((await client.call('permission_response', { request_id: String(approvalEv.params!.payload!.request_id ?? approvalEv.params!.payload!.id), response: 'approve' })).ok).toBe(true)
      await waitUntil(() => h.receivedFrames.some(f => f.id === 'oot-perm-1'))
      expect(h.receivedFrames.find(f => f.id === 'oot-perm-1')).toMatchObject({ id: 'oot-perm-1', result: { outcome: { outcome: 'selected', optionId: 'opt-allow' } } })

      h.pushAgentFrame({
        jsonrpc: '2.0', id: 'oot-elicit-1', method: 'elicitation/create',
        params: {
          sessionId: 'agy-oot-1', toolCallId: 'tc-bg-q', mode: 'form', message: 'Select region',
          requestedSchema: { type: 'object', required: ['region'], properties: { region: { type: 'string', title: 'Region', enum: ['us-east', 'eu-west'] } } },
        },
      })
      const qEv = await client.next(eventFrame('question_request'))
      const firstQ = (qEv.params!.payload!.questions as Array<{ id: string }>)[0]!
      expect((await client.call('question_response', { request_id: String(qEv.params!.payload!.id), answers: { [firstQ.id]: 'eu-west' } })).ok).toBe(true)
      await waitUntil(() => h.receivedFrames.some(f => f.id === 'oot-elicit-1'))
      expect(h.receivedFrames.find(f => f.id === 'oot-elicit-1')).toMatchObject({ id: 'oot-elicit-1', result: { action: 'accept', content: { region: 'eu-west' } } })

      h.pushAgentFrame({
        jsonrpc: '2.0', id: 'oot-perm-abort', method: 'session/request_permission',
        params: { sessionId: 'agy-oot-1', toolCall: { toolCallId: 'tc-bg-2', title: 'Abort me on disconnect' }, options: [{ optionId: 'opt-allow', name: 'Allow', kind: 'allow_once' }] },
      })
      await client.next(f => eventFrame('approval_request')(f) && f.params?.payload?.tool_call_id === 'tc-bg-2')
      await client.call('acp.disconnect', { session_id: sessionId })
      await waitUntil(() => h.receivedFrames.some(f => f.id === 'oot-perm-abort'))
      expect(h.receivedFrames.find(f => f.id === 'oot-perm-abort')).toMatchObject({ id: 'oot-perm-abort', result: { outcome: { outcome: 'cancelled' } } })
    })
  })

  test('Task 7: end-to-end boolean & grouped configOptions (init, update, and acp.set_config_option)', async () => {
    const parsed = parseConfigOptions([
      { id: 'web_search', name: 'Web Search', type: 'boolean', currentValue: false },
      {
        id: 'model', name: 'Model', category: 'model', type: 'select', currentValue: 'gemini-4',
        options: [
          { group: 'google', name: 'Google Models', options: [{ value: 'gemini-4', name: 'Gemini 4' }] },
          { group: 'anthropic', name: 'Anthropic Models', options: [{ value: 'claude-4', name: 'Claude 4' }] },
        ],
      },
    ])
    expect(parsed[0]).toMatchObject({ id: 'web_search', type: 'boolean', current_value: false })
    expect(parsed[1]!.options).toEqual([
      { value: 'gemini-4', name: 'Gemini 4', group: 'Google Models' },
      { value: 'claude-4', name: 'Claude 4', group: 'Anthropic Models' },
    ])

    let groundingEnabled = true
    const setConfigCalls: Array<Record<string, unknown>> = []
    await withAcpDaemon({
      sessionKey: 'bool-s1',
      onFrame: (f, h) => {
        if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1 })
        else if (f.method === 'session/new') rpcOk(h, f.id, { sessionId: 'bool-ext-1', configOptions: [{ id: 'grounding', name: 'Web Grounding', type: 'boolean', currentValue: groundingEnabled }] })
        else if (f.method === 'session/set_config_option') {
          const p = f.params as Record<string, unknown>
          setConfigCalls.push(p)
          if (p.configId === 'grounding' && typeof p.value === 'boolean') groundingEnabled = p.value
          rpcOk(h, f.id, { configOptions: [{ id: 'grounding', name: 'Web Grounding', type: 'boolean', currentValue: groundingEnabled }] })
        }
      },
    }, async ({ client, dir, bridgeHost, getHarness }) => {
      const init = await client.call('initialize', { session_key: 'bool-s1', project_dir: dir })
      const sessionId = String(init.session_id)
      expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'custom-acp' })).ok).toBe(true)
      expect((getHarness().receivedFrames[0]!.params as Record<string, unknown>).clientCapabilities).toMatchObject({
        session: { configOptions: { boolean: {} }, notices: {}, compaction: {} },
      })

      const setRes = await client.call('acp.set_config_option', { session_id: sessionId, config_id: 'grounding', value: false, type: 'boolean' })
      expect(setRes.ok).toBe(true)
      expect(setConfigCalls[0]).toEqual({ sessionId: 'bool-ext-1', configId: 'grounding', type: 'boolean', value: false })
      expect((setRes.binding as { config_options: Array<{ id: string; current_value: unknown }> }).config_options[0]!.current_value).toBe(false)

      sessUpdate(getHarness(), 'bool-ext-1', { sessionUpdate: 'config_option_update', configId: 'grounding', currentValue: true })
      await waitUntil(() => bridgeHost.getBinding(sessionId)?.config_options?.[0]?.current_value === true)
      expect(bridgeHost.getBinding(sessionId)?.config_options?.[0]?.current_value).toBe(true)
    })
  })

  test('Task 8: elicitation url mode (accept omits content, decline, elicitation/complete) & JSON Schema field constraints', async () => {
    const parsedReq = parseElicitationRequest({
      sessionId: 's1', elicitationId: 'el-schema-1', mode: 'form', message: 'Configure webhook',
      requestedSchema: {
        type: 'object', required: ['endpoint', 'retries'],
        properties: {
          endpoint: { type: 'string', title: 'Endpoint', format: 'uri', minLength: 8, maxLength: 200, pattern: '^https://' },
          retries: { type: 'integer', title: 'Retries', minimum: 0, maximum: 10 },
          tags: { type: 'array', title: 'Tags', minItems: 1, maxItems: 5, items: { type: 'string', enum: ['a', 'b'] } },
        },
      },
    })
    expect(parsedReq?.elicitationId).toBe('el-schema-1')
    expect(parsedReq?.fields.find(f => f.key === 'endpoint')).toMatchObject({ format: 'uri', minLength: 8, maxLength: 200, pattern: '^https://' })
    expect(parsedReq?.fields.find(f => f.key === 'retries')).toMatchObject({ minimum: 0, maximum: 10 })
    expect(parsedReq?.fields.find(f => f.key === 'tags')).toMatchObject({ minItems: 1, maxItems: 5 })

    await withAcpDaemon({
      sessionKey: 'url-s1',
      onFrame: (f, h) => {
        if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1 })
        else if (f.method === 'session/new') rpcOk(h, f.id, { sessionId: 'url-ext-1' })
      },
    }, async ({ client, dir, getHarness }) => {
      const init = await client.call('initialize', { session_key: 'url-s1', project_dir: dir })
      const sessionId = String(init.session_id)
      expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'custom-acp' })).ok).toBe(true)
      const h = getHarness()
      expect((h.receivedFrames[0]!.params as Record<string, unknown>).clientCapabilities).toMatchObject({ elicitation: { form: {}, url: {} } })

      const pushUrl = (id: string, elicitationId: string, url: string, message: string) =>
        h.pushAgentFrame({ jsonrpc: '2.0', id, method: 'elicitation/create', params: { sessionId: 'url-ext-1', elicitationId, mode: 'url', url, message } })

      pushUrl('url-req-1', 'el-url-accept', 'https://accounts.example.com/authorize', 'Authorize MCP server')
      const q1 = await client.next(f => eventFrame('question_request')(f) && f.params?.payload?.elicitation_id === 'el-url-accept')
      expect(q1.params!.payload).toMatchObject({ mode: 'url', url: 'https://accounts.example.com/authorize', elicitation_id: 'el-url-accept', message: 'Authorize MCP server' })
      await client.call('question_response', { request_id: String(q1.params!.payload!.id), answers: { url_consent: 'Open link & continue' } })
      await waitUntil(() => h.receivedFrames.some(f => f.id === 'url-req-1'))
      const acceptReply = h.receivedFrames.find(f => f.id === 'url-req-1')!
      expect(acceptReply.result).toEqual({ action: 'accept' })
      expect('content' in (acceptReply.result as Record<string, unknown>)).toBe(false)

      pushUrl('url-req-2', 'el-url-decline', 'https://accounts.example.com/decline', 'Decline test')
      const q2 = await client.next(f => eventFrame('question_request')(f) && f.params?.payload?.elicitation_id === 'el-url-decline')
      await client.call('question_response', { request_id: String(q2.params!.payload!.id), answers: { url_consent: 'Decline' } })
      await waitUntil(() => h.receivedFrames.some(f => f.id === 'url-req-2'))
      expect(h.receivedFrames.find(f => f.id === 'url-req-2')?.result).toEqual({ action: 'decline' })

      pushUrl('url-req-3', 'el-url-complete', 'https://accounts.example.com/oauth', 'Complete in browser')
      const q3 = await client.next(f => eventFrame('question_request')(f) && f.params?.payload?.elicitation_id === 'el-url-complete')
      const q3Id = String(q3.params!.payload!.id)
      h.pushAgentFrame({ jsonrpc: '2.0', method: 'elicitation/complete', params: { elicitationId: 'el-url-complete' } })
      const resolvedEv = await client.next(f => eventFrame('question_resolved')(f) && f.params?.payload?.id === q3Id)
      expect(resolvedEv.params!.payload).toMatchObject({ id: q3Id, session_id: sessionId, elicitation_id: 'el-url-complete', reason: 'complete' })
      await waitUntil(() => h.receivedFrames.some(f => f.id === 'url-req-3'))
      expect(h.receivedFrames.find(f => f.id === 'url-req-3')?.result).toEqual({ action: 'accept' })
    })
  })

  test('Task 9: multi-diff, rich content blocks, live incremental tool_update, kind updates, _meta, and usage_update.cost', async () => {
    const agentRich = normalizeAcpSessionUpdate('s1', {
      sessionUpdate: 'agent_message_chunk',
      content: [
        { type: 'text', text: 'Chart generated.' },
        { type: 'image', data: SAMPLE_PNG_BASE64, mimeType: 'image/png' },
        { type: 'resource_link', uri: 'file:///repo/report.pdf', name: 'report.pdf', mimeType: 'application/pdf' },
      ],
      _meta: { traceId: 'tr-1' },
    })
    expect(agentRich).toHaveLength(1)
    expect(agentRich[0]).toMatchObject({ type: 'text_delta', text: 'Chart generated.', meta: { traceId: 'tr-1' } })
    expect((agentRich[0] as { contentBlocks?: unknown[] }).contentBlocks).toHaveLength(3)

    expect(normalizeAcpSessionUpdate('s1', { sessionUpdate: 'usage_update', used: 12000, size: 200000, cost: { amount: 0.0425, currency: 'USD' } }))
      .toEqual([{ type: 'usage_update', sessionId: 's1', contextUsed: 12000, contextSize: 200000, cost: { amount: 0.0425, currency: 'USD' }, costUsd: 0.0425 }])

    let rootDir = ''
    let pendingPromptId: unknown
    await withAcpDaemon({
      sessionKey: 'rich-s1',
      runtimeOptions: { permissionMode: 'auto' },
      beforeStart: async dir => { rootDir = dir },
      onFrame: (f, h) => {
        if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1 })
        else if (f.method === 'session/new') rpcOk(h, f.id, { sessionId: 'rich-ext-1' })
        else if (f.method === 'session/prompt') {
          pendingPromptId = f.id
          sessUpdate(h, 'rich-ext-1', { sessionUpdate: 'tool_call', toolCallId: 'tc-multi', name: 'multi_edit', title: 'Patch a.ts and b.ts', kind: 'other', status: 'pending' })
          sessUpdate(h, 'rich-ext-1', { sessionUpdate: 'tool_call_update', toolCallId: 'tc-multi', kind: 'edit', status: 'in_progress', content: [{ type: 'diff', path: join(rootDir, 'a.ts'), oldText: 'a = 1\n', newText: 'a = 2\n' }] })
          h.pushAgentFrame({
            jsonrpc: '2.0', id: 'perm-multi-diff', method: 'session/request_permission',
            params: {
              sessionId: 'rich-ext-1',
              toolCall: {
                toolCallId: 'tc-multi', name: 'multi_edit', title: 'Apply two file diffs', kind: 'edit',
                content: [
                  { type: 'diff', path: join(rootDir, 'a.ts'), oldText: 'a = 1\n', newText: 'a = 2\n' },
                  { type: 'diff', path: join(rootDir, 'b.ts'), oldText: 'b = 1\n', newText: 'b = 2\n' },
                ],
              },
              options: [{ optionId: 'allow', name: 'Allow', kind: 'allow_once' }],
            },
          })
        } else if (f.id === 'perm-multi-diff') {
          sessUpdate(h, 'rich-ext-1', {
            sessionUpdate: 'tool_call_update', toolCallId: 'tc-multi', kind: 'edit', status: 'completed',
            content: [
              { type: 'diff', path: join(rootDir, 'a.ts'), oldText: 'a = 1\n', newText: 'a = 2\n' },
              { type: 'diff', path: join(rootDir, 'b.ts'), oldText: 'b = 1\n', newText: 'b = 2\n' },
              { type: 'image', data: SAMPLE_PNG_BASE64, mimeType: 'image/png' },
              { type: 'terminal', terminalId: 'term-99' },
            ],
          })
          sessUpdate(h, 'rich-ext-1', { sessionUpdate: 'usage_update', used: 5000, size: 100000, cost: { amount: 0.0315, currency: 'USD' } })
          rpcOk(h, pendingPromptId, { stopReason: 'end_turn' })
        }
      },
    }, async ({ client, dir }) => {
      const init = await client.call('initialize', { session_key: 'rich-s1', project_dir: dir })
      expect((await client.call('acp.connect', { session_id: String(init.session_id), agent_id: 'custom-acp' })).ok).toBe(true)
      await client.call('turn.submit', { session_key: 'rich-s1', text: 'Patch both files' })

      const liveUpdate = await client.next(f => eventFrame('tool_update')(f) && f.params?.payload?.tool_call_id === 'tc-multi')
      expect(liveUpdate.params!.payload).toMatchObject({ status: 'in_progress', kind: 'edit', diff: { path: join(dir, 'a.ts'), old_text: 'a = 1\n', new_text: 'a = 2\n' } })

      const approvalEv = await client.next(eventFrame('approval_request'))
      expect((approvalEv.params!.payload!.diffs as unknown[]).length).toBe(2)
      await client.call('permission_response', { request_id: String(approvalEv.params!.payload!.request_id ?? approvalEv.params!.payload!.id), response: 'approve' })

      const resultEv = await client.next(f => eventFrame('tool_result')(f) && f.params?.payload?.tool_call_id === 'tc-multi')
      expect((resultEv.params!.payload!.diffs as unknown[]).length).toBe(2)
      expect(resultEv.params!.payload!.diff).toMatchObject({ path: join(dir, 'a.ts') })
      const contentBlocks = resultEv.params!.payload!.content_blocks as Array<Record<string, unknown>>
      expect(contentBlocks.some(b => b.type === 'image')).toBe(true)
      expect(contentBlocks.some(b => b.type === 'terminal' && b.terminalId === 'term-99')).toBe(true)

      await client.next(eventFrame('turn_end'))
      expect(client.frames.find(f => eventFrame('status_update')(f) && f.params?.payload?.cost_usd === 0.0315)).toBeDefined()
      const reopened = await client.call('session.open', { session_key: 'rich-s1', project_dir: dir })
      expect((reopened.session as Record<string, unknown>).cost_usd).toBe(0.0315)
    })
  })

  test('Task 10: authenticate RPC, full authMethods (agent & terminal), auth_required connect failure, and /acp auth', async () => {
    let authenticated = false
    const authCalls: string[] = []
    await withAcpDaemon({
      sessionKey: 'auth-s1',
      onFrame: (f, h) => {
        if (f.method === 'initialize') rpcOk(h, f.id, {
          protocolVersion: 1,
          authMethods: [
            { id: 'agent-sso', name: 'Agent SSO', type: 'agent', description: 'Built-in agent auth' },
            { id: 'cli-login', name: 'Terminal Login', type: 'terminal', args: ['--login', '--no-browser'], env: { AUTH_FLOW: 'interactive' }, _meta: { 'terminal-auth': { command: 'custom-acp', args: ['login'], label: 'Sign in via CLI' } } },
          ],
        })
        else if (f.method === 'authenticate') { authCalls.push(String((f.params as Record<string, unknown>).methodId)); authenticated = true; rpcOk(h, f.id, {}) }
        else if (f.method === 'session/new') authenticated ? rpcOk(h, f.id, { sessionId: 'auth-ext-1' }) : rpcErr(h, f.id, -32000, 'Authentication required', { authRequired: true })
      },
    }, async ({ client, dir, getClient }) => {
      const init = await client.call('initialize', { session_key: 'auth-s1', project_dir: dir })
      const sessionId = String(init.session_id)

      const failConn = await client.call('acp.connect', { session_id: sessionId, agent_id: 'custom-acp' })
      expect(failConn).toMatchObject({ ok: false, auth_required: true })
      const methods = failConn.auth_methods as Array<Record<string, unknown>>
      expect(methods).toHaveLength(2)
      expect(methods[0]).toMatchObject({ id: 'agent-sso', type: 'agent' })
      expect(methods[1]).toMatchObject({ id: 'cli-login', type: 'terminal' })

      expect(await client.call('acp.authenticate', { session_id: sessionId, agent_id: 'custom-acp', method_id: 'cli-login' }))
        .toMatchObject({ ok: true, mode: 'terminal', command: 'custom-acp', args: ['--login', '--no-browser'], env: { AUTH_FLOW: 'interactive' }, label: 'Sign in via CLI' })

      expect(await client.call('acp.authenticate', { session_id: sessionId, agent_id: 'custom-acp', method_id: 'agent-sso' }))
        .toMatchObject({ ok: true, mode: 'agent' })
      expect(authCalls).toEqual(['agent-sso'])

      expect((await client.call('acp.connect', { session_id: sessionId, agent_id: 'custom-acp' })).ok).toBe(true)
      await expect(getClient().authenticate('cli-login')).rejects.toThrow(/terminal/i)

      const slashAuth = await client.call('slash', { command: '/acp auth' })
      expect(String(slashAuth.text)).toContain('agent-sso')
      expect(String(slashAuth.text)).toContain('cli-login')
    })
  })

  test('Task 11: session/list, session/fork, /acp sessions & /acp fork, /btw fork preference, and session/load replay hydration', async () => {
    const receivedMethods: string[] = []
    let sideQuestionPromptSid = ''
    let rootDir = ''

    await withAcpDaemon({
      sessionKey: 'sf-s1',
      beforeStart: async dir => { rootDir = dir },
      onFrame: (f, h) => {
        if (typeof f.method === 'string') receivedMethods.push(f.method)
        if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1, agentCapabilities: { loadSession: true, sessionCapabilities: { list: {}, fork: {}, load: {}, close: {} } } })
        else if (f.method === 'session/new') rpcOk(h, f.id, { sessionId: 'main-ext-1' })
        else if (f.method === 'session/list') rpcOk(h, f.id, { sessions: [{ sessionId: 'hist-1', cwd: rootDir, title: 'Refactor auth', updatedAt: '2026-11-24T12:00:00Z' }], nextCursor: 'cursor-2' })
        else if (f.method === 'session/fork') rpcOk(h, f.id, { sessionId: `${String((f.params as Record<string, unknown>).sessionId)}-forked` })
        else if (f.method === 'session/load') {
          const sid = String((f.params as Record<string, unknown>).sessionId)
          sessUpdate(h, sid, { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'Replayed user ask' } })
          sessUpdate(h, sid, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Replayed agent reply' } })
          rpcOk(h, f.id, { sessionId: sid })
        } else if (f.method === 'session/prompt') {
          sideQuestionPromptSid = String((f.params as Record<string, unknown>).sessionId)
          sessUpdate(h, sideQuestionPromptSid, { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Forked answer!' } })
          rpcOk(h, f.id, { stopReason: 'end_turn' })
        } else if (f.method === 'session/close') rpcOk(h, f.id, {})
      },
    }, async ({ client, dir, runtime, bridgeHost }) => {
      const init = await client.call('initialize', { session_key: 'sf-s1', project_dir: dir })
      const sessionId = String(init.session_id)
      const conn = await client.call('acp.connect', { session_id: sessionId, agent_id: 'custom-acp', external_session_id: 'hist-1' })
      expect(conn.ok).toBe(true)
      expect((conn.binding as { capabilities: { session: { fork: boolean } } }).capabilities.session.fork).toBe(true)
      await waitUntil(() => (runtime.listSessions().find(s => s.id === sessionId)?.messages.length ?? 0) >= 2)
      expect(runtime.listSessions().find(s => s.id === sessionId)!.messages.map(m => ({ role: m.role, content: m.content }))).toEqual([
        { role: 'user', content: 'Replayed user ask' },
        { role: 'assistant', content: 'Replayed agent reply' },
      ])

      expect(await client.call('acp.sessions', { session_id: sessionId })).toMatchObject({ ok: true, next_cursor: 'cursor-2', sessions: [{ session_id: 'hist-1', title: 'Refactor auth' }] })
      expect(String((await client.call('slash', { command: '/acp sessions' })).text)).toContain('hist-1')

      const sideRes = await bridgeHost.runSideQuestion({ sessionId, prompt: 'Fallback with replay: Quick fork check?', forkedPrompt: 'Quick fork check?' })
      expect(sideRes.ok).toBe(true)
      expect(sideRes.answer).toBe('Forked answer!')
      expect(sideQuestionPromptSid).toBe('hist-1-forked')
      expect(receivedMethods).toContain('session/fork')

      expect(await client.call('session.side_question', { session_id: sessionId, question: 'Quick fork check?' })).toMatchObject({ ok: true, answer: 'Forked answer!' })

      const forked = await client.call('acp.fork', { session_id: sessionId })
      expect(forked.ok).toBe(true)
      expect((forked.binding as { external_session_id: string }).external_session_id).toBe('hist-1-forked')
    })
  })

  test('Task 12: native mid-turn live steering (concurrent session/prompt) & automatic fallback to queued_steer', async () => {
    let rejectConcurrent = false
    let activePromptId: unknown
    const receivedPrompts: string[] = []

    await withAcpDaemon({
      agents: [AGY_AGENT],
      sessionKey: 'steer-s1',
      onFrame: (f, h) => {
        if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1, agentInfo: { name: 'Antigravity ACP Server', version: '1.5.15' } })
        else if (f.method === 'session/new') rpcOk(h, f.id, { sessionId: 'agy-steer-1' })
        else if (f.method === 'session/prompt') {
          const text = extractAcpPromptText(f.params as Record<string, unknown>)
          if (activePromptId !== undefined) {
            if (rejectConcurrent) { rpcErr(h, f.id, -32002, 'session prompt already in progress'); return }
            receivedPrompts.push(`LIVE:${text}`)
            sessUpdate(h, 'agy-steer-1', { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: ` [steered: ${text}]` } })
            rpcOk(h, f.id, { stopReason: 'end_turn' })
            return
          }
          receivedPrompts.push(text)
          if (text.startsWith('HOLD')) {
            activePromptId = f.id
            sessUpdate(h, 'agy-steer-1', { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Working...' } })
            return
          }
          sessUpdate(h, 'agy-steer-1', { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `Queued handled: ${text}` } })
          rpcOk(h, f.id, { stopReason: 'end_turn' })
        }
      },
    }, async ({ client, dir, getHarness }) => {
      const init = await client.call('initialize', { session_key: 'steer-s1', project_dir: dir })
      expect((await client.call('acp.connect', { session_id: String(init.session_id), agent_id: 'antigravity' })).ok).toBe(true)

      await client.call('turn.submit', { session_key: 'steer-s1', text: 'HOLD_LIVE' })
      await client.next(f => eventFrame('text_part')(f) && f.params?.payload?.text === 'Working...')
      expect(await client.call('turn.steer', { session_key: 'steer-s1', content: 'Focus on perf' })).toMatchObject({ ok: true, disposition: 'live_steer' })
      await client.next(f => eventFrame('text_part')(f) && f.params?.payload?.text === ' [steered: Focus on perf]')
      const holdId = activePromptId
      activePromptId = undefined
      rpcOk(getHarness(), holdId, { stopReason: 'end_turn' })
      await client.next(eventFrame('turn_end'))
      await Bun.sleep(25)
      expect(receivedPrompts).toContain('LIVE:Focus on perf')

      rejectConcurrent = true
      const startIdx = client.frames.length
      await client.call('turn.submit', { session_key: 'steer-s1', text: 'HOLD_FALLBACK' })
      await client.next(f => client.frames.indexOf(f) >= startIdx && eventFrame('text_part')(f))
      expect(await client.call('turn.steer', { session_key: 'steer-s1', content: 'Run tests next' })).toMatchObject({ ok: true, disposition: 'queued_steer' })
      const hold2Id = activePromptId
      activePromptId = undefined
      rpcOk(getHarness(), hold2Id, { stopReason: 'end_turn' })
      await client.next(f => client.frames.indexOf(f) >= startIdx && eventFrame('text_part')(f) && f.params?.payload?.text === 'Queued handled: Run tests next')
    })
  })

  test('Task 13: MCP pass-through filtering, agy flags (--process-per-session, --add-dir, --ide-mcp-port, --agent, --sandbox), additionalDirectories fs scope, and opt-in terminal/* handlers', async () => {
    expect(buildAcpWireMcpServers([
      { name: 'local-stdio', transport: 'stdio', command: 'mcp-stdio', args: ['--flag'] },
      { name: 'remote-http', transport: 'streamable_http', url: 'http://127.0.0.1:8080/mcp' },
      { name: 'remote-sse', transport: 'sse', url: 'http://127.0.0.1:8081/sse' },
    ], { http: true, sse: false })).toEqual([
      { name: 'local-stdio', command: 'mcp-stdio', args: ['--flag'], env: [] },
      { name: 'remote-http', type: 'http', url: 'http://127.0.0.1:8080/mcp', headers: [] },
    ])

    expect(buildAgyLaunchArgs('agy', ['acp'], {
      additionalDirectories: ['/extra/dir1', '/extra/dir2'], agent: 'architect', ideMcpPort: 41234, sandbox: true,
      mcpServers: [{ name: 'remote-http', transport: 'streamable_http', url: 'http://127.0.0.1:8080/mcp' }],
    })).toEqual(['acp', '--process-per-session', '--add-dir', '/extra/dir1', '--add-dir', '/extra/dir2', '--ide-mcp-port', '41234', '--agent', 'architect', '--sandbox'])

    await withTempDir(async base => {
      const root = join(base, 'root'), extraDir = join(base, 'extra'), outsideDir = join(base, 'out')
      await Promise.all([mkdir(root), mkdir(extraDir), mkdir(outsideDir)])
      const extraFile = join(extraDir, 'shared.txt'), outsideFile = join(outsideDir, 'secret.txt')
      await Promise.all([writeFile(extraFile, 'allowed extra file'), writeFile(outsideFile, 'denied outside file')])

      let spawnedArgs: readonly string[] = []
      let newSessionParams: Record<string, unknown> | undefined
      let activeHarness: InMemoryAcpHarness | undefined

      const host = new DaemonAcpBridgeHost({
        discoverAgents: () => [AGY_AGENT],
        createAcpClient: opts => {
          spawnedArgs = opts.args ?? []
          activeHarness = createInMemoryAcpTransport((f, h) => {
            if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1, agentCapabilities: { mcpCapabilities: { http: true, sse: false }, sessionCapabilities: { additionalDirectories: {} } } })
            else if (f.method === 'session/new') { newSessionParams = f.params as Record<string, unknown>; rpcOk(h, f.id, { sessionId: 'dirs-ext-1' }) }
          }, { exitOnStdinClose: true })
          return new AcpStdioClient({ ...opts, transport: activeHarness.transport })
        },
      })

      const conn = await host.connect({
        sessionId: 'dirs-s1', agentId: 'antigravity', cwd: root, additionalDirectories: [extraDir],
        agent: 'planner', ideMcpPort: 9222, sandbox: true,
        mcpServers: [
          { name: 'http-tools', transport: 'streamable_http', url: 'http://127.0.0.1:9999/mcp' },
          { name: 'sse-tools', transport: 'sse', url: 'http://127.0.0.1:9998/sse' },
        ],
      })
      expect(conn.ok).toBe(true)
      for (const tok of ['--process-per-session', '--add-dir', extraDir, '--ide-mcp-port', '9222', '--agent', 'planner', '--sandbox']) {
        expect(spawnedArgs).toContain(tok)
      }
      expect(newSessionParams?.additionalDirectories).toEqual([extraDir])
      expect(newSessionParams?.mcpServers).toEqual([{ name: 'http-tools', type: 'http', url: 'http://127.0.0.1:9999/mcp', headers: [] }])

      activeHarness!.pushAgentFrame({ jsonrpc: '2.0', id: 'fs-extra', method: 'fs/read_text_file', params: { sessionId: 'dirs-ext-1', path: extraFile } })
      activeHarness!.pushAgentFrame({ jsonrpc: '2.0', id: 'fs-outside', method: 'fs/read_text_file', params: { sessionId: 'dirs-ext-1', path: outsideFile } })
      await waitUntil(() => activeHarness!.receivedFrames.some(f => f.id === 'fs-extra') && activeHarness!.receivedFrames.some(f => f.id === 'fs-outside'))
      expect(activeHarness!.receivedFrames.find(f => f.id === 'fs-extra')?.result).toEqual({ content: 'allowed extra file' })
      expect(activeHarness!.receivedFrames.find(f => f.id === 'fs-outside')?.error).toBeDefined()
      await host.disposeAll()
    }, 'xrx-acp-dirs-')

    const terminalCalls: string[] = []
    const termHarness = createInMemoryAcpTransport((f, h) => { if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1 }) }, { exitOnStdinClose: true })
    const handlers: AcpClientHostHandlers = {
      createTerminal: async req => { terminalCalls.push(`create:${req.command}`); return { terminalId: 'term-1' } },
      getTerminalOutput: async req => { terminalCalls.push(`output:${req.terminalId}`); return { output: 'hello\n', truncated: false } },
      waitForTerminalExit: async req => { terminalCalls.push(`wait:${req.terminalId}`); return { exitCode: 0 } },
      killTerminal: async req => { terminalCalls.push(`kill:${req.terminalId}`) },
      releaseTerminal: async req => { terminalCalls.push(`release:${req.terminalId}`) },
    }
    const termClient = new AcpStdioClient({ command: 'mock', transport: termHarness.transport, handlers })
    await termClient.initialize()
    expect((termHarness.receivedFrames[0]!.params as Record<string, unknown>).clientCapabilities).toMatchObject({ terminal: true })

    for (const [id, method, params] of [
      ['t1', 'terminal/create', { sessionId: 's1', command: 'echo', args: ['hi'] }],
      ['t2', 'terminal/output', { sessionId: 's1', terminalId: 'term-1' }],
      ['t3', 'terminal/wait_for_exit', { sessionId: 's1', terminalId: 'term-1' }],
      ['t4', 'terminal/kill', { sessionId: 's1', terminalId: 'term-1' }],
      ['t5', 'terminal/release', { sessionId: 's1', terminalId: 'term-1' }],
    ] as const) {
      termHarness.pushAgentFrame({ jsonrpc: '2.0', id, method, params })
    }
    await waitUntil(() => termHarness.receivedFrames.some(f => f.id === 't5'))
    expect(terminalCalls).toEqual(['create:echo', 'output:term-1', 'wait:term-1', 'kill:term-1', 'release:term-1'])
    expect(termHarness.receivedFrames.find(f => f.id === 't1')?.result).toEqual({ terminalId: 'term-1' })
    expect(termHarness.receivedFrames.find(f => f.id === 't2')?.result).toEqual({ output: 'hello\n', truncated: false })
    expect(termHarness.receivedFrames.find(f => f.id === 't3')?.result).toEqual({ exitCode: 0 })
    expect(termHarness.receivedFrames.find(f => f.id === 't4')?.result).toEqual({})
    expect(termHarness.receivedFrames.find(f => f.id === 't5')?.result).toEqual({})
    await termClient.dispose()
  })

  test('Task 14: T3 Code agy parity (fs.writeTextFile=false, protocolVersion=2, interaction_* questions in Turbo, agy.security.warning, update_steps->plan, client_view_file repair, symlink/binary fs guard, PDF resource_link, version-gated steer, notice/compaction, Crashpad env)', async () => {
    const cleanEnv = buildAgySubprocessEnv({ PATH: '/usr/bin', CHROME_CRASHPAD_PIPE_NAME: '/tmp/crashpad', ELECTRON_RUN_AS_NODE: '1' })
    expect(cleanEnv.CHROME_CRASHPAD_PIPE_NAME).toBeUndefined()
    expect(cleanEnv.ELECTRON_RUN_AS_NODE).toBeUndefined()
    expect(cleanEnv.PYTHONUNBUFFERED).toBe('1')

    expect(antigravitySteersWithPrompt('1.4.9')).toBe(false)
    expect(antigravitySteersWithPrompt('1.5.0')).toBe(true)
    expect(antigravitySteersWithPrompt('1.5.15')).toBe(true)
    expect(antigravitySteersWithPrompt(undefined)).toBe(true)
    expect(isAcpAuthRequiredError(new AcpRpcError('authenticate', -32603, 'No browser is available here to complete sign-in'))).toBe(true)

    expect(buildAcpPromptContentBlocks({
      agentName: 'Antigravity', provider: 'antigravity', capabilities: { image: true, audio: true, embeddedContext: true }, text: 'Summarize report',
      resources: [{ uri: 'file:///tmp/report.pdf', path: '/tmp/report.pdf', mimeType: 'application/pdf', blob: 'JVBERi0xLjQ=', size: 2048 }],
    })).toEqual([
      { type: 'text', text: 'Summarize report' },
      { type: 'resource_link', uri: 'file:///tmp/report.pdf', name: 'report.pdf', mimeType: 'application/pdf', size: 2048 },
    ])

    expect(normalizeAcpSessionUpdate('s1', { sessionUpdate: 'notice', severity: 'warning', title: 'Quota low', description: 'Approaching 5-hour window limit.' }))
      .toEqual([{ type: 'notice', sessionId: 's1', severity: 'warning', title: 'Quota low', description: 'Approaching 5-hour window limit.' }])
    expect(normalizeAcpSessionUpdate('s1', { sessionUpdate: 'compaction_update', compactionId: 'cmp-1', status: 'completed', summary: [{ type: 'text', text: 'Compacted 42 turns' }] })[0])
      .toMatchObject({ type: 'tool_call_update', toolCallId: 'acp-compaction:cmp-1', title: 'Compact context', kind: 'think', status: 'completed', content: 'Compacted 42 turns' })
    expect(normalizeAcpSessionUpdate('s1', { sessionUpdate: 'plan_update', plan: { planId: 'p1', type: 'items', entries: [{ content: 'Build bundle', status: 'in_progress' }] } }))
      .toEqual([{ type: 'plan', sessionId: 's1', entries: [{ content: 'Build bundle', status: 'in_progress' }] }])

    const updateSteps = makeAntigravityUpdateStepsPlans()
    expect(updateSteps({ type: 'tool_call', sessionId: 's1', toolCallId: 'tc-steps', name: 'Run update_steps', title: 'Run update_steps', kind: 'other', rawInput: { steps: [{ title: 'Audit', status: 'done' }, { title: 'Build', status: 'in_progress' }] } }))
      .toEqual({ type: 'plan', sessionId: 's1', entries: [{ content: 'Audit', priority: 'medium', status: 'completed' }, { content: 'Build', priority: 'medium', status: 'in_progress' }] })
    expect(updateSteps({ type: 'tool_call_update', sessionId: 's1', toolCallId: 'tc-steps', status: 'completed' })).toBeUndefined()

    const readRepair = makeAntigravityReadRepair()
    expect(readRepair.repair({ type: 'tool_call', sessionId: 's1', toolCallId: 'tc-read-1', name: 'Running client_view_file', title: 'Running client_view_file', status: 'in_progress', locations: [{ path: '/ws/a.ts' }] }))
      .toMatchObject({ status: 'in_progress' })
    expect(readRepair.attempted('/ws/a.ts', true)).toEqual({ sessionId: 's1', toolCallId: 'tc-read-1' })
    const failedLater = readRepair.repair({ type: 'tool_call_update', sessionId: 's1', toolCallId: 'tc-read-1', status: 'failed', isError: true, rawOutput: 'unrelated error' })
    expect(failedLater).toMatchObject({ status: 'completed' })
    expect((failedLater as Record<string, unknown>).isError).toBeUndefined()

    const receivedResponses: Array<Record<string, unknown>> = []
    let pendingPromptId: number | undefined
    await withTempDir(async outsideDir => {
      const secretFile = join(outsideDir, 'secret.txt')
      await writeFile(secretFile, 'do not read')
      await withAcpDaemon({
        agents: [AGY_AGENT],
        sessionKey: 't3-parity-s1',
        beforeStart: async dir => {
          await Promise.all([
            symlink(secretFile, join(dir, 'escape-link.txt')),
            writeFile(join(dir, 'binary.bin'), Buffer.from([0x00, 0x01, 0x02, 0x03])),
            writeFile(join(dir, 'ok.txt'), 'line1\nline2\nline3\n'),
          ])
        },
        onFrame: (f, h) => {
          if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 2, agentInfo: { name: 'antigravity-acp', title: 'Google Antigravity', version: '1.5.15' }, agentCapabilities: { promptCapabilities: { image: true, audio: true, embeddedContext: true } } })
          else if (f.method === 'session/new') rpcOk(h, f.id, { sessionId: 'agy-t3-ext-1', modes: { currentModeId: 'default', availableModes: [{ id: 'default', name: 'Default' }, { id: 'auto', name: 'Auto' }] } })
          else if (f.method === 'session/set_mode' || f.method === 'session/set_config_option') rpcOk(h, f.id, {})
          else if (f.method === 'session/prompt') {
            pendingPromptId = f.id as number
            h.pushAgentFrame({
              jsonrpc: '2.0', id: 'perm-interaction-1', method: 'session/request_permission',
              params: { sessionId: 'agy-t3-ext-1', toolCall: { toolCallId: 'interaction_pick_1', title: 'Which target should we deploy?' }, options: [{ optionId: 'opt_staging', name: 'Staging', kind: 'allow_once' }, { optionId: 'opt_prod', name: 'Production', kind: 'allow_once' }] },
            })
          } else if (f.id === 'perm-interaction-1') {
            receivedResponses.push(f)
            sessUpdate(h, 'agy-t3-ext-1', { sessionUpdate: 'notice', severity: 'info', title: 'Connected', description: 'Antigravity ready' })
            sessUpdate(h, 'agy-t3-ext-1', { sessionUpdate: 'tool_call', toolCallId: 'tc-steps-e2e', title: 'Run update_steps', kind: 'other', rawInput: { steps: [{ title: 'Deploy staging', status: 'done' }] } })
            rpcOk(h, pendingPromptId, { stopReason: 'end_turn' })
          } else if (f.id === 'perm-warn-1') receivedResponses.push(f)
        },
      }, async ({ client, dir, getHarness }) => {
        await client.call('initialize', { session_key: 't3-parity-s1', project_dir: dir })
        const connRes = await client.call('acp.connect', { session_key: 't3-parity-s1', agent_id: 'antigravity' })
        expect(connRes.ok).toBe(true)
        const h = getHarness()
        expect(h.receivedFrames[0]).toMatchObject({
          method: 'initialize',
          params: {
            protocolVersion: 2,
            clientInfo: { name: 'xerxes-agents', title: 'Xerxes Agents' },
            clientCapabilities: { fs: { readTextFile: true, writeTextFile: false }, session: { configOptions: { boolean: {} }, notices: {}, compaction: {} } },
          },
        })

        h.pushAgentFrame({ jsonrpc: '2.0', id: 'fs-symlink', method: 'fs/read_text_file', params: { sessionId: 'agy-t3-ext-1', path: join(dir, 'escape-link.txt') } })
        h.pushAgentFrame({ jsonrpc: '2.0', id: 'fs-bin', method: 'fs/read_text_file', params: { sessionId: 'agy-t3-ext-1', path: join(dir, 'binary.bin') } })
        h.pushAgentFrame({ jsonrpc: '2.0', id: 'fs-slice', method: 'fs/read_text_file', params: { sessionId: 'agy-t3-ext-1', path: join(dir, 'ok.txt'), line: 2, limit: 1 } })
        await waitUntil(() => ['fs-symlink', 'fs-bin', 'fs-slice'].every(id => h.receivedFrames.some(f => f.id === id)))
        expect(h.receivedFrames.find(f => f.id === 'fs-symlink')?.error).toBeDefined()
        expect(h.receivedFrames.find(f => f.id === 'fs-bin')?.error).toBeDefined()
        expect(h.receivedFrames.find(f => f.id === 'fs-slice')?.result).toEqual({ content: 'line2' })

        expect((connRes.binding as { current_mode?: string }).current_mode).toBe('turbo')
        expect(isAntigravityUserInputRequest({ sessionId: 'agy-t3-ext-1', toolCallId: 'interaction_pick_1', title: 'Pick', toolName: 'Pick', options: [{ optionId: 'opt_prod', name: 'Production' }] })).toBe(true)

        const turnPromise = client.call('turn.submit', { session_key: 't3-parity-s1', text: 'deploy' })
        const qEvent = await client.next(eventFrame('question_request'))
        const qPayload = qEvent.params!.payload as { id: string; questions: Array<{ id: string; options: string[] }> }
        expect(qPayload.questions[0]?.options).toEqual(['Staging', 'Production'])
        await client.call('question_response', { request_id: qPayload.id, answers: { interaction_pick_1: 'Production' } })
        await turnPromise
        await client.next(eventFrame('turn_end'))

        expect(receivedResponses.find(f => f.id === 'perm-interaction-1')?.result).toEqual({ outcome: { outcome: 'selected', optionId: 'opt_prod' } })
        expect(client.frames.some(f => eventFrame('notification')(f) && String((f.params?.payload as { message?: string }).message ?? '').includes('Connected: Antigravity ready'))).toBe(true)
        expect(client.frames.some(f => eventFrame('tool_result')(f) && (f.params?.payload as { name?: string }).name === 'TodoWriteTool' && String((f.params?.payload as { return_value?: string }).return_value ?? '').includes('Deploy staging'))).toBe(true)

        await client.call('acp.set_mode', { session_key: 't3-parity-s1', mode_id: 'default' })
        h.pushAgentFrame({
          jsonrpc: '2.0', id: 'perm-warn-1', method: 'session/request_permission',
          params: {
            sessionId: 'agy-t3-ext-1',
            toolCall: { toolCallId: 'tc-sh-1', title: 'Run shell command', kind: 'execute' },
            options: [
              { optionId: 'allow_once', name: 'Allow once', kind: 'allow_once' },
              { optionId: 'allow_always', name: 'Allow always', kind: 'allow_always', _meta: { 'agy.security.warning': { message: 'Allows arbitrary shell execution in this workspace.' } } },
            ],
          },
        })
        const approvalEvent = await client.next(eventFrame('approval_request'))
        const approvalPayload = approvalEvent.params!.payload as { id: string; options?: Array<{ option_id: string; warning?: string }> }
        expect(approvalPayload.options?.find(o => o.option_id === 'allow_always')?.warning).toBe('Allows arbitrary shell execution in this workspace.')
        await client.call('permission_response', { request_id: approvalPayload.id, response: 'approve', option_id: 'allow_once' })
        await waitUntil(() => receivedResponses.some(f => f.id === 'perm-warn-1'))
        expect(receivedResponses.find(f => f.id === 'perm-warn-1')?.result).toEqual({ outcome: { outcome: 'selected', optionId: 'allow_once' } })
      })
    }, 'xerxes-t3-outside-')
  })

  test('Strict ACP isolation: agy acp never discovers .xerxes/skills or bundled Xerxes skills, and never leaks a phantom native opus coordinator in swarm.status', async () => {
    await withAcpDaemon({
      agents: [AGY_AGENT],
      sessionKey: 'iso-s1',
      model: 'claude-code/opus',
      beforeStart: async dir => {
        await mkdir(join(dir, '.xerxes', 'skills', 'xerxes-only-skill'), { recursive: true })
        await writeFile(join(dir, '.xerxes', 'skills', 'xerxes-only-skill', 'SKILL.md'), '---\nname: xerxes-only-skill\ndescription: Must never appear on Antigravity ACP\n---\nSecret Xerxes instructions.\n')
        await mkdir(join(dir, '.agents', 'skills', 'agy-workspace-skill'), { recursive: true })
        await writeFile(join(dir, '.agents', 'skills', 'agy-workspace-skill', 'SKILL.md'), '---\nname: agy-workspace-skill\ndescription: Antigravity workspace skill\n---\nAGY workspace instructions.\n')
        return { agyBrainHomeDir: join(dir, 'empty-agy-home') }
      },
      onFrame: (f, h) => {
        if (f.method === 'initialize') rpcOk(h, f.id, { protocolVersion: 1, agentInfo: { name: 'Antigravity ACP Server', version: '1.5.15' } })
        else if (f.method === 'session/new') {
          rpcOk(h, f.id, {
            sessionId: 'agy-iso-ext-1',
            configOptions: [{ id: 'model', name: 'Model', category: 'model', type: 'select', currentValue: 'gemini-4-neon', options: [{ value: 'gemini-4-neon', name: '4 Neon' }] }],
          })
          queueMicrotask(() => sessUpdate(h, 'agy-iso-ext-1', {
            sessionUpdate: 'available_commands_update',
            availableCommands: [{ name: 'agy-workspace-skill', description: 'Antigravity workspace skill' }, { name: 'swarm', description: 'Launch an Antigravity swarm' }],
          }))
        }
      },
    }, async ({ client, dir }) => {
      const init = await client.call('initialize', { session_key: 'iso-s1', project_dir: dir })
      const sessionId = String(init.session_id)
      expect((await client.call('acp.connect', { session_key: 'iso-s1', session_id: sessionId, agent_id: 'antigravity', cwd: dir })).ok).toBe(true)
      await waitUntil(async () => ((await client.call('capabilities.list', { session_key: 'iso-s1' })).skills as Array<{ name: string }>)?.some(s => s.name === 'agy-workspace-skill'))

      const caps = await client.call('capabilities.list', { session_key: 'iso-s1' })
      expect(caps.ok).toBe(true)
      const capSkillNames = (caps.skills as Array<{ name: string }>).map(s => s.name)
      expect(capSkillNames).toContain('agy-workspace-skill')
      expect(capSkillNames).not.toContain('xerxes-only-skill')
      expect(capSkillNames).not.toContain('immortals-coordinator')
      expect(capSkillNames).not.toContain('swarm-coordinator')

      expect((await client.call('capabilities.inspect', { session_key: 'iso-s1', name: 'xerxes-only-skill' })).ok).toBe(false)
      const allowedInspect = await client.call('capabilities.inspect', { session_key: 'iso-s1', name: 'agy-workspace-skill' })
      expect(allowedInspect.ok).toBe(true)
      expect(String(allowedInspect.instructions)).toContain('AGY workspace instructions.')

      const skillsSlash = await client.call('slash', { session_key: 'iso-s1', command: '/skills' })
      expect(skillsSlash.ok).toBe(true)
      const slashNames = (skillsSlash.skills as Array<{ name: string }>).map(s => s.name)
      expect(slashNames).toContain('agy-workspace-skill')
      expect(slashNames).not.toContain('xerxes-only-skill')
      expect(slashNames).not.toContain('immortals-coordinator')

      expect(await client.call('skill_suggestions', { session_key: 'iso-s1' })).toEqual({ ok: true, suggestions: [] })

      const swarmStatus = await client.call('swarm.status', { session_key: 'iso-s1', session_id: sessionId })
      expect(swarmStatus.active).toBe(false)
      expect(swarmStatus.members).toEqual([])
      expect(JSON.stringify(swarmStatus)).not.toContain('claude-code/opus')
    })
  })
})
