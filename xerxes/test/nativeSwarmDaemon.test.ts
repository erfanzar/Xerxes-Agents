// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { existsSync } from 'node:fs'
import { mkdir, readFile, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { BUILTIN_AGENTS } from '../src/agents/definitions.js'
import type { ProfileQuota } from '../src/auth/profileUsage.js'
import { COMMAND_REGISTRY, listCommands, resolveCommand } from '../src/bridge/commands.js'
import { FEATURES_GUIDE } from '../src/bridge/features.js'
import { ProfileStore } from '../src/bridge/profiles.js'
import { BridgeSlashRouter } from '../src/bridge/slashRouter.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer, type DaemonServerOptions } from '../src/daemon/server.js'
import { createDaemonSwarmModelCatalogPort, createDaemonSwarmWorkspacePort, DaemonSwarmHost } from '../src/daemon/swarmHost.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { lintHarness } from '../src/extensions/harnessLint.js'
import { BUNDLED_SKILLS_DIRECTORY, SkillRegistry } from '../src/extensions/skills.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import type { JsonRpcPayload } from '../src/protocol/jsonRpc.js'
import { createGoal } from '../src/runtime/goalDomain.js'
import { createAgentState } from '../src/streaming/events.js'
import { registerCoreTools } from '../src/tools/index.js'
import type { JsonObject, ToolCall } from '../src/types/toolCalls.js'
import { InMemoryDaemonClient, SocketDaemonClient } from './support/daemonHarness.js'
import { deferred, makeTempDir as rawTempDir, runTestGit, waitUntil } from './support/tempWorkspace.js'

const toolCall = (name: string, args: JsonObject, id: string = crypto.randomUUID()): ToolCall => ({ id, type: 'function', function: { name, arguments: args } })

const tempRoots: string[] = []
const originalXerxesHome = process.env.XERXES_HOME
afterEach(async () => {
  if (originalXerxesHome === undefined) delete process.env.XERXES_HOME; else process.env.XERXES_HOME = originalXerxesHome
  for (const dir of tempRoots.splice(0)) await rm(dir, { recursive: true, force: true })
})
async function makeTempDir(prefix = 'xrx-sw-'): Promise<string> {
  const dir = await rawTempDir(prefix); tempRoots.push(dir); process.env.XERXES_HOME = join(dir, 'home'); await mkdir(process.env.XERXES_HOME, { recursive: true }); return dir
}
const makeFakeLlm = (responder: (req: CompletionRequest) => LlmDelta[] | Promise<LlmDelta[]>): LlmClient => ({
  async complete() { return { content: 'ok', toolCalls: [] } }, async *stream(req) { for (const chunk of await responder(req)) yield chunk }
})
const wait = (pred: () => boolean | Promise<boolean>, timeoutMs = 5_000) => waitUntil(pred, timeoutMs, 15)

interface SwarmDaemonOpts {
  readonly root: string; readonly llm?: LlmClient; readonly runner?: AgentTurnRunner; readonly model?: string; readonly profileStore?: ProfileStore;
  readonly skillRegistry?: SkillRegistry; readonly swarmHost?: DaemonSwarmHost; readonly socketName?: string; readonly eventsDir?: string;
  readonly realSocket?: boolean; readonly extraServer?: Partial<DaemonServerOptions>
}
async function openSwarmDaemon(opts: SwarmDaemonOpts) {
  const model = opts.model ?? 'gpt-4.1', socketPath = join(opts.root, opts.socketName ?? 'daemon.sock')
  const runner = opts.runner ?? (opts.llm ? new AgentTurnRunner({ llm: opts.llm, model }) : undefined)
  const runtime = new InMemoryDaemonRuntime(runner, { currentProjectDirectory: opts.root, model, sessionDirectory: join(opts.root, 'sessions') })
  const server = new DaemonServer({
    socketPath, projectDirectory: opts.root, runtime, autoTitle: false, autoSnapshotTurns: false,
    eventJournal: { directory: join(opts.root, opts.eventsDir ?? 'events') }, ...(opts.profileStore ? { profileStore: opts.profileStore } : {}),
    ...(opts.skillRegistry ? { skillRegistry: opts.skillRegistry } : {}), ...(opts.swarmHost ? { swarmHost: opts.swarmHost } : {}), ...opts.extraServer
  })
  if (opts.realSocket) await server.start(); const clients: Array<InMemoryDaemonClient | SocketDaemonClient> = []
  const connectClient = async (key = `inmem:${clients.length + 1}`) => {
    const c = opts.realSocket ? await SocketDaemonClient.connect(socketPath) : new InMemoryDaemonClient(server, key); clients.push(c); return c
  }
  const client = await connectClient()
  return { client, connectClient, runtime, server, socketPath, close: async () => { for (const c of clients) c.close(); await server.stop() } }
}

describe('Immortals bundled skills and bridge slash command registry', () => {
  test('bundled immortals-coordinator, immortals-monitor, and immortals-narrator skills load cleanly with zero lint findings and legacy swarm-* alias lookup', async () => {
    const registry = new SkillRegistry(); await registry.discover(BUNDLED_SKILLS_DIRECTORY)
    const coordinator = registry.get('immortals-coordinator'), monitor = registry.get('immortals-monitor'), narrator = registry.get('immortals-narrator')
    expect(coordinator).toBeDefined(); expect(monitor).toBeDefined(); expect(narrator).toBeDefined()
    expect(coordinator!.metadata.name).toBe('immortals-coordinator'); expect(monitor!.metadata.name).toBe('immortals-monitor'); expect(narrator!.metadata.name).toBe('immortals-narrator')
    expect(registry.get('swarm-coordinator')).toBe(coordinator); expect(registry.get('swarm_coordinator')).toBe(coordinator)
    expect(registry.get('swarm-monitor')).toBe(monitor); expect(registry.get('swarm_monitor')).toBe(monitor)
    expect(registry.get('swarm-narrator')).toBe(narrator); expect(registry.get('swarm_narrator')).toBe(narrator)
    expect(registry.has('swarm-coordinator')).toBe(true); expect(registry.has('swarm_monitor')).toBe(true); expect(registry.has('swarm_narrator')).toBe(true)
    const names = registry.all().map(s => s.metadata.name); expect(names).not.toContain('swarm-coordinator'); expect(names).not.toContain('swarm-monitor'); expect(names).not.toContain('swarm-narrator')
    expect(coordinator!.instructions).toContain('sidecar://immortals/board/?auto_open=false')
    expect(coordinator!.instructions).toContain('immortals-monitor'); expect(coordinator!.instructions).toContain('immortals-narrator')
    expect(monitor!.instructions).toContain('[stall]'); expect(monitor!.instructions).toContain('[done]')
    expect(narrator!.instructions).toContain('swarm_overview'); expect(narrator!.instructions).toContain('Never call `post_message`')
    expect(lintHarness(await Promise.all([coordinator!, monitor!, narrator!].map(async s => ({ path: s.sourcePath, content: await Bun.file(s.sourcePath).text() }))))).toEqual([])
  })

  test('COMMAND_REGISTRY, FEATURES_GUIDE, and BridgeSlashRouter expose /immortals cleanly with /swarm legacy alias', async () => {
    const cmd = resolveCommand('/immortals build auth')
    expect(cmd).toMatchObject({ name: 'immortals', aliases: ['swarm'], category: 'activity', argsHint: '[<task>|board|status|channels|kill <name|all>|stop]' })
    expect(resolveCommand('/swarm build auth')).toBe(cmd); expect(listCommands('activity').map(e => e.name)).toContain('immortals')
    expect(COMMAND_REGISTRY.filter(e => e.name === 'immortals')).toHaveLength(1); expect(FEATURES_GUIDE).toContain('/immortals'); const calls: string[] = []
    const router = new BridgeSlashRouter({ cwd: '/workspace', state: createAgentState(), config: { model: 'gpt-4o' }, host: { swarm: a => { calls.push(a); return `immortals:${a || 'board'}` } } })
    expect(await router.dispatch('/immortals')).toMatchObject({ status: 'handled', output: 'immortals:board' })
    expect(await router.dispatch('/swarm')).toMatchObject({ status: 'handled', output: 'immortals:board' })
    expect(await router.dispatch('/immortals stop')).toMatchObject({ status: 'handled', output: 'immortals:stop' })
    expect(await router.dispatch('/swarm stop')).toMatchObject({ status: 'handled', output: 'immortals:stop' })
    expect((await router.dispatch('/help')).output).toContain('/immortals'); expect(calls).toEqual(['', '', 'stop', 'stop'])
  })
})

describe('Daemon v35 Swarm RPCs, /swarm slash commands, and live swarm_event streaming', () => {
  test('swarm.status, swarm.activate, swarm.post (including as_feedback), swarm.board, swarm.model, swarm.kill, and swarm_event work end-to-end', async () => {
    const root = await makeTempDir(), profileStore = new ProfileStore(join(root, 'profiles.json'))
    profileStore.save({ name: 'primary', provider: 'openai', model: 'gpt-4.1', apiKey: 'sk-test-1', baseUrl: 'https://api.openai.com/v1', sampling: {}, setActive: true })
    profileStore.save({ name: 'backup', provider: 'openai', model: 'gpt-4.1-mini', apiKey: 'sk-test-2', baseUrl: 'https://api.openai.com/v1', sampling: {}, setActive: false })
    profileStore.save({ name: 'exhausted', provider: 'openai', model: 'gpt-exhausted', apiKey: 'sk-test-3', baseUrl: 'https://api.openai.com/v1', sampling: {}, setActive: false })
    const quotaFetcher = async (p: { readonly name: string }): Promise<ProfileQuota> => ({
      status: 'available', remaining_tokens: null, source: 'provider_usage_endpoint', scope: 'profile_credentials', provider_profile: p.name, observed_at: '2026-11-21T07:00:00.000Z',
      windows: [{ label: '5-hour', used_percent: p.name === 'exhausted' ? 100 : 25, resets_at: '2026-11-21T12:00:00.000Z', reset_after_seconds: 3600, detail: null }],
    })
    const workerLlm = makeFakeLlm(req => req.messages.some(m => m.role === 'tool' && m.name === 'swarm_wait') ? [{ content: '', finishReason: 'stop' }] : [{ toolCalls: [toolCall('swarm_wait', { since: 1, mentions_only: true }, 'call_park_1')], finishReason: 'tool_calls' }])
    const skillRegistry = new SkillRegistry(); await skillRegistry.discover(BUNDLED_SKILLS_DIRECTORY)
    const swarmHost = new DaemonSwarmHost({ storageRootDir: join(root, 'swarm-state'), profileStore, quotaFetcher, fallbackLlm: workerLlm, resolveWorkerLlm: () => workerLlm, defaultModel: () => 'gpt-4.1', skillRegistryForWorkspace: () => skillRegistry })
    const d = await openSwarmDaemon({ root, llm: workerLlm, profileStore, skillRegistry, swarmHost, realSocket: true })
    const subscriber = await d.connectClient()
    try {
      const sessionId = String((await d.client.call('initialize', { session_key: 'ui-main', project_dir: root, session_owned_turns: true })).session_id)
      expect(sessionId.length).toBeGreaterThan(0)
      const sub = await subscriber.call('events.subscribe', { project_dirs: [root], session_ids: [sessionId], detail: 'summary' }); expect(sub.ok).toBe(true)
      expect(await d.client.call('swarm.status', { session_id: sessionId })).toMatchObject({ active: false, session_id: sessionId, title: '', board: 'local', open_board: '[Open the Immortals UI](sidecar://immortals/board/?auto_open=false)', head: 0, overview: null })
      const activated = await d.client.call('swarm.activate', { session_id: sessionId, enabled: true })
      expect(activated).toMatchObject({ ok: true, active: true }); expect(String(activated.prompt_overlay)).toContain('<swarm_coordinator>'); expect(String(activated.prompt_overlay)).toContain('Xerxes Immortals Coordinator Guide')
      const manager = await swarmHost.ensureSession({ id: sessionId, cwd: root, model: 'gpt-4.1' }), modelsList = await manager.listModels({ all: true })
      expect(modelsList.models.find(m => m.id === 'gpt-4.1')?.quota_remaining).toBe(75); expect(modelsList.models.find(m => m.id === 'gpt-exhausted')?.quota_exhausted).toBe(true)
      await expect(manager.add({ name: 'bad-quota', brief: 'Should fail', model: 'gpt-exhausted' })).rejects.toThrow(/exhausted its quota/i)
      await manager.setTitle({ title: 'Daemon RPC Contract Suite' }); await manager.add({ name: 'author', brief: 'Inspect module A and wait.' })
      await manager.add({ name: 'narrator', brief: 'Curate overview.' }); await manager.waitForIdle()
      expect((await d.client.next(f => f.method === 'event' && f.params?.type === 'swarm_event')).params?.payload).toMatchObject({ session_id: sessionId })
      const journalEvents = (await subscriber.call('events.read', { subscription_id: sub.subscription_id, after_cursor: sub.watermark })).events as Array<{ readonly type: string }>
      expect(journalEvents.some(i => i.type === 'swarm_event')).toBe(true)
      const normalPost = await d.client.call('swarm.post', { session_id: sessionId, text: 'Focus on deterministic error paths first.' })
      expect(normalPost).toMatchObject({ status: 'posted', channel: 'main' })
      const feedbackPost = await d.client.call('swarm.post', { session_id: sessionId, text: 'Please track @author progress and @all milestones in a table.', as_feedback: true })
      expect(feedbackPost).toMatchObject({ status: 'posted', channel: 'main' })
      const messages = (await d.client.call('swarm.board', { session_id: sessionId, limit: 20 })).messages as Array<{ readonly seq: number; readonly text: string; readonly mentions: string[] }>
      const feedbackMsg = messages.find(m => m.seq === feedbackPost.seq); expect(feedbackMsg).toBeDefined()
      expect(feedbackMsg!.text).toBe('@narrator user feedback: Please track author progress and all milestones in a table.'); expect(feedbackMsg!.mentions).toEqual(['narrator'])
      expect(((await d.client.call('swarm.board', { session_id: sessionId, seqs: [Number(normalPost.seq)] })).messages as Array<{ readonly seq: number }>).map(m => m.seq)).toEqual([Number(normalPost.seq)])
      await manager.waitForIdle()
      expect(await d.client.call('swarm.model', { session_id: sessionId, name: 'author', model: 'gpt-4.1-mini' })).toEqual({ status: 'switched', name: 'author', model: 'gpt-4.1-mini' })
      await manager.waitForIdle()
      expect(((await d.client.call('swarm.status', { session_id: sessionId })).members as Array<{ readonly name: string; readonly model: string }>).find(m => m.name === 'author')?.model).toBe('gpt-4.1-mini')
      const inspected = await d.client.call('swarm.inspect', { session_id: sessionId, name: 'author', limit: 20 })
      expect(inspected).toMatchObject({ session_id: sessionId, member: { name: 'author', model: 'gpt-4.1-mini' } }); expect(Array.isArray(inspected.messages)).toBe(true)
      const slashStatus = await d.client.call('slash', { command: '/immortals status' }); expect(slashStatus.ok).toBe(true); expect(String(slashStatus.text)).toContain('Immortals: Daemon RPC Contract Suite')
      expect(String(slashStatus.text)).toContain('author [worker]'); expect(String(slashStatus.text)).toContain('Usage: /immortals')
      const legacyStatus = await d.client.call('slash', { command: '/swarm status' }); expect(legacyStatus.ok).toBe(true); expect(String(legacyStatus.text)).toContain('Immortals: Daemon RPC Contract Suite')
      const slashChannels = await d.client.call('slash', { command: '/immortals channels' }); expect(slashChannels.ok).toBe(true); expect(String(slashChannels.text)).toContain('Immortals channels'); expect(String(slashChannels.text)).toContain('#main')
      const cliEntry = join(import.meta.dir, '..', 'src', 'cli.ts')
      const cli1 = Bun.spawn(['bun', cliEntry, 'immortals', 'status', '--socket', d.socketPath, '--session', sessionId], { stdout: 'pipe', stderr: 'pipe' })
      const [c1, o1] = await Promise.all([cli1.exited, new Response(cli1.stdout).text()]); expect(c1).toBe(0); expect(o1).toContain('Immortals: Daemon RPC Contract Suite')
      const cli2 = Bun.spawn(['bun', cliEntry, 'swarm', 'channels', '--socket', d.socketPath, '--session', sessionId], { stdout: 'pipe', stderr: 'pipe' })
      const [c2, o2] = await Promise.all([cli2.exited, new Response(cli2.stdout).text()]); expect(c2).toBe(0); expect(o2).toContain('Immortals channels')
      const killedRes = await d.client.call('swarm.kill', { session_id: sessionId, name: 'all' }); expect(killedRes.status).toBe('killed'); expect((killedRes.killed as string[]).sort()).toEqual(['author', 'narrator'])
    } finally { await d.close() }
  })

  test('coordinator dynamically unlocks board tools after first add, runs workers via runTurn, and auto-wakes idle coordinator on @coordinator', async () => {
    const root = await makeTempDir(), coordinatorToolSnapshots: string[][] = [], coordinatorUserPrompts: string[] = []
    let coordinatorTurnNumber = 0, finalSynthesisDelivered = false
    const unifiedLlm = makeFakeLlm(req => {
      const sysText = typeof req.messages.find(m => m.role === 'system')?.content === 'string' ? String(req.messages.find(m => m.role === 'system')!.content) : ''
      if (sysText.includes('<swarm_worker>')) {
        const toolResults = req.messages.filter(m => m.role === 'tool')
        if (!toolResults.some(m => m.name === 'WriteFile')) return [{ toolCalls: [toolCall('WriteFile', { file_path: 'swarm-output.txt', content: 'verified-by-worker\n' }, 'worker_write_1')], finishReason: 'tool_calls' }]
        if (!toolResults.some(m => m.name === 'post_message')) return [{ toolCalls: [toolCall('post_message', { text: '@coordinator [done] Created swarm-output.txt and verified contents.' }, 'worker_post_1')], finishReason: 'tool_calls' }]
        return [{ toolCalls: [toolCall('swarm_wait', { since: 2, mentions_only: true }, 'worker_wait_1')], finishReason: 'tool_calls' }]
      }
      const toolNames = (req.tools ?? []).map(t => t.function.name), toolMessages = req.messages.filter(m => m.role === 'tool')
      const lastUser = [...req.messages].reverse().find(m => m.role === 'user'), lastUserText = typeof lastUser?.content === 'string' ? lastUser.content : ''
      if ((toolMessages.length === 0 || (coordinatorTurnNumber === 1 && !lastUserText.includes('[board]'))) && coordinatorTurnNumber === 0) {
        coordinatorTurnNumber = 1; coordinatorToolSnapshots.push(toolNames); coordinatorUserPrompts.push(lastUserText)
        return [{ toolCalls: [toolCall('swarm', { action: 'add', name: 'builder', brief: 'Create swarm-output.txt and post @coordinator [done] when complete.', fork: 'coordinator' }, 'coord_add_1')], finishReason: 'tool_calls' }]
      }
      if (coordinatorTurnNumber === 1 && !lastUserText.includes('addressed @coordinator')) return [{ content: 'Spawned builder; waiting for completion.', finishReason: 'stop' }]
      if (coordinatorTurnNumber === 1 && lastUserText.includes('addressed @coordinator')) {
        coordinatorTurnNumber = 2; coordinatorToolSnapshots.push(toolNames); coordinatorUserPrompts.push(lastUserText)
        return [{ toolCalls: [toolCall('read_board', { since: 0, limit: 20 }, 'coord_read_1')], finishReason: 'tool_calls' }]
      }
      finalSynthesisDelivered = true; return [{ content: 'All swarm work verified! [Open the Immortals UI](sidecar://immortals/board/?auto_open=false)', finishReason: 'stop' }]
    })
    const skillRegistry = new SkillRegistry(); await skillRegistry.discover(BUNDLED_SKILLS_DIRECTORY)
    const tools = new ToolRegistry({ onDuplicateRegistration: () => undefined }); registerCoreTools(tools, { workspaceRoot: root, includeCodingTools: true })
    const delayedWorkerLlm = makeFakeLlm(async req => {
      if (String(req.messages.find(m => m.role === 'system')?.content ?? '').includes('<swarm_worker>')) await Bun.sleep(60); const chunks: LlmDelta[] = []; for await (const item of unifiedLlm.stream(req)) chunks.push(item); return chunks
    })
    const runner = new AgentTurnRunner({ llm: delayedWorkerLlm, model: 'gpt-4.1', tools: tools.definitions(), toolRegistry: tools, toolExecutor: tools })
    let runtimeRef!: InMemoryDaemonRuntime
    const swarmHost = new DaemonSwarmHost({ storageRootDir: join(root, 'swarm-state'), fallbackLlm: delayedWorkerLlm, defaultModel: () => 'gpt-4.1', skillRegistryForWorkspace: () => skillRegistry, sessionLookup: id => runtimeRef.listSessions().find(s => s.id === id) })
    const d = await openSwarmDaemon({ root, runner, skillRegistry, swarmHost }); runtimeRef = d.runtime
    try {
      const sessionId = String((await d.client.call('initialize', { session_key: 'coord-session', project_dir: root, session_owned_turns: true })).session_id)
      expect(await d.client.call('slash', { command: '/immortals Create swarm-output.txt with a worker and verify it' })).toMatchObject({ ok: true, active: true, queued: true })
      await wait(() => finalSynthesisDelivered, 3_500); expect(await readFile(join(root, 'swarm-output.txt'), 'utf8')).toBe('verified-by-worker\n')
      expect(coordinatorToolSnapshots.length).toBeGreaterThanOrEqual(2); expect(coordinatorToolSnapshots[0]).toContain('swarm'); expect(coordinatorToolSnapshots[0]).toContain('post_message'); expect(coordinatorToolSnapshots[0]).toContain('read_board'); expect(coordinatorToolSnapshots[0]).toContain('swarm_wait'); expect(coordinatorToolSnapshots[0]).not.toContain('swarm_overview')
      expect(coordinatorToolSnapshots[1]).toContain('swarm'); expect(coordinatorToolSnapshots[1]).toContain('post_message'); expect(coordinatorToolSnapshots[1]).toContain('read_board'); expect(coordinatorToolSnapshots[1]).toContain('swarm_wait'); expect(coordinatorToolSnapshots[1]).not.toContain('swarm_overview')
      expect(coordinatorUserPrompts[1]).toContain('[board] the latest message is #')
      await wait(() => Boolean(d.runtime.listSessions().find(s => s.id === sessionId && s.status === 'idle' && s.messages.some(m => m.role === 'assistant' && String(m.content ?? '').includes('All swarm work verified!')))))
    } finally { await d.close() }
  })

  test('DaemonSwarmWorkspacePort allocates and cleans up share git worktrees and branch local clones', async () => {
    const repoDir = await makeTempDir('xerxes-swarm-git-'); expect(await runTestGit(repoDir, ['init'])).toBeDefined(); await writeFile(join(repoDir, 'README.md'), '# Repo\n', 'utf8'); await mkdir(join(repoDir, 'src'), { recursive: true })
    await writeFile(join(repoDir, 'src', 'index.ts'), 'export const x = 1\n', 'utf8'); await runTestGit(repoDir, ['add', '.']); await runTestGit(repoDir, ['commit', '-m', 'init'])
    const port = createDaemonSwarmWorkspacePort()
    expect((await port.createWorkspace({ mode: 'inherit', baseDir: repoDir, memberName: 'reader', sessionId: 'sess-ws' })).path).toBe(repoDir)
    const shared = await port.createWorkspace({ mode: 'share', baseDir: repoDir, memberName: 'author-share', sessionId: 'sess-ws' })
    expect(shared.path).not.toBe(repoDir); expect(existsSync(join(shared.path, 'src', 'index.ts'))).toBe(true)
    const branched = await port.createWorkspace({ mode: 'branch', baseDir: repoDir, memberName: 'author-branch', sessionId: 'sess-ws' })
    expect(branched.path).toContain(join('.xerxes', 'swarm-workspaces')); expect(existsSync(join(branched.path, 'src', 'index.ts'))).toBe(true)
    await writeFile(join(shared.path, 'dirty.txt'), 'dirty\n', 'utf8'); await writeFile(join(branched.path, 'dirty.txt'), 'dirty\n', 'utf8')
    await port.cleanupWorkspace({ mode: 'share', baseDir: repoDir, workspacePath: shared.path, memberName: 'author-share', sessionId: 'sess-ws', ...(shared.handle_id === undefined ? {} : { handleId: shared.handle_id }) })
    expect(existsSync(shared.path)).toBe(false)
    await port.cleanupWorkspace({ mode: 'branch', baseDir: repoDir, workspacePath: branched.path, memberName: 'author-branch', sessionId: 'sess-ws' })
    expect(existsSync(branched.path)).toBe(false); expect(existsSync(join(repoDir, 'src', 'index.ts'))).toBe(true)
    expect(await createDaemonSwarmModelCatalogPort({ defaultModel: () => 'claude-sonnet-4-5' }).listModels({ all: true })).toEqual([{ id: 'claude-sonnet-4-5', display_name: 'claude-sonnet-4-5', suggested: true }])
  })

  test('fork clones coordinator transcript history and stopped workers revive across daemon restarts via swarm.post', async () => {
    const root = await makeTempDir('xrx-sw-revive-'), storageRootDir = join(root, 'swarm-storage'), forkedUserContents: string[] = []; let revivedRuns = 0
    const makeWorkerLlm = (phase: 'first' | 'restarted') => makeFakeLlm(req => {
      for (const m of req.messages) if (m.role === 'user' && typeof m.content === 'string') forkedUserContents.push(m.content)
      if (phase === 'restarted') revivedRuns += 1
      return req.messages.some(m => m.role === 'tool' && m.name === 'swarm_wait') ? [{ content: '', finishReason: 'stop' }] : [{ toolCalls: [toolCall('swarm_wait', { since: 1, mentions_only: true }, `park_${phase}_${revivedRuns}`)], finishReason: 'tool_calls' }]
    })
    let rt1!: InMemoryDaemonRuntime, sessionId = ''
    const host1 = new DaemonSwarmHost({ storageRootDir, fallbackLlm: makeWorkerLlm('first'), defaultModel: () => 'gpt-4.1', sessionLookup: id => rt1.listSessions().find(s => s.id === id) })
    const d1 = await openSwarmDaemon({ root, llm: makeWorkerLlm('first'), swarmHost: host1, socketName: 'd1.sock', eventsDir: 'events1' }); rt1 = d1.runtime
    try {
      sessionId = String((await d1.client.call('initialize', { session_key: 'persist-key', project_dir: root })).session_id)
      d1.runtime.listSessions().find(s => s.id === sessionId)!.messages.push({ role: 'user', content: 'Context from coordinator exploration: auth lives in src/auth.ts' }, { role: 'assistant', content: 'Noted auth module path.' })
      const manager1 = await host1.ensureSession({ id: sessionId, cwd: root, model: 'gpt-4.1' })
      await manager1.add({ name: 'auditor', brief: 'Audit auth module.', fork: 'coordinator' }); await manager1.waitForIdle()
      expect(forkedUserContents.some(t => t.includes('auth lives in src/auth.ts'))).toBe(true)
      const boardSlash = await d1.client.call('slash', { command: '/swarm board' }); expect(boardSlash.ok).toBe(true); expect(boardSlash.open_board).toBe(true)
      expect((await d1.client.call('slash', { command: '/swarm kill' })).ok).toBe(false)
    } finally { await d1.close() }
    let rt2!: InMemoryDaemonRuntime
    const host2 = new DaemonSwarmHost({ storageRootDir, fallbackLlm: makeWorkerLlm('restarted'), defaultModel: () => 'gpt-4.1', sessionLookup: id => rt2.listSessions().find(s => s.id === id) })
    const d2 = await openSwarmDaemon({ root, llm: makeWorkerLlm('restarted'), swarmHost: host2, socketName: 'd2.sock', eventsDir: 'events2' }); rt2 = d2.runtime
    try {
      expect(((await d2.client.call('swarm.status', { session_id: sessionId })).members as Array<{ readonly name: string; readonly state: string }>).find(m => m.name === 'auditor')?.state).toBe('stopped')
      await d2.client.call('swarm.post', { session_id: sessionId, text: '@auditor resume your check after restart' }); await wait(() => revivedRuns >= 1, 3_000)
    } finally { await d2.close() }
  })

  test('complete({ text: "/immortals" }) returns /immortals Command first with zero duplicate skills (and /swarm alias resolves), and session.side_question (/btw) runs read-only without mutating session transcript', async () => {
    const root = await makeTempDir('xrx-sw-complete-btw-'); await writeFile(join(root, 'notes.md'), 'Port 9091 is used by the local metrics server.\n', 'utf8')
    const seenToolSets: string[][] = []
    const sideLlm = makeFakeLlm(req => {
      seenToolSets.push((req.tools ?? []).map(t => t.function.name))
      return req.messages.some(m => m.role === 'tool' && m.name === 'ReadFile')
        ? [{ content: 'According to `notes.md`, ' }, { content: 'metrics runs on port **9091**.', finishReason: 'stop' }]
        : [{ toolCalls: [toolCall('ReadFile', { file_path: 'notes.md' }, 'btw_read_1')], finishReason: 'tool_calls' }]
    })
    const skillRegistry = new SkillRegistry(); await skillRegistry.discover(BUNDLED_SKILLS_DIRECTORY)
    const d = await openSwarmDaemon({ root, llm: sideLlm, skillRegistry, socketName: 'daemon-btw.sock' })
    try {
      const sessionId = String((await d.client.call('initialize', { session_key: 'btw-session', project_dir: root })).session_id)
      const completions = (await d.client.call('complete', { text: '/immortals' })).completions as Array<{ readonly value: string; readonly label: string; readonly meta: string; readonly category?: string }>
      expect(completions[0]).toMatchObject({ value: '/immortals', label: 'immortals', category: 'activity' })
      const skillLabels = completions.filter(e => e.category === undefined).map(e => e.label); expect(skillLabels).toContain('immortals-coordinator'); expect(skillLabels).toContain('immortals-monitor'); expect(skillLabels).toContain('immortals-narrator')
      expect(skillLabels).not.toContain('swarm-coordinator'); expect(skillLabels).not.toContain('swarm-monitor'); expect(skillLabels).not.toContain('swarm-narrator')
      expect(new Set(skillLabels).size).toBe(skillLabels.length)
      expect(((await d.client.call('complete', { text: '/swarm' })).completions as Array<{ readonly value: string; readonly label: string; readonly category?: string }>)[0]).toMatchObject({ value: '/immortals', label: 'immortals', category: 'activity' })
      const catalog = await d.client.call('commands.catalog', {})
      expect((catalog.pairs as Array<readonly [string, string]>).some(p => p[0] === '/immortals')).toBe(true)
      expect((catalog.canon as Record<string, string>)['/swarm']).toBe('/immortals')
      const liveSession = d.runtime.listSessions().find(s => s.id === sessionId)!
      liveSession.messages.push({ role: 'user', content: 'Refactor metrics exporter' }, { role: 'assistant', content: 'Inspecting exporter configuration.' })
      const before = liveSession.messages.length
      expect(await d.client.call('session.side_question', { session_id: sessionId, request_id: 'req-btw-1', question: 'Which port is in notes.md?' })).toEqual({
        ok: true, request_id: 'req-btw-1', session_id: sessionId, question: 'Which port is in notes.md?', answer: 'According to `notes.md`, metrics runs on port **9091**.', model: 'gpt-4.1',
      })
      expect(seenToolSets.length).toBeGreaterThan(0)
      for (const name of seenToolSets[0]!) expect(['ReadFile', 'GlobTool', 'GrepTool', 'FileOutlineTool', 'ListDir']).toContain(name)
      const btwEvents = d.client.eventsOf('btw_event'); expect(btwEvents.some(p => p.kind === 'begin' && p.request_id === 'req-btw-1')).toBe(true)
      expect(btwEvents.some(p => p.kind === 'delta' && p.request_id === 'req-btw-1')).toBe(true)
      expect(btwEvents.some(p => p.kind === 'end' && p.request_id === 'req-btw-1')).toBe(true); expect(liveSession.messages).toHaveLength(before)
      const slashBtw = await d.client.call('slash', { command: '/btw Confirm the port again' }); expect(slashBtw.ok).toBe(true); expect(String(slashBtw.answer)).toContain('9091'); expect(liveSession.messages).toHaveLength(before)
    } finally { await d.close() }
  })

  test('idle coordinator automatically wakes on worker quota/provider failure with model-switch remediation notice', async () => {
    const root = await makeTempDir('xrx-sw-err-wake-'), coordinatorWakePrompts: string[] = []
    const coordinatorLlm = makeFakeLlm(req => { coordinatorWakePrompts.push(String([...req.messages].reverse().find(m => m.role === 'user')?.content ?? '')); return [{ content: 'Noted worker quota failure; switching worker model.', finishReason: 'stop' }] })
    const failingWorkerLlm: LlmClient = { async complete() { throw new Error('insufficient_quota: model quota exhausted') }, async *stream() { yield* []; throw new Error('insufficient_quota: model quota exhausted') } }
    let rt!: InMemoryDaemonRuntime
    const swarmHost = new DaemonSwarmHost({ storageRootDir: join(root, 'swarm-state'), fallbackLlm: failingWorkerLlm, resolveWorkerLlm: () => failingWorkerLlm, defaultModel: () => 'gpt-4.1', sessionLookup: id => rt.listSessions().find(s => s.id === id) })
    const d = await openSwarmDaemon({ root, llm: coordinatorLlm, swarmHost, socketName: 'daemon-err.sock' }); rt = d.runtime
    try {
      const sessionId = String((await d.client.call('initialize', { session_key: 'err-wake-session', project_dir: root })).session_id)
      const manager = await swarmHost.ensureSession({ id: sessionId, cwd: root, model: 'gpt-4.1' })
      await manager.add({ name: 'flaky-worker', brief: 'Run task' }); await wait(() => coordinatorWakePrompts.length >= 1, 3_500)
      expect(coordinatorWakePrompts[0]).toContain('flaky-worker'); expect(coordinatorWakePrompts[0]).toMatch(/quota|model/i)
      expect(await d.client.call('swarm.model', { name: 'flaky-worker', model: 'gpt-4.1', reason: 'quota exhausted on primary model' })).toMatchObject({ status: 'switched', name: 'flaky-worker', model: 'gpt-4.1', reason: 'quota exhausted on primary model' })
      await wait(async () => ((await d.client.call('swarm.inspect', { name: 'flaky-worker' })).messages as Array<{ text: string }> ?? []).some(m => m.text.includes('quota exhausted on primary model')), 2_000)
    } finally { await d.close() }
  })

  test('session.side_question supports changeable model across profiles, emits btw_event tool pills, and parses /btw --model / -m flags without altering session model', async () => {
    const root = await makeTempDir('xrx-btw-model-'); await writeFile(join(root, 'config.txt'), 'cache_ttl=300\n', 'utf8')
    const profileStore = new ProfileStore(join(root, 'profiles.json'))
    profileStore.save({ name: 'openai-main', provider: 'openai', model: 'gpt-4.1', apiKey: 'sk-main', baseUrl: 'https://api.openai.com/v1', sampling: {}, setActive: true })
    profileStore.save({ name: 'gemini-fast', provider: 'gemini', model: 'gemini-2.5-flash', apiKey: 'gm-fast', baseUrl: 'https://generativelanguage.googleapis.com/v1beta', sampling: {}, setActive: false })
    profileStore.replaceModelCapabilities('gemini-fast', { 'gemini-2.5-flash': { context_limit: 1_000_000 }, 'gemini-2.5-pro': { context_limit: 1_000_000 } })
    const factoryCalls: Array<{ model: string; profileName: string | undefined; provider: string | undefined }> = [], defaultLlmModels: string[] = []
    const mainLlm = makeFakeLlm(req => { defaultLlmModels.push(req.model); return [{ content: `Main runtime answered on ${req.model}.`, finishReason: 'stop' }] })
    const altProfileLlm = makeFakeLlm(req => req.messages.some(m => m.role === 'tool' && m.name === 'ReadFile')
      ? [{ content: `Alt model (${req.model}) confirmed cache_ttl=300.`, finishReason: 'stop' }]
      : [{ toolCalls: [toolCall('ReadFile', { file_path: 'config.txt' }, 'btw_alt_read_1')], finishReason: 'tool_calls' }])
    const d = await openSwarmDaemon({
      root, llm: mainLlm, profileStore, socketName: 'daemon-btw-model.sock',
      extraServer: { sideQuestionClientFactory: (model, profile) => { factoryCalls.push({ model, profileName: profile?.name, provider: profile?.provider }); return altProfileLlm } },
    })
    try {
      const sessionId = String((await d.client.call('initialize', { session_key: 'btw-model-sess', project_dir: root })).session_id)
      expect(await d.client.call('session.side_question', { session_id: sessionId, request_id: 'req-alt-1', question: 'What is cache_ttl in config.txt?', model: 'gemini-2.5-pro' })).toEqual({
        ok: true, request_id: 'req-alt-1', session_id: sessionId, question: 'What is cache_ttl in config.txt?', answer: 'Alt model (gemini-2.5-pro) confirmed cache_ttl=300.', model: 'gemini-2.5-pro',
      })
      expect(factoryCalls[0]).toEqual({ model: 'gemini-2.5-pro', profileName: 'gemini-fast', provider: 'gemini' })
      expect(d.client.eventsOf('btw_event').filter(p => p.kind === 'tool' && p.request_id === 'req-alt-1').map(p => p.tool)).toEqual([
        { name: 'ReadFile', target: 'config.txt', status: 'running' }, { name: 'ReadFile', target: 'config.txt', status: 'done' },
      ])
      expect(await d.client.call('slash', { command: '/btw --model gemini-2.5-flash Check cache_ttl' })).toMatchObject({ ok: true, model: 'gemini-2.5-flash', question: 'Check cache_ttl' })
      expect(factoryCalls[1]).toEqual({ model: 'gemini-2.5-flash', profileName: 'gemini-fast', provider: 'gemini' })
      expect(await d.client.call('slash', { command: '/btw -m custom-stub-model Quick question' })).toMatchObject({ ok: true, model: 'custom-stub-model', answer: 'Main runtime answered on custom-stub-model.' })
      expect(defaultLlmModels).toContain('custom-stub-model'); const liveSession = d.runtime.listSessions().find(s => s.id === sessionId)!
      expect(liveSession.model).toBe('gpt-4.1'); expect(liveSession.messages).toHaveLength(0)
    } finally { await d.close() }
  })

  test('leased session-owned clients receive broadcastEvent (swarm_event, btw_event, coordinator wake text_part) exactly once with origin: "agent"', async () => {
    const root = await makeTempDir('xrx-lease-dedup-')
    const coordinatorLlm = makeFakeLlm(req => String([...req.messages].reverse().find(m => m.role === 'user')?.content ?? '').includes('Quick check?')
      ? [{ content: 'Side ' }, { content: 'answer.', finishReason: 'stop' }]
      : [{ content: 'All ' }, { content: 'eight ' }, { content: 'workers ' }, { content: 'done.', finishReason: 'stop' }])
    let rt!: InMemoryDaemonRuntime
    const swarmHost = new DaemonSwarmHost({ storageRootDir: join(root, 'swarm-state'), fallbackLlm: coordinatorLlm, resolveWorkerLlm: () => coordinatorLlm, defaultModel: () => 'gpt-4.1', sessionLookup: id => rt.listSessions().find(s => s.id === id) })
    const d = await openSwarmDaemon({ root, llm: coordinatorLlm, swarmHost, socketName: 'daemon-lease-dedup.sock', realSocket: true }); rt = d.runtime
    try {
      expect((await d.client.call('connection.lease', {})).ok).toBe(true)
      const sessionId = String((await d.client.call('initialize', { session_key: 'leased-dedup-sess', project_dir: root, session_owned_turns: true })).session_id)
      expect((await d.client.call('session.side_question', { session_id: sessionId, request_id: 'btw-dedup-1', question: 'Quick check?' })).ok).toBe(true)
      const btwFrames = d.client.eventsOf('btw_event').filter(p => p.request_id === 'btw-dedup-1')
      expect(btwFrames.filter(p => p.kind === 'begin')).toHaveLength(1); expect(btwFrames.filter(p => p.kind === 'end')).toHaveLength(1)
      expect(btwFrames.filter(p => p.kind === 'delta').map(p => String(p.delta ?? '')).join('')).toBe('Side answer.')
      const manager = await swarmHost.ensureSession({ id: sessionId, cwd: root, model: 'gpt-4.1' }), before = d.client.frames.length
      await manager.postMessage({ caller: 'user', text: '@coordinator [done] All findings ready.' })
      await wait(() => d.client.frames.slice(before).some(f => f.method === 'event' && f.params?.type === 'turn_end'), 4_000); await Bun.sleep(40)
      const wakeFrames = d.client.frames.slice(before).filter(f => f.method === 'event')
      expect(wakeFrames.filter(f => f.params?.type === 'swarm_event' && f.params.payload?.kind === 'message_posted' && (f.params.payload?.message as Record<string, unknown> | undefined)?.agent === 'user')).toHaveLength(1)
      const turnBegins = wakeFrames.filter(f => f.params?.type === 'turn_begin'); expect(turnBegins).toHaveLength(1); expect(turnBegins[0]?.params?.payload?.origin).toBe('agent')
      expect(wakeFrames.filter(f => f.params?.type === 'text_part').map(f => String(f.params?.payload?.text ?? '')).join('')).toBe('All eight workers done.')
      expect(wakeFrames.filter(f => f.params?.type === 'turn_end')).toHaveLength(1)
    } finally { await d.close() }
  })

  test('persists and restores Immortals swarm (title, members, channels, posts, overview), todos, goal, and subagents across daemon restart and cwd shifts without cross-session leakage', async () => {
    const root = await makeTempDir('xerxes-swarm-resume-restart-'), subDir = join(root, 'nested-workspace'); await mkdir(subDir, { recursive: true })
    const homeDir = join(root, 'xerxes-home'), prevHome = process.env.XERXES_HOME; process.env.XERXES_HOME = homeDir
    try {
      const swarmHost1 = new DaemonSwarmHost({ defaultModel: () => 'gpt-4.1' }), d1 = await openSwarmDaemon({ root, swarmHost: swarmHost1, socketName: 'daemon-1.sock', eventsDir: 'events-1' })
      let sessionId = ''
      try {
        sessionId = String((await d1.client.call('initialize', { session_key: 'resume-swarm-src', project_dir: root })).session_id)
        const mgr = await swarmHost1.ensureSession({ id: sessionId, cwd: subDir, model: 'gpt-4.1' }); await mgr.activate(true)
        await mgr.setTitle({ caller: 'coordinator', title: 'Resume Persistence Audit' })
        await mgr.add({ caller: 'coordinator', name: 'auditor', brief: 'Audit resume state restoration', model: 'gpt-4.1' })
        await mgr.add({ caller: 'coordinator', name: 'narrator', brief: 'Summarize board progress', model: 'gpt-4.1' })
        await mgr.channelAction({ caller: 'coordinator', op: 'create', channel: 'findings', topic: 'Audit notes' })
        await mgr.postMessage({ caller: 'auditor', text: '[done] Verified all persistence files.' })
        await mgr.updateOverview({ caller: 'narrator', summary: '1/1 audit complete', markdown: '## Resume Audit\n- All slices green' }); await mgr.waitForIdle()
        const live = d1.runtime.listSessions().find(s => s.id === sessionId)!
        live.messages.push({ role: 'user', content: 'Run full Immortals resume audit' }, { role: 'assistant', content: 'Audit complete and persisted.' })
        live.turnCount = 2; live.totalInputTokens = 1400; live.totalOutputTokens = 320; live.interactionMode = 'plan'; live.planMode = true; live.reasoningEffort = 'high'; live.metadata.title = 'Persisted Audit Chat'
        createGoal(live.metadata, sessionId, { objective: 'Ensure zero state loss on resume' }, Date.now())
        live.metadata.xerxes_todos_v1 = [{ id: 'todo-1', content: 'Persist swarm board', status: 'completed' }, { id: 'todo-2', content: 'Hydrate TUI stores', status: 'in_progress' }]
        live.metadata.xerxes_subagent_snapshots_v1 = [{ id: 'sub-1', name: 'auditor', title: 'Audit resume hydration', status: 'completed', summary: 'All checks passed' }]
        await d1.runtime.flushSessions()
      } finally { await d1.close() }
      const d2 = await openSwarmDaemon({ root, model: 'default-model', swarmHost: new DaemonSwarmHost({ defaultModel: () => 'default-model' }), socketName: 'daemon-2.sock', eventsDir: 'events-2' })
      try {
        const rs = (await d2.client.call('initialize', { resume_session_id: sessionId, project_dir: root, session_key: 'resumed-client' })).session as Record<string, unknown>
        expect(rs.id).toBe(sessionId); expect(rs.title).toBe('Persisted Audit Chat'); expect(rs.mode).toBe('plan'); expect(rs.model).toBe('gpt-4.1')
        expect(rs.reasoning_effort).toBe('high'); expect(rs.goal).toBe('Ensure zero state loss on resume'); expect(rs.goal_phase).toBe('active')
        expect(rs.input_tokens).toBe(1400); expect(rs.output_tokens).toBe(320); expect(rs.turn_count).toBe(2)
        expect(rs.todos).toEqual([{ id: 'todo-1', content: 'Persist swarm board', status: 'completed' }, { id: 'todo-2', content: 'Hydrate TUI stores', status: 'in_progress' }])
        expect(rs.subagent_snapshots).toEqual([expect.objectContaining({ id: 'sub-1', name: 'auditor', status: 'completed' })])
        const status = await d2.client.call('swarm.status', { session_id: sessionId }); expect(status.active).toBe(true); expect(status.title).toBe('Resume Persistence Audit'); expect(status.head).toBeGreaterThanOrEqual(3)
        expect(status.overview).toMatchObject({ summary: '1/1 audit complete', markdown: '## Resume Audit\n- All slices green' })
        expect((status.channels as Array<{ name: string }>).map(c => c.name)).toContain('findings')
        const members = status.members as Array<{ name: string; state: string; model: string }>
        expect(members.find(m => m.name === 'auditor')).toMatchObject({ state: 'stopped', model: 'gpt-4.1' })
        expect(members.find(m => m.name === 'narrator')).toMatchObject({ state: 'stopped', model: 'gpt-4.1' })
        const boardMessages = (await d2.client.call('swarm.board', { session_id: sessionId, limit: 50 })).messages as Array<{ agent: string; text: string }>
        expect(boardMessages.length).toBeGreaterThanOrEqual(3); expect(boardMessages.some(m => m.agent === 'auditor' && m.text.includes('Verified all persistence files.'))).toBe(true)
        const fresh = await d2.client.call('initialize', { session_key: 'unrelated-session', project_dir: root })
        const unrelatedStatus = await d2.client.call('swarm.status', { session_id: String(fresh.session_id) }); expect(unrelatedStatus.active).toBe(false); expect(unrelatedStatus.head).toBe(0); expect(unrelatedStatus.title).toBe('')
      } finally { await d2.close() }
    } finally { if (prevHome === undefined) delete process.env.XERXES_HOME; else process.env.XERXES_HOME = prevHome }
  })

  test('session.side_question routes claude-code/opus sessions away from unrelated custom runtimeClient and falls back on custom /responses 404', async () => {
    const root = await makeTempDir('xerxes-btw-routing-'), profileStore = new ProfileStore(join(root, 'profiles.json'))
    profileStore.save({ name: 'my-custom', provider: 'custom', model: 'custom-model', apiKey: 'custom-key', baseUrl: 'https://custom-endpoint.invalid/v1', sampling: {}, responsesApi: true, setActive: true })
    let customDefaultCalls = 0
    const customDefaultLlm = makeFakeLlm(() => { customDefaultCalls += 1; throw new Error('Client custom: Responses API stream request failed (404): 404 page not found') })
    const factoryCalls: Array<{ model: string; profileName: string | undefined }> = []
    const claudeSideLlm = makeFakeLlm(req => [{ content: `Answered via ${req.model}.`, finishReason: 'stop' }])
    const d = await openSwarmDaemon({
      root, llm: customDefaultLlm, model: 'custom-model', profileStore, socketName: 'daemon-btw-claude.sock',
      extraServer: { sideQuestionClientFactory: (model, profile) => { factoryCalls.push({ model, profileName: profile?.name }); return claudeSideLlm } },
    })
    try {
      const sessionId = String((await d.client.call('initialize', { session_key: 'claude-code-sess', project_dir: root })).session_id)
      const live = d.runtime.listSessions().find(s => s.id === sessionId)!; live.model = 'claude-code/opus'; live.modelPinned = true
      expect(await d.client.call('session.side_question', { session_id: sessionId, request_id: 'btw-cc-1', question: 'what are the changes?' })).toMatchObject({ ok: true, model: 'claude-code/opus', answer: 'Answered via claude-code/opus.' })
      expect(customDefaultCalls).toBe(0); expect(factoryCalls[0]).toEqual({ model: 'claude-code/opus', profileName: 'claude-code' })
      expect(await d.client.call('session.side_question', { session_id: sessionId, request_id: 'btw-cc-2', question: 'quick summary?', model: 'cc/sonnet' })).toMatchObject({ ok: true, model: 'claude-code/sonnet', answer: 'Answered via claude-code/sonnet.' })
      expect(customDefaultCalls).toBe(0); expect(factoryCalls[1]).toEqual({ model: 'claude-code/sonnet', profileName: 'claude-code' })
      const beforeSlash = d.client.frames.length; expect(await d.client.call('slash', { command: '/activity' })).toMatchObject({ ok: true })
      const body = String(d.client.frames.slice(beforeSlash).find(f => f.method === 'event' && f.params?.type === 'notification')?.params?.payload?.body ?? '')
      expect(body).not.toContain('"rows"'); expect(body).toContain('No background activity recorded.')
    } finally { await d.close() }
  })

  test('/immortals in objective (Goal) mode and mid-turn steering exposes swarm tools, injects coordinator <turn-context>, and preserves /immortals display text', async () => {
    const root = await makeTempDir(), seenToolNames: string[][] = [], seenUserMessages: string[] = [], steerGate = deferred(); let turn2Entered = false, callCount = 0
    const llm: LlmClient = {
      async *stream(req) {
        seenToolNames.push((req.tools ?? []).map(t => t.function.name))
        const lu = [...req.messages].reverse().find(m => m.role === 'user'), lt = typeof lu?.content === 'string' ? lu.content : JSON.stringify(lu?.content ?? '')
        seenUserMessages.push(lt); callCount += 1
        if (lt.includes('working on round 69') && !turn2Entered) { turn2Entered = true; await steerGate.promise }
        yield { content: `Blocked on verification fixture (${callCount}).`, usage: { inputTokens: 12, outputTokens: 6 } }
      },
    }
    const d = await openSwarmDaemon({ root, runner: new AgentTurnRunner({ agentDefinitions: BUILTIN_AGENTS, llm, model: 'gpt-4.1' }), swarmHost: new DaemonSwarmHost({ storageRootDir: join(root, 'swarms'), defaultModel: () => 'gpt-4.1' }), socketName: 'daemon-immortals-steer.sock' })
    try {
      const sessionId = String((await d.client.call('initialize', { session_key: 'immortals-goal-mode', project_dir: root })).session_id)
      d.runtime.listSessions().find(s => s.id === sessionId)!.interactionMode = 'objective'; const beforeTurn1 = d.client.frames.length
      expect((await d.client.call('turn.submit', { session_key: 'immortals-goal-mode', text: '/immortals do it parallel', display_text: '/immortals do it parallel' })).ok).toBe(true)
      await wait(() => d.client.frames.slice(beforeTurn1).some(f => f.method === 'event' && f.params?.type === 'turn_end'))
      expect(d.client.frames.slice(beforeTurn1).filter(f => f.method === 'event' && f.params?.type === 'notification' && f.params.payload?.level === 'error').map(f => f.params?.payload?.message)).toEqual([])
      expect(seenToolNames[0]).toContain('swarm'); expect(seenUserMessages[0]).toContain('[Immortals Coordinator ACTIVE]')
      expect(seenUserMessages[0]).toContain('swarm{action:"add"'); expect(seenUserMessages[0]).toContain('Do NOT use `AgentTool`, `SpawnAgentsTool`'); expect(seenUserMessages[0]).toContain('/immortals do it parallel')
      const transcript1 = (((await d.client.call('session.status', { session_key: 'immortals-goal-mode' })).session as Record<string, unknown>).transcript ?? []) as Array<{ content: unknown }>
      expect(transcript1[0]?.content).toBe('/immortals do it parallel'); const beforeTurn2 = d.client.frames.length
      await d.client.call('turn.submit', { session_key: 'immortals-goal-mode', text: 'working on round 69', display_text: 'working on round 69' }); await wait(() => turn2Entered)
      expect(await d.client.call('turn.steer', { session_key: 'immortals-goal-mode', text: '/immortals split into 3 workers' })).toMatchObject({ ok: true })
      expect(d.client.frames.slice(beforeTurn2).find(f => f.method === 'event' && f.params?.type === 'steer_input')?.params?.payload?.content).toBe('/immortals split into 3 workers')
      steerGate.resolve(); await wait(() => d.client.frames.slice(beforeTurn2).some(f => f.method === 'event' && f.params?.type === 'turn_end'))
      expect(seenUserMessages.some(m => m.includes('[Immortals Coordinator ACTIVE — user invoked /immortals]') && m.includes('/immortals split into 3 workers'))).toBe(true)
    } finally { steerGate.resolve(); await d.close() }
  })

  test('Turn 1 /immortals AND mid-turn swarm{action:"add"} both unlock read_board/post_message/swarm_wait in the same turn without "not configured" errors', async () => {
    const root = await makeTempDir(), stepTools: string[][] = [], toolResultTexts: string[] = []; let coordStep = 0
    const llm: LlmClient = {
      async *stream(req) {
        const sysText = req.messages.filter(m => m.role === 'system').map(m => typeof m.content === 'string' ? m.content : '').join('\n')
        if (sysText.includes('<swarm_worker>')) {
          if (!req.messages.some(m => m.role === 'tool')) { yield { toolCalls: [toolCall('post_message', { text: '@coordinator [done] Worker output ready.' }, 'w_post_1')], finishReason: 'tool_calls' }; return }
          yield { content: 'Worker done.', finishReason: 'stop' }; return
        }
        stepTools.push((req.tools ?? []).map(t => t.function.name))
        for (const m of req.messages) if (m.role === 'tool' && typeof m.content === 'string') toolResultTexts.push(m.content)
        coordStep += 1
        if (coordStep === 1) { yield { toolCalls: [toolCall('swarm', { action: 'add', name: 'scout', brief: 'Post report to @coordinator.' }, 'c_add_mid')], finishReason: 'tool_calls' }; return }
        if (coordStep === 2) { yield { toolCalls: [toolCall('swarm_wait', { since: 1, mentions_only: true }, 'c_wait_mid')], finishReason: 'tool_calls' }; return }
        if (coordStep === 3) { yield { toolCalls: [toolCall('read_board', { since: 0, limit: 20 }, 'c_read_mid')], finishReason: 'tool_calls' }; return }
        yield { content: 'Synthesized worker report in same turn!', finishReason: 'stop' }
      },
    }
    const d = await openSwarmDaemon({ root, llm, swarmHost: new DaemonSwarmHost({ storageRootDir: join(root, 'swarms'), fallbackLlm: llm, defaultModel: () => 'gpt-4.1' }), socketName: 'daemon-midturn-unlock.sock' })
    try {
      await d.client.call('initialize', { session_key: 'midturn-unlock', project_dir: root }); const before = d.client.frames.length
      await d.client.call('turn.submit', { session_key: 'midturn-unlock', text: 'Spawn a scout and synthesize its report in this turn.' })
      await wait(() => d.client.frames.slice(before).some(f => f.method === 'event' && f.params?.type === 'turn_end'), 3_500)
      expect(stepTools[0]).toEqual(['swarm']); expect(stepTools[1]).toContain('swarm_wait'); expect(stepTools[1]).toContain('read_board')
      expect(stepTools[1]).toContain('post_message'); expect(stepTools[2]).toContain('read_board')
      expect(toolResultTexts.join('\n')).not.toContain('was not configured for this turn'); expect(toolResultTexts.join('\n')).toContain('Worker output ready.')
    } finally { await d.close() }
  })
})
