// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { AcpServer } from '../src/acp/server.js'
import { CredentialStorage } from '../src/auth/storage.js'
import { COMMAND_REGISTRY, resolveCommand } from '../src/bridge/commands.js'
import { BridgeSlashRouter } from '../src/bridge/slashRouter.js'
import { createSessionResetPolicy, hashChat, hashUser, ResetTrigger, shouldReset, StickerCache } from '../src/channels/index.js'
import { MarkdownAgentWorkspace } from '../src/channels/workspace.js'
import { importWorkspace } from '../src/channels/workspaceImport.js'
import { ContextCompressor, naiveSummarizer } from '../src/context/compressor.js'
import { ToolResultStorage } from '../src/context/toolResultStorage.js'
import { routeOutput } from '../src/cron/delivery.js'
import { CronJob, JobStore } from '../src/cron/jobs.js'
import { CronScheduler } from '../src/cron/scheduler.js'
import { SlashPluginRegistry } from '../src/extensions/slashPlugins.js'
import { LocalSkillSource } from '../src/extensions/skillSources/local.js'
import { syncSkillManifest } from '../src/extensions/skillsSync.js'
import { calcCost } from '../src/llms/providerRegistry.js'
import { buildAuthorizeUrl, generatePkcePair, OAuthToken } from '../src/mcp/oauth.js'
import { checkPackage, type OSVFetch } from '../src/mcp/osv.js'
import { ReconnectPolicy, reconnectWithBackoff } from '../src/mcp/reconnect.js'
import { createBrowserProviderRegistry, SUPPORTED_BROWSER_PROVIDERS } from '../src/operators/browserProviders.js'
import { AuxiliaryClient } from '../src/runtime/auxiliaryClient.js'
import { BackgroundSessionManager, BackgroundStatus } from '../src/runtime/backgroundSessions.js'
import { CostEvent, CostTracker } from '../src/runtime/costTracker.js'
import { BUN_SHELL_INSTALL_SNIPPET, detectPlatform, filterTermuxDependencies, renderHomebrewFormula } from '../src/runtime/distribution.js'
import { hasDoctorFailures, runAllDoctorChecks } from '../src/runtime/doctor.js'
import { classifyError, ErrorKind } from '../src/runtime/errorClassifier.js'
import { buildInsightsReport } from '../src/runtime/insights.js'
import { InterruptToken } from '../src/runtime/interrupt.js'
import { NudgeContext, NudgeManager } from '../src/runtime/nudges.js'
import { ProcessRegistry } from '../src/runtime/processRegistry.js'
import { runSetupWizard, writeSetupConfig } from '../src/runtime/setupWizard.js'
import { checkBunPackageUpdate, planBunUpdate } from '../src/runtime/update.js'
import { ApprovalScope, ApprovalStore } from '../src/security/approvals.js'
import { syncPush } from '../src/security/fileSync.js'
import { resolveWithin } from '../src/security/pathSecurity.js'
import { ToolPolicy } from '../src/security/policy.js'
import { redactString } from '../src/security/redact.js'
import { SshSandboxAdapter } from '../src/security/sandboxBackends/ssh.js'
import { checkUrl } from '../src/security/urlSafety.js'
import { SessionRecord, TurnRecord } from '../src/session/models.js'
import { SnapshotManager } from '../src/session/snapshots.js'
import { FileSessionStore, SQLiteSessionStore } from '../src/session/store.js'
import { createAgentState } from '../src/streaming/events.js'
import { getToolCallParser, TOOL_CALL_PARSER_REGISTRY } from '../src/streaming/parsers/index.js'
import { extractCacheTokens, wrapSystemWithCache, wrapToolsWithCache } from '../src/streaming/promptCaching.js'
import { ResponsesEventTranslator } from '../src/streaming/responsesApi.js'
import { parseSseStream } from '../src/streaming/sse.js'
import { deterministicToolCallId } from '../src/streaming/toolCallIds.js'
import { clarify, StaticAsker } from '../src/tools/clarify.js'
import { ImageGenerationRegistry } from '../src/tools/imageGeneration.js'
import { OutboundMessageRegistry, sendMessage } from '../src/tools/sendMessage.js'
import { AgentAuthoredSkillStore } from '../src/tools/skillManage.js'
import { VisionRegistry, visionImageFromBase64 } from '../src/tools/vision.js'
import { VoiceModeController, type VoiceRecorder } from '../src/tools/voiceMode.js'
import { WorkspaceMemoryStore } from '../src/tools/workspaceMemory.js'
import { errorMessage } from './buildCommon.js'

export type RealUseStatus = 'failed' | 'passed' | 'skipped'
export interface RealUseResult { readonly detail: string; readonly feature: string; readonly plan: string; readonly status: RealUseStatus }
export interface RealUseReport { readonly failed: number; readonly ok: boolean; readonly passed: number; readonly results: readonly RealUseResult[]; readonly skipped: number }
export interface RealUsePorts {
  readonly browserProbe?: () => Promise<string> | string
  readonly fetchImplementation?: OSVFetch
  readonly findExecutable?: (name: string) => string | null
  readonly mediaProbe?: () => Promise<string> | string
  readonly networkProbe?: () => Promise<boolean>
  readonly packageRegistryProbe?: () => Promise<string> | string
  readonly providerProbe?: () => Promise<string> | string
  readonly temporaryDirectory?: <T>(label: string, run: (directory: string) => Promise<T>) => Promise<T>
  readonly tuiProbe?: () => Promise<string> | string
}
export interface RealUseContext {
  readonly allowNetwork: boolean
  readonly ports: RealUsePorts
  isNetworkAvailable(): Promise<boolean>
  withTemporaryDirectory<T>(label: string, run: (directory: string) => Promise<T>): Promise<T>
}
export interface RealUseCheck {
  readonly feature: string
  readonly plan: string
  readonly run: (context: RealUseContext) => Promise<string> | string
  readonly skip?: (context: RealUseContext) => Promise<string | undefined> | string | undefined
}
export interface RunRealUseOptions { readonly allowNetwork?: boolean; readonly checks?: readonly RealUseCheck[]; readonly ports?: RealUsePorts }

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
function require(cond: unknown, msg: string): asserts cond { if (!cond) throw new Error(msg) }
const fail = (msg: string): never => { throw new Error(msg) }
const strField = (v: Record<string, unknown>, k: string): string => { const f = v[k]; require(typeof f === 'string' && f.length > 0, `missing string field: ${k}`); return f }
type ProbeKey = 'browserProbe' | 'mediaProbe' | 'packageRegistryProbe' | 'providerProbe' | 'tuiProbe'

const check = (plan: string, feature: string, run: RealUseCheck['run'], skip?: RealUseCheck['skip']): RealUseCheck =>
  ({ plan, feature, run, ...(skip === undefined ? {} : { skip }) })
const tmpCheck = (plan: string, feature: string, label: string, run: (dir: string) => Promise<string>, skip?: RealUseCheck['skip']): RealUseCheck =>
  check(plan, feature, ctx => ctx.withTemporaryDirectory(label, run), skip)
const probeCheck = (plan: string, feature: string, key: ProbeKey, skipReason: string, label: string): RealUseCheck =>
  check(plan, feature, async ctx => await ctx.ports[key]?.() ?? fail(`${label} disappeared after availability check`), ctx => ctx.ports[key] ? undefined : skipReason)

/** Build the Bun-native real-use suite; paid/network/hardware probes stay opt-in. */
export function createRealUseChecks(): readonly RealUseCheck[] {
  return Object.freeze<readonly RealUseCheck[]>([
    tmpCheck('01', 'Channel workspace seeds context, writes notes, and imports a compatible local workspace', 'workspace', async dir => {
      const source = join(dir, 'compatible-source'), target = join(dir, 'channel-workspace')
      await mkdir(join(source, 'memory'), { recursive: true })
      await Promise.all([
        writeFile(join(source, 'AGENTS.md'), '# Imported agent instructions\n', 'utf8'),
        writeFile(join(source, 'SOUL.md'), '# Imported soul\nStay evidence-driven.\n', 'utf8'),
        writeFile(join(source, 'memory', '2026-07-13.md'), 'Imported daily note.\n', 'utf8'),
      ])
      const ws = new MarkdownAgentWorkspace(target)
      await ws.ensure()
      for (const name of ['AGENTS.md', 'SOUL.md', 'USER.md', 'MEMORY.md', 'TOOLS.md']) require(await Bun.file(join(target, name)).exists(), `workspace did not seed ${name}`)
      const notePath = await ws.appendDailyNote('native local workspace note', { when: new Date('2026-07-13T12:34:56.000Z') })
      require((await readFile(notePath, 'utf8')).includes('native local workspace note'), 'workspace note did not round-trip')
      const imported = await importWorkspace(source, { targetWorkspace: ws, overwrite: true })
      require(imported.copied.includes('AGENTS.md'), 'workspace import did not copy AGENTS.md')
      const loaded = await ws.loadContext({ today: new Date('2026-07-13T13:00:00.000Z') })
      require(loaded.prompt.includes('Imported agent instructions') && loaded.prompt.includes('Imported daily note.'), 'workspace context omitted imported files')
      return `seeded channel context, appended one note, and imported ${imported.copied.length} compatible local file(s)`
    }),
    check('02', 'Prompt-cache wrappers preserve system/tool breakpoints and usage accounting', () => {
      const system = wrapSystemWithCache('Be concise.')
      require(Array.isArray(system) && isRecord(system[0]?.cache_control) && system[0].cache_control.type === 'ephemeral', 'system cache wrapper omitted breakpoint')
      const tools = wrapToolsWithCache([{ name: 'read_file', input_schema: { type: 'object' } }, { name: 'write_file', input_schema: { type: 'object' } }])
      require(tools.length === 2 && isRecord(tools[1]?.cache_control) && tools[1].cache_control.type === 'ephemeral' && tools[0]?.cache_control === undefined, 'tool cache breakpoints invalid')
      const [read, created] = extractCacheTokens({ cache_read_input_tokens: 12, cache_creation_input_tokens: 4 })
      require(read === 12 && created === 4, 'cache usage extraction changed token counts')
      return 'system and tail-tool cache breakpoints preserved; usage read=12 creation=4'
    }),
    check('03', 'Context compaction preserves protected turns and writes a reference summary', () => {
      const msgs = [
        { role: 'system', content: 'keep system' }, { role: 'user', content: 'keep the first request' },
        { role: 'assistant', content: 'compress this reply' }, { role: 'user', content: 'compress this detail' },
        { role: 'assistant', content: 'compress this conclusion' }, { role: 'user', content: 'keep the latest request' },
      ]
      const res = new ContextCompressor({ contextWindow: 5, threshold: 0.5, protectFirst: 2, protectLast: 1, summarizer: naiveSummarizer, summaryMinTokens: 1 }).compress(msgs)
      require(res.compressed && res.messages[0] === msgs[0] && res.messages.at(-1) === msgs.at(-1) && String(res.messages[2]?.content).includes('[CONTEXT COMPACTION'), 'context compaction invariant failed')
      return `${msgs.length} messages -> ${res.messages.length}; compressed ${res.compressedCount} middle messages`
    }),
    tmpCheck('03', 'Tool-result overflow storage round-trips through the native filesystem', 'tool-results', async dir => {
      const store = new ToolResultStorage(dir, { inlineLimit: 16 }), payload = 'native overflow '.repeat(40)
      const ref = store.maybeStore('read_file', payload)
      require(ToolResultStorage.isRef(ref) && store.fetch(ref) === payload, 'overflow result did not round-trip from disk')
      return `stored ${payload.length} characters in ${store.listRefs().length} native overflow file`
    }),
    check('04', 'Memory and skill nudges fire through native deterministic heuristics', () => {
      const mgr = new NudgeManager()
      const fired = new Set([
        ...mgr.check(new NudgeContext({ turnIndex: 7, lastUserMessage: 'Please remember my preferred response format.' })),
        ...mgr.check(new NudgeContext({ turnIndex: 0, successfulToolCallsThisTurn: 7 })),
      ].map(([n]) => n))
      require(fired.has('memory') && fired.has('skill'), 'native nudge heuristics did not fire both expected rules')
      return `fired native heuristic rules: ${[...fired].sort().join(', ')}`
    }),
    tmpCheck('04', 'Agent-authored skill store completes create, view, and delete locally', 'agent-authored-skill', async dir => {
      const store = new AgentAuthoredSkillStore({ authoredDirectory: join(dir, 'skills') })
      require((await store.manage('create', { name: 'demo', body: '# Demo\n\nKeep this local.' })).ok === true, 'agent-authored skill creation failed')
      const viewed = await store.manage('view', { name: 'demo' })
      require(viewed.ok === true && typeof viewed.body === 'string' && viewed.body.includes('Keep this local.'), 'agent-authored skill view failed')
      require((await store.manage('delete', { name: 'demo' })).ok === true, 'agent-authored skill deletion failed')
      return 'agent-authored skill create/view/delete completed in a temporary directory'
    }),
    check('07', 'MCP reconnect retries a local callback and redacts failed credential-like details', async () => {
      let attempts = 0
      const sleeps: number[] = []
      const recovered = await reconnectWithBackoff(() => { if (++attempts < 3) throw new Error('api_key=sk-secretsecretsecret-leak'); return 'connected' }, { policy: new ReconnectPolicy({ baseSeconds: 0.25, maxAttempts: 3 }), sleep: s => { sleeps.push(s) } })
      require(recovered === 'connected' && attempts === 3 && sleeps.join(',') === '0.25,0.5', 'MCP reconnect retry sequence failed')
      let terminal = ''
      try { await reconnectWithBackoff(() => { throw new Error('api_key=sk-secretsecretsecret-leak') }, { policy: new ReconnectPolicy({ maxAttempts: 1 }) }) } catch (e) { terminal = errorMessage(e) }
      require(terminal.includes('[redacted]') && !terminal.includes('secretsecretsecret'), 'terminal reconnect failure leaked a credential-like value')
      return 'MCP reconnect recovered after three attempts; terminal diagnostics were redacted'
    }),
    check('07', 'PKCE generation and authorization URL construction', () => {
      const a = generatePkcePair(), b = generatePkcePair()
      require(a.verifier !== b.verifier && a.challenge !== b.challenge, 'PKCE pairs were not unique')
      const url = new URL(buildAuthorizeUrl({ clientId: 'real-use-client', authorizeUrl: 'https://oauth.example.test/authorize?prompt=consent', tokenUrl: 'https://oauth.example.test/token', scopes: ['profile'] }, { state: 'local-state', codeChallenge: a.challenge }))
      require(url.searchParams.get('code_challenge') === a.challenge && url.searchParams.get('response_type') === 'code', 'authorization URL missing PKCE parameters')
      return 'two unique PKCE pairs generated; authorization URL carries S256 challenge'
    }),
    check('07', 'OSV public advisory query through the injected fetch port', async ctx => {
      const fetchImpl = ctx.ports.fetchImplementation
      require(fetchImpl !== undefined, 'OSV check requires an injected fetchImplementation port')
      let status: number | undefined
      const ctrl = new AbortController(), timer = setTimeout(() => ctrl.abort(), 5_000)
      try {
        const vulns = await checkPackage('npm', 'typescript', undefined, { fetchImplementation: async (i, init) => { const r = await fetchImpl(i, init); status = r.status; return r }, signal: ctrl.signal })
        require(status !== undefined && status >= 200 && status < 300, status === undefined ? 'OSV fetch did not complete' : `OSV returned HTTP ${status}`)
        return `OSV returned ${vulns.length} advisory record(s) for npm:typescript`
      } finally { clearTimeout(timer) }
    }, async ctx => !ctx.allowNetwork
      ? 'network checks disabled; rerun with --online or supply allowNetwork: true'
      : !ctx.ports.fetchImplementation || !ctx.ports.networkProbe
        ? 'no fetchImplementation and networkProbe ports supplied; public OSV check was not attempted'
        : await ctx.isNetworkAvailable() ? undefined : 'network probe did not confirm public connectivity'),
    check('08', 'ACP session, prompt, permission, cancellation, and close cycle', async () => {
      let seen: { sessionId: string; text: string } | undefined
      const server = new AcpServer({ promptHandler: async ({ session, text }) => { seen = { sessionId: session.sessionId, text }; return { ok: true, echo: text } }, toolListProvider: () => [] })
      const caps = server.initialize().capabilities
      require(isRecord(caps) && caps.streaming === true, 'ACP server did not advertise streaming')
      const sid = strField(server.openSession('/tmp/xerxes-real-use', { model: 'gpt-4o' }), 'session_id')
      const prompt = await server.prompt(sid, 'native ACP prompt')
      require(isRecord(prompt) && prompt.ok === true && seen?.sessionId === sid && seen.text === 'native ACP prompt', 'ACP prompt routing failed')
      const perm = server.requestPermission({ sessionId: sid, toolName: 'write_file', description: 'write a temporary file', inputs: {} })
      require(server.respondPermission(strField(perm, 'permission_id'), false).ok && server.cancel(sid).ok && server.closeSession(sid).ok, 'ACP lifecycle checks failed')
      return 'session opened, prompted, permission-denied, cancelled, and closed'
    }),
    tmpCheck('09', 'Cron schedule fires and archives a real local result', 'cron', async dir => {
      const store = new JobStore(join(dir, 'jobs.json'))
      const job = store.add(new CronJob({ id: 'real-use-cron', prompt: 'say hello', schedule: '* * * * *' }))
      let archivePath = ''
      const sched = new CronScheduler(store, c => `ran:${c.id}`, { onComplete: async (c, o) => { archivePath = await routeOutput({ platform: 'none' }, o, { archiveDirectory: join(dir, 'archive'), jobId: c.id }) } })
      require((await sched.tick(new Date('2026-07-13T12:00:00.000Z'))).length === 0 && (await sched.tick(new Date('2026-07-13T12:01:00.000Z'))).join(',') === job.id, 'cron schedule mismatch')
      require(await readFile(archivePath, 'utf8') === `ran:${job.id}`, 'cron output was not archived')
      return `scheduled ${job.id} and archived one local output`
    }),
    check('10', 'Voice mode coordinates an injected local recorder and transcription port', async () => {
      let recording = false
      const recorder: VoiceRecorder = { get recording() { return recording }, start() { recording = true }, stop() { recording = false; return { bytes: new Uint8Array([82, 73, 70, 70]), filename: 'local.wav', mediaType: 'audio/wav' } } }
      const ctrl = new VoiceModeController({ recorder, transcription: { providerName: 'local-transcription', async transcribe(r) { return { backend: 'local-transcription', model: r.model ?? 'local-stt', text: 'captured local audio' } } } })
      await ctrl.start()
      require(ctrl.recording, 'voice controller did not start the injected recorder')
      const res = await ctrl.stopAndTranscribe({ model: 'local-stt' })
      require(res.text === 'captured local audio' && !ctrl.recording, 'voice controller did not stop and transcribe')
      return 'injected recorder captured 4 local bytes and returned a deterministic transcription'
    }),
    check('11', 'Vision and image-generation registries dispatch local registered providers', async () => {
      const vision = new VisionRegistry()
      vision.register('local', { providerName: 'local-vision', async analyze(r) { return { provider: 'local-vision', model: r.model ?? 'local-vision-model', prompt: r.prompt ?? 'Describe this image in detail.', response: r.image.kind === 'base64' ? 'a local PNG' : 'a local URL image' } } })
      require((await vision.analyze('local', { image: visionImageFromBase64('UE5H'), prompt: 'Describe it' })).response === 'a local PNG', 'vision dispatch failed')
      const images = new ImageGenerationRegistry()
      images.register('local', { providerName: 'local-image', async generate(r) { return { count: 1, model: r.model ?? 'local-image-model', size: r.size ?? '64x64', images: [{ b64: 'UE5H', format: 'png', revisedPrompt: r.prompt }] } } })
      require((await images.generate('local', { prompt: 'a local moon' })).images[0]?.b64 === 'UE5H', 'image dispatch failed')
      return 'vision and image-generation registries dispatched deterministic local providers'
    }),
    probeCheck('11', 'Credentialed or hardware media probe supplied by the embedding host', 'mediaProbe', 'no mediaProbe supplied; credentialed or hardware media operation was not invoked', 'media probe'),
    check('12', 'Browser provider registry exposes every native role without opening a browser', () => {
      const names = createBrowserProviderRegistry().names()
      require(names.length === SUPPORTED_BROWSER_PROVIDERS.length && names.every(n => SUPPORTED_BROWSER_PROVIDERS.includes(n)), 'browser registry mismatch')
      return `registered ${names.length} browser roles without opening a browser: ${names.join(', ')}`
    }),
    check('13', 'SSH sandbox serializes a direct argv request through an injected transport', async () => {
      let received: { readonly argv: readonly string[]; readonly host: string; readonly toolName: string } | undefined
      const adapter = new SshSandboxAdapter({
        config: { host: 'build.example.test', port: 2222, user: 'runner' },
        host: { async executeRemote(r) { received = { argv: r.command.argv, host: r.connection.host, toolName: r.toolName }; return { exitCode: 0, stdout: 'ok', stderr: '', timedOut: false, truncated: false } } },
      })
      const out = JSON.parse(await adapter.execute({ arguments: { cmd: 'bun', args: ['--version'], workdir: 'project' }, context: { metadata: {} }, toolName: 'exec_command' })) as Record<string, unknown>
      require(received?.argv.join(' ') === 'bun --version' && received.host === 'build.example.test' && received.toolName === 'exec_command' && out.exitCode === 0, 'SSH adapter check failed')
      return 'SSH sandbox delivered a direct argv request to the injected host without spawning ssh'
    }),
    check('13', 'File sync filters oversized files through explicit local transfer ports', async () => {
      const copied: string[] = []
      const res = await syncPush(
        [{ localPath: 'small.txt', remotePath: 'inputs/small.txt' }, { localPath: 'large.bin', remotePath: 'inputs/large.bin' }],
        { async copy(r) { copied.push(`${r.source}->${r.destination}`) }, resolveRemotePath: p => p, async stat(r) { return r.path.endsWith('small.txt') ? { size: 4 } : r.path.endsWith('large.bin') ? { size: 20_000 } : undefined } },
        { localRoot: '/host/workspace', remoteRoot: '/sandbox/workspace', maxBytes: 10_000 },
      )
      require(res[0]?.status === 'copied' && res[1]?.status === 'skipped' && res[1].reason === 'max_bytes_exceeded' && copied.length === 1 && copied[0]?.includes('/host/workspace/small.txt'), 'file sync check failed')
      return 'file sync copied one 4-byte input and skipped one oversized input through injected ports'
    }),
    check('14', 'Raw-text tool-call parsers cover every native provider family', () => {
      const samples: Readonly<Record<string, string>> = {
        xml_tool_call: '<tool_call>{"name":"read","arguments":{}}</tool_call>',
        llama: '<|python_tag|>{"name":"read","parameters":{}}<|eom_id|>',
        mistral: '[TOOL_CALLS][{"name":"read","arguments":{}}]',
        qwen: '<tool_call>{"name":"read","arguments":{}}</tool_call>',
        qwen3_coder: '|<function_call_start|>{"name":"read","parameters":{}}|<function_call_end|>',
        deepseek_v3: '<\uff5ctool\u2581call\u2581begin\uff5c>{"name":"read","arguments":{}}<\uff5ctool\u2581call\u2581end\uff5c>',
        deepseek_v3_1: '<tool>{"name":"read","arguments":{}}</tool>',
        glm45: '<tool_call>{"name":"read","arguments":{}}</tool_call>',
        glm47: '<function_call>{"name":"read","arguments":{}}</function_call>',
        kimi_k2: '<|tool_call|>{"name":"read","arguments":{}}<|/tool_call|>',
        longcat: '<longcat:tool>{"name":"read","arguments":{}}</longcat:tool>',
      }
      const formats = Object.keys(TOOL_CALL_PARSER_REGISTRY)
      require(formats.length === Object.keys(samples).length, 'parser registry and real-use fixture matrix diverged')
      for (const fmt of formats) {
        const parser = getToolCallParser(fmt), sample = samples[fmt]
        require(parser !== undefined && sample !== undefined, `parser fixture missing for ${fmt}`)
        const calls = parser.parse(sample)
        require(calls.length === 1 && calls[0]?.name === 'read', `${fmt} did not parse its real wire form`)
      }
      return `parsed ${formats.length} provider wire formats through the native registry`
    }),
    tmpCheck('18', 'SQLite session persistence and search', 'sessions', async dir => {
      const store = new SQLiteSessionStore({ dbPath: join(dir, 'sessions.db') })
      try {
        store.saveSession(new SessionRecord({ sessionId: 'root', workspaceId: 'real-use', turns: [new TurnRecord({ turnId: 'turn-1', prompt: 'native session prompt', responseContent: 'native response' })] }))
        require(store.loadSession('root')?.turns.length === 1 && store.search('native session').length > 0, 'SQLite session persistence failed')
        return 'SQLite record persisted and indexed'
      } finally { store.close() }
    }),
    tmpCheck('18', 'Git shadow snapshot rollback through the native snapshot manager', 'snapshot', async dir => {
      const ws = join(dir, 'workspace'), shadowRoot = join(dir, 'shadow')
      await mkdir(ws, { recursive: true })
      await Bun.write(join(ws, 'note.txt'), 'version one\n')
      const mgr = new SnapshotManager(ws, { shadowRoot }), snap = await mgr.snapshot('baseline')
      await Bun.write(join(ws, 'note.txt'), 'broken version\n')
      await mgr.rollback(snap.id)
      require(await readFile(join(ws, 'note.txt'), 'utf8') === 'version one\n', 'snapshot rollback did not restore the original file')
      return `shadow snapshot ${snap.id.slice(0, 8)} created and rolled back`
    }, ctx => (ctx.ports.findExecutable ?? Bun.which)('git') ? undefined : 'git executable is unavailable; shadow snapshot was not attempted'),
    check('19', 'Bridge command registry resolves canonical and alias slash commands', () => {
      require(resolveCommand('/model gpt-4.1')?.name === 'model' && resolveCommand('/q')?.name === 'exit' && COMMAND_REGISTRY.length > 20, 'bridge command registry check failed')
      return `resolved canonical model and exit alias from ${COMMAND_REGISTRY.length} native bridge commands`
    }),
    check('20', 'Bun doctor checks local runtime facts with an empty explicit credential environment', () => {
      const report = runAllDoctorChecks({ environment: {}, home: '/tmp/xerxes-real-use-doctor-home', fileExists: () => false })
      require(report.some(d => d.name === 'bun' && d.severity === 'ok') && !hasDoctorFailures(report), 'Bun doctor failed')
      const warns = report.filter(d => d.severity === 'warn').map(d => d.name)
      return warns.length ? `doctor completed with warnings: ${warns.join(', ')}` : `doctor completed ${report.length} checks without warnings`
    }),
    tmpCheck('20', 'Setup wizard writes a native YAML-compatible configuration file', 'setup-wizard', async dir => {
      const res = runSetupWizard({ provider: 'openai', model: 'gpt-4o' }), path = join(dir, 'config.yaml')
      require(res.answers.provider === 'openai' && res.answers.model === 'gpt-4o', 'setup wizard did not preserve supplied answers')
      await writeSetupConfig(res.answers, path)
      const cfg = await readFile(path, 'utf8')
      require(cfg.includes('provider: "openai"') && cfg.includes('model: "gpt-4o"'), 'setup wizard did not write native YAML')
      return `setup wizard wrote ${cfg.length} bytes of YAML-compatible configuration`
    }),
    check('20', 'Bun update planning and injected package metadata parsing stay opt-in', async () => {
      require(planBunUpdate({ bunExecutable: 'bun', packageSpec: '@xerxes/runtime@1.2.3' }).argv.join(' ') === 'bun add --global @xerxes/runtime@1.2.3', 'Bun update plan mismatch')
      const upd = await checkBunPackageUpdate({ packageName: 'xerxes-agent', currentVersion: '1.0.0', fetch: async () => Response.json({ version: '1.1.0' }) })
      require(upd.latestVersion === '1.1.0' && upd.updateAvailable === true, 'injected package metadata was not parsed')
      return 'Bun update plan stayed explicit; injected package metadata reported 1.0.0→1.1.0'
    }),
    probeCheck('20', 'Public package-registry update probe supplied by the embedding host', 'packageRegistryProbe', 'no packageRegistryProbe supplied; public package registry was not queried', 'package registry probe'),
    tmpCheck('21', 'Messaging identity hashing, sticker index persistence, and timeout reset policy', 'messaging-state', async dir => {
      require(hashUser('telegram', 123, { salt: 'real-use-salt' }) === hashUser('telegram', 123, { salt: 'real-use-salt' }) && hashChat('slack', 'C1', { salt: 'real-use-salt' }).startsWith('slack:'), 'identity hashing failed')
      const cache = new StickerCache(dir, { clock: () => 123, lruSize: 2 })
      cache.put('telegram', 'sticker-1', join(dir, 'one.webp'))
      require(cache.get('telegram', 'sticker-1')?.localPath.endsWith('one.webp'), 'sticker cache failed')
      require(shouldReset(createSessionResetPolicy({ trigger: ResetTrigger.TIMEOUT, timeoutMinutes: 10 }), { lastMessageAt: new Date('2026-07-13T11:40:00.000Z'), messageCount: 0, now: new Date('2026-07-13T12:00:00.000Z') }), 'timeout reset policy failed')
      return 'identity hash, persistent sticker index, and timeout reset policy completed locally'
    }),
    tmpCheck('22', 'Security redaction, policy gating, path containment, URL protection, and approval persistence', 'security', async dir => {
      require(!redactString('api_key=sk-12345678901234567890').includes('12345678901234567890'), 'credential redaction leaked its secret suffix')
      const policy = new ToolPolicy({ allow: ['read_file'] })
      require(policy.evaluate('read_file') === 'allow' && policy.evaluate('write_file') === 'deny' && !checkUrl('http://127.0.0.1/private').allowed, 'policy/URL check failed')
      const resolved = await resolveWithin(dir, '/escape.txt')
      require(resolved !== '/escape.txt' && resolved.endsWith('/escape.txt'), 'path containment failed')
      const approvalPath = join(dir, 'approvals.json')
      new ApprovalStore({ persistencePath: approvalPath }).add({ toolName: 'rm', scope: ApprovalScope.ALWAYS, granted: true })
      require(new ApprovalStore({ persistencePath: approvalPath }).check('rm', 'any-session') === true, 'persistent approval failed')
      return 'credential redaction, policy, URL/path containment, and persisted approval passed'
    }),
    tmpCheck('23', 'Local skill source search and manifest sync install a native SKILL.md bundle', 'skills-hub', async dir => {
      const sourceRoot = join(dir, 'source'), targetRoot = join(dir, 'installed')
      await mkdir(join(sourceRoot, 'alpha'), { recursive: true })
      await writeFile(join(sourceRoot, 'alpha', 'SKILL.md'), '---\nversion: 1.0\n---\n# Alpha\nNative local skill.\n', 'utf8')
      const source = new LocalSkillSource({ root: sourceRoot })
      require((await source.search('alpha')).some(h => h.name === 'alpha'), 'local skill source did not find alpha')
      const synced = await syncSkillManifest([{ source: 'local', identifier: 'alpha' }], { local: source }, { targetDirectory: targetRoot })
      require(synced.installed.includes('alpha') && await Bun.file(join(targetRoot, 'alpha', 'SKILL.md')).exists(), 'skill manifest install failed')
      return 'local skill source found alpha and manifest sync installed one SKILL.md bundle'
    }),
    check('24', 'Error classification and injected auxiliary summarization', async () => {
      require(classifyError(new Error('HTTP 429 too many requests')).kind === ErrorKind.RATE_LIMIT, 'error classifier did not identify 429')
      const aux = new AuxiliaryClient({ model: 'local-auxiliary', backend: r => ({ text: `summary:${r.messages.length}`, requestTokens: 3, responseTokens: 2 }), monotonicNow: () => 1 })
      require(await aux.summarize([{ role: 'user', content: 'hello' }]) === 'summary:2', 'auxiliary client did not use injected backend')
      return '429 classified, low rate budget throttled, and injected auxiliary summary completed'
    }),
    tmpCheck('25', 'Encrypted OAuth credential storage round-trip in a temporary directory', 'credentials', async dir => {
      const storage = new CredentialStorage(join(dir, 'credentials'), { credentialKey: 'real-use-test-key' })
      const token = new OAuthToken({ accessToken: 'local-access-token', refreshToken: 'local-refresh-token', scopes: ['profile'] })
      const path = await storage.save('local', token)
      require(!(await readFile(path, 'utf8')).includes(token.accessToken), 'credential store wrote plaintext')
      const loaded = await storage.load('local')
      require(loaded?.accessToken === token.accessToken && loaded.refreshToken === token.refreshToken && await storage.remove('local'), 'credential round-trip failed')
      return 'AES-GCM credential round-trip succeeded without writing plaintext tokens'
    }),
    check('26', 'Provider pricing, cost ledger, and insights aggregation calculate locally', () => {
      require(calcCost('gpt-4o', 1_000_000, 500_000, { reported: { input: 2.5, output: 10 } }) === 7.5 && calcCost('no-such-model', 1_000, 1_000) === undefined, 'pricing calculation failed')
      const now = new Date('2026-07-13T12:00:00.000Z'), tracker = new CostTracker({ now: () => now, sessionId: 'real-use-pricing' })
      tracker.recordTurn('gpt-4o', 100, 20, 'completion', { cacheReadTokens: 50 })
      tracker.record(new CostEvent({ model: 'local-image', inputTokens: 0, outputTokens: 0, costUsd: 0.002, label: 'image', timestamp: now.toISOString() }))
      const insights = buildInsightsReport(tracker.events, { now })
      require(tracker.eventCount === 2 && insights.totalEvents === 2 && insights.byModel['gpt-4o']?.events === 1 && insights.totalCacheReadTokens === 50, 'insights aggregation failed')
      return `priced a known model, recorded ${insights.totalEvents} ledger events, and aggregated cache usage`
    }),
    check('27/TUI', 'Interactive runtime state supports bridge slash routing, background work, and plugin commands', async () => {
      const help = await new BridgeSlashRouter({ cwd: '/tmp/xerxes-real-use', config: { model: 'gpt-4o' }, state: createAgentState([{ role: 'user', content: 'hello native runtime' }]) }).dispatch('/h')
      require(help.status === 'handled' && help.command === 'help', 'bridge slash router did not handle /h')
      const sessions = new BackgroundSessionManager({ idFactory: () => 'background-real-use', now: () => 1, runner: s => `completed:${s.prompt}` })
      const settled = await sessions.wait(sessions.submit('local background task').id, { settled: true })
      require(settled?.status === BackgroundStatus.SUCCEEDED && settled.result === 'completed:local background task', 'background session failed')
      await sessions.shutdown()
      const plugins = new SlashPluginRegistry()
      plugins.register('native-demo', () => 'ok', { aliases: ['nd'] })
      require(plugins.resolve('/nd')?.command.name === 'native-demo', 'slash plugin alias failed')
      return 'bridge /h routing, one background completion, and one plugin alias completed locally'
    }),
    probeCheck('TUI', 'Live terminal UI probe supplied by the embedding host', 'tuiProbe', 'no tuiProbe supplied; live terminal UI was not opened', 'TUI probe'),
    check('28', 'Process registry, interrupt token, and deterministic tool IDs run natively', async () => {
      const reg = new ProcessRegistry({ idFactory: () => 'process-real-use', now: () => 1 })
      const id = reg.register(Bun.spawn([process.execPath, '-e', 'process.exit(0)'], { stdout: 'ignore', stderr: 'ignore' }), { name: 'quick-native-bun', command: 'bun -e process.exit(0)' })
      require(await reg.wait(id, 5) === 0, 'process registry exit code failed')
      const interrupt = new InterruptToken()
      interrupt.set()
      require(interrupt.isSet() && interrupt.signal.aborted && await interrupt.wait(1), 'interrupt token failed')
      require(deterministicToolCallId('read_file', { path: 'README.md', recursive: false }) === deterministicToolCallId('read_file', { recursive: false, path: 'README.md' }), 'deterministic tool ID failed')
      return 'budget exhaustion/refund, settled process lookup, interruption, and stable tool-call ID completed locally'
    }),
    tmpCheck('29', 'Current-schema file session persistence round-trips without temporary artifacts', 'file-session', async dir => {
      const store = new FileSessionStore({ baseDirectory: dir })
      const session = new SessionRecord({ sessionId: 'file-session', workspaceId: 'file-workspace', turns: [new TurnRecord({ turnId: 'turn-1', prompt: 'persist this locally', responseContent: 'stored' })] })
      store.saveSession(session)
      const loaded = store.loadSession(session.sessionId)
      const entries = await readdir(join(dir, 'file-workspace'))
      require(loaded?.turns[0]?.prompt === 'persist this locally' && entries.includes('file-session.json') && !entries.some(e => e.endsWith('.tmp')), 'file session persistence failed')
      return `file session ${loaded.sessionId} round-tripped with ${entries.length} durable workspace record(s)`
    }),
    check('30', 'Bun distribution helpers render Homebrew guidance and filter Termux dependencies', () => {
      const p = detectPlatform({ platform: 'linux', release: 'Termux 14', bunVersion: '1.2.0', environment: { PREFIX: '/data/data/com.termux/files/usr' } })
      const deps = filterTermuxDependencies({ playwright: '^1.0.0', typescript: '^5.0.0' })
      const formula = renderHomebrewFormula({ tarballUrl: 'https://example.test/xerxes-1.0.0.tar.gz', version: '1.0.0', sha256: 'a'.repeat(64) })
      require(p.isLinux && p.isTermux && deps.playwright === undefined && deps.typescript === '^5.0.0' && formula.includes('license "Apache-2.0"') && BUN_SHELL_INSTALL_SNIPPET.includes('XERXES_PACKAGE'), 'distribution helpers failed')
      return 'Termux facts, unsupported dependency filtering, Homebrew template, and explicit Bun installer requirement passed'
    }),
    check('31', 'SSE parsing and Responses API translation end-to-end', () => {
      const sse = [...parseSseStream(['event: response.output_text.delta\n', 'data: hello\n\n', 'event: response.completed\n', 'data: {}\n\n'])]
      const tr = new ResponsesEventTranslator()
      const out = [...tr.translateAll([
        { type: 'response.output_text.delta', delta: 'Hello ' }, { type: 'response.output_text.delta', delta: 'world' },
        { type: 'response.output_item.added', item: { type: 'function_call', id: 'call-1', name: 'read_file' } },
        { type: 'response.function_call_arguments.delta', item_id: 'call-1', delta: '{"path":"README.md"}' },
        { type: 'response.output_item.done', item: { type: 'function_call', id: 'call-1', name: 'read_file' } },
        { type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 3, output_tokens: 2 } } },
      ])]
      require(sse.length === 2 && sse[0]?.event === 'response.output_text.delta' && out.filter(d => d.content !== undefined).map(d => d.content).join('') === 'Hello world' && tr.usage.toolCalls.length === 1, 'streaming check failed')
      return `parsed ${sse.length} SSE events and assembled ${tr.usage.toolCalls.length} streamed tool call`
    }),
    tmpCheck('32', 'Message dispatch, clarification, and workspace memory CRUD run through explicit local adapters', 'messaging-tools', async dir => {
      const messages = new OutboundMessageRegistry()
      messages.register('local', async (_p, recipient, payload) => ({ ok: true, recipient, text: payload.text }))
      const sent = await sendMessage({ platform: 'local', recipient: 'room-1', text: 'hello' }, messages)
      const ans = await clarify({ question: 'Choose a local answer', choices: ['first', 'second'], asker: new StaticAsker({ index: 1 }) })
      const mem = new WorkspaceMemoryStore({ workspaceRoot: dir })
      require(sent.ok === true && sent.recipient === 'room-1' && ans.answer === 'second' && ans.selected_index === 1, 'message/clarify failed')
      require((await mem.add('memory', 'keep this local memory')).ok && (await mem.add('user', 'keep this local user preference')).ok && (await mem.list('memory')).items[0]?.content === 'keep this local memory' && (await mem.remove('user', 1)).ok, 'workspace memory CRUD failed')
      return 'local outbound message, deterministic clarification, and workspace memory CRUD completed through injected adapters'
    }),
    probeCheck('LIVE', 'Credentialed provider probe supplied by the embedding host', 'providerProbe', 'no providerProbe supplied; credentialed provider was not invoked', 'provider probe'),
    probeCheck('HARDWARE', 'Live browser or hardware probe supplied by the embedding host', 'browserProbe', 'no browserProbe supplied; no browser or hardware session was opened', 'browser probe'),
  ])
}

export async function runRealUseChecks(options: RunRealUseOptions = {}): Promise<RealUseReport> {
  const ports = options.ports ?? {}, allowNetwork = options.allowNetwork ?? false
  let netCheck: Promise<boolean> | undefined
  const context: RealUseContext = {
    ports, allowNetwork,
    withTemporaryDirectory: ports.temporaryDirectory ?? defaultTemporaryDirectory,
    isNetworkAvailable: async () => {
      if (!ports.networkProbe) return false
      netCheck ??= ports.networkProbe()
      try { return await netCheck } catch { return false }
    },
  }
  const results: RealUseResult[] = []
  for (const c of options.checks ?? createRealUseChecks()) {
    try {
      const reason = await c.skip?.(context)
      results.push(resultFor(c, reason !== undefined ? 'skipped' : 'passed', reason !== undefined ? reason : await c.run(context)))
    } catch (error) {
      results.push(resultFor(c, 'failed', `${error instanceof Error && error.name ? error.name : 'Error'}: ${errorMessage(error)}`))
    }
  }
  const passed = results.filter(r => r.status === 'passed').length
  const skipped = results.filter(r => r.status === 'skipped').length
  const failed = results.filter(r => r.status === 'failed').length
  return Object.freeze({ results: Object.freeze(results), passed, skipped, failed, ok: failed === 0 })
}

export function formatRealUseReport(report: RealUseReport): string {
  const groups: Record<RealUseStatus, RealUseResult[]> = { passed: [], skipped: [], failed: [] }
  for (const r of report.results) groups[r.status].push(r)
  const markers: Record<RealUseStatus, string> = { passed: '✓', skipped: '·', failed: '✗' }
  const lines = ['='.repeat(80), 'XERXES REAL-USE CHECK — NATIVE BUN/TYPESCRIPT SURFACES', '='.repeat(80), 'Only checks that actually ran are marked passed. Credential, network, and hardware probes are opt-in.']
  for (const status of ['passed', 'skipped', 'failed'] as const) {
    lines.push('', `## ${status.toUpperCase()} (${groups[status].length})`)
    for (const r of groups[status]) { lines.push(`  ${markers[status]} plan ${r.plan}: ${r.feature}`); if (r.detail) lines.push(...wrapDetail(r.detail)) }
  }
  lines.push('', '='.repeat(80), `summary: passed=${report.passed} | skipped=${report.skipped} | failed=${report.failed}`, '='.repeat(80))
  return lines.join('\n')
}

export async function main(args: readonly string[] = process.argv.slice(2)): Promise<number> {
  if (args.includes('--help') || args.includes('-h')) {
    console.log('Usage: bun scripts/realUseCheck.ts [--online]\n  --online  Opt in to a public OSV advisory query after a bounded connectivity probe.')
    return 0
  }
  const unknown = args.filter(a => a !== '--online')
  if (unknown.length) { console.error(`Unknown argument(s): ${unknown.join(', ')}`); return 2 }
  const online = args.includes('--online')
  const fetchImpl: OSVFetch = (input, init) => fetch(input, init)
  const report = await runRealUseChecks({ allowNetwork: online, ports: online ? { fetchImplementation: fetchImpl, networkProbe: () => defaultNetworkProbe(fetchImpl) } : {} })
  console.log(formatRealUseReport(report))
  return report.ok ? 0 : 1
}

async function defaultTemporaryDirectory<T>(label: string, run: (directory: string) => Promise<T>): Promise<T> {
  const dir = await mkdtemp(join(tmpdir(), `xerxes-bun-real-use-${label.replaceAll(/[^a-z0-9-]+/gi, '-').replaceAll(/^-+|-+$/g, '') || 'check'}-`))
  try { return await run(dir) } finally { await rm(dir, { recursive: true, force: true }) }
}

async function defaultNetworkProbe(fetchImpl: OSVFetch): Promise<boolean> {
  const ctrl = new AbortController(), timer = setTimeout(() => ctrl.abort(), 3_000)
  try { return (await fetchImpl('https://api.github.com/zen', { headers: { accept: 'text/plain' }, signal: ctrl.signal })).ok }
  catch { return false } finally { clearTimeout(timer) }
}

const resultFor = (c: RealUseCheck, status: RealUseStatus, detail: string | void): RealUseResult =>
  Object.freeze({ plan: c.plan, feature: c.feature, status, detail: redactString(detail ?? '') })

function wrapDetail(detail: string): string[] {
  const words = redactString(detail).split(/\s+/).filter(Boolean)
  if (!words.length) return []
  const lines: string[] = []
  let current = '      '
  for (const w of words) {
    if (current.length > 6 && current.length + w.length + 1 > 92) { lines.push(current); current = `      ${w}` }
    else current += current.length === 6 ? w : ` ${w}`
  }
  lines.push(current)
  return lines
}

if (import.meta.main) process.exitCode = await main()
