// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { XERXES_VERSION } from './core/version.js'

import type { ProfileStore } from './bridge/profiles.js'
import type { DaemonRuntimeHost, ProfileClientBuilders } from './cli/daemon.js'
import type { DaemonConfig } from './daemon/config.js'
import type { DaemonInteractionBoard } from './daemon/interactions.js'
import type { InMemoryDaemonRuntime } from './daemon/runtime.js'
import type { BrowserManager } from './operators/browser.js'
import type { OutputFormat } from './runtime/commandOptions.js'

const HELP_GROUPS: readonly { readonly title: string; readonly commands: readonly (readonly [string, string])[] }[] = [
  {
    title: 'Ask',
    commands: [
      ['xerxes', 'open the interactive terminal interface'],
      ['xerxes [prompt]', 'run one turn and exit'],
      ['xerxes immortals [<task>|status|channels|kill <name|all>|stop]', 'coordinate a parallel multi-agent Immortals force (alias: swarm)'],
      ['xerxes --agent <name|path> [prompt]', 'run one turn as a named or file-defined agent'],
      ['xerxes --resume <session_id> [prompt]', 'continue an earlier session'],
      ['xerxes headless [--prompt-file <f>] [--cwd <dir>] [--max-rounds <n>] [--approvals deny|accept-all]', 'run one unattended turn and stream JSONL events (see headless --help)'],
      ['xerxes superagent [message]', 'open the TUI in a full-screen chat with XERXES, the Hub superagent (alias: --superagent)'],
    ],
  },
  {
    title: 'Serve',
    commands: [
      ['xerxes daemon', 'run the local project daemon'],
      ['xerxes acp', 'speak the Agent Client Protocol over stdio'],
      ['xerxes telegram --token <token>', 'run the Telegram channel gateway'],
      ['xerxes discord --token <token> --application-id <id>', 'run the Discord channel gateway'],
      ['xerxes slack --token <token> [--signing-secret <secret>]', 'run the Slack channel gateway'],
      ['xerxes whatsapp --access-token <token> --phone-number-id <id>', 'run the WhatsApp channel gateway'],
      ['xerxes email --smtp-user <u> --smtp-password <p> [--smtp-host <h>] [--smtp-port <p>]', 'run the email channel gateway'],
      ['xerxes signal --rest-url <url> --sender-number <number>', 'run the Signal channel gateway'],
    ],
  },
  {
    title: 'Maintain',
    commands: [
      ['xerxes auth login codex', 'sign in to ChatGPT and use its Codex plan'],
      ['xerxes auth login copilot', 'sign in to GitHub and use Copilot models'],
      ['xerxes auth login anthropic|kimi|openrouter|xai|radius', 'authorize subscription or gateway OAuth sessions'],
      ['xerxes local setup|start|stop|status|doctor [--engine llama-server|lmstudio]', 'run local-model on this machine with llama.cpp or LM Studio'],
      ['xerxes local-model [model]', "show a model's settings card and what overrides it"],
      ['xerxes doctor', 'check the host, providers, and configuration'],
      ['xerxes usage [claude|codex|kimi|zai] [--json]', 'show subscription 5-hour/weekly quota windows'],
      ['xerxes update [--check] [--git] [--dry-run] [--apply]', 'report or apply an update'],
      ['xerxes install --cloud-code [--force] [--dry-run]', 'install a companion integration'],
      ['xerxes export [session]', 'write a session transcript to disk'],
      ['xerxes skill <skill> [arguments]', 'run a bundled skill'],
      ['xerxes plugins secret set|unset|list <plugin> [NAME]', 'store a plugin secret (read without echo) or list names only'],
      ['xerxes setup [--provider <p>] [--model <m>] [--api-key <k>] [--permission-mode <mode>]', 'create an initial provider configuration'],
      ['xerxes workspace create|exec|read|write|destroy --id <id>', 'manage a local sandbox workspace'],
      ['xerxes schedule create|fire|list --project-dir <path> [--socket <path>]', "manage jobs in the running project's /schedules daemon"],
      ["xerxes schedule create --schedule 'interval:600' --objective <prompt>", 'create an enabled job; --timezone <IANA> and --paused true are optional'],
      ['xerxes schedule inspect|disable|enable|remove|fire|cancel --id <job-id>', 'inspect, pause, resume, remove, run, or cancel a schedule'],
      ['xerxes memory record|review|classify|correct|expire|list', 'manage governed memory records'],
      ['xerxes capability register|unregister|list|diff --id <id>', 'manage capability manifests'],
      ['xerxes telemetry record|list|benchmark|inject', 'record events, benchmark, or inject failures'],
      ['xerxes status [--directory <dir>]', 'show subsystem health snapshot'],
      ['xerxes hub [run|start|stop|restart|status|workspaces]', 'manage the independent workspace Hub'],
      ['xerxes rc [--relay <https://...>] [--no-confirm]', 'remote control this machine from your phone via E2EE Cloudflare relay'],
      ['xerxes channels list', 'show supported channel gateways'],
      ['xerxes sandbox status', 'report local sandbox availability'],
    ],
  },
]

const NON_ONESHOT_COMMANDS = new Set([
  'skill', 'local-model', 'bonsai', 'auth', 'doctor', 'usage', 'plugins', 'install', 'update',
  'export', 'local', 'setup', 'workspace', 'schedule', 'memory', 'capability', 'telemetry',
  'status', 'channels', 'sandbox', 'daemon', 'telegram', 'discord', 'slack', 'whatsapp', 'email',
  'signal', 'acp', '-r', '--resume', 'superagent', '--superagent',
])

function parseGlobalCliFlags(argv: readonly string[]): {
  readonly agent: string | undefined; readonly format: OutputFormat; readonly noSave: boolean; readonly rest: string[]
} {
  let agent: string | undefined, format: OutputFormat = 'text', noSave = false
  const rest: string[] = []
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    if (arg === undefined) continue
    if (arg === '--') { rest.push(...argv.slice(i)); break }
    if (arg === '--no-save') { noSave = true; continue }
    if (arg === '--agent' || arg.startsWith('--agent=')) {
      const val = arg === '--agent' ? argv[++i] : arg.slice('--agent='.length)
      if (!val || (arg === '--agent' && val.startsWith('-'))) throw new Error('The --agent option requires an agent name or file path')
      agent = val; continue
    }
    if (arg === '--output-format' || arg.startsWith('--output-format=')) {
      const val = arg === '--output-format' ? argv[++i] : arg.slice('--output-format='.length)
      if (val === undefined) throw new Error('The --output-format option requires a value (text, json, or stream-json)')
      if (val !== 'text' && val !== 'json' && val !== 'stream-json') throw new Error(`Unknown --output-format '${val}' (expected text, json, or stream-json)`)
      format = val; continue
    }
    rest.push(arg)
  }
  return { agent, format, noSave, rest }
}

const { agent: cliAgentReference, format: cliOutputFormat, noSave: cliNoSave, rest: cliArguments } = parseGlobalCliFlags(Bun.argv.slice(2))
const [argument, ...argumentsAfterCommand] = cliArguments

if (cliAgentReference !== undefined && argument !== undefined && NON_ONESHOT_COMMANDS.has(argument)) {
  throw new Error(`The --agent option is only supported for one-shot prompts, not '${argument}'`)
}

if (argument === '--version' || argument === '-v' || argument === '-V') {
  console.log(XERXES_VERSION)
} else if (argument === '--help' || argument === '-h') {
  const { CliWriter } = await import('./runtime/cliStyle.js')
  const w = new CliWriter()
  w.heading(`Xerxes ${XERXES_VERSION}`)
  w.hint('Bun-native coding agent and multi-agent runtime.')
  const widest = Math.max(...HELP_GROUPS.flatMap(g => g.commands.map(([inv]) => inv.length)))
  for (const g of HELP_GROUPS) {
    w.line(); w.line(w.style.bold(g.title))
    for (const [inv, desc] of g.commands) w.line(`  ${w.command(inv.padEnd(widest))}  ${w.style.dim(desc)}`)
  }
  w.line(); w.line(w.style.bold('Also'))
  for (const [inv, desc] of [['--help', 'show this message'], ['-v, --version', 'print the version and exit'], ['--', 'send everything after this marker verbatim as the prompt']] as const) {
    w.line(`  ${w.command(inv.padEnd(widest))}  ${w.style.dim(desc)}`)
  }
  w.line(); w.hint('Browser tools attach only to an explicitly supplied Chromium CDP endpoint; use /browser in the TUI\nor the daemon browser command to connect.')
} else {
  const { fileURLToPath } = await import('node:url')
  const ENTRY_DIR = import.meta.dir, ENTRY_FILE = fileURLToPath(import.meta.url)

  const launchTui = async (resumeSessionId = '', launch: { readonly superagent?: boolean; readonly query?: string } = {}) =>
    (await import('./cli/ui.js')).runTui(ENTRY_DIR, ENTRY_FILE, resumeSessionId, launch)

  const runOneShot = async (prompt: string, extra: { readonly activateImmortals?: boolean } = {}) =>
    (await import('./cli/headless.js')).runOneShotOrUsageError(prompt, cliAgentReference, { outputFormat: cliOutputFormat, noSave: cliNoSave, ...extra })

  const runDaemon = async (config: DaemonConfig, projectDirectory: string | undefined, socketPath: string, pidPath: string | undefined): Promise<void> => {
    const d = await import('./cli/daemon.js')
    const clients = profileClientsFor(d)
    await d.runDaemonProcess(
      config, projectDirectory, socketPath, pidPath, ENTRY_DIR, ENTRY_FILE,
      (cfg, dir, store, interactions, browser, host) => buildDaemonRuntime(d, clients, cfg, dir, store, interactions, browser, host),
      daemon => sessionId => daemon.notifySessionModeChanged(sessionId),
      clients.swarmWorker,
    )
  }

  if (argument === 'superagent' || argument === '--superagent') {
    const message = (await import('./cli/ui.js')).parsePromptArguments(argumentsAfterCommand, 'xerxes superagent')
    await launchTui('', { superagent: true, ...(message ? { query: message } : {}) })
  } else if (argument === 'daemon') {
    const [{ parseValueOptions }, { loadSystemDaemonConfig }, { daemonPaths }, { enableLocalOnly, parseLocalOnlyConfig }] = await Promise.all([
      import('./runtime/commandOptions.js'), import('./daemon/config.js'), import('./daemon/paths.js'), import('./runtime/localOnly.js'),
    ])
    const options = parseValueOptions(argumentsAfterCommand, 'daemon', ['--pid-file', '--project-dir', '--socket'])
    const projectDirectory = options.get('--project-dir')
    const config = loadSystemDaemonConfig({ ...(projectDirectory ? { projectDirectory } : {}) })
    if (parseLocalOnlyConfig(config.runtime, process.env)) enableLocalOnly()
    const socketPath = options.get('--socket') ?? daemonPaths(projectDirectory).socketPath
    const pidPath = options.get('--pid-file') ?? (options.has('--socket') ? undefined : daemonPaths(projectDirectory).pidPath)
    await runDaemon(config, projectDirectory, socketPath, pidPath)
  } else if (argument === 'acp') {
    await (await import('./cli/headless.js')).runAcp(argumentsAfterCommand)
  } else if (argument === 'headless') {
    await (await import('./cli/headless.js')).runHeadless(argumentsAfterCommand, cliAgentReference, { noSave: cliNoSave })
  } else if (argument === '-r' || argument === '--resume') {
    const sessionId = argumentsAfterCommand[0]?.trim()
    if (!sessionId || sessionId.startsWith('-')) throw new Error(sessionId ? `The --resume option requires a session ID, not the flag ${sessionId}` : 'The --resume option requires a session ID')
    const prompt = (await import('./cli/ui.js')).parsePromptArguments(argumentsAfterCommand.slice(1), 'xerxes --resume <session_id>')
    if (prompt) {
      const [{ runResumedOneShot }, d] = await Promise.all([import('./cli/headless.js'), import('./cli/daemon.js')])
      const clients = profileClientsFor(d)
      await runResumedOneShot(sessionId, prompt, async (cfg, dir, store, host) => buildDaemonRuntime(d, clients, cfg, dir, store, undefined, undefined, host))
    } else await launchTui(sessionId)
  } else if (argument === undefined) {
    const prompt = process.stdin.isTTY ? '' : await (await import('./cli/ui.js')).readStandardInput()
    if (prompt) await runOneShot(prompt)
    else if (cliAgentReference !== undefined) throw new Error('The --agent option requires a prompt: xerxes --agent <name|path> <prompt>')
    else if (process.stdin.isTTY) await launchTui()
    else throw new Error('No prompt was provided on standard input')
  } else {
    const { CHANNEL_COMMANDS, parseChannelDaemonLaunch, runAdminCommand } = await import('./cli/admin.js')
    if (CHANNEL_COMMANDS.has(argument)) {
      const { config, projectDirectory, socketPath, pidPath } = await parseChannelDaemonLaunch(argument, argumentsAfterCommand)
      await runDaemon(config, projectDirectory, socketPath, pidPath)
    } else {
      const handled = await runAdminCommand(argument, argumentsAfterCommand, { launchTui: () => launchTui(), runImmortalsTask: task => runOneShot(task, { activateImmortals: true }) })
      if (!handled) {
        const prompt = (await import('./cli/ui.js')).parsePromptArguments([argument, ...argumentsAfterCommand], 'xerxes')
        if (!prompt) throw new Error("No prompt was provided. Put prompt text after '--' when it begins with a dash")
        await runOneShot(prompt)
      }
    }
  }
}

function profileClientsFor(d: typeof import('./cli/daemon.js')): ProfileClientBuilders {
  const { createLlmClient, profileSessionOptions } = d
  return {
    turn: (profile, model, resp) => createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url, ...(resp ? { responses_api: true } : {}) }, profileSessionOptions(profile)),
    fallback: (profile, model, resp) => createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url, ...(resp ? { responses_api: true } : {}) }, profileSessionOptions(profile)),
    route: (profile, model, resp) => createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url, ...(resp ? { responses_api: true } : {}) }, profileSessionOptions(profile)),
    planner: (profile, model, resp) => createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url, ...(resp ? { responses_api: true } : {}) }, profileSessionOptions(profile)),
    compaction: (profile, model, resp) => createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url, ...(resp ? { responses_api: true } : {}) }, profileSessionOptions(profile)),
    swarmWorker: (profile, model) => createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url }, profileSessionOptions(profile)),
  }
}

function buildDaemonRuntime(
  d: typeof import('./cli/daemon.js'),
  profileClients: ProfileClientBuilders,
  config: DaemonConfig,
  projectDirectory: string | undefined,
  profileStore: ProfileStore,
  interactions?: DaemonInteractionBoard,
  browserManager?: BrowserManager,
  host: DaemonRuntimeHost = {},
): InMemoryDaemonRuntime {
  const { InMemoryDaemonRuntime, ToolRegistry, bridgeDurableTaskLifecycle, createNativeSubagentHost, DurableTaskRuntime, errorMessage, join, mergePersistedSubagentSnapshots, registerGoalTools, resolve, resolveSubagentRetryRequest, subagentRetryWirePayload } = d
  let runtime: InstanceType<typeof InMemoryDaemonRuntime> | undefined
  const s = d.prepareDaemonRuntimeState(config, projectDirectory, profileStore, interactions, browserManager, host, {
    profileClients,
    createToolRegistry: deferred => new ToolRegistry({ deferredToolLoading: deferred }),
    createSubagentHost: opts => createNativeSubagentHost(opts),
    createDurableBridge: () => bridgeDurableTaskLifecycle(new DurableTaskRuntime({ directory: join(s.home, 'tasks') })),
    registerGoals: (tools, findSession) => registerGoalTools(tools, {
      sessionId: ctx => String(ctx.sessionId ?? ''), metadata: ctx => ctx.metadata,
      isHumanTurn: ctx => ctx.metadata.goal_turn_human !== false,
      currentRound: ctx => (typeof ctx.metadata.goal_turn_round === 'number' ? ctx.metadata.goal_turn_round : undefined),
      evidenceExecution: (ctx, id) => s.findGoalEvidenceExecution(findSession(ctx.sessionId)?.toolExecutions ?? [], id),
      latestEvidenceExecution: (ctx, name) => s.findLatestGoalEvidenceExecution(findSession(ctx.sessionId)?.toolExecutions ?? [], name),
      goalCreated: (ctx, goal) => host.goalTokenLedger?.initialize(String(ctx.sessionId ?? ''), goal.id, true),
      tokenUsage: (ctx, goal) => host.goalTokenLedger?.inspect(String(ctx.sessionId ?? ''), goal.id) ?? null,
      validateResume: (ctx, goal) => {
        if (goal.maxTotalTokens === undefined) return
        if (!host.goalTokenLedger || !host.goalTokenOwner) throw new Error('Goal token ledger is unavailable')
        host.goalTokenLedger.assertAdmission(String(ctx.sessionId ?? ''), goal.id, host.goalTokenOwner, goal.maxTotalTokens)
      },
    }),
    getRuntime: () => runtime,
  })
  const subagentHostFor = (key: string | undefined) => {
    const ownedSession = key ? runtime?.sessionStatus(key) : undefined
    return { ownedSession, subHost: ownedSession ? s.subagentHosts.get(resolve(ownedSession.cwd)) : undefined }
  }
  const findOwnedTask = (subHost: ReturnType<typeof createNativeSubagentHost>, sid: string, nameOrId: string) =>
    subHost.manager.listTasks().find(t => t.sourceId === sid && (t.id === nameOrId.trim() || t.name === nameOrId.trim()))
  runtime = new InMemoryDaemonRuntime(undefined, {
    lspSettings: s.lspSettings, saveLspSettings: s.saveLspSettings,
    lspHealth: cwd => s.lspManager.health(cwd), releaseLsp: (cwd, name) => s.lspManager.release(cwd, name),
    completeCode: s.completeCode, formatCode: s.formatCode,
    ...(host.buildId ? { buildId: host.buildId } : {}),
    currentProjectDirectory: s.workspaceRoot, runtimeSettings: s.initialSettings, transcriptStore: s.transcriptStore,
    statusInventory: () => ({
      activeSubagents: [...s.subagentHosts.values()].flatMap(h => h.manager.listTasks()).filter(t => t.status === 'pending' || t.status === 'running').length,
      skills: host.skillRegistry?.all().length ?? 0, tools: s.getActiveToolCount(),
    }),
    backgroundCommands: s.processLifecycle,
    shutdown: async () => {
      host.monitors?.close()
      try { await Promise.all([...s.subagentHosts.values()].map(h => h.manager.shutdown())) }
      finally { try { await s.computerUseHost.dispose() } finally { try { await s.lspManager.close() } finally { try { await s.pythonCompletion.close() } finally { await s.auditEmitter?.close() } } } }
    },
    onSessionEvict: sid => { host.monitors?.disposeOwner(sid); for (const h of s.subagentHosts.values()) h.cancelSource(sid); s.memoryToolContext.prune(sid) },
    runningSubagents: sid => [...s.subagentHosts.values()].reduce((n, h) => n + h.manager.listTasks().filter(t => t.sourceId === sid && (t.status === 'running' || t.status === 'pending')).length, 0),
    ...(host.onSessionModeChange ? { onSessionModeChange: host.onSessionModeChange } : {}),
    subagentRetry: async request => {
      const { subHost } = subagentHostFor(request.sessionKey)
      if (!subHost) return { ok: false, error: 'subagent retry requires an active provider connection; configure a profile and try again' }
      try { return { ok: true, agent: subagentRetryWirePayload(await subHost.retry(...Object.values(resolveSubagentRetryRequest(request, key => runtime?.sessionStatus(key))) as [string, Parameters<typeof subHost.retry>[1]])) } }
      catch (error) { return { ok: false, error: errorMessage(error) } }
    },
    subagentSteer: async request => {
      const { ownedSession, subHost } = subagentHostFor(request.sessionKey)
      if (!ownedSession || !subHost) return { ok: false, error: 'subagent steering requires an active provider connection; configure a profile and try again' }
      try { const task = findOwnedTask(subHost, ownedSession.id, request.task); return { ok: true, delivered: task ? subHost.steer(task.id, request.message) : false } }
      catch (error) { return { ok: false, error: errorMessage(error) } }
    },
    subagentInterrupt: async request => {
      const { ownedSession, subHost } = subagentHostFor(request.sessionKey)
      if (!ownedSession || !subHost) return { ok: false, error: 'subagent interrupt requires an active provider connection; configure a profile and try again' }
      try {
        if (request.task) {
          const task = findOwnedTask(subHost, ownedSession.id, request.task)
          if (!task || (task.status !== 'pending' && task.status !== 'running')) return { ok: true, found: false }
          return { ok: true, found: true, interrupted: subHost.manager.cancel(task.id) ? 1 : 0 }
        }
        const interrupted = subHost.interruptSource(ownedSession.id)
        return { ok: true, found: interrupted > 0, interrupted }
      } catch (error) { return { ok: false, error: errorMessage(error) } }
    },
    liveSubagentIds: () => [...s.subagentHosts.values()].flatMap(h => h.manager.listTasks()).filter(t => t.status === 'running' || t.status === 'pending').map(t => t.id),
    refreshSubagents: session => {
      const owned = [...s.subagentHosts.values()].flatMap(h => h.managerPort.listHandles().filter(snap => snap.sourceAgentId === session.id))
      if (owned.length) mergePersistedSubagentSnapshots(session.metadata, owned)
    },
    turnRunnerFactory: s.runnerFactory, hookRunnerForSession: session => s.hooksForWorkspace(session.cwd),
    ...(interactions ? { interactions } : {}),
  })
  return runtime
}
