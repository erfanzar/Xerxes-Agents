// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'

import { ConfigurationError } from '../core/errors.js'
import { errorMessage } from '../core/parse.js'
import type { DaemonConfig } from '../daemon/config.js'
import { daemonPaths, xerxesHome } from '../daemon/paths.js'
import { parseValueOptions } from '../runtime/commandOptions.js'
import type { MemoryCommandOptions } from '../runtime/memoryCommand.js'
import type { TelemetryCommandOptions } from '../runtime/telemetryCommand.js'
import type { SwarmBoardMessage, SwarmStatusSnapshot } from '../swarm/types.js'
import { isFlagLikeToken, isLoopbackHost, mergeChannelConfig, optionalOptions, reportCommandUsageError, stringSetting } from './ui.js'

const IMMORTALS_CLI_HELP = [
  'Xerxes Immortals — parallel multi-agent coordination on a shared message board', '', 'Usage:',
  '  xerxes immortals <task>                                       run a one-shot Immortals coordinator session',
  '  xerxes immortals status [--project-dir <d>] [--socket <p>] [--session <id>]',
  '                                                                show Immortals status from the running daemon',
  '  xerxes immortals channels [--project-dir <d>] [--socket <p>] [--session <id>]',
  '                                                                list Immortals board channels from the daemon',
  '  xerxes immortals kill <name|all> [--project-dir <d>] [--socket <p>] [--session <id>]',
  '                                                                stop a worker, group, or all living workers',
  '  xerxes immortals stop [--project-dir <d>] [--socket <p>] [--session <id>]',
  '                                                                stop all living Immortals workers',
  '  xerxes immortals board                                        open the TUI (or show status if non-interactive)',
  '', 'Legacy alias: `xerxes swarm ...` is accepted identically.',
].join('\n')

const requireAction = <T extends string>(action: string | undefined, command: string, allowed: readonly T[]): T => {
  if (!action || !(allowed as readonly string[]).includes(action)) {
    reportCommandUsageError(new Error(`${command} requires action: ${allowed.join('|')}`), `xerxes ${command} --help`)
  }
  return action as T
}

const finish = (result: { readonly ok: boolean; readonly error?: string; readonly message?: string }, command: string): true => {
  if (!result.ok) reportCommandUsageError(new Error(result.error ?? `${command} command failed`), `xerxes ${command} --help`)
  if (result.message) console.log(result.message)
  return true
}

const runHelpOrUsage = async (
  args: readonly string[],
  helpText: string,
  helpCmd: string,
  ErrorClass: new (...a: never[]) => Error,
  run: () => Promise<unknown>,
): Promise<true> => {
  if (args.includes('--help') || args.includes('-h')) { console.log(helpText); return true }
  try { await run() } catch (error) {
    if (error instanceof ErrorClass) reportCommandUsageError(error, helpCmd)
    throw error
  }
  return true
}

export async function runAdminCommand(
  command: string,
  args: readonly string[],
  callbacks: { readonly launchTui: () => Promise<void>; readonly runImmortalsTask: (task: string) => Promise<void> },
): Promise<boolean> {
  switch (command) {
    case 'hub': process.exitCode = await (await import('../hub/cli.js')).runHubCli([...args]); return true
    case 'rc': process.exitCode = await (await import('../hub/rc.js')).runRcCli([...args]); return true
    case 'skill': process.exitCode = await (await import('../skills/cli.js')).runBundledSkillCli(args); return true
    case 'local': process.exitCode = await (await import('../local/cliEntry.js')).runLocalCli([...args]); return true
    case 'provider-account-login': {
      const accountId = args[0]?.trim()
      if (!accountId) throw new Error('provider-account-login requires an account id')
      const [{ ProviderAccountRegistry }, { openInBrowser }] = await Promise.all([
        import('../auth/providerAccountRegistry.js'),
        import('../auth/codexLogin.js'),
      ])
      const registry = new ProviderAccountRegistry()
      try {
        await registry.login(accountId, openInBrowser, url => process.stdout.write(`${JSON.stringify({ type: 'authorization_url', url })}\n`))
        process.exit(0)
      } catch (error) {
        try { await registry.discard(accountId) } catch (cleanup) { console.error(`Could not remove temporary login files: ${errorMessage(cleanup)}`) }
        console.error(errorMessage(error))
        process.exit(1)
      }
    }
    case 'auth': {
      const { AuthCommandError, runAuthCommand } = await import('../auth/command.js')
      try { process.exitCode = await runAuthCommand(args); return true } catch (error) {
        if (error instanceof AuthCommandError) reportCommandUsageError(error, 'xerxes auth --help')
        throw error
      }
    }
    case 'doctor': {
      const { hasDoctorFailures, printDoctorReport, runAllDoctorChecks } = await import('../runtime/doctor.js')
      const report = runAllDoctorChecks()
      if (args.includes('--json')) console.log(JSON.stringify(report, null, 2))
      else printDoctorReport(report)
      process.exitCode = hasDoctorFailures(report) ? 1 : 0; return true
    }
    case 'plugins': {
      const { runPluginSecretCli, readHiddenLine } = await import('../extensions/pluginSecretCli.js')
      process.exitCode = await runPluginSecretCli(args, xerxesHome(), { readSecret: readHiddenLine, print: l => console.log(l), error: l => console.error(l) }); return true
    }
    case 'usage': {
      const { collectSubscriptionUsage, formatUsageReport } = await import('../auth/usage.js')
      const collection = await collectSubscriptionUsage(args.find(v => !v.startsWith('-')))
      if (args.includes('--json')) console.log(JSON.stringify(collection, null, 2))
      else {
        for (const r of collection.reports) console.log(formatUsageReport(r))
        for (const f of collection.errors) console.error(`${f.provider}: ${f.message}`)
        if (!collection.reports.length && !collection.errors.length) console.log('No subscription providers configured; see xerxes auth login --help.')
      }
      process.exitCode = collection.errors.length && !collection.reports.length ? 1 : 0; return true
    }
    case 'install': {
      const { INSTALL_HELP, InstallCommandError, runInstallCommand } = await import('../runtime/companionInstall.js')
      return runHelpOrUsage(args, INSTALL_HELP, 'xerxes install --help', InstallCommandError, () => runInstallCommand(args))
    }
    case 'update': {
      const { UPDATE_HELP, UpdateCommandError, runUpdateCommand } = await import('../runtime/update.js')
      return runHelpOrUsage(args, UPDATE_HELP, 'xerxes update --help', UpdateCommandError, () => runUpdateCommand(args))
    }
    case 'setup': {
      const { runSetupCommand } = await import('../runtime/setupCommand.js')
      const opts = parseValueOptions(args, 'setup', ['--provider', '--model', '--api-key', '--permission-mode', '--profile', '--target'])
      const target = opts.get('--target') ?? `${xerxesHome()}/config/setup.yaml`
      const profile = opts.get('--profile')
      try {
        await runSetupCommand({
          targetPath: target,
          answers: optionalOptions(opts, { provider: '--provider', model: '--model', api_key: '--api-key', permission_mode: '--permission-mode' }),
          ...(profile === undefined ? {} : { profile }),
        })
        console.log(`Wrote setup configuration to ${target}`)
        return true
      } catch (error) { reportCommandUsageError(error instanceof Error ? error : new Error(String(error)), 'xerxes setup --help') }
    }
    case 'workspace': {
      const action = requireAction(args[0], 'workspace', ['create', 'exec', 'read', 'write', 'destroy'] as const)
      const known = new Set(['--id', '--working-dir', '--path', '--content'])
      const opts = new Map<string, string>(), cmdArgs: string[] = []
      let parsing = true
      for (let i = 1; i < args.length; i += 1) {
        const flag = args[i]
        if (flag === undefined) continue
        if (parsing && flag === '--') { parsing = false; continue }
        if (!parsing || !flag.startsWith('-')) { cmdArgs.push(flag); continue }
        if (!known.has(flag)) reportCommandUsageError(new Error(`Unknown workspace option: ${flag}`), 'xerxes workspace --help')
        const value = args[++i]
        if (value === undefined) reportCommandUsageError(new Error(`workspace option ${flag} requires a value`), 'xerxes workspace --help')
        opts.set(flag, value)
      }
      const id = opts.get('--id')
      if (!id) reportCommandUsageError(new Error('workspace requires --id'), 'xerxes workspace --help')
      const { runWorkspaceCommand } = await import('../runtime/workspaceCommand.js')
      const result = await runWorkspaceCommand({ action, id, ...optionalOptions(opts, { workingDir: '--working-dir', path: '--path', content: '--content' }), command: cmdArgs })
      if (!result.ok) reportCommandUsageError(new Error(result.error ?? 'workspace command failed'), 'xerxes workspace --help')
      if (result.stdout) console.log(result.stdout)
      if (result.stderr) console.error(result.stderr)
      if (result.content !== undefined) console.log(result.content)
      process.exitCode = result.exitCode ?? 0; return true
    }
    case 'schedule': {
      const action = requireAction(args[0], 'schedule', ['create', 'disable', 'enable', 'remove', 'fire', 'inspect', 'cancel', 'list'] as const)
      const opts = parseValueOptions(args.slice(1), 'schedule', ['--id', '--owner', '--schedule', '--objective', '--delivery-id', '--directory', '--project-dir', '--socket', '--timezone', '--paused'])
      const paused = opts.get('--paused')
      if (paused !== undefined && paused !== 'true' && paused !== 'false') reportCommandUsageError(new Error('--paused must be true or false'), 'xerxes schedule --help')
      const { runScheduleCommand } = await import('../runtime/scheduleCommand.js')
      return finish(await runScheduleCommand({
        action, ...(paused === undefined ? {} : { paused: paused === 'true' }),
        ...optionalOptions(opts, { id: '--id', owner: '--owner', schedule: '--schedule', objective: '--objective', deliveryId: '--delivery-id', projectDirectory: '--project-dir', socketPath: '--socket', timezone: '--timezone', directory: '--directory' }),
      }), 'schedule')
    }
    case 'memory': {
      const action = requireAction(args[0], 'memory', ['record', 'review', 'classify', 'correct', 'expire', 'list'] as const)
      const opts = parseValueOptions(args.slice(1), 'memory', ['--id', '--content', '--source', '--agent-id', '--sensitivity', '--original-id', '--new-id', '--reason', '--directory'])
      const sensitivity = opts.get('--sensitivity') as MemoryCommandOptions['sensitivity']
      const { runMemoryCommand } = await import('../runtime/memoryCommand.js')
      return finish(await runMemoryCommand({
        action, ...(sensitivity === undefined ? {} : { sensitivity }),
        ...optionalOptions(opts, { id: '--id', content: '--content', source: '--source', agentId: '--agent-id', originalId: '--original-id', newId: '--new-id', reason: '--reason', directory: '--directory' }),
      }), 'memory')
    }
    case 'capability': {
      const action = requireAction(args[0], 'capability', ['register', 'unregister', 'list', 'diff'] as const)
      const opts = parseValueOptions(args.slice(1), 'capability', ['--id', '--file', '--manifest-json', '--from-snapshot', '--to-snapshot', '--directory'])
      const { runCapabilityCommand } = await import('../runtime/capabilityCommand.js')
      return finish(await runCapabilityCommand({ action, id: opts.get('--id'), file: opts.get('--file'), manifestJson: opts.get('--manifest-json'), fromSnapshot: opts.get('--from-snapshot'), toSnapshot: opts.get('--to-snapshot'), directory: opts.get('--directory') }), 'capability')
    }
    case 'telemetry': {
      const action = requireAction(args[0], 'telemetry', ['record', 'list', 'benchmark', 'inject'] as const)
      const opts = parseValueOptions(args.slice(1), 'telemetry', ['--event', '--data', '--name', '--iterations', '--target', '--operation', '--mode', '--probability', '--latency-ms', '--error-message', '--directory'])
      const num = (f: string) => (opts.get(f) !== undefined ? Number(opts.get(f)) : undefined)
      const { runTelemetryCommand } = await import('../runtime/telemetryCommand.js')
      return finish(await runTelemetryCommand({
        action, event: opts.get('--event'), data: opts.get('--data'), name: opts.get('--name'),
        iterations: num('--iterations'), target: opts.get('--target') as TelemetryCommandOptions['target'],
        operation: opts.get('--operation'), mode: opts.get('--mode') as TelemetryCommandOptions['mode'],
        probability: num('--probability'), latencyMs: num('--latency-ms'), errorMessage: opts.get('--error-message'), directory: opts.get('--directory'),
      }), 'telemetry')
    }
    case 'status': {
      const opts = parseValueOptions(args, 'status', ['--directory'])
      return finish(await (await import('../runtime/statusCommand.js')).runStatusCommand({ directory: opts.get('--directory') }), 'status')
    }
    case 'channels': return finish(await (await import('../runtime/channelsCommand.js')).runChannelsCommand(requireAction(args[0], 'channels', ['list'] as const)), 'channels')
    case 'sandbox': return finish(await (await import('../runtime/sandboxCommand.js')).runSandboxCommand({ action: requireAction(args[0], 'sandbox', ['status'] as const) }), 'sandbox')
    case 'local-model':
    case 'bonsai': {
      if (args.length > 1 || args[0]?.startsWith('-')) { console.error('Usage: xerxes local-model [model]'); process.exitCode = args[0] === '--help' || args[0] === '-h' ? 0 : 2; return true }
      const [{ loadSystemDaemonConfig }, { ProfileStore }, { formatModelCardReport, modelCardReport }] = await Promise.all([
        import('../daemon/config.js'), import('../bridge/profiles.js'), import('../runtime/modelCardReport.js'),
      ])
      const config = loadSystemDaemonConfig(), active = new ProfileStore().active()
      const model = args[0] ?? active?.model ?? (typeof config.runtime.model === 'string' ? config.runtime.model : '')
      if (!model) { console.error('No model is configured. Run `xerxes setup`, or name one: xerxes local-model <model>'); process.exitCode = 1; return true }
      const profile = active && (args[0] === undefined || args[0] === active.model) ? active : undefined
      console.log(formatModelCardReport(modelCardReport({ model, runtime: config.runtime, env: process.env, ...(profile ? { profile } : {}), samplingSet: { ...config.runtime, ...(profile?.sampling ?? {}) } })))
      console.log('\nThe running daemon also knows the window the engine loaded: use /local-model there.')
      return true
    }
    case 'export': await runExport(args); return true
    case 'immortals':
    case 'swarm': await runImmortalsCli(args, callbacks); return true
    default: return false
  }
}

async function runExport(args: readonly string[]): Promise<void> {
  const { DEFAULT_EXPORT_FORMAT, EXPORT_FORMATS, buildSessionExport, formatSessionExport, listSavedSessions, savedSessionSummary, selectSavedSession } = await import('../runtime/sessionExport.js')
  try {
    let allProjects = false, includeArchive = true, list = false, format: string = DEFAULT_EXPORT_FORMAT, session = ''
    let output: string | undefined, projectDirectory: string | undefined, storeDirectory: string | undefined
    const req = (i: number, flag: string) => { const v = args[i]?.trim(); if (!v || v.startsWith('-')) throw new Error(`${flag} requires a value`); return v }
    for (let i = 0; i < args.length; i += 1) {
      const arg = args[i]
      if (arg === undefined) continue
      if (arg === '--all-projects') allProjects = true
      else if (arg === '--list') list = true
      else if (arg === '--no-archive') includeArchive = false
      else if (arg === '--format') format = req(++i, arg)
      else if (arg === '--project') projectDirectory = req(++i, arg)
      else if (arg === '--session') session = req(++i, arg)
      else if (arg === '--store-dir') storeDirectory = req(++i, arg)
      else if (arg === '--output' || arg === '-o') output = req(++i, arg)
      else if (arg.startsWith('-')) throw new Error(`Unknown export option: ${arg}`)
      else if (session) throw new Error('Only one session selector may be provided')
      else session = arg
    }
    if (!EXPORT_FORMATS.includes(format as (typeof EXPORT_FORMATS)[number])) throw new Error(`Unsupported export format: ${format}`)
    const effectiveProject = allProjects ? undefined : (projectDirectory ?? process.cwd())
    const scope = { ...(storeDirectory === undefined ? {} : { storeDir: storeDirectory }), ...(effectiveProject === undefined ? {} : { projectDir: effectiveProject }) }
    if (list) {
      const sessions = (await listSavedSessions(scope)).map(savedSessionSummary)
      if (!sessions.length) { console.log('No saved Xerxes sessions found.'); return }
      for (const s of sessions) {
        console.log(`${s.id}  ${s.messages} message(s), ${s.turn_count} turn(s), updated ${s.updated_at}`)
        const title = s.title.replace(/\n/g, ' ').trim()
        if (title) console.log(`  title: ${title}`)
        if (s.project_dir) console.log(`  project: ${s.project_dir}`)
      }
      return
    }
    const exportRecord = await buildSessionExport(await selectSavedSession(session, scope), { includeArchive })
    const rendered = formatSessionExport(exportRecord, format)
    if (output === undefined) { process.stdout.write(rendered); return }
    const target = resolve(output)
    await mkdir(dirname(target), { recursive: true })
    await writeFile(target, rendered, 'utf8')
    console.log(`Exported session ${exportRecord.session.id} to ${target}`)
  } catch (error) { console.error(`Export failed: ${errorMessage(error)}`); process.exitCode = 1 }
}

async function runImmortalsCli(
  args: readonly string[],
  callbacks: { readonly launchTui: () => Promise<void>; readonly runImmortalsTask: (task: string) => Promise<void> },
): Promise<void> {
  if (args.includes('--help') || args.includes('-h')) { console.log(IMMORTALS_CLI_HELP); return }
  let projectDirectory: string | undefined, socketPath: string | undefined, sessionId: string | undefined
  const positional: string[] = []
  let parsing = true
  for (let i = 0; i < args.length; i += 1) {
    const token = args[i]
    if (token === undefined) continue
    if (parsing && token === '--') { parsing = false; continue }
    if (parsing && (token === '--project-dir' || token === '--socket' || token === '--session')) {
      const value = args[++i]
      if (value === undefined) reportCommandUsageError(new Error(`immortals option ${token} requires a value`), 'xerxes immortals --help')
      if (token === '--project-dir') projectDirectory = value
      else if (token === '--socket') socketPath = value
      else sessionId = value
      continue
    }
    if (parsing && isFlagLikeToken(token)) reportCommandUsageError(new Error(`Unknown immortals option '${token}'. Put dash-led task text after '--'.`), 'xerxes immortals --help')
    positional.push(token)
  }
  const canLaunchTui = process.stdin.isTTY && process.stdout.isTTY && !socketPath && !projectDirectory && !sessionId
  if (!positional.length) { if (canLaunchTui) { await callbacks.launchTui(); return } console.log(IMMORTALS_CLI_HELP); return }
  const [{ parseSwarmCommand, renderSwarmChannelsText, renderSwarmStatusText }, { requestDaemonControl }] = await Promise.all([
    import('../daemon/swarmCommand.js'), import('../daemon/controlClient.js'),
  ])
  const parsed = parseSwarmCommand(positional.join(' '))
  if (parsed.kind === 'invalid-kill') reportCommandUsageError(new Error('Specify a worker name or "all".'), 'xerxes immortals --help')
  if (parsed.kind === 'status' && parsed.openBoard && canLaunchTui) { await callbacks.launchTui(); return }
  if (parsed.kind === 'activate') { await callbacks.runImmortalsTask(parsed.task); return }
  const sock = socketPath ?? daemonPaths(projectDirectory).socketPath
  const params = sessionId ? { session_id: sessionId } : {}
  try {
    if (parsed.kind === 'status') {
      const [rawStatus, rawBoard] = await Promise.all([requestDaemonControl(sock, 'swarm.status', params), requestDaemonControl(sock, 'swarm.board', { ...params, limit: 15 })])
      console.log(renderSwarmStatusText(rawStatus as unknown as SwarmStatusSnapshot, Array.isArray(rawBoard.messages) ? (rawBoard.messages as unknown as SwarmBoardMessage[]) : []))
    } else if (parsed.kind === 'channels') {
      const status = (await requestDaemonControl(sock, 'swarm.status', params)) as unknown as SwarmStatusSnapshot
      console.log(renderSwarmChannelsText(status.channels ?? [], status.title))
    } else {
      const killedRes = await requestDaemonControl(sock, 'swarm.kill', { ...params, name: parsed.target })
      const killed = Array.isArray(killedRes.killed) ? killedRes.killed.filter((item): item is string => typeof item === 'string') : []
      console.log(killed.length ? `Killed Immortals worker(s): ${killed.join(', ')}` : parsed.target.toLowerCase() === 'all' ? 'No living Immortals workers to stop.' : `No living Immortals worker matched "${parsed.target}".`)
    }
    return
  } catch (error) { reportCommandUsageError(error instanceof Error ? error : new Error(String(error)), 'xerxes immortals --help') }
}

export const CHANNEL_COMMANDS = new Set(['telegram', 'discord', 'slack', 'whatsapp', 'email', 'signal'])

const CHANNEL_FLAGS: Readonly<Record<string, readonly string[]>> = {
  telegram: ['--host', '--port', '--token'],
  discord: ['--application-id', '--public-key', '--token', '--transport'],
  slack: ['--signing-secret', '--token'],
  whatsapp: ['--access-token', '--app-secret', '--phone-number-id'],
  email: ['--from', '--smtp-host', '--smtp-password', '--smtp-port', '--smtp-user'],
  signal: ['--rest-url', '--sender-number'],
}

export async function parseChannelDaemonLaunch(
  channel: string,
  args: readonly string[],
): Promise<{ readonly config: DaemonConfig; readonly projectDirectory: string | undefined; readonly socketPath: string; readonly pidPath: string | undefined }> {
  const { loadSystemDaemonConfig } = await import('../daemon/config.js')
  const opts = parseValueOptions(args, channel, ['--pid-file', '--project-dir', '--socket', ...(CHANNEL_FLAGS[channel] ?? [])])
  const projectDirectory = opts.get('--project-dir')
  const base = loadSystemDaemonConfig({ ...(projectDirectory ? { projectDirectory } : {}) })
  const socketPath = opts.get('--socket') ?? daemonPaths(projectDirectory).socketPath
  const pidPath = opts.get('--pid-file')
  const req = (flag: string, envKey?: string) => {
    const val = opts.get(flag) ?? (envKey ? process.env[envKey]?.trim() : undefined)
    if (!val) throw new Error(`${channel} requires ${flag}${envKey ? ` or ${envKey}` : ''}`)
    return val
  }
  let config: DaemonConfig
  if (channel === 'telegram') {
    const token = req('--token', 'TELEGRAM_BOT_TOKEN')
    const normalizedHost = opts.get('--host')?.trim()
    const rawPort = opts.get('--port')
    const normalizedPort = rawPort === undefined ? undefined : (/^\d+$/.test(rawPort) ? Number.parseInt(rawPort, 10) : -1)
    if (normalizedPort !== undefined && (normalizedPort < 0 || normalizedPort > 65_535)) throw new Error('telegram --port must be an integer between 0 and 65535')
    const authToken = stringSetting(base.control.auth_token) || stringSetting(base.control.websocket_auth_token)
    if (normalizedHost && !isLoopbackHost(normalizedHost) && !authToken) {
      throw new ConfigurationError('control.auth_token', 'non-loopback WebSocket listeners require control.auth_token (or control.websocket_auth_token / XERXES_DAEMON_TOKEN)')
    }
    config = mergeChannelConfig(base, 'telegram', { token }, { ...(normalizedHost ? { websocket_host: normalizedHost } : {}), ...(normalizedPort === undefined ? {} : { websocket_port: normalizedPort }) })
  } else if (channel === 'discord') {
    const token = req('--token', 'DISCORD_BOT_TOKEN'), applicationId = req('--application-id'), transport = opts.get('--transport') ?? 'gateway'
    if (transport !== 'gateway' && transport !== 'webhook') throw new Error('discord --transport must be "gateway" or "webhook"')
    config = mergeChannelConfig(base, 'discord', { token, applicationId, transport, ...optionalOptions(opts, { publicKey: '--public-key' }) })
  } else if (channel === 'slack') {
    config = mergeChannelConfig(base, 'slack', { botToken: req('--token', 'SLACK_BOT_TOKEN'), ...optionalOptions(opts, { signingSecret: '--signing-secret' }) })
  } else if (channel === 'whatsapp') {
    config = mergeChannelConfig(base, 'whatsapp', { accessToken: req('--access-token', 'WHATSAPP_ACCESS_TOKEN'), phoneNumberId: req('--phone-number-id'), ...optionalOptions(opts, { appSecret: '--app-secret' }) })
  } else if (channel === 'email') {
    const smtpPort = opts.get('--smtp-port') === undefined ? 25 : Number(opts.get('--smtp-port'))
    if (!Number.isFinite(smtpPort) || smtpPort < 1 || smtpPort > 65_535) throw new Error('email --smtp-port must be an integer between 1 and 65535')
    config = mergeChannelConfig(base, 'email', { smtpHost: opts.get('--smtp-host') ?? 'localhost', smtpPort, smtpUser: req('--smtp-user'), smtpPassword: req('--smtp-password'), requireImapTransport: true, ...optionalOptions(opts, { fromAddress: '--from' }) })
  } else {
    config = mergeChannelConfig(base, 'signal', { restBaseUrl: req('--rest-url', 'SIGNAL_REST_URL'), senderNumber: req('--sender-number') })
  }
  return { config, projectDirectory, socketPath, pidPath }
}
