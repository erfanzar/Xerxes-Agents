// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { dirname, isAbsolute } from 'node:path'

import { firstLine, shellQuote, type CommandResult, type CommandRunner } from './commandRunner.js'
import { isRecord } from './protocol.js'
import { installUserService, userServicePath, type UserServiceContext, type UserServiceSpec } from './serviceUnits.js'

export class HubLinkError extends Error {
  constructor(message: string) { super(message); this.name = 'HubLinkError' }
}

export interface HubLinkDeps extends UserServiceContext {
  readonly ssh: string
  readonly hostname: string
  readonly socketExists: (path: string) => boolean
  readonly out: (line: string) => void
  readonly enrollLocal: (input: { readonly socketPath: string; readonly hubId: string; readonly publicKeyPem: string }) => Promise<void>
}
export interface HubLinkOptions {
  readonly target: string
  readonly localSocket: string
  readonly remoteXerxes?: string
  readonly machine?: string
  readonly service?: boolean
  readonly executable: string
  readonly scriptPath: string
  readonly environment: Record<string, string | undefined>
  readonly logPath: string
  readonly socketWaitMs?: number
}
export interface HubLinkResult { readonly machineId: string; readonly remoteSocket: string; readonly servicePath?: string; readonly enrolled: true }
export interface SshHostKeyLookup { readonly name: string; readonly files: readonly string[] }
export interface LinkTunnelState { readonly failures: number; readonly last_error?: string; readonly last_failure_at?: string; readonly connected_at?: string }
export interface HubRemoteInput { readonly ssh: string; readonly target: string; readonly args: readonly string[]; readonly remoteXerxes?: string; readonly timeoutMs?: number }
export interface LinkTunnelDeps {
  readonly run: CommandRunner
  readonly runAttached: (argv: readonly string[]) => Promise<number>
  readonly sleep?: (ms: number) => Promise<void>
  readonly log?: (line: string) => void
  readonly now?: () => Date
}
export interface LinkTunnelInput {
  readonly ssh: string
  readonly target: string
  readonly remoteSocket: string
  readonly localSocket: string
  readonly sshKeygen?: string
  readonly knownHostsPath?: string
  readonly statePath?: string
}

const SSH_BASE = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ControlMaster=no', '-o', 'ControlPath=none']

export function validateSshTarget(target: string): string {
  const trimmed = target.trim()
  if (!/^[A-Za-z0-9_.@][A-Za-z0-9_.@:[\]-]{0,252}$/.test(trimmed)) throw new HubLinkError(`Invalid SSH target ${JSON.stringify(target)}. Use user@host or a Host alias from ~/.ssh/config.`)
  return trimmed
}

export const slug = (value: string): string => value.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40) || 'machine'

export function linkServiceSpec(options: Pick<HubLinkOptions, 'environment' | 'executable' | 'scriptPath' | 'logPath' | 'localSocket'>, remoteSocket: string, target: string): UserServiceSpec {
  const path = options.environment.PATH?.trim()
  return {
    name: `xerxes-hub-link-${slug(target)}`.slice(0, 64).replace(/-+$/, ''),
    label: `dev.xerxes.hub-link.${slug(target)}`,
    description: `Xerxes Hub link to ${target}`,
    argv: [options.executable, options.scriptPath, 'hub', 'link-tunnel', target, '--remote-socket', remoteSocket, '--local-socket', options.localSocket],
    environment: path ? { PATH: path } : {},
    logPath: options.logPath,
  }
}

export const tunnelArgv = (ssh: string, target: string, remoteSocket: string, localSocket: string, sshOptions: readonly string[] = SSH_BASE): string[] => [
  ssh, '-N', ...sshOptions, '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3',
  '-R', `${remoteSocket}:${localSocket}`, '--', target,
]

export function parseSshConfigDump(stdout: string): SshHostKeyLookup | undefined {
  const values = new Map<string, string>()
  for (const line of stdout.split('\n')) {
    const m = /^(\S+)\s+(.*)$/.exec(line.trim())
    if (m && !values.has(m[1]!.toLowerCase())) values.set(m[1]!.toLowerCase(), m[2]!.trim())
  }
  const host = values.get('hostname')
  if (!host) return undefined
  const port = values.get('port') ?? '22', alias = values.get('hostkeyalias')
  return {
    name: alias && alias !== 'none' ? alias : port === '22' ? host : `[${host}]:${port}`,
    files: (values.get('userknownhostsfile') ?? '').split(/\s+/).filter(isAbsolute),
  }
}

export const knownHostsOption = (pinned: string, files: readonly string[]): string =>
  `UserKnownHostsFile=${[pinned, ...files.filter(f => f !== pinned)].map(f => (/\s/.test(f) ? `"${f}"` : f)).join(' ')}`

export async function pinHostKeys(input: { readonly ssh: string; readonly sshKeygen: string; readonly target: string; readonly knownHostsPath: string }, run: CommandRunner): Promise<SshHostKeyLookup | undefined> {
  if (!isAbsolute(input.knownHostsPath) || /["\n\0]/.test(input.knownHostsPath)) throw new HubLinkError(`The link's known_hosts must be an absolute path without quotes: ${input.knownHostsPath}`)
  const dump = await run([input.ssh, '-G', '--', input.target], { timeoutMs: 10_000 })
  const lookup = dump.code === 0 && !dump.timedOut ? parseSshConfigDump(dump.stdout) : undefined
  if (lookup === undefined) return undefined
  const found: string[] = []
  for (const file of lookup.files) {
    if (file === input.knownHostsPath) continue
    const result = await run([input.sshKeygen, '-F', lookup.name, '-f', file], { timeoutMs: 10_000 })
    if (result.code !== 0 || result.timedOut) continue
    for (const line of result.stdout.split('\n')) { const t = line.trim(); if (t !== '' && !t.startsWith('#')) found.push(t) }
  }
  let existing = ''
  try { existing = await readFile(input.knownHostsPath, 'utf8') } catch (error) {
    if (!(error instanceof Error && 'code' in error && error.code === 'ENOENT')) throw error
  }
  const lines = existing.split('\n').map(l => l.trim()).filter(Boolean)
  const added = [...new Set(found)].filter(l => !lines.includes(l))
  if (added.length > 0) {
    await mkdir(dirname(input.knownHostsPath), { recursive: true, mode: 0o700 })
    const temp = `${input.knownHostsPath}.${process.pid}.tmp`
    await writeFile(temp, `${[...lines, ...added].join('\n')}\n`, { mode: 0o600 })
    await rename(temp, input.knownHostsPath)
  }
  return lookup
}

export function linkFailureMessage(stderr: string, target: string, knownHostsPath?: string): string {
  if (/remote host identification has changed/i.test(stderr)) {
    return `The SSH host key of ${target} has CHANGED. The link stays down until you confirm the new key with the server's administrator and replace the old entry (ssh-keygen -R <host>).`
  }
  if (/host key verification failed/i.test(stderr)) {
    return `${target} has no trusted SSH host key on this machine${knownHostsPath ? ` (checked ${knownHostsPath} and your known_hosts)` : ''}. Compare its fingerprint with a trusted source, then run \`ssh ${target}\` once and accept it; the link reconnects on its own.`
  }
  const detail = firstLine(stderr)
  return /permission denied/i.test(stderr) ? `${target} refused this machine's SSH key: ${detail}.` : `Could not reach ${target}: ${detail || 'ssh exited without a message'}.`
}

export const linkRetryDelayMs = (failures: number): number => Math.min(300_000, 5_000 * 2 ** Math.min(Math.max(failures, 1) - 1, 6))

async function readLinkState(path: string | undefined): Promise<LinkTunnelState> {
  if (path === undefined) return { failures: 0 }
  try {
    const v: unknown = JSON.parse(await readFile(path, 'utf8'))
    if (isRecord(v) && typeof v.failures === 'number' && Number.isInteger(v.failures) && v.failures >= 0) return { failures: v.failures }
  } catch { /* default */ }
  return { failures: 0 }
}

async function previousRemoteSocket(spec: Pick<UserServiceSpec, 'name' | 'label'>, context: UserServiceContext, remoteHome: string): Promise<string | undefined> {
  const path = userServicePath(spec, context.platform, context.home)
  if (path === undefined) return undefined
  let text: string
  try { text = await readFile(path, 'utf8') } catch { return undefined }
  const socket = /--remote-socket(?:<\/string>\s*<string>|"\s+")([^<"\s]+)/.exec(text)?.[1]
  const tunnels = `${remoteHome}/.xerxes/tunnels/`
  if (socket === undefined || !socket.startsWith(tunnels) || !socket.endsWith('-daemon.sock') || /[\s:\0]/.test(socket) || socket.slice(tunnels.length).includes('/')) return undefined
  return socket
}

function checkSocketPath(path: string, what: string): void {
  if (!isAbsolute(path) || /[\s:\0]/.test(path)) throw new HubLinkError(`${what} must be an absolute path without spaces or colons: ${path}`)
}

export function remoteXerxesCommand(args: readonly string[], override?: string): string {
  const quoted = args.map(shellQuote).join(' '), explicit = override?.trim()
  return explicit ? `${explicit} ${quoted}` : `if [ -x "$HOME/.xerxes/bin/xerxes" ]; then exec "$HOME/.xerxes/bin/xerxes" ${quoted}; else exec xerxes ${quoted}; fi`
}

const remote = (ssh: string, run: CommandRunner, target: string, command: string, timeoutMs = 30_000): Promise<CommandResult> =>
  run([ssh, ...SSH_BASE, '--', target, command], { timeoutMs })

export function parseJsonObject(stdout: string): Record<string, unknown> | undefined {
  for (const text of [stdout.trim(), ...stdout.split('\n').map(l => l.trim()).filter(l => l.startsWith('{')).reverse()]) {
    if (!text.startsWith('{')) continue
    try { const v: unknown = JSON.parse(text); if (isRecord(v)) return v } catch { /* next */ }
  }
  return undefined
}

export async function runHubRemote(input: HubRemoteInput, run: CommandRunner): Promise<CommandResult> {
  const target = validateSshTarget(input.target)
  if (input.args.length === 0) throw new HubLinkError('usage: xerxes hub remote <user@hub-host> <hub-args...>')
  return remote(input.ssh, run, target, remoteXerxesCommand(['hub', ...input.args], input.remoteXerxes), input.timeoutMs ?? 120_000)
}

async function remoteJson(deps: Pick<HubLinkDeps, 'ssh' | 'run'>, target: string, args: readonly string[], remoteXerxes: string | undefined, what: string): Promise<Record<string, unknown>> {
  const result = await remote(deps.ssh, deps.run, target, remoteXerxesCommand(['hub', ...args], remoteXerxes))
  if (result.code === 127) throw new HubLinkError(`Xerxes is not installed on ${target}. Run \`xerxes hub setup\` there (it writes ~/.xerxes/bin/xerxes), or pass --remote-xerxes with the command that runs it, e.g. --remote-xerxes '~/.bun/bin/bun ~/xerxes/dist/cli.js'.`)
  if (result.code !== 0 || result.timedOut) throw new HubLinkError(`${what} on ${target} failed: ${firstLine(result.stderr || result.stdout)}`)
  const parsed = parseJsonObject(result.stdout)
  if (parsed === undefined) throw new HubLinkError(`${what} on ${target} did not return JSON. Update Xerxes on the Hub host.`)
  return parsed
}

async function fetchAndEnrollKey(
  deps: Pick<HubLinkDeps, 'ssh' | 'run' | 'enrollLocal'>,
  target: string,
  socketPath: string,
  remoteXerxes: string | undefined,
  refusedPrefix: string,
  updateHint: string,
): Promise<string> {
  const info = await remoteJson(deps, target, ['info', '--json'], remoteXerxes, 'Reading the Hub key')
  const hubId = info.hub_id, publicKeyPem = info.public_key_pem
  if (typeof hubId !== 'string' || !/^[A-Za-z0-9_-]{1,100}$/.test(hubId) || typeof publicKeyPem !== 'string' || !publicKeyPem.includes('-----BEGIN PUBLIC KEY-----')) {
    throw new HubLinkError(`The Hub on ${target} returned no usable signing key. Update Xerxes on the Hub host.`)
  }
  try { await deps.enrollLocal({ socketPath, hubId, publicKeyPem }) } catch (error) {
    throw new HubLinkError(`${refusedPrefix}: ${error instanceof Error ? error.message : String(error)}. ${updateHint}`)
  }
  return hubId
}

export async function runHubLink(options: HubLinkOptions, deps: HubLinkDeps): Promise<HubLinkResult> {
  const { out } = deps, target = validateSshTarget(options.target)
  checkSocketPath(options.localSocket, 'The local daemon socket')
  if (!deps.socketExists(options.localSocket)) {
    throw new HubLinkError(`No Xerxes daemon is listening at ${options.localSocket}. Open the Xerxes app (or run \`xerxes daemon\`) on this machine first.`)
  }
  const machine = options.machine?.trim() || deps.hostname.split('.')[0] || 'machine'
  out(`1/4 Reaching ${target}`)
  const prepared = await remote(deps.ssh, deps.run, target, 'mkdir -p "$HOME/.xerxes/tunnels" && chmod 700 "$HOME/.xerxes/tunnels" && printf "%s\\n" "$HOME"')
  if (prepared.code !== 0 || prepared.timedOut) {
    throw new HubLinkError(`Could not log in to ${target} over SSH without a password: ${firstLine(prepared.stderr || prepared.stdout)}. Check \`ssh ${target}\` works with your key first.`)
  }
  const remoteHome = prepared.stdout.trim().split('\n').at(-1)?.trim() ?? ''
  if (!isAbsolute(remoteHome)) throw new HubLinkError(`${target} did not report a home directory.`)
  const previous = options.service === false ? undefined : await previousRemoteSocket(linkServiceSpec(options, '/', target), deps, remoteHome)
  const remoteSocket = previous ?? `${remoteHome}/.xerxes/tunnels/${slug(machine)}-daemon.sock`
  checkSocketPath(remoteSocket, 'The remote tunnel socket')

  out('2/4 Background tunnel')
  let servicePath: string | undefined
  if (options.service === false) {
    out(`    Skipped. Keep this running yourself: ${tunnelArgv(deps.ssh, target, remoteSocket, options.localSocket).join(' ')}`)
  } else {
    const installed = await installUserService(linkServiceSpec(options, remoteSocket, target), deps)
    servicePath = installed.path
    for (const note of installed.notes) out(`    Note: ${note}`)
    const deadline = Date.now() + (options.socketWaitMs ?? 20_000)
    let up = false
    for (;;) {
      const probe = await remote(deps.ssh, deps.run, target, `test -S ${shellQuote(remoteSocket)}`, 15_000)
      if (probe.code === 0 && !probe.timedOut) { up = true; break }
      if (Date.now() >= deadline) break
      await deps.sleep(500)
    }
    if (!up) throw new HubLinkError(`The tunnel service is installed (${installed.path}) but the socket never appeared on ${target}. See ${options.logPath}.`)
    out(`    This machine's daemon is reachable on ${target} at ${remoteSocket}. The service reconnects on its own.`)
  }

  out('3/4 This machine on the Hub')
  const added = await remoteJson(deps, target, ['machines', 'add-local', machine, '--socket', remoteSocket, '--json'], options.remoteXerxes, 'Registering this machine')
  const machineId = added.machine_id
  if (typeof machineId !== 'string' || machineId === '') throw new HubLinkError(`The Hub on ${target} did not return a machine id. Update Xerxes on the Hub host.`)
  const replaced = Array.isArray(added.removed_workspace_ids) ? added.removed_workspace_ids.length : 0
  out(`    ${machine} is one machine on the Hub; its projects appear on their own${replaced > 0 ? ` (replaced ${replaced} older per-project entr${replaced === 1 ? 'y' : 'ies'})` : ''}.`)

  out('4/4 Hub key on this machine')
  const hubId = await fetchAndEnrollKey(deps, target, options.localSocket, options.remoteXerxes, "This machine's daemon refused the Hub key", 'Update Xerxes here if it is older than the Hub features.')
  out(`    Hub ${hubId} is trusted for every project on this machine.`)
  out('    The running Hub picks this up within a few seconds; no restart is needed.')
  return { machineId, remoteSocket, enrolled: true, ...(servicePath === undefined ? {} : { servicePath }) }
}

export async function runHubTrust(input: { readonly target: string; readonly socketPath: string; readonly remoteXerxes?: string }, deps: Pick<HubLinkDeps, 'ssh' | 'run' | 'socketExists' | 'enrollLocal'>): Promise<{ readonly hubId: string; readonly enrolled: true }> {
  const target = validateSshTarget(input.target)
  checkSocketPath(input.socketPath, 'The daemon socket')
  if (!deps.socketExists(input.socketPath)) throw new HubLinkError(`No Xerxes daemon is listening at ${input.socketPath}.`)
  const hubId = await fetchAndEnrollKey(deps, target, input.socketPath, input.remoteXerxes, 'The daemon refused the Hub key', 'Update Xerxes there if it is older than the Hub features.')
  return { hubId, enrolled: true }
}

export async function runLinkTunnel(input: LinkTunnelInput, deps: LinkTunnelDeps): Promise<number> {
  const target = validateSshTarget(input.target)
  checkSocketPath(input.remoteSocket, 'The remote tunnel socket')
  checkSocketPath(input.localSocket, 'The local daemon socket')
  const log = deps.log ?? ((line: string) => { process.stderr.write(`${line}\n`) })
  const now = deps.now ?? (() => new Date())
  let sshOptions: readonly string[] = SSH_BASE
  if (input.knownHostsPath !== undefined) {
    let lookup: SshHostKeyLookup | undefined
    try { lookup = await pinHostKeys({ ssh: input.ssh, sshKeygen: input.sshKeygen ?? 'ssh-keygen', target, knownHostsPath: input.knownHostsPath }, deps.run) }
    catch (error) { log(`${now().toISOString()} Could not update ${input.knownHostsPath}: ${error instanceof Error ? error.message : String(error)}`) }
    if (lookup !== undefined) sshOptions = [...SSH_BASE, '-o', knownHostsOption(input.knownHostsPath, lookup.files)]
  }
  const writeState = async (state: LinkTunnelState): Promise<void> => {
    if (input.statePath === undefined) return
    try { await writeFile(input.statePath, `${JSON.stringify(state)}\n`, { mode: 0o600 }) }
    catch (error) { log(`${now().toISOString()} Could not write ${input.statePath}: ${error instanceof Error ? error.message : String(error)}`) }
  }
  const cleanup = await deps.run([input.ssh, ...sshOptions, '--', target, `rm -f ${shellQuote(input.remoteSocket)}`], { timeoutMs: 20_000 })
  if (cleanup.code === 255 || cleanup.timedOut) {
    const failures = (await readLinkState(input.statePath)).failures + 1, delayMs = linkRetryDelayMs(failures), at = now().toISOString()
    const message = cleanup.timedOut ? `Could not reach ${target}: SSH timed out.` : linkFailureMessage(cleanup.stderr, target, input.knownHostsPath)
    log(`${at} ${message} Retrying in ${Math.round(delayMs / 1000)} s (failure ${failures}).`)
    await writeState({ failures, last_error: message, last_failure_at: at })
    await (deps.sleep ?? Bun.sleep)(delayMs)
    return 255
  }
  await writeState({ failures: 0, connected_at: now().toISOString() })
  return deps.runAttached(tunnelArgv(input.ssh, target, input.remoteSocket, input.localSocket, sshOptions))
}
