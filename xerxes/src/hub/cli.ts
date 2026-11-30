// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { basename, resolve } from 'node:path'
import { ProfileStore } from '../bridge/profiles.js'
import { profileSessionOptions } from '../auth/profileSessionOptions.js'
import { createLlmClient } from '../llms/client.js'
import { DEFAULT_HUB_PORT, exposureConfigFromEnvironment } from './exposure.js'
import { createHubIdentity } from './identity/index.js'
import { runHubIdentityCli } from './identity/cli.js'
import { createHubService, type HubService } from './service.js'
import { SLACK_BROKER_ENROLLMENT_ENV } from './slack/broker.js'
import { slackBrokerFromEnvironment, slackOAuthFromEnvironment } from './slack/integration.js'
import { loadOrCreateHubSigner } from './signer.js'
import { SUPERVISOR_ENV, SUPERVISOR_SETUP_HINT, autopilotCheckInFromEnvironment, createLlmModelPort, watchStallFromEnvironment } from './supervisor/index.js'
import { idleMsFromEnvironment } from './supervisor/idleWatchdog.js'
import { createVoiceRuntimeConfig } from './voice/providerFactory.js'
import type { VoiceRuntimeConfig } from './voice/config.js'
import { HubVoiceModelStore, VoiceModelsUnavailable } from './voice/modelStore.js'
import type { HubServiceSupervisorConfig } from './service.js'
import { getHubStatus, restartHub, runHub, startHub, stopHub, type HubLifecycleOptions, type HubStatus } from './lifecycle.js'
import { hubPaths, type HubPaths } from './paths.js'
import { WorkspaceRegistry } from './workspaceRegistry.js'
import { HubDaemonClient } from './daemonClient.js'
import { daemonPaths } from '../daemon/paths.js'
import { existsSync } from 'node:fs'
import { mkdir, readFile } from 'node:fs/promises'
import { homedir, hostname, userInfo } from 'node:os'
import { join } from 'node:path'
import { createInterface } from 'node:readline/promises'
import { isSshTarget, sshDestination } from '../daemon/sshTarget.js'
import { realSleep, spawnCommand, type CommandRunner } from './commandRunner.js'
import { openSshTunnel } from './sshTunnel.js'
import { parseTailscaleStatus, resolveTailscaleCli, runHubSetup } from './hubSetup.js'
import { runHubLink, runHubRemote, runHubTrust, runLinkTunnel, slug } from './hubLink.js'
import { runRcCli } from './rc.js'
import { loadOrCreateRelayCredentials, loadRelayCredentials } from './relayState.js'
import { version as packageVersion } from '../../package.json' with { type: 'json' }
import { loadHubSettings, saveHubSettings, settingsEnvironment } from './settings.js'

export const HUB_HELP = `Usage: xerxes hub [command]

  setup [--name <owner>] [--port <n>] [--relay <https://...>] [--tailscale] [--local]
        [--no-service] [--no-pair]
                                   On the Hub machine: Tailscale HTTPS, E2EE Cloudflare relay
                                   (or both together), owner, background service and phone
                                   pairing link. Pass --local to also register & enroll this
                                   machine's local daemon. Safe to run again.
  local-init [--relay <https://...>] [--tailscale | --no-tailscale] [--name <owner>]
             [--machine <label>] [--port <n>] [--socket <path>] [--no-start] [--json]
                                   Idempotently bootstrap a Hub on this computer (owner, local
                                   daemon enrollment, auto Tailscale Serve and/or E2EE relay,
                                   and detached Hub start) without requiring SSH.
  tailscale enable | disable [--json]
                                   Enable or disable Tailscale Serve HTTPS proxying for this
                                   local Hub (leaves E2EE Cloudflare relay untouched).
  relay status [--json]            Show E2EE Cloudflare Worker relay status for this Hub
  relay enable <https://...> [--rotate] [--json]
                                   Attach an E2EE Cloudflare Worker relay to this Hub (works
                                   standalone OR alongside Tailscale in dual mode)
  relay disable [--json]           Detach the E2EE relay (leaves Tailscale untouched)
  relay rotate [--json]            Generate a new E2EE room id and key (invalidates old phones)
  rc [--relay <https://...>] [--no-confirm] [--no-pair] [--rotate] [--local-relay]
                                   Zero-server, zero-Tailscale Remote Control over an E2EE
                                   Cloudflare Worker relay (alias of \`xerxes rc\`).
  link <user@hub-host> [--machine <name>] [--remote-xerxes <cmd>] [--socket <daemon-socket>]
       [--no-service] [--json]
                                   On a workspace machine: keep an SSH tunnel to the Hub as a
                                   background service, register this machine ONCE on the Hub (its
                                   projects appear on their own) and trust the Hub key on this
                                   machine's daemon for every project. Safe to run again.
  remote <user@hub-host> [--remote-xerxes <cmd>] <hub-args...>
                                   Run "xerxes hub <hub-args...>" on the Hub host over ssh
  trust (<user@hub-host> | --local) --socket <daemon-socket> [--json]
                                   Pin the Hub's signing key on the daemon behind that socket
  info [--json]                    Hub id, key fingerprint, public key and public origin
  machines list [--json]           Machines and the projects the Hub found on them
  machines sync-ssh [--json]       Discover running daemons on saved SSH machines (~/.xerxes/machines.json)
  machines add-local <label> --socket <path> [--json]
                                   Register one machine (its projects are discovered)
  machines add-route <id> --alias <ssh-alias> --remote-socket <path> [--json]
                                   Let the Hub dial this machine itself over SSH when its own
                                   link is down (the alias lives in the Hub host's ~/.ssh/config)
  machines add-route <id> --via mac --socket <path> [--json]
                                   A socket a desktop app relays to this machine (last resort)
  machines remove-route <id> (--alias <a> --remote-socket <p> | --socket <path>) [--json]
  machines attach --socket <path> --label <label> [--json]
                                   A desktop app shares a daemon: it joins the machine with the same
                                   runtime as a relayed route, or becomes a machine of its own
  machines remove <id> [--json]
  run                              Run in the foreground (default)
  start                            Start detached; wait for control readiness
  stop                             Stop only the Hub, never workspace daemons
  restart                          Stop and start the Hub
  status [--json]                  Show process, listeners and workspace health
  voice-models fetch [--tier standard|light|all] [--json]
                                   Download and verify on-phone voice models (default: standard)
  voice-models status [--json]      Show on-phone model cache readiness (no network)
  workspaces list [--json]          List registered workspaces
  workspaces add-local <dir> [--socket <daemon-socket>] [--label <label>]
  workspaces add-ssh <alias> <remote-dir> --socket <remote-socket> [--label <label>]
                                   The remote daemon socket, e.g. ~/.xerxes/daemon/global-<id>.sock (absolute path)
  workspaces remove <id>
  workspaces import-machines       Explicitly import machines.json (read-only)
  workspaces enroll <id> [--replace]
                                   Pin this Hub's signing key on a local workspace's daemon

  owner init --name <name>         Create the first Hub owner (local only)
  pair [--label <text>] [--no-confirm]
                                   Print a one-time pairing link, QR and comparison code
  pair confirm <pairing-id> <code> Confirm a phone that consumed a pairing link
  devices list [--all] | devices revoke <device-id>
  users list | users revoke <user-id>
  invite create --workspace <id> [--session <id>] --role <viewer|steer|operator> [--expires 24h]
  audit verify                     Check the audit log hash chain

Environment: XERXES_HUB_HOST, XERXES_HUB_PORT, XERXES_HUB_PUBLIC_ORIGINS (the phone's https origin;
required for pairing), XERXES_HUB_VAPID_SUBJECT (mailto: or https: contact; required for push).
XERXES_HUB_SUPERVISOR_PROFILE + XERXES_HUB_SUPERVISOR_MODEL enable the XERXES supervisor (a provider
profile name and a cheap, tool-capable model id). Unset, the supervisor answers "unsupported".
XERXES_HUB_SUPERVISOR_IDLE_MS ends an XERXES turn only after that much silence (default 30 min; off = never).
XERXES_HUB_VOICE_ENABLED=true turns on voice (also needs the supervisor); providers and keys come from
XERXES_HUB_VOICE_STT_*, _TTS_*, _REALTIME_* and XERXES_VOICE_<STT|TTS|REALTIME>_API_KEY. Audio is never stored.

State: <XERXES_HOME>/hub (default: ~/.xerxes/hub).
SSH aliases use the host's SSH configuration. Never pass passwords or keys.
Adding/importing a workspace does not connect, bootstrap or update a daemon.
`

const IDENTITY_COMMANDS: ReadonlySet<string> = new Set(['owner', 'pair', 'devices', 'users', 'invite', 'audit'])

/**
 * The supervisor model comes only from an explicitly named provider profile and
 * model id. Missing or unusable configuration yields an `unconfigured` state
 * (every supervisor method answers `unsupported`), never a fallback model.
 */
export function supervisorConfigFromEnvironment(
  environment: Record<string, string | undefined>,
  profiles: Pick<ProfileStore, 'get'> = new ProfileStore(),
): HubServiceSupervisorConfig {
  const profileName = environment[SUPERVISOR_ENV.profile]?.trim()
  const model = environment[SUPERVISOR_ENV.model]?.trim()
  if (!profileName && !model) return { kind: 'unconfigured' }
  if (!profileName || !model) {
    return { kind: 'unconfigured', reason: `${SUPERVISOR_SETUP_HINT} Both ${SUPERVISOR_ENV.profile} and ${SUPERVISOR_ENV.model} are required.` }
  }
  const profile = profiles.get(profileName)
  if (!profile) {
    return { kind: 'unconfigured', reason: `The supervisor provider profile ${JSON.stringify(profileName)} does not exist on this Hub machine. ${SUPERVISOR_SETUP_HINT}` }
  }
  try {
    const client = createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url }, profileSessionOptions(profile))
    const turnIdleMs = idleMsFromEnvironment(environment[SUPERVISOR_ENV.idleMs])
    return { kind: 'configured', model: createLlmModelPort(client, model), ...(turnIdleMs === undefined ? {} : { quotas: { turnIdleMs } }) }
  } catch (error) {
    return { kind: 'unconfigured', reason: `The supervisor model could not be created: ${error instanceof Error ? error.message : String(error)}` }
  }
}

export interface HubCliOptions {
  readonly paths?: HubPaths
  readonly lifecycle?: HubLifecycleOptions
  readonly stdout?: (line: string) => void
  readonly stderr?: (line: string) => void
  /** Explicit offline model cache for embedding hosts/tests. */
  readonly voiceModels?: HubVoiceModelStore
  /** Optional command runner override for deterministic CLI tests. */
  readonly runCommand?: CommandRunner
  /** Optional local daemon key-enroller override for deterministic CLI tests. */
  readonly enrollLocal?: (input: { readonly socketPath: string; readonly hubId: string; readonly publicKeyPem: string }) => Promise<void>
  /** Optional SSH tunnel opener override for deterministic CLI tests. */
  readonly openTunnel?: typeof openSshTunnel
}

const REMOTE_DAEMON_SOCKET_PROBE = 'ls -t "$HOME/.xerxes/daemon/"global-*.sock 2>/dev/null | while IFS= read -r p; do [ -S "$p" ] && printf "%s\\n" "$p" && break; done'
const SSH_PROBE_OPTIONS = [
  '-o', 'BatchMode=yes',
  '-o', 'ConnectTimeout=6',
  '-o', 'StrictHostKeyChecking=yes',
  '-o', 'ControlMaster=no',
  '-o', 'ControlPath=none',
  '-o', 'ForwardAgent=no',
  '-o', 'ForwardX11=no',
  '-o', 'PermitLocalCommand=no',
] as const

interface SavedSshMachine {
  readonly label: string
  readonly target: string
}

export interface SyncedSshMachine {
  readonly machine_id: string
  readonly label: string
  readonly target: string
  readonly remote_socket: string
  readonly created: boolean
  readonly enrolled: boolean
}

export interface SkippedSshMachine {
  readonly label: string
  readonly target: string
  readonly reason: string
}

export interface SyncSshMachinesResult {
  readonly total_saved: number
  readonly synced_count: number
  readonly synced: readonly SyncedSshMachine[]
  readonly skipped: readonly SkippedSshMachine[]
}

async function readSavedSshMachines(machinesPath: string): Promise<SavedSshMachine[]> {
  let raw: string
  try { raw = await readFile(machinesPath, 'utf8') } catch { return [] }
  if (Buffer.byteLength(raw) > 1024 * 1024) return []
  let parsed: unknown
  try { parsed = JSON.parse(raw) } catch { return [] }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return []
  const list = (parsed as { machines?: unknown }).machines
  if (!Array.isArray(list)) return []
  const seen = new Set<string>()
  const unique: SavedSshMachine[] = []
  for (const row of list.slice(0, 100)) {
    if (!row || typeof row !== 'object' || Array.isArray(row)) continue
    const rec = row as Record<string, unknown>
    const alias = typeof rec.alias === 'string' ? rec.alias.trim() : ''
    const target = typeof rec.target === 'string' ? rec.target.trim() : ''
    if (!alias || !target || !isSshTarget(target) || seen.has(target)) continue
    seen.add(target)
    unique.push({ label: alias.slice(0, 200), target })
  }
  return unique
}

function parseRemoteSocketStdout(stdout: string): string | undefined {
  const lines = stdout.split('\n').map(line => line.trim()).filter(Boolean)
  for (let index = lines.length - 1; index >= 0; index -= 1) {
    const candidate = lines[index]!
    if (candidate.startsWith('/') && candidate.endsWith('.sock') && !/[\s:\0\r\n]/.test(candidate) && candidate.length <= 4096) {
      return candidate
    }
  }
  return undefined
}

async function syncSavedSshMachines(input: {
  readonly paths: HubPaths
  readonly registry: WorkspaceRegistry
  readonly run: CommandRunner
  readonly enrollLocal: (args: { readonly socketPath: string; readonly hubId: string; readonly publicKeyPem: string }) => Promise<void>
  readonly openTunnel: typeof openSshTunnel
}): Promise<SyncSshMachinesResult> {
  const saved = await readSavedSshMachines(input.paths.machinesPath)
  if (saved.length === 0) return { total_saved: 0, synced_count: 0, synced: [], skipped: [] }
  const ssh = Bun.which('ssh') ?? '/usr/bin/ssh'
  const signer = await loadOrCreateHubSigner({ paths: input.paths })
  const probes = await Promise.all(saved.map(async machine => {
    try {
      const result = await input.run([ssh, ...SSH_PROBE_OPTIONS, '--', sshDestination(machine.target), REMOTE_DAEMON_SOCKET_PROBE], { timeoutMs: 10_000 })
      if (result.timedOut) return { machine, socket: undefined, reason: 'timed out over SSH' }
      if (result.code !== 0) {
        const detail = result.stderr.split('\n').map(line => line.trim()).find(Boolean)?.slice(0, 160)
        return { machine, socket: undefined, reason: detail || `SSH exited ${result.code}` }
      }
      const socket = parseRemoteSocketStdout(result.stdout)
      if (socket === undefined) return { machine, socket: undefined, reason: 'no running Xerxes daemon socket found' }
      return { machine, socket, reason: undefined }
    } catch (error) {
      return { machine, socket: undefined, reason: error instanceof Error ? error.message.slice(0, 160) : String(error) }
    }
  }))
  const synced: SyncedSshMachine[] = []
  const skipped: SkippedSshMachine[] = []
  for (const probe of probes) {
    if (probe.socket === undefined) {
      skipped.push({ label: probe.machine.label, target: probe.machine.target, reason: probe.reason ?? 'unreachable' })
      continue
    }
    const savedMachine = await input.registry.upsertSshMachine({
      label: probe.machine.label,
      sshAlias: probe.machine.target,
      remoteSocketPath: probe.socket,
    })
    let enrolled = false
    try {
      const tunnel = await input.openTunnel({ sshAlias: probe.machine.target, remoteSocketPath: probe.socket, startupTimeoutMs: 8_000 })
      try {
        await input.enrollLocal({ socketPath: tunnel.socketPath, hubId: signer.hubId, publicKeyPem: signer.publicKeyPem })
        enrolled = true
      } finally {
        await Promise.resolve(tunnel.close()).catch(() => undefined)
      }
    } catch {
      // Remote daemon may be an older version or temporarily busy; keep machine attached (read-only).
    }
    synced.push({
      machine_id: savedMachine.id,
      label: probe.machine.label,
      target: probe.machine.target,
      remote_socket: probe.socket,
      created: savedMachine.created,
      enrolled,
    })
  }
  return { total_saved: saved.length, synced_count: synced.length, synced, skipped }
}

const TAILSCALE_LOGIN_LINK = /https:\/\/login\.tailscale\.com\/\S+/

function isTailscaleOrigin(origin: string | null | undefined): origin is string {
  if (!origin) return false
  try { return /\.ts\.net$/i.test(new URL(origin).hostname) } catch { return false }
}

interface TailscaleEnsureResult {
  readonly origin: string | null
  readonly active: boolean
  readonly approvalUrl?: string
  readonly error?: string
}

/**
 * Best-effort local Tailscale discovery + `tailscale serve --bg --https=443` proxy
 * setup. Never blocks indefinitely: if Tailscale requires a one-time browser approval,
 * returns `approvalUrl` so CLI/Desktop can surface a clickable button.
 */
async function ensureLocalTailscaleServe(input: {
  readonly port: number
  readonly existingOrigin: string | null
  readonly autoDetect: boolean
  readonly run: CommandRunner
}): Promise<TailscaleEnsureResult> {
  const tailscale = resolveTailscaleCli(process.platform)
  let origin = input.existingOrigin
  if (origin === null && input.autoDetect) {
    try {
      const status = await input.run([tailscale, 'status', '--json'], { timeoutMs: 5_000 })
      if (status.code === 0 && !status.timedOut && status.stdout.trim() !== '') {
        const parsed = parseTailscaleStatus(status.stdout)
        if (parsed.backendState === 'Running' && parsed.dnsName) {
          origin = `https://${parsed.dnsName}`
        }
      }
    } catch {
      return { origin: null, active: false }
    }
  }
  if (!isTailscaleOrigin(origin)) {
    return { origin, active: false }
  }
  const target = `http://127.0.0.1:${input.port}`
  try {
    const serve = await input.run([tailscale, 'serve', '--bg', '--https=443', target], { timeoutMs: 15_000 })
    const output = `${serve.stdout}\n${serve.stderr}`.trim()
    if (serve.code === 0 && !serve.timedOut && !/not enabled/i.test(output)) {
      return { origin, active: true }
    }
    const approvalUrl = TAILSCALE_LOGIN_LINK.exec(output)?.[0]
    const first = output.split('\n').map(line => line.trim()).find(Boolean)
    return {
      origin,
      active: false,
      ...(approvalUrl === undefined ? {} : { approvalUrl }),
      error: approvalUrl !== undefined
        ? 'Tailscale Serve needs a one-time approval in your browser.'
        : (first ?? 'Tailscale Serve could not be started.'),
    }
  } catch (error) {
    return { origin, active: false, error: error instanceof Error ? error.message : String(error) }
  }
}

export function formatHubStatus(status: HubStatus): string {
  return [
    `Xerxes Hub ${status.version} · running (pid ${status.pid})`,
    `Started: ${status.started_at} · ${status.hostname}`,
    `Listeners: control ready · HTTP ${status.listeners.http ? 'ready' : 'not listening'}`,
    `Workspaces: ${status.workspaces.length}`,
    ...status.workspaces.map(workspace => `  ${workspace.id} · ${workspace.health}`),
  ].join('\n')
}

function takeSocket(args: readonly string[], what: string): { socket: string | undefined; rest: readonly string[] } {
  const index = args.indexOf('--socket')
  if (index < 0) return { socket: undefined, rest: args }
  const socket = args[index + 1]
  if (!socket || socket.startsWith('--')) throw new Error(`--socket needs ${what}`)
  return { socket, rest: [...args.slice(0, index), ...args.slice(index + 2)] }
}

/** `--name value` flags (repeatable ones collect), boolean `--flag`s, and positionals. */
function parseFlags(args: readonly string[], valued: ReadonlySet<string>): { positional: string[]; values: Map<string, string[]>; flags: Set<string> } {
  const positional: string[] = []
  const values = new Map<string, string[]>()
  const flags = new Set<string>()
  for (let index = 0; index < args.length; index += 1) {
    const arg = args[index]!
    if (!arg.startsWith('--')) { positional.push(arg); continue }
    const name = arg.slice(2)
    if (valued.has(name)) {
      const value = args[index + 1]
      if (value === undefined || value.startsWith('--')) throw new Error(`--${name} needs a value`)
      values.set(name, [...(values.get(name) ?? []), value])
      index += 1
    } else flags.add(name)
  }
  return { positional, values, flags }
}

/** Projects of the chats a local daemon has open, read with one summary call (no session is created). */
export async function daemonProjects(socketPath: string, timeoutMs = 8000): Promise<string[]> {
  return new Promise<string[]>((resolveProjects, reject) => {
    let buffer = ''
    let done = false
    const finish = (error: Error | undefined, value: string[] = []): void => {
      if (done) return
      done = true
      clearTimeout(timer)
      try { socket?.end() } catch { /* already closed */ }
      if (error) reject(error); else resolveProjects(value)
    }
    let socket: Bun.Socket<undefined> | undefined
    const timer = setTimeout(() => finish(new Error(`The daemon at ${socketPath} did not answer`)), timeoutMs)
    Bun.connect({ unix: socketPath, socket: {
      data(_socket, bytes) {
        buffer += bytes.toString()
        const newline = buffer.indexOf('\n')
        if (newline < 0) return
        try {
          const frame = JSON.parse(buffer.slice(0, newline)) as { result?: { sessions?: unknown } }
          const rows = Array.isArray(frame.result?.sessions) ? frame.result.sessions : []
          const dirs = rows.flatMap(row => (row !== null && typeof row === 'object' && typeof (row as { cwd?: unknown }).cwd === 'string' ? [(row as { cwd: string }).cwd] : []))
          finish(undefined, [...new Set(dirs.filter(dir => dir.startsWith('/')))].sort())
        } catch (error) { finish(error instanceof Error ? error : new Error(String(error))) }
      },
      error(_socket, error) { finish(error) },
      close() { finish(new Error(`The daemon at ${socketPath} closed the connection`)) },
    } }).then(connected => {
      socket = connected
      connected.write(JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'session.active_list', params: { history_limit: 0 } }) + '\n')
    }, error => finish(error instanceof Error ? error : new Error(String(error))))
  })
}

/** Pin a Hub key on THIS machine's daemon for every project (plain local connection: the daemon accepts hub.enroll only from one). */
export async function enrollOnLocalDaemon(input: { readonly socketPath: string; readonly hubId: string; readonly publicKeyPem: string }): Promise<void> {
  const client = new HubDaemonClient({ socketPath: input.socketPath, projectDir: process.cwd(), retryBaseMs: 60_000, requestTimeoutMs: 10_000 })
  try {
    await client.connect()
    const result = await client.call('hub.enroll', { hub_id: input.hubId, public_key_pem: input.publicKeyPem, all_projects: true, replace: true })
    if (result.ok !== true) throw new Error(typeof result.error === 'string' ? result.error : 'unknown error')
  } finally {
    client.close()
  }
}

async function askLine(question: string): Promise<string | undefined> {
  const prompt = createInterface({ input: process.stdin, output: process.stdout })
  try { return await prompt.question(question) } catch { return undefined } finally { prompt.close() }
}

function withLabel(args: readonly string[], required: number): { values: readonly string[]; label?: string } {
  if (args.length === required) return { values: args }
  if (args.length === required + 2 && args[required] === '--label' && args[required + 1]?.trim()) {
    return { values: args.slice(0, required), label: args[required + 1]! }
  }
  throw new Error('Invalid workspace arguments')
}

/** Return an exit code rather than exiting, so embedding hosts/tests retain ownership. */
export async function runHubCli(args: readonly string[], options: HubCliOptions = {}): Promise<number> {
  const out = options.stdout ?? console.log
  const err = options.stderr ?? console.error
  const paths = options.paths ?? options.lifecycle?.paths ?? hubPaths(options.lifecycle?.environment)
  const lifecycle = { ...options.lifecycle, paths }
  const [command = 'run', ...rest] = args
  if ((command === '--help' || command === '-h' || command === 'help') && !rest.length) { out(HUB_HELP); return 0 }
  // Settings saved by `hub setup` fill in what the environment leaves unset.
  let baseEnvironment: Record<string, string | undefined>
  try {
    baseEnvironment = settingsEnvironment(options.lifecycle?.environment ?? process.env, await loadHubSettings(paths))
  } catch (error) {
    err(error instanceof Error ? error.message : String(error))
    if (command === 'voice-models' && rest.includes('--json')) out(JSON.stringify({ error: 'voice_models_unavailable', reason: 'Hub settings could not be loaded.' }))
    return 1
  }
  if (IDENTITY_COMMANDS.has(command)) {
    return runHubIdentityCli(args, { paths, environment: baseEnvironment, out, err })
  }
  if (command === 'rc') {
    return runRcCli(rest, { paths, environment: baseEnvironment, stdout: out, stderr: err })
  }
  try {
    const executable = options.lifecycle?.executable ?? process.execPath
    const scriptPath = resolve(options.lifecycle?.scriptPath ?? process.argv[1] ?? 'xerxes')
    if (command === 'setup') {
      const parsed = parseFlags(rest, new Set(['name', 'port', 'relay', 'socket', 'machine']))
      if (parsed.positional.length) throw new Error(`Unexpected argument: ${parsed.positional[0]}`)
      const portText = parsed.values.get('port')?.at(-1)
      const port = portText === undefined ? undefined : Number(portText)
      if (port !== undefined && (!Number.isInteger(port) || port < 1 || port > 65535)) throw new Error('--port must be an integer from 1 to 65535')
      const name = parsed.values.get('name')?.at(-1)
      const relayOrigin = parsed.values.get('relay')?.at(-1)
      const useTailscale = parsed.flags.has('tailscale') ? true : relayOrigin === undefined
      await runHubSetup({
        paths, environment: baseEnvironment, executable, scriptPath,
        ...(name === undefined ? {} : { ownerName: name }), ...(port === undefined ? {} : { port }),
        ...(relayOrigin === undefined ? {} : { relayOrigin }),
        tailscale: useTailscale,
        service: !parsed.flags.has('no-service'), pair: !parsed.flags.has('no-pair'),
      }, {
        platform: process.platform, home: homedir(), run: spawnCommand, sleep: realSleep, uid: process.getuid?.() ?? 0, user: userInfo().username,
        tailscale: resolveTailscaleCli(process.platform),
        fetchHealth: async target => {
          try { return (await fetch(`http://127.0.0.1:${target}/healthz`, { signal: AbortSignal.timeout(2000) })).status === 200 } catch { return false }
        },
        ...(process.stdin.isTTY ? { ask: askLine } : {}),
        out, err,
      })
      if (parsed.flags.has('local')) {
        const localSocket = resolve(parsed.values.get('socket')?.at(-1) ?? daemonPaths(process.cwd(), baseEnvironment).socketPath)
        const machineLabel = parsed.values.get('machine')?.at(-1)?.trim() || hostname().split('.')[0] || 'This machine'
        const registry = new WorkspaceRegistry(paths.workspacesPath)
        const savedMachine = await registry.upsertMachine({ label: machineLabel, socketPath: localSocket })
        out(`Registered local machine "${machineLabel}" (${savedMachine.id}) -> ${localSocket}.`)
        if (existsSync(localSocket)) {
          const signer = await loadOrCreateHubSigner({ paths })
          await enrollOnLocalDaemon({ socketPath: localSocket, hubId: signer.hubId, publicKeyPem: signer.publicKeyPem })
          out(`Enrolled Hub ${signer.hubId} on local daemon for all projects.`)
        } else {
          out(`Note: local daemon socket ${localSocket} is not running yet; start Xerxes and run \`xerxes hub workspaces enroll\` or re-run with --local once running.`)
        }
      }
      return 0
    }
    if (command === 'local-init') {
      const parsed = parseFlags(rest, new Set(['relay', 'name', 'machine', 'port', 'socket']))
      if (parsed.positional.length) throw new Error(`Unexpected argument: ${parsed.positional[0]}`)
      const json = parsed.flags.has('json')
      const portText = parsed.values.get('port')?.at(-1)
      const port = portText === undefined ? undefined : Number(portText)
      if (port !== undefined && (!Number.isInteger(port) || port < 1 || port > 65535)) throw new Error('--port must be an integer from 1 to 65535')
      const saved = await loadHubSettings(paths)
      const relayArg = parsed.values.get('relay')?.at(-1)
      const rotate = parsed.flags.has('rotate')
      const newCreds = relayArg === undefined ? undefined : await loadOrCreateRelayCredentials(paths, relayArg, { rotate })
      const preEnv = settingsEnvironment(options.lifecycle?.environment ?? process.env, {
        ...saved,
        ...(port === undefined ? {} : { port }),
        ...(newCreds === undefined ? {} : { relayOrigin: newCreds.relayOrigin }),
      })
      const envPortText = preEnv.XERXES_HUB_PORT?.trim()
      const effectivePort = port ?? saved.port ?? (envPortText && /^\d{1,5}$/.test(envPortText) ? Number(envPortText) : DEFAULT_HUB_PORT)
      const localOrigin = `http://127.0.0.1:${effectivePort}`
      const existingTailscaleOrigin = preEnv.XERXES_HUB_PUBLIC_ORIGINS?.split(',').map(part => part.trim()).find(Boolean) ?? saved.publicOrigin ?? null
      const skipStart = parsed.flags.has('no-start')
      const wantNoTailscale = parsed.flags.has('no-tailscale')
      const wantExplicitTailscale = parsed.flags.has('tailscale')
      let tailscaleOrigin: string | null = existingTailscaleOrigin
      let tailscaleServeActive = false
      let tailscaleApprovalUrl: string | undefined
      let tailscaleServeError: string | undefined
      if (!skipStart && !wantNoTailscale) {
        const autoDetect = wantExplicitTailscale || (existingTailscaleOrigin === null && relayArg === undefined && !saved.relayOrigin)
        if (autoDetect || isTailscaleOrigin(existingTailscaleOrigin)) {
          const ts = await ensureLocalTailscaleServe({
            port: effectivePort,
            existingOrigin: existingTailscaleOrigin,
            autoDetect,
            run: options.runCommand ?? spawnCommand,
          })
          if (ts.origin !== null && (ts.active || existingTailscaleOrigin !== null || wantExplicitTailscale)) {
            tailscaleOrigin = ts.origin
          }
          tailscaleServeActive = ts.active
          tailscaleApprovalUrl = ts.approvalUrl
          tailscaleServeError = ts.error
        }
      }
      const nextSettings = {
        ...saved,
        ...(port === undefined ? {} : { port }),
        ...(newCreds === undefined ? {} : { relayOrigin: newCreds.relayOrigin }),
        ...(tailscaleOrigin !== null && saved.publicOrigin !== tailscaleOrigin && isTailscaleOrigin(tailscaleOrigin)
          ? { publicOrigin: tailscaleOrigin }
          : {}),
      }
      const settingsChanged = nextSettings.port !== saved.port
        || nextSettings.relayOrigin !== saved.relayOrigin
        || nextSettings.publicOrigin !== saved.publicOrigin
        || rotate
      if (nextSettings.port !== saved.port || nextSettings.relayOrigin !== saved.relayOrigin || nextSettings.publicOrigin !== saved.publicOrigin) {
        await saveHubSettings(paths, nextSettings)
      }
      const nextEnvironment = settingsEnvironment(options.lifecycle?.environment ?? process.env, nextSettings)
      const activeRelayOrigin = nextEnvironment.XERXES_HUB_RELAY_ORIGIN?.trim() || nextSettings.relayOrigin || null
      const signer = await loadOrCreateHubSigner({ paths })
      const identityPublicOrigin = tailscaleOrigin ?? activeRelayOrigin ?? undefined
      const identity = await createHubIdentity({
        paths,
        signerFingerprint: signer.fingerprint,
        ...(identityPublicOrigin === undefined ? {} : { publicOrigin: identityPublicOrigin }),
        revocationPollMs: 0,
      })
      try {
        if (identity.admin.ownerUserId() === undefined) {
          const ownerName = parsed.values.get('name')?.at(-1)?.trim() || userInfo().username || 'Owner'
          identity.admin.bootstrapOwner({ name: ownerName })
        }
      } finally {
        identity.close()
      }
      const localSocket = resolve(parsed.values.get('socket')?.at(-1) ?? daemonPaths(process.cwd(), nextEnvironment).socketPath)
      const machineLabel = parsed.values.get('machine')?.at(-1)?.trim() || hostname().split('.')[0] || 'This machine'
      const registry = new WorkspaceRegistry(paths.workspacesPath)
      const savedMachine = await registry.upsertMachine({ label: machineLabel, socketPath: localSocket })
      const enrollLocal = options.enrollLocal ?? enrollOnLocalDaemon
      let enrolled = false
      let enrollError: string | undefined
      if (existsSync(localSocket)) {
        try {
          await enrollLocal({ socketPath: localSocket, hubId: signer.hubId, publicKeyPem: signer.publicKeyPem })
          enrolled = true
        } catch (error) {
          enrollError = error instanceof Error ? error.message : String(error)
        }
      }
      let syncedSshMachines = 0
      if (!skipStart && !parsed.flags.has('no-ssh') && existsSync(paths.machinesPath)) {
        const sshSync = await syncSavedSshMachines({
          paths,
          registry,
          run: options.runCommand ?? spawnCommand,
          enrollLocal,
          openTunnel: options.openTunnel ?? openSshTunnel,
        }).catch(() => undefined)
        syncedSshMachines = sshSync?.synced_count ?? 0
      }
      const nextLifecycle = { ...lifecycle, environment: nextEnvironment }
      let running = (await getHubStatus(nextLifecycle)) !== null
      if (!skipStart) {
        if (running && settingsChanged) {
          await restartHub(nextLifecycle)
        } else if (!running) {
          await startHub(nextLifecycle)
        }
        running = (await getHubStatus(nextLifecycle)) !== null
      }
      const finalCreds = activeRelayOrigin ? await loadRelayCredentials(paths) : undefined
      const payload = {
        hub_id: signer.hubId,
        fingerprint: signer.fingerprint,
        version: packageVersion,
        local_origin: localOrigin,
        port: effectivePort,
        public_origin: tailscaleOrigin,
        relay_origin: activeRelayOrigin,
        room_id: finalCreds?.roomId ?? null,
        dual_mode: activeRelayOrigin !== null && tailscaleOrigin !== null,
        machine_id: savedMachine.id,
        enrolled,
        synced_ssh_machines: syncedSshMachines,
        tailscale_serve_active: tailscaleServeActive,
        ...(enrollError === undefined ? {} : { enroll_error: enrollError }),
        ...(tailscaleApprovalUrl === undefined ? {} : { tailscale_approval_url: tailscaleApprovalUrl }),
        ...(tailscaleServeError === undefined ? {} : { tailscale_serve_error: tailscaleServeError }),
        running,
      }
      if (json) out(JSON.stringify(payload))
      else {
        out([
          `Local Hub ${payload.hub_id} (${payload.running ? 'running' : 'stopped'}) at ${payload.local_origin}`,
          `Machine: ${machineLabel} (${payload.machine_id})${payload.enrolled ? ' · enrolled' : ''}`,
          ...(syncedSshMachines > 0 ? [`Remote SSH machines synced: ${syncedSshMachines}`] : []),
          ...(payload.relay_origin ? [`E2EE Relay: ${payload.relay_origin} (room ${payload.room_id ?? 'pending'})`] : []),
          ...(payload.public_origin ? [`Tailscale origin: ${payload.public_origin}${tailscaleServeActive ? ' (Serve active)' : ''}`] : []),
          ...(tailscaleApprovalUrl ? [`Approve Tailscale Serve once: ${tailscaleApprovalUrl}`] : []),
          ...(tailscaleServeError && !tailscaleApprovalUrl ? [`Tailscale Serve note: ${tailscaleServeError}`] : []),
        ].join('\n'))
      }
      return 0
    }
    if (command === 'tailscale') {
      const [action = 'status', ...parameters] = rest
      const parsed = parseFlags(parameters, new Set())
      const json = parsed.flags.has('json')
      const saved = await loadHubSettings(paths)
      const envPortText = baseEnvironment.XERXES_HUB_PORT?.trim()
      const effectivePort = saved.port ?? (envPortText && /^\d{1,5}$/.test(envPortText) ? Number(envPortText) : DEFAULT_HUB_PORT)
      const runner = options.runCommand ?? spawnCommand
      if (action === 'enable' && parsed.positional.length === 0) {
        const result = await ensureLocalTailscaleServe({
          port: effectivePort,
          existingOrigin: null,
          autoDetect: true,
          run: runner,
        })
        if (result.origin === null) {
          const message = result.error ?? 'Tailscale is not installed or not signed in on this computer.'
          if (json) out(JSON.stringify({ error: message }))
          else err(message)
          return 1
        }
        await saveHubSettings(paths, { ...saved, publicOrigin: result.origin })
        const payload = {
          enabled: true,
          tailscale_origin: result.origin,
          active: result.active,
          relay_origin: saved.relayOrigin ?? null,
          dual_mode: saved.relayOrigin !== undefined,
          ...(result.approvalUrl === undefined ? {} : { approval_url: result.approvalUrl }),
          ...(result.error === undefined ? {} : { error: result.error }),
        }
        if (json) out(JSON.stringify(payload))
        else {
          out(`Tailscale origin: ${result.origin}${result.active ? ' (Serve active)' : ''}`)
          if (result.approvalUrl) out(`Approve Tailscale Serve once: ${result.approvalUrl}`)
          else if (result.error) out(`Note: ${result.error}`)
        }
        return 0
      }
      if (action === 'disable' && parsed.positional.length === 0) {
        const tailscale = resolveTailscaleCli(process.platform)
        await runner([tailscale, 'serve', '--https=443', 'off'], { timeoutMs: 10_000 }).catch(() => undefined)
        const { publicOrigin: _removed, ...restSettings } = saved
        await saveHubSettings(paths, restSettings)
        const payload = {
          enabled: false,
          tailscale_origin: null,
          active: false,
          relay_origin: saved.relayOrigin ?? null,
          dual_mode: false,
        }
        if (json) out(JSON.stringify(payload))
        else out('Disabled Tailscale Serve for this Hub (E2EE relay settings were not changed).')
        return 0
      }
      throw new Error('usage: xerxes hub tailscale enable | disable [--json]')
    }
    if (command === 'relay') {
      const [action = 'status', ...parameters] = rest
      const parsed = parseFlags(parameters, new Set())
      const json = parsed.flags.has('json')
      const saved = await loadHubSettings(paths)
      if (action === 'status' && parsed.positional.length === 0) {
        const creds = await loadRelayCredentials(paths)
        const activeOrigin = baseEnvironment.XERXES_HUB_RELAY_ORIGIN?.trim() || saved.relayOrigin || null
        const tailscaleOrigin = baseEnvironment.XERXES_HUB_PUBLIC_ORIGINS?.split(',').map(part => part.trim()).find(Boolean) ?? saved.publicOrigin ?? null
        const payload = {
          enabled: activeOrigin !== null,
          relay_origin: activeOrigin,
          room_id: creds?.roomId ?? null,
          tailscale_origin: tailscaleOrigin,
          dual_mode: activeOrigin !== null && tailscaleOrigin !== null,
        }
        if (json) out(JSON.stringify(payload))
        else {
          out([
            `E2EE Relay: ${payload.enabled ? `enabled (${payload.relay_origin})` : 'disabled'}`,
            ...(payload.room_id ? [`Room: ${payload.room_id}`] : []),
            `Tailscale / direct origin: ${payload.tailscale_origin ?? 'not configured'}`,
            ...(payload.dual_mode ? ['Mode: dual (both Tailscale and E2EE Cloudflare relay active)'] : []),
          ].join('\n'))
        }
        return 0
      }
      if (action === 'enable' && parsed.positional.length === 1) {
        const creds = await loadOrCreateRelayCredentials(paths, parsed.positional[0]!, { rotate: parsed.flags.has('rotate') })
        await saveHubSettings(paths, { ...saved, relayOrigin: creds.relayOrigin })
        const payload = { enabled: true, relay_origin: creds.relayOrigin, room_id: creds.roomId, tailscale_origin: saved.publicOrigin ?? null }
        if (json) out(JSON.stringify(payload))
        else {
          out(`Enabled E2EE relay ${creds.relayOrigin} (room ${creds.roomId}).`)
          if (saved.publicOrigin) out(`Dual mode: Tailscale (${saved.publicOrigin}) remains active too.`)
          out('Restart a running Hub (`xerxes hub restart`) to apply, then run `xerxes hub pair --relay`.')
        }
        return 0
      }
      if (action === 'disable' && parsed.positional.length === 0) {
        const { relayOrigin: _removed, ...restSettings } = saved
        await saveHubSettings(paths, restSettings)
        const payload = { enabled: false, tailscale_origin: saved.publicOrigin ?? null }
        if (json) out(JSON.stringify(payload))
        else out('Disabled E2EE relay in settings.json (Tailscale settings were not changed). Restart a running Hub (`xerxes hub restart`) to apply.')
        return 0
      }
      if (action === 'rotate' && parsed.positional.length === 0) {
        const targetOrigin = saved.relayOrigin ?? (await loadRelayCredentials(paths))?.relayOrigin
        if (!targetOrigin) throw new Error('No E2EE relay is configured yet. Run `xerxes hub relay enable https://...` first.')
        const creds = await loadOrCreateRelayCredentials(paths, targetOrigin, { rotate: true })
        const payload = { rotated: true, relay_origin: creds.relayOrigin, room_id: creds.roomId }
        if (json) out(JSON.stringify(payload))
        else out(`Rotated E2EE relay credentials (new room ${creds.roomId}). Restart the Hub and re-pair phones with \`xerxes hub pair --relay\`.`)
        return 0
      }
      throw new Error('usage: xerxes hub relay status | enable <https://...> [--rotate] | disable | rotate [--json]')
    }
    if (command === 'link') {
      const parsed = parseFlags(rest, new Set(['project', 'machine', 'remote-xerxes', 'socket']))
      if (parsed.positional.length !== 1) throw new Error('usage: xerxes hub link <user@hub-host> [--machine <name>] [--socket <path>] [--json]')
      const json = parsed.flags.has('json')
      // In --json mode stdout carries exactly one JSON object; progress goes to stderr.
      const progress = json ? err : out
      if (parsed.values.has('project')) progress('Note: --project is no longer needed (the Hub discovers this machine\'s projects) and is ignored.')
      const target = parsed.positional[0]!
      const localSocket = resolve(parsed.values.get('socket')?.at(-1) ?? daemonPaths(process.cwd(), baseEnvironment).socketPath)
      const machine = parsed.values.get('machine')?.at(-1)
      const remoteXerxes = parsed.values.get('remote-xerxes')?.at(-1)
      const result = await runHubLink({
        target, localSocket, executable, scriptPath, environment: baseEnvironment,
        logPath: join(paths.logsDir, `link-${slug(target)}.log`),
        ...(machine === undefined ? {} : { machine }), ...(remoteXerxes === undefined ? {} : { remoteXerxes }),
        service: !parsed.flags.has('no-service'),
      }, {
        platform: process.platform, home: homedir(), run: spawnCommand, sleep: realSleep, uid: process.getuid?.() ?? 0, user: userInfo().username,
        ssh: Bun.which('ssh') ?? '/usr/bin/ssh', hostname: hostname(), socketExists: existsSync, out: progress,
        enrollLocal: enrollOnLocalDaemon,
      })
      if (json) {
        out(JSON.stringify({ machine_id: result.machineId, remote_socket: result.remoteSocket, ...(result.servicePath === undefined ? {} : { service_path: result.servicePath }), enrolled: true }))
      }
      return 0
    }
    if (command === 'trust') {
      const parsed = parseFlags(rest, new Set(['socket', 'remote-xerxes']))
      const socket = parsed.values.get('socket')?.at(-1)
      const enrollLocal = options.enrollLocal ?? enrollOnLocalDaemon
      if (parsed.flags.has('local') && parsed.positional.length === 0 && socket) {
        const socketPath = resolve(socket)
        if (!existsSync(socketPath)) throw new Error(`No Xerxes daemon is listening at ${socketPath}.`)
        const signer = await loadOrCreateHubSigner({ paths })
        await enrollLocal({ socketPath, hubId: signer.hubId, publicKeyPem: signer.publicKeyPem })
        out(parsed.flags.has('json') ? JSON.stringify({ hub_id: signer.hubId, enrolled: true }) : `Hub ${signer.hubId} is trusted by the daemon at ${socketPath}.`)
        return 0
      }
      if (parsed.positional.length !== 1 || !socket) throw new Error('usage: xerxes hub trust (<user@hub-host> | --local) --socket <daemon-socket> [--json]')
      const remoteXerxes = parsed.values.get('remote-xerxes')?.at(-1)
      const result = await runHubTrust({ target: parsed.positional[0]!, socketPath: resolve(socket), ...(remoteXerxes === undefined ? {} : { remoteXerxes }) }, {
        ssh: Bun.which('ssh') ?? '/usr/bin/ssh', run: options.runCommand ?? spawnCommand, socketExists: existsSync, enrollLocal,
      })
      out(parsed.flags.has('json') ? JSON.stringify({ hub_id: result.hubId, enrolled: true }) : `Hub ${result.hubId} is trusted by the daemon at ${resolve(socket)}.`)
      return 0
    }
    if (command === 'remote') {
      // `hub remote <target> [--remote-xerxes <cmd>] <hub-args...>`: everything after the target is the remote hub command.
      const args = [...rest]
      let remoteXerxes: string | undefined
      const take = (): void => {
        if (args[0] === '--remote-xerxes') {
          const value = args[1]
          if (!value || value.startsWith('--')) throw new Error('--remote-xerxes needs a command')
          remoteXerxes = value
          args.splice(0, 2)
        }
      }
      take()
      const target = args.shift()
      if (!target) throw new Error('usage: xerxes hub remote <user@hub-host> [--remote-xerxes <cmd>] <hub-args...>')
      take()
      const result = await runHubRemote({ ssh: Bun.which('ssh') ?? '/usr/bin/ssh', target, args, ...(remoteXerxes === undefined ? {} : { remoteXerxes }) }, spawnCommand)
      if (result.stdout) out(result.stdout.replace(/\n$/, ''))
      if (result.stderr) err(result.stderr.replace(/\n$/, ''))
      if (result.timedOut) { err('The remote command timed out.'); return 124 }
      return result.code
    }
    if (command === 'voice-models') {
      const [action, ...parameters] = rest
      const parsed = parseFlags(parameters, new Set(['tier']))
      if ((action !== 'fetch' && action !== 'status') || parsed.positional.length || [...parsed.flags].some(flag => flag !== 'json')
        || (action === 'status' && parsed.values.has('tier')) || (parsed.values.get('tier')?.length ?? 0) > 1) {
        throw new Error('usage: xerxes hub voice-models fetch [--tier standard|light|all] [--json] | status [--json]')
      }
      const tier = parsed.values.get('tier')?.[0] ?? 'standard'
      if (tier !== 'standard' && tier !== 'light' && tier !== 'all') throw new Error('--tier must be standard, light or all')
      const models = options.voiceModels ?? new HubVoiceModelStore({
        stateDir: paths.stateDir, environment: baseEnvironment,
        onError: error => err(`Voice model download failed: ${String(error.cause)}`),
      })
      try {
        let fetched = 0
        if (action === 'fetch') {
          if (!models.enabled) throw new VoiceModelsUnavailable('Model downloads are disabled.')
          for (const resolved of models.files(tier)) {
            err(`Verifying ${resolved.id}: ${resolved.file.path} (${resolved.file.size} bytes)`)
            await models.get(resolved)
            fetched += 1
          }
        }
        const status = await models.status()
        const result = action === 'fetch' ? { ok: true, tier, files: fetched, ...status } : status
        if (parsed.flags.has('json')) out(JSON.stringify(result))
        else out([`On-phone voice models: ${status.enabled ? 'enabled' : 'disabled'}`,
          ...Object.entries(status.tiers).map(([name, row]) => `${name}: ${row.bytes} bytes · ${row.ready ? 'ready' : 'not downloaded'}`)].join('\n'))
        return 0
      } catch (error) {
        const reason = error instanceof VoiceModelsUnavailable ? error.reason : 'Model storage or download failed.'
        err(reason)
        if (parsed.flags.has('json')) out(JSON.stringify({ error: 'voice_models_unavailable', reason }))
        return 1
      } finally {
        if (options.voiceModels === undefined) await models.close()
      }
    }
    if (command === 'info') {
      const parsed = parseFlags(rest, new Set())
      if (parsed.positional.length) throw new Error(`Unexpected argument: ${parsed.positional[0]}`)
      const signer = await loadOrCreateHubSigner({ paths })
      const origin = baseEnvironment.XERXES_HUB_PUBLIC_ORIGINS?.split(',').map(part => part.trim()).find(Boolean) ?? null
      const relayOrigin = baseEnvironment.XERXES_HUB_RELAY_ORIGIN?.trim() || null
      const info = {
        hub_id: signer.hubId,
        fingerprint: signer.fingerprint,
        public_key_pem: signer.publicKeyPem,
        public_origin: origin,
        ...(relayOrigin === null ? {} : { relay_origin: relayOrigin }),
        version: packageVersion,
      }
      if (parsed.flags.has('json')) out(JSON.stringify(info))
      else out([
        `Hub ${info.hub_id} · Xerxes ${info.version}`,
        `Key fingerprint: ${info.fingerprint}`,
        `Public origin: ${origin ?? 'not set (run `xerxes hub setup`)'}`,
        ...(relayOrigin === null ? [] : [`E2EE relay origin: ${relayOrigin}`]),
      ].join('\n'))
      return 0
    }
    if (command === 'machines') {
      const [action = 'list', ...parameters] = rest
      const parsed = parseFlags(parameters, new Set(['socket', 'via', 'alias', 'remote-socket', 'label']))
      const json = parsed.flags.has('json')
      const registry = new WorkspaceRegistry(paths.workspacesPath)
      const one = (name: string): string | undefined => parsed.values.get(name)?.at(-1)
      const routeOf = (): Record<string, unknown> => {
        const alias = one('alias'), remoteSocket = one('remote-socket'), socket = one('socket')
        if (alias !== undefined) {
          if (remoteSocket === undefined) throw new Error('--alias needs --remote-socket <absolute path of the daemon socket on that host>')
          return { via: one('via') ?? 'hub', endpoint: { kind: 'ssh', sshAlias: alias, remoteSocketPath: remoteSocket } }
        }
        if (socket === undefined) throw new Error('Give --alias <ssh-alias> --remote-socket <path>, or --socket <path>')
        return { via: one('via') ?? 'mac', endpoint: { kind: 'local', socketPath: resolve(socket) } }
      }
      if (action === 'add-route' && parsed.positional.length === 1) {
        const saved = await registry.addRoute(parsed.positional[0]!, routeOf())
        const machine = saved.snapshot.workspaces.find(row => row.id === parsed.positional[0])
        out(json ? JSON.stringify({ machine_id: parsed.positional[0], added: saved.added, routes: machine?.routes ?? [] })
          : saved.added ? 'Route added. The Hub uses it when the machine\'s own link is down.' : 'That route is already known.')
        return 0
      }
      if (action === 'remove-route' && parsed.positional.length === 1) {
        const saved = await registry.removeRoute(parsed.positional[0]!, routeOf())
        const machine = saved.workspaces.find(row => row.id === parsed.positional[0])
        out(json ? JSON.stringify({ machine_id: parsed.positional[0], routes: machine?.routes ?? [] }) : 'Route removed.')
        return 0
      }
      if (action === 'sync-ssh' && parsed.positional.length === 0) {
        const result = await syncSavedSshMachines({
          paths,
          registry,
          run: options.runCommand ?? spawnCommand,
          enrollLocal: options.enrollLocal ?? enrollOnLocalDaemon,
          openTunnel: options.openTunnel ?? openSshTunnel,
        })
        if (json) {
          out(JSON.stringify(result))
        } else if (result.total_saved === 0) {
          out('No saved SSH machines found in machines.json.')
        } else {
          out([
            `Synced ${result.synced_count}/${result.total_saved} saved SSH machine(s):`,
            ...result.synced.map(row => `  + ${row.label} (${row.target}) -> ${row.remote_socket}${row.enrolled ? ' · enrolled' : ' · read-only'}`),
            ...result.skipped.map(row => `  - ${row.label} (${row.target}) · skipped: ${row.reason}`),
          ].join('\n'))
        }
        return 0
      }
      if (action === 'attach' && parsed.positional.length === 0) {
        const socket = one('socket'), label = one('label')
        if (!socket || !label) throw new Error('usage: xerxes hub machines attach --socket <path> --label <label> [--json]')
        const socketPath = resolve(socket)
        // Which daemon answers there: its runtime identity decides which machine this is.
        const client = new HubDaemonClient({ socketPath, projectDir: '/', retryBaseMs: 60_000, requestTimeoutMs: 10_000, connectTimeoutMs: 5000 })
        let runtimeId: string | undefined
        try {
          const handshake = await client.connect()
          runtimeId = typeof handshake.status.runtime_id === 'string' && handshake.status.runtime_id ? handshake.status.runtime_id : undefined
        } finally { client.close() }
        if (runtimeId === undefined) throw new Error('The daemon behind that socket reports no runtime identity. Update Xerxes there.')
        const status = await getHubStatus(lifecycle).catch(() => null)
        const snapshot = await registry.load()
        const machineIds = new Set(snapshot.workspaces.filter(row => row.connection.discover === true).map(row => row.id))
        const match = (status?.workspaces ?? []).find(row => row.runtime_id === runtimeId && row.machine_id !== undefined && machineIds.has(row.machine_id))
        if (match?.machine_id !== undefined) {
          const saved = await registry.addRoute(match.machine_id, { via: 'mac', endpoint: { kind: 'local', socketPath } })
          const result = { machine_id: match.machine_id, runtime_id: runtimeId, attached: 'route', added: saved.added }
          out(json ? JSON.stringify(result) : `Shared as a relayed route of machine ${match.machine_id}.`)
          return 0
        }
        const staleSameLabel = snapshot.workspaces.find(row =>
          row.connection.discover === true
          && row.endpoint.kind === 'local'
          && row.label === label
          && row.endpoint.socketPath !== undefined
          && row.endpoint.socketPath !== socketPath
          && !existsSync(row.endpoint.socketPath),
        )
        if (staleSameLabel !== undefined) {
          await registry.replaceLocalMachineSocket(staleSameLabel.id, socketPath, label)
          const result = { machine_id: staleSameLabel.id, runtime_id: runtimeId, attached: 'machine', added: false }
          out(json ? JSON.stringify(result) : `Updated machine ${staleSameLabel.id} to its new relayed socket.`)
          return 0
        }
        const saved = await registry.upsertMachine({ label, socketPath })
        const result = { machine_id: saved.id, runtime_id: runtimeId, attached: 'machine', added: saved.created }
        out(json ? JSON.stringify(result) : `Shared as machine ${saved.id}; its projects appear on their own.`)
        return 0
      }
      if (action === 'list' && parsed.positional.length === 0) {
        const snapshot = await registry.load()
        const status = await getHubStatus(lifecycle).catch(() => null)
        const live = new Map((status?.workspaces ?? []).map(row => [row.id, row]))
        const healthOf = (id: string): string => (status === null ? 'offline' : live.get(id)?.health ?? 'offline')
        const machines = snapshot.workspaces.filter(row => row.connection.discover === true).map(row => ({
          id: row.id, label: row.label, endpoint_kind: row.endpoint.kind, discover: true,
          projects: (status?.workspaces ?? []).filter(item => item.machine_id === row.id).map(item => ({
            workspace_id: item.id, project_dir: item.project_dir ?? '', label: item.label ?? item.id, health: item.health,
          })),
        }))
        // Older per-project entries still work; each is reported as a machine holding one project.
        const legacy = snapshot.workspaces.filter(row => row.connection.discover !== true).map(row => ({
          id: row.id, label: row.label, endpoint_kind: row.endpoint.kind, discover: false,
          projects: [{ workspace_id: row.id, project_dir: row.projectDir, label: row.label, health: healthOf(row.id) }],
        }))
        const all = [...machines, ...legacy]
        if (json) out(JSON.stringify({ machines: all }))
        else out(all.length === 0 ? 'No machines registered.' : all.flatMap(machine => [
          `${machine.id} · ${machine.label} · ${machine.endpoint_kind}${machine.discover ? ' · discovers projects' : ''}`,
          ...machine.projects.map(project => `    ${project.label} · ${project.project_dir} · ${project.health}`),
        ]).join('\n'))
        return 0
      }
      if (action === 'add-local' && parsed.positional.length === 1) {
        const socket = parsed.values.get('socket')?.at(-1)
        if (!socket) throw new Error('--socket <daemon-socket> is required')
        const saved = await registry.upsertMachine({ label: parsed.positional[0]!, socketPath: resolve(socket) })
        const result = { machine_id: saved.id, created: saved.created, removed_workspace_ids: saved.removed }
        out(json ? JSON.stringify(result) : `${saved.created ? 'Registered' : 'Updated'} machine ${saved.id}${saved.removed.length ? ` (replaced ${saved.removed.length} per-project entr${saved.removed.length === 1 ? 'y' : 'ies'})` : ''}.`)
        return 0
      }
      if (action === 'remove' && parsed.positional.length === 1) {
        const snapshot = await registry.load()
        await registry.remove(parsed.positional[0]!, snapshot.revision)
        out(json ? JSON.stringify({ removed: parsed.positional[0] }) : 'Machine removed. Its daemon was not stopped.')
        return 0
      }
    }
    if (command === 'link-tunnel') {
      // Internal: run by the `hub link` background service, which restarts it when it exits.
      const parsed = parseFlags(rest, new Set(['remote-socket', 'local-socket']))
      const remoteSocket = parsed.values.get('remote-socket')?.at(-1)
      const localSocket = parsed.values.get('local-socket')?.at(-1)
      if (parsed.positional.length !== 1 || !remoteSocket || !localSocket) throw new Error('usage: xerxes hub link-tunnel <target> --remote-socket <path> --local-socket <path>')
      const tunnelTarget = parsed.positional[0]!
      await mkdir(paths.stateDir, { recursive: true, mode: 0o700 })
      return await runLinkTunnel({
        ssh: Bun.which('ssh') ?? '/usr/bin/ssh', sshKeygen: Bun.which('ssh-keygen') ?? '/usr/bin/ssh-keygen',
        target: tunnelTarget, remoteSocket, localSocket,
        knownHostsPath: join(paths.stateDir, 'known_hosts'),
        statePath: join(paths.stateDir, `link-${slug(tunnelTarget)}.json`),
      }, {
        run: spawnCommand,
        runAttached: async argv => Bun.spawn([...argv], { stdin: 'ignore', stdout: 'inherit', stderr: 'inherit' }).exited,
      })
    }
    if (command === 'run' && !rest.length) {
      const registry = await new WorkspaceRegistry(paths.workspacesPath).load()
      let service: HubService | undefined
      const handle = await runHub({
        ...lifecycle,
        workspaceHealth: () => service?.workspaceHealth() ?? registry.workspaces.map(workspace => ({ id: workspace.id, health: 'offline' })),
      })
      try {
        const signer = await loadOrCreateHubSigner({ paths })
        const environment = baseEnvironment
        const configuredRelayOrigin = (environment.XERXES_HUB_RELAY_ORIGIN ?? environment.XERXES_RELAY_URL)?.trim()
        const relayCredentials = configuredRelayOrigin ? await loadOrCreateRelayCredentials(paths, configuredRelayOrigin) : undefined
        const publicOrigin = environment.XERXES_HUB_PUBLIC_ORIGINS?.split(',').map(part => part.trim()).find(Boolean) ?? relayCredentials?.relayOrigin
        const exposureConfig = exposureConfigFromEnvironment(environment)
        const mergedPublicOrigins = [...new Set([
          ...(exposureConfig.publicOrigins ?? []),
          ...(relayCredentials !== undefined && relayCredentials.relayOrigin.startsWith('https://') ? [relayCredentials.relayOrigin] : []),
        ])]
        const extraOrigins = mergedPublicOrigins.filter(origin => origin !== publicOrigin)
        const hubExposure = {
          ...exposureConfig,
          ...(mergedPublicOrigins.length > 0 ? { publicOrigins: mergedPublicOrigins } : {}),
        }
        const vapidSubject = environment.XERXES_HUB_VAPID_SUBJECT?.trim()
        const identity = await createHubIdentity({
          paths,
          signerFingerprint: signer.fingerprint,
          ...(publicOrigin === undefined ? {} : { publicOrigin }),
          ...(extraOrigins.length > 0 ? { extraOrigins } : {}),
          ...(vapidSubject ? { vapidSubject } : {}),
          onListenerError: error => err(`Hub identity listener failed: ${error instanceof Error ? error.message : String(error)}`),
        })
        let slack: Parameters<typeof createHubService>[0]['slack']
        try {
          const brokerOrigin = slackBrokerFromEnvironment(environment)
          // When the operator selects a broker, fail closed instead of silently falling back to another OAuth app.
          if (brokerOrigin !== undefined) {
            const brokerEnrollmentToken = environment[SLACK_BROKER_ENROLLMENT_ENV]?.trim()
            if (!brokerEnrollmentToken) err(`Managed Slack sign-in is unavailable: set ${SLACK_BROKER_ENROLLMENT_ENV} on the Hub host.`)
            slack = { brokerOrigin, ...(brokerEnrollmentToken ? { brokerEnrollmentToken } : {}) }
          } else {
            const oauth = slackOAuthFromEnvironment(environment)
            if (oauth !== undefined) slack = { oauth }
          }
        } catch (error) { err(`Hub Slack is off: ${error instanceof Error ? error.message : 'invalid settings'}`) }
        // Voice is opt-in (XERXES_HUB_VOICE_ENABLED=true plus provider keys). A bad
        // setting is reported and voice stays off; the rest of the Hub still runs.
        let voice: VoiceRuntimeConfig | undefined
        try {
          voice = createVoiceRuntimeConfig({ env: environment })
        } catch (error) {
          err(`Hub voice is off: ${error instanceof Error ? error.message : String(error)}`)
        }
        // A bad Autopilot check-in value is reported and the default (15 minutes) applies.
        let autopilotCheckIn: number | undefined
        try {
          autopilotCheckIn = autopilotCheckInFromEnvironment(environment)
        } catch (error) {
          err(`Hub Autopilot check-in uses the default: ${error instanceof Error ? error.message : String(error)}`)
        }
        // A bad Watch stall value is reported and the default (10 minutes) applies.
        let watchStall: number | undefined
        try {
          watchStall = watchStallFromEnvironment(environment)
        } catch (error) {
          err(`Hub Watch stall threshold uses the default: ${error instanceof Error ? error.message : String(error)}`)
        }
        try {
          service = createHubService({
            paths, signer, identity, lifecycle: handle,
            voiceModelsEnvironment: environment,
            prefetchVoiceModels: true,
            exposure: hubExposure,
            ...(relayCredentials === undefined ? {} : {
              relay: {
                relayOrigin: relayCredentials.relayOrigin,
                roomId: relayCredentials.roomId,
                hostSecret: relayCredentials.hostSecret,
                roomKey: relayCredentials.roomKey,
              },
            }),
            supervisor: supervisorConfigFromEnvironment(environment),
            ...(slack === undefined ? {} : { slack }),
            ...(voice === undefined ? {} : { voice }),
            sendPush: (userId, message) => identity.admin.sendPush(userId, message),
            isHubOwner: userId => identity.admin.ownerUserId() === userId,
            ...(autopilotCheckIn === undefined ? {} : { autopilot: { checkInMs: autopilotCheckIn } }),
            ...(watchStall === undefined ? {} : { watch: { stallMs: watchStall } }),
            onError: (error, context) => err(`Hub ${context} failed: ${error instanceof Error ? error.message : String(error)}`),
          })
        } catch (error) {
          identity.close()
          throw error
        }
        let info: Awaited<ReturnType<HubService['start']>>
        try {
          info = await service.start()
        } catch (error) {
          identity.close()
          throw error
        }
        // Registered after service.start() so it runs after the server and router have stopped.
        handle.registerShutdownHook(() => identity.close())
        if (identity.admin.ownerUserId() === undefined) {
          err('No Hub owner exists yet. Run `xerxes hub owner init --name <name>` on this machine, then `xerxes hub pair`.')
        }
        const status = service.status()
        out(JSON.stringify({ event: 'hub.listening', port: info.port, hostname: info.hostname, identity: status.identity, fail_closed: status.fail_closed, ...(status.message === undefined ? {} : { message: status.message }) }))
      } catch (error) {
        await handle.stop().catch(() => undefined)
        throw error
      }
      out(JSON.stringify({ event: 'hub.ready', ...handle.status() }))
      await handle.closed
      out(JSON.stringify({ event: 'hub.stopped' }))
      return 0
    }
    if ((command === 'start' || command === 'restart') && (!rest.length || (rest.length === 1 && rest[0] === '--json'))) {
      const result = await (command === 'start' ? startHub(lifecycle) : restartHub(lifecycle))
      // Keep Tailscale Serve proxying whenever a local Hub has a saved *.ts.net origin.
      if (options.lifecycle?.spawn === undefined) {
        const saved = await loadHubSettings(paths)
        const tsOrigin = baseEnvironment.XERXES_HUB_PUBLIC_ORIGINS?.split(',').map(part => part.trim()).find(Boolean) ?? saved.publicOrigin ?? null
        if (isTailscaleOrigin(tsOrigin)) {
          const envPortText = baseEnvironment.XERXES_HUB_PORT?.trim()
          const effectivePort = saved.port ?? (envPortText && /^\d{1,5}$/.test(envPortText) ? Number(envPortText) : DEFAULT_HUB_PORT)
          await ensureLocalTailscaleServe({ port: effectivePort, existingOrigin: tsOrigin, autoDetect: false, run: options.runCommand ?? spawnCommand }).catch(() => undefined)
        }
      }
      if (rest[0] === '--json') {
        out(JSON.stringify({ ok: true, already_running: result.alreadyRunning, running: true, ...result.status }))
      } else {
        out(`${result.alreadyRunning ? 'Hub already running.' : 'Hub started.'}\n${formatHubStatus(result.status)}`)
        if (result.logPath) out(`Log: ${result.logPath}`)
      }
      return 0
    }
    if (command === 'stop' && (!rest.length || (rest.length === 1 && rest[0] === '--json'))) {
      const result = await stopHub(lifecycle)
      if (rest[0] === '--json') {
        out(JSON.stringify({ ok: true, stopped: result.stopped, running: false }))
      } else {
        out(result.stopped ? 'Hub stopped. Workspace daemons were not stopped.' : 'Hub is not running; no process was signalled.')
      }
      return 0
    }
    if (command === 'status' && (!rest.length || (rest.length === 1 && rest[0] === '--json'))) {
      const status = await getHubStatus(lifecycle)
      out(rest[0] === '--json' ? JSON.stringify(status ? { running: true, ...status } : { running: false }, null, 2) : status ? formatHubStatus(status) : 'Xerxes Hub is not running.')
      return status ? 0 : 1
    }
    if (command === 'workspaces') {
      const [action = 'list', ...parameters] = rest
      const registry = new WorkspaceRegistry(paths.workspacesPath)
      const snapshot = await registry.load()
      if (action === 'list' && (!parameters.length || (parameters.length === 1 && parameters[0] === '--json'))) {
        if (parameters[0] === '--json') out(JSON.stringify(snapshot, null, 2))
        else out([`Hub workspaces (revision ${snapshot.revision})`, ...snapshot.workspaces.map(workspace => `${workspace.id} · ${workspace.label} · ${workspace.endpoint.kind} · ${workspace.projectDir}`), ...(snapshot.workspaces.length ? [] : ['No workspaces registered.'])].join('\n'))
        return 0
      }
      if (action === 'add-local') {
        // `--socket <path>` points at a daemon that does not use the per-project
        // socket (the desktop's global daemon, or a reverse SSH tunnel).
        const { socket: socketPath, rest } = takeSocket(parameters, 'the daemon socket path')
        const parsed = withLabel(rest, 1)
        const projectDir = resolve(parsed.values[0]!)
        const endpoint = { kind: 'local' as const, ...(socketPath === undefined ? {} : { socketPath: resolve(socketPath) }) }
        const label = parsed.label ?? (basename(projectDir) || projectDir)
        // Re-running `hub link` (or this command) for the same project and daemon updates
        // the existing entry instead of registering a duplicate.
        const existing = snapshot.workspaces.find(row => row.projectDir === projectDir && row.endpoint.kind === 'local'
          && (row.endpoint.socketPath ?? undefined) === endpoint.socketPath)
        if (existing) {
          const saved = await registry.update(existing.id, { label, connection: { autoConnect: true } }, snapshot.revision)
          out(JSON.stringify(saved.workspaces.find(row => row.id === existing.id), null, 2))
          return 0
        }
        // A workspace the operator adds by hand is meant to be used: connect it on start.
        const saved = await registry.add({
          label, projectDir, endpoint,
          connection: { autoConnect: true }, consent: { bootstrap: false, update: false },
        }, snapshot.revision)
        out(JSON.stringify(saved.workspaces.at(-1), null, 2))
        return 0
      }
      if (action === 'add-ssh') {
        // `--socket <remote-path>` may appear anywhere after the two positionals.
        const { socket: remoteSocketPath, rest } = takeSocket(parameters, 'the remote daemon socket path')
        const parsed = withLabel(rest, 2)
        const [sshAlias, projectDir] = parsed.values
        const saved = await registry.add({
          label: parsed.label ?? sshAlias, projectDir,
          endpoint: { kind: 'ssh', sshAlias, remoteProjectDir: projectDir, ...(remoteSocketPath === undefined ? {} : { remoteSocketPath }) },
          connection: { autoConnect: remoteSocketPath !== undefined }, consent: { bootstrap: false, update: false },
        }, snapshot.revision)
        if (remoteSocketPath === undefined) {
          err('No --socket given: this workspace stays "needs operator" until its remote daemon socket is registered (find it with `ls ~/.xerxes/daemon/*.sock` on the host).')
        }
        out(JSON.stringify(saved.workspaces.at(-1), null, 2))
        return 0
      }
      if (action === 'remove' && parameters.length === 1) {
        await registry.remove(parameters[0]!, snapshot.revision)
        out('Workspace removed. Its daemon was not stopped.')
        return 0
      }
      if (action === 'enroll' && (parameters.length === 1 || (parameters.length === 2 && parameters[1] === '--replace'))) {
        const workspace = snapshot.workspaces.find(row => row.id === parameters[0])
        if (!workspace) throw new Error(`No workspace with id ${JSON.stringify(parameters[0])}`)
        if (workspace.endpoint.kind !== 'local') {
          throw new Error('Enrolling an SSH workspace from the Hub is not supported yet: no remote daemon socket is registered for it. Run `xerxes hub workspaces enroll` against a local workspace on that host instead.')
        }
        const signer = await loadOrCreateHubSigner({ paths })
        const socketPath = workspace.endpoint.socketPath ?? daemonPaths(workspace.projectDir).socketPath
        // A plain local connection (no hub_auth): the daemon accepts hub.enroll only from such a caller.
        const client = new HubDaemonClient({ socketPath, projectDir: workspace.projectDir, retryBaseMs: 60_000, requestTimeoutMs: 10_000 })
        try {
          await client.connect()
          const result = await client.call('hub.enroll', {
            hub_id: signer.hubId, public_key_pem: signer.publicKeyPem, project_dirs: [workspace.projectDir],
            ...(parameters[1] === '--replace' ? { replace: true } : {}),
          })
          if (result.ok !== true) throw new Error(`The daemon refused enrollment: ${typeof result.error === 'string' ? result.error : 'unknown error'}`)
        } finally {
          client.close()
        }
        out(`Enrolled Hub ${signer.hubId} on ${workspace.label} (${workspace.projectDir}).\nKey fingerprint: ${signer.fingerprint}`)
        return 0
      }
      if (action === 'import-machines' && !parameters.length) {
        const saved = await registry.importMachines(snapshot.revision, paths.machinesPath)
        out(`Imported ${saved.workspaces.length - snapshot.workspaces.length} workspace(s). machines.json was not modified.`)
        return 0
      }
    }
    err(`Unknown or invalid Hub command.\n${HUB_HELP}`)
    return 1
  } catch (error) {
    err(`${error instanceof Error ? error.message : String(error)}\n${HUB_HELP}`)
    if (command === 'voice-models' && rest.includes('--json')) out(JSON.stringify({ error: 'invalid_request', reason: 'Invalid voice-models arguments.' }))
    return 1
  }
}
