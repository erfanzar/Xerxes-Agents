// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { mkdir, readFile } from 'node:fs/promises'
import { homedir, hostname, userInfo } from 'node:os'
import { basename, dirname, join, resolve } from 'node:path'
import { createInterface } from 'node:readline/promises'
import { version as packageVersion } from '../../package.json' with { type: 'json' }
import type { ProfileStore } from '../bridge/profiles.js'
import type { CommandRunner } from './commandRunner.js'
import type { HubLifecycleOptions, HubStatus } from './lifecycle.js'
import { hubPaths, type HubPaths } from './paths.js'
import type { HubService, HubServiceSupervisorConfig } from './service.js'
import type { HubSettings } from './settings.js'
import type { openSshTunnel } from './sshTunnel.js'
import type { VoiceRuntimeConfig } from './voice/config.js'
import type { HubVoiceModelStore } from './voice/modelStore.js'
import type { WorkspaceRegistry } from './workspaceRegistry.js'

export const HUB_HELP = `Usage: xerxes hub [command]

  setup [--name <owner>] [--port <n>] [--relay <https://...>] [--tailscale] [--local] [--no-service] [--no-pair]
                                   On the Hub machine: Tailscale HTTPS, E2EE Cloudflare relay (or both), owner, service and pairing link.
  local-init [--relay <https://...>] [--tailscale | --no-tailscale] [--name <owner>] [--machine <label>] [--port <n>] [--socket <path>] [--no-start] [--json]
                                   Idempotently bootstrap a local Hub (owner, local daemon enrollment, Tailscale/relay, detached start).
  tailscale enable | disable [--json]
                                   Enable or disable Tailscale Serve HTTPS proxying for this local Hub.
  relay status | enable <https://...> [--rotate] | disable | rotate [--json]
                                   Manage the E2EE Cloudflare Worker relay (standalone or dual mode with Tailscale).
  rc [--relay <https://...>] [--no-confirm] [--no-pair] [--rotate] [--local-relay]
                                   Zero-server Remote Control over an E2EE Cloudflare Worker relay (alias of \`xerxes rc\`).
  link <user@hub-host> [--machine <name>] [--remote-xerxes <cmd>] [--socket <daemon-socket>] [--no-service] [--json]
                                   Keep an SSH tunnel to the Hub, register this machine, and trust the Hub key on the local daemon.
  remote <user@hub-host> [--remote-xerxes <cmd>] <hub-args...>
                                   Run "xerxes hub <hub-args...>" on the Hub host over ssh
  trust (<user@hub-host> | --local) --socket <daemon-socket> [--json]
                                   Pin the Hub's signing key on the daemon behind that socket
  info [--json]                    Hub id, key fingerprint, public key and public origin
  machines list | sync-ssh | add-local <label> --socket <path> | add-route <id> ... | remove-route <id> ... | attach --socket <path> --label <label> | remove <id> [--json]
  run | start | stop | restart | status [--json]
  voice-models fetch [--tier standard|light|all] [--json] | status [--json]
  workspaces list [--json] | add-local <dir> [--socket <path>] [--label <label>] | add-ssh <alias> <remote-dir> --socket <remote-socket> [--label <label>] | remove <id> | import-machines | enroll <id> [--replace]
  owner init --name <name> | pair [--label <text>] [--no-confirm] | pair confirm <id> <code>
  devices list [--all] | devices revoke <device-id> | users list | users revoke <user-id>
  invite create --workspace <id> [--session <id>] --role <viewer|steer|operator> [--expires 24h] | audit verify

Environment: XERXES_HUB_HOST, XERXES_HUB_PORT, XERXES_HUB_PUBLIC_ORIGINS, XERXES_HUB_VAPID_SUBJECT,
XERXES_HUB_SUPERVISOR_PROFILE, XERXES_HUB_SUPERVISOR_MODEL, XERXES_HUB_SUPERVISOR_IDLE_MS,
XERXES_HUB_VOICE_ENABLED=true, XERXES_HUB_VOICE_STT_*, _TTS_*, _REALTIME_*, XERXES_VOICE_<STT|TTS|REALTIME>_API_KEY.
State: <XERXES_HOME>/hub (default: ~/.xerxes/hub). SSH aliases use the host's SSH config; never pass passwords or keys.
`

const IDENTITY_COMMANDS: ReadonlySet<string> = new Set(['owner', 'pair', 'devices', 'users', 'invite', 'audit'])
const DEFAULT_HUB_PORT_FALLBACK = 8737
const TAILSCALE_LOGIN_LINK = /https:\/\/login\.tailscale\.com\/\S+/
const REMOTE_DAEMON_SOCKET_PROBE = 'ls -t "$HOME/.xerxes/daemon/"global-*.sock 2>/dev/null | while IFS= read -r p; do [ -S "$p" ] && printf "%s\\n" "$p" && break; done'
const SSH_PROBE_OPTIONS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=6', '-o', 'StrictHostKeyChecking=yes', '-o', 'ControlMaster=no', '-o', 'ControlPath=none', '-o', 'ForwardAgent=no', '-o', 'ForwardX11=no', '-o', 'PermitLocalCommand=no'] as const
const SUPERVISOR_PROFILE_KEY = 'XERXES_HUB_SUPERVISOR_PROFILE', SUPERVISOR_MODEL_KEY = 'XERXES_HUB_SUPERVISOR_MODEL', SUPERVISOR_IDLE_KEY = 'XERXES_HUB_SUPERVISOR_IDLE_MS'

export function supervisorConfigFromEnvironment(environment: Record<string, string | undefined>, profiles?: Pick<ProfileStore, 'get'>): HubServiceSupervisorConfig {
  const profileName = environment[SUPERVISOR_PROFILE_KEY]?.trim(), model = environment[SUPERVISOR_MODEL_KEY]?.trim()
  if (!profileName && !model) return { kind: 'unconfigured' }
  const { SUPERVISOR_SETUP_HINT, createLlmModelPort } = require('./supervisor/index.js') as typeof import('./supervisor/index.js')
  if (!profileName || !model) return { kind: 'unconfigured', reason: `${SUPERVISOR_SETUP_HINT} Both ${SUPERVISOR_PROFILE_KEY} and ${SUPERVISOR_MODEL_KEY} are required.` }
  const store = profiles ?? new (require('../bridge/profiles.js') as typeof import('../bridge/profiles.js')).ProfileStore()
  const profile = store.get(profileName)
  if (!profile) return { kind: 'unconfigured', reason: `The supervisor provider profile ${JSON.stringify(profileName)} does not exist on this Hub machine. ${SUPERVISOR_SETUP_HINT}` }
  try {
    const { createLlmClient } = require('../llms/client.js') as typeof import('../llms/client.js')
    const { profileSessionOptions } = require('../auth/profileSessionOptions.js') as typeof import('../auth/profileSessionOptions.js')
    const { idleMsFromEnvironment } = require('./supervisor/idleWatchdog.js') as typeof import('./supervisor/idleWatchdog.js')
    const client = createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url }, profileSessionOptions(profile))
    const turnIdleMs = idleMsFromEnvironment(environment[SUPERVISOR_IDLE_KEY])
    return { kind: 'configured', model: createLlmModelPort(client, model), ...(turnIdleMs === undefined ? {} : { quotas: { turnIdleMs } }) }
  } catch (e) { return { kind: 'unconfigured', reason: `The supervisor model could not be created: ${errText(e)}` } }
}

export interface HubCliOptions {
  readonly paths?: HubPaths; readonly lifecycle?: HubLifecycleOptions; readonly stdout?: (line: string) => void; readonly stderr?: (line: string) => void
  readonly voiceModels?: HubVoiceModelStore; readonly runCommand?: CommandRunner
  readonly enrollLocal?: (input: { readonly socketPath: string; readonly hubId: string; readonly publicKeyPem: string }) => Promise<void>
  readonly openTunnel?: typeof openSshTunnel
}
export interface SyncedSshMachine { readonly machine_id: string; readonly label: string; readonly target: string; readonly remote_socket: string; readonly created: boolean; readonly enrolled: boolean }
export interface SkippedSshMachine { readonly label: string; readonly target: string; readonly reason: string }
export interface SyncSshMachinesResult { readonly total_saved: number; readonly synced_count: number; readonly synced: readonly SyncedSshMachine[]; readonly skipped: readonly SkippedSshMachine[] }

const errText = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const sshBin = (): string => Bun.which('ssh') ?? '/usr/bin/ssh'
const firstPublicOrigin = (env: Record<string, string | undefined>, saved?: HubSettings): string | null =>
  env.XERXES_HUB_PUBLIC_ORIGINS?.split(',').map(p => p.trim()).find(Boolean) ?? saved?.publicOrigin ?? null
const effectivePortOf = (env: Record<string, string | undefined>, saved: HubSettings, explicit?: number): number => {
  const envPort = env.XERXES_HUB_PORT?.trim()
  return explicit ?? saved.port ?? (envPort && /^\d{1,5}$/.test(envPort) ? Number(envPort) : DEFAULT_HUB_PORT_FALLBACK)
}
const parsePort = (portText: string | undefined): number | undefined => {
  if (portText === undefined) return undefined
  const port = Number(portText)
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('--port must be an integer from 1 to 65535')
  return port
}
const isTailscaleOrigin = (origin: string | null | undefined): origin is string => {
  if (!origin) return false
  try { return /\.ts\.net$/i.test(new URL(origin).hostname) } catch { return false }
}

function parseFlags(args: readonly string[], valued: ReadonlySet<string>): { positional: string[]; values: Map<string, string[]>; flags: Set<string>; one(name: string): string | undefined } {
  const positional: string[] = [], values = new Map<string, string[]>(), flags = new Set<string>()
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!
    if (!arg.startsWith('--')) { positional.push(arg); continue }
    const name = arg.slice(2)
    if (valued.has(name)) {
      const value = args[++i]
      if (value === undefined || value.startsWith('--')) throw new Error(`--${name} needs a value`)
      values.set(name, [...(values.get(name) ?? []), value])
    } else flags.add(name)
  }
  return { positional, values, flags, one: (name: string) => values.get(name)?.at(-1) }
}

function takeSocket(args: readonly string[], what: string): { socket: string | undefined; rest: readonly string[] } {
  const idx = args.indexOf('--socket')
  if (idx < 0) return { socket: undefined, rest: args }
  const socket = args[idx + 1]
  if (!socket || socket.startsWith('--')) throw new Error(`--socket needs ${what}`)
  return { socket, rest: [...args.slice(0, idx), ...args.slice(idx + 2)] }
}

function withLabel(args: readonly string[], required: number): { values: readonly string[]; label?: string } {
  if (args.length === required) return { values: args }
  if (args.length === required + 2 && args[required] === '--label' && args[required + 1]?.trim()) return { values: args.slice(0, required), label: args[required + 1]! }
  throw new Error('Invalid workspace arguments')
}

export const formatHubStatus = (status: HubStatus): string => [
  `Xerxes Hub ${status.version} · running (pid ${status.pid})`,
  `Started: ${status.started_at} · ${status.hostname}`,
  `Listeners: control ready · HTTP ${status.listeners.http ? 'ready' : 'not listening'}`,
  `Workspaces: ${status.workspaces.length}`, ...status.workspaces.map(w => `  ${w.id} · ${w.health}`),
].join('\n')

export async function daemonProjects(socketPath: string, timeoutMs = 8000): Promise<string[]> {
  return new Promise<string[]>((resolveProjects, reject) => {
    let buffer = '', done = false, socket: Bun.Socket<undefined> | undefined
    const finish = (error: Error | undefined, value: string[] = []): void => {
      if (done) return
      done = true; clearTimeout(timer); try { socket?.end() } catch { /* closed */ }
      if (error) reject(error); else resolveProjects(value)
    }
    const timer = setTimeout(() => finish(new Error(`The daemon at ${socketPath} did not answer`)), timeoutMs)
    Bun.connect({ unix: socketPath, socket: {
      data(_s, bytes) {
        buffer += bytes.toString()
        const nl = buffer.indexOf('\n')
        if (nl < 0) return
        try {
          const frame = JSON.parse(buffer.slice(0, nl)) as { result?: { sessions?: unknown } }
          const rows = Array.isArray(frame.result?.sessions) ? frame.result.sessions : []
          const dirs = rows.flatMap(r => (r !== null && typeof r === 'object' && typeof (r as { cwd?: unknown }).cwd === 'string' ? [(r as { cwd: string }).cwd] : []))
          finish(undefined, [...new Set(dirs.filter(d => d.startsWith('/')))].sort())
        } catch (e) { finish(e instanceof Error ? e : new Error(String(e))) }
      },
      error(_s, e) { finish(e) }, close() { finish(new Error(`The daemon at ${socketPath} closed the connection`)) },
    } }).then(c => { socket = c; c.write(JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'session.active_list', params: { history_limit: 0 } }) + '\n') }, e => finish(e instanceof Error ? e : new Error(String(e))))
  })
}

export async function enrollOnLocalDaemon(input: { readonly socketPath: string; readonly hubId: string; readonly publicKeyPem: string }): Promise<void> {
  const { HubDaemonClient } = await import('./daemonClient.js')
  // Connecting opens this folder as a project, so never use the one the Hub happened to start in.
  const client = new HubDaemonClient({ socketPath: input.socketPath, projectDir: '/', retryBaseMs: 60_000, requestTimeoutMs: 10_000 })
  try {
    await client.connect()
    const res = await client.call('hub.enroll', { hub_id: input.hubId, public_key_pem: input.publicKeyPem, all_projects: true, replace: true })
    if (res.ok !== true) throw new Error(typeof res.error === 'string' ? res.error : 'unknown error')
  } finally { client.close() }
}

async function askLine(question: string): Promise<string | undefined> {
  const prompt = createInterface({ input: process.stdin, output: process.stdout })
  try { return await prompt.question(question) } catch { return undefined } finally { prompt.close() }
}

async function syncSavedSshMachines(input: {
  readonly paths: HubPaths; readonly registry: WorkspaceRegistry; readonly run: CommandRunner
  readonly enrollLocal: (args: { readonly socketPath: string; readonly hubId: string; readonly publicKeyPem: string }) => Promise<void>
  readonly openTunnel: typeof openSshTunnel
  /** SSH targets that need nothing. */
  readonly skip?: ReadonlySet<string>
}): Promise<SyncSshMachinesResult> {
  const empty: SyncSshMachinesResult = { total_saved: 0, synced_count: 0, synced: [], skipped: [] }
  let parsed: unknown
  try { const raw = await readFile(input.paths.machinesPath, 'utf8'); if (Buffer.byteLength(raw) > 1024 * 1024) return empty; parsed = JSON.parse(raw) } catch { return empty }
  const list = parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as { machines?: unknown }).machines : undefined
  if (!Array.isArray(list)) return empty
  const { isSshTarget, sshDestination } = await import('../daemon/sshTarget.js')
  const seen = new Set<string>(), saved: Array<{ readonly label: string; readonly target: string }> = []
  for (const row of list.slice(0, 100)) {
    if (!row || typeof row !== 'object' || Array.isArray(row)) continue
    const rec = row as Record<string, unknown>, alias = typeof rec.alias === 'string' ? rec.alias.trim() : '', target = typeof rec.target === 'string' ? rec.target.trim() : ''
    if (alias && target && isSshTarget(target) && !seen.has(target) && input.skip?.has(target) !== true) { seen.add(target); saved.push({ label: alias.slice(0, 200), target }) }
  }
  if (saved.length === 0) return empty
  const { loadOrCreateHubSigner } = await import('./signer.js')
  const ssh = sshBin(), signer = await loadOrCreateHubSigner({ paths: input.paths })
  const probes = await Promise.all(saved.map(async machine => {
    try {
      const r = await input.run([ssh, ...SSH_PROBE_OPTIONS, '--', sshDestination(machine.target), REMOTE_DAEMON_SOCKET_PROBE], { timeoutMs: 10_000 })
      if (r.timedOut) return { machine, socket: undefined, reason: 'timed out over SSH' }
      if (r.code !== 0) return { machine, socket: undefined, reason: r.stderr.split('\n').map(l => l.trim()).find(Boolean)?.slice(0, 160) || `SSH exited ${r.code}` }
      const socket = r.stdout.split('\n').map(l => l.trim()).filter(Boolean).reverse().find(c => c.startsWith('/') && c.endsWith('.sock') && !/[\s:\0\r\n]/.test(c) && c.length <= 4096)
      return socket ? { machine, socket, reason: undefined } : { machine, socket: undefined, reason: 'no running Xerxes daemon socket found' }
    } catch (e) { return { machine, socket: undefined, reason: errText(e).slice(0, 160) } }
  }))
  const synced: SyncedSshMachine[] = [], skipped: SkippedSshMachine[] = []
  for (const probe of probes) {
    if (!probe.socket) { skipped.push({ label: probe.machine.label, target: probe.machine.target, reason: probe.reason ?? 'unreachable' }); continue }
    const savedMachine = await input.registry.upsertSshMachine({ label: probe.machine.label, sshAlias: probe.machine.target, remoteSocketPath: probe.socket })
    let enrolled = false
    try {
      const tunnel = await input.openTunnel({ sshAlias: probe.machine.target, remoteSocketPath: probe.socket, startupTimeoutMs: 8_000 })
      try { await input.enrollLocal({ socketPath: tunnel.socketPath, hubId: signer.hubId, publicKeyPem: signer.publicKeyPem }); enrolled = true }
      finally { await Promise.resolve(tunnel.close()).catch(() => undefined) }
    } catch { /* keep read-only */ }
    synced.push({ machine_id: savedMachine.id, label: probe.machine.label, target: probe.machine.target, remote_socket: probe.socket, created: savedMachine.created, enrolled })
  }
  return { total_saved: saved.length, synced_count: synced.length, synced, skipped }
}

async function ensureLocalTailscaleServe(input: {
  readonly port: number; readonly existingOrigin: string | null; readonly autoDetect: boolean; readonly run: CommandRunner
}): Promise<{ readonly origin: string | null; readonly active: boolean; readonly approvalUrl?: string; readonly error?: string }> {
  const { parseTailscaleStatus, resolveTailscaleCli } = await import('./hubSetup.js')
  const tailscale = resolveTailscaleCli(process.platform)
  let origin = input.existingOrigin
  if (origin === null && input.autoDetect) {
    try {
      const s = await input.run([tailscale, 'status', '--json'], { timeoutMs: 5_000 })
      if (s.code === 0 && !s.timedOut && s.stdout.trim()) {
        const p = parseTailscaleStatus(s.stdout)
        if (p.backendState === 'Running' && p.dnsName) origin = `https://${p.dnsName}`
      }
    } catch { return { origin: null, active: false } }
  }
  if (!isTailscaleOrigin(origin)) return { origin, active: false }
  try {
    const serve = await input.run([tailscale, 'serve', '--bg', '--https=443', `http://127.0.0.1:${input.port}`], { timeoutMs: 15_000 })
    const output = `${serve.stdout}\n${serve.stderr}`.trim()
    if (serve.code === 0 && !serve.timedOut && !/not enabled/i.test(output)) return { origin, active: true }
    const approvalUrl = TAILSCALE_LOGIN_LINK.exec(output)?.[0], first = output.split('\n').map(l => l.trim()).find(Boolean)
    return { origin, active: false, ...(approvalUrl ? { approvalUrl } : {}), error: approvalUrl ? 'Tailscale Serve needs a one-time approval in your browser.' : (first ?? 'Tailscale Serve could not be started.') }
  } catch (e) { return { origin, active: false, error: errText(e) } }
}

interface CliCtx {
  readonly paths: HubPaths; readonly options: HubCliOptions; readonly lifecycle: HubLifecycleOptions & { readonly paths: HubPaths }
  readonly baseEnvironment: Record<string, string | undefined>; readonly executable: string; readonly scriptPath: string
  readonly out: (line: string) => void; readonly err: (line: string) => void
}

async function cmdSetup(ctx: CliCtx, rest: readonly string[]): Promise<number> {
  const p = parseFlags(rest, new Set(['name', 'port', 'relay', 'socket', 'machine']))
  if (p.positional.length) throw new Error(`Unexpected argument: ${p.positional[0]}`)
  const port = parsePort(p.one('port')), name = p.one('name'), relayOrigin = p.one('relay')
  const [{ resolveTailscaleCli, runHubSetup }, { realSleep, spawnCommand }] = await Promise.all([import('./hubSetup.js'), import('./commandRunner.js')])
  await runHubSetup({
    paths: ctx.paths, environment: ctx.baseEnvironment, executable: ctx.executable, scriptPath: ctx.scriptPath,
    ...(name ? { ownerName: name } : {}), ...(port !== undefined ? { port } : {}), ...(relayOrigin ? { relayOrigin } : {}),
    tailscale: p.flags.has('tailscale') ? true : relayOrigin === undefined, service: !p.flags.has('no-service'), pair: !p.flags.has('no-pair'),
  }, {
    platform: process.platform, home: homedir(), run: spawnCommand, sleep: realSleep, uid: process.getuid?.() ?? 0, user: userInfo().username,
    tailscale: resolveTailscaleCli(process.platform),
    fetchHealth: async t => { try { return (await fetch(`http://127.0.0.1:${t}/healthz`, { signal: AbortSignal.timeout(2000) })).status === 200 } catch { return false } },
    ...(process.stdin.isTTY ? { ask: askLine } : {}), out: ctx.out, err: ctx.err,
  })
  if (p.flags.has('local')) {
    const [{ daemonPaths }, { WorkspaceRegistry }, { loadOrCreateHubSigner }] = await Promise.all([import('../daemon/paths.js'), import('./workspaceRegistry.js'), import('./signer.js')])
    const localSocket = resolve(p.one('socket') ?? daemonPaths(process.cwd(), ctx.baseEnvironment).socketPath)
    const machineLabel = p.one('machine')?.trim() || hostname().split('.')[0] || 'This machine'
    const savedMachine = await new WorkspaceRegistry(ctx.paths.workspacesPath).upsertMachine({ label: machineLabel, socketPath: localSocket })
    ctx.out(`Registered local machine "${machineLabel}" (${savedMachine.id}) -> ${localSocket}.`)
    if (existsSync(localSocket)) {
      const signer = await loadOrCreateHubSigner({ paths: ctx.paths })
      await enrollOnLocalDaemon({ socketPath: localSocket, hubId: signer.hubId, publicKeyPem: signer.publicKeyPem })
      ctx.out(`Enrolled Hub ${signer.hubId} on local daemon for all projects.`)
    } else ctx.out(`Note: local daemon socket ${localSocket} is not running yet; start Xerxes and run \`xerxes hub workspaces enroll\` or re-run with --local once running.`)
  }
  return 0
}

async function cmdLocalInit(ctx: CliCtx, rest: readonly string[]): Promise<number> {
  const p = parseFlags(rest, new Set(['relay', 'name', 'machine', 'port', 'socket']))
  if (p.positional.length) throw new Error(`Unexpected argument: ${p.positional[0]}`)
  const json = p.flags.has('json'), port = parsePort(p.one('port')), relayArg = p.one('relay'), rotate = p.flags.has('rotate'), skipStart = p.flags.has('no-start')
  const [{ loadHubSettings, saveHubSettings, settingsEnvironment }, { loadOrCreateRelayCredentials, loadRelayCredentials }, { loadOrCreateHubSigner }, { createHubIdentity }, { WorkspaceRegistry }, { daemonPaths }, { getHubStatus, restartHub, startHub }, { spawnCommand }, { openSshTunnel }] = await Promise.all([
    import('./settings.js'), import('./relayState.js'), import('./signer.js'), import('./identity/index.js'), import('./workspaceRegistry.js'),
    import('../daemon/paths.js'), import('./lifecycle.js'), import('./commandRunner.js'), import('./sshTunnel.js'),
  ])
  const saved = await loadHubSettings(ctx.paths), newCreds = relayArg ? await loadOrCreateRelayCredentials(ctx.paths, relayArg, { rotate }) : undefined
  const rawEnv = ctx.options.lifecycle?.environment ?? process.env
  const preEnv = settingsEnvironment(rawEnv, { ...saved, ...(port !== undefined ? { port } : {}), ...(newCreds ? { relayOrigin: newCreds.relayOrigin } : {}) })
  const effectivePort = effectivePortOf(preEnv, saved, port), existingTs = firstPublicOrigin(preEnv, saved)
  let tailscaleOrigin: string | null = existingTs, tailscaleServeActive = false, tailscaleApprovalUrl: string | undefined, tailscaleServeError: string | undefined
  if (!skipStart && !p.flags.has('no-tailscale')) {
    const autoDetect = p.flags.has('tailscale') || (existingTs === null && !relayArg && !saved.relayOrigin)
    if (autoDetect || isTailscaleOrigin(existingTs)) {
      const ts = await ensureLocalTailscaleServe({ port: effectivePort, existingOrigin: existingTs, autoDetect, run: ctx.options.runCommand ?? spawnCommand })
      if (ts.origin !== null && (ts.active || existingTs !== null || p.flags.has('tailscale'))) tailscaleOrigin = ts.origin
      tailscaleServeActive = ts.active; tailscaleApprovalUrl = ts.approvalUrl; tailscaleServeError = ts.error
    }
  }
  const nextSettings = {
    ...saved, ...(port !== undefined ? { port } : {}), ...(newCreds ? { relayOrigin: newCreds.relayOrigin } : {}),
    ...(tailscaleOrigin !== null && saved.publicOrigin !== tailscaleOrigin && isTailscaleOrigin(tailscaleOrigin) ? { publicOrigin: tailscaleOrigin } : {}),
  }
  const settingsChanged = nextSettings.port !== saved.port || nextSettings.relayOrigin !== saved.relayOrigin || nextSettings.publicOrigin !== saved.publicOrigin || rotate
  if (nextSettings.port !== saved.port || nextSettings.relayOrigin !== saved.relayOrigin || nextSettings.publicOrigin !== saved.publicOrigin) await saveHubSettings(ctx.paths, nextSettings)
  const nextEnv = settingsEnvironment(rawEnv, nextSettings), activeRelayOrigin = nextEnv.XERXES_HUB_RELAY_ORIGIN?.trim() || nextSettings.relayOrigin || null
  const signer = await loadOrCreateHubSigner({ paths: ctx.paths }), identityOrigin = tailscaleOrigin ?? activeRelayOrigin ?? undefined
  const identity = await createHubIdentity({ paths: ctx.paths, signerFingerprint: signer.fingerprint, ...(identityOrigin ? { publicOrigin: identityOrigin } : {}), revocationPollMs: 0 })
  try { if (identity.admin.ownerUserId() === undefined) identity.admin.bootstrapOwner({ name: p.one('name')?.trim() || userInfo().username || 'Owner' }) } finally { identity.close() }
  const localSocket = resolve(p.one('socket') ?? daemonPaths(process.cwd(), nextEnv).socketPath)
  const machineLabel = p.one('machine')?.trim() || hostname().split('.')[0] || 'This machine'
  const registry = new WorkspaceRegistry(ctx.paths.workspacesPath), savedMachine = await registry.upsertMachine({ label: machineLabel, socketPath: localSocket })
  const enrollLocal = ctx.options.enrollLocal ?? enrollOnLocalDaemon
  let enrolled = false, enrollError: string | undefined, syncedSshMachines = 0
  if (existsSync(localSocket)) { try { await enrollLocal({ socketPath: localSocket, hubId: signer.hubId, publicKeyPem: signer.publicKeyPem }); enrolled = true } catch (e) { enrollError = errText(e) } }
  if (!skipStart && !p.flags.has('no-ssh') && existsSync(ctx.paths.machinesPath)) {
    syncedSshMachines = (await syncSavedSshMachines({ paths: ctx.paths, registry, run: ctx.options.runCommand ?? spawnCommand, enrollLocal, openTunnel: ctx.options.openTunnel ?? openSshTunnel }).catch(() => undefined))?.synced_count ?? 0
  }
  const nextLifecycle = { ...ctx.lifecycle, environment: nextEnv }
  let running = (await getHubStatus(nextLifecycle)) !== null
  if (!skipStart) { if (running && settingsChanged) await restartHub(nextLifecycle); else if (!running) await startHub(nextLifecycle); running = (await getHubStatus(nextLifecycle)) !== null }
  const finalCreds = activeRelayOrigin ? await loadRelayCredentials(ctx.paths) : undefined
  const payload = {
    hub_id: signer.hubId, fingerprint: signer.fingerprint, version: packageVersion, local_origin: `http://127.0.0.1:${effectivePort}`, port: effectivePort,
    public_origin: tailscaleOrigin, relay_origin: activeRelayOrigin, room_id: finalCreds?.roomId ?? null, dual_mode: activeRelayOrigin !== null && tailscaleOrigin !== null,
    machine_id: savedMachine.id, enrolled, synced_ssh_machines: syncedSshMachines, tailscale_serve_active: tailscaleServeActive,
    ...(enrollError ? { enroll_error: enrollError } : {}), ...(tailscaleApprovalUrl ? { tailscale_approval_url: tailscaleApprovalUrl } : {}),
    ...(tailscaleServeError ? { tailscale_serve_error: tailscaleServeError } : {}), running,
  }
  ctx.out(json ? JSON.stringify(payload) : [
    `Local Hub ${payload.hub_id} (${payload.running ? 'running' : 'stopped'}) at ${payload.local_origin}`,
    `Machine: ${machineLabel} (${payload.machine_id})${payload.enrolled ? ' · enrolled' : ''}`,
    ...(syncedSshMachines > 0 ? [`Remote SSH machines synced: ${syncedSshMachines}`] : []),
    ...(payload.relay_origin ? [`E2EE Relay: ${payload.relay_origin} (room ${payload.room_id ?? 'pending'})`] : []),
    ...(payload.public_origin ? [`Tailscale origin: ${payload.public_origin}${tailscaleServeActive ? ' (Serve active)' : ''}`] : []),
    ...(tailscaleApprovalUrl ? [`Approve Tailscale Serve once: ${tailscaleApprovalUrl}`] : []),
    ...(tailscaleServeError && !tailscaleApprovalUrl ? [`Tailscale Serve note: ${tailscaleServeError}`] : []),
  ].join('\n'))
  return 0
}

async function cmdTailscale(ctx: CliCtx, rest: readonly string[]): Promise<number> {
  const [action = 'status', ...parameters] = rest, p = parseFlags(parameters, new Set()), json = p.flags.has('json')
  const [{ loadHubSettings, saveHubSettings }, { spawnCommand }, { resolveTailscaleCli }] = await Promise.all([import('./settings.js'), import('./commandRunner.js'), import('./hubSetup.js')])
  const saved = await loadHubSettings(ctx.paths), runner = ctx.options.runCommand ?? spawnCommand
  if (action === 'enable' && !p.positional.length) {
    const r = await ensureLocalTailscaleServe({ port: effectivePortOf(ctx.baseEnvironment, saved), existingOrigin: null, autoDetect: true, run: runner })
    if (r.origin === null) { const msg = r.error ?? 'Tailscale is not installed or not signed in on this computer.'; if (json) ctx.out(JSON.stringify({ error: msg })); else ctx.err(msg); return 1 }
    await saveHubSettings(ctx.paths, { ...saved, publicOrigin: r.origin })
    const payload = { enabled: true, tailscale_origin: r.origin, active: r.active, relay_origin: saved.relayOrigin ?? null, dual_mode: saved.relayOrigin !== undefined, ...(r.approvalUrl ? { approval_url: r.approvalUrl } : {}), ...(r.error ? { error: r.error } : {}) }
    ctx.out(json ? JSON.stringify(payload) : [`Tailscale origin: ${r.origin}${r.active ? ' (Serve active)' : ''}`, ...(r.approvalUrl ? [`Approve Tailscale Serve once: ${r.approvalUrl}`] : r.error ? [`Note: ${r.error}`] : [])].join('\n'))
    return 0
  }
  if (action === 'disable' && !p.positional.length) {
    await runner([resolveTailscaleCli(process.platform), 'serve', '--https=443', 'off'], { timeoutMs: 10_000 }).catch(() => undefined)
    const { publicOrigin: _rm, ...restSettings } = saved
    await saveHubSettings(ctx.paths, restSettings)
    ctx.out(json ? JSON.stringify({ enabled: false, tailscale_origin: null, active: false, relay_origin: saved.relayOrigin ?? null, dual_mode: false }) : 'Disabled Tailscale Serve for this Hub (E2EE relay settings were not changed).')
    return 0
  }
  throw new Error('usage: xerxes hub tailscale enable | disable [--json]')
}

async function cmdRelay(ctx: CliCtx, rest: readonly string[]): Promise<number> {
  const [action = 'status', ...parameters] = rest, p = parseFlags(parameters, new Set()), json = p.flags.has('json')
  const [{ loadHubSettings, saveHubSettings }, { loadOrCreateRelayCredentials, loadRelayCredentials }] = await Promise.all([import('./settings.js'), import('./relayState.js')])
  const saved = await loadHubSettings(ctx.paths)
  if (action === 'status' && !p.positional.length) {
    const creds = await loadRelayCredentials(ctx.paths), activeOrigin = ctx.baseEnvironment.XERXES_HUB_RELAY_ORIGIN?.trim() || saved.relayOrigin || null, tsOrigin = firstPublicOrigin(ctx.baseEnvironment, saved)
    const payload = { enabled: activeOrigin !== null, relay_origin: activeOrigin, room_id: creds?.roomId ?? null, tailscale_origin: tsOrigin, dual_mode: activeOrigin !== null && tsOrigin !== null }
    ctx.out(json ? JSON.stringify(payload) : [
      `E2EE Relay: ${payload.enabled ? `enabled (${payload.relay_origin})` : 'disabled'}`, ...(payload.room_id ? [`Room: ${payload.room_id}`] : []),
      `Tailscale / direct origin: ${payload.tailscale_origin ?? 'not configured'}`, ...(payload.dual_mode ? ['Mode: dual (both Tailscale and E2EE Cloudflare relay active)'] : []),
    ].join('\n'))
    return 0
  }
  if (action === 'enable' && p.positional.length === 1) {
    const creds = await loadOrCreateRelayCredentials(ctx.paths, p.positional[0]!, { rotate: p.flags.has('rotate') })
    await saveHubSettings(ctx.paths, { ...saved, relayOrigin: creds.relayOrigin })
    ctx.out(json ? JSON.stringify({ enabled: true, relay_origin: creds.relayOrigin, room_id: creds.roomId, tailscale_origin: saved.publicOrigin ?? null }) : [
      `Enabled E2EE relay ${creds.relayOrigin} (room ${creds.roomId}).`, ...(saved.publicOrigin ? [`Dual mode: Tailscale (${saved.publicOrigin}) remains active too.`] : []),
      'Restart a running Hub (`xerxes hub restart`) to apply, then run `xerxes hub pair --relay`.',
    ].join('\n'))
    return 0
  }
  if (action === 'disable' && !p.positional.length) {
    const { relayOrigin: _rm, ...restSettings } = saved
    await saveHubSettings(ctx.paths, restSettings)
    ctx.out(json ? JSON.stringify({ enabled: false, tailscale_origin: saved.publicOrigin ?? null }) : 'Disabled E2EE relay in settings.json (Tailscale settings were not changed). Restart a running Hub (`xerxes hub restart`) to apply.')
    return 0
  }
  if (action === 'rotate' && !p.positional.length) {
    const targetOrigin = saved.relayOrigin ?? (await loadRelayCredentials(ctx.paths))?.relayOrigin
    if (!targetOrigin) throw new Error('No E2EE relay is configured yet. Run `xerxes hub relay enable https://...` first.')
    const creds = await loadOrCreateRelayCredentials(ctx.paths, targetOrigin, { rotate: true })
    ctx.out(json ? JSON.stringify({ rotated: true, relay_origin: creds.relayOrigin, room_id: creds.roomId }) : `Rotated E2EE relay credentials (new room ${creds.roomId}). Restart the Hub and re-pair phones with \`xerxes hub pair --relay\`.`)
    return 0
  }
  throw new Error('usage: xerxes hub relay status | enable <https://...> [--rotate] | disable | rotate [--json]')
}

async function cmdLink(ctx: CliCtx, rest: readonly string[]): Promise<number> {
  const p = parseFlags(rest, new Set(['project', 'machine', 'remote-xerxes', 'socket']))
  if (p.positional.length !== 1) throw new Error('usage: xerxes hub link <user@hub-host> [--machine <name>] [--socket <path>] [--json]')
  const json = p.flags.has('json'), progress = json ? ctx.err : ctx.out
  if (p.values.has('project')) progress('Note: --project is no longer needed (the Hub discovers this machine\'s projects) and is ignored.')
  const [{ runHubLink, slug }, { daemonPaths }, { realSleep, spawnCommand }] = await Promise.all([import('./hubLink.js'), import('../daemon/paths.js'), import('./commandRunner.js')])
  const target = p.positional[0]!, machine = p.one('machine'), remoteXerxes = p.one('remote-xerxes')
  const r = await runHubLink({
    target, localSocket: resolve(p.one('socket') ?? daemonPaths(process.cwd(), ctx.baseEnvironment).socketPath),
    executable: ctx.executable, scriptPath: ctx.scriptPath, environment: ctx.baseEnvironment, logPath: join(ctx.paths.logsDir, `link-${slug(target)}.log`),
    ...(machine ? { machine } : {}), ...(remoteXerxes ? { remoteXerxes } : {}), service: !p.flags.has('no-service'),
  }, { platform: process.platform, home: homedir(), run: spawnCommand, sleep: realSleep, uid: process.getuid?.() ?? 0, user: userInfo().username, ssh: sshBin(), hostname: hostname(), socketExists: existsSync, out: progress, enrollLocal: enrollOnLocalDaemon })
  if (json) ctx.out(JSON.stringify({ machine_id: r.machineId, remote_socket: r.remoteSocket, ...(r.servicePath ? { service_path: r.servicePath } : {}), enrolled: true }))
  return 0
}

async function cmdTrust(ctx: CliCtx, rest: readonly string[]): Promise<number> {
  const p = parseFlags(rest, new Set(['socket', 'remote-xerxes'])), socket = p.one('socket'), enrollLocal = ctx.options.enrollLocal ?? enrollOnLocalDaemon
  if (p.flags.has('local') && !p.positional.length && socket) {
    const socketPath = resolve(socket)
    if (!existsSync(socketPath)) throw new Error(`No Xerxes daemon is listening at ${socketPath}.`)
    const signer = await (await import('./signer.js')).loadOrCreateHubSigner({ paths: ctx.paths })
    await enrollLocal({ socketPath, hubId: signer.hubId, publicKeyPem: signer.publicKeyPem })
    ctx.out(p.flags.has('json') ? JSON.stringify({ hub_id: signer.hubId, enrolled: true }) : `Hub ${signer.hubId} is trusted by the daemon at ${socketPath}.`)
    return 0
  }
  if (p.positional.length !== 1 || !socket) throw new Error('usage: xerxes hub trust (<user@hub-host> | --local) --socket <daemon-socket> [--json]')
  const [{ runHubTrust }, { spawnCommand }] = await Promise.all([import('./hubLink.js'), import('./commandRunner.js')])
  const remoteXerxes = p.one('remote-xerxes'), socketPath = resolve(socket)
  const r = await runHubTrust({ target: p.positional[0]!, socketPath, ...(remoteXerxes ? { remoteXerxes } : {}) }, { ssh: sshBin(), run: ctx.options.runCommand ?? spawnCommand, socketExists: existsSync, enrollLocal })
  ctx.out(p.flags.has('json') ? JSON.stringify({ hub_id: r.hubId, enrolled: true }) : `Hub ${r.hubId} is trusted by the daemon at ${socketPath}.`)
  return 0
}

async function cmdRemote(ctx: CliCtx, rest: readonly string[]): Promise<number> {
  const args = [...rest]; let remoteXerxes: string | undefined
  const take = (): void => { if (args[0] !== '--remote-xerxes') return; const v = args[1]; if (!v || v.startsWith('--')) throw new Error('--remote-xerxes needs a command'); remoteXerxes = v; args.splice(0, 2) }
  take(); const target = args.shift(); if (!target) throw new Error('usage: xerxes hub remote <user@hub-host> [--remote-xerxes <cmd>] <hub-args...>'); take()
  const [{ runHubRemote }, { spawnCommand }] = await Promise.all([import('./hubLink.js'), import('./commandRunner.js')])
  const r = await runHubRemote({ ssh: sshBin(), target, args, ...(remoteXerxes ? { remoteXerxes } : {}) }, spawnCommand)
  if (r.stdout) ctx.out(r.stdout.replace(/\n$/, '')); if (r.stderr) ctx.err(r.stderr.replace(/\n$/, ''))
  if (r.timedOut) { ctx.err('The remote command timed out.'); return 124 }
  return r.code
}

async function cmdVoiceModels(ctx: CliCtx, rest: readonly string[]): Promise<number> {
  const [action, ...parameters] = rest, p = parseFlags(parameters, new Set(['tier']))
  if ((action !== 'fetch' && action !== 'status') || p.positional.length || [...p.flags].some(f => f !== 'json') || (action === 'status' && p.values.has('tier')) || (p.values.get('tier')?.length ?? 0) > 1) {
    throw new Error('usage: xerxes hub voice-models fetch [--tier standard|light|all] [--json] | status [--json]')
  }
  const tier = p.values.get('tier')?.[0] ?? 'standard'
  if (tier !== 'standard' && tier !== 'light' && tier !== 'all') throw new Error('--tier must be standard, light or all')
  const { HubVoiceModelStore, VoiceModelsUnavailable } = await import('./voice/modelStore.js')
  const models = ctx.options.voiceModels ?? new HubVoiceModelStore({ stateDir: ctx.paths.stateDir, environment: ctx.baseEnvironment, onError: e => ctx.err(`Voice model download failed: ${String(e.cause)}`) })
  try {
    let fetched = 0
    if (action === 'fetch') {
      if (!models.enabled) throw new VoiceModelsUnavailable('Model downloads are disabled.')
      for (const resolved of models.files(tier)) { ctx.err(`Verifying ${resolved.id}: ${resolved.file.path} (${resolved.file.size} bytes)`); await models.get(resolved); fetched += 1 }
    }
    const status = await models.status(), result = action === 'fetch' ? { ok: true, tier, files: fetched, ...status } : status
    ctx.out(p.flags.has('json') ? JSON.stringify(result) : [`On-phone voice models: ${status.enabled ? 'enabled' : 'disabled'}`, ...Object.entries(status.tiers).map(([n, r]) => `${n}: ${r.bytes} bytes · ${r.ready ? 'ready' : 'not downloaded'}`)].join('\n'))
    return 0
  } catch (e) {
    const reason = e instanceof VoiceModelsUnavailable ? e.reason : 'Model storage or download failed.'
    ctx.err(reason); if (p.flags.has('json')) ctx.out(JSON.stringify({ error: 'voice_models_unavailable', reason })); return 1
  } finally { if (ctx.options.voiceModels === undefined) await models.close() }
}

async function cmdInfo(ctx: CliCtx, rest: readonly string[]): Promise<number> {
  const p = parseFlags(rest, new Set())
  if (p.positional.length) throw new Error(`Unexpected argument: ${p.positional[0]}`)
  const signer = await (await import('./signer.js')).loadOrCreateHubSigner({ paths: ctx.paths })
  const origin = firstPublicOrigin(ctx.baseEnvironment), relayOrigin = ctx.baseEnvironment.XERXES_HUB_RELAY_ORIGIN?.trim() || null
  const info = { hub_id: signer.hubId, fingerprint: signer.fingerprint, public_key_pem: signer.publicKeyPem, public_origin: origin, ...(relayOrigin ? { relay_origin: relayOrigin } : {}), version: packageVersion }
  ctx.out(p.flags.has('json') ? JSON.stringify(info) : [
    `Hub ${info.hub_id} · Xerxes ${info.version}`, `Key fingerprint: ${info.fingerprint}`,
    `Public origin: ${origin ?? 'not set (run `xerxes hub setup`)'}`, ...(relayOrigin ? [`E2EE relay origin: ${relayOrigin}`] : []),
  ].join('\n'))
  return 0
}

async function cmdMachines(ctx: CliCtx, rest: readonly string[]): Promise<number> {
  const [action = 'list', ...parameters] = rest, p = parseFlags(parameters, new Set(['socket', 'via', 'alias', 'remote-socket', 'label'])), json = p.flags.has('json')
  const registry = new (await import('./workspaceRegistry.js')).WorkspaceRegistry(ctx.paths.workspacesPath)
  const routeOf = (): Record<string, unknown> => {
    const alias = p.one('alias'), remoteSocket = p.one('remote-socket'), socket = p.one('socket')
    if (alias !== undefined) { if (remoteSocket === undefined) throw new Error('--alias needs --remote-socket <absolute path of the daemon socket on that host>'); return { via: p.one('via') ?? 'hub', endpoint: { kind: 'ssh', sshAlias: alias, remoteSocketPath: remoteSocket } } }
    if (socket === undefined) throw new Error('Give --alias <ssh-alias> --remote-socket <path>, or --socket <path>')
    return { via: p.one('via') ?? 'mac', endpoint: { kind: 'local', socketPath: resolve(socket) } }
  }
  if (action === 'add-route' && p.positional.length === 1) {
    const id = p.positional[0]!, saved = await registry.addRoute(id, routeOf())
    ctx.out(json ? JSON.stringify({ machine_id: id, added: saved.added, routes: saved.snapshot.workspaces.find(r => r.id === id)?.routes ?? [] }) : saved.added ? 'Route added. The Hub uses it when the machine\'s own link is down.' : 'That route is already known.')
    return 0
  }
  if (action === 'remove-route' && p.positional.length === 1) {
    const id = p.positional[0]!, saved = await registry.removeRoute(id, routeOf())
    ctx.out(json ? JSON.stringify({ machine_id: id, routes: saved.workspaces.find(r => r.id === id)?.routes ?? [] }) : 'Route removed.')
    return 0
  }
  if (action === 'sync-ssh' && !p.positional.length) {
    const [{ spawnCommand }, { openSshTunnel }] = await Promise.all([import('./commandRunner.js'), import('./sshTunnel.js')])
    const r = await syncSavedSshMachines({ paths: ctx.paths, registry, run: ctx.options.runCommand ?? spawnCommand, enrollLocal: ctx.options.enrollLocal ?? enrollOnLocalDaemon, openTunnel: ctx.options.openTunnel ?? openSshTunnel })
    ctx.out(json ? JSON.stringify(r) : r.total_saved === 0 ? 'No saved SSH machines found in machines.json.' : [`Synced ${r.synced_count}/${r.total_saved} saved SSH machine(s):`, ...r.synced.map(x => `  + ${x.label} (${x.target}) -> ${x.remote_socket}${x.enrolled ? ' · enrolled' : ' · read-only'}`), ...r.skipped.map(x => `  - ${x.label} (${x.target}) · skipped: ${x.reason}`)].join('\n'))
    return 0
  }
  if (action === 'attach' && !p.positional.length) {
    const socket = p.one('socket'), label = p.one('label')
    if (!socket || !label) throw new Error('usage: xerxes hub machines attach --socket <path> --label <label> [--json]')
    const socketPath = resolve(socket), [{ HubDaemonClient }, { getHubStatus }] = await Promise.all([import('./daemonClient.js'), import('./lifecycle.js')])
    const client = new HubDaemonClient({ socketPath, projectDir: '/', retryBaseMs: 60_000, requestTimeoutMs: 10_000, connectTimeoutMs: 5000 })
    let runtimeId: string | undefined
    try { const hs = await client.connect(); runtimeId = typeof hs.status.runtime_id === 'string' && hs.status.runtime_id ? hs.status.runtime_id : undefined } finally { client.close() }
    if (!runtimeId) throw new Error('The daemon behind that socket reports no runtime identity. Update Xerxes there.')
    const [status, snapshot] = await Promise.all([getHubStatus(ctx.lifecycle).catch(() => null), registry.load()])
    const machineIds = new Set(snapshot.workspaces.filter(r => r.connection.discover === true).map(r => r.id))
    const match = (status?.workspaces ?? []).find(r => r.runtime_id === runtimeId && r.machine_id !== undefined && machineIds.has(r.machine_id))
    if (match?.machine_id !== undefined) {
      const saved = await registry.addRoute(match.machine_id, { via: 'mac', endpoint: { kind: 'local', socketPath } })
      ctx.out(json ? JSON.stringify({ machine_id: match.machine_id, runtime_id: runtimeId, attached: 'route', added: saved.added }) : `Shared as a relayed route of machine ${match.machine_id}.`); return 0
    }
    const stale = snapshot.workspaces.find(r => r.connection.discover === true && r.endpoint.kind === 'local' && r.label === label && r.endpoint.socketPath && r.endpoint.socketPath !== socketPath && !existsSync(r.endpoint.socketPath))
    if (stale) {
      await registry.replaceLocalMachineSocket(stale.id, socketPath, label)
      ctx.out(json ? JSON.stringify({ machine_id: stale.id, runtime_id: runtimeId, attached: 'machine', added: false }) : `Updated machine ${stale.id} to its new relayed socket.`); return 0
    }
    const saved = await registry.upsertMachine({ label, socketPath })
    ctx.out(json ? JSON.stringify({ machine_id: saved.id, runtime_id: runtimeId, attached: 'machine', added: saved.created }) : `Shared as machine ${saved.id}; its projects appear on their own.`); return 0
  }
  if (action === 'list' && !p.positional.length) {
    const [snapshot, status] = await Promise.all([registry.load(), (await import('./lifecycle.js')).getHubStatus(ctx.lifecycle).catch(() => null)])
    const live = new Map((status?.workspaces ?? []).map(r => [r.id, r])), healthOf = (id: string) => (status ? live.get(id)?.health ?? 'offline' : 'offline')
    const all = [
      ...snapshot.workspaces.filter(r => r.connection.discover === true).map(r => ({ id: r.id, label: r.label, endpoint_kind: r.endpoint.kind, discover: true, projects: (status?.workspaces ?? []).filter(i => i.machine_id === r.id).map(i => ({ workspace_id: i.id, project_dir: i.project_dir ?? '', label: i.label ?? i.id, health: i.health })) })),
      ...snapshot.workspaces.filter(r => r.connection.discover !== true).map(r => ({ id: r.id, label: r.label, endpoint_kind: r.endpoint.kind, discover: false, projects: [{ workspace_id: r.id, project_dir: r.projectDir, label: r.label, health: healthOf(r.id) }] })),
    ]
    ctx.out(json ? JSON.stringify({ machines: all }) : all.length === 0 ? 'No machines registered.' : all.flatMap(m => [`${m.id} · ${m.label} · ${m.endpoint_kind}${m.discover ? ' · discovers projects' : ''}`, ...m.projects.map(x => `    ${x.label} · ${x.project_dir} · ${x.health}`)]).join('\n'))
    return 0
  }
  if (action === 'add-local' && p.positional.length === 1) {
    const socket = p.one('socket'); if (!socket) throw new Error('--socket <daemon-socket> is required')
    const saved = await registry.upsertMachine({ label: p.positional[0]!, socketPath: resolve(socket) })
    ctx.out(json ? JSON.stringify({ machine_id: saved.id, created: saved.created, removed_workspace_ids: saved.removed }) : `${saved.created ? 'Registered' : 'Updated'} machine ${saved.id}${saved.removed.length ? ` (replaced ${saved.removed.length} per-project entr${saved.removed.length === 1 ? 'y' : 'ies'})` : ''}.`)
    return 0
  }
  if (action === 'remove' && p.positional.length === 1) {
    await registry.remove(p.positional[0]!, (await registry.load()).revision)
    ctx.out(json ? JSON.stringify({ removed: p.positional[0] }) : 'Machine removed. Its daemon was not stopped. If it is still one of your saved SSH machines, the Hub links it again.'); return 0
  }
  return -1
}

async function cmdLinkTunnel(ctx: CliCtx, rest: readonly string[]): Promise<number> {
  const p = parseFlags(rest, new Set(['remote-socket', 'local-socket'])), remoteSocket = p.one('remote-socket'), localSocket = p.one('local-socket')
  if (p.positional.length !== 1 || !remoteSocket || !localSocket) throw new Error('usage: xerxes hub link-tunnel <target> --remote-socket <path> --local-socket <path>')
  const [{ runLinkTunnel, slug }, { spawnCommand }] = await Promise.all([import('./hubLink.js'), import('./commandRunner.js')]), target = p.positional[0]!
  await mkdir(ctx.paths.stateDir, { recursive: true, mode: 0o700 })
  return runLinkTunnel({ ssh: sshBin(), sshKeygen: Bun.which('ssh-keygen') ?? '/usr/bin/ssh-keygen', target, remoteSocket, localSocket, knownHostsPath: join(ctx.paths.stateDir, 'known_hosts'), statePath: join(ctx.paths.stateDir, `link-${slug(target)}.json`) }, { run: spawnCommand, runAttached: async argv => Bun.spawn([...argv], { stdin: 'ignore', stdout: 'inherit', stderr: 'inherit' }).exited })
}

async function cmdRun(ctx: CliCtx, rest: readonly string[]): Promise<number> {
  if (rest.length) return -1
  const [{ WorkspaceRegistry }, { runHub }, { loadOrCreateHubSigner }, { loadOrCreateRelayCredentials }, { exposureConfigFromEnvironment }, { createHubIdentity }, { createHubService }, { SLACK_BROKER_ENROLLMENT_ENV }, { slackBrokerFromEnvironment, slackOAuthFromEnvironment }, { createVoiceRuntimeConfig }, { autopilotCheckInFromEnvironment, watchStallFromEnvironment }, { spawnCommand }, { openSshTunnel }] = await Promise.all([
    import('./workspaceRegistry.js'), import('./lifecycle.js'), import('./signer.js'), import('./relayState.js'), import('./exposure.js'), import('./identity/index.js'),
    import('./service.js'), import('./slack/broker.js'), import('./slack/integration.js'), import('./voice/providerFactory.js'), import('./supervisor/index.js'),
    import('./commandRunner.js'), import('./sshTunnel.js'),
  ])
  const registry = await new WorkspaceRegistry(ctx.paths.workspacesPath).load()
  let service: HubService | undefined
  // Two builds can share a version number. The app compares this to replace a Hub left over from before an update.
  const buildId = ctx.lifecycle.buildId ?? await (await import('../daemon/sourceBuild.js')).daemonBuildIdForEntry(dirname(ctx.scriptPath), ctx.scriptPath)
  const handle = await runHub({ ...ctx.lifecycle, ...(buildId === undefined ? {} : { buildId }), workspaceHealth: () => service?.workspaceHealth() ?? registry.workspaces.map(w => ({ id: w.id, health: 'offline' })) })
  try {
    const signer = await loadOrCreateHubSigner({ paths: ctx.paths }), env = ctx.baseEnvironment
    const configuredRelay = (env.XERXES_HUB_RELAY_ORIGIN ?? env.XERXES_RELAY_URL)?.trim()
    const relayCreds = configuredRelay ? await loadOrCreateRelayCredentials(ctx.paths, configuredRelay) : undefined
    const publicOrigin = firstPublicOrigin(env) ?? relayCreds?.relayOrigin, exposureConfig = exposureConfigFromEnvironment(env)
    const mergedOrigins = [...new Set([...(exposureConfig.publicOrigins ?? []), ...(relayCreds?.relayOrigin.startsWith('https://') ? [relayCreds.relayOrigin] : [])])]
    const extraOrigins = mergedOrigins.filter(o => o !== publicOrigin), vapidSubject = env.XERXES_HUB_VAPID_SUBJECT?.trim()
    const identity = await createHubIdentity({
      paths: ctx.paths, signerFingerprint: signer.fingerprint, ...(publicOrigin ? { publicOrigin } : {}),
      ...(extraOrigins.length ? { extraOrigins } : {}), ...(vapidSubject ? { vapidSubject } : {}),
      onListenerError: e => ctx.err(`Hub identity listener failed: ${errText(e)}`),
    })
    let slack: Parameters<typeof createHubService>[0]['slack']
    try {
      const brokerOrigin = slackBrokerFromEnvironment(env)
      if (brokerOrigin !== undefined) {
        const token = env[SLACK_BROKER_ENROLLMENT_ENV]?.trim()
        if (!token) ctx.err(`Managed Slack sign-in is unavailable: set ${SLACK_BROKER_ENROLLMENT_ENV} on the Hub host.`)
        slack = { brokerOrigin, ...(token ? { brokerEnrollmentToken: token } : {}) }
      } else { const oauth = slackOAuthFromEnvironment(env); if (oauth !== undefined) slack = { oauth } }
    } catch (e) { ctx.err(`Hub Slack is off: ${e instanceof Error ? e.message : 'invalid settings'}`) }
    const tryCfg = <T>(fn: () => T, label: string): T | undefined => { try { return fn() } catch (e) { ctx.err(`${label}: ${errText(e)}`); return undefined } }
    const voice: VoiceRuntimeConfig | undefined = tryCfg(() => createVoiceRuntimeConfig({ env }), 'Hub voice is off')
    const autopilotCheckIn = tryCfg(() => autopilotCheckInFromEnvironment(env), 'Hub Autopilot check-in uses the default')
    const watchStall = tryCfg(() => watchStallFromEnvironment(env), 'Hub Watch stall threshold uses the default')
    // Trust is renewed once per Hub start, because a machine can be online without trusting this Hub's key.
    const trusted = new Set<string>()
    const linkMachines = async (online: ReadonlySet<string>): Promise<readonly string[]> => {
      const { synced } = await syncSavedSshMachines({
        paths: ctx.paths, registry: new WorkspaceRegistry(ctx.paths.workspacesPath), run: ctx.options.runCommand ?? spawnCommand,
        enrollLocal: ctx.options.enrollLocal ?? enrollOnLocalDaemon, openTunnel: ctx.options.openTunnel ?? openSshTunnel,
        skip: new Set([...online].filter(target => trusted.has(target))),
      })
      for (const machine of synced) if (machine.enrolled) trusted.add(machine.target)
      return synced.map(machine => machine.machine_id)
    }
    let info: Awaited<ReturnType<HubService['start']>>
    try {
      service = createHubService({
        paths: ctx.paths, signer, identity, lifecycle: handle, voiceModelsEnvironment: env, prefetchVoiceModels: true,
        pool: { ownSocketPath: resolve((await import('../daemon/paths.js')).daemonPaths(process.cwd(), env).socketPath) },
        speech: (await import('./voice/builtInSpeech.js')).createBuiltInSpeech({ modelsDirectory: resolve(ctx.paths.stateDir, '..', 'speech-models') }),
        exposure: { ...exposureConfig, ...(mergedOrigins.length ? { publicOrigins: mergedOrigins } : {}) },
        ...(relayCreds ? { relay: { relayOrigin: relayCreds.relayOrigin, roomId: relayCreds.roomId, hostSecret: relayCreds.hostSecret, roomKey: relayCreds.roomKey } } : {}),
        supervisor: supervisorConfigFromEnvironment(env), ...(slack ? { slack } : {}), ...(voice ? { voice } : {}),
        sendPush: (u, m) => identity.admin.sendPush(u, m), isHubOwner: u => identity.admin.ownerUserId() === u,
        ...(autopilotCheckIn !== undefined ? { autopilot: { checkInMs: autopilotCheckIn } } : {}),
        ...(watchStall !== undefined ? { watch: { stallMs: watchStall } } : {}),
        ...(env.XERXES_HUB_SHARE?.trim().toLowerCase() === 'off' ? {} : { linkMachines }),
        onError: (e, c) => ctx.err(`Hub ${c} failed: ${errText(e)}`),
      })
      info = await service.start()
    } catch (e) { identity.close(); throw e }
    handle.registerShutdownHook(() => identity.close())
    if (identity.admin.ownerUserId() === undefined) ctx.err('No Hub owner exists yet. Run `xerxes hub owner init --name <name>` on this machine, then `xerxes hub pair`.')
    const st = service.status()
    ctx.out(JSON.stringify({ event: 'hub.listening', port: info.port, hostname: info.hostname, identity: st.identity, fail_closed: st.fail_closed, ...(st.message ? { message: st.message } : {}) }))
  } catch (e) { await handle.stop().catch(() => undefined); throw e }
  ctx.out(JSON.stringify({ event: 'hub.ready', ...handle.status() }))
  await handle.closed
  ctx.out(JSON.stringify({ event: 'hub.stopped' }))
  return 0
}

async function cmdWorkspaces(ctx: CliCtx, rest: readonly string[]): Promise<number> {
  const [action = 'list', ...parameters] = rest, registry = new (await import('./workspaceRegistry.js')).WorkspaceRegistry(ctx.paths.workspacesPath), snap = await registry.load()
  if (action === 'list' && (!parameters.length || (parameters.length === 1 && parameters[0] === '--json'))) {
    ctx.out(parameters[0] === '--json' ? JSON.stringify(snap, null, 2) : [`Hub workspaces (revision ${snap.revision})`, ...snap.workspaces.map(w => `${w.id} · ${w.label} · ${w.endpoint.kind} · ${w.projectDir}`), ...(snap.workspaces.length ? [] : ['No workspaces registered.'])].join('\n'))
    return 0
  }
  if (action === 'add-local') {
    const { socket: socketPath, rest: pos } = takeSocket(parameters, 'the daemon socket path'), p = withLabel(pos, 1)
    const projectDir = resolve(p.values[0]!), endpoint = { kind: 'local' as const, ...(socketPath ? { socketPath: resolve(socketPath) } : {}) }, label = p.label ?? (basename(projectDir) || projectDir)
    const existing = snap.workspaces.find(r => r.projectDir === projectDir && r.endpoint.kind === 'local' && (r.endpoint.socketPath ?? undefined) === endpoint.socketPath)
    const saved = existing ? await registry.update(existing.id, { label, connection: { autoConnect: true } }, snap.revision) : await registry.add({ label, projectDir, endpoint, connection: { autoConnect: true }, consent: { bootstrap: false, update: false } }, snap.revision)
    ctx.out(JSON.stringify(existing ? saved.workspaces.find(r => r.id === existing.id) : saved.workspaces.at(-1), null, 2)); return 0
  }
  if (action === 'add-ssh') {
    const { socket: remoteSocketPath, rest: pos } = takeSocket(parameters, 'the remote daemon socket path'), p = withLabel(pos, 2), [sshAlias, projectDir] = p.values
    const saved = await registry.add({ label: p.label ?? sshAlias, projectDir, endpoint: { kind: 'ssh', sshAlias, remoteProjectDir: projectDir, ...(remoteSocketPath ? { remoteSocketPath } : {}) }, connection: { autoConnect: remoteSocketPath !== undefined }, consent: { bootstrap: false, update: false } }, snap.revision)
    if (!remoteSocketPath) ctx.err('No --socket given: this workspace stays "needs operator" until its remote daemon socket is registered (find it with `ls ~/.xerxes/daemon/*.sock` on the host).')
    ctx.out(JSON.stringify(saved.workspaces.at(-1), null, 2)); return 0
  }
  if (action === 'remove' && parameters.length === 1) { await registry.remove(parameters[0]!, snap.revision); ctx.out('Workspace removed. Its daemon was not stopped.'); return 0 }
  if (action === 'enroll' && (parameters.length === 1 || (parameters.length === 2 && parameters[1] === '--replace'))) {
    const ws = snap.workspaces.find(r => r.id === parameters[0])
    if (!ws) throw new Error(`No workspace with id ${JSON.stringify(parameters[0])}`)
    if (ws.endpoint.kind !== 'local') throw new Error('Enrolling an SSH workspace from the Hub is not supported yet: no remote daemon socket is registered for it. Run `xerxes hub workspaces enroll` against a local workspace on that host instead.')
    const [{ loadOrCreateHubSigner }, { daemonPaths }, { HubDaemonClient }] = await Promise.all([import('./signer.js'), import('../daemon/paths.js'), import('./daemonClient.js')])
    const signer = await loadOrCreateHubSigner({ paths: ctx.paths }), client = new HubDaemonClient({ socketPath: ws.endpoint.socketPath ?? daemonPaths(ws.projectDir).socketPath, projectDir: ws.projectDir, retryBaseMs: 60_000, requestTimeoutMs: 10_000 })
    try {
      await client.connect()
      const res = await client.call('hub.enroll', { hub_id: signer.hubId, public_key_pem: signer.publicKeyPem, project_dirs: [ws.projectDir], ...(parameters[1] === '--replace' ? { replace: true } : {}) })
      if (res.ok !== true) throw new Error(`The daemon refused enrollment: ${typeof res.error === 'string' ? res.error : 'unknown error'}`)
    } finally { client.close() }
    ctx.out(`Enrolled Hub ${signer.hubId} on ${ws.label} (${ws.projectDir}).\nKey fingerprint: ${signer.fingerprint}`); return 0
  }
  if (action === 'import-machines' && !parameters.length) {
    const saved = await registry.importMachines(snap.revision, ctx.paths.machinesPath)
    ctx.out(`Imported ${saved.workspaces.length - snap.workspaces.length} workspace(s). machines.json was not modified.`); return 0
  }
  return -1
}

async function cmdLifecycle(command: 'start' | 'restart' | 'stop' | 'status', ctx: CliCtx, rest: readonly string[]): Promise<number> {
  if (rest.length > 1 || (rest.length === 1 && rest[0] !== '--json')) return -1
  const json = rest[0] === '--json', { getHubStatus, restartHub, startHub, stopHub } = await import('./lifecycle.js')
  if (command === 'start' || command === 'restart') {
    const r = await (command === 'start' ? startHub(ctx.lifecycle) : restartHub(ctx.lifecycle))
    if (ctx.options.lifecycle?.spawn === undefined) {
      const [{ loadHubSettings }, { spawnCommand }] = await Promise.all([import('./settings.js'), import('./commandRunner.js')])
      const saved = await loadHubSettings(ctx.paths), tsOrigin = firstPublicOrigin(ctx.baseEnvironment, saved)
      if (isTailscaleOrigin(tsOrigin)) await ensureLocalTailscaleServe({ port: effectivePortOf(ctx.baseEnvironment, saved), existingOrigin: tsOrigin, autoDetect: false, run: ctx.options.runCommand ?? spawnCommand }).catch(() => undefined)
    }
    ctx.out(json ? JSON.stringify({ ok: true, already_running: r.alreadyRunning, running: true, ...r.status }) : [`${r.alreadyRunning ? 'Hub already running.' : 'Hub started.'}\n${formatHubStatus(r.status)}`, ...(r.logPath ? [`Log: ${r.logPath}`] : [])].join('\n'))
    return 0
  }
  if (command === 'stop') {
    const r = await stopHub(ctx.lifecycle)
    ctx.out(json ? JSON.stringify({ ok: true, stopped: r.stopped, running: false }) : r.stopped ? 'Hub stopped. Workspace daemons were not stopped.' : 'Hub is not running; no process was signalled.')
    return 0
  }
  const status = await getHubStatus(ctx.lifecycle)
  ctx.out(json ? JSON.stringify(status ? { running: true, ...status } : { running: false }, null, 2) : status ? formatHubStatus(status) : 'Xerxes Hub is not running.')
  return status ? 0 : 1
}

const COMMANDS: Record<string, (ctx: CliCtx, rest: readonly string[]) => Promise<number>> = {
  setup: cmdSetup, 'local-init': cmdLocalInit, tailscale: cmdTailscale, relay: cmdRelay, link: cmdLink, trust: cmdTrust,
  remote: cmdRemote, 'voice-models': cmdVoiceModels, info: cmdInfo, machines: cmdMachines, 'link-tunnel': cmdLinkTunnel,
  run: cmdRun, workspaces: cmdWorkspaces,
  start: (c, r) => cmdLifecycle('start', c, r), restart: (c, r) => cmdLifecycle('restart', c, r),
  stop: (c, r) => cmdLifecycle('stop', c, r), status: (c, r) => cmdLifecycle('status', c, r),
}

export async function runHubCli(args: readonly string[], options: HubCliOptions = {}): Promise<number> {
  const out = options.stdout ?? console.log, err = options.stderr ?? console.error
  const paths = options.paths ?? options.lifecycle?.paths ?? hubPaths(options.lifecycle?.environment)
  const lifecycle = { ...options.lifecycle, paths }, [command = 'run', ...rest] = args
  if ((command === '--help' || command === '-h' || command === 'help') && !rest.length) { out(HUB_HELP); return 0 }
  let baseEnvironment: Record<string, string | undefined>
  try {
    const { loadHubSettings, settingsEnvironment } = await import('./settings.js')
    baseEnvironment = settingsEnvironment(options.lifecycle?.environment ?? process.env, await loadHubSettings(paths))
  } catch (e) {
    err(errText(e))
    if (command === 'voice-models' && rest.includes('--json')) out(JSON.stringify({ error: 'voice_models_unavailable', reason: 'Hub settings could not be loaded.' }))
    return 1
  }
  if (IDENTITY_COMMANDS.has(command)) return (await import('./identity/cli.js')).runHubIdentityCli(args, { paths, environment: baseEnvironment, out, err })
  if (command === 'rc') return (await import('./rc.js')).runRcCli(rest, { paths, environment: baseEnvironment, stdout: out, stderr: err })
  try {
    const handler = COMMANDS[command]
    if (handler !== undefined) {
      const code = await handler({ paths, options, lifecycle, baseEnvironment, executable: options.lifecycle?.executable ?? process.execPath, scriptPath: resolve(options.lifecycle?.scriptPath ?? process.argv[1] ?? 'xerxes'), out, err }, rest)
      if (code >= 0) return code
    }
    err(`Unknown or invalid Hub command.\n${HUB_HELP}`); return 1
  } catch (e) {
    err(`${errText(e)}\n${HUB_HELP}`)
    if (command === 'voice-models' && rest.includes('--json')) out(JSON.stringify({ error: 'invalid_request', reason: 'Invalid voice-models arguments.' }))
    return 1
  }
}
