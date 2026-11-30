// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Runs the Xerxes runtime CLI (`hub ... --json`) as a child of the Electron
 * main process and turns its single JSON object into validated values.
 *
 * Electron's main process is not Bun, so the CLI is launched the same way the
 * daemon is: the Bun binary and the runtime entry resolved by `spawn.ts`. There
 * is no shell: the argv is built from already validated pieces.
 */

import { spawn } from 'node:child_process'
import { homedir } from 'node:os'

import {
  checkComparisonCode, checkDeviceId, checkPairingId, checkRelayOrigin, parseHubOrigin, qrDataUrl,
  type CockpitDevice, type CockpitFailure, type CockpitFailureCode, type CockpitLink, type CockpitLocalStatus, type CockpitMachine, type CockpitPairing, type CockpitProject, type CockpitRelayStatus, type CockpitTailscaleResult,
} from '../hubShared.js'
import { bunBinaryOf, daemonEntryOf, type Env } from './spawn.js'

export interface CliOutcome {
  readonly exitCode: number | null
  readonly stdout: string
  readonly stderr: string
  readonly timedOut: boolean
  /** Set when the process could not be started or was stopped by this runner. */
  readonly spawnError?: string
}

export interface CliRunOptions {
  readonly timeoutMs: number
  /** Each complete stderr line as it arrives (progress for long commands). */
  readonly onStderrLine?: (line: string) => void
}

export interface CliRunner {
  /** `args` are the arguments after `hub`, for example `['remote', 'xerxes@host', 'info', '--json']`. */
  run(args: readonly string[], options: CliRunOptions): Promise<CliOutcome>
}

const MAX_STDOUT_BYTES = 1024 * 1024
const MAX_STDERR_CHARS = 16_384

export function createCliRunner(env: Env = process.env, projectDir: string = homedir()): CliRunner {
  return {
    run(args, options) {
      let binary: string
      let entry: string
      try {
        binary = bunBinaryOf(env)
        entry = daemonEntryOf(projectDir, env)
      } catch (error) {
        return Promise.resolve({ exitCode: null, stdout: '', stderr: '', timedOut: false, spawnError: error instanceof Error ? error.message : String(error) })
      }
      return new Promise<CliOutcome>(resolve => {
        let stdout = ''
        let stdoutBytes = 0
        let stderr = ''
        let pending = ''
        let timedOut = false
        let stopped: string | undefined
        let settled = false
        const child = spawn(binary, [entry, 'hub', ...args], { stdio: ['ignore', 'pipe', 'pipe'], env: env as NodeJS.ProcessEnv })
        const finish = (outcome: CliOutcome): void => {
          if (settled) return
          settled = true
          clearTimeout(timer)
          resolve(outcome)
        }
        const timer = setTimeout(() => {
          timedOut = true
          child.kill('SIGKILL')
        }, options.timeoutMs)
        child.stdout?.setEncoding('utf8')
        child.stderr?.setEncoding('utf8')
        child.stdout?.on('data', (chunk: string) => {
          stdoutBytes += Buffer.byteLength(chunk)
          if (stdoutBytes > MAX_STDOUT_BYTES) {
            stopped = 'The command printed more than 1 MiB.'
            child.kill('SIGKILL')
            return
          }
          stdout += chunk
        })
        child.stderr?.on('data', (chunk: string) => {
          stderr = (stderr + chunk).slice(-MAX_STDERR_CHARS)
          pending += chunk
          let index = pending.indexOf('\n')
          while (index >= 0) {
            const line = pending.slice(0, index).replace(/\r$/, '')
            pending = pending.slice(index + 1)
            if (line.trim() !== '') options.onStderrLine?.(line)
            index = pending.indexOf('\n')
          }
        })
        child.once('error', error => finish({ exitCode: null, stdout, stderr, timedOut, spawnError: error.message }))
        child.once('close', code => {
          if (pending.trim() !== '') options.onStderrLine?.(pending.trim())
          finish({ exitCode: code, stdout, stderr, timedOut, ...(stopped === undefined ? {} : { spawnError: stopped }) })
        })
      })
    },
  }
}

// ── output parsing ──────────────────────────────────────────────────────

type JsonObject = Readonly<Record<string, unknown>>

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function tryParse(text: string): JsonObject | undefined {
  try {
    const value: unknown = JSON.parse(text)
    return isObject(value) ? value : undefined
  } catch {
    return undefined
  }
}

/**
 * The one JSON object a `--json` command prints. Tolerant of what rides along:
 * the whole output may be (pretty-printed) JSON, or an object on its own line
 * after banner or warning lines. The LAST such line wins. Anything else is
 * `undefined`: nothing is guessed.
 */
export function parseCliJson(stdout: string): JsonObject | undefined {
  const text = stdout.trim()
  if (text === '') return undefined
  const whole = tryParse(text)
  if (whole !== undefined) return whole
  const lines = text.split('\n')
  for (let index = lines.length - 1; index >= 0; index -= 1) {
    const line = lines[index]!.trim()
    if (!line.startsWith('{')) continue
    const found = tryParse(line)
    if (found !== undefined) return found
  }
  return undefined
}

function failure(code: CockpitFailureCode, message: string): CockpitFailure {
  return { ok: false, code, message }
}

function oneLine(text: string, max = 300): string {
  // eslint-disable-next-line no-control-regex
  return text.replace(/[\u0000-\u001f\u007f]+/g, ' ').replace(/\s+/g, ' ').trim().slice(0, max)
}

/** What a failed process says, in one line fit for the panel. */
export function describeCliFailure(outcome: CliOutcome, action: string): CockpitFailure {
  if (outcome.spawnError !== undefined) {
    return failure('cli_unavailable', `Could not run the Xerxes runtime to ${action}: ${oneLine(outcome.spawnError)}`)
  }
  if (outcome.timedOut) return failure('timeout', `Timed out while trying to ${action}. Check that the Hub host is reachable over SSH.`)
  const parsed = parseCliJson(outcome.stdout)
  const reported = parsed === undefined ? undefined : typeof parsed.error === 'string' ? parsed.error : isObject(parsed.error) && typeof parsed.error.message === 'string' ? parsed.error.message : undefined
  if (reported !== undefined && oneLine(reported) !== '') return failure('cli_failed', oneLine(reported))
  const lines = outcome.stderr.split('\n').map(line => oneLine(line)).filter(line => line !== '')
  const last = lines.at(-1)
  return failure('cli_failed', last !== undefined ? last : `Could not ${action} (exit code ${outcome.exitCode ?? 'unknown'}).`)
}

/** The JSON object of a finished command, or the failure to show. */
export function jsonOf(outcome: CliOutcome, action: string): { readonly ok: true; readonly json: JsonObject } | CockpitFailure {
  if (outcome.spawnError !== undefined || outcome.timedOut || outcome.exitCode !== 0) return describeCliFailure(outcome, action)
  const json = parseCliJson(outcome.stdout)
  if (json === undefined) return failure('bad_output', `The Xerxes runtime answered with something this app cannot read while trying to ${action}.`)
  return { ok: true, json }
}

function text(value: unknown, max = 2048): string | undefined {
  return typeof value === 'string' && value.length > 0 && value.length <= max ? value : undefined
}

export interface HubInfo {
  readonly hubId: string | null
  readonly fingerprint: string | null
  readonly publicOrigin: string | null
  readonly version: string | null
  readonly relayOrigin?: string | null
}

export function parseHubInfo(json: JsonObject): HubInfo | CockpitFailure {
  const origin = json.public_origin
  if (origin !== undefined && origin !== null && typeof origin !== 'string') return failure('bad_output', 'The Hub reported a web address this app cannot read.')
  const fingerprint = text(json.fingerprint, 200)
  const hubId = text(json.hub_id, 200)
  if (fingerprint === undefined && hubId === undefined) return failure('bad_output', 'That did not look like a Xerxes Hub answer. Check the address.')
  let relayOrigin: string | undefined
  if (typeof json.relay_origin === 'string' && json.relay_origin.trim() !== '') {
    const checked = checkRelayOrigin(json.relay_origin)
    if (checked.ok) relayOrigin = checked.value
  }
  return {
    hubId: hubId ?? null,
    fingerprint: fingerprint ?? null,
    publicOrigin: typeof origin === 'string' && origin.trim() !== '' ? origin.trim() : null,
    version: text(json.version, 64) ?? null,
    ...(relayOrigin === undefined ? {} : { relayOrigin }),
  }
}

function tailscaleApprovalUrl(value: unknown): string | null {
  const raw = text(value, 512)
  if (raw === undefined) return null
  try {
    const url = new URL(raw)
    if (url.protocol === 'https:' && url.hostname === 'login.tailscale.com') return url.toString()
  } catch { /* ignore */ }
  return null
}

export interface LocalInitInfo {
  readonly hubId: string | null
  readonly fingerprint: string | null
  readonly version: string | null
  readonly localOrigin: string
  readonly publicOrigin: string | null
  readonly relayOrigin: string | null
  readonly roomId: string | null
  readonly dualMode: boolean
  readonly machineId: string | null
  readonly enrolled: boolean
  readonly running: boolean
  readonly tailscaleApprovalUrl?: string | null
  readonly tailscaleServeError?: string | null
}

export function parseLocalInit(json: JsonObject): LocalInitInfo | CockpitFailure {
  const localRaw = text(json.local_origin, 320)
  if (localRaw === undefined) return failure('bad_output', 'The local Hub did not report its loopback address.')
  let localOrigin: string
  try {
    localOrigin = parseHubOrigin(localRaw)
  } catch (error) {
    return failure('bad_output', error instanceof Error ? error.message : 'The local Hub address is not valid.')
  }
  let publicOrigin: string | null = null
  if (typeof json.public_origin === 'string' && json.public_origin.trim() !== '') {
    try { publicOrigin = parseHubOrigin(json.public_origin) } catch { publicOrigin = null }
  }
  let relayOrigin: string | null = null
  if (typeof json.relay_origin === 'string' && json.relay_origin.trim() !== '') {
    const checked = checkRelayOrigin(json.relay_origin)
    if (checked.ok) relayOrigin = checked.value
  }
  const roomId = text(json.room_id, 128) ?? null
  const approval = tailscaleApprovalUrl(json.tailscale_approval_url)
  const serveError = text(json.tailscale_serve_error, 300)
  return {
    hubId: text(json.hub_id, 200) ?? null,
    fingerprint: text(json.fingerprint, 200) ?? null,
    version: text(json.version, 64) ?? null,
    localOrigin,
    publicOrigin,
    relayOrigin,
    roomId,
    dualMode: typeof json.dual_mode === 'boolean' ? json.dual_mode : (relayOrigin !== null && publicOrigin !== null),
    machineId: text(json.machine_id, 200) ?? null,
    enrolled: json.enrolled === true,
    running: json.running === true,
    ...(approval === null ? {} : { tailscaleApprovalUrl: approval }),
    ...(serveError === undefined ? {} : { tailscaleServeError: oneLine(serveError) }),
  }
}

export function parseTailscaleToggle(json: JsonObject): CockpitTailscaleResult | CockpitFailure {
  if (typeof json.enabled !== 'boolean') {
    return failure('bad_output', 'The Hub answered the Tailscale request with something this app cannot read.')
  }
  let tailscaleOrigin: string | null = null
  if (typeof json.tailscale_origin === 'string' && json.tailscale_origin.trim() !== '') {
    try { tailscaleOrigin = parseHubOrigin(json.tailscale_origin) } catch { tailscaleOrigin = null }
  }
  return {
    enabled: json.enabled,
    tailscaleOrigin,
    active: json.active === true,
    approvalUrl: tailscaleApprovalUrl(json.approval_url),
    note: typeof json.error === 'string' && oneLine(json.error) !== '' ? oneLine(json.error) : null,
  }
}

export function parseRelayStatus(json: JsonObject, fallbackTailscaleOrigin: string | null = null): CockpitRelayStatus | CockpitFailure {
  const rotated = json.rotated === true
  if (typeof json.enabled !== 'boolean' && !rotated) {
    return failure('bad_output', 'The Hub answered the relay request with something this app cannot read.')
  }
  const enabled = rotated ? true : json.enabled === true
  let relayOrigin: string | null = null
  if (typeof json.relay_origin === 'string' && json.relay_origin.trim() !== '') {
    const checked = checkRelayOrigin(json.relay_origin)
    if (checked.ok) relayOrigin = checked.value
  }
  let tailscaleOrigin: string | null = fallbackTailscaleOrigin
  if (json.tailscale_origin === null) {
    tailscaleOrigin = null
  } else if (typeof json.tailscale_origin === 'string' && json.tailscale_origin.trim() !== '') {
    try { tailscaleOrigin = parseHubOrigin(json.tailscale_origin) } catch { tailscaleOrigin = null }
  }
  const roomId = text(json.room_id, 128) ?? null
  const dualMode = typeof json.dual_mode === 'boolean'
    ? json.dual_mode
    : (enabled && relayOrigin !== null && tailscaleOrigin !== null)
  return { enabled, relayOrigin, roomId, tailscaleOrigin, dualMode }
}

export function parseLocalStatus(json: JsonObject): CockpitLocalStatus | CockpitFailure {
  if (typeof json.running !== 'boolean') {
    return failure('bad_output', 'The local Hub answered its status check with something this app cannot read.')
  }
  const pid = typeof json.pid === 'number' && Number.isInteger(json.pid) && json.pid > 0 ? json.pid : null
  const httpReady = isObject(json.listeners) && json.listeners.http === true
  const workspaceCount = Array.isArray(json.workspaces) ? json.workspaces.length : 0
  return { running: json.running, pid, httpReady, workspaceCount }
}

export function parsePairing(json: JsonObject): CockpitPairing | CockpitFailure {
  const id = checkPairingId(json.pairing_id)
  const code = checkComparisonCode(json.comparison_code)
  const url = text(json.url, 4096)
  const expires = text(json.expires_at, 64)
  if (!id.ok || !code.ok || url === undefined || expires === undefined || !/^https?:\/\//i.test(url)) {
    return failure('bad_output', 'The Hub answered the pairing request with something this app cannot read.')
  }
  return {
    pairingId: id.value,
    url,
    comparisonCode: code.value,
    expiresAt: expires,
    confirmRequired: json.confirm_required !== false,
    qrDataUrl: qrDataUrl(json.qr_svg) ?? null,
  }
}

export function parseConfirm(json: JsonObject): { readonly deviceId: string } | CockpitFailure {
  const deviceId = text(json.device_id, 200)
  return deviceId === undefined ? failure('bad_output', 'The Hub did not say which device was confirmed.') : { deviceId }
}

export function parseMachines(json: JsonObject): readonly CockpitMachine[] | CockpitFailure {
  if (!Array.isArray(json.machines)) return failure('bad_output', 'The Hub sent a machine list this app cannot read.')
  const machines: CockpitMachine[] = []
  for (const raw of json.machines.slice(0, 100) as unknown[]) {
    if (!isObject(raw)) continue
    const id = text(raw.id, 200)
    if (id === undefined) continue
    const projects: CockpitProject[] = []
    if (Array.isArray(raw.projects)) {
      for (const item of raw.projects.slice(0, 500) as unknown[]) {
        if (!isObject(item)) continue
        const workspaceId = text(item.workspace_id, 200)
        if (workspaceId === undefined) continue
        projects.push({
          workspaceId,
          projectDir: text(item.project_dir, 4096) ?? '',
          label: text(item.label, 300) ?? workspaceId,
          health: text(item.health, 40) ?? 'unknown',
        })
      }
    }
    machines.push({ id, label: text(raw.label, 300) ?? id, endpointKind: text(raw.endpoint_kind, 40) ?? 'unknown', discover: raw.discover === true, projects })
  }
  return machines
}

export function parseLink(json: JsonObject): CockpitLink | CockpitFailure {
  const machineId = text(json.machine_id, 200)
  if (machineId === undefined) return failure('bad_output', 'The Hub did not report which machine was linked.')
  if (json.enrolled !== true) return failure('cli_failed', 'The Hub was added, but this Mac did not accept it. Try linking again.')
  return { machineId, remoteSocket: text(json.remote_socket, 4096) ?? '', servicePath: text(json.service_path, 4096) ?? null }
}

export function parseDevices(json: JsonObject): readonly CockpitDevice[] | CockpitFailure {
  if (!Array.isArray(json.devices)) return failure('bad_output', 'The Hub sent a device list this app cannot read.')
  const devices: CockpitDevice[] = []
  for (const raw of json.devices.slice(0, 200) as unknown[]) {
    if (!isObject(raw)) continue
    const id = checkDeviceId(raw.id)
    if (!id.ok) continue
    devices.push({
      id: id.value,
      userId: text(raw.user_id, 200) ?? '',
      displayName: text(raw.display_name, 120) ?? '',
      label: text(raw.label, 120) ?? id.value,
      status: text(raw.status, 40) ?? 'unknown',
      createdAt: text(raw.created_at, 64) ?? null,
      lastSeenAt: text(raw.last_seen_at, 64) ?? null,
      revokedAt: text(raw.revoked_at, 64) ?? null,
    })
  }
  return devices
}

export interface SyncSshInfo {
  readonly syncedCount: number
  readonly totalSaved: number
  readonly skippedCount: number
}

export function parseSyncSsh(json: JsonObject): SyncSshInfo | CockpitFailure {
  const syncedCount = typeof json.synced_count === 'number' && Number.isInteger(json.synced_count) && json.synced_count >= 0
    ? json.synced_count
    : Array.isArray(json.synced) ? json.synced.length : undefined
  const totalSaved = typeof json.total_saved === 'number' && Number.isInteger(json.total_saved) && json.total_saved >= 0
    ? json.total_saved
    : undefined
  if (syncedCount === undefined || totalSaved === undefined) {
    return failure('bad_output', 'The Hub answered the SSH sync request with something this app cannot read.')
  }
  const skippedCount = Array.isArray(json.skipped) ? json.skipped.length : Math.max(0, totalSaved - syncedCount)
  return { syncedCount, totalSaved, skippedCount }
}

export function parseRevokeDevice(json: JsonObject): { readonly deviceId: string } | CockpitFailure {
  const checked = checkDeviceId(json.device_id)
  return checked.ok ? { deviceId: checked.value } : failure('bad_output', 'The Hub did not confirm which device was revoked.')
}

export function isFailure(value: object): value is CockpitFailure {
  return (value as { ok?: unknown }).ok === false
}
