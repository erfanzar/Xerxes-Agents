// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn } from 'node:child_process'
import { homedir } from 'node:os'

import { errorMessage, isRecord } from '../../core/parse.js'
import {
  checkComparisonCode, checkDeviceId, checkPairingId, checkRelayOrigin, parseHubOrigin, qrDataUrl,
  type CockpitDevice, type CockpitFailure, type CockpitFailureCode, type CockpitLink, type CockpitLocalStatus, type CockpitMachine, type CockpitPairing, type CockpitProject, type CockpitRelayStatus, type CockpitTailscaleResult,
} from '../hubShared.js'
import { bunBinaryOf, daemonEntryOf, type Env } from './spawn.js'

export interface CliOutcome { readonly exitCode: number | null; readonly stdout: string; readonly stderr: string; readonly timedOut: boolean; readonly spawnError?: string }
export interface CliRunOptions { readonly timeoutMs: number; readonly onStderrLine?: (line: string) => void }
export interface CliRunner { run(args: readonly string[], options: CliRunOptions): Promise<CliOutcome> }

const MAX_STDOUT_BYTES = 1024 * 1024, MAX_STDERR_CHARS = 16_384

export function createCliRunner(env: Env = process.env, projectDir: string = homedir()): CliRunner {
  return {
    run(args, options) {
      let binary: string, entry: string
      try { binary = bunBinaryOf(env); entry = daemonEntryOf(projectDir, env) }
      catch (e) { return Promise.resolve({ exitCode: null, stdout: '', stderr: '', timedOut: false, spawnError: errorMessage(e) }) }
      return new Promise<CliOutcome>(resolve => {
        let stdout = '', stdoutBytes = 0, stderr = '', pending = '', timedOut = false, stopped: string | undefined, settled = false
        const child = spawn(binary, [entry, 'hub', ...args], { stdio: ['ignore', 'pipe', 'pipe'], env: env as NodeJS.ProcessEnv })
        const finish = (outcome: CliOutcome): void => { if (settled) return; settled = true; clearTimeout(timer); resolve(outcome) }
        const timer = setTimeout(() => { timedOut = true; child.kill('SIGKILL') }, options.timeoutMs)
        timer.unref?.()
        child.stdout?.setEncoding('utf8'); child.stderr?.setEncoding('utf8')
        child.stdout?.on('data', (chunk: string) => {
          stdoutBytes += Buffer.byteLength(chunk)
          if (stdoutBytes > MAX_STDOUT_BYTES) { stopped = 'The command printed more than 1 MiB.'; child.kill('SIGKILL'); return }
          stdout += chunk
        })
        child.stderr?.on('data', (chunk: string) => {
          stderr = (stderr + chunk).slice(-MAX_STDERR_CHARS)
          pending += chunk
          for (let i = pending.indexOf('\n'); i >= 0; i = pending.indexOf('\n')) {
            const line = pending.slice(0, i).replace(/\r$/, ''); pending = pending.slice(i + 1)
            if (line.trim() !== '') options.onStderrLine?.(line)
          }
        })
        child.once('error', e => finish({ exitCode: null, stdout, stderr, timedOut, spawnError: e.message }))
        child.once('close', code => {
          if (pending.trim() !== '') options.onStderrLine?.(pending.trim())
          finish({ exitCode: code, stdout, stderr, timedOut, ...(stopped === undefined ? {} : { spawnError: stopped }) })
        })
      })
    },
  }
}

type JsonObject = Readonly<Record<string, unknown>>
const tryParse = (raw: string): JsonObject | undefined => { try { const v: unknown = JSON.parse(raw); return isRecord(v) ? v : undefined } catch { return undefined } }
const failure = (code: CockpitFailureCode, message: string): CockpitFailure => ({ ok: false, code, message })
const oneLine = (v: string, max = 300): string => v.replace(/[\u0000-\u001f\u007f]+/g, ' ').replace(/\s+/g, ' ').trim().slice(0, max)
const text = (v: unknown, max = 2048): string | undefined => typeof v === 'string' && v.length > 0 && v.length <= max ? v : undefined

const optOrigin = (v: unknown): string | null => { if (typeof v !== 'string' || !v.trim()) return null; try { return parseHubOrigin(v) } catch { return null } }
const optRelay = (v: unknown): string | null => { if (typeof v !== 'string' || !v.trim()) return null; const c = checkRelayOrigin(v); return c.ok ? c.value : null }
function tailscaleApprovalUrl(value: unknown): string | null {
  const raw = text(value, 512)
  if (!raw) return null
  try { const u = new URL(raw); return u.protocol === 'https:' && u.hostname === 'login.tailscale.com' ? u.toString() : null } catch { return null }
}
export function parseCliJson(stdout: string): JsonObject | undefined {
  const trimmed = stdout.trim()
  if (!trimmed) return undefined
  const whole = tryParse(trimmed)
  if (whole !== undefined) return whole
  const lines = trimmed.split('\n')
  for (let i = lines.length - 1; i >= 0; i -= 1) {
    const line = lines[i]!.trim()
    if (line.startsWith('{')) { const found = tryParse(line); if (found !== undefined) return found }
  }
  return undefined
}

export function describeCliFailure(outcome: CliOutcome, action: string): CockpitFailure {
  if (outcome.spawnError !== undefined) return failure('cli_unavailable', `Could not run the Xerxes runtime to ${action}: ${oneLine(outcome.spawnError)}`)
  if (outcome.timedOut) return failure('timeout', `Timed out while trying to ${action}. Check that the Hub host is reachable over SSH.`)
  const parsed = parseCliJson(outcome.stdout)
  const reported = parsed === undefined ? undefined : typeof parsed.error === 'string' ? parsed.error : isRecord(parsed.error) && typeof parsed.error.message === 'string' ? parsed.error.message : undefined
  if (reported !== undefined && oneLine(reported) !== '') return failure('cli_failed', oneLine(reported))
  const last = outcome.stderr.split('\n').map(l => oneLine(l)).filter(Boolean).at(-1)
  return failure('cli_failed', last ?? `Could not ${action} (exit code ${outcome.exitCode ?? 'unknown'}).`)
}

export function jsonOf(outcome: CliOutcome, action: string): { readonly ok: true; readonly json: JsonObject } | CockpitFailure {
  if (outcome.spawnError !== undefined || outcome.timedOut || outcome.exitCode !== 0) return describeCliFailure(outcome, action)
  const json = parseCliJson(outcome.stdout)
  return json === undefined ? failure('bad_output', `The Xerxes runtime answered with something this app cannot read while trying to ${action}.`) : { ok: true, json }
}

export interface HubInfo {
  readonly hubId: string | null; readonly fingerprint: string | null; readonly publicOrigin: string | null
  readonly version: string | null; readonly relayOrigin?: string | null
}
export function parseHubInfo(json: JsonObject): HubInfo | CockpitFailure {
  const origin = json.public_origin
  if (origin !== undefined && origin !== null && typeof origin !== 'string') return failure('bad_output', 'The Hub reported a web address this app cannot read.')
  const fingerprint = text(json.fingerprint, 200), hubId = text(json.hub_id, 200)
  if (fingerprint === undefined && hubId === undefined) return failure('bad_output', 'That did not look like a Xerxes Hub answer. Check the address.')
  const relayOrigin = optRelay(json.relay_origin)
  return {
    hubId: hubId ?? null, fingerprint: fingerprint ?? null,
    publicOrigin: typeof origin === 'string' && origin.trim() !== '' ? origin.trim() : null,
    version: text(json.version, 64) ?? null, ...(relayOrigin === null ? {} : { relayOrigin }),
  }
}

export interface LocalInitInfo {
  readonly hubId: string | null; readonly fingerprint: string | null; readonly version: string | null
  readonly localOrigin: string; readonly publicOrigin: string | null; readonly relayOrigin: string | null
  readonly roomId: string | null; readonly dualMode: boolean; readonly machineId: string | null
  readonly enrolled: boolean; readonly running: boolean
  readonly tailscaleApprovalUrl?: string | null; readonly tailscaleServeError?: string | null
}
export function parseLocalInit(json: JsonObject): LocalInitInfo | CockpitFailure {
  const localRaw = text(json.local_origin, 320)
  if (localRaw === undefined) return failure('bad_output', 'The local Hub did not report its loopback address.')
  let localOrigin: string
  try { localOrigin = parseHubOrigin(localRaw) } catch (e) { return failure('bad_output', e instanceof Error ? e.message : 'The local Hub address is not valid.') }
  const publicOrigin = optOrigin(json.public_origin), relayOrigin = optRelay(json.relay_origin)
  const approval = tailscaleApprovalUrl(json.tailscale_approval_url), serveError = text(json.tailscale_serve_error, 300)
  return {
    hubId: text(json.hub_id, 200) ?? null, fingerprint: text(json.fingerprint, 200) ?? null, version: text(json.version, 64) ?? null,
    localOrigin, publicOrigin, relayOrigin, roomId: text(json.room_id, 128) ?? null,
    dualMode: typeof json.dual_mode === 'boolean' ? json.dual_mode : (relayOrigin !== null && publicOrigin !== null),
    machineId: text(json.machine_id, 200) ?? null, enrolled: json.enrolled === true, running: json.running === true,
    ...(approval === null ? {} : { tailscaleApprovalUrl: approval }),
    ...(serveError === undefined ? {} : { tailscaleServeError: oneLine(serveError) }),
  }
}

export function parseTailscaleToggle(json: JsonObject): CockpitTailscaleResult | CockpitFailure {
  if (typeof json.enabled !== 'boolean') return failure('bad_output', 'The Hub answered the Tailscale request with something this app cannot read.')
  return {
    enabled: json.enabled, tailscaleOrigin: optOrigin(json.tailscale_origin), active: json.active === true,
    approvalUrl: tailscaleApprovalUrl(json.approval_url), note: typeof json.error === 'string' && oneLine(json.error) !== '' ? oneLine(json.error) : null,
  }
}

export function parseRelayStatus(json: JsonObject, fallbackTailscaleOrigin: string | null = null): CockpitRelayStatus | CockpitFailure {
  const rotated = json.rotated === true
  if (typeof json.enabled !== 'boolean' && !rotated) return failure('bad_output', 'The Hub answered the relay request with something this app cannot read.')
  const enabled = rotated ? true : json.enabled === true, relayOrigin = optRelay(json.relay_origin)
  const tailscaleOrigin = json.tailscale_origin === null ? null : typeof json.tailscale_origin === 'string' && json.tailscale_origin.trim() !== '' ? optOrigin(json.tailscale_origin) : fallbackTailscaleOrigin
  const dualMode = typeof json.dual_mode === 'boolean' ? json.dual_mode : (enabled && relayOrigin !== null && tailscaleOrigin !== null)
  return { enabled, relayOrigin, roomId: text(json.room_id, 128) ?? null, tailscaleOrigin, dualMode }
}

export function parseLocalStatus(json: JsonObject): CockpitLocalStatus | CockpitFailure {
  if (typeof json.running !== 'boolean') return failure('bad_output', 'The local Hub answered its status check with something this app cannot read.')
  return {
    running: json.running, pid: typeof json.pid === 'number' && Number.isInteger(json.pid) && json.pid > 0 ? json.pid : null,
    httpReady: isRecord(json.listeners) && json.listeners.http === true, workspaceCount: Array.isArray(json.workspaces) ? json.workspaces.length : 0,
  }
}

export function parsePairing(json: JsonObject): CockpitPairing | CockpitFailure {
  const id = checkPairingId(json.pairing_id), code = checkComparisonCode(json.comparison_code)
  const url = text(json.url, 4096), expires = text(json.expires_at, 64)
  if (!id.ok || !code.ok || !url || !expires || !/^https?:\/\//i.test(url)) return failure('bad_output', 'The Hub answered the pairing request with something this app cannot read.')
  return { pairingId: id.value, url, comparisonCode: code.value, expiresAt: expires, confirmRequired: json.confirm_required !== false, qrDataUrl: qrDataUrl(json.qr_svg) ?? null }
}

export function parseConfirm(json: JsonObject): { readonly deviceId: string } | CockpitFailure {
  const deviceId = text(json.device_id, 200)
  return deviceId === undefined ? failure('bad_output', 'The Hub did not say which device was confirmed.') : { deviceId }
}

export function parseMachines(json: JsonObject): readonly CockpitMachine[] | CockpitFailure {
  if (!Array.isArray(json.machines)) return failure('bad_output', 'The Hub sent a machine list this app cannot read.')
  const out: CockpitMachine[] = []
  for (const raw of json.machines.slice(0, 100) as unknown[]) {
    if (!isRecord(raw)) continue
    const id = text(raw.id, 200)
    if (!id) continue
    const projects: CockpitProject[] = []
    if (Array.isArray(raw.projects)) {
      for (const item of raw.projects.slice(0, 500) as unknown[]) {
        if (!isRecord(item)) continue
        const workspaceId = text(item.workspace_id, 200)
        if (workspaceId) projects.push({ workspaceId, projectDir: text(item.project_dir, 4096) ?? '', label: text(item.label, 300) ?? workspaceId, health: text(item.health, 40) ?? 'unknown' })
      }
    }
    out.push({ id, label: text(raw.label, 300) ?? id, endpointKind: text(raw.endpoint_kind, 40) ?? 'unknown', discover: raw.discover === true, projects })
  }
  return out
}

export function parseLink(json: JsonObject): CockpitLink | CockpitFailure {
  const machineId = text(json.machine_id, 200)
  if (!machineId) return failure('bad_output', 'The Hub did not report which machine was linked.')
  if (json.enrolled !== true) return failure('cli_failed', 'The Hub was added, but this Mac did not accept it. Try linking again.')
  return { machineId, remoteSocket: text(json.remote_socket, 4096) ?? '', servicePath: text(json.service_path, 4096) ?? null }
}

export function parseDevices(json: JsonObject): readonly CockpitDevice[] | CockpitFailure {
  if (!Array.isArray(json.devices)) return failure('bad_output', 'The Hub sent a device list this app cannot read.')
  const out: CockpitDevice[] = []
  for (const raw of json.devices.slice(0, 200) as unknown[]) {
    if (!isRecord(raw)) continue
    const id = checkDeviceId(raw.id)
    if (id.ok) out.push({ id: id.value, userId: text(raw.user_id, 200) ?? '', displayName: text(raw.display_name, 120) ?? '', label: text(raw.label, 120) ?? id.value, status: text(raw.status, 40) ?? 'unknown', createdAt: text(raw.created_at, 64) ?? null, lastSeenAt: text(raw.last_seen_at, 64) ?? null, revokedAt: text(raw.revoked_at, 64) ?? null })
  }
  return out
}

export interface SyncSshInfo { readonly syncedCount: number; readonly totalSaved: number; readonly skippedCount: number }
export function parseSyncSsh(json: JsonObject): SyncSshInfo | CockpitFailure {
  const syncedCount = typeof json.synced_count === 'number' && Number.isInteger(json.synced_count) && json.synced_count >= 0 ? json.synced_count : Array.isArray(json.synced) ? json.synced.length : undefined
  const totalSaved = typeof json.total_saved === 'number' && Number.isInteger(json.total_saved) && json.total_saved >= 0 ? json.total_saved : undefined
  if (syncedCount === undefined || totalSaved === undefined) return failure('bad_output', 'The Hub answered the SSH sync request with something this app cannot read.')
  return { syncedCount, totalSaved, skippedCount: Array.isArray(json.skipped) ? json.skipped.length : Math.max(0, totalSaved - syncedCount) }
}

export function parseRevokeDevice(json: JsonObject): { readonly deviceId: string } | CockpitFailure {
  const checked = checkDeviceId(json.device_id)
  return checked.ok ? { deviceId: checked.value } : failure('bad_output', 'The Hub did not confirm which device was revoked.')
}

export const isFailure = (value: object): value is CockpitFailure => (value as { ok?: unknown }).ok === false
