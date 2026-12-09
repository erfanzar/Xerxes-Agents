// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
//
// GatewayClient — the TS side of the Xerxes TUI ⇄ daemon seam. It connects to
// the per-user Unix domain socket published by the Bun TypeScript daemon
// (spawning that daemon if none is reachable), speaks newline-delimited
// JSON-RPC 2.0, and demuxes responses (carry `id`) from streaming events
// (`method === "event"`). See `xerxes/src/ui/PROTOCOL.md` for the frozen contract.
//
// The transport is a Unix socket (Node `net`) rather than child stdio.

import { releaseIdleProjectDaemon } from './lib/daemonMigration.js'
import { type ChildProcess, execFile, execFileSync, spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { EventEmitter } from 'node:events'
import { existsSync, readdirSync, readFileSync, realpathSync, rmSync } from 'node:fs'
import { promisify } from 'node:util'
import { connect, type Socket } from 'node:net'
import { homedir } from 'node:os'
import { basename, dirname, isAbsolute, join, posix, resolve, win32 } from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  adaptDaemonEvent,
  looksLikeInternalUserPrompt,
  sessionInfoFromInit,
  transcriptFromStoredMessages,
  usageFromStatus
} from './gatewayAdapter.js'
import type {
  AcpAgentsParams,
  AcpAgentsResponse,
  AcpAuthMethodInfo,
  AcpAuthenticateParams,
  AcpAuthenticateResponse,
  AcpAvailableCommand,
  AcpCancelParams,
  AcpCancelResponse,
  AcpCatalogParams,
  AcpCatalogResponse,
  AcpConnectParams,
  AcpConnectResponse,
  AcpDisconnectParams,
  AcpDisconnectResponse,
  AcpDiscoveredSkill,
  AcpExternalAgentInfo,
  AcpExternalConfigOption,
  AcpForkParams,
  AcpForkResponse,
  AcpLoginParams,
  AcpLoginPhase,
  AcpLoginResponse,
  AcpRuntimeCapabilities,
  AcpSessionBinding,
  AcpSessionSummary,
  AcpSessionsParams,
  AcpSessionsResponse,
  AcpSetConfigOptionParams,
  AcpSetConfigOptionResponse,
  AcpSetModeParams,
  AcpSetModeResponse,
  AcpSetModelParams,
  AcpSetModelResponse,
  AnyEvent,
  ApprovalResponseKind,
  BtwEventPayload,
  GatewayTranscriptMessage,
  LiveSessionStatus,
  LearningListResponse,
  LearningReviewParams,
  LearningReviewResponse,
  SessionInflightTurn,
  SessionInflightTool,
  SideQuestionParams,
  SideQuestionResponse,
  SubagentSnapshotPayload,
  SwarmActivateParams,
  SwarmActivateResponse,
  SwarmBoardParams,
  SwarmBoardResponse,
  SwarmInspectParams,
  SwarmKillParams,
  SwarmKillResponse,
  SwarmMemberInspectResponse,
  SwarmModelParams,
  SwarmModelResponse,
  SwarmPostParams,
  SwarmPostResponse,
  SwarmStatusSnapshot
} from './gatewayTypes.js'
import { normalizeEventType } from './gatewayTypes.js'
import { controlChannelPath, isWindows } from './lib/hostPlatform.js'
import { ImageAttachmentError, loadImageAttachment, resolveAttachmentPath } from './lib/imageAttachment.js'
import { normalizeSwarmBoardResponse, normalizeSwarmInspectResponse, normalizeSwarmStatus } from './lib/swarmFormat.js'
import type { SessionInfo, Usage } from './types.js'
import { compact } from './lib/compact.js'

const MAX_GATEWAY_LOG_LINES = 200
const MAX_LOG_LINE_BYTES = 4096
/** Matches the daemon socket protocol cap for one newline-delimited JSON-RPC frame. */
export const MAX_GATEWAY_FRAME_BYTES = 16 * 1024 * 1024
const STARTUP_TIMEOUT_MS = Math.max(
  5000,
  Number.parseInt(process.env.XERXES_TUI_STARTUP_TIMEOUT_MS ?? '15000', 10) || 15000
)
const REQUEST_TIMEOUT_MS = Math.max(
  30000,
  Number.parseInt(process.env.XERXES_TUI_RPC_TIMEOUT_MS ?? '120000', 10) || 120000
)
const DAEMON_IDENTITY_TIMEOUT_MS = Math.min(5000, STARTUP_TIMEOUT_MS)
/** Bound a single socket connect/detach attempt so a wedged listener cannot stall startup. */
const SOCKET_OPERATION_TIMEOUT_MS = 2000
/** One extra identity probe absorbs a daemon that is briefly busy during startup. */
const DAEMON_IDENTITY_ATTEMPTS = 2
// A bundled daemon is normally ready in 85-105 ms. A 25 ms cadence reaches
// it within one short interval without a busy loop or the old 150 ms stall.
export const DAEMON_CONNECT_RETRY_MS = 25
// Bound the session-id → session-key map: a long-lived TUI switching through
// many sessions must not grow it without limit. Insertion order doubles as
// recency, so eviction simply drops the oldest entry (simple LRU).
const MAX_SESSION_KEYS = 200
// Turn-stream frames a session snapshot already reproduces (its transcript,
// inflight assistant/thinking/tools, and subagent trail). Replaying one that
// arrived before the snapshot was answered would draw it a second time.
const SNAPSHOT_COVERED_EVENTS: ReadonlySet<string> = new Set([
  'turn_begin',
  'text_part',
  'think_part',
  'turn_end',
  'step_interrupted',
  'tool_call',
  'tool_call_part',
  'tool_result',
  'subagent_event'
])

// ── Path resolution (v35 daemon path contract) ───────────────────────────

/** `$XERXES_HOME` or `~/.xerxes`. */
function xerxesHome(): string {
  const override = (process.env.XERXES_HOME ?? '').trim()
  if (override === '~') return homedir()
  if (override.startsWith('~/') || override.startsWith('~\\')) return resolve(homedir(), override.slice(2))
  return override ? resolve(override) : join(homedir(), '.xerxes')
}

/** Canonical project dir: nearest git root when available, otherwise cwd. */
export function resolveProjectDir(projectDir?: string): string {
  // Synchronous by design: this runs exactly once per process, in the
  // GatewayClient constructor before the renderer mounts, so the ~10ms git
  // call can never freeze a live frame loop. Every mid-session subprocess
  // (git head, ps identity probe) uses the async helpers instead.
  const raw = resolve(projectDir ?? process.cwd())
  try {
    const root = execFileSync('git', ['-C', raw, 'rev-parse', '--show-toplevel'], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore']
    }).trim()
    if (root) {
      return realpathSync(root)
    }
  } catch {
    // Fall through to raw path canonicalization for non-git directories.
  }
  try {
    return realpathSync(raw)
  } catch {
    return raw
  }
}

/**
 * Per-user control-channel + pid paths. `XERXES_DAEMON_SOCKET` overrides the
 * channel address while retaining the deterministic per-user pid path.
 *
 * Windows gets a named pipe rather than a Unix socket; `node:net` connects to
 * either through the same `path` option. This must derive the identical address
 * to `daemon/paths.ts`, or the TUI looks for the daemon somewhere it never bound
 * and starts a second one.
 */
export function daemonPaths(
  projectDir: string,
  platform: NodeJS.Platform = process.platform
): { socketPath: string; pidPath: string } {
  const digest = 'global-' + createHash('sha256').update(xerxesHome(), 'utf8').digest('hex').slice(0, 16)
  const base = join(xerxesHome(), 'daemon')
  const override = (process.env.XERXES_DAEMON_SOCKET ?? '').trim()
  return {
    socketPath: override || controlChannelPath(base, digest, platform),
    pidPath: join(base, `${digest}.pid`)
  }
}

/**
 * Deterministic per-build fallback socket + pid paths used when the shared
 * per-user global socket is already owned by a different Xerxes install (such
 * as the macOS Desktop app running alongside a source checkout).
 */
export function buildScopedDaemonPaths(
  expectedBuildId: string,
  platform: NodeJS.Platform = process.platform
): { socketPath: string; pidPath: string } {
  const globalDigest = 'global-' + createHash('sha256').update(xerxesHome(), 'utf8').digest('hex').slice(0, 16)
  const buildTag = expectedBuildId.trim().replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 8) || 'local'
  const scopedDigest = `${globalDigest}-${buildTag}`
  const base = join(xerxesHome(), 'daemon')
  return {
    socketPath: controlChannelPath(base, scopedDigest, platform),
    pidPath: join(base, `${scopedDigest}.pid`)
  }
}

const SCOPED_PID_FILE_RE = /^(global-[0-9a-f]{16})-([a-zA-Z0-9_-]{1,32})\.pid$/
const SCOPED_SOCK_FILE_RE = /^(global-[0-9a-f]{16})-([a-zA-Z0-9_-]{1,32})\.sock$/

export interface ReapBuildScopedDaemonsResult {
  readonly cleanedFiles: readonly string[]
  readonly requestedShutdown: readonly number[]
  readonly skippedBusyOrForeign: readonly number[]
}

export interface ReapBuildScopedDaemonsInput {
  readonly daemonDir: string
  readonly launch: BunDaemonLaunch
  readonly platform?: NodeJS.Platform
  readonly targetPidPath: string
  readonly targetSocketPath: string
  readonly isAlive?: (pid: number) => boolean
  readonly listDir?: (dir: string) => readonly string[]
  readonly probeCommand?: (pid: number) => Promise<string>
  readonly readPid?: (pidPath: string) => number | undefined
  readonly removeFile?: (filePath: string) => void
  readonly requestRestartIfIdle?: (socketPath: string, reason: string) => Promise<boolean>
}

function sendOneShotRestartIfIdle(socketPath: string, reason: string, timeoutMs = 1500): Promise<boolean> {
  return new Promise<boolean>(res => {
    const sock = connect({ path: socketPath })
    let settled = false
    let buf = ''
    const finish = (ok: boolean) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      sock.destroy()
      res(ok)
    }
    const timer = setTimeout(() => finish(false), timeoutMs)
    timer.unref?.()
    sock.once('error', () => finish(false))
    sock.once('close', () => finish(false))
    sock.once('connect', () => {
      sock.write(
        JSON.stringify({
          jsonrpc: '2.0',
          id: 1,
          method: 'runtime.restart_if_idle',
          params: { requested_by: reason }
        }) + '\n'
      )
    })
    sock.on('data', chunk => {
      buf += chunk.toString('utf8')
      const nl = buf.indexOf('\n')
      if (nl < 0) return
      try {
        const frame = JSON.parse(buf.slice(0, nl)) as { result?: { ok?: unknown } }
        finish(frame?.result?.ok === true)
      } catch {
        finish(false)
      }
    })
  })
}

/**
 * Reap superseded build-scoped fallback daemons from the same Xerxes install.
 *
 * Every source-checkout edit changes `buildId`, which used to spawn a brand-new
 * detached build-scoped daemon (`global-<hash>-<buildTag>.sock`) and leave all
 * previous ones alive indefinitely. Before spawning/attaching to a new build
 * tag, ask idle older siblings owned by the same install to shut down cleanly
 * and remove dead `.pid`/`.sock` artifacts. Foreign installs (such as Desktop's
 * bundled runtime) and busy daemons are never touched.
 */
export async function reapSupersededBuildScopedDaemons(
  input: ReapBuildScopedDaemonsInput
): Promise<ReapBuildScopedDaemonsResult> {
  const platform = input.platform ?? process.platform
  const targetPidName = basename(input.targetPidPath)
  const targetMatch = SCOPED_PID_FILE_RE.exec(targetPidName)
  if (!targetMatch?.[1] || !targetMatch[2]) {
    return { cleanedFiles: [], requestedShutdown: [], skippedBusyOrForeign: [] }
  }
  const targetGlobalDigest = targetMatch[1]
  const targetBuildTag = targetMatch[2]
  const listDir = input.listDir ?? ((dir: string) => {
    try { return readdirSync(dir) } catch { return [] }
  })
  const readPid = input.readPid ?? pidFromFile
  const isAlive = input.isAlive ?? processIsAlive
  const probeCommand = input.probeCommand ?? daemonProcessCommand
  const removeFile = input.removeFile ?? ((filePath: string) => {
    try { rmSync(filePath, { force: true }) } catch { /* ignore */ }
  })
  const requestRestartIfIdle = input.requestRestartIfIdle ?? sendOneShotRestartIfIdle

  const entries = listDir(input.daemonDir)
  const siblingTags = new Set<string>()
  for (const name of entries) {
    const pm = SCOPED_PID_FILE_RE.exec(name)
    if (pm?.[1] === targetGlobalDigest && pm[2] && pm[2] !== targetBuildTag) {
      siblingTags.add(pm[2])
      continue
    }
    const sm = SCOPED_SOCK_FILE_RE.exec(name)
    if (sm?.[1] === targetGlobalDigest && sm[2] && sm[2] !== targetBuildTag) {
      siblingTags.add(sm[2])
    }
  }

  const cleanedFiles: string[] = []
  const requestedShutdown: number[] = []
  const skippedBusyOrForeign: number[] = []

  await Promise.all(
    [...siblingTags].map(async tag => {
      const siblingDigest = `${targetGlobalDigest}-${tag}`
      const siblingPidPath = join(input.daemonDir, `${siblingDigest}.pid`)
      const siblingSocketPath = controlChannelPath(input.daemonDir, siblingDigest, platform)
      const pid = readPid(siblingPidPath)
      if (pid === undefined || !isAlive(pid)) {
        if (entries.includes(`${siblingDigest}.pid`)) {
          removeFile(siblingPidPath)
          cleanedFiles.push(siblingPidPath)
        }
        if (entries.includes(`${siblingDigest}.sock`)) {
          removeFile(siblingSocketPath)
          cleanedFiles.push(siblingSocketPath)
        }
        return
      }
      const command = await probeCommand(pid).catch(() => '')
      const siblingLaunch: BunDaemonLaunch = {
        binary: input.launch.binary,
        entryPath: input.launch.entryPath,
        args: [
          input.launch.entryPath,
          'daemon',
          '--project-dir',
          input.launch.args[3] ?? '.',
          '--socket',
          siblingSocketPath,
          '--pid-file',
          siblingPidPath
        ]
      }
      if (!daemonCommandMatches(command, siblingLaunch, platform)) {
        skippedBusyOrForeign.push(pid)
        return
      }
      const ok = await requestRestartIfIdle(
        siblingSocketPath,
        `superseded build-scoped daemon replaced by build ${targetBuildTag}`
      ).catch(() => false)
      if (ok) {
        requestedShutdown.push(pid)
      } else {
        skippedBusyOrForeign.push(pid)
      }
    })
  )

  return { cleanedFiles, requestedShutdown, skippedBusyOrForeign }
}

/** Read-only migration address for an already-running project daemon. */
export function legacyProjectDaemonPaths(
  projectDir: string,
  platform: NodeJS.Platform = process.platform
): { socketPath: string; pidPath: string } {
  const digest = createHash('sha256').update(projectDir, 'utf8').digest('hex').slice(0, 16)
  const base = join(xerxesHome(), 'daemon', 'projects')
  const override = (process.env.XERXES_DAEMON_SOCKET ?? '').trim()
  return {
    socketPath: override || controlChannelPath(base, digest, platform),
    pidPath: join(base, `${digest}.pid`)
  }
}

export interface BunDaemonLaunch {
  readonly args: readonly string[]
  readonly binary: string
  readonly entryPath: string
}

export type DaemonBuildDecision = 'current' | 'reject' | 'restart'

export interface DaemonBuildDecisionInput {
  /** Undefined means the connected daemon cannot prove that no child work is active. */
  readonly activeSubagents: number | undefined
  readonly activeTurns: boolean
  readonly actualBuildId: string
  readonly commandMatches: boolean
  readonly daemonPid: number | undefined
  readonly daemonProtocol: number | undefined
  readonly daemonRuntime: string
  readonly expectedBuildId: string
  readonly explicitSocket: boolean
  readonly pidFilePid: number | undefined
}

/** Decide whether one connected daemon can be reused without touching an unrelated process. */
export function daemonBuildDecision(input: DaemonBuildDecisionInput): DaemonBuildDecision {
  if (input.actualBuildId === input.expectedBuildId) {
    return input.daemonRuntime === 'bun-typescript' && input.daemonProtocol === 35 ? 'current' : 'reject'
  }
  if (
    input.explicitSocket ||
    input.daemonRuntime !== 'bun-typescript' ||
    input.daemonProtocol !== 35 ||
    input.daemonPid === undefined ||
    input.pidFilePid !== input.daemonPid ||
    !input.commandMatches ||
    input.activeSubagents === undefined ||
    input.activeSubagents > 0 ||
    input.activeTurns
  ) {
    return 'reject'
  }
  return 'restart'
}

/**
 * Whether a build-mismatched default global daemon belongs to a different
 * Xerxes install (or an unowned v35 Bun daemon), so this client should leave it
 * untouched and isolate onto a deterministic build-scoped socket instead of
 * failing startup.
 */
export function shouldFallbackToBuildScopedDaemon(input: DaemonBuildDecisionInput): boolean {
  if (
    input.explicitSocket ||
    !input.expectedBuildId ||
    input.actualBuildId === input.expectedBuildId ||
    input.daemonRuntime !== 'bun-typescript' ||
    input.daemonProtocol !== 35
  ) {
    return false
  }
  // Same-install daemons either restart in place when idle or report busy work;
  // only daemons not owned by this install fall back to a build-scoped socket.
  const ownedByThisInstall =
    input.daemonPid !== undefined &&
    input.pidFilePid === input.daemonPid &&
    input.commandMatches
  return !ownedByThisInstall
}

const XERXES_INSTALL_ENTRY_TAILS: readonly (readonly [string, string])[] = [
  ['src', 'cli.ts'],
  ['dist', 'cli.js'],
  ['bin', 'xerxes.js']
]

function normalizeDaemonPath(value: string, platform: NodeJS.Platform): string {
  const pathImpl = isWindows(platform) ? win32 : posix
  const normalized = pathImpl.normalize(isWindows(platform) ? value.replaceAll('/', '\\') : value)
  return isWindows(platform) ? normalized.toLowerCase() : normalized
}

function safeRealpath(value: string): string | undefined {
  try {
    return existsSync(value) ? realpathSync(value) : undefined
  } catch {
    return undefined
  }
}

/**
 * Resolve all CLI entry paths belonging to the same Xerxes package install as
 * `entryPath` (`src/cli.ts`, `dist/cli.js`, `bin/xerxes.js` under one package
 * root, plus canonical symlinks). Packaged/standalone entries such as Desktop's
 * `Resources/runtime/cli.js` match only themselves.
 */
function sameInstallDaemonEntries(entryPath: string, platform: NodeJS.Platform): readonly string[] {
  const pathImpl = isWindows(platform) ? win32 : posix
  const rawVariants = new Set<string>([entryPath])
  const resolvedEntry = safeRealpath(entryPath)
  if (resolvedEntry) rawVariants.add(resolvedEntry)

  const candidates = new Set<string>()
  for (const variant of rawVariants) {
    candidates.add(normalizeDaemonPath(variant, platform))
    const clean = pathImpl.normalize(isWindows(platform) ? variant.replaceAll('/', '\\') : variant)
    const file = pathImpl.basename(clean)
    const parentDir = pathImpl.dirname(clean)
    const parentName = pathImpl.basename(parentDir)
    const matchesTail = XERXES_INSTALL_ENTRY_TAILS.some(([dirName, fileName]) =>
      isWindows(platform)
        ? parentName.toLowerCase() === dirName && file.toLowerCase() === fileName
        : parentName === dirName && file === fileName
    )
    if (!matchesTail) continue
    const packageRoot = pathImpl.dirname(parentDir)
    if (!packageRoot || packageRoot === parentDir) continue
    for (const [dirName, fileName] of XERXES_INSTALL_ENTRY_TAILS) {
      const sibling = pathImpl.join(packageRoot, dirName, fileName)
      candidates.add(normalizeDaemonPath(sibling, platform))
      const realSibling = safeRealpath(sibling)
      if (realSibling) candidates.add(normalizeDaemonPath(realSibling, platform))
    }
  }
  return [...candidates]
}

function isExpectedDaemonBinary(binaryPrefix: string, launchBinary: string, platform: NodeJS.Platform): boolean {
  const trimmed = binaryPrefix.trim()
  if (!trimmed) return false
  const normalizedBinary = normalizeDaemonPath(trimmed, platform)
  const normalizedLaunch = normalizeDaemonPath(launchBinary.trim(), platform)
  if (normalizedLaunch && normalizedBinary === normalizedLaunch) return true
  return /(?:^|[\\/])bun(?:\.exe)?$/i.test(trimmed)
}

/**
 * Extract the running daemon CLI entry path when `command` is a Xerxes daemon
 * bound to the exact `--socket` and `--pid-file` in `launch.args`.
 */
export function parseDaemonCommandEntry(
  command: string,
  launch: BunDaemonLaunch,
  platform: NodeJS.Platform = process.platform
): string | undefined {
  const [entryPath, daemon, projectFlag, projectDir, socketFlag, socketPath, pidFlag, pidPath] = launch.args
  if (
    daemon !== 'daemon' ||
    projectFlag !== '--project-dir' ||
    socketFlag !== '--socket' ||
    pidFlag !== '--pid-file' ||
    !entryPath ||
    !projectDir ||
    !socketPath ||
    !pidPath
  ) {
    return undefined
  }
  if ([entryPath, projectDir, socketPath, pidPath].some(value => /[\r\n\0]/.test(value))) {
    return undefined
  }
  // Windows reports a single quoted command line — `"C:\...\bun.exe"
  // "C:\...\cli.ts" daemon --project-dir ...`. Dropping quotes is safe because
  // Windows paths cannot contain `"` and we anchor `--socket` / `--pid-file`.
  const observed = (isWindows(platform) ? command.replaceAll('"', '') : command).trim()
  if (!observed) return undefined

  const normalizedObserved = isWindows(platform) ? observed.toLowerCase() : observed
  const rawSuffix = ` --socket ${socketPath} --pid-file ${pidPath}`
  const normalizedSuffix = isWindows(platform) ? rawSuffix.toLowerCase() : rawSuffix
  if (!normalizedObserved.endsWith(normalizedSuffix)) {
    return undefined
  }

  const beforeSocket = observed.slice(0, observed.length - rawSuffix.length)
  const daemonMarker = ' daemon --project-dir '
  const markerIndex = beforeSocket.indexOf(daemonMarker)
  if (markerIndex <= 0) return undefined

  const observedProjectDir = beforeSocket.slice(markerIndex + daemonMarker.length)
  if (
    !observedProjectDir.trim() ||
    observedProjectDir.includes(' --socket ') ||
    observedProjectDir.includes(' --pid-file ')
  ) {
    return undefined
  }

  const beforeDaemon = beforeSocket.slice(0, markerIndex)
  for (let index = 0; index < beforeDaemon.length; index += 1) {
    if (beforeDaemon[index] !== ' ') continue
    const left = beforeDaemon.slice(0, index)
    const right = beforeDaemon.slice(index + 1).trim()
    if (right && isExpectedDaemonBinary(left, launch.binary, platform)) {
      return right
    }
  }
  return undefined
}

/** Verify the running daemon belongs to this Xerxes install on this control channel before automatic restart. */
export function daemonCommandMatches(
  command: string,
  launch: BunDaemonLaunch,
  platform: NodeJS.Platform = process.platform
): boolean {
  const expectedEntry = launch.args[0]
  if (!expectedEntry) return false
  const observedEntry = parseDaemonCommandEntry(command, launch, platform)
  if (!observedEntry) return false
  const candidates = new Set(sameInstallDaemonEntries(expectedEntry, platform))
  if (candidates.has(normalizeDaemonPath(observedEntry, platform))) {
    return true
  }
  const realObserved = safeRealpath(observedEntry)
  return realObserved ? candidates.has(normalizeDaemonPath(realObserved, platform)) : false
}

type Environment = Readonly<Record<string, string | undefined>>

export function bunDaemonEnvironment(expectedBuildId: string, environment: Environment = process.env): NodeJS.ProcessEnv {
  return {
    ...environment,
    ...(expectedBuildId ? { XERXES_DAEMON_BUILD_ID: expectedBuildId } : {})
  }
}

const NATIVE_UNSUPPORTED_RPC_GUIDANCE: Readonly<Record<string, string>> = Object.freeze({
  'delegation.pause': 'Native subagent delegation controls are not configured in this daemon.',
  'delegation.status': 'Native subagent delegation status is not configured in this daemon.',
  'model.disconnect': 'Use the native /provider flow to change or remove a provider profile.',
  'model.save_key': 'Use the native /provider flow to save provider credentials.',
  'plugins.manage': 'Use /plugins to inspect, install, enable, disable, reload or uninstall native plugins when the host supports management.',
  'process.stop': 'Use /runs or /terminals to inspect and cancel background work; /stop cancels the active turn.',
  'reload.env': 'Restart the Bun daemon after changing environment values; live .env reload is unavailable.',
  'reload.mcp': 'Use /reload-mcp for native MCP reload, or /config mcp to edit server settings.',
  'rollback.diff': 'Use /rollback diff <snapshot-id> to preview the native snapshot restore.',
  'rollback.list': 'Use /snapshots for the native snapshot workflow.',
  'rollback.restore': 'Use /rollback <snapshot-id> for the native snapshot workflow.',
  'session.close': 'Native sessions are persistent; use /new or the session switcher instead.',
  'skills.manage': 'Use /skills to inspect, search, install and trust local skills.',
  'skills.reload': 'Use /skills to refresh workspace skill discovery; this legacy reload method is unsupported.',
  'tools.configure': 'Use /preset manage to edit composition tools and /permissions for the active permission mode.',
  'voice.record': 'Native voice capture is not configured in this daemon.',
  'voice.toggle': 'Native voice capture is not configured in this daemon.'
})

/** Explicit error returned when an old UI RPC has no Bun daemon implementation. */
export class NativeDaemonUnsupportedError extends Error {
  readonly method: string

  constructor(method: string) {
    const guidance = NATIVE_UNSUPPORTED_RPC_GUIDANCE[method] ?? 'Use /help to see supported native commands.'
    super(`Native Bun daemon does not implement ${method}. ${guidance}`)
    this.name = 'NativeDaemonUnsupportedError'
    this.method = method
  }
}

/** Render the user-facing startup failure consistently across initial launch and recovery. */
export function formatBunDaemonStartupFailure(error: unknown): string {
  const detail = error instanceof Error ? error.message : String(error)
  return `Bun daemon startup failed: ${detail || 'unknown error'}`
}

/**
 * Resolve the Bun executable and TypeScript runtime entry used for a daemon
 * launched by the UI. Explicit settings win; the unified TypeScript package
 * works from source, build output, or a staged release without ambient setup.
 */
export function bunDaemonLaunch(
  projectDir: string,
  socketPath: string,
  pidPath: string,
  environment: Environment = process.env
): BunDaemonLaunch {
  const binary = firstEnvironmentValue(environment, 'XERXES_TUI_BUN', 'XERXES_BUN') || 'bun'
  const entryPath = resolveBunDaemonEntry(projectDir, environment)
  return {
    binary,
    entryPath,
    args: [entryPath, 'daemon', '--project-dir', projectDir, '--socket', socketPath, '--pid-file', pidPath]
  }
}

/** Resolve a configured or colocated Bun daemon entry point. */
export function resolveBunDaemonEntry(projectDir: string, environment: Environment = process.env): string {
  const configured = firstEnvironmentValue(environment, 'XERXES_TUI_BUN_DAEMON', 'XERXES_BUN_DAEMON')
  if (configured) {
    const entryPath = isAbsolute(configured) ? configured : resolve(projectDir, configured)
    if (!existsSync(entryPath)) {
      throw new Error(`Configured Bun daemon entry does not exist: ${entryPath}`)
    }
    return entryPath
  }

  const uiDirectory = dirname(fileURLToPath(import.meta.url))
  const packageRoot = resolve(uiDirectory, '..', '..')
  const candidates = [
    join(projectDir, 'xerxes', 'src', 'cli.ts'),
    join(projectDir, 'xerxes', 'dist', 'cli.js'),
    join(packageRoot, 'src', 'cli.ts'),
    join(packageRoot, 'dist', 'cli.js'),
    resolve(uiDirectory, '..', 'bin', 'xerxes.js')
  ]
  const entryPath = [...new Set(candidates)].find(candidate => existsSync(candidate))
  if (!entryPath) {
    throw new Error(
      'Could not locate the Bun daemon entry. Set XERXES_TUI_BUN_DAEMON (or XERXES_BUN_DAEMON) to the runtime cli path.'
    )
  }
  return entryPath
}

function firstEnvironmentValue(environment: Environment, ...names: readonly string[]): string {
  for (const name of names) {
    const value = environment[name]?.trim()
    if (value) {
      return value
    }
  }
  return ''
}

/** Convert a daemon slash response into the UI's shell-result shape without masking failures. */
export function shellResultFromSlashResponse(response: Record<string, unknown>): {
  readonly code: number
  readonly stderr: string
  readonly stdout: string
} {
  if (typeof response.code === 'number' && Number.isInteger(response.code)) {
    return {
      code: response.code,
      stdout: typeof response.stdout === 'string' ? response.stdout : '',
      stderr: typeof response.stderr === 'string' ? response.stderr : ''
    }
  }
  if (response.ok === false) {
    return {
      code: 127,
      stdout: '',
      stderr: String(response.error ?? 'Bang-command execution is unavailable in the Bun daemon.')
    }
  }
  return {
    code: 0,
    stdout: typeof response.output === 'string' ? response.output : '',
    stderr: typeof response.stderr === 'string' ? response.stderr : ''
  }
}

// ── Client ──────────────────────────────────────────────────────────────

interface Pending {
  resolve: (value: unknown) => void
  reject: (err: Error) => void
  timer: NodeJS.Timeout
  // Runs while the response line is handled, before any later line on the
  // socket: an awaiting caller resumes only after those were processed too.
  onResponse?: (result: unknown) => void
}

type RpcObject = Record<string, any>

export interface GatewayClientOptions {
  /** Explicitly bound local authority; private frames never become UI events. */
  providerRelay?: (binding: string, frame: Readonly<Record<string, unknown>>, signal: AbortSignal) => Promise<unknown>
  /** SSH-forwarded socket: connect only; never launch or signal a local daemon. */
  externalSocketPath?: string
  /** Private local handoff status: fixed diagnostics only, never remote output. */
  externalStatusPath?: string
  /** Bun executable used when the client must launch a daemon. */
  bunBinary?: string
  /** Bun TypeScript CLI entry used when the client must launch a daemon. */
  bunDaemonPath?: string
  /** Expected source/release build identity supplied by the launching CLI. */
  expectedDaemonBuildId?: string
  projectDir?: string
  /** Connection-local session key; defaults to `tui:<uuid12>`. */
  sessionKey?: string
  /** Parent-prepared live task; its public key is not a credential. */
  preparedSession?: { id: string; key: string }
}

/**
 * Emits:
 *   - `event` (AnyEvent)        every decoded gateway/client event
 *   - any specific event `type` likewise (e.g. `text_part`, `init_done`)
 *   - `close`                   the socket closed
 */
export class GatewayClient extends EventEmitter {
  private readonly providerRelay: GatewayClientOptions['providerRelay']
  private privateRelayCalls = 0
  readonly sessionKey: string
  private readonly projectDir: string
  private readonly externalSocketPath: string | undefined
  private readonly externalStatusPath: string | undefined
  private connectedExternalBefore = false
  private connectionLeaseToken: string | undefined
  private connectionLeaseAttached = false
  private recoverySnapshotRequired = false
  private recoveryDelivery: { sessionId: string; replay: unknown[]; interactions: unknown[]; live: unknown[]; bytes: number } | null = null
  private readonly bunBinary: string | undefined
  private readonly bunDaemonPath: string | undefined
  private readonly expectedDaemonBuildId: string
  private socket: Socket | null = null
  private proc: ChildProcess | null = null
  private nextId = 1
  private readonly pending = new Map<number, Pending>()
  private buffer = ''
  private readonly stderrRing: string[] = []
  private spawnError: Error | null = null
  private spawnedDaemon = false
  private fallbackDaemonPaths: { socketPath: string; pidPath: string } | null = null
  private closed = false
  private startPromise: Promise<void> | null = null
  private activeSessionKey: string
  private readonly sessionKeys = new Map<string, string>()
  /** Most recent approval request per session id; '' key holds the last untagged request. */
  private readonly approvalRequestIds = new Map<string, string>()
  private lastApprovalRequestId = ''
  private readonly silentSockets = new WeakSet<Socket>()
  /** Serializes socket writes so a full kernel buffer applies backpressure instead of growing userland memory. */
  private writeChain: Promise<void> = Promise.resolve()
  private initializeTranscriptCapture: { rows: GatewayTranscriptMessage[]; sessionId: string | null } | null = null

  constructor(opts: GatewayClientOptions = {}) {
    super()
    this.providerRelay = opts.providerRelay
    this.setMaxListeners(100)
    this.bunBinary = opts.bunBinary?.trim() || undefined
    this.bunDaemonPath = opts.bunDaemonPath?.trim() || undefined
    this.expectedDaemonBuildId =
      opts.expectedDaemonBuildId?.trim() || process.env.XERXES_EXPECTED_DAEMON_BUILD_ID?.trim() || ''
    this.externalSocketPath = opts.externalSocketPath
    this.externalStatusPath = opts.externalStatusPath
    this.projectDir = this.externalSocketPath ? (opts.projectDir || '/') : resolveProjectDir(opts.projectDir)
    this.sessionKey = opts.sessionKey ?? `tui:${randomKey()}`
    this.activeSessionKey = this.sessionKey
    if (opts.preparedSession) this.rememberSessionKey(opts.preparedSession.id, opts.preparedSession.key)
  }

  /** Connect, launching the daemon if none is reachable. Concurrent callers share one cold-start attempt. */
  start(): Promise<void> {
    if (this.socket) return Promise.resolve()
    if (this.startPromise) return this.startPromise

    const attempt = this.startOnce()
    this.startPromise = attempt
    void attempt.then(
      () => {
        if (this.startPromise === attempt) this.startPromise = null
      },
      () => {
        if (this.startPromise === attempt) this.startPromise = null
      }
    )
    return attempt
  }

  private async startOnce(): Promise<void> {
    if (this.externalSocketPath) {
      // The owning handoff restores the same socket after an SSH drop. Keep
      // this renderer and its drafts instead of immediately giving up while
      // the replacement ssh process is still authenticating.
      const deadline = Date.now() + (this.connectedExternalBefore ? 30_000 : 0)
      for (;;) {
        if (this.closed) throw new Error('Remote connection cancelled')
        if (await this.tryConnect(this.externalSocketPath)) break
        if (this.externalStatusPath) {
          let failed = false
          try {
            const status: unknown = JSON.parse(readFileSync(this.externalStatusPath, 'utf8'))
            failed = isRecord(status) && status.state === 'failed'
          } catch (error) {
            if (!(error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT')) {
              throw new Error('SSH recovery status is unreadable. Your draft is preserved; exit and reconnect with /machine.')
            }
          }
          // Never display arbitrary sidecar content as an error.
          if (failed) throw new Error('SSH reconnection stopped. Your draft is preserved here. Verify SSH access, then exit and reconnect with /machine.')
        }
        if (Date.now() >= deadline) throw new Error('Remote daemon tunnel is unavailable. Your draft is preserved; copy it before exiting and reconnecting with /machine.')
        await delay(100)
      }
      try {
        const identity = await this.probeDaemonIdentity()
        if (identity.runtime !== 'bun-typescript' || positiveInteger(identity.daemon_protocol) !== 35) {
          throw new Error('Remote daemon protocol is incompatible; update Xerxes on both machines.')
        }
      } catch (error) {
        await this.detachSocketSilently()
        throw error
      }
      this.connectedExternalBefore = true
      this.emitClient('gateway.ready', { socketPath: this.externalSocketPath, spawned: false })
      return
    }
    if (!process.env.XERXES_DAEMON_SOCKET) {
      const legacy = legacyProjectDaemonPaths(this.projectDir)
      if ((process.platform === 'win32' || existsSync(legacy.socketPath)) && await this.tryConnect(legacy.socketPath)) {
        if (!await releaseIdleProjectDaemon((method, params) => this.rawRequest<Record<string, unknown>>(method, params ?? {}, 5000))) {
          this.emitClient('gateway.ready', { socketPath: legacy.socketPath, spawned: false })
          return
        }
        await this.detachSocketSilently()
      }
    }
    const explicitSocket = Boolean(process.env.XERXES_DAEMON_SOCKET?.trim())
    let { socketPath, pidPath } = daemonPaths(this.projectDir)
    this.fallbackDaemonPaths = null

    if (await this.tryConnect(socketPath)) {
      if (await this.ensureConnectedDaemonCurrent(socketPath, pidPath, !explicitSocket)) {
        this.emitClient('gateway.ready', { socketPath, spawned: false })
        return
      }
      const scoped = this.consumeFallbackDaemonPaths()
      if (scoped) {
        socketPath = scoped.socketPath
        pidPath = scoped.pidPath
        const scopedLaunch = bunDaemonLaunch(this.projectDir, socketPath, pidPath, {
          ...process.env,
          ...(this.bunBinary ? { XERXES_TUI_BUN: this.bunBinary } : {}),
          ...(this.bunDaemonPath ? { XERXES_TUI_BUN_DAEMON: this.bunDaemonPath } : {})
        })
        void reapSupersededBuildScopedDaemons({
          daemonDir: dirname(pidPath),
          launch: scopedLaunch,
          targetPidPath: pidPath,
          targetSocketPath: socketPath
        }).catch(() => undefined)
        if (await this.tryConnect(socketPath)) {
          if (await this.ensureConnectedDaemonCurrent(socketPath, pidPath, false)) {
            this.emitClient('gateway.ready', { socketPath, spawned: false })
            return
          }
        }
      }
    }

    // No daemon reachable — launch the Bun runtime and poll until the socket appears.
    this.spawnBunDaemon(socketPath, pidPath)
    const deadline = Date.now() + STARTUP_TIMEOUT_MS
    while (Date.now() < deadline) {
      if (this.spawnError) {
        throw new Error(`could not start Bun daemon: ${this.spawnError.message}`)
      }
      if (this.proc && this.proc.exitCode !== null && this.proc.exitCode !== 0) {
        throw new Error(`daemon exited (code ${this.proc.exitCode}) before becoming ready:\n${this.stderrSnapshot()}`)
      }
      if (await this.tryConnect(socketPath)) {
        if (!(await this.ensureConnectedDaemonCurrent(socketPath, pidPath, false))) {
          throw new Error('newly spawned Bun daemon reported an unexpected build identity')
        }
        this.emitClient('gateway.ready', { socketPath, spawned: true })
        return
      }
      await delay(DAEMON_CONNECT_RETRY_MS)
    }
    throw new Error(`daemon did not become ready within ${STARTUP_TIMEOUT_MS}ms:\n${this.stderrSnapshot()}`)
  }

  private consumeFallbackDaemonPaths(): { socketPath: string; pidPath: string } | null {
    const scoped = this.fallbackDaemonPaths
    this.fallbackDaemonPaths = null
    return scoped
  }

  private tryConnect(socketPath: string): Promise<boolean> {
    return new Promise<boolean>(res => {
      const sock = connect({ path: socketPath })
      let settled = false
      const finish = (connected: boolean) => {
        if (settled) {
          return
        }
        settled = true
        clearTimeout(timer)
        if (!connected) {
          sock.destroy()
        }
        res(connected)
      }
      // A socket path that exists but never answers the connect handshake
      // would otherwise hang startup forever.
      const timer = setTimeout(() => finish(false), SOCKET_OPERATION_TIMEOUT_MS)
      const onError = () => finish(false)
      sock.once('error', onError)
      sock.once('connect', () => {
        sock.removeListener('error', onError)
        if (settled || this.closed) { sock.destroy(); finish(false); return }
        this.attachSocket(sock)
        finish(true)
      })
    })
  }

  /**
   * Validate a source-checkout build before exposing gateway.ready. A stale
   * daemon is restarted only when its RPC PID, pid file, and exact launch
   * command all prove that it is this project's default local daemon.
   */
  private async ensureConnectedDaemonCurrent(
    socketPath: string,
    pidPath: string,
    allowCrossInstallFallback = false
  ): Promise<boolean> {
    const expectedBuildId = this.expectedDaemonBuildId
    if (!expectedBuildId) {
      return true
    }

    let status: RpcObject
    try {
      status = await this.probeDaemonIdentity()
    } catch (error) {
      await this.detachSocketSilently()
      throw new Error(
        `could not verify Bun daemon build ${expectedBuildId}: ${error instanceof Error ? error.message : String(error)}`
      )
    }

    const actualBuildId = String(status.daemon_build_id ?? '').trim()
    if (
      actualBuildId === expectedBuildId &&
      String(status.runtime ?? '') === 'bun-typescript' &&
      positiveInteger(status.daemon_protocol) === 35
    ) {
      return true
    }
    const daemonPid = positiveInteger(status.pid)
    const pidFilePid = pidFromFile(pidPath)
    const activity = await this.rawRequest<RpcObject>(
      'session.active_list',
      { history_limit: 0 },
      DAEMON_IDENTITY_TIMEOUT_MS
    ).catch(() => null)
    const sessions = activity && Array.isArray(activity.sessions) ? activity.sessions : null
    // Unverified parent or child activity is treated as busy: source refresh
    // must never risk interrupting another TUI's in-flight work.
    const activeTurns =
      sessions === null ||
      sessions.some(row => {
        if (!row || typeof row !== 'object') return true
        const session = row as RpcObject
        return Boolean(String(session.active_turn_id ?? '').trim()) || String(session.status ?? '') === 'working'
      })
    const activeSubagents = nonNegativeInteger(status.active_subagents)
    const launch = bunDaemonLaunch(this.projectDir, socketPath, pidPath, {
      ...process.env,
      ...(this.bunBinary ? { XERXES_TUI_BUN: this.bunBinary } : {}),
      ...(this.bunDaemonPath ? { XERXES_TUI_BUN_DAEMON: this.bunDaemonPath } : {})
    })
    const command = daemonPid === undefined ? '' : await daemonProcessCommand(daemonPid)
    const decisionInput: DaemonBuildDecisionInput = {
      activeSubagents,
      activeTurns,
      actualBuildId,
      commandMatches: daemonCommandMatches(command, launch),
      daemonPid,
      daemonProtocol: positiveInteger(status.daemon_protocol),
      daemonRuntime: String(status.runtime ?? ''),
      expectedBuildId,
      explicitSocket: Boolean(process.env.XERXES_DAEMON_SOCKET?.trim()),
      pidFilePid
    }
    const decision = daemonBuildDecision(decisionInput)

    if (decision === 'current') {
      return true
    }

    const mismatch = `Bun daemon build mismatch (running ${actualBuildId || 'unknown'}, expected ${expectedBuildId})`
    if (decision === 'reject' || daemonPid === undefined) {
      await this.detachSocketSilently()
      if (allowCrossInstallFallback && shouldFallbackToBuildScopedDaemon(decisionInput)) {
        this.fallbackDaemonPaths = buildScopedDaemonPaths(expectedBuildId)
        return false
      }
      // Name the remedy, and name the right one. This used to end every
      // rejection with "restart it explicitly when idle" regardless of why
      // it was rejected — which is actively misleading for a daemon that is
      // already idle and was only refused because its provenance could not
      // be proven. It also never said *how*, leaving you to find the pid.
      const busy = activeTurns || activeSubagents === undefined || activeSubagents > 0
      const stop = daemonPid === undefined
        ? `find its pid in ${pidPath} and stop that process`
        : `stop it with: kill ${daemonPid}`
      const runningEntry = daemonPid === undefined ? undefined : parseDaemonCommandEntry(command, launch)
      const origin = runningEntry ? ` (running ${runningEntry})` : ''

      throw new Error(
        busy
          ? `${mismatch}. A session or subagent is still working, so Xerxes left the daemon running. Retry once it goes idle, or ${stop}, then relaunch.`
          : `${mismatch}. The daemon was not started by this Xerxes install${origin}, so Xerxes will not stop it for you. To continue, ${stop}, then relaunch.`
      )
    }

    const restart = await this.rawRequest<Record<string, unknown>>('runtime.restart_if_idle', { requested_by: `Xerxes TUI with build ${expectedBuildId.slice(0, 12)} (daemon had ${actualBuildId.slice(0, 12) || 'unknown'})` })
    await this.detachSocketSilently()
    if (restart.ok !== true) throw new Error(mismatch + '. The shared runtime is busy or cannot restart safely; existing work was left running.')
    const deadline = Date.now() + 5000
    while (processIsAlive(daemonPid) && Date.now() < deadline) {
      await delay(DAEMON_CONNECT_RETRY_MS)
    }
    if (processIsAlive(daemonPid)) {
      throw new Error(`${mismatch}. The stale local daemon did not stop after SIGTERM.`)
    }
    return false
  }

  /**
   * Probe `runtime.status` with one retry. A daemon mid-compaction or serving a
   * large replay can miss the first short deadline without being unhealthy, and
   * failing startup on that single timeout forced a pointless manual restart.
   */
  private async probeDaemonIdentity(): Promise<RpcObject> {
    let lastError: unknown = null
    for (let attempt = 0; attempt < DAEMON_IDENTITY_ATTEMPTS; attempt++) {
      try {
        return await this.rawRequest<RpcObject>('runtime.status', {}, DAEMON_IDENTITY_TIMEOUT_MS)
      } catch (error) {
        lastError = error
      }
    }
    throw lastError instanceof Error ? lastError : new Error(String(lastError))
  }

  private async detachSocketSilently(): Promise<void> {
    const socket = this.socket
    if (!socket) {
      return
    }
    this.silentSockets.add(socket)
    await new Promise<void>(resolve => {
      // 'close' always follows destroy() on a healthy stream, but never let a
      // misbehaving transport wedge startup behind a listener that never fires.
      const timer = setTimeout(resolve, SOCKET_OPERATION_TIMEOUT_MS)
      socket.once('close', () => {
        clearTimeout(timer)
        resolve()
      })
      socket.destroy()
      // destroy() sets the flag synchronously even when 'close' is deferred to
      // a later tick; a socket already gone needs no wait at all.
      if (socket.destroyed) {
        clearTimeout(timer)
        resolve()
      }
    })
  }

  private attachSocket(sock: Socket): void {
    this.socket = sock
    // A partial line buffered from a dead socket must not prefix the first
    // frame decoded on its replacement.
    this.buffer = ''
    sock.setMaxListeners?.(32)
    sock.setEncoding('utf8')
    sock.on('data', (chunk: string) => this.onData(chunk))
    sock.on('error', err => this.emitClient('gateway.error', { message: String((err as Error).message ?? err) }))
    sock.on('close', () => {
      const active = this.socket === sock
      if (active) {
        this.socket = null
        this.connectionLeaseAttached = false
        if (this.recoveryDelivery) this.recoverySnapshotRequired = true
        this.recoveryDelivery = null
        this.approvalRequestIds.clear()
        this.lastApprovalRequestId = ''
      }
      if (active && !this.closed && !this.silentSockets.has(sock)) {
        this.emitClient('gateway.closed', {})
        this.emit('close')
      }
      if (active) {
        for (const [, p] of this.pending) {
          clearTimeout(p.timer)
          p.reject(new Error('gateway socket closed'))
        }
        this.pending.clear()
      }
    })
  }

  private spawnBunDaemon(socketPath: string, pidPath: string): void {
    const launch = bunDaemonLaunch(this.projectDir, socketPath, pidPath, {
      ...process.env,
      ...(this.bunBinary ? { XERXES_TUI_BUN: this.bunBinary } : {}),
      ...(this.bunDaemonPath ? { XERXES_TUI_BUN_DAEMON: this.bunDaemonPath } : {})
    })
    this.spawnError = null
    this.proc = spawn(launch.binary, launch.args, {
      stdio: ['ignore', 'ignore', 'pipe'],
      detached: true,
      env: bunDaemonEnvironment(this.expectedDaemonBuildId)
    })
    this.spawnedDaemon = true
    this.proc.once('error', error => {
      this.spawnError = error
      this.pushStderr(`Bun daemon launch failed: ${error.message}`)
    })
    this.proc.stderr?.setEncoding('utf8')
    this.proc.stderr?.on('data', (chunk: string) => {
      for (const line of chunk.split('\n')) {
        if (!line) {
          continue
        }
        this.pushStderr(line)
        this.emitClient('gateway.stderr', { line: truncate(line) })
      }
    })
    this.proc.unref()
  }

  // ── Line framing ────────────────────────────────────────────────────

  private exceedsFrameLimit(text: string): boolean {
    if (text.length > MAX_GATEWAY_FRAME_BYTES) return true
    if (text.length * 3 <= MAX_GATEWAY_FRAME_BYTES) return false
    return Buffer.byteLength(text, 'utf8') > MAX_GATEWAY_FRAME_BYTES
  }

  private onData(chunk: string): void {
    this.buffer += chunk
    let nl = this.buffer.indexOf('\n')
    while (nl !== -1) {
      const line = this.buffer.slice(0, nl)
      this.buffer = this.buffer.slice(nl + 1)
      if (this.exceedsFrameLimit(line)) {
        this.closeForOversizedFrame()
        return
      }
      if (line.trim()) {
        this.onLine(line)
      }
      nl = this.buffer.indexOf('\n')
    }
    if (this.exceedsFrameLimit(this.buffer)) {
      this.closeForOversizedFrame()
    }
  }

  private closeForOversizedFrame(): void {
    this.buffer = ''
    this.emitClient('gateway.protocol_error', {
      message: `gateway frame exceeds maximum size of ${MAX_GATEWAY_FRAME_BYTES} bytes`
    })
    this.socket?.destroy()
  }

  private onLine(line: string): void {
    let parsed: unknown
    try {
      parsed = JSON.parse(line)
    } catch {
      this.emitClient('gateway.protocol_error', { line: truncate(line) })
      return
    }

    if (!isRecord(parsed)) {
      this.emitClient('gateway.protocol_error', { line: truncate(line) })
      return
    }
    const frame = parsed as { id?: unknown; method?: unknown; result?: unknown; error?: unknown; params?: unknown }

    // Response/error: carries an `id`.
    if (frame.id !== undefined && frame.id !== null) {
      const pending = this.pending.get(frame.id as number)
      if (!pending) {
        return
      }
      this.pending.delete(frame.id as number)
      clearTimeout(pending.timer)
      if (!frame.error) pending.onResponse?.(frame.result)
      if (frame.error) {
        const error = isRecord(frame.error) ? frame.error : {}
        const code = typeof error.code === 'number' ? ` ${error.code}` : ''
        const message = typeof error.message === 'string' && error.message ? error.message : 'unknown error'
        pending.reject(new Error(`rpc${code}: ${message}`))
      } else {
        pending.resolve(frame.result)
      }
      return
    }

    if (frame.method === 'provider.remote.request') {
      // Intercept before transcript conversion and reconnect buffering. Replies
      // belong to this physical socket only, never its later replacement.
      const socket = this.socket
      const params = frame.params
      if (!socket || !isRecord(params) || typeof params.binding !== 'string' || !/^[a-f0-9]{32}$/.test(params.binding) ||
        typeof params.request_id !== 'string' || !/^[a-f0-9]{32}$/.test(params.request_id)) return
      const answer = (reply: unknown) => {
        if (this.socket !== socket || socket.destroyed) return
        void this.request('provider.remote.reply', { binding: params.binding, request_id: params.request_id, reply }).catch(() => {})
      }
      if (!this.providerRelay || this.privateRelayCalls >= 16) { answer({ error: 'grant_unavailable' }); return }
      // The local authority validates native completion shapes and scope. The
      // renderer only transports the envelope; it loads no provider runtime.
      const request = params.frame
      if (!isRecord(request) || (request.op !== 'next' && request.op !== 'cancel') ||
        typeof request.id !== 'string' || !/^[a-zA-Z0-9_-]{1,64}$/.test(request.id)) { answer({ error: 'invalid_request' }); return }
      const controller = new AbortController()
      const cancel = () => controller.abort()
      socket.once('close', cancel)
      this.privateRelayCalls++
      const deadline = setTimeout(cancel, 60_000)
      deadline.unref?.()
      const aborted = new Promise<unknown>(resolve => controller.signal.addEventListener('abort', () => resolve({ error: 'cancelled' }), { once: true }))
      void Promise.race([Promise.resolve().then(() => this.providerRelay!(params.binding as string, request, controller.signal)), aborted])
        .then(answer, () => answer({ error: 'provider_failed' }))
        .finally(() => { clearTimeout(deadline); socket.removeListener('close', cancel); this.privateRelayCalls-- })
      return
    }

    // Event notification: `{ method: "event", params: { type, payload } }`.
    if (frame.method === 'event' && frame.params && typeof frame.params === 'object') {
      if (this.recoveryDelivery) {
        this.recoveryDelivery.bytes += Buffer.byteLength(line)
        if (this.recoveryDelivery.bytes > 1024 * 1024) {
          this.emitClient('gateway.protocol_error', { message: 'Reconnect event buffer exceeded its limit; reopen the saved session.' })
          this.socket?.destroy()
          return
        }
        this.recoveryDelivery.live.push(parsed)
        return
      }
      const params = frame.params as { type?: string; payload?: Record<string, unknown> }
      const type = typeof params.type === 'string' ? params.type : ''
      if (!type || (params.payload !== undefined && !isRecord(params.payload))) {
        this.emitClient('gateway.protocol_error', { line: truncate(line) })
        return
      }
      const payload = params.payload ?? {}
      if (type === 'approval_request') {
        const requestId = String(payload.id ?? payload.request_id ?? '')
        const sessionId = typeof payload.session_id === 'string' ? payload.session_id : ''
        // Track per session: with several live sessions, a connection-global
        // "last approval" can answer a prompt belonging to a different tab.
        this.lastApprovalRequestId = requestId
        if (sessionId && requestId) {
          // delete+set keeps insertion order as recency for the LRU bound.
          this.approvalRequestIds.delete(sessionId)
          this.approvalRequestIds.set(sessionId, requestId)
          if (this.approvalRequestIds.size > MAX_SESSION_KEYS) {
            const oldest = this.approvalRequestIds.keys().next().value
            if (oldest !== undefined) {
              this.approvalRequestIds.delete(oldest)
            }
          }
        }
      }
      if (normalizeEventType(type) === 'btw_event' && payload.kind === 'tool') {
        const sessionId = typeof payload.session_id === 'string' ? payload.session_id : ''
        const rawTool = isRecord(payload.tool) ? payload.tool : null
        const toolName = rawTool && typeof rawTool.name === 'string' ? rawTool.name.trim() : ''
        if (toolName) {
          const status = rawTool?.status === 'running' || rawTool?.status === 'error' ? rawTool.status : 'done'
          const target = typeof rawTool?.target === 'string' && rawTool.target.trim() ? rawTool.target.trim() : undefined
          const btwPayload: BtwEventPayload = {
            session_id: sessionId,
            request_id: typeof payload.request_id === 'string' ? payload.request_id : '',
            kind: 'tool',
            ...(typeof payload.model === 'string' && payload.model.trim() ? { model: payload.model.trim() } : {}),
            tool: {
              name: toolName,
              ...(target ? { target } : {}),
              status
            }
          }
          const evt: AnyEvent = sessionId
            ? { type: 'btw_event', payload: btwPayload, session_id: sessionId }
            : { type: 'btw_event', payload: btwPayload }
          this.emitEvent(evt)
          return
        }
      }
      for (const evt of adaptDaemonEvent(type, payload)) {
        const sessionId = typeof payload.session_id === 'string'
          ? payload.session_id
          : typeof payload.background_task_id === 'string'
            ? payload.background_task_id
            : ''
        this.emitEvent(sessionId ? ({ ...evt, session_id: sessionId } as AnyEvent) : evt)
      }
      return
    }

    this.emitClient('gateway.protocol_error', { line: truncate(line) })
  }

  // ── Requests ────────────────────────────────────────────────────────

  /** Send a JSON-RPC request and await its result. */
  request(method: 'learning.list', params?: { session_key?: string }): Promise<LearningListResponse>
  request(method: 'learning.review', params: LearningReviewParams): Promise<LearningReviewResponse>
  request(method: 'swarm.status', params?: { session_id?: string | null }): Promise<SwarmStatusSnapshot>
  request(method: 'swarm.board', params?: SwarmBoardParams): Promise<SwarmBoardResponse>
  request(method: 'swarm.post', params: SwarmPostParams): Promise<SwarmPostResponse>
  request(method: 'swarm.kill', params: SwarmKillParams): Promise<SwarmKillResponse>
  request(method: 'swarm.model', params?: SwarmModelParams): Promise<SwarmModelResponse>
  request(method: 'swarm.activate', params?: SwarmActivateParams): Promise<SwarmActivateResponse>
  request(method: 'session.side_question', params: SideQuestionParams): Promise<SideQuestionResponse>
  request(method: 'acp.agents', params?: AcpAgentsParams): Promise<AcpAgentsResponse>
  request(method: 'acp.catalog', params?: AcpCatalogParams): Promise<AcpCatalogResponse>
  request(method: 'acp.connect', params: AcpConnectParams): Promise<AcpConnectResponse>
  request(method: 'acp.disconnect', params?: AcpDisconnectParams): Promise<AcpDisconnectResponse>
  request(method: 'acp.cancel', params?: AcpCancelParams): Promise<AcpCancelResponse>
  request(method: 'acp.set_model', params: AcpSetModelParams): Promise<AcpSetModelResponse>
  request(method: 'acp.set_mode', params: AcpSetModeParams): Promise<AcpSetModeResponse>
  request(method: 'acp.set_config_option', params: AcpSetConfigOptionParams): Promise<AcpSetConfigOptionResponse>
  request(method: 'acp.authenticate', params: AcpAuthenticateParams): Promise<AcpAuthenticateResponse>
  request(method: 'acp.login', params: AcpLoginParams): Promise<AcpLoginResponse>
  request<T = unknown>(method: string, params?: Record<string, unknown>): Promise<T>
  request<T = unknown>(method: string, params: Record<string, unknown> = {}): Promise<T> {
    return this.requestCompat<T>(method, params)
  }

  private async requestCompat<T>(method: string, params: Record<string, unknown>): Promise<T> {
    switch (method) {
      case 'setup.status':
        return this.setupStatus() as Promise<T>

      case 'commands.catalog':
        return this.commandsCatalog() as Promise<T>

      case 'config.get':
        return this.configGet(params) as T

      case 'config.set':
        return this.configSet(params) as Promise<T>

      case 'session.create':
        return this.sessionCreate(params) as Promise<T>

      case 'session.resume':
        return this.sessionResume(params) as Promise<T>

      case 'session.activate':
        return this.sessionActivate(params) as Promise<T>

      case 'session.active_list':
        return this.sessionActiveList(params) as Promise<T>

      case 'session.peek':
        return this.sessionPeek(params) as Promise<T>

      case 'session.list':
        return this.sessionHistoryList(params) as Promise<T>

      case 'session.close':
        throw new NativeDaemonUnsupportedError(method)

      case 'session.delete':
        return this.sessionDelete(params) as Promise<T>

      case 'session.most_recent':
        return this.sessionMostRecent() as Promise<T>

      case 'session.title':
        return this.sessionTitle(params) as Promise<T>

      case 'session.status':
        return this.sessionStatus(params) as Promise<T>

      case 'session.compress':
        return this.sessionCompress(params) as Promise<T>

      case 'session.usage':
        return this.sessionUsage(params) as Promise<T>

      case 'session.save':
        return this.sessionSave(params) as Promise<T>

      case 'session.undo':
        return this.sessionUndo(params) as Promise<T>

      case 'session.interrupt':
        return this.nativeSuccess('cancel', { session_key: this.keyFor(params.session_id) }) as Promise<T>

      case 'session.steer':
        return this.rawRequest<T>('steer', {
          content: String(params.text ?? ''),
          session_key: this.keyFor(params.session_id)
        })

      case 'prompt.submit':
        return this.nativeSuccess('turn.submit', {
          session_key: this.keyFor(params.session_id),
          ...(typeof params.submission_id === 'string' && params.submission_id.trim()
            ? { submission_id: params.submission_id.trim() }
            : {}),
          text: String(params.text ?? ''),
          ...(typeof params.display_text === 'string' ? { display_text: params.display_text } : {}),
          // Validated PendingAttachment entries from the /image command. The
          // daemon re-validates at the turn.submit boundary; a missing or
          // empty list keeps the frame identical to a plain-text submit.
          ...(Array.isArray(params.images) && params.images.length ? { images: params.images } : {})
        }) as Promise<T>

      case 'prompt.background':
        return this.nativeSuccess('turn.background', {
          session_key: this.keyFor(params.session_id),
          text: String(params.text ?? '')
        }) as Promise<T>

      case 'learning.list':
      case 'learning.review':
        return this.rawRequest<T>(method, { ...params, session_key: this.keyFor(params.session_key ?? params.session_id) })

      case 'tool.inventory':
      case 'background.status':
      case 'background.activity':
      case 'terminal.control':
      case 'terminal.inspect':
      case 'terminal.output':
      case 'workspace.filePreview':
      case 'workspace.fileWrite':
      case 'changes.undo':
      case 'monitor.stop':
      case 'monitor.inspect':
      case 'schedule.inspect':
      case 'schedule.pause':
      case 'schedule.cancel':
      case 'snapshot.list':
      case 'snapshot.preview':
      case 'snapshot.restoreFile':
      case 'skill_suggestions':
        return this.rawRequest<T>(method, { ...params, session_key: this.keyFor(params.session_id) })

      case 'slash.exec':
        return this.slashExec(params) as Promise<T>

      case 'command.dispatch':
        return this.slashExec({
          command: `/${String(params.name ?? '')} ${String(params.arg ?? '')}`.trim(),
          session_id: params.session_id
        }) as Promise<T>

      case 'shell.exec':
        return this.shellExec(params) as Promise<T>

      case 'approval.respond':
        return this.approvalRespond(params) as Promise<T>

      case 'clarify.respond':
        return this.clarifyRespond(params) as Promise<T>

      case 'complete.path':
      case 'complete.slash':
        return this.complete(method, params) as Promise<T>

      case 'image.attach':
        return this.imageAttach(params) as Promise<T>

      case 'terminal.resize':
      case 'clipboard.paste':
      case 'paste.collapse':
      case 'input.detect_drop':
      case 'voice.toggle':
      case 'voice.record':
      case 'plugins.manage':
      case 'skills.reload':
      case 'skills.manage':
      case 'delegation.status':
      case 'delegation.pause':
      case 'process.stop':
      case 'reload.mcp':
      case 'reload.env':
      case 'rollback.list':
      case 'rollback.diff':
      case 'rollback.restore':
      case 'tools.configure':
      case 'model.disconnect':
      case 'model.save_key':
        throw new NativeDaemonUnsupportedError(method)

      case 'browser.manage':
        return this.browserManage(params) as Promise<T>

      case 'model.options':
        return this.modelOptions(params) as Promise<T>

      case 'model.models':
        return this.modelModels(params) as Promise<T>

      case 'reasoning.levels':
        return this.reasoningLevels() as Promise<T>

      case 'swarm.status':
        return this.swarmStatus(params as { session_id?: string | null }) as Promise<T>

      case 'swarm.board':
        return this.swarmBoard(params as SwarmBoardParams) as Promise<T>

      case 'swarm.post':
        return this.swarmPost(params as unknown as SwarmPostParams) as Promise<T>

      case 'swarm.kill':
        return this.swarmKill(params as unknown as SwarmKillParams) as Promise<T>

      case 'swarm.model':
        return this.swarmModel(params as SwarmModelParams) as Promise<T>

      case 'swarm.inspect':
        return this.swarmInspect(params as unknown as SwarmInspectParams) as Promise<T>

      case 'swarm.activate':
        return this.swarmActivate(params as SwarmActivateParams) as Promise<T>

      case 'session.side_question':
        return this.sideQuestion(params as unknown as SideQuestionParams) as Promise<T>

      case 'acp.agents':
        return this.acpAgents(params as AcpAgentsParams) as Promise<T>

      case 'acp.catalog':
        return this.acpCatalog(params as AcpCatalogParams) as Promise<T>

      case 'acp.connect':
        return this.acpConnect(params as unknown as AcpConnectParams) as Promise<T>

      case 'acp.disconnect':
        return this.acpDisconnect(params as AcpDisconnectParams) as Promise<T>

      case 'acp.cancel':
        return this.acpCancel(params as AcpCancelParams) as Promise<T>

      case 'acp.set_model':
        return this.acpSetModel(params as unknown as AcpSetModelParams) as Promise<T>

      case 'acp.set_mode':
        return this.acpSetMode(params as unknown as AcpSetModeParams) as Promise<T>

      case 'acp.set_config_option':
        return this.acpSetConfigOption(params as unknown as AcpSetConfigOptionParams) as Promise<T>

      case 'acp.authenticate':
        return this.acpAuthenticate(params as unknown as AcpAuthenticateParams) as Promise<T>

      case 'acp.login':
        return this.acpLogin(params as unknown as AcpLoginParams) as Promise<T>

      case 'acp.sessions':
        return this.acpSessions(params as AcpSessionsParams) as Promise<T>

      case 'acp.fork':
        return this.acpFork(params as AcpForkParams) as Promise<T>

      default:
        return this.rawRequest<T>(method, params)
    }
  }

  private rawRequest<T = unknown>(
    method: string,
    params: Record<string, unknown> = {},
    timeoutMs = REQUEST_TIMEOUT_MS,
    onResponse?: (result: unknown) => void
  ): Promise<T> {
    if (!this.socket) {
      return Promise.reject(new Error('gateway not connected'))
    }
    const id = this.nextId++
    const frame = JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n'
    return new Promise<T>((res, rej) => {
      const timer = setTimeout(() => {
        this.pending.delete(id)
        rej(new Error(`rpc timeout: ${method} (${timeoutMs}ms)`))
      }, timeoutMs)
      this.pending.set(id, { resolve: res as (v: unknown) => void, reject: rej, timer, ...(onResponse ? { onResponse } : {}) })
      this.enqueueWrite(frame).catch(error => {
        clearTimeout(timer)
        // The response may already have settled this id; only reject when the
        // entry is still ours.
        if (this.pending.delete(id)) {
          rej(error instanceof Error ? error : new Error(String(error)))
        }
      })
    })
  }

  /**
   * Serialize frames through a chain gated on the socket's write callback.
   * The callback fires only once the chunk is flushed to the kernel, so when
   * a 20MB image frame fills the buffer, later frames wait here instead of
   * piling up in userland memory.
   */
  private enqueueWrite(frame: string): Promise<void> {
    const next = this.writeChain.then(() => this.writeFrameNow(frame))
    // A failed frame must not poison the chain for everything after it.
    this.writeChain = next.catch(() => {})
    return next
  }

  private writeFrameNow(frame: string): Promise<void> {
    const sock = this.socket
    if (!sock) {
      return Promise.reject(new Error('gateway not connected'))
    }
    return new Promise<void>((resolve, reject) => {
      sock.write(frame, error => (error ? reject(error) : resolve()))
    })
  }

  /**
   * Native daemon operations may return an application-level `{ ok: false }`
   * inside an otherwise valid JSON-RPC response. Convert that to a rejected
   * request so UI callers never render a fabricated success state.
   */
  private async nativeSuccess(
    method: string,
    params: Record<string, unknown>,
    onResponse?: (result: unknown) => void
  ): Promise<RpcObject> {
    const raw = (await this.rawRequest<RpcObject>(method, params, REQUEST_TIMEOUT_MS, onResponse)) as RpcObject

    if (raw.ok === false) {
      throw new Error(String(raw.error ?? `native daemon rejected ${method}`))
    }

    return raw
  }

  /** Fire-and-forget notification (no id, no response expected). */
  notify(method: string, params: Record<string, unknown> = {}): void {
    if (!this.socket) {
      return
    }
    void this.enqueueWrite(JSON.stringify({ jsonrpc: '2.0', method, params }) + '\n').catch(() => {})
  }

  close(): void {
    this.closed = true
    this.startPromise = null
    this.connectionLeaseToken = undefined
    this.connectionLeaseAttached = false
    this.recoverySnapshotRequired = false
    this.recoveryDelivery = null
    const socket = this.socket
    this.socket = null
    // Reject in-flight requests immediately: nulling this.socket first makes
    // the socket 'close' handler skip this map, so without an explicit sweep
    // callers would hang until their 120s timeout fires (and those timers
    // keep the process alive the whole time).
    for (const [, p] of this.pending) {
      clearTimeout(p.timer)
      p.reject(new Error('gateway closed'))
    }
    this.pending.clear()
    socket?.end()
  }

  kill(_reason = ''): void {
    this.close()
    // The daemon owns all projects and survives any individual client.
    this.proc?.stderr?.destroy()
    this.proc = null
    this.emit('exit')
  }

  drain(): void {}

  getLogTail(lines = 20): string {
    return this.stderrRing.slice(-Math.max(1, lines)).join('\n')
  }

  /** Last lines captured from a daemon we spawned (empty if we attached). */
  stderrSnapshot(): string {
    return this.stderrRing.join('\n')
  }

  get didSpawnDaemon(): boolean {
    return this.spawnedDaemon
  }

  /** True once the socket is connected (before any events have been emitted). */
  get connected(): boolean {
    return this.socket !== null
  }

  get hasConnectionLease(): boolean { return this.connectionLeaseToken !== undefined }

  /** Deliver only after the UI restores the owning session identity. Consume
   * once, with pending dialogs authoritative over stale journal requests. */
  finishSessionRecovery(sessionId: string): void {
    const delivery = this.recoveryDelivery
    if (!delivery || delivery.sessionId !== sessionId) return
    this.recoveryDelivery = null
    for (const raw of delivery.replay) {
      if (!isRecord(raw) || !isRecord(raw.params)) continue
      const type = raw.params.type
      if (type === 'approval_request' || type === 'question_request') continue
      if (type === 'notification' && isRecord(raw.params.payload) && raw.params.payload.category === 'history') continue
      this.onLine(JSON.stringify(raw))
    }
    const restored = new Set<string>()
    for (const raw of delivery.interactions) {
      if (!isRecord(raw) || !['approval_request', 'question_request'].includes(String(raw.type)) || !isRecord(raw.payload)) continue
      const requestId = raw.payload.id ?? raw.payload.request_id
      if (typeof requestId === 'string') restored.add(requestId)
      this.onLine(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: raw }))
    }
    for (const raw of delivery.live) {
      // A dialog both re-sent in the snapshot and emitted live while held
      // would otherwise open twice.
      if (isRecord(raw) && isRecord(raw.params) && isRecord(raw.params.payload)
        && (raw.params.type === 'approval_request' || raw.params.type === 'question_request')) {
        const requestId = raw.params.payload.id ?? raw.params.payload.request_id
        if (typeof requestId === 'string' && restored.has(requestId)) continue
      }
      this.onLine(JSON.stringify(raw))
    }
  }

  /** Drop a held delivery whose session switch was superseded or failed
   * before it could be shown; leaving it armed would swallow every later
   * event. Without an id, whatever is held is dropped: the caller's switch
   * is the newest and its answer named no session. */
  discardSessionRecovery(sessionId?: string): void {
    if (sessionId === undefined || this.recoveryDelivery?.sessionId === sessionId) this.recoveryDelivery = null
  }

  private async reclaimConnectionLease(): Promise<boolean> {
    if (!this.connectionLeaseToken || this.connectionLeaseAttached) return false
    const lease = await this.rawRequest<RpcObject>('connection.lease', {
      token: this.connectionLeaseToken, project_dir: this.projectDir
    })
    if (lease.ok === false && lease.code === 'lease_expired') {
      this.connectionLeaseToken = undefined
      return false
    }
    if (lease.ok !== true) throw new Error('Could not reclaim connection ownership. Reconnect without submitting more work.')
    this.connectionLeaseAttached = true
    return true
  }

  private async enableConnectionLease(raw: RpcObject): Promise<void> {
    if (raw.connection_lease_supported !== true || this.connectionLeaseAttached) return
    const lease = await this.rawRequest<RpcObject>('connection.lease', {})
    if (lease.ok !== true || typeof lease.token !== 'string' || !lease.token) {
      throw new Error('Could not enable reconnect protection. No new work was submitted; reconnect and retry.')
    }
    this.connectionLeaseToken = lease.token
    this.connectionLeaseAttached = true
  }

  // ── helpers ─────────────────────────────────────────────────────────

  private async commandsCatalog(): Promise<RpcObject> {
    const raw = await this.rawRequest<RpcObject>('commands.catalog', {}).catch(() => null)
    if (raw && typeof raw === 'object' && Array.isArray(raw.pairs)) {
      return raw
    }
    return this.fallbackCommandsCatalog()
  }

  private async setupStatus(): Promise<RpcObject> {
    const raw = (await this.rawRequest('provider_list', {})) as RpcObject
    const profiles = Array.isArray(raw.profiles) ? raw.profiles : []
    return { provider_configured: profiles.length > 0 }
  }

  private fallbackCommandsCatalog(): RpcObject {
    const pairs: [string, string][] = [
      ['/help', 'show help'],
      ['/new', 'start a new session'],
      ['/resume', 'resume a session'],
      ['/model', 'switch model'],
      ['/provider', 'manage providers'],
      ['/skills', 'list skills'],
      ['/compact', 'compact context'],
      ['/steer', 'steer the active turn'],
      ['/quit', 'quit']
    ]
    return {
      canon: Object.fromEntries(pairs.map(([name]) => [name, name])),
      categories: [{ name: 'core', pairs }],
      pairs,
      skill_count: 0,
      sub: {}
    }
  }

  private configGet(params: Record<string, unknown>): RpcObject {
    const key = String(params.key ?? '')
    if (key === 'full') {
      return {
        config: {
          display: {
            mouse_tracking: 'all',
            show_reasoning: true,
            tui_agents_nudge: true,
            tui_auto_resume_recent: false
          },
          paste_collapse_char_threshold: 12000,
          paste_collapse_threshold: 20,
          voice: {}
        }
      }
    }
    if (key === 'mtime') {
      // The native daemon does not expose the retired file-backed config
      // mtime contract.  A synthetic `Date.now()` made the poller report a
      // configuration change every five seconds even when nothing changed.
      // Zero intentionally disables that compatibility poll until the daemon
      // has a real revision source.
      return { mtime: 0 }
    }
    return { value: '' }
  }

  private async configSet(params: Record<string, unknown>): Promise<RpcObject> {
    const key = String(params.key ?? '')
    const value = String(params.value ?? '')
    if (key === 'model' && value) {
      const scopedValue = value.replace(/\s+--(?:global|tui-session)\s*$/i, '').trim()
      const selection = scopedValue.match(/^(.*?)\s+--provider\s+(.+)$/i)
      const model = (selection?.[1] ?? scopedValue).trim()
      const providerProfile = selection?.[2]?.trim()

      if (!model) {
        throw new Error('model id is required')
      }

      // Bind provider credentials and model in one session-scoped operation.
      // Changing the global provider first could retarget other live chats.
      const raw = await this.nativeSuccess('set_model', {
        model,
        ...(providerProfile ? { provider_profile: providerProfile } : {}),
        session_key: this.keyFor(params.session_id)
      })
      return { value: String(raw.model ?? model) }
    }
    if (key === 'reasoning') {
      // Reasoning is session-scoped for the same reason as model selection:
      // changing one tab must not silently retarget every other live chat.
      const raw = await this.nativeSuccess('set_reasoning', {
        reasoning_effort: value,
        session_key: this.keyFor(params.session_id)
      })
      const effort = String(raw.reasoning_effort ?? value)
      return {
        info: { reasoning_effort: effort },
        value: effort
      }
    }
    if (key === 'mode') {
      const raw = await this.nativeSuccess('set_mode', {
        mode: value,
        session_key: this.keyFor(params.session_id)
      })
      const mode = String(raw.mode ?? value)
      const planMode = raw.plan_mode === true
      return { info: { mode, plan_mode: planMode }, value: mode }
    }
    return { value }
  }

  private async sessionCreate(params: Record<string, unknown>): Promise<RpcObject> {
    // Commit the new key only after the daemon confirms it; a failed
    // initialize must not strand the client on a dead session key.
    const nextSessionKey = `tui:${randomKey()}`
    const finishCapture = this.captureInitializeInfo()

    try {
      const agentId = typeof params.agent_id === 'string' ? params.agent_id.trim() : ''
      const raw = await this.nativeSuccess('initialize', {
        session_owned_turns: true,
        project_dir: this.projectDir,
        session_key: nextSessionKey,
        ...(agentId ? { agent_id: agentId } : {})
      })
      await this.enableConnectionLease(raw)
      const captured = finishCapture()
      const session = (raw.session ?? {}) as RpcObject
      const sessionId = String(session.id ?? '').trim()

      if (!sessionId) {
        throw new Error('native daemon initialize returned no session id')
      }

      this.activeSessionKey = nextSessionKey
      this.rememberSessionKey(sessionId, nextSessionKey)
      return {
        info: await this.sessionInfoFromInitialize(raw, session, captured),
        session_id: sessionId
      }
    } catch (error) {
      finishCapture()
      throw error
    }
  }

  private async sessionResume(params: Record<string, unknown>): Promise<RpcObject> {
    const id = String(params.session_id ?? '')
    // Propose a connection key, then adopt the authoritative key returned by
    // initialize. The daemon may attach a live task or load history under its
    // saved ID; subsequent scoped RPCs must address that actual task.
    const nextSessionKey = id ? (this.sessionKeys.get(id) ?? `tui:${randomKey()}`) : this.sessionKey
    // `initialize` replays persisted history as notifications before its RPC
    // response. Capture those rows at the transport boundary and hydrate the
    // React transcript once: the v35 response intentionally exposes only a
    // numeric `session.messages` count, and forwarding every replay event
    // would otherwise cause one render per historical message. The capture is
    // scoped to the resumed session so tagged rows from other live sessions
    // keep flowing to their own tabs instead of being swallowed.
    const finishCapture = this.captureInitializeInfo(true, id || null)

    try {
      const reclaimed = await this.reclaimConnectionLease()
      // A second drop may lose a journal already drained by initialize. Use
      // the authoritative persisted/inflight snapshot instead of appending
      // an incomplete second journal to the existing turn buffers.
      const preserve = reclaimed && params.preserve_view === true && !this.recoverySnapshotRequired
      const restoringSocket = this.socket
      if (preserve) this.recoveryDelivery = { sessionId: id, replay: [], interactions: [], live: [], bytes: 0 }
      const raw = await this.nativeSuccess('initialize', {
        session_owned_turns: true,
        project_dir: this.projectDir,
        resume_session_id: id,
        session_key: nextSessionKey,
        // A metadata-only preflight does not render history. Ordinary resume
        // still hydrates the transcript; reconnect may retain its existing view.
        ...(preserve || params.history_limit === 0 ? { history_limit: 0 } : {})
      })
      await this.enableConnectionLease(raw)
      const captured = finishCapture()
      const session = (raw.session ?? {}) as RpcObject
      const sessionId = String(session.id ?? '').trim()

      if (!sessionId) {
        throw new Error('native daemon resume returned no session id')
      }
      if (preserve && sessionId !== id) throw new Error('Reconnect returned a different session; the current view was preserved.')
      const reconnected = preserve && Array.isArray(raw.reconnect_events)
      if (preserve && !reconnected) throw new Error('Reconnect journal is unavailable; the current view was preserved. Reopen the saved session.')
      if (this.recoveryDelivery) {
        // Re-target as well as refill. A resume superseded before its caller
        // could drain (a second session switch returns early behind the
        // generation guard in useSessionLifecycle) leaves this object behind;
        // mutating it without moving `sessionId` meant the NEXT session's
        // `finishSessionRecovery(newId)` no longer matched, so the buffer
        // stayed armed and swallowed every event until it hit its 1 MiB cap
        // and destroyed the socket.
        this.recoveryDelivery.sessionId = sessionId
        this.recoveryDelivery.replay = reconnected ? raw.reconnect_events : []
        this.recoveryDelivery.interactions = Array.isArray(raw.pending_interactions) ? raw.pending_interactions : []
      } else if (
        Array.isArray(raw.pending_interactions) && raw.pending_interactions.length
        // Only a caller that is going to render this session will drain the
        // buffer. A metadata-only preflight (`history_limit: 0`, used by the
        // remote-task handoff) never reads `recovery_pending` and never calls
        // `finishSessionRecovery`, so arming here buffered the whole first
        // turn, tripped the cap, and tore down that client's socket — taking
        // its local provider brokers with it.
        && params.history_limit !== 0
      ) {
        this.recoveryDelivery = { sessionId, replay: [], interactions: raw.pending_interactions, live: [], bytes: 0 }
      }

      const responseMessages = transcriptFromStoredMessages(session.messages)
      const messages = responseMessages.length ? responseMessages : captured.transcript
      const messageCount =
        typeof session.message_count === 'number'
          ? session.message_count
          : typeof session.messages === 'number'
            ? session.messages
            : messages.length

      // Same commit-after-confirm rule as sessionCreate: only adopt the key
      // once the daemon accepted the resume.
      const confirmedSessionKey = optionalTrimmedText(session.key) || nextSessionKey
      this.activeSessionKey = confirmedSessionKey
      this.rememberSessionKey(sessionId, confirmedSessionKey)
      const status = liveSessionStatus(session)
      const subagentSnapshots = subagentSnapshotsFromSession(session)
      const title = optionalTrimmedText(session.title)
      const info = await this.sessionInfoFromInitialize(raw, session, captured)
      if (this.socket !== restoringSocket) throw new Error('Connection changed while restoring the session. Retry the connection.')
      this.recoverySnapshotRequired = false
      return {
        reconnected,
        recovery_pending: this.recoveryDelivery !== null,
        info,
        // A resumed session can still be mid-turn (reattach to live work);
        // forward the inflight snapshot exactly like session.activate.
        todos: Array.isArray(session.todos) ? session.todos : undefined,
        inflight: inflightFromSession(session),
        message_count: messageCount,
        messages,
        resumed: sessionId,
        running: status !== 'idle',
        session_id: sessionId,
        status,
        ...(title ? { title } : {}),
        ...(subagentSnapshots ? { subagent_snapshots: subagentSnapshots } : {})
      }
    } catch (error) {
      if (this.recoveryDelivery) this.recoverySnapshotRequired = true
      this.recoveryDelivery = null
      finishCapture()
      throw error
    }
  }

  private async sessionActivate(params: Record<string, unknown>): Promise<RpcObject> {
    const id = String(params.session_id ?? '')
    const nextSessionKey = this.keyFor(id)
    const statusRaw = await this.nativeSuccess('session.status', { session_key: nextSessionKey })
    const statusSession = (statusRaw.session ?? {}) as RpcObject
    const targetCwd = optionalTrimmedText(statusSession.cwd) || this.projectDir
    // session.open is an idempotent attach for an already-live session and,
    // unlike session.status, also moves the daemon connection's active key.
    // Daemon-owned slash commands omit an explicit key, so a status-only
    // activation made them act on the previously selected tab. Pass the
    // target's own cwd because session.open also refreshes an existing
    // session's cwd; using the project root would silently undo a tab-local
    // directory change.
    // session.open moves the daemon's active key before it answers, so the
    // target's untagged turn events, drained notices and pending dialogs start
    // flowing before the UI has reset onto it. Applied now, they would land in
    // the view being left and be wiped by its reset; hold them until the
    // caller has hydrated the snapshot and calls finishSessionRecovery.
    const delivery = { sessionId: id, replay: [] as unknown[], interactions: [] as unknown[], live: [] as unknown[], bytes: 0 }
    this.recoveryDelivery = delivery
    try {
      const raw = await this.nativeSuccess('session.open', {
        project_dir: targetCwd,
        session_key: nextSessionKey
      }, result => {
        // The daemon builds its snapshot after awaiting history, so turn
        // output streamed while session.open ran is already in it; replayed
        // too, the reply would repeat a chunk. Notices and dialogs are not
        // in the snapshot and stay. A refused open never moved the key, and
        // what it held is still the current view's own stream.
        if (!isRecord(result) || result.ok === false) return
        delivery.live = delivery.live.filter(raw => !(isRecord(raw) && isRecord(raw.params)
          && SNAPSHOT_COVERED_EVENTS.has(normalizeEventType(String(raw.params.type ?? '')))))
      })
      const session = (raw.session ?? {}) as RpcObject
      const sessionId = String(session.id ?? '').trim()

      if (!sessionId) {
        throw new Error('native daemon activation returned no session id')
      }

      if (this.recoveryDelivery) {
        this.recoveryDelivery.sessionId = sessionId
        this.recoveryDelivery.interactions = Array.isArray(raw.pending_interactions) ? raw.pending_interactions : []
      }
      this.activeSessionKey = nextSessionKey
      this.rememberSessionKey(sessionId, nextSessionKey)
      const inflight = inflightFromSession(session)
      const subagentSnapshots = subagentSnapshotsFromSession(session)
      const title = optionalTrimmedText(session.title)
      const messages = transcriptFromStoredMessages(session.transcript)
      const status = liveSessionStatus(session)
      const info = await this.sessionInfoFromInitialize(raw, session, { info: null, usage: null })
      return {
        info,
        inflight,
        todos: Array.isArray(session.todos) ? session.todos : undefined,
        message_count: Number(session.message_count ?? session.messages ?? 0),
        // session.open returns the already-live transcript without competing
        // with its running turn.
        messages,
        recovery_pending: this.recoveryDelivery !== null,
        running: status !== 'idle',
        session_id: sessionId,
        session_key: nextSessionKey,
        status,
        ...(title ? { title } : {}),
        ...(subagentSnapshots ? { subagent_snapshots: subagentSnapshots } : {})
      }
    } catch (error) {
      // Release what was held to the current view rather than dropping it:
      // the failed switch leaves the user where they were.
      this.finishSessionRecovery(this.recoveryDelivery?.sessionId ?? id)
      throw error
    }
  }

  private async sessionActiveList(params: Record<string, unknown>): Promise<RpcObject> {
    // Only summary fields are read below. Without history_limit: 0 the daemon
    // embeds every live session's full transcript (archive included) in each
    // row; one long session pushed this 1.5 s poll past the 16 MB socket limit
    // and the daemon dropped the connection on every tick.
    const raw = await this.nativeSuccess('session.active_list', { ...params, history_limit: 0 })
    const rows = Array.isArray(raw.sessions) ? raw.sessions : []
    const sessions = rows.map((row: RpcObject) => {
      const id = String(row.id ?? row.session_id ?? row.key ?? '')
      if (id && row.key) {
        this.rememberSessionKey(id, String(row.key))
      }
      const lastActive = Number(row.last_active)
      const status = liveSessionStatus(row)
      const inflight = isRecord(row.inflight) ? row.inflight : undefined
      const activityText = optionalTrimmedText(inflight?.user)
      // Internal prompts (skill activation, compaction, steers) are runtime
      // scaffolding; they must never become the card's visible activity line.
      const activity = activityText && !looksLikeInternalUserPrompt(activityText) ? activityText : undefined
      const title = optionalTrimmedText(row.title) ?? ''
      return {
        ...optionalSessionLinkFields(row),
        ...(activity ? { activity } : {}),
        current: this.keyFor(id) === this.activeSessionKey,
        id,
        ...(Number.isFinite(lastActive) ? { last_active: lastActive } : {}),
        message_count: Number(row.messages ?? 0),
        model: String(row.model ?? ''),
        preview: title,
        status,
        title
      }
    })
    return { sessions }
  }

  private async sessionHistoryList(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.list', params)
    const rows = Array.isArray(raw.sessions) ? raw.sessions : []
    const sessions = rows.map((row: RpcObject) => {
      const id = String(row.session_id ?? row.id ?? row.key ?? '')
      if (id && row.key) {
        this.rememberSessionKey(id, String(row.key))
      }
      const updatedAt = Date.parse(String(row.updated_at ?? '')) / 1000
      const title = optionalTrimmedText(row.title) ?? ''
      return {
        ...optionalSessionLinkFields(row),
        id,
        message_count: Number(row.message_count ?? row.messages ?? 0),
        preview: title,
        source: 'saved',
        ...(Number.isFinite(updatedAt) ? { last_message_at: updatedAt } : {}),
        // Compatibility for existing UI callers; never fabricate `now`, which
        // makes an unreadable/missing timestamp look like a new conversation.
        started_at: Number.isFinite(updatedAt) ? updatedAt : 0,
        title
      }
    })
    return { sessions }
  }

  private async sessionStatus(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.status', { session_key: this.keyFor(params.session_id), ...(params.history_limit === 0 ? {history_limit: 0} : {}) })
    return params.structured === true ? raw : { output: JSON.stringify(raw.session ?? raw, null, 2) }
  }

  /** Inspect one live session without changing the daemon connection's active key. */
  private async sessionPeek(params: Record<string, unknown>): Promise<RpcObject> {
    const sessionId = String(params.session_id ?? '').trim()
    if (!sessionId) {
      throw new Error('session id is required')
    }

    const raw = await this.nativeSuccess('session.status', { session_key: this.keyFor(sessionId) })
    const session = isRecord(raw.session) ? raw.session : undefined
    if (!session) {
      throw new Error(`live session not found: ${sessionId}`)
    }
    const subagentSnapshots = subagentSnapshotsFromSession(session)

    return {
      todos: Array.isArray(session.todos) ? session.todos : undefined,
      inflight: inflightFromSession(session),
      messages: transcriptFromStoredMessages(session.transcript),
      session_id: String(session.id ?? sessionId),
      status: liveSessionStatus(session),
      ...(subagentSnapshots ? { subagent_snapshots: subagentSnapshots } : {})
    }
  }

  private async sessionMostRecent(): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.most_recent', { project_dir: this.projectDir })
    const session = raw.session as RpcObject | null | undefined

    if (!session || typeof session !== 'object') {
      return {}
    }

    const sessionId = String(session.session_id ?? session.id ?? '').trim()
    return {
      ...(sessionId ? { session_id: sessionId } : {}),
      source: 'saved',
      title: String(session.title ?? '')
    }
  }

  private async sessionDelete(params: Record<string, unknown>): Promise<RpcObject> {
    const requested = String(params.session_id ?? '').trim()

    if (!requested) {
      throw new Error('session id is required')
    }

    const raw = await this.nativeSuccess('session.delete', { session_id: requested })
    const deleted = String(raw.session_id ?? '').trim()

    if (!deleted) {
      throw new Error('native session deletion returned no session id')
    }

    return { deleted }
  }

  private async sessionTitle(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.title', {
      session_key: this.keyFor(params.session_id),
      ...(typeof params.title === 'string' ? { title: params.title } : {})
    })
    return { title: String(raw.title ?? '') }
  }

  private async sessionCompress(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.compress', { session_key: this.keyFor(params.session_id) })
    const compacted = raw.compacted === true
    const before = finiteNumber(raw.tokens_before)
    const after = finiteNumber(raw.tokens_after)
    const tokenLine = before !== undefined && after !== undefined ? `${before} → ${after} tokens` : undefined

    return {
      ...(before === undefined ? {} : { before_tokens: before }),
      ...(after === undefined ? {} : { after_tokens: after }),
      summary: {
        headline: compacted ? 'context compacted' : 'nothing to compress',
        noop: !compacted,
        ...(tokenLine ? { token_line: tokenLine } : {})
      }
    }
  }

  private async sessionSave(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.save', {
      session_key: this.keyFor(params.session_id),
      ...(typeof params.title === 'string' ? { title: params.title } : {})
    })
    const session = raw.session as RpcObject | null | undefined
    const file = typeof session?.path === 'string' ? session.path : ''

    if (!file) {
      throw new Error('native session save returned no transcript path')
    }

    return { file }
  }

  private async sessionUndo(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.undo', { session_key: this.keyFor(params.session_id) })
    return { removed: finiteNumber(raw.dropped) ?? 0 }
  }

  private async browserManage(params: Record<string, unknown>): Promise<RpcObject> {
    const action = String(params.action ?? 'status')
      .trim()
      .toLowerCase()
    const url = typeof params.url === 'string' ? params.url.trim() : ''
    const raw = await this.nativeSuccess('browser.manage', {
      action,
      ...(url ? { url } : {})
    })
    const status = raw.status as RpcObject | undefined

    if (!status || typeof status.connected !== 'boolean') {
      throw new Error('native browser manager returned no connection status')
    }

    return {
      connected: status.connected,
      kind: typeof status.kind === 'string' ? status.kind : 'none',
      pages: Array.isArray(raw.pages) ? raw.pages : [],
      ...(typeof status.endpoint === 'string' ? { url: status.endpoint } : {})
    }
  }

  private async sessionUsage(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.status', { session_key: this.keyFor(params.session_id) })
    return usageFromStatus((raw.session ?? raw) as Record<string, unknown>)
  }

  private async slashExec(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = String(params.command ?? '').trim()
    const command = raw.startsWith('/') || raw.startsWith('!') || raw.startsWith('#') ? raw : `/${raw}`
    // Recovery can require several bounded summarization calls. Keep its RPC
    // alive while read-only status polling continues on the same connection.
    const result = (await (/^\/?compact(?:\s|$)/u.test(command.trim())
      ? this.rawRequest('slash', { command }, 30 * 60_000)
      : this.rawRequest('slash', { command }))) as RpcObject
    if (result.ok === false) {
      return { ...result, output: 'error: ' + String(result.error ?? 'command was rejected') }
    }
    return { ...result, output: typeof result.output === 'string' ? result.output : '' }
  }

  private async shellExec(params: Record<string, unknown>): Promise<RpcObject> {
    const result = await this.rawRequest('slash', { command: `!${String(params.command ?? '')}` })
    return shellResultFromSlashResponse(result as Record<string, unknown>)
  }

  /**
   * `image.attach` is a local TUI operation, not a daemon RPC: the file is
   * read, magic-byte-sniffed, and capped here, and the resulting base64 rides
   * the `images` param of the next `turn.submit` (where the daemon validates
   * it again). Params: `{ path, cwd? }`.
   */
  private async imageAttach(params: Record<string, unknown>): Promise<RpcObject> {
    const rawPath = String(params.path ?? '').trim()
    if (!rawPath) {
      throw new ImageAttachmentError('image.attach requires a path')
    }
    const cwd = typeof params.cwd === 'string' && params.cwd.trim() ? params.cwd : process.cwd()
    const loaded = await loadImageAttachment(resolveAttachmentPath(rawPath, cwd))
    return {
      attached: true,
      data: loaded.data,
      media_type: loaded.mediaType,
      name: loaded.name,
      path: loaded.path,
      size: loaded.size
    }
  }

  respondToPermission(
    requestId: string,
    response: ApprovalResponseKind | 'allow_once' | 'allow_always' | 'reject_once' | 'reject_always' | 'once' | 'session' | 'deny',
    optionId?: string,
    sessionId?: string
  ): Promise<unknown> {
    return this.approvalRespond({
      choice: response,
      ...(optionId ? { option_id: optionId } : {}),
      request_id: requestId,
      ...(sessionId ? { session_id: sessionId } : {})
    })
  }

  private approvalRespond(params: Record<string, unknown>): Promise<unknown> {
    const choice = String(params.choice ?? params.decision ?? '')
    const response =
      choice === 'always' || choice === 'allow_always'
        ? 'always'
        : choice === 'session' || choice === 'approve_for_session'
          ? 'approve_for_session'
        : choice === 'deny' || choice === 'reject' || choice === 'reject_once' || choice === 'reject_always'
          ? 'reject'
          : 'approve'
    const optionId = optionalTrimmedText(params.option_id)
    const sessionId = String(params.session_id ?? '').trim()
    const requestId = String(
      params.request_id || (sessionId ? this.approvalRequestIds.get(sessionId) : '') || this.lastApprovalRequestId
    )
    if (sessionId) {
      this.approvalRequestIds.delete(sessionId)
    }

    return this.rawRequest('permission_response', {
      request_id: requestId,
      response,
      ...(optionId ? { option_id: optionId } : {})
    })
  }

  private clarifyRespond(params: Record<string, unknown>): Promise<unknown> {
    const requestId = String(params.request_id ?? '')
    const [daemonRequestId, questionId = 'q'] = requestId.split(':', 2)
    if (isRecord(params.answers)) {
      const answers: Record<string, string | string[]> = {}
      for (const [key, value] of Object.entries(params.answers)) {
        if (Array.isArray(value)) {
          answers[key] = value.map(item => String(item))
        } else {
          answers[key] = String(value ?? '')
        }
      }
      return this.rawRequest('question_response', {
        answers,
        request_id: daemonRequestId
      })
    }
    const rawAnswer = params.answer
    const answer: string | string[] = Array.isArray(rawAnswer)
      ? rawAnswer.map(item => String(item))
      : String(rawAnswer ?? '')
    return this.rawRequest('question_response', {
      answers: { [questionId]: answer },
      request_id: daemonRequestId
    })
  }

  private async complete(method: string, params: Record<string, unknown>): Promise<RpcObject> {
    const text = method === 'complete.path' ? String(params.word ?? '') : String(params.text ?? '')
    const sessionKey = params.session_id !== undefined ? this.keyFor(params.session_id) : this.activeSessionKey
    const raw = (await this.rawRequest('complete', {
      ...(method === 'complete.path' && typeof params.path_prefix === 'string'
        ? { path_prefix: params.path_prefix }
        : { text }),
      ...(sessionKey ? { session_key: sessionKey } : {})
    })) as RpcObject
    const items = Array.isArray(raw.completions)
      ? raw.completions.map((item: RpcObject) => ({
          display: String(item.label ?? item.value ?? ''),
          group: item.category ? String(item.category) : (item.kind === 'skill' ? 'skills' : undefined),
          ...(item.kind === 'command' || item.kind === 'skill' ? { kind: item.kind } : {}),
          meta: item.meta ? String(item.meta) : undefined,
          ...(typeof item.source === 'string' && item.source ? { source: item.source } : {}),
          text: String(item.value ?? '')
        }))
      : []
    return { items, replace_from: method === 'complete.slash' ? 1 : undefined }
  }

  private async modelOptions(params: Record<string, unknown>): Promise<RpcObject> {
    const [raw, status] = (await Promise.all([
      this.rawRequest('provider_list', {for_model_selection:true,session_key:this.keyFor(params.session_id)}),
      this.rawRequest('session.status', { session_key: this.keyFor(params.session_id) })
    ])) as [RpcObject, RpcObject]
    const profiles = Array.isArray(raw.profiles) ? raw.profiles : []
    const storedActive = profiles.find((profile: RpcObject) => Boolean(profile.active)) as RpcObject | undefined
    const session = status.session && typeof status.session === 'object' ? (status.session as RpcObject) : undefined
    const hasRuntimeProfileIdentity = Boolean(
      session && Object.prototype.hasOwnProperty.call(session, 'profile_name')
    )
    const runtimeProfileName = String(session?.profile_name ?? '').trim()
    const current = hasRuntimeProfileIdentity && raw.local_setup !== true
      ? (profiles.find(
          (profile: RpcObject) =>
            String(profile.name ?? profile.provider ?? '').trim() === runtimeProfileName
        ) as RpcObject | undefined)
      : storedActive
    const currentName = String(current?.name ?? current?.provider ?? '').trim()
    const liveModel = String(session?.model ?? '').trim()

    return {
      model: liveModel || String(current?.model ?? ''),
      provider: currentName,
      providers: profiles.map((profile: RpcObject) => {
        const profileName = String(profile.name ?? profile.provider ?? 'provider')
        return {
          configured_model: (profile.provider === 'kimi-code' && !/^(kimi|k[0-9])(?:[-./]|$)/i.test(String(profile.model ?? ''))) ? '' : String(profile.model ?? ''),
          is_current: Boolean(currentName && profileName === currentName),
          // Shown name ("Claude Code"); the slug stays the stored id (`claude-code`).
          name: String(profile.label ?? '').trim() || profileName,
          provider_type: String(profile.provider ?? ''),
          slug: profileName
        }
      })
    }
  }

  private async modelModels(params: Record<string, unknown>): Promise<RpcObject> {
    const profileName = String(params.profile_name ?? params.profile ?? '').trim()
    if (!profileName) {
      throw new Error('provider profile name is required')
    }
    const raw = await this.nativeSuccess('fetch_models', { profile_name: profileName, for_model_selection:true })
    const models = Array.isArray(raw.models)
      ? [...new Set(raw.models.map(model => String(model).trim()).filter(Boolean))]
      : []

    const catalog = Array.isArray(raw.catalog)
      ? raw.catalog
          .filter((entry): entry is RpcObject => typeof entry === 'object' && entry !== null)
          .map(entry => ({
            id: String(entry.id ?? '').trim(),
            ...(typeof entry.context_limit === 'number' ? { context_limit: entry.context_limit } : {}),
            ...(entry.context_source ? { context_source: String(entry.context_source) } : {}),
            ...(typeof entry.max_output_tokens === 'number'
              ? { max_output_tokens: entry.max_output_tokens }
              : {}),
            ...(entry.output_source ? { output_source: String(entry.output_source) } : {}),
            ...(entry.overridden === true ? { overridden: true } : {}),
            // How the provider itself names the model (Claude Code: "Opus (1M context)").
            ...(typeof entry.display_name === 'string' && entry.display_name.trim() ? { display_name: entry.display_name.trim() } : {}),
            ...(typeof entry.description === 'string' && entry.description.trim() ? { description: entry.description.trim() } : {})
          }))
          .filter(entry => Boolean(entry.id))
      : []

    return {
      models,
      ...(catalog.length ? { catalog } : {}),
      ...(raw.source ? { source: String(raw.source) } : {}),
      ...(raw.warning ? { warning: String(raw.warning) } : {})
    }
  }

  /**
   * Reasoning efforts the active model accepts, as the provider reports them.
   *
   * The list is model-scoped rather than fixed, so the picker asks each time
   * it opens instead of rendering a menu that may not match the model.
   */
  private async reasoningLevels(): Promise<RpcObject> {
    const raw = (await this.nativeSuccess('reasoning_levels', {})) as RpcObject
    const levels = Array.isArray(raw.levels) ? raw.levels : []
    return {
      current: String(raw.current ?? ''),
      default: raw.default ? String(raw.default) : '',
      levels: levels
        .map((entry: RpcObject) => ({
          description: entry.description ? String(entry.description) : '',
          effort: String(entry.effort ?? '').trim()
        }))
        .filter((entry: { effort: string }) => Boolean(entry.effort)),
      source: String(raw.source ?? ''),
      shape: String(raw.shape ?? ''),
      note: String(raw.note ?? '')
    }
  }

  // ── Native Swarm RPC helpers ────────────────────────────────────────

  private swarmSessionParams(sessionId?: unknown): RpcObject {
    const sid = optionalTrimmedText(sessionId)
    const sessionKey = this.keyFor(sid)
    return {
      ...(sid ? { session_id: sid } : {}),
      ...(sessionKey ? { session_key: sessionKey } : {})
    }
  }

  async swarmStatus(params: { session_id?: string | null } = {}): Promise<SwarmStatusSnapshot> {
    const sid = optionalTrimmedText(params.session_id) ?? ''
    const raw = await this.nativeSuccess('swarm.status', this.swarmSessionParams(params.session_id))
    return normalizeSwarmStatus(raw, sid)
  }

  async swarmBoard(params: SwarmBoardParams = {}): Promise<SwarmBoardResponse> {
    const channel = optionalTrimmedText(params.channel)
    const seqs = Array.isArray(params.seqs)
      ? params.seqs.filter((seq): seq is number => typeof seq === 'number' && Number.isSafeInteger(seq) && seq > 0)
      : undefined
    const raw = await this.nativeSuccess('swarm.board', {
      ...this.swarmSessionParams(params.session_id),
      ...(typeof params.since === 'number' && Number.isFinite(params.since) ? { since: Math.trunc(params.since) } : {}),
      ...(typeof params.limit === 'number' && Number.isFinite(params.limit) ? { limit: Math.trunc(params.limit) } : {}),
      ...(seqs ? { seqs } : {}),
      ...(channel ? { channel } : {})
    })
    return normalizeSwarmBoardResponse(raw)
  }

  async swarmPost(params: SwarmPostParams): Promise<SwarmPostResponse> {
    const channel = optionalTrimmedText(params.channel)
    const raw = await this.nativeSuccess('swarm.post', {
      ...this.swarmSessionParams(params.session_id),
      text: String(params.text ?? ''),
      ...(channel ? { channel } : {}),
      ...(params.as_feedback === true ? { as_feedback: true } : {})
    })
    return {
      status: 'posted',
      seq: nonNegativeInteger(raw.seq) ?? 0,
      channel: optionalTrimmedText(raw.channel) ?? channel ?? 'main'
    }
  }

  async swarmKill(params: SwarmKillParams): Promise<SwarmKillResponse> {
    const raw = await this.nativeSuccess('swarm.kill', {
      ...this.swarmSessionParams(params.session_id),
      name: String(params.name ?? '').trim()
    })
    const killed = Array.isArray(raw.killed)
      ? raw.killed.map(item => String(item).trim()).filter(Boolean)
      : undefined
    return {
      ...(typeof raw.ok === 'boolean' ? { ok: raw.ok } : {}),
      status: 'killed',
      ...(killed ? { killed } : {})
    }
  }

  async swarmModel(params: SwarmModelParams = {}): Promise<SwarmModelResponse> {
    const name = optionalTrimmedText(params.name)
    const model = optionalTrimmedText(params.model)
    const reason = optionalTrimmedText(params.reason)
    const raw = await this.nativeSuccess('swarm.model', {
      ...this.swarmSessionParams(params.session_id),
      ...(name ? { name } : {}),
      ...(model ? { model } : {}),
      ...(reason ? { reason } : {})
    })
    const switchedName = optionalTrimmedText(raw.name) ?? name
    const switchedModel = optionalTrimmedText(raw.model) ?? model
    return {
      ...(typeof raw.ok === 'boolean' ? { ok: raw.ok } : {}),
      status: 'switched',
      ...(switchedName ? { name: switchedName } : {}),
      ...(switchedModel ? { model: switchedModel } : {})
    }
  }

  async swarmInspect(params: SwarmInspectParams): Promise<SwarmMemberInspectResponse> {
    const sid = optionalTrimmedText(params.session_id) ?? ''
    const name = String(params.name ?? '').trim()
    const raw = await this.nativeSuccess('swarm.inspect', {
      ...this.swarmSessionParams(params.session_id),
      name,
      ...(typeof params.limit === 'number' && Number.isFinite(params.limit) ? { limit: Math.trunc(params.limit) } : {})
    })
    return normalizeSwarmInspectResponse(raw, sid, name)
  }

  async swarmActivate(params: SwarmActivateParams = {}): Promise<SwarmActivateResponse> {
    const raw = await this.nativeSuccess('swarm.activate', {
      ...this.swarmSessionParams(params.session_id),
      enabled: params.enabled !== false
    })
    const promptOverlay = optionalTrimmedText(raw.prompt_overlay)
    return {
      ok: raw.ok !== false,
      active: raw.active !== false,
      ...(promptOverlay ? { prompt_overlay: promptOverlay } : {})
    }
  }

  async sideQuestion(params: SideQuestionParams): Promise<SideQuestionResponse> {
    const sid = optionalTrimmedText(params.session_id)
    const sessionKey = optionalTrimmedText(params.session_key) ?? this.keyFor(sid)
    const requestId = optionalTrimmedText(params.request_id)
    const question = String(params.question ?? '').trim()
    const model = optionalTrimmedText(params.model)
    const history = Array.isArray(params.history)
      ? params.history
          .filter(
            row =>
              Boolean(row) &&
              (row.role === 'user' || row.role === 'assistant') &&
              typeof row.content === 'string' &&
              row.content.trim().length > 0
          )
          .map(row => ({ role: row.role, content: row.content }))
      : undefined
    const raw = (await this.rawRequest<RpcObject>('session.side_question', {
      ...(sid ? { session_id: sid } : {}),
      ...(sessionKey ? { session_key: sessionKey } : {}),
      ...(requestId ? { request_id: requestId } : {}),
      question,
      ...(model ? { model } : {}),
      ...(history && history.length > 0 ? { history } : {})
    })) as RpcObject
    const error = optionalTrimmedText(raw.error)
    return {
      ok: raw.ok !== false,
      request_id: optionalTrimmedText(raw.request_id) ?? requestId ?? '',
      session_id: optionalTrimmedText(raw.session_id) ?? sid ?? '',
      question: typeof raw.question === 'string' && raw.question ? raw.question : question,
      answer: typeof raw.answer === 'string' ? raw.answer : '',
      model: optionalTrimmedText(raw.model) ?? '',
      ...(error ? { error } : {})
    }
  }

  async acpAgents(params: AcpAgentsParams = {}): Promise<AcpAgentsResponse> {
    const sid = optionalTrimmedText(params.session_id)
    const sessionKey = optionalTrimmedText(params.session_key) ?? this.keyFor(sid)
    const raw = (await this.rawRequest<RpcObject>('acp.agents', {
      ...(sid ? { session_id: sid } : {}),
      ...(sessionKey ? { session_key: sessionKey } : {})
    })) as RpcObject
    const error = optionalTrimmedText(raw.error)
    return {
      ok: raw.ok !== false,
      agents: Array.isArray(raw.agents) ? (raw.agents as AcpExternalAgentInfo[]) : [],
      active: isRecord(raw.active) ? (raw.active as unknown as AcpSessionBinding) : null,
      ...(error ? { error } : {})
    }
  }

  async acpCatalog(params: AcpCatalogParams = {}): Promise<AcpCatalogResponse> {
    const sid = optionalTrimmedText(params.session_id)
    const sessionKey = optionalTrimmedText(params.session_key) ?? this.keyFor(sid)
    const raw = (await this.rawRequest<RpcObject>('acp.catalog', {
      ...(sid ? { session_id: sid } : {}),
      ...(sessionKey ? { session_key: sessionKey } : {})
    })) as RpcObject
    const error = optionalTrimmedText(raw.error)
    return {
      ok: raw.ok !== false,
      connected: raw.connected === true,
      ...(isRecord(raw.binding) ? { binding: raw.binding as unknown as AcpSessionBinding } : {}),
      commands: Array.isArray(raw.commands) ? (raw.commands as AcpAvailableCommand[]) : [],
      skills: Array.isArray(raw.skills) ? (raw.skills as AcpDiscoveredSkill[]) : [],
      ...(isRecord(raw.capabilities)
        ? { capabilities: raw.capabilities as unknown as AcpRuntimeCapabilities }
        : {}),
      config_options: Array.isArray(raw.config_options)
        ? (raw.config_options as AcpExternalConfigOption[])
        : [],
      ...(error ? { error } : {})
    }
  }

  async acpConnect(params: AcpConnectParams): Promise<AcpConnectResponse> {
    const sid = optionalTrimmedText(params.session_id)
    const sessionKey = optionalTrimmedText(params.session_key) ?? this.keyFor(sid)
    const agentId = String(params.agent_id ?? '').trim()
    const cwd = optionalTrimmedText(params.cwd)
    const command = optionalTrimmedText(params.command)
    const modeId = optionalTrimmedText(params.mode_id)
    const resumeSessionId = optionalTrimmedText(params.resume_session_id)
    const agent = optionalTrimmedText(params.agent)
    const args = Array.isArray(params.args)
      ? params.args.filter((item): item is string => typeof item === 'string')
      : undefined
    const additionalDirectories = Array.isArray(params.additional_directories)
      ? params.additional_directories.filter((item): item is string => typeof item === 'string' && item.trim().length > 0)
      : undefined
    const ideMcpPort = typeof params.ide_mcp_port === 'number' && Number.isFinite(params.ide_mcp_port)
      ? Math.trunc(params.ide_mcp_port)
      : undefined
    const raw = (await this.rawRequest<RpcObject>('acp.connect', {
      ...(sid ? { session_id: sid } : {}),
      ...(sessionKey ? { session_key: sessionKey } : {}),
      agent_id: agentId,
      ...(cwd ? { cwd } : {}),
      ...(command ? { command } : {}),
      ...(args && args.length > 0 ? { args } : {}),
      ...(modeId ? { mode_id: modeId } : {}),
      ...(resumeSessionId ? { resume_session_id: resumeSessionId } : {}),
      ...(additionalDirectories && additionalDirectories.length > 0 ? { additional_directories: additionalDirectories } : {}),
      ...(ideMcpPort !== undefined ? { ide_mcp_port: ideMcpPort } : {}),
      ...(agent ? { agent } : {}),
      ...(typeof params.sandbox === 'boolean' ? { sandbox: params.sandbox } : {})
    })) as RpcObject
    const error = optionalTrimmedText(raw.error)
    const installHint = optionalTrimmedText(raw.install_hint)
    const authMethods = Array.isArray(raw.auth_methods) ? (raw.auth_methods as AcpAuthMethodInfo[]) : undefined
    return {
      ok: raw.ok === true,
      ...(isRecord(raw.binding) ? { binding: raw.binding as unknown as AcpSessionBinding } : {}),
      ...(error ? { error } : {}),
      ...(installHint ? { install_hint: installHint } : {}),
      ...(raw.auth_required === true ? { auth_required: true } : {}),
      ...(authMethods ? { auth_methods: authMethods } : {})
    }
  }

  async acpDisconnect(params: AcpDisconnectParams = {}): Promise<AcpDisconnectResponse> {
    const sid = optionalTrimmedText(params.session_id)
    const sessionKey = optionalTrimmedText(params.session_key) ?? this.keyFor(sid)
    const raw = (await this.rawRequest<RpcObject>('acp.disconnect', {
      ...(sid ? { session_id: sid } : {}),
      ...(sessionKey ? { session_key: sessionKey } : {})
    })) as RpcObject
    const error = optionalTrimmedText(raw.error)
    return {
      ok: raw.ok !== false,
      disconnected: raw.disconnected === true,
      binding: null,
      ...(error ? { error } : {})
    }
  }

  async acpCancel(params: AcpCancelParams = {}): Promise<AcpCancelResponse> {
    const sid = optionalTrimmedText(params.session_id)
    const sessionKey = optionalTrimmedText(params.session_key) ?? this.keyFor(sid)
    const raw = (await this.rawRequest<RpcObject>('acp.cancel', {
      ...(sid ? { session_id: sid } : {}),
      ...(sessionKey ? { session_key: sessionKey } : {})
    })) as RpcObject
    const error = optionalTrimmedText(raw.error)
    return {
      ok: raw.ok !== false,
      cancelled: raw.cancelled === true,
      ...(error ? { error } : {})
    }
  }

  async acpSetModel(params: AcpSetModelParams): Promise<AcpSetModelResponse> {
    const sid = optionalTrimmedText(params.session_id)
    const sessionKey = optionalTrimmedText(params.session_key) ?? this.keyFor(sid)
    const modelId = String(params.model_id ?? '').trim()
    const raw = (await this.rawRequest<RpcObject>('acp.set_model', {
      ...(sid ? { session_id: sid } : {}),
      ...(sessionKey ? { session_key: sessionKey } : {}),
      model_id: modelId
    })) as RpcObject
    const error = optionalTrimmedText(raw.error)
    return {
      ok: raw.ok === true,
      ...(isRecord(raw.binding) ? { binding: raw.binding as unknown as AcpSessionBinding } : {}),
      ...(error ? { error } : {})
    }
  }

  async acpSetMode(params: AcpSetModeParams): Promise<AcpSetModeResponse> {
    const sid = optionalTrimmedText(params.session_id)
    const sessionKey = optionalTrimmedText(params.session_key) ?? this.keyFor(sid)
    const modeId = String(params.mode_id ?? '').trim()
    const raw = (await this.rawRequest<RpcObject>('acp.set_mode', {
      ...(sid ? { session_id: sid } : {}),
      ...(sessionKey ? { session_key: sessionKey } : {}),
      mode_id: modeId
    })) as RpcObject
    const error = optionalTrimmedText(raw.error)
    return {
      ok: raw.ok === true,
      ...(isRecord(raw.binding) ? { binding: raw.binding as unknown as AcpSessionBinding } : {}),
      ...(error ? { error } : {})
    }
  }

  async acpSetConfigOption(
    configId: string,
    value: string | boolean,
    opts?: { session_id?: string | null; session_key?: string }
  ): Promise<AcpSetConfigOptionResponse>
  async acpSetConfigOption(params: AcpSetConfigOptionParams): Promise<AcpSetConfigOptionResponse>
  async acpSetConfigOption(
    paramsOrConfigId: AcpSetConfigOptionParams | string,
    positionalValue?: string | boolean,
    positionalOpts?: { session_id?: string | null; session_key?: string }
  ): Promise<AcpSetConfigOptionResponse> {
    const params: AcpSetConfigOptionParams =
      typeof paramsOrConfigId === 'string'
        ? {
            config_id: paramsOrConfigId,
            value: positionalValue as string | boolean,
            ...(positionalOpts ?? {})
          }
        : paramsOrConfigId
    const sid = optionalTrimmedText(params.session_id)
    const sessionKey = optionalTrimmedText(params.session_key) ?? this.keyFor(sid)
    const configId = String(params.config_id ?? '').trim()
    const value = typeof params.value === 'boolean' ? params.value : String(params.value ?? '').trim()
    const explicitType = optionalTrimmedText(params.type)
    const optionType = typeof value === 'boolean' ? 'boolean' : explicitType
    const raw = (await this.rawRequest<RpcObject>('acp.set_config_option', {
      ...(sid ? { session_id: sid } : {}),
      ...(sessionKey ? { session_key: sessionKey } : {}),
      config_id: configId,
      value,
      ...(optionType ? { type: optionType } : {})
    })) as RpcObject
    const error = optionalTrimmedText(raw.error)
    return {
      ok: raw.ok === true,
      ...(isRecord(raw.binding) ? { binding: raw.binding as unknown as AcpSessionBinding } : {}),
      ...(error ? { error } : {})
    }
  }

  async acpAuthenticate(
    methodId: string,
    agentId?: string,
    opts?: { session_id?: string | null; session_key?: string }
  ): Promise<AcpAuthenticateResponse>
  async acpAuthenticate(params: AcpAuthenticateParams): Promise<AcpAuthenticateResponse>
  async acpAuthenticate(
    paramsOrMethodId: AcpAuthenticateParams | string,
    positionalAgentId?: string,
    positionalOpts?: { session_id?: string | null; session_key?: string }
  ): Promise<AcpAuthenticateResponse> {
    const params: AcpAuthenticateParams =
      typeof paramsOrMethodId === 'string'
        ? {
            method_id: paramsOrMethodId,
            ...(positionalAgentId ? { agent_id: positionalAgentId } : {}),
            ...(positionalOpts ?? {})
          }
        : paramsOrMethodId
    const sid = optionalTrimmedText(params.session_id)
    const sessionKey = optionalTrimmedText(params.session_key) ?? this.keyFor(sid)
    const methodId = String(params.method_id ?? '').trim()
    const agentId = optionalTrimmedText(params.agent_id)
    const raw = (await this.rawRequest<RpcObject>('acp.authenticate', {
      ...(sid ? { session_id: sid } : {}),
      ...(sessionKey ? { session_key: sessionKey } : {}),
      method_id: methodId,
      ...(agentId ? { agent_id: agentId } : {})
    })) as RpcObject
    const error = optionalTrimmedText(raw.error)
    const mode = raw.mode === 'agent' || raw.mode === 'terminal' ? raw.mode : undefined
    const command = optionalTrimmedText(raw.command)
    const label = optionalTrimmedText(raw.label)
    const args = Array.isArray(raw.args)
      ? raw.args.filter((item): item is string => typeof item === 'string')
      : undefined
    const env = isRecord(raw.env)
      ? Object.fromEntries(Object.entries(raw.env).map(([k, v]) => [k, String(v ?? '')]))
      : undefined
    return {
      ok: raw.ok === true,
      ...(mode ? { mode } : {}),
      ...(command ? { command } : {}),
      ...(args ? { args } : {}),
      ...(env ? { env } : {}),
      ...(label ? { label } : {}),
      ...(error ? { error } : {})
    }
  }

  async acpLogin(params: AcpLoginParams): Promise<AcpLoginResponse> {
    const sid = optionalTrimmedText(params.session_id)
    const sessionKey = optionalTrimmedText(params.session_key) ?? this.keyFor(sid)
    const action = params.action
    const loginId = optionalTrimmedText(params.login_id)
    const agentId = optionalTrimmedText(params.agent_id)
    const cwd = optionalTrimmedText(params.cwd)
    const code = typeof params.code === 'string' ? params.code : undefined
    const raw = (await this.rawRequest<RpcObject>('acp.login', {
      action,
      ...(sid ? { session_id: sid } : {}),
      ...(sessionKey ? { session_key: sessionKey } : {}),
      ...(loginId ? { login_id: loginId } : {}),
      ...(agentId ? { agent_id: agentId } : {}),
      ...(cwd ? { cwd } : {}),
      ...(code !== undefined ? { code } : {})
    })) as RpcObject
    const rawPhase = typeof raw.phase === 'string' ? raw.phase : ''
    const phase: AcpLoginPhase =
      rawPhase === 'starting' ||
      rawPhase === 'awaiting_code' ||
      rawPhase === 'waiting_browser' ||
      rawPhase === 'verifying' ||
      rawPhase === 'done' ||
      rawPhase === 'error' ||
      rawPhase === 'cancelled'
        ? rawPhase
        : raw.ok === false
          ? 'error'
          : 'starting'
    const resolvedLoginId = optionalTrimmedText(raw.login_id) ?? loginId ?? ''
    const authorizationUrl = optionalTrimmedText(raw.authorization_url)
    const error = optionalTrimmedText(raw.error)
    return {
      ok: raw.ok !== false && phase !== 'error',
      login_id: resolvedLoginId,
      phase,
      needs_code: raw.needs_code === true,
      ...(authorizationUrl ? { authorization_url: authorizationUrl } : {}),
      ...(error ? { error } : {})
    }
  }

  async acpSessions(params: AcpSessionsParams = {}): Promise<AcpSessionsResponse> {
    const sid = optionalTrimmedText(params.session_id)
    const sessionKey = optionalTrimmedText(params.session_key) ?? this.keyFor(sid)
    const cwd = optionalTrimmedText(params.cwd)
    const cursor = optionalTrimmedText(params.cursor)
    const raw = (await this.rawRequest<RpcObject>('acp.sessions', {
      ...(sid ? { session_id: sid } : {}),
      ...(sessionKey ? { session_key: sessionKey } : {}),
      ...(cwd ? { cwd } : {}),
      ...(cursor ? { cursor } : {})
    })) as RpcObject
    const error = optionalTrimmedText(raw.error)
    const nextCursor = optionalTrimmedText(raw.next_cursor)
    return {
      ok: raw.ok !== false,
      sessions: Array.isArray(raw.sessions) ? (raw.sessions as AcpSessionSummary[]) : [],
      ...(nextCursor ? { next_cursor: nextCursor } : {}),
      ...(error ? { error } : {})
    }
  }

  async acpFork(params: AcpForkParams = {}): Promise<AcpForkResponse> {
    const sid = optionalTrimmedText(params.session_id)
    const sessionKey = optionalTrimmedText(params.session_key) ?? this.keyFor(sid)
    const cwd = optionalTrimmedText(params.cwd)
    const externalSessionId = optionalTrimmedText(params.external_session_id)
    const raw = (await this.rawRequest<RpcObject>('acp.fork', {
      ...(sid ? { session_id: sid } : {}),
      ...(sessionKey ? { session_key: sessionKey } : {}),
      ...(cwd ? { cwd } : {}),
      ...(externalSessionId ? { external_session_id: externalSessionId } : {})
    })) as RpcObject
    const error = optionalTrimmedText(raw.error)
    return {
      ok: raw.ok === true,
      ...(isRecord(raw.binding) ? { binding: raw.binding as unknown as AcpSessionBinding } : {}),
      ...(error ? { error } : {})
    }
  }

  private keyFor(id: unknown): string {
    const sid = String(id ?? '').trim()
    return sid ? (this.sessionKeys.get(sid) ?? sid) : this.activeSessionKey
  }

  private rememberSessionKey(id: string, key: string): void {
    this.sessionKeys.delete(id)
    this.sessionKeys.set(id, key)
    if (this.sessionKeys.size > MAX_SESSION_KEYS) {
      const oldest = this.sessionKeys.keys().next().value
      if (oldest !== undefined) {
        this.sessionKeys.delete(oldest)
      }
    }
  }

  private captureInitializeInfo(
    captureTranscript = false,
    transcriptSessionId: string | null = null
  ): () => { info: null | SessionInfo; transcript: GatewayTranscriptMessage[]; usage: null | Usage } {
    let info: null | SessionInfo = null
    let usage: null | Usage = null
    let stopped = false
    const transcript: GatewayTranscriptMessage[] = []

    if (captureTranscript) {
      if (this.initializeTranscriptCapture) {
        throw new Error('cannot initialize two resumed sessions concurrently')
      }
      this.initializeTranscriptCapture = { rows: transcript, sessionId: transcriptSessionId }
    }
    const isForeignEvent = (ev: AnyEvent): boolean => {
      if (transcriptSessionId === null) return false
      const eventSid = (ev as { session_id?: unknown }).session_id
      return typeof eventSid === 'string' && eventSid.length > 0 && eventSid !== transcriptSessionId
    }
    const onInfo = (ev: AnyEvent) => {
      if (isForeignEvent(ev)) return
      const incoming = ev.payload as SessionInfo | undefined
      if (!incoming) {
        return
      }
      if (info) {
        info = mergeSessionInfo(info, incoming)
      } else if (hasRenderableSessionInfo(incoming)) {
        info = incoming
      }
    }
    const onStatus = (ev: AnyEvent) => {
      if (isForeignEvent(ev)) return
      const incoming = (ev.payload as { usage?: Usage } | undefined)?.usage
      if (incoming) {
        usage = mergeUsage(usage ?? {}, incoming)
      }
    }
    this.on('session.info', onInfo)
    this.on('status.update', onStatus)
    const capture = this.initializeTranscriptCapture
    return () => {
      if (!stopped) {
        stopped = true
        this.off('session.info', onInfo)
        this.off('status.update', onStatus)
        if (capture !== null && this.initializeTranscriptCapture === capture) {
          this.initializeTranscriptCapture = null
        }
      }
      return { info, transcript, usage }
    }
  }

  private async sessionInfoFromInitialize(
    raw: RpcObject,
    session: RpcObject,
    captured: { info: null | SessionInfo; usage: null | Usage }
  ): Promise<SessionInfo> {
    // Session-owned fields (`model`, `mode`, `reasoning_effort`,
    // `permission_mode`, `goal`, `goal_phase`, usage counters) MUST win over
    // daemon-wide defaults spread at top-level `raw`, while `raw` supplies
    // handshake-level fields (`skills`, `skill_descriptions`, `version`,
    // `context_limit`) when absent from `session`.
    const rawInfo = sessionInfoFromInit({
      ...raw,
      ...session,
      context_limit: session.context_limit ?? raw.context_limit,
      cwd: session.cwd ?? raw.cwd,
      mode: session.mode ?? raw.mode,
      model: session.model ?? raw.model,
      permission_mode: session.permission_mode ?? raw.permission_mode,
      reasoning_effort: session.reasoning_effort ?? raw.reasoning_effort,
      session_id: session.id ?? raw.session_id,
      skill_descriptions: raw.skill_descriptions ?? session.skill_descriptions,
      skills: raw.skills ?? session.skills,
      version: raw.version ?? session.version
    })
    const withEvent = mergeSessionInfo(rawInfo, captured.info ?? undefined)
    const withUsage = captured.usage
      ? { ...withEvent, usage: mergeUsage(withEvent.usage ?? {}, captured.usage) }
      : withEvent
    const cwd = withUsage.cwd || this.projectDir
    return {
      ...withUsage,
      cwd,
      head_hash: withUsage.head_hash || (this.externalSocketPath ? '' : await localGitHead(cwd)),
      version: withUsage.version || (this.externalSocketPath ? '' : localProjectVersion(cwd))
    }
  }

  private emitClient(type: string, payload: Record<string, unknown>): void {
    const evt = { type, payload } as AnyEvent
    this.emitEvent(evt)
  }

  private emitEvent(evt: AnyEvent): void {
    const capture = this.initializeTranscriptCapture
    if (evt.type === 'transcript.append' && capture) {
      const eventSessionId = (evt as { session_id?: unknown }).session_id
      // Rows tagged for a different live session belong to that session's
      // stream; swallowing them into the resume capture would lose them.
      const foreign =
        capture.sessionId !== null && typeof eventSessionId === 'string' && eventSessionId !== capture.sessionId
      if (!foreign) {
        capture.rows.push({ ...(evt.payload as GatewayTranscriptMessage) })
        return
      }
    }

    this.emit('event', evt)
    if (evt.type) {
      this.emit(evt.type, evt)
    }
  }

  private pushStderr(line: string): void {
    this.stderrRing.push(line)
    if (this.stderrRing.length > MAX_GATEWAY_LOG_LINES) {
      this.stderrRing.shift()
    }
  }
}

/**
 * Map the daemon's inflight turn snapshot. The user line is filtered like the
 * transcript: an internal prompt (skill activation, compaction request, …)
 * is runtime scaffolding, never the chat's visible activity.
 */
function inflightFromSession(session: RpcObject): null | SessionInflightTurn {
  const inflight = isRecord(session.inflight) ? session.inflight : undefined
  if (!inflight) {
    return null
  }
  const user = String(inflight.user ?? '')
  const tools = Array.isArray(inflight.tools)
    ? inflight.tools.flatMap((row): SessionInflightTool[] => {
        if (!isRecord(row)) {
          return []
        }
        const name = optionalTrimmedText(row.name) ?? 'tool'
        const id = optionalTrimmedText(row.id)
        const args = optionalTrimmedText(row.arguments)
        const context = optionalTrimmedText(row.context)
        const error = optionalTrimmedText(row.error)
        const durationMs = typeof row.duration_ms === 'number' && Number.isFinite(row.duration_ms)
          ? row.duration_ms
          : undefined

        return [{
          ...(args ? { arguments: args } : {}),
          ...(context ? { context } : {}),
          ...(durationMs === undefined ? {} : { duration_ms: durationMs }),
          ...(error ? { error } : {}),
          ...(id ? { id } : {}),
          name,
          ...(typeof row.ok === 'boolean' ? { ok: row.ok } : {})
        }]
      })
    : undefined
  const startedAt = typeof inflight.started_at === 'number' && Number.isFinite(inflight.started_at)
    ? inflight.started_at
    : undefined
  const thinking = optionalTrimmedText(inflight.thinking)

  return {
    assistant: String(inflight.assistant ?? ''),
    ...(startedAt === undefined ? {} : { started_at: startedAt }),
    streaming: Boolean(inflight.streaming),
    ...(thinking ? { thinking } : {}),
    ...(tools?.length ? { tools } : {}),
    user: looksLikeInternalUserPrompt(user) ? '' : user
  }
}

/** Forward the daemon's persisted subagent manifest rows, dropping malformed entries. */
function subagentSnapshotsFromSession(session: RpcObject): SubagentSnapshotPayload[] | undefined {
  const rows = Array.isArray(session.subagent_snapshots) ? session.subagent_snapshots : undefined
  if (!rows?.length) {
    return undefined
  }
  const snapshots = rows.flatMap((row): SubagentSnapshotPayload[] => {
    if (!isRecord(row)) {
      return []
    }
    const id = optionalTrimmedText(row.id)
    const status = optionalTrimmedText(row.status)
    if (!id || !status) {
      return []
    }

    return [{ ...(row as Record<string, unknown>), id, status } as SubagentSnapshotPayload]
  })

  return snapshots.length ? snapshots : undefined
}

function optionalSessionLinkFields(row: RpcObject): RpcObject {
  const agentId = optionalTrimmedText(row.agent_id)
  const rawKind = optionalTrimmedText(row.kind ?? row.session_kind)
  const kind = rawKind === 'main' || rawKind === 'subagent' ? rawKind : undefined
  const model = optionalTrimmedText(row.model)
  const parentSessionId = nullableTrimmedText(row.parent_session_id)
  const resumable = typeof row.resumable === 'boolean' ? row.resumable : undefined
  const rootSessionId = nullableTrimmedText(row.root_session_id)
  const status = optionalTrimmedText(row.status)
  const subagentId = nullableTrimmedText(row.subagent_id)

  return {
    ...(agentId ? { agent_id: agentId } : {}),
    ...(kind ? { kind } : {}),
    ...(model ? { model } : {}),
    ...(parentSessionId !== undefined ? { parent_session_id: parentSessionId } : {}),
    ...(resumable === undefined ? {} : { resumable }),
    ...(rootSessionId !== undefined ? { root_session_id: rootSessionId } : {}),
    ...(status ? { status } : {}),
    ...(subagentId !== undefined ? { subagent_id: subagentId } : {})
  }
}

function liveSessionStatus(row: RpcObject): LiveSessionStatus {
  const status = optionalTrimmedText(row.status)
  if (status === 'idle' || status === 'starting' || status === 'waiting' || status === 'working') {
    return status
  }

  return row.active_turn_id ? 'working' : 'idle'
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === 'object' && !Array.isArray(value))
}

function optionalTrimmedText(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  const normalized = value.trim()

  return normalized || undefined
}

function nullableTrimmedText(value: unknown): null | string | undefined {
  if (value === null) return null

  return optionalTrimmedText(value)
}

function positiveInteger(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0 ? value : undefined
}

function nonNegativeInteger(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : undefined
}

function pidFromFile(path: string): number | undefined {
  try {
    const value = readFileSync(path, 'utf8').trim()
    return /^[1-9]\d*$/.test(value) ? positiveInteger(Number(value)) : undefined
  } catch {
    return undefined
  }
}

const execFileAsync = promisify(execFile)

/**
 * The daemon's command line, or '' when it cannot be read.
 *
 * Mirrors `core/processLiveness.ts`; see the note at the top of that file for
 * why the TUI keeps its own copy. Windows has no `ps`, so the equivalent is a
 * pid-filtered CIM query. An unreadable command line means "identity not
 * proven", which the caller already treats as a reason not to kill anything.
 * Async because the identity probe runs while the UI is already up: a sync
 * `ps`/`powershell` spawn would freeze the frame loop for its full duration.
 */
async function daemonProcessCommand(pid: number, platform: NodeJS.Platform = process.platform): Promise<string> {
  const target = Number.isFinite(pid) ? Math.trunc(pid) : -1
  const [command, args] = isWindows(platform)
    ? ([
        'powershell.exe',
        [
          '-NoProfile',
          '-NonInteractive',
          '-Command',
          `(Get-CimInstance Win32_Process -Filter "ProcessId=${target}").CommandLine`
        ]
      ] as const)
    : (['ps', ['-ww', '-p', String(target), '-o', 'command=']] as const)
  try {
    const { stdout } = await execFileAsync(command, [...args], {
      encoding: 'utf8',
      ...(isWindows(platform) ? { windowsHide: true } : {})
    })
    return stdout.trim()
  } catch {
    return ''
  }
}

function processIsAlive(pid: number): boolean {
  try {
    process.kill(pid, 0)
    return true
  } catch (error) {
    return !isMissingProcessError(error)
  }
}

function isMissingProcessError(error: unknown): boolean {
  return error instanceof Error && 'code' in error && error.code === 'ESRCH'
}

function truncate(line: string): string {
  return line.length > MAX_LOG_LINE_BYTES
    ? `${line.slice(0, MAX_LOG_LINE_BYTES)}… [truncated ${line.length} bytes]`
    : line
}

function delay(ms: number): Promise<void> {
  return new Promise(res => setTimeout(res, ms))
}

function randomKey(): string {
  // Avoid Math.random for nothing security-sensitive; crypto is already imported.
  return createHash('sha256').update(`${process.pid}:${process.hrtime.bigint()}`).digest('hex').slice(0, 12)
}

function finiteNumber(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined
}

function hasStringGroups(record?: Record<string, string[]>): boolean {
  return Boolean(record && Object.values(record).some(values => Array.isArray(values) && values.length > 0))
}

function hasStringRecord(record?: Record<string, string>): boolean {
  return Boolean(record && Object.keys(record).length > 0)
}

function hasRenderableSessionInfo(info: SessionInfo): boolean {
  return Boolean(
    info.cwd ||
    info.version ||
    info.head_hash ||
    info.model ||
    hasStringGroups(info.skills) ||
    hasStringGroups(info.tools)
  )
}

function mergeUsage(base: Partial<Usage>, incoming?: null | Partial<Usage>): Usage {
  const merged = { ...base, ...(incoming ?? {}) }
  return compact<Usage>({
    cache_hit_rate: merged.cache_hit_rate,
    cache_read: merged.cache_read,
    cache_write: merged.cache_write,
    calls: merged.calls ?? 0,
    compressions: merged.compressions,
    // Zero is the protocol's explicit unknown-capacity sentinel; do not revive
    // a previous model's window after a profile switch.
    context_max: incoming?.context_max ?? base.context_max,
    context_percent: merged.context_percent,
    context_used: incoming?.context_used ?? base.context_used,
    cost_status: merged.cost_status,
    cost_usd: merged.cost_usd,
    dev_credits_spent_micros: merged.dev_credits_spent_micros,
    input: merged.input ?? 0,
    llm_ms: merged.llm_ms,
    llm_steps: merged.llm_steps,
    output: merged.output ?? 0,
    reasoning: merged.reasoning,
    tok_per_sec: merged.tok_per_sec,
    tool_ms: merged.tool_ms,
    tool_steps: merged.tool_steps,
    total: merged.total ?? 0,
    ttft_avg_ms: merged.ttft_avg_ms,
    ttft_samples: merged.ttft_samples,
    ttft_total_ms: merged.ttft_total_ms,
    turns: merged.turns
  })
}

function mergeSessionInfo(base: SessionInfo, incoming?: null | Partial<SessionInfo>): SessionInfo {
  if (!incoming) {
    return base
  }

  return compact<SessionInfo>({
    ...base,
    ...incoming,
    acp_binding: incoming.acp_binding !== undefined ? incoming.acp_binding : base.acp_binding,
    cwd: incoming.cwd || base.cwd,
    head_hash: incoming.head_hash || base.head_hash,
    model: incoming.model || base.model,
    mode: incoming.mode || base.mode,
    profile_name: incoming.profile_name || base.profile_name,
    reasoning_effort: incoming.reasoning_effort || base.reasoning_effort,
    skillDescriptions: hasStringRecord(incoming.skillDescriptions)
      ? incoming.skillDescriptions
      : base.skillDescriptions,
    skills: incoming.skills && hasStringGroups(incoming.skills) ? incoming.skills : base.skills,
    tools: incoming.tools && hasStringGroups(incoming.tools) ? incoming.tools : base.tools,
    usage: mergeUsage(base.usage ?? {}, incoming.usage),
    version: incoming.version || base.version
  })
}

async function localGitHead(projectDir: string): Promise<string> {
  try {
    const { stdout } = await execFileAsync('git', ['-C', projectDir, 'rev-parse', '--short=12', 'HEAD'], {
      encoding: 'utf8'
    })
    return stdout.trim()
  } catch {
    return ''
  }
}

function localProjectVersion(projectDir: string): string {
  try {
    const packageJson = JSON.parse(readFileSync(join(projectDir, 'package.json'), 'utf8')) as { version?: unknown }
    return typeof packageJson.version === 'string' ? packageJson.version.trim() : ''
  } catch {
    return ''
  }
}
