// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
// GatewayClient — TS side of the Xerxes TUI ⇄ v35 Bun daemon JSON-RPC seam.

import { type ChildProcess, execFile, execFileSync, spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { EventEmitter } from 'node:events'
import { existsSync, realpathSync } from 'node:fs'
import { readdir, readFile, rm, stat } from 'node:fs/promises'
import { connect, type Socket } from 'node:net'
import { homedir } from 'node:os'
import { basename, dirname, isAbsolute, join, posix, resolve, win32 } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

import { compactObj, isPlainObject, num as finiteNumber, trimStr as optionalTrimmedText } from '../client/wireSchema.js'
import { adaptDaemonEvent, looksLikeInternalUserPrompt, sessionInfoFromInit, transcriptFromStoredMessages, usageFromStatus } from './gatewayAdapter.js'
import type {
  AcpAgentsParams, AcpAgentsResponse, AcpAuthMethodInfo, AcpAuthenticateParams, AcpAuthenticateResponse,
  AcpAvailableCommand, AcpCancelParams, AcpCancelResponse, AcpCatalogParams, AcpCatalogResponse,
  AcpConnectParams, AcpConnectResponse, AcpDisconnectParams, AcpDisconnectResponse, AcpDiscoveredSkill,
  AcpExternalAgentInfo, AcpExternalConfigOption, AcpForkParams, AcpForkResponse, AcpLoginParams, AcpLoginPhase,
  AcpLoginResponse, AcpRuntimeCapabilities, AcpSessionBinding, AcpSessionSummary, AcpSessionsParams,
  AcpSessionsResponse, AcpSetConfigOptionParams, AcpSetConfigOptionResponse, AcpSetModeParams, AcpSetModeResponse,
  AcpSetModelParams, AcpSetModelResponse, AnyEvent, ApprovalResponseKind, BtwEventPayload,
  GatewayTranscriptMessage, LearningListResponse, LearningReviewParams, LearningReviewResponse,
  LiveSessionStatus, SessionInflightTool, SessionInflightTurn, SideQuestionParams, SideQuestionResponse,
  SubagentSnapshotPayload, SwarmActivateParams, SwarmActivateResponse, SwarmBoardParams, SwarmBoardResponse,
  SwarmInspectParams, SwarmKillParams, SwarmKillResponse, SwarmMemberInspectResponse, SwarmModelParams,
  SwarmModelResponse, SwarmPostParams, SwarmPostResponse, SwarmStatusSnapshot
} from './gatewayTypes.js'
import { normalizeEventType } from './gatewayTypes.js'
import { compact } from './lib/compact.js'
import { releaseIdleProjectDaemon } from './lib/daemonMigration.js'
import { controlChannelPath, isWindows } from './lib/hostPlatform.js'
import { ImageAttachmentError, loadImageAttachment, resolveAttachmentPath } from './lib/imageAttachment.js'
import { normalizeSwarmBoardResponse, normalizeSwarmInspectResponse, normalizeSwarmStatus } from './lib/swarmFormat.js'
import type { SessionInfo, Usage } from './types.js'

const MAX_GATEWAY_LOG_LINES = 200
const MAX_LOG_LINE_BYTES = 4096
export const MAX_GATEWAY_FRAME_BYTES = 16 * 1024 * 1024
const STARTUP_TIMEOUT_MS = Math.max(5000, Number.parseInt(process.env.XERXES_TUI_STARTUP_TIMEOUT_MS ?? '15000', 10) || 15000)
const REQUEST_TIMEOUT_MS = Math.max(30000, Number.parseInt(process.env.XERXES_TUI_RPC_TIMEOUT_MS ?? '120000', 10) || 120000)
const DAEMON_IDENTITY_TIMEOUT_MS = Math.min(5000, STARTUP_TIMEOUT_MS)
const SOCKET_OPERATION_TIMEOUT_MS = 2000
const DAEMON_IDENTITY_ATTEMPTS = 2
export const DAEMON_CONNECT_RETRY_MS = 25
const MAX_SESSION_KEYS = 200
const MAX_PROJECT_VERSION_CACHE = 64

const SNAPSHOT_COVERED_EVENTS: ReadonlySet<string> = new Set([
  'turn_begin', 'text_part', 'think_part', 'turn_end', 'step_interrupted',
  'tool_call', 'tool_call_part', 'tool_result', 'subagent_event'
])

const SESSION_PASSTHROUGH_METHODS: ReadonlySet<string> = new Set([
  'tool.inventory', 'background.status', 'background.activity', 'terminal.control', 'terminal.inspect',
  'terminal.output', 'workspace.filePreview', 'workspace.fileWrite', 'changes.undo', 'monitor.stop',
  'monitor.inspect', 'schedule.inspect', 'schedule.pause', 'schedule.cancel', 'snapshot.list',
  'snapshot.preview', 'snapshot.restoreFile', 'skill_suggestions'
])

const UNSUPPORTED_METHODS: ReadonlySet<string> = new Set([
  'session.close', 'terminal.resize', 'clipboard.paste', 'paste.collapse', 'input.detect_drop',
  'voice.toggle', 'voice.record', 'plugins.manage', 'skills.reload', 'skills.manage',
  'delegation.status', 'delegation.pause', 'process.stop', 'reload.mcp', 'reload.env',
  'rollback.list', 'rollback.diff', 'rollback.restore', 'tools.configure', 'model.disconnect', 'model.save_key'
])

const ACP_LOGIN_PHASES: ReadonlySet<string> = new Set([
  'starting', 'awaiting_code', 'waiting_browser', 'verifying', 'done', 'error', 'cancelled'
])

// ── Path resolution & build identity ────────────────────────────────────

function xerxesHome(): string {
  const override = (process.env.XERXES_HOME ?? '').trim()
  if (override === '~') return homedir()
  if (override.startsWith('~/') || override.startsWith('~\\')) return resolve(homedir(), override.slice(2))
  return override ? resolve(override) : join(homedir(), '.xerxes')
}

export function resolveProjectDir(projectDir?: string): string {
  const raw = resolve(projectDir ?? process.cwd())
  try {
    const root = execFileSync('git', ['-C', raw, 'rev-parse', '--show-toplevel'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim()
    if (root) return realpathSync(root)
  } catch { /* non-git directory */ }
  try { return realpathSync(raw) } catch { return raw }
}

const globalDigest = (): string => 'global-' + createHash('sha256').update(xerxesHome(), 'utf8').digest('hex').slice(0, 16)

export function daemonPaths(_projectDir: string, platform: NodeJS.Platform = process.platform): { socketPath: string; pidPath: string } {
  const digest = globalDigest(), base = join(xerxesHome(), 'daemon'), override = (process.env.XERXES_DAEMON_SOCKET ?? '').trim()
  return { socketPath: override || controlChannelPath(base, digest, platform), pidPath: join(base, `${digest}.pid`) }
}

export function buildScopedDaemonPaths(expectedBuildId: string, platform: NodeJS.Platform = process.platform): { socketPath: string; pidPath: string } {
  const buildTag = expectedBuildId.trim().replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 8) || 'local'
  const scopedDigest = `${globalDigest()}-${buildTag}`, base = join(xerxesHome(), 'daemon')
  return { socketPath: controlChannelPath(base, scopedDigest, platform), pidPath: join(base, `${scopedDigest}.pid`) }
}

const SCOPED_PID_FILE_RE = /^(global-[0-9a-f]{16})-([a-zA-Z0-9_-]{1,32})\.pid$/
const SCOPED_SOCK_FILE_RE = /^(global-[0-9a-f]{16})-([a-zA-Z0-9_-]{1,32})\.sock$/

export interface ReapBuildScopedDaemonsResult {
  readonly cleanedFiles: readonly string[]; readonly requestedShutdown: readonly number[]; readonly skippedBusyOrForeign: readonly number[]
}

export interface ReapBuildScopedDaemonsInput {
  readonly daemonDir: string; readonly launch: BunDaemonLaunch; readonly platform?: NodeJS.Platform
  readonly targetPidPath: string; readonly targetSocketPath: string
  readonly isAlive?: (pid: number) => boolean; readonly listDir?: (dir: string) => readonly string[]
  readonly probeCommand?: (pid: number) => Promise<string>; readonly readPid?: (pidPath: string) => number | undefined
  readonly removeFile?: (filePath: string) => void; readonly requestRestartIfIdle?: (socketPath: string, reason: string) => Promise<boolean>
}

function sendOneShotRestartIfIdle(socketPath: string, reason: string, timeoutMs = 1500): Promise<boolean> {
  return new Promise<boolean>(res => {
    const sock = connect({ path: socketPath })
    let settled = false, buf = ''
    const finish = (ok: boolean) => { if (!settled) { settled = true; clearTimeout(timer); sock.destroy(); res(ok) } }
    const timer = setTimeout(() => finish(false), timeoutMs)
    timer.unref?.()
    sock.once('error', () => finish(false))
    sock.once('close', () => finish(false))
    sock.once('connect', () => sock.write(JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'runtime.restart_if_idle', params: { requested_by: reason } }) + '\n'))
    sock.on('data', chunk => {
      buf += chunk.toString('utf8')
      const nl = buf.indexOf('\n')
      if (nl < 0) return
      try { finish((JSON.parse(buf.slice(0, nl)) as { result?: { ok?: unknown } })?.result?.ok === true) } catch { finish(false) }
    })
  })
}

export async function reapSupersededBuildScopedDaemons(input: ReapBuildScopedDaemonsInput): Promise<ReapBuildScopedDaemonsResult> {
  const platform = input.platform ?? process.platform
  const targetMatch = SCOPED_PID_FILE_RE.exec(basename(input.targetPidPath))
  if (!targetMatch?.[1] || !targetMatch[2]) return { cleanedFiles: [], requestedShutdown: [], skippedBusyOrForeign: [] }
  const targetGlobalDigest = targetMatch[1], targetBuildTag = targetMatch[2]
  const entries = input.listDir ? input.listDir(input.daemonDir) : await readdir(input.daemonDir).catch(() => [] as string[])
  const isAlive = input.isAlive ?? processIsAlive
  const probeCommand = input.probeCommand ?? daemonProcessCommand
  const requestRestartIfIdle = input.requestRestartIfIdle ?? sendOneShotRestartIfIdle
  const removePath = async (p: string) => {
    if (input.removeFile) input.removeFile(p)
    else await rm(p, { force: true }).catch(() => {})
  }
  const siblingTags = new Set<string>()
  for (const name of entries) {
    const m = SCOPED_PID_FILE_RE.exec(name) ?? SCOPED_SOCK_FILE_RE.exec(name)
    if (m?.[1] === targetGlobalDigest && m[2] && m[2] !== targetBuildTag) siblingTags.add(m[2])
  }
  const cleanedFiles: string[] = [], requestedShutdown: number[] = [], skippedBusyOrForeign: number[] = []
  await Promise.all([...siblingTags].map(async tag => {
    const digest = `${targetGlobalDigest}-${tag}`, pidPath = join(input.daemonDir, `${digest}.pid`)
    const socketPath = controlChannelPath(input.daemonDir, digest, platform)
    const pid = input.readPid ? input.readPid(pidPath) : await pidFromFileAsync(pidPath)
    if (pid === undefined || !isAlive(pid)) {
      if (entries.includes(`${digest}.pid`)) { await removePath(pidPath); cleanedFiles.push(pidPath) }
      if (entries.includes(`${digest}.sock`)) { await removePath(socketPath); cleanedFiles.push(socketPath) }
      return
    }
    const command = await probeCommand(pid).catch(() => '')
    const siblingLaunch: BunDaemonLaunch = {
      binary: input.launch.binary, entryPath: input.launch.entryPath,
      args: [input.launch.entryPath, 'daemon', '--project-dir', input.launch.args[3] ?? '.', '--socket', socketPath, '--pid-file', pidPath]
    }
    if (!daemonCommandMatches(command, siblingLaunch, platform)) { skippedBusyOrForeign.push(pid); return }
    const ok = await requestRestartIfIdle(socketPath, `superseded build-scoped daemon replaced by build ${targetBuildTag}`).catch(() => false)
    ;(ok ? requestedShutdown : skippedBusyOrForeign).push(pid)
  }))
  return { cleanedFiles, requestedShutdown, skippedBusyOrForeign }
}

export function legacyProjectDaemonPaths(projectDir: string, platform: NodeJS.Platform = process.platform): { socketPath: string; pidPath: string } {
  const digest = createHash('sha256').update(projectDir, 'utf8').digest('hex').slice(0, 16)
  const base = join(xerxesHome(), 'daemon', 'projects'), override = (process.env.XERXES_DAEMON_SOCKET ?? '').trim()
  return { socketPath: override || controlChannelPath(base, digest, platform), pidPath: join(base, `${digest}.pid`) }
}

export interface BunDaemonLaunch { readonly args: readonly string[]; readonly binary: string; readonly entryPath: string }
export type DaemonBuildDecision = 'current' | 'reject' | 'restart'
export interface DaemonBuildDecisionInput {
  readonly activeSubagents: number | undefined; readonly activeTurns: boolean; readonly actualBuildId: string
  readonly commandMatches: boolean; readonly daemonPid: number | undefined; readonly daemonProtocol: number | undefined
  readonly daemonRuntime: string; readonly expectedBuildId: string; readonly explicitSocket: boolean; readonly pidFilePid: number | undefined
}

export function daemonBuildDecision(input: DaemonBuildDecisionInput): DaemonBuildDecision {
  if (input.actualBuildId === input.expectedBuildId) {
    return input.daemonRuntime === 'bun-typescript' && input.daemonProtocol === 35 ? 'current' : 'reject'
  }
  if (
    input.explicitSocket || input.daemonRuntime !== 'bun-typescript' || input.daemonProtocol !== 35 ||
    input.daemonPid === undefined || input.pidFilePid !== input.daemonPid || !input.commandMatches ||
    input.activeSubagents === undefined || input.activeSubagents > 0 || input.activeTurns
  ) return 'reject'
  return 'restart'
}

export function shouldFallbackToBuildScopedDaemon(input: DaemonBuildDecisionInput): boolean {
  if (
    input.explicitSocket || !input.expectedBuildId || input.actualBuildId === input.expectedBuildId ||
    input.daemonRuntime !== 'bun-typescript' || input.daemonProtocol !== 35
  ) return false
  return !(input.daemonPid !== undefined && input.pidFilePid === input.daemonPid && input.commandMatches)
}

const XERXES_INSTALL_ENTRY_TAILS: readonly (readonly [string, string])[] = [['src', 'cli.ts'], ['dist', 'cli.js'], ['bin', 'xerxes.js']]

function normalizeDaemonPath(value: string, platform: NodeJS.Platform): string {
  const impl = isWindows(platform) ? win32 : posix
  const norm = impl.normalize(isWindows(platform) ? value.replaceAll('/', '\\') : value)
  return isWindows(platform) ? norm.toLowerCase() : norm
}

function safeRealpath(value: string): string | undefined {
  try { return existsSync(value) ? realpathSync(value) : undefined } catch { return undefined }
}

function sameInstallDaemonEntries(entryPath: string, platform: NodeJS.Platform): readonly string[] {
  const impl = isWindows(platform) ? win32 : posix, win = isWindows(platform)
  const rawVariants = new Set<string>([entryPath])
  const resolvedEntry = safeRealpath(entryPath)
  if (resolvedEntry) rawVariants.add(resolvedEntry)
  const candidates = new Set<string>()
  for (const variant of rawVariants) {
    candidates.add(normalizeDaemonPath(variant, platform))
    const clean = impl.normalize(win ? variant.replaceAll('/', '\\') : variant)
    const file = impl.basename(clean), parentDir = impl.dirname(clean), parentName = impl.basename(parentDir)
    if (!XERXES_INSTALL_ENTRY_TAILS.some(([d, f]) => win ? parentName.toLowerCase() === d && file.toLowerCase() === f : parentName === d && file === f)) continue
    const packageRoot = impl.dirname(parentDir)
    if (!packageRoot || packageRoot === parentDir) continue
    for (const [d, f] of XERXES_INSTALL_ENTRY_TAILS) {
      const sibling = impl.join(packageRoot, d, f)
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
  const normLaunch = normalizeDaemonPath(launchBinary.trim(), platform)
  return Boolean(normLaunch && normalizeDaemonPath(trimmed, platform) === normLaunch) || /(?:^|[\\/])bun(?:\.exe)?$/i.test(trimmed)
}

export function parseDaemonCommandEntry(command: string, launch: BunDaemonLaunch, platform: NodeJS.Platform = process.platform): string | undefined {
  const [entryPath, daemon, projectFlag, projectDir, socketFlag, socketPath, pidFlag, pidPath] = launch.args
  if (daemon !== 'daemon' || projectFlag !== '--project-dir' || socketFlag !== '--socket' || pidFlag !== '--pid-file' || !entryPath || !projectDir || !socketPath || !pidPath) return undefined
  if ([entryPath, projectDir, socketPath, pidPath].some(v => /[\r\n\0]/.test(v))) return undefined
  const win = isWindows(platform), observed = (win ? command.replaceAll('"', '') : command).trim()
  if (!observed) return undefined
  const rawSuffix = ` --socket ${socketPath} --pid-file ${pidPath}`
  if (!(win ? observed.toLowerCase() : observed).endsWith(win ? rawSuffix.toLowerCase() : rawSuffix)) return undefined
  const beforeSocket = observed.slice(0, observed.length - rawSuffix.length), marker = ' daemon --project-dir '
  const markerIdx = beforeSocket.indexOf(marker)
  if (markerIdx <= 0) return undefined
  const observedProject = beforeSocket.slice(markerIdx + marker.length)
  if (!observedProject.trim() || observedProject.includes(' --socket ') || observedProject.includes(' --pid-file ')) return undefined
  const beforeDaemon = beforeSocket.slice(0, markerIdx)
  for (let i = 0; i < beforeDaemon.length; i += 1) {
    if (beforeDaemon[i] !== ' ') continue
    const right = beforeDaemon.slice(i + 1).trim()
    if (right && isExpectedDaemonBinary(beforeDaemon.slice(0, i), launch.binary, platform)) return right
  }
  return undefined
}

export function daemonCommandMatches(command: string, launch: BunDaemonLaunch, platform: NodeJS.Platform = process.platform): boolean {
  const expectedEntry = launch.args[0]
  if (!expectedEntry) return false
  const observedEntry = parseDaemonCommandEntry(command, launch, platform)
  if (!observedEntry) return false
  const candidates = new Set(sameInstallDaemonEntries(expectedEntry, platform))
  if (candidates.has(normalizeDaemonPath(observedEntry, platform))) return true
  const realObserved = safeRealpath(observedEntry)
  return realObserved ? candidates.has(normalizeDaemonPath(realObserved, platform)) : false
}

type Environment = Readonly<Record<string, string | undefined>>
export function bunDaemonEnvironment(expectedBuildId: string, environment: Environment = process.env): NodeJS.ProcessEnv {
  return { ...environment, ...(expectedBuildId ? { XERXES_DAEMON_BUILD_ID: expectedBuildId } : {}) }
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

export class NativeDaemonUnsupportedError extends Error {
  readonly method: string
  constructor(method: string) {
    super(`Native Bun daemon does not implement ${method}. ${NATIVE_UNSUPPORTED_RPC_GUIDANCE[method] ?? 'Use /help to see supported native commands.'}`)
    this.name = 'NativeDaemonUnsupportedError'
    this.method = method
  }
}

export function formatBunDaemonStartupFailure(error: unknown): string {
  return `Bun daemon startup failed: ${(error instanceof Error ? error.message : String(error)) || 'unknown error'}`
}

const firstEnv = (env: Environment, ...names: readonly string[]): string => {
  for (const n of names) { const v = env[n]?.trim(); if (v) return v }
  return ''
}

export function bunDaemonLaunch(projectDir: string, socketPath: string, pidPath: string, environment: Environment = process.env): BunDaemonLaunch {
  const binary = firstEnv(environment, 'XERXES_TUI_BUN', 'XERXES_BUN') || 'bun'
  const entryPath = resolveBunDaemonEntry(projectDir, environment)
  return { binary, entryPath, args: [entryPath, 'daemon', '--project-dir', projectDir, '--socket', socketPath, '--pid-file', pidPath] }
}

export function resolveBunDaemonEntry(projectDir: string, environment: Environment = process.env): string {
  const configured = firstEnv(environment, 'XERXES_TUI_BUN_DAEMON', 'XERXES_BUN_DAEMON')
  if (configured) {
    const entryPath = isAbsolute(configured) ? configured : resolve(projectDir, configured)
    if (!existsSync(entryPath)) throw new Error(`Configured Bun daemon entry does not exist: ${entryPath}`)
    return entryPath
  }
  const uiDir = dirname(fileURLToPath(import.meta.url)), pkgRoot = resolve(uiDir, '..', '..')
  const candidates = [join(projectDir, 'xerxes', 'src', 'cli.ts'), join(projectDir, 'xerxes', 'dist', 'cli.js'), join(pkgRoot, 'src', 'cli.ts'), join(pkgRoot, 'dist', 'cli.js'), resolve(uiDir, '..', 'bin', 'xerxes.js')]
  const found = [...new Set(candidates)].find(c => existsSync(c))
  if (!found) throw new Error('Could not locate the Bun daemon entry. Set XERXES_TUI_BUN_DAEMON (or XERXES_BUN_DAEMON) to the runtime cli path.')
  return found
}

export function shellResultFromSlashResponse(response: Record<string, unknown>): { readonly code: number; readonly stderr: string; readonly stdout: string } {
  if (typeof response.code === 'number' && Number.isInteger(response.code)) {
    return { code: response.code, stdout: typeof response.stdout === 'string' ? response.stdout : '', stderr: typeof response.stderr === 'string' ? response.stderr : '' }
  }
  if (response.ok === false) return { code: 127, stdout: '', stderr: String(response.error ?? 'Bang-command execution is unavailable in the Bun daemon.') }
  return { code: 0, stdout: typeof response.output === 'string' ? response.output : '', stderr: typeof response.stderr === 'string' ? response.stderr : '' }
}

// ── Client ──────────────────────────────────────────────────────────────

interface Pending { resolve: (value: unknown) => void; reject: (err: Error) => void; timer: NodeJS.Timeout; onResponse?: (result: unknown) => void }
type RpcObject = Record<string, any>

export interface GatewayClientOptions {
  providerRelay?: (binding: string, frame: Readonly<Record<string, unknown>>, signal: AbortSignal) => Promise<unknown>
  externalSocketPath?: string; externalStatusPath?: string; bunBinary?: string; bunDaemonPath?: string
  expectedDaemonBuildId?: string; projectDir?: string; sessionKey?: string; preparedSession?: { id: string; key: string }
}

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
  private readonly approvalRequestIds = new Map<string, string>()
  private lastApprovalRequestId = ''
  private readonly silentSockets = new WeakSet<Socket>()
  private writeChain: Promise<void> = Promise.resolve()
  private initializeTranscriptCapture: { rows: GatewayTranscriptMessage[]; sessionId: string | null } | null = null

  constructor(opts: GatewayClientOptions = {}) {
    super()
    this.providerRelay = opts.providerRelay
    this.setMaxListeners(100)
    this.bunBinary = opts.bunBinary?.trim() || undefined
    this.bunDaemonPath = opts.bunDaemonPath?.trim() || undefined
    this.expectedDaemonBuildId = opts.expectedDaemonBuildId?.trim() || process.env.XERXES_EXPECTED_DAEMON_BUILD_ID?.trim() || ''
    this.externalSocketPath = opts.externalSocketPath
    this.externalStatusPath = opts.externalStatusPath
    this.projectDir = this.externalSocketPath ? (opts.projectDir || '/') : resolveProjectDir(opts.projectDir)
    this.sessionKey = opts.sessionKey ?? `tui:${randomKey()}`
    this.activeSessionKey = this.sessionKey
    if (opts.preparedSession) this.rememberSessionKey(opts.preparedSession.id, opts.preparedSession.key)
  }

  start(): Promise<void> {
    if (this.socket) return Promise.resolve()
    if (this.startPromise) return this.startPromise
    const attempt = this.startOnce()
    this.startPromise = attempt
    const clear = () => { if (this.startPromise === attempt) this.startPromise = null }
    void attempt.then(clear, clear)
    return attempt
  }

  private launchEnv(): NodeJS.ProcessEnv {
    return { ...process.env, ...(this.bunBinary ? { XERXES_TUI_BUN: this.bunBinary } : {}), ...(this.bunDaemonPath ? { XERXES_TUI_BUN_DAEMON: this.bunDaemonPath } : {}) }
  }

  private async startOnce(): Promise<void> {
    if (this.externalSocketPath) {
      const deadline = Date.now() + (this.connectedExternalBefore ? 30_000 : 0)
      for (;;) {
        if (this.closed) throw new Error('Remote connection cancelled')
        if (await this.tryConnect(this.externalSocketPath)) break
        if (this.externalStatusPath) {
          let failed = false
          try {
            const status: unknown = JSON.parse(await readFile(this.externalStatusPath, 'utf8'))
            failed = isPlainObject(status) && status.state === 'failed'
          } catch (error) {
            if (!(error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT')) {
              throw new Error('SSH recovery status is unreadable. Your draft is preserved; exit and reconnect with /machine.')
            }
          }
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
      } catch (error) { await this.detachSocketSilently(); throw error }
      this.connectedExternalBefore = true
      this.emitClient('gateway.ready', { socketPath: this.externalSocketPath, spawned: false })
      return
    }
    if (!process.env.XERXES_DAEMON_SOCKET) {
      const legacy = legacyProjectDaemonPaths(this.projectDir)
      if ((process.platform === 'win32' || existsSync(legacy.socketPath)) && await this.tryConnect(legacy.socketPath)) {
        if (!await releaseIdleProjectDaemon((m, p) => this.rawRequest<Record<string, unknown>>(m, p ?? {}, 5000))) {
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
        socketPath = scoped.socketPath; pidPath = scoped.pidPath
        void reapSupersededBuildScopedDaemons({
          daemonDir: dirname(pidPath), launch: bunDaemonLaunch(this.projectDir, socketPath, pidPath, this.launchEnv()),
          targetPidPath: pidPath, targetSocketPath: socketPath
        }).catch(() => undefined)
        if (await this.tryConnect(socketPath) && await this.ensureConnectedDaemonCurrent(socketPath, pidPath, false)) {
          this.emitClient('gateway.ready', { socketPath, spawned: false })
          return
        }
      }
    }
    this.spawnBunDaemon(socketPath, pidPath)
    const deadline = Date.now() + STARTUP_TIMEOUT_MS
    while (Date.now() < deadline) {
      if (this.spawnError) throw new Error(`could not start Bun daemon: ${this.spawnError.message}`)
      if (this.proc && this.proc.exitCode !== null && this.proc.exitCode !== 0) {
        throw new Error(`daemon exited (code ${this.proc.exitCode}) before becoming ready:\n${this.stderrSnapshot()}`)
      }
      if (await this.tryConnect(socketPath)) {
        if (!await this.ensureConnectedDaemonCurrent(socketPath, pidPath, false)) {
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
      const finish = (ok: boolean) => { if (!settled) { settled = true; clearTimeout(timer); if (!ok) sock.destroy(); res(ok) } }
      const timer = setTimeout(() => finish(false), SOCKET_OPERATION_TIMEOUT_MS)
      timer.unref?.()
      const onError = () => finish(false)
      sock.once('error', onError)
      sock.once('connect', () => {
        sock.removeListener('error', onError)
        if (settled || this.closed) { sock.destroy(); finish(false); return }
        this.attachSocket(sock); finish(true)
      })
    })
  }

  private async ensureConnectedDaemonCurrent(socketPath: string, pidPath: string, allowCrossInstallFallback = false): Promise<boolean> {
    const expectedBuildId = this.expectedDaemonBuildId
    if (!expectedBuildId) return true
    let status: RpcObject
    try { status = await this.probeDaemonIdentity() } catch (error) {
      await this.detachSocketSilently()
      throw new Error(`could not verify Bun daemon build ${expectedBuildId}: ${error instanceof Error ? error.message : String(error)}`)
    }
    const actualBuildId = String(status.daemon_build_id ?? '').trim()
    if (actualBuildId === expectedBuildId && String(status.runtime ?? '') === 'bun-typescript' && positiveInteger(status.daemon_protocol) === 35) return true
    const daemonPid = positiveInteger(status.pid)
    const [pidFilePid, activity, command] = await Promise.all([
      pidFromFileAsync(pidPath),
      this.rawRequest<RpcObject>('session.active_list', { history_limit: 0 }, DAEMON_IDENTITY_TIMEOUT_MS).catch(() => null),
      daemonPid === undefined ? Promise.resolve('') : daemonProcessCommand(daemonPid)
    ])
    const sessions = activity && Array.isArray(activity.sessions) ? activity.sessions : null
    const activeTurns = sessions === null || sessions.some(row => !row || typeof row !== 'object' || Boolean(String((row as RpcObject).active_turn_id ?? '').trim()) || String((row as RpcObject).status ?? '') === 'working')
    const activeSubagents = nonNegativeInteger(status.active_subagents)
    const launch = bunDaemonLaunch(this.projectDir, socketPath, pidPath, this.launchEnv())
    const decisionInput: DaemonBuildDecisionInput = {
      activeSubagents, activeTurns, actualBuildId, commandMatches: daemonCommandMatches(command, launch),
      daemonPid, daemonProtocol: positiveInteger(status.daemon_protocol), daemonRuntime: String(status.runtime ?? ''),
      expectedBuildId, explicitSocket: Boolean(process.env.XERXES_DAEMON_SOCKET?.trim()), pidFilePid
    }
    const decision = daemonBuildDecision(decisionInput)
    if (decision === 'current') return true
    const mismatch = `Bun daemon build mismatch (running ${actualBuildId || 'unknown'}, expected ${expectedBuildId})`
    if (decision === 'reject' || daemonPid === undefined) {
      await this.detachSocketSilently()
      if (allowCrossInstallFallback && shouldFallbackToBuildScopedDaemon(decisionInput)) {
        this.fallbackDaemonPaths = buildScopedDaemonPaths(expectedBuildId)
        return false
      }
      const busy = activeTurns || activeSubagents === undefined || activeSubagents > 0
      const stop = daemonPid === undefined ? `find its pid in ${pidPath} and stop that process` : `stop it with: kill ${daemonPid}`
      const runningEntry = daemonPid === undefined ? undefined : parseDaemonCommandEntry(command, launch)
      const origin = runningEntry ? ` (running ${runningEntry})` : ''
      throw new Error(busy
        ? `${mismatch}. A session or subagent is still working, so Xerxes left the daemon running. Retry once it goes idle, or ${stop}, then relaunch.`
        : `${mismatch}. The daemon was not started by this Xerxes install${origin}, so Xerxes will not stop it for you. To continue, ${stop}, then relaunch.`)
    }
    const restart = await this.rawRequest<Record<string, unknown>>('runtime.restart_if_idle', {
      requested_by: `Xerxes TUI with build ${expectedBuildId.slice(0, 12)} (daemon had ${actualBuildId.slice(0, 12) || 'unknown'})`
    })
    await this.detachSocketSilently()
    if (restart.ok !== true) throw new Error(mismatch + '. The shared runtime is busy or cannot restart safely; existing work was left running.')
    const deadline = Date.now() + 5000
    while (processIsAlive(daemonPid) && Date.now() < deadline) await delay(DAEMON_CONNECT_RETRY_MS)
    if (processIsAlive(daemonPid)) throw new Error(`${mismatch}. The stale local daemon did not stop after SIGTERM.`)
    return false
  }

  private async probeDaemonIdentity(): Promise<RpcObject> {
    let lastError: unknown = null
    for (let i = 0; i < DAEMON_IDENTITY_ATTEMPTS; i += 1) {
      try { return await this.rawRequest<RpcObject>('runtime.status', {}, DAEMON_IDENTITY_TIMEOUT_MS) } catch (err) { lastError = err }
    }
    throw lastError instanceof Error ? lastError : new Error(String(lastError))
  }

  private async detachSocketSilently(): Promise<void> {
    const socket = this.socket
    if (!socket) return
    this.silentSockets.add(socket)
    await new Promise<void>(res => {
      const done = () => { clearTimeout(timer); res() }
      const timer = setTimeout(done, SOCKET_OPERATION_TIMEOUT_MS)
      timer.unref?.()
      socket.once('close', done)
      socket.destroy()
      if (socket.destroyed) done()
    })
  }

  private attachSocket(sock: Socket): void {
    this.socket = sock
    this.buffer = ''
    sock.setMaxListeners?.(32)
    sock.setEncoding('utf8')
    sock.on('data', (chunk: string) => this.onData(chunk))
    sock.on('error', err => this.emitClient('gateway.error', { message: String((err as Error).message ?? err) }))
    // The daemon never half-closes a live connection. Bun 1.3.12 would otherwise wait forever to send what a lost daemon can't read.
    sock.on('end', () => sock.destroy())
    sock.on('close', () => {
      const active = this.socket === sock
      if (!active) return
      this.socket = null; this.connectionLeaseAttached = false
      if (this.recoveryDelivery) this.recoverySnapshotRequired = true
      this.recoveryDelivery = null; this.approvalRequestIds.clear(); this.lastApprovalRequestId = ''
      if (!this.closed && !this.silentSockets.has(sock)) { this.emitClient('gateway.closed', {}); this.emit('close') }
      for (const [, p] of this.pending) { clearTimeout(p.timer); p.reject(new Error('gateway socket closed')) }
      this.pending.clear()
    })
  }

  private spawnBunDaemon(socketPath: string, pidPath: string): void {
    const launch = bunDaemonLaunch(this.projectDir, socketPath, pidPath, this.launchEnv())
    this.spawnError = null
    this.proc = spawn(launch.binary, launch.args, { stdio: ['ignore', 'ignore', 'pipe'], detached: true, env: bunDaemonEnvironment(this.expectedDaemonBuildId) })
    this.spawnedDaemon = true
    this.proc.once('error', error => { this.spawnError = error; this.pushStderr(`Bun daemon launch failed: ${error.message}`) })
    this.proc.stderr?.setEncoding('utf8')
    this.proc.stderr?.on('data', (chunk: string) => {
      for (const line of chunk.split('\n')) {
        if (!line) continue
        this.pushStderr(line); this.emitClient('gateway.stderr', { line: truncate(line) })
      }
    })
    this.proc.unref()
  }

  // ── O(N) NDJSON line framing ─────────────────────────────────────────

  private exceedsFrameLimit(text: string): boolean {
    if (text.length > MAX_GATEWAY_FRAME_BYTES) return true
    if (text.length * 3 <= MAX_GATEWAY_FRAME_BYTES) return false
    return Buffer.byteLength(text, 'utf8') > MAX_GATEWAY_FRAME_BYTES
  }

  private onData(chunk: string): void {
    const buf = this.buffer ? this.buffer + chunk : chunk
    let pos = 0, nl = buf.indexOf('\n')
    while (nl !== -1) {
      const line = buf.slice(pos, nl)
      pos = nl + 1
      if (this.exceedsFrameLimit(line)) { this.closeForOversizedFrame(); return }
      if (line.length > 0 && (line.charCodeAt(0) === 123 || line.trim())) this.onLine(line)
      nl = buf.indexOf('\n', pos)
    }
    this.buffer = pos === buf.length ? '' : pos > 0 ? buf.slice(pos) : buf
    if (this.buffer.length > 0 && this.exceedsFrameLimit(this.buffer)) this.closeForOversizedFrame()
  }

  private closeForOversizedFrame(): void {
    this.buffer = ''
    this.emitClient('gateway.protocol_error', { message: `gateway frame exceeds maximum size of ${MAX_GATEWAY_FRAME_BYTES} bytes` })
    this.socket?.destroy()
  }

  private onLine(line: string): void {
    let parsed: unknown
    try { parsed = JSON.parse(line) } catch { this.emitClient('gateway.protocol_error', { line: truncate(line) }); return }
    this.onFrame(parsed, this.recoveryDelivery !== null ? Buffer.byteLength(line, 'utf8') : undefined, line)
  }

  private onFrame(parsed: unknown, byteLen?: number, rawLine?: string): void {
    if (!isPlainObject(parsed)) {
      this.emitClient('gateway.protocol_error', { line: truncate(rawLine ?? '') })
      return
    }
    const frame = parsed as { id?: unknown; method?: unknown; result?: unknown; error?: unknown; params?: unknown }
    if (frame.id !== undefined && frame.id !== null) {
      const pending = this.pending.get(frame.id as number)
      if (!pending) return
      this.pending.delete(frame.id as number); clearTimeout(pending.timer)
      if (frame.error) {
        const err = isPlainObject(frame.error) ? frame.error : {}
        const code = typeof err.code === 'number' ? ` ${err.code}` : ''
        pending.reject(new Error(`rpc${code}: ${typeof err.message === 'string' && err.message ? err.message : 'unknown error'}`))
      } else {
        pending.onResponse?.(frame.result); pending.resolve(frame.result)
      }
      return
    }
    if (frame.method === 'provider.remote.request') { this.handleRemoteProviderRequest(frame.params); return }
    if (frame.method === 'event' && isPlainObject(frame.params)) {
      if (this.recoveryDelivery) {
        this.recoveryDelivery.bytes += byteLen ?? Buffer.byteLength(JSON.stringify(parsed))
        if (this.recoveryDelivery.bytes > 1024 * 1024) {
          this.emitClient('gateway.protocol_error', { message: 'Reconnect event buffer exceeded its limit; reopen the saved session.' })
          this.socket?.destroy(); return
        }
        this.recoveryDelivery.live.push(parsed); return
      }
      const type = typeof frame.params.type === 'string' ? frame.params.type : ''
      if (!type || (frame.params.payload !== undefined && !isPlainObject(frame.params.payload))) {
        this.emitClient('gateway.protocol_error', { line: truncate(rawLine ?? '') }); return
      }
      const payload = (frame.params.payload as Record<string, unknown> | undefined) ?? {}
      if (type === 'approval_request') {
        const reqId = String(payload.id ?? payload.request_id ?? ''), sid = typeof payload.session_id === 'string' ? payload.session_id : ''
        this.lastApprovalRequestId = reqId
        if (sid && reqId) boundedSet(this.approvalRequestIds, sid, reqId, MAX_SESSION_KEYS)
      }
      if (payload.kind === 'tool' && normalizeEventType(type) === 'btw_event') {
        const sid = typeof payload.session_id === 'string' ? payload.session_id : ''
        const rawTool = isPlainObject(payload.tool) ? payload.tool : null
        const toolName = rawTool && typeof rawTool.name === 'string' ? rawTool.name.trim() : ''
        if (toolName) {
          const btwPayload: BtwEventPayload = {
            session_id: sid, request_id: typeof payload.request_id === 'string' ? payload.request_id : '', kind: 'tool',
            ...compactObj({ model: optionalTrimmedText(payload.model) }),
            tool: {
              name: toolName, ...compactObj({ target: optionalTrimmedText(rawTool?.target) }),
              status: rawTool?.status === 'running' || rawTool?.status === 'error' ? rawTool.status : 'done'
            }
          }
          this.emitEvent(sid ? { type: 'btw_event', payload: btwPayload, session_id: sid } : { type: 'btw_event', payload: btwPayload })
          return
        }
      }
      const sid = typeof payload.session_id === 'string' ? payload.session_id : typeof payload.background_task_id === 'string' ? payload.background_task_id : ''
      for (const evt of adaptDaemonEvent(type, payload)) this.emitEvent(sid ? ({ ...evt, session_id: sid } as AnyEvent) : evt)
      return
    }
    this.emitClient('gateway.protocol_error', { line: truncate(rawLine ?? '') })
  }

  private handleRemoteProviderRequest(params: unknown): void {
    const socket = this.socket
    if (!socket || !isPlainObject(params) || typeof params.binding !== 'string' || !/^[a-f0-9]{32}$/.test(params.binding) ||
      typeof params.request_id !== 'string' || !/^[a-f0-9]{32}$/.test(params.request_id)) return
    const answer = (reply: unknown) => {
      if (this.socket !== socket || socket.destroyed) return
      void this.request('provider.remote.reply', { binding: params.binding, request_id: params.request_id, reply }).catch(() => {})
    }
    if (!this.providerRelay || this.privateRelayCalls >= 16) { answer({ error: 'grant_unavailable' }); return }
    const req = params.frame
    if (!isPlainObject(req) || (req.op !== 'next' && req.op !== 'cancel') || typeof req.id !== 'string' || !/^[a-zA-Z0-9_-]{1,64}$/.test(req.id)) {
      answer({ error: 'invalid_request' }); return
    }
    const ctrl = new AbortController(), cancel = () => ctrl.abort()
    socket.once('close', cancel); this.privateRelayCalls++
    const deadline = setTimeout(cancel, 60_000); deadline.unref?.()
    const aborted = new Promise<unknown>(res => ctrl.signal.addEventListener('abort', () => res({ error: 'cancelled' }), { once: true }))
    void Promise.race([Promise.resolve().then(() => this.providerRelay!(params.binding as string, req, ctrl.signal)), aborted])
      .then(answer, () => answer({ error: 'provider_failed' }))
      .finally(() => { clearTimeout(deadline); socket.removeListener('close', cancel); this.privateRelayCalls-- })
  }

  // ── Requests ────────────────────────────────────────────────────────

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
    if (UNSUPPORTED_METHODS.has(method)) throw new NativeDaemonUnsupportedError(method)
    if (SESSION_PASSTHROUGH_METHODS.has(method)) return this.rawRequest<T>(method, { ...params, session_key: this.keyFor(params.session_id) })
    switch (method) {
      case 'setup.status': return this.setupStatus() as Promise<T>
      case 'commands.catalog': return this.commandsCatalog() as Promise<T>
      case 'config.get': return this.configGet(params) as T
      case 'config.set': return this.configSet(params) as Promise<T>
      case 'session.create': return this.sessionCreate(params) as Promise<T>
      case 'session.resume': return this.sessionResume(params) as Promise<T>
      case 'session.activate': return this.sessionActivate(params) as Promise<T>
      case 'session.active_list': return this.sessionActiveList(params) as Promise<T>
      case 'session.peek': return this.sessionPeek(params) as Promise<T>
      case 'session.list': return this.sessionHistoryList(params) as Promise<T>
      case 'session.delete': return this.sessionDelete(params) as Promise<T>
      case 'session.most_recent': return this.sessionMostRecent() as Promise<T>
      case 'session.title': return this.sessionTitle(params) as Promise<T>
      case 'session.status': return this.sessionStatus(params) as Promise<T>
      case 'session.compress': return this.sessionCompress(params) as Promise<T>
      case 'session.usage': return this.sessionUsage(params) as Promise<T>
      case 'session.save': return this.sessionSave(params) as Promise<T>
      case 'session.undo': return this.sessionUndo(params) as Promise<T>
      case 'session.interrupt': return this.nativeSuccess('cancel', { session_key: this.keyFor(params.session_id) }) as Promise<T>
      case 'session.steer': return this.rawRequest<T>('steer', { content: String(params.text ?? ''), session_key: this.keyFor(params.session_id) })
      case 'prompt.submit':
        return this.nativeSuccess('turn.submit', {
          session_key: this.keyFor(params.session_id), text: String(params.text ?? ''),
          ...compactObj({
            submission_id: optionalTrimmedText(params.submission_id),
            display_text: typeof params.display_text === 'string' ? params.display_text : undefined,
            images: Array.isArray(params.images) && params.images.length ? params.images : undefined
          })
        }) as Promise<T>
      case 'prompt.background': return this.nativeSuccess('turn.background', { session_key: this.keyFor(params.session_id), text: String(params.text ?? '') }) as Promise<T>
      case 'learning.list':
      case 'learning.review': return this.rawRequest<T>(method, { ...params, session_key: this.keyFor(params.session_key ?? params.session_id) })
      case 'slash.exec': return this.slashExec(params) as Promise<T>
      case 'command.dispatch': return this.slashExec({ command: `/${String(params.name ?? '')} ${String(params.arg ?? '')}`.trim(), session_id: params.session_id }) as Promise<T>
      case 'shell.exec': return this.shellExec(params) as Promise<T>
      case 'approval.respond': return this.approvalRespond(params) as Promise<T>
      case 'clarify.respond': return this.clarifyRespond(params) as Promise<T>
      case 'complete.path':
      case 'complete.slash': return this.complete(method, params) as Promise<T>
      case 'image.attach': return this.imageAttach(params) as Promise<T>
      case 'browser.manage': return this.browserManage(params) as Promise<T>
      case 'model.options': return this.modelOptions(params) as Promise<T>
      case 'model.models': return this.modelModels(params) as Promise<T>
      case 'reasoning.levels': return this.reasoningLevels() as Promise<T>
      case 'swarm.status': return this.swarmStatus(params as { session_id?: string | null }) as Promise<T>
      case 'swarm.board': return this.swarmBoard(params as SwarmBoardParams) as Promise<T>
      case 'swarm.post': return this.swarmPost(params as unknown as SwarmPostParams) as Promise<T>
      case 'swarm.kill': return this.swarmKill(params as unknown as SwarmKillParams) as Promise<T>
      case 'swarm.model': return this.swarmModel(params as SwarmModelParams) as Promise<T>
      case 'swarm.inspect': return this.swarmInspect(params as unknown as SwarmInspectParams) as Promise<T>
      case 'swarm.activate': return this.swarmActivate(params as SwarmActivateParams) as Promise<T>
      case 'session.side_question': return this.sideQuestion(params as unknown as SideQuestionParams) as Promise<T>
      case 'acp.agents': return this.acpAgents(params as AcpAgentsParams) as Promise<T>
      case 'acp.catalog': return this.acpCatalog(params as AcpCatalogParams) as Promise<T>
      case 'acp.connect': return this.acpConnect(params as unknown as AcpConnectParams) as Promise<T>
      case 'acp.disconnect': return this.acpDisconnect(params as AcpDisconnectParams) as Promise<T>
      case 'acp.cancel': return this.acpCancel(params as AcpCancelParams) as Promise<T>
      case 'acp.set_model': return this.acpSetModel(params as unknown as AcpSetModelParams) as Promise<T>
      case 'acp.set_mode': return this.acpSetMode(params as unknown as AcpSetModeParams) as Promise<T>
      case 'acp.set_config_option': return this.acpSetConfigOption(params as unknown as AcpSetConfigOptionParams) as Promise<T>
      case 'acp.authenticate': return this.acpAuthenticate(params as unknown as AcpAuthenticateParams) as Promise<T>
      case 'acp.login': return this.acpLogin(params as unknown as AcpLoginParams) as Promise<T>
      case 'acp.sessions': return this.acpSessions(params as AcpSessionsParams) as Promise<T>
      case 'acp.fork': return this.acpFork(params as AcpForkParams) as Promise<T>
      default: return this.rawRequest<T>(method, params)
    }
  }

  private rawRequest<T = unknown>(method: string, params: Record<string, unknown> = {}, timeoutMs = REQUEST_TIMEOUT_MS, onResponse?: (result: unknown) => void): Promise<T> {
    if (!this.socket) return Promise.reject(new Error('gateway not connected'))
    const id = this.nextId++, frame = JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n'
    return new Promise<T>((res, rej) => {
      const timer = setTimeout(() => { this.pending.delete(id); rej(new Error(`rpc timeout: ${method} (${timeoutMs}ms)`)) }, timeoutMs)
      this.pending.set(id, { resolve: res as (v: unknown) => void, reject: rej, timer, ...(onResponse ? { onResponse } : {}) })
      this.enqueueWrite(frame).catch(err => { clearTimeout(timer); if (this.pending.delete(id)) rej(err instanceof Error ? err : new Error(String(err))) })
    })
  }

  private enqueueWrite(frame: string): Promise<void> {
    const next = this.writeChain.then(() => {
      const sock = this.socket
      if (!sock) return Promise.reject(new Error('gateway not connected'))
      return new Promise<void>((res, rej) => { sock.write(frame, err => (err ? rej(err) : res())) })
    })
    this.writeChain = next.catch(() => {})
    return next
  }

  private async nativeSuccess(method: string, params: Record<string, unknown>, onResponse?: (result: unknown) => void): Promise<RpcObject> {
    const raw = await this.rawRequest<RpcObject>(method, params, REQUEST_TIMEOUT_MS, onResponse)
    if (raw.ok === false) throw new Error(String(raw.error ?? `native daemon rejected ${method}`))
    return raw
  }

  notify(method: string, params: Record<string, unknown> = {}): void {
    if (!this.socket) return
    void this.enqueueWrite(JSON.stringify({ jsonrpc: '2.0', method, params }) + '\n').catch(() => {})
  }

  close(): void {
    this.closed = true; this.startPromise = null; this.connectionLeaseToken = undefined
    this.connectionLeaseAttached = false; this.recoverySnapshotRequired = false; this.recoveryDelivery = null
    const socket = this.socket; this.socket = null
    for (const [, p] of this.pending) { clearTimeout(p.timer); p.reject(new Error('gateway closed')) }
    this.pending.clear()
    socket?.end()
  }

  kill(_reason = ''): void { this.close(); this.proc?.stderr?.destroy(); this.proc = null; this.emit('exit') }
  drain(): void {}
  getLogTail(lines = 20): string { return this.stderrRing.slice(-Math.max(1, lines)).join('\n') }
  stderrSnapshot(): string { return this.stderrRing.join('\n') }
  get didSpawnDaemon(): boolean { return this.spawnedDaemon }
  get connected(): boolean { return this.socket !== null }
  get hasConnectionLease(): boolean { return this.connectionLeaseToken !== undefined }

  finishSessionRecovery(sessionId: string): void {
    const delivery = this.recoveryDelivery
    if (!delivery || delivery.sessionId !== sessionId) return
    this.recoveryDelivery = null
    for (const raw of delivery.replay) {
      if (!isPlainObject(raw) || !isPlainObject(raw.params)) continue
      const type = raw.params.type
      if (type === 'approval_request' || type === 'question_request') continue
      if (type === 'notification' && isPlainObject(raw.params.payload) && raw.params.payload.category === 'history') continue
      this.onFrame(raw)
    }
    const restored = new Set<string>()
    for (const raw of delivery.interactions) {
      if (!isPlainObject(raw) || (raw.type !== 'approval_request' && raw.type !== 'question_request') || !isPlainObject(raw.payload)) continue
      const requestId = raw.payload.id ?? raw.payload.request_id
      if (typeof requestId === 'string') restored.add(requestId)
      this.onFrame({ jsonrpc: '2.0', method: 'event', params: raw })
    }
    for (const raw of delivery.live) {
      if (isPlainObject(raw) && isPlainObject(raw.params) && isPlainObject(raw.params.payload) &&
        (raw.params.type === 'approval_request' || raw.params.type === 'question_request')) {
        const requestId = raw.params.payload.id ?? raw.params.payload.request_id
        if (typeof requestId === 'string' && restored.has(requestId)) continue
      }
      this.onFrame(raw)
    }
  }

  discardSessionRecovery(sessionId?: string): void {
    if (sessionId === undefined || this.recoveryDelivery?.sessionId === sessionId) this.recoveryDelivery = null
  }

  private async reclaimConnectionLease(): Promise<boolean> {
    if (!this.connectionLeaseToken || this.connectionLeaseAttached) return false
    const lease = await this.rawRequest<RpcObject>('connection.lease', { token: this.connectionLeaseToken, project_dir: this.projectDir })
    if (lease.ok === false && lease.code === 'lease_expired') { this.connectionLeaseToken = undefined; return false }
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
    this.connectionLeaseToken = lease.token; this.connectionLeaseAttached = true
  }

  // ── Session & config RPC adapters ───────────────────────────────────

  private async commandsCatalog(): Promise<RpcObject> {
    const raw = await this.rawRequest<RpcObject>('commands.catalog', {}).catch(() => null)
    if (raw && typeof raw === 'object' && Array.isArray(raw.pairs)) return raw
    const pairs: [string, string][] = [
      ['/help', 'show help'], ['/new', 'start a new session'], ['/resume', 'resume a session'],
      ['/model', 'switch model'], ['/provider', 'manage providers'], ['/skills', 'list skills'],
      ['/compact', 'compact context'], ['/steer', 'steer the active turn'], ['/quit', 'quit']
    ]
    return { canon: Object.fromEntries(pairs.map(([n]) => [n, n])), categories: [{ name: 'core', pairs }], pairs, skill_count: 0, sub: {} }
  }

  private async setupStatus(): Promise<RpcObject> {
    const raw = (await this.rawRequest('provider_list', {})) as RpcObject
    return { provider_configured: Array.isArray(raw.profiles) && raw.profiles.length > 0 }
  }

  private configGet(params: Record<string, unknown>): RpcObject {
    const key = String(params.key ?? '')
    if (key === 'full') return { config: { display: { mouse_tracking: 'all', show_reasoning: true, tui_agents_nudge: true, tui_auto_resume_recent: false }, paste_collapse_char_threshold: 12000, paste_collapse_threshold: 20, voice: {} } }
    if (key === 'mtime') return { mtime: 0 }
    return { value: '' }
  }

  private async configSet(params: Record<string, unknown>): Promise<RpcObject> {
    const key = String(params.key ?? ''), value = String(params.value ?? ''), session_key = this.keyFor(params.session_id)
    if (key === 'model' && value) {
      const scoped = value.replace(/\s+--(?:global|tui-session)\s*$/i, '').trim()
      const m = scoped.match(/^(.*?)\s+--provider\s+(.+)$/i)
      const model = (m?.[1] ?? scoped).trim(), provider = m?.[2]?.trim()
      if (!model) throw new Error('model id is required')
      const raw = await this.nativeSuccess('set_model', { model, ...(provider ? { provider_profile: provider } : {}), session_key })
      return { value: String(raw.model ?? model) }
    }
    if (key === 'reasoning') {
      const raw = await this.nativeSuccess('set_reasoning', { reasoning_effort: value, session_key })
      const effort = String(raw.reasoning_effort ?? value)
      return { info: { reasoning_effort: effort }, value: effort }
    }
    if (key === 'mode') {
      const raw = await this.nativeSuccess('set_mode', { mode: value, session_key })
      const mode = String(raw.mode ?? value)
      return { info: { mode, plan_mode: raw.plan_mode === true }, value: mode }
    }
    return { value }
  }

  private async sessionCreate(params: Record<string, unknown>): Promise<RpcObject> {
    const nextKey = `tui:${randomKey()}`, finishCapture = this.captureInitializeInfo()
    try {
      const agentId = optionalTrimmedText(params.agent_id)
      const raw = await this.nativeSuccess('initialize', { session_owned_turns: true, project_dir: this.projectDir, session_key: nextKey, ...(agentId ? { agent_id: agentId } : {}) })
      await this.enableConnectionLease(raw)
      const captured = finishCapture(), session = (raw.session ?? {}) as RpcObject, sessionId = String(session.id ?? '').trim()
      if (!sessionId) throw new Error('native daemon initialize returned no session id')
      this.activeSessionKey = nextKey; this.rememberSessionKey(sessionId, nextKey)
      return { info: await this.sessionInfoFromInitialize(raw, session, captured), session_id: sessionId }
    } catch (error) { finishCapture(); throw error }
  }

  private async sessionResume(params: Record<string, unknown>): Promise<RpcObject> {
    const id = String(params.session_id ?? ''), nextKey = id ? (this.sessionKeys.get(id) ?? `tui:${randomKey()}`) : this.sessionKey
    const finishCapture = this.captureInitializeInfo(true, id || null)
    try {
      const reclaimed = await this.reclaimConnectionLease()
      const preserve = reclaimed && params.preserve_view === true && !this.recoverySnapshotRequired
      const restoringSocket = this.socket
      if (preserve) this.recoveryDelivery = { sessionId: id, replay: [], interactions: [], live: [], bytes: 0 }
      const raw = await this.nativeSuccess('initialize', {
        session_owned_turns: true, project_dir: this.projectDir, resume_session_id: id, session_key: nextKey,
        ...(preserve || params.history_limit === 0 ? { history_limit: 0 } : {})
      })
      await this.enableConnectionLease(raw)
      const captured = finishCapture(), session = (raw.session ?? {}) as RpcObject, sessionId = String(session.id ?? '').trim()
      if (!sessionId) throw new Error('native daemon resume returned no session id')
      if (preserve && sessionId !== id) throw new Error('Reconnect returned a different session; the current view was preserved.')
      const reconnected = preserve && Array.isArray(raw.reconnect_events)
      if (preserve && !reconnected) throw new Error('Reconnect journal is unavailable; the current view was preserved. Reopen the saved session.')
      if (this.recoveryDelivery) {
        this.recoveryDelivery.sessionId = sessionId
        this.recoveryDelivery.replay = reconnected ? raw.reconnect_events : []
        this.recoveryDelivery.interactions = Array.isArray(raw.pending_interactions) ? raw.pending_interactions : []
      } else if (Array.isArray(raw.pending_interactions) && raw.pending_interactions.length && params.history_limit !== 0) {
        this.recoveryDelivery = { sessionId, replay: [], interactions: raw.pending_interactions, live: [], bytes: 0 }
      }
      const responseMsgs = transcriptFromStoredMessages(session.messages), messages = responseMsgs.length ? responseMsgs : captured.transcript
      const messageCount = typeof session.message_count === 'number' ? session.message_count : typeof session.messages === 'number' ? session.messages : messages.length
      const confirmedKey = optionalTrimmedText(session.key) || nextKey
      this.activeSessionKey = confirmedKey; this.rememberSessionKey(sessionId, confirmedKey)
      const status = liveSessionStatus(session), info = await this.sessionInfoFromInitialize(raw, session, captured)
      if (this.socket !== restoringSocket) throw new Error('Connection changed while restoring the session. Retry the connection.')
      this.recoverySnapshotRequired = false
      return {
        reconnected, recovery_pending: this.recoveryDelivery !== null, info,
        todos: Array.isArray(session.todos) ? session.todos : undefined, inflight: inflightFromSession(session),
        message_count: messageCount, messages, resumed: sessionId, running: status !== 'idle', session_id: sessionId, status,
        ...compactObj({ title: optionalTrimmedText(session.title), subagent_snapshots: subagentSnapshotsFromSession(session) })
      }
    } catch (error) {
      if (this.recoveryDelivery) this.recoverySnapshotRequired = true
      this.recoveryDelivery = null; finishCapture(); throw error
    }
  }

  private async sessionActivate(params: Record<string, unknown>): Promise<RpcObject> {
    const id = String(params.session_id ?? ''), nextKey = this.keyFor(id)
    const statusRaw = await this.nativeSuccess('session.status', { session_key: nextKey })
    const targetCwd = optionalTrimmedText((statusRaw.session as RpcObject | undefined)?.cwd) || this.projectDir
    const delivery = { sessionId: id, replay: [] as unknown[], interactions: [] as unknown[], live: [] as unknown[], bytes: 0 }
    this.recoveryDelivery = delivery
    try {
      const raw = await this.nativeSuccess('session.open', { project_dir: targetCwd, session_key: nextKey }, result => {
        if (!isPlainObject(result) || result.ok === false) return
        delivery.live = delivery.live.filter(f => !(isPlainObject(f) && isPlainObject(f.params) && SNAPSHOT_COVERED_EVENTS.has(normalizeEventType(String(f.params.type ?? '')))))
      })
      const session = (raw.session ?? {}) as RpcObject, sessionId = String(session.id ?? '').trim()
      if (!sessionId) throw new Error('native daemon activation returned no session id')
      if (this.recoveryDelivery) {
        this.recoveryDelivery.sessionId = sessionId
        this.recoveryDelivery.interactions = Array.isArray(raw.pending_interactions) ? raw.pending_interactions : []
      }
      this.activeSessionKey = nextKey; this.rememberSessionKey(sessionId, nextKey)
      const status = liveSessionStatus(session), info = await this.sessionInfoFromInitialize(raw, session, { info: null, usage: null })
      return {
        info, inflight: inflightFromSession(session), todos: Array.isArray(session.todos) ? session.todos : undefined,
        message_count: Number(session.message_count ?? session.messages ?? 0), messages: transcriptFromStoredMessages(session.transcript),
        recovery_pending: this.recoveryDelivery !== null, running: status !== 'idle', session_id: sessionId, session_key: nextKey, status,
        ...compactObj({ title: optionalTrimmedText(session.title), subagent_snapshots: subagentSnapshotsFromSession(session) })
      }
    } catch (error) { this.finishSessionRecovery(this.recoveryDelivery?.sessionId ?? id); throw error }
  }

  private async sessionActiveList(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.active_list', { ...params, history_limit: 0 })
    const sessions = (Array.isArray(raw.sessions) ? raw.sessions : []).map((row: RpcObject) => {
      const id = String(row.id ?? row.session_id ?? row.key ?? '')
      if (id && row.key) this.rememberSessionKey(id, String(row.key))
      const lastActive = Number(row.last_active), act = optionalTrimmedText(isPlainObject(row.inflight) ? row.inflight.user : undefined)
      const title = optionalTrimmedText(row.title) ?? ''
      return {
        ...optionalSessionLinkFields(row),
        ...compactObj({ activity: act && !looksLikeInternalUserPrompt(act) ? act : undefined, last_active: Number.isFinite(lastActive) ? lastActive : undefined }),
        current: this.keyFor(id) === this.activeSessionKey, id, message_count: Number(row.messages ?? 0),
        model: String(row.model ?? ''), preview: title, status: liveSessionStatus(row), title
      }
    })
    return { sessions }
  }

  private async sessionHistoryList(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.list', params)
    const sessions = (Array.isArray(raw.sessions) ? raw.sessions : []).map((row: RpcObject) => {
      const id = String(row.session_id ?? row.id ?? row.key ?? '')
      if (id && row.key) this.rememberSessionKey(id, String(row.key))
      const updatedAt = Date.parse(String(row.updated_at ?? '')) / 1000, title = optionalTrimmedText(row.title) ?? ''
      return {
        ...optionalSessionLinkFields(row), id, message_count: Number(row.message_count ?? row.messages ?? 0),
        preview: title, source: 'saved', ...(Number.isFinite(updatedAt) ? { last_message_at: updatedAt } : {}),
        started_at: Number.isFinite(updatedAt) ? updatedAt : 0, title
      }
    })
    return { sessions }
  }

  private async sessionStatus(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.status', { session_key: this.keyFor(params.session_id), ...(params.history_limit === 0 ? { history_limit: 0 } : {}) })
    return params.structured === true ? raw : { output: JSON.stringify(raw.session ?? raw, null, 2) }
  }

  private async sessionPeek(params: Record<string, unknown>): Promise<RpcObject> {
    const sid = String(params.session_id ?? '').trim()
    if (!sid) throw new Error('session id is required')
    const raw = await this.nativeSuccess('session.status', { session_key: this.keyFor(sid) })
    const session = isPlainObject(raw.session) ? raw.session : undefined
    if (!session) throw new Error(`live session not found: ${sid}`)
    return {
      todos: Array.isArray(session.todos) ? session.todos : undefined, inflight: inflightFromSession(session),
      messages: transcriptFromStoredMessages(session.transcript), session_id: String(session.id ?? sid), status: liveSessionStatus(session),
      ...compactObj({ subagent_snapshots: subagentSnapshotsFromSession(session) })
    }
  }

  private async sessionMostRecent(): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.most_recent', { project_dir: this.projectDir })
    const session = isPlainObject(raw.session) ? raw.session : null
    if (!session) return {}
    const sid = optionalTrimmedText(session.session_id ?? session.id)
    return { ...(sid ? { session_id: sid } : {}), source: 'saved', title: String(session.title ?? '') }
  }

  private async sessionDelete(params: Record<string, unknown>): Promise<RpcObject> {
    const req = String(params.session_id ?? '').trim()
    if (!req) throw new Error('session id is required')
    const deleted = String((await this.nativeSuccess('session.delete', { session_id: req })).session_id ?? '').trim()
    if (!deleted) throw new Error('native session deletion returned no session id')
    return { deleted }
  }

  private async sessionTitle(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.title', { session_key: this.keyFor(params.session_id), ...(typeof params.title === 'string' ? { title: params.title } : {}) })
    return { title: String(raw.title ?? '') }
  }

  private async sessionCompress(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.compress', { session_key: this.keyFor(params.session_id) })
    const compacted = raw.compacted === true, before = finiteNumber(raw.tokens_before), after = finiteNumber(raw.tokens_after)
    return {
      ...compactObj({ before_tokens: before, after_tokens: after }),
      summary: { headline: compacted ? 'context compacted' : 'nothing to compress', noop: !compacted, ...compactObj({ token_line: before !== undefined && after !== undefined ? `${before} → ${after} tokens` : undefined }) }
    }
  }

  private async sessionSave(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.save', { session_key: this.keyFor(params.session_id), ...(typeof params.title === 'string' ? { title: params.title } : {}) })
    const file = typeof (raw.session as RpcObject | null | undefined)?.path === 'string' ? (raw.session as RpcObject).path : ''
    if (!file) throw new Error('native session save returned no transcript path')
    return { file }
  }

  private async sessionUndo(params: Record<string, unknown>): Promise<RpcObject> {
    return { removed: finiteNumber((await this.nativeSuccess('session.undo', { session_key: this.keyFor(params.session_id) })).dropped) ?? 0 }
  }

  private async browserManage(params: Record<string, unknown>): Promise<RpcObject> {
    const url = optionalTrimmedText(params.url)
    const raw = await this.nativeSuccess('browser.manage', { action: String(params.action ?? 'status').trim().toLowerCase(), ...(url ? { url } : {}) })
    const st = isPlainObject(raw.status) ? raw.status : undefined
    if (!st || typeof st.connected !== 'boolean') throw new Error('native browser manager returned no connection status')
    return { connected: st.connected, kind: typeof st.kind === 'string' ? st.kind : 'none', pages: Array.isArray(raw.pages) ? raw.pages : [], ...(typeof st.endpoint === 'string' ? { url: st.endpoint } : {}) }
  }

  private async sessionUsage(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = await this.nativeSuccess('session.status', { session_key: this.keyFor(params.session_id) })
    return usageFromStatus((raw.session ?? raw) as Record<string, unknown>)
  }

  private async slashExec(params: Record<string, unknown>): Promise<RpcObject> {
    const raw = String(params.command ?? '').trim(), command = /^[\/!#]/.test(raw) ? raw : `/${raw}`
    const result = (await (/^\/?compact(?:\s|$)/u.test(command.trim()) ? this.rawRequest('slash', { command }, 30 * 60_000) : this.rawRequest('slash', { command }))) as RpcObject
    return { ...result, output: result.ok === false ? 'error: ' + String(result.error ?? 'command was rejected') : typeof result.output === 'string' ? result.output : '' }
  }

  private async shellExec(params: Record<string, unknown>): Promise<RpcObject> {
    return shellResultFromSlashResponse((await this.rawRequest('slash', { command: `!${String(params.command ?? '')}` })) as Record<string, unknown>)
  }

  private async imageAttach(params: Record<string, unknown>): Promise<RpcObject> {
    const rawPath = String(params.path ?? '').trim()
    if (!rawPath) throw new ImageAttachmentError('image.attach requires a path')
    const cwd = typeof params.cwd === 'string' && params.cwd.trim() ? params.cwd : process.cwd()
    const loaded = await loadImageAttachment(resolveAttachmentPath(rawPath, cwd))
    return { attached: true, data: loaded.data, media_type: loaded.mediaType, name: loaded.name, path: loaded.path, size: loaded.size }
  }

  respondToPermission(
    requestId: string,
    response: ApprovalResponseKind | 'allow_once' | 'allow_always' | 'reject_once' | 'reject_always' | 'once' | 'session' | 'deny',
    optionId?: string, sessionId?: string
  ): Promise<unknown> {
    return this.approvalRespond({ choice: response, request_id: requestId, ...compactObj({ option_id: optionId, session_id: sessionId }) })
  }

  private approvalRespond(params: Record<string, unknown>): Promise<unknown> {
    const choice = String(params.choice ?? params.decision ?? '')
    const response = choice === 'always' || choice === 'allow_always' ? 'always'
      : choice === 'session' || choice === 'approve_for_session' ? 'approve_for_session'
      : choice === 'deny' || choice === 'reject' || choice === 'reject_once' || choice === 'reject_always' ? 'reject' : 'approve'
    const sid = String(params.session_id ?? '').trim()
    const request_id = String(params.request_id || (sid ? this.approvalRequestIds.get(sid) : '') || this.lastApprovalRequestId)
    if (sid) this.approvalRequestIds.delete(sid)
    return this.rawRequest('permission_response', { request_id, response, ...compactObj({ option_id: optionalTrimmedText(params.option_id) }) })
  }

  private clarifyRespond(params: Record<string, unknown>): Promise<unknown> {
    const [request_id, qId = 'q'] = String(params.request_id ?? '').split(':', 2)
    if (isPlainObject(params.answers)) {
      const answers = Object.fromEntries(Object.entries(params.answers).map(([k, v]) => [k, Array.isArray(v) ? v.map(String) : String(v ?? '')]))
      return this.rawRequest('question_response', { answers, request_id })
    }
    const answer = Array.isArray(params.answer) ? params.answer.map(String) : String(params.answer ?? '')
    return this.rawRequest('question_response', { answers: { [qId]: answer }, request_id })
  }

  private async complete(method: string, params: Record<string, unknown>): Promise<RpcObject> {
    const text = method === 'complete.path' ? String(params.word ?? '') : String(params.text ?? '')
    const sessionKey = params.session_id !== undefined ? this.keyFor(params.session_id) : this.activeSessionKey
    const raw = (await this.rawRequest('complete', {
      ...(method === 'complete.path' && typeof params.path_prefix === 'string' ? { path_prefix: params.path_prefix } : { text }),
      ...(sessionKey ? { session_key: sessionKey } : {})
    })) as RpcObject
    const items = Array.isArray(raw.completions) ? raw.completions.map((item: RpcObject) => ({
      display: String(item.label ?? item.value ?? ''),
      group: item.category ? String(item.category) : item.kind === 'skill' ? 'skills' : undefined,
      ...(item.kind === 'command' || item.kind === 'skill' ? { kind: item.kind } : {}),
      meta: item.meta ? String(item.meta) : undefined,
      ...(typeof item.source === 'string' && item.source ? { source: item.source } : {}),
      text: String(item.value ?? '')
    })) : []
    return { items, replace_from: method === 'complete.slash' ? 1 : undefined }
  }

  private async modelOptions(params: Record<string, unknown>): Promise<RpcObject> {
    const session_key = this.keyFor(params.session_id)
    const [raw, status] = (await Promise.all([
      this.rawRequest('provider_list', { for_model_selection: true, session_key }),
      this.rawRequest('session.status', { session_key })
    ])) as [RpcObject, RpcObject]
    const profiles = Array.isArray(raw.profiles) ? raw.profiles : []
    const session = isPlainObject(status.session) ? status.session : undefined
    const runtimeName = String(session?.profile_name ?? '').trim()
    const current = session && Object.prototype.hasOwnProperty.call(session, 'profile_name') && raw.local_setup !== true
      ? (profiles.find((p: RpcObject) => String(p.name ?? p.provider ?? '').trim() === runtimeName) as RpcObject | undefined)
      : (profiles.find((p: RpcObject) => Boolean(p.active)) as RpcObject | undefined)
    const currentName = String(current?.name ?? current?.provider ?? '').trim()
    return {
      model: String(session?.model ?? '').trim() || String(current?.model ?? ''),
      provider: currentName,
      providers: profiles.map((p: RpcObject) => {
        const slug = String(p.name ?? p.provider ?? 'provider')
        return {
          configured_model: p.provider === 'kimi-code' && !/^(kimi|k[0-9])(?:[-./]|$)/i.test(String(p.model ?? '')) ? '' : String(p.model ?? ''),
          is_current: Boolean(currentName && slug === currentName),
          name: String(p.label ?? '').trim() || slug, provider_type: String(p.provider ?? ''), slug
        }
      })
    }
  }

  private async modelModels(params: Record<string, unknown>): Promise<RpcObject> {
    const profileName = String(params.profile_name ?? params.profile ?? '').trim()
    if (!profileName) throw new Error('provider profile name is required')
    const raw = await this.nativeSuccess('fetch_models', { profile_name: profileName, for_model_selection: true })
    const models = Array.isArray(raw.models) ? [...new Set(raw.models.map(m => String(m).trim()).filter(Boolean))] : []
    const catalog = Array.isArray(raw.catalog)
      ? raw.catalog.filter(isPlainObject).map(e => ({
          id: String(e.id ?? '').trim(),
          ...compactObj({
            context_limit: typeof e.context_limit === 'number' ? e.context_limit : undefined,
            context_source: e.context_source ? String(e.context_source) : undefined,
            max_output_tokens: typeof e.max_output_tokens === 'number' ? e.max_output_tokens : undefined,
            output_source: e.output_source ? String(e.output_source) : undefined,
            overridden: e.overridden === true ? true : undefined,
            display_name: optionalTrimmedText(e.display_name), description: optionalTrimmedText(e.description)
          })
        })).filter(e => Boolean(e.id))
      : []
    return { models, ...compactObj({ catalog: catalog.length ? catalog : undefined, source: raw.source ? String(raw.source) : undefined, warning: raw.warning ? String(raw.warning) : undefined }) }
  }

  private async reasoningLevels(): Promise<RpcObject> {
    const raw = await this.nativeSuccess('reasoning_levels', {})
    const levels = (Array.isArray(raw.levels) ? raw.levels : [])
      .map((e: RpcObject) => ({ description: e.description ? String(e.description) : '', effort: String(e.effort ?? '').trim() }))
      .filter((e: { effort: string }) => Boolean(e.effort))
    return { current: String(raw.current ?? ''), default: raw.default ? String(raw.default) : '', levels, source: String(raw.source ?? ''), shape: String(raw.shape ?? ''), note: String(raw.note ?? '') }
  }

  // ── Native Swarm, Side Question & External ACP RPC helpers ──────────

  private scopedParams(sessionId?: unknown, sessionKeyOverride?: unknown): RpcObject {
    const sid = optionalTrimmedText(sessionId), sk = optionalTrimmedText(sessionKeyOverride) ?? this.keyFor(sid)
    return compactObj({ session_id: sid, session_key: sk || undefined })
  }

  async swarmStatus(params: { session_id?: string | null } = {}): Promise<SwarmStatusSnapshot> {
    return normalizeSwarmStatus(await this.nativeSuccess('swarm.status', this.scopedParams(params.session_id)), optionalTrimmedText(params.session_id) ?? '')
  }

  async swarmBoard(params: SwarmBoardParams = {}): Promise<SwarmBoardResponse> {
    const seqs = Array.isArray(params.seqs) ? params.seqs.filter((s): s is number => typeof s === 'number' && Number.isSafeInteger(s) && s > 0) : undefined
    return normalizeSwarmBoardResponse(await this.nativeSuccess('swarm.board', {
      ...this.scopedParams(params.session_id),
      ...compactObj({ since: finiteInt(params.since), limit: finiteInt(params.limit), seqs, channel: optionalTrimmedText(params.channel) })
    }))
  }

  async swarmPost(params: SwarmPostParams): Promise<SwarmPostResponse> {
    const channel = optionalTrimmedText(params.channel)
    const raw = await this.nativeSuccess('swarm.post', {
      ...this.scopedParams(params.session_id), text: String(params.text ?? ''),
      ...compactObj({ channel, as_feedback: params.as_feedback === true ? true : undefined })
    })
    return { status: 'posted', seq: nonNegativeInteger(raw.seq) ?? 0, channel: optionalTrimmedText(raw.channel) ?? channel ?? 'main' }
  }

  async swarmKill(params: SwarmKillParams): Promise<SwarmKillResponse> {
    const raw = await this.nativeSuccess('swarm.kill', { ...this.scopedParams(params.session_id), name: String(params.name ?? '').trim() })
    return {
      status: 'killed',
      ...compactObj({ ok: typeof raw.ok === 'boolean' ? raw.ok : undefined, killed: Array.isArray(raw.killed) ? raw.killed.map(i => String(i).trim()).filter(Boolean) : undefined })
    }
  }

  async swarmModel(params: SwarmModelParams = {}): Promise<SwarmModelResponse> {
    const name = optionalTrimmedText(params.name), model = optionalTrimmedText(params.model)
    const raw = await this.nativeSuccess('swarm.model', { ...this.scopedParams(params.session_id), ...compactObj({ name, model, reason: optionalTrimmedText(params.reason) }) })
    return {
      status: 'switched',
      ...compactObj({ ok: typeof raw.ok === 'boolean' ? raw.ok : undefined, name: optionalTrimmedText(raw.name) ?? name, model: optionalTrimmedText(raw.model) ?? model })
    }
  }

  async swarmInspect(params: SwarmInspectParams): Promise<SwarmMemberInspectResponse> {
    const name = String(params.name ?? '').trim()
    return normalizeSwarmInspectResponse(
      await this.nativeSuccess('swarm.inspect', { ...this.scopedParams(params.session_id), name, ...compactObj({ limit: finiteInt(params.limit) }) }),
      optionalTrimmedText(params.session_id) ?? '', name
    )
  }

  async swarmActivate(params: SwarmActivateParams = {}): Promise<SwarmActivateResponse> {
    const raw = await this.nativeSuccess('swarm.activate', { ...this.scopedParams(params.session_id), enabled: params.enabled !== false })
    return { ok: raw.ok !== false, active: raw.active !== false, ...compactObj({ prompt_overlay: optionalTrimmedText(raw.prompt_overlay) }) }
  }

  async sideQuestion(params: SideQuestionParams): Promise<SideQuestionResponse> {
    const sid = optionalTrimmedText(params.session_id), requestId = optionalTrimmedText(params.request_id), question = String(params.question ?? '').trim()
    const history = Array.isArray(params.history)
      ? params.history.filter(r => Boolean(r) && (r.role === 'user' || r.role === 'assistant') && typeof r.content === 'string' && r.content.trim().length > 0).map(r => ({ role: r.role, content: r.content }))
      : undefined
    const raw = await this.rawRequest<RpcObject>('session.side_question', {
      ...this.scopedParams(params.session_id, params.session_key), question,
      ...compactObj({ request_id: requestId, model: optionalTrimmedText(params.model), history: history?.length ? history : undefined })
    })
    return {
      ok: raw.ok !== false, request_id: optionalTrimmedText(raw.request_id) ?? requestId ?? '',
      session_id: optionalTrimmedText(raw.session_id) ?? sid ?? '', question: typeof raw.question === 'string' && raw.question ? raw.question : question,
      answer: typeof raw.answer === 'string' ? raw.answer : '', model: optionalTrimmedText(raw.model) ?? '',
      ...compactObj({ error: optionalTrimmedText(raw.error) })
    }
  }

  private acpBindingResponse(raw: RpcObject): { ok: boolean; binding?: AcpSessionBinding; error?: string } {
    return { ok: raw.ok === true, ...compactObj({ binding: isPlainObject(raw.binding) ? (raw.binding as unknown as AcpSessionBinding) : undefined, error: optionalTrimmedText(raw.error) }) }
  }

  async acpAgents(params: AcpAgentsParams = {}): Promise<AcpAgentsResponse> {
    const raw = await this.rawRequest<RpcObject>('acp.agents', this.scopedParams(params.session_id, params.session_key))
    return {
      ok: raw.ok !== false, agents: Array.isArray(raw.agents) ? (raw.agents as AcpExternalAgentInfo[]) : [],
      active: isPlainObject(raw.active) ? (raw.active as unknown as AcpSessionBinding) : null, ...compactObj({ error: optionalTrimmedText(raw.error) })
    }
  }

  async acpCatalog(params: AcpCatalogParams = {}): Promise<AcpCatalogResponse> {
    const raw = await this.rawRequest<RpcObject>('acp.catalog', this.scopedParams(params.session_id, params.session_key))
    return {
      ok: raw.ok !== false, connected: raw.connected === true,
      commands: Array.isArray(raw.commands) ? (raw.commands as AcpAvailableCommand[]) : [],
      skills: Array.isArray(raw.skills) ? (raw.skills as AcpDiscoveredSkill[]) : [],
      config_options: Array.isArray(raw.config_options) ? (raw.config_options as AcpExternalConfigOption[]) : [],
      ...compactObj({
        binding: isPlainObject(raw.binding) ? (raw.binding as unknown as AcpSessionBinding) : undefined,
        capabilities: isPlainObject(raw.capabilities) ? (raw.capabilities as unknown as AcpRuntimeCapabilities) : undefined,
        error: optionalTrimmedText(raw.error)
      })
    }
  }

  async acpConnect(params: AcpConnectParams): Promise<AcpConnectResponse> {
    const args = Array.isArray(params.args) ? params.args.filter((i): i is string => typeof i === 'string') : undefined
    const addDirs = Array.isArray(params.additional_directories) ? params.additional_directories.filter((i): i is string => typeof i === 'string' && i.trim().length > 0) : undefined
    const raw = await this.rawRequest<RpcObject>('acp.connect', {
      ...this.scopedParams(params.session_id, params.session_key), agent_id: String(params.agent_id ?? '').trim(),
      ...compactObj({
        cwd: optionalTrimmedText(params.cwd), command: optionalTrimmedText(params.command),
        args: args?.length ? args : undefined, mode_id: optionalTrimmedText(params.mode_id),
        resume_session_id: optionalTrimmedText(params.resume_session_id), additional_directories: addDirs?.length ? addDirs : undefined,
        ide_mcp_port: finiteInt(params.ide_mcp_port), agent: optionalTrimmedText(params.agent),
        sandbox: typeof params.sandbox === 'boolean' ? params.sandbox : undefined
      })
    })
    return {
      ...this.acpBindingResponse(raw),
      ...compactObj({
        install_hint: optionalTrimmedText(raw.install_hint), auth_required: raw.auth_required === true ? true : undefined,
        auth_methods: Array.isArray(raw.auth_methods) ? (raw.auth_methods as AcpAuthMethodInfo[]) : undefined
      })
    }
  }

  async acpDisconnect(params: AcpDisconnectParams = {}): Promise<AcpDisconnectResponse> {
    const raw = await this.rawRequest<RpcObject>('acp.disconnect', this.scopedParams(params.session_id, params.session_key))
    return { ok: raw.ok !== false, disconnected: raw.disconnected === true, binding: null, ...compactObj({ error: optionalTrimmedText(raw.error) }) }
  }

  async acpCancel(params: AcpCancelParams = {}): Promise<AcpCancelResponse> {
    const raw = await this.rawRequest<RpcObject>('acp.cancel', this.scopedParams(params.session_id, params.session_key))
    return { ok: raw.ok !== false, cancelled: raw.cancelled === true, ...compactObj({ error: optionalTrimmedText(raw.error) }) }
  }

  async acpSetModel(params: AcpSetModelParams): Promise<AcpSetModelResponse> {
    return this.acpBindingResponse(await this.rawRequest<RpcObject>('acp.set_model', { ...this.scopedParams(params.session_id, params.session_key), model_id: String(params.model_id ?? '').trim() }))
  }

  async acpSetMode(params: AcpSetModeParams): Promise<AcpSetModeResponse> {
    return this.acpBindingResponse(await this.rawRequest<RpcObject>('acp.set_mode', { ...this.scopedParams(params.session_id, params.session_key), mode_id: String(params.mode_id ?? '').trim() }))
  }

  async acpSetConfigOption(configId: string, value: string | boolean, opts?: { session_id?: string | null; session_key?: string }): Promise<AcpSetConfigOptionResponse>
  async acpSetConfigOption(params: AcpSetConfigOptionParams): Promise<AcpSetConfigOptionResponse>
  async acpSetConfigOption(
    first: AcpSetConfigOptionParams | string, val?: string | boolean, opts?: { session_id?: string | null; session_key?: string }
  ): Promise<AcpSetConfigOptionResponse> {
    const p: AcpSetConfigOptionParams = typeof first === 'string' ? { config_id: first, value: val as string | boolean, ...(opts ?? {}) } : first
    const value = typeof p.value === 'boolean' ? p.value : String(p.value ?? '').trim()
    return this.acpBindingResponse(await this.rawRequest<RpcObject>('acp.set_config_option', {
      ...this.scopedParams(p.session_id, p.session_key), config_id: String(p.config_id ?? '').trim(), value,
      ...compactObj({ type: typeof value === 'boolean' ? 'boolean' : optionalTrimmedText(p.type) })
    }))
  }

  async acpAuthenticate(methodId: string, agentId?: string, opts?: { session_id?: string | null; session_key?: string }): Promise<AcpAuthenticateResponse>
  async acpAuthenticate(params: AcpAuthenticateParams): Promise<AcpAuthenticateResponse>
  async acpAuthenticate(
    first: AcpAuthenticateParams | string, agentIdArg?: string, opts?: { session_id?: string | null; session_key?: string }
  ): Promise<AcpAuthenticateResponse> {
    const p: AcpAuthenticateParams = typeof first === 'string' ? { method_id: first, ...(agentIdArg ? { agent_id: agentIdArg } : {}), ...(opts ?? {}) } : first
    const raw = await this.rawRequest<RpcObject>('acp.authenticate', {
      ...this.scopedParams(p.session_id, p.session_key), method_id: String(p.method_id ?? '').trim(), ...compactObj({ agent_id: optionalTrimmedText(p.agent_id) })
    })
    const mode: 'agent' | 'terminal' | undefined = raw.mode === 'agent' || raw.mode === 'terminal' ? raw.mode : undefined
    return {
      ok: raw.ok === true,
      ...compactObj({
        mode, command: optionalTrimmedText(raw.command),
        args: Array.isArray(raw.args) ? raw.args.filter((i): i is string => typeof i === 'string') : undefined,
        env: isPlainObject(raw.env) ? Object.fromEntries(Object.entries(raw.env).map(([k, v]) => [k, String(v ?? '')])) : undefined,
        label: optionalTrimmedText(raw.label), error: optionalTrimmedText(raw.error)
      })
    }
  }

  async acpLogin(params: AcpLoginParams): Promise<AcpLoginResponse> {
    const loginId = optionalTrimmedText(params.login_id)
    const raw = await this.rawRequest<RpcObject>('acp.login', {
      action: params.action, ...this.scopedParams(params.session_id, params.session_key),
      ...compactObj({ login_id: loginId, agent_id: optionalTrimmedText(params.agent_id), cwd: optionalTrimmedText(params.cwd), code: typeof params.code === 'string' ? params.code : undefined })
    })
    const rawPhase = typeof raw.phase === 'string' ? raw.phase : ''
    const phase: AcpLoginPhase = ACP_LOGIN_PHASES.has(rawPhase) ? (rawPhase as AcpLoginPhase) : raw.ok === false ? 'error' : 'starting'
    return {
      ok: raw.ok !== false && phase !== 'error', login_id: optionalTrimmedText(raw.login_id) ?? loginId ?? '',
      phase, needs_code: raw.needs_code === true,
      ...compactObj({ authorization_url: optionalTrimmedText(raw.authorization_url), error: optionalTrimmedText(raw.error) })
    }
  }

  async acpSessions(params: AcpSessionsParams = {}): Promise<AcpSessionsResponse> {
    const raw = await this.rawRequest<RpcObject>('acp.sessions', {
      ...this.scopedParams(params.session_id, params.session_key), ...compactObj({ cwd: optionalTrimmedText(params.cwd), cursor: optionalTrimmedText(params.cursor) })
    })
    return {
      ok: raw.ok !== false, sessions: Array.isArray(raw.sessions) ? (raw.sessions as AcpSessionSummary[]) : [],
      ...compactObj({ next_cursor: optionalTrimmedText(raw.next_cursor), error: optionalTrimmedText(raw.error) })
    }
  }

  async acpFork(params: AcpForkParams = {}): Promise<AcpForkResponse> {
    return this.acpBindingResponse(await this.rawRequest<RpcObject>('acp.fork', {
      ...this.scopedParams(params.session_id, params.session_key),
      ...compactObj({ cwd: optionalTrimmedText(params.cwd), external_session_id: optionalTrimmedText(params.external_session_id) })
    }))
  }

  // ── Internal state helpers ──────────────────────────────────────────

  private keyFor(id: unknown): string { const sid = String(id ?? '').trim(); return sid ? (this.sessionKeys.get(sid) ?? sid) : this.activeSessionKey }
  private rememberSessionKey(id: string, key: string): void { boundedSet(this.sessionKeys, id, key, MAX_SESSION_KEYS) }

  private captureInitializeInfo(captureTranscript = false, transcriptSessionId: string | null = null): () => { info: null | SessionInfo; transcript: GatewayTranscriptMessage[]; usage: null | Usage } {
    let info: null | SessionInfo = null, usage: null | Usage = null, stopped = false
    const transcript: GatewayTranscriptMessage[] = []
    if (captureTranscript) {
      if (this.initializeTranscriptCapture) throw new Error('cannot initialize two resumed sessions concurrently')
      this.initializeTranscriptCapture = { rows: transcript, sessionId: transcriptSessionId }
    }
    const isForeign = (ev: AnyEvent): boolean => {
      if (transcriptSessionId === null) return false
      const sid = (ev as { session_id?: unknown }).session_id
      return typeof sid === 'string' && sid.length > 0 && sid !== transcriptSessionId
    }
    const onInfo = (ev: AnyEvent) => {
      if (isForeign(ev)) return
      const incoming = ev.payload as SessionInfo | undefined
      if (!incoming) return
      if (info) info = mergeSessionInfo(info, incoming)
      else if (hasRenderableSessionInfo(incoming)) info = incoming
    }
    const onStatus = (ev: AnyEvent) => {
      if (isForeign(ev)) return
      const incoming = (ev.payload as { usage?: Usage } | undefined)?.usage
      if (incoming) usage = mergeUsage(usage ?? {}, incoming)
    }
    this.on('session.info', onInfo); this.on('status.update', onStatus)
    const capture = this.initializeTranscriptCapture
    return () => {
      if (!stopped) {
        stopped = true; this.off('session.info', onInfo); this.off('status.update', onStatus)
        if (capture !== null && this.initializeTranscriptCapture === capture) this.initializeTranscriptCapture = null
      }
      return { info, transcript, usage }
    }
  }

  private async sessionInfoFromInitialize(raw: RpcObject, session: RpcObject, captured: { info: null | SessionInfo; usage: null | Usage }): Promise<SessionInfo> {
    const rawInfo = sessionInfoFromInit({
      ...raw, ...session,
      context_limit: session.context_limit ?? raw.context_limit, cwd: session.cwd ?? raw.cwd,
      mode: session.mode ?? raw.mode, model: session.model ?? raw.model,
      permission_mode: session.permission_mode ?? raw.permission_mode, reasoning_effort: session.reasoning_effort ?? raw.reasoning_effort,
      session_id: session.id ?? raw.session_id, skill_descriptions: raw.skill_descriptions ?? session.skill_descriptions,
      skills: raw.skills ?? session.skills, version: raw.version ?? session.version
    })
    const withEvent = mergeSessionInfo(rawInfo, captured.info ?? undefined)
    const withUsage = captured.usage ? { ...withEvent, usage: mergeUsage(withEvent.usage ?? {}, captured.usage) } : withEvent
    const cwd = withUsage.cwd || this.projectDir
    const [headHash, version] = this.externalSocketPath
      ? ['', '']
      : await Promise.all([
          withUsage.head_hash ? Promise.resolve(withUsage.head_hash) : localGitHead(cwd),
          withUsage.version ? Promise.resolve(withUsage.version) : localProjectVersionAsync(cwd)
        ])
    return { ...withUsage, cwd, head_hash: withUsage.head_hash || headHash, version: withUsage.version || version }
  }

  private emitClient(type: string, payload: Record<string, unknown>): void { this.emitEvent({ type, payload } as AnyEvent) }

  private emitEvent(evt: AnyEvent): void {
    const capture = this.initializeTranscriptCapture
    if (evt.type === 'transcript.append' && capture) {
      const sid = (evt as { session_id?: unknown }).session_id
      if (!(capture.sessionId !== null && typeof sid === 'string' && sid !== capture.sessionId)) {
        capture.rows.push({ ...(evt.payload as GatewayTranscriptMessage) }); return
      }
    }
    this.emit('event', evt)
    if (evt.type) this.emit(evt.type, evt)
  }

  private pushStderr(line: string): void {
    this.stderrRing.push(line)
    if (this.stderrRing.length > MAX_GATEWAY_LOG_LINES) this.stderrRing.shift()
  }
}

// ── Pure helpers ────────────────────────────────────────────────────────

function boundedSet<K, V>(map: Map<K, V>, key: K, value: V, max: number): void {
  map.delete(key); map.set(key, value)
  if (map.size > max) { const oldest = map.keys().next().value; if (oldest !== undefined) map.delete(oldest) }
}

function inflightFromSession(session: RpcObject): null | SessionInflightTurn {
  const inflight = isPlainObject(session.inflight) ? session.inflight : undefined
  if (!inflight) return null
  const user = String(inflight.user ?? '')
  const tools = Array.isArray(inflight.tools)
    ? inflight.tools.flatMap((row): SessionInflightTool[] => {
        if (!isPlainObject(row)) return []
        return [{
          name: optionalTrimmedText(row.name) ?? 'tool',
          ...compactObj({
            arguments: optionalTrimmedText(row.arguments), context: optionalTrimmedText(row.context),
            duration_ms: finiteNumber(row.duration_ms), error: optionalTrimmedText(row.error),
            id: optionalTrimmedText(row.id), ok: typeof row.ok === 'boolean' ? row.ok : undefined
          })
        }]
      })
    : undefined
  return {
    assistant: String(inflight.assistant ?? ''), streaming: Boolean(inflight.streaming),
    user: looksLikeInternalUserPrompt(user) ? '' : user,
    ...compactObj({ started_at: finiteNumber(inflight.started_at), thinking: optionalTrimmedText(inflight.thinking), tools: tools?.length ? tools : undefined })
  }
}

function subagentSnapshotsFromSession(session: RpcObject): SubagentSnapshotPayload[] | undefined {
  const rows = Array.isArray(session.subagent_snapshots) ? session.subagent_snapshots : undefined
  if (!rows?.length) return undefined
  const out = rows.flatMap((row): SubagentSnapshotPayload[] => {
    if (!isPlainObject(row)) return []
    const id = optionalTrimmedText(row.id), status = optionalTrimmedText(row.status)
    return id && status ? [{ ...row, id, status } as SubagentSnapshotPayload] : []
  })
  return out.length ? out : undefined
}

function optionalSessionLinkFields(row: RpcObject): RpcObject {
  const rawKind = optionalTrimmedText(row.kind ?? row.session_kind)
  const nullable = (v: unknown): null | string | undefined => (v === null ? null : optionalTrimmedText(v))
  return compactObj({
    agent_id: optionalTrimmedText(row.agent_id),
    kind: rawKind === 'main' || rawKind === 'subagent' ? rawKind : undefined,
    model: optionalTrimmedText(row.model),
    parent_session_id: nullable(row.parent_session_id),
    resumable: typeof row.resumable === 'boolean' ? row.resumable : undefined,
    root_session_id: nullable(row.root_session_id),
    status: optionalTrimmedText(row.status),
    subagent_id: nullable(row.subagent_id)
  })
}

function liveSessionStatus(row: RpcObject): LiveSessionStatus {
  const s = optionalTrimmedText(row.status)
  return s === 'idle' || s === 'starting' || s === 'waiting' || s === 'working' ? s : row.active_turn_id ? 'working' : 'idle'
}

const positiveInteger = (v: unknown): number | undefined => (typeof v === 'number' && Number.isSafeInteger(v) && v > 0 ? v : undefined)
const nonNegativeInteger = (v: unknown): number | undefined => (typeof v === 'number' && Number.isSafeInteger(v) && v >= 0 ? v : undefined)
const finiteInt = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? Math.trunc(v) : undefined)

async function pidFromFileAsync(path: string): Promise<number | undefined> {
  try {
    const value = (await readFile(path, 'utf8')).trim()
    return /^[1-9]\d*$/.test(value) ? positiveInteger(Number(value)) : undefined
  } catch { return undefined }
}

const execFileAsync = promisify(execFile)

async function daemonProcessCommand(pid: number, platform: NodeJS.Platform = process.platform): Promise<string> {
  const target = Number.isFinite(pid) ? Math.trunc(pid) : -1
  const [cmd, args] = isWindows(platform)
    ? (['powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', `(Get-CimInstance Win32_Process -Filter "ProcessId=${target}").CommandLine`]] as const)
    : (['ps', ['-ww', '-p', String(target), '-o', 'command=']] as const)
  try {
    return (await execFileAsync(cmd, [...args], { encoding: 'utf8', ...(isWindows(platform) ? { windowsHide: true } : {}) })).stdout.trim()
  } catch { return '' }
}

function processIsAlive(pid: number): boolean {
  try { process.kill(pid, 0); return true } catch (err) { return !(err instanceof Error && 'code' in err && err.code === 'ESRCH') }
}

const truncate = (line: string): string => (line.length > MAX_LOG_LINE_BYTES ? `${line.slice(0, MAX_LOG_LINE_BYTES)}… [truncated ${line.length} bytes]` : line)
const delay = (ms: number): Promise<void> => new Promise(res => setTimeout(res, ms))
const randomKey = (): string => createHash('sha256').update(`${process.pid}:${process.hrtime.bigint()}`).digest('hex').slice(0, 12)
const hasStringGroups = (r?: Record<string, string[]>): boolean => Boolean(r && Object.values(r).some(v => Array.isArray(v) && v.length > 0))
const hasStringRecord = (r?: Record<string, string>): boolean => Boolean(r && Object.keys(r).length > 0)
const hasRenderableSessionInfo = (i: SessionInfo): boolean => Boolean(i.cwd || i.version || i.head_hash || i.model || hasStringGroups(i.skills) || hasStringGroups(i.tools))

function mergeUsage(base: Partial<Usage>, incoming?: null | Partial<Usage>): Usage {
  const m = { ...base, ...(incoming ?? {}) }
  return compact<Usage>({
    ...m, calls: m.calls ?? 0, input: m.input ?? 0, output: m.output ?? 0, total: m.total ?? 0,
    context_max: incoming?.context_max ?? base.context_max, context_used: incoming?.context_used ?? base.context_used
  })
}

function mergeSessionInfo(base: SessionInfo, incoming?: null | Partial<SessionInfo>): SessionInfo {
  if (!incoming) return base
  return compact<SessionInfo>({
    ...base, ...incoming,
    acp_binding: incoming.acp_binding !== undefined ? incoming.acp_binding : base.acp_binding,
    cwd: incoming.cwd || base.cwd, head_hash: incoming.head_hash || base.head_hash,
    model: incoming.model || base.model, mode: incoming.mode || base.mode,
    profile_name: incoming.profile_name || base.profile_name, reasoning_effort: incoming.reasoning_effort || base.reasoning_effort,
    skillDescriptions: hasStringRecord(incoming.skillDescriptions) ? incoming.skillDescriptions : base.skillDescriptions,
    skills: incoming.skills && hasStringGroups(incoming.skills) ? incoming.skills : base.skills,
    tools: incoming.tools && hasStringGroups(incoming.tools) ? incoming.tools : base.tools,
    usage: mergeUsage(base.usage ?? {}, incoming.usage), version: incoming.version || base.version
  })
}

async function localGitHead(projectDir: string): Promise<string> {
  try { return (await execFileAsync('git', ['-C', projectDir, 'rev-parse', '--short=12', 'HEAD'], { encoding: 'utf8' })).stdout.trim() } catch { return '' }
}

const projectVersionCache = new Map<string, { mtimeMs: number; size: number; version: string }>()

async function localProjectVersionAsync(projectDir: string): Promise<string> {
  const pkgPath = join(projectDir, 'package.json')
  try {
    const info = await stat(pkgPath)
    const cached = projectVersionCache.get(pkgPath)
    if (cached && cached.mtimeMs === info.mtimeMs && cached.size === info.size) return cached.version
    const parsed = JSON.parse(await readFile(pkgPath, 'utf8')) as { version?: unknown }
    const version = typeof parsed.version === 'string' ? parsed.version.trim() : ''
    boundedSet(projectVersionCache, pkgPath, { mtimeMs: info.mtimeMs, size: info.size, version }, MAX_PROJECT_VERSION_CACHE)
    return version
  } catch { return '' }
}
