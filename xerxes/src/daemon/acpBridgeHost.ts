// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { lstat, readFile, realpath, stat, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path'

import {
  AcpRpcError, AcpStdioClient, isAcpAuthRequiredError,
  type AcpAvailableCommand, type AcpClientEvent, type AcpClientHostHandlers,
  type AcpClientPermissionRequest, type AcpClientPermissionResponse,
  type AcpElicitationRequest, type AcpElicitationResponse, type AcpInitializeResult,
  type AcpMcpCapabilities, type AcpPromptCapabilities, type AcpPromptContentBlock,
  type AcpPromptUsage, type AcpSessionCapabilities, type AcpStdioClientOptions,
} from '../acp/client.js'
import {
  ACP_TURBO_MODE_ID, ACP_TURBO_MODE_OPTION, bridgeEventFromAcpClientEvent,
  classifyAcpRuntimeFeatures, ClaudeStreamJsonRunner, CodexExecJsonRunner,
  DEFAULT_CLAUDE_CODE_MODELS, DEFAULT_CODEX_MODELS, DEFAULT_CODEX_MODES, DEFAULT_CODEX_THOUGHT_LEVELS,
  discoverExternalAcpAgents, isAcpTurboMode, isUnrestrictedAcpModeId,
  readCodexConfigDefaults, resolveExecutablePath, splitCommandString,
  type AcpBridgeStreamEvent, type AcpExternalAgentInfo, type AcpExternalAgentProvider,
  type AcpExternalConfigOption, type AcpExternalConfigOptionChoice, type AcpExternalModeOption,
  type AcpExternalModelOption, type AcpRuntimeAuthMethod, type AcpRuntimeCapabilities,
  type AcpSessionBinding, type AcpToolMetaSnapshot, type ClaudeStreamJsonRunnerOptions,
  type CodexExecJsonRunnerOptions, type DiscoverExternalAcpAgentsOptions,
} from '../acp/externalAgents.js'
import { isAcpRecord } from '../acp/types.js'
import { buildAgySubprocessEnv, loadAgyRuntimeEnv } from '../auth/agyRuntimeEnv.js'
import { errorMessage } from '../core/parse.js'
import {
  AGY_TERMS_URL, companionCliSearchDirectories, ensureClaudeCode, ensureCodexCli,
  type EnsureAgyCliHost, type EnsureAgyCliResult, type EnsureClaudeCodeHost,
  type EnsureClaudeCodeResult, type EnsureCodexCliHost, type EnsureCodexCliResult,
} from '../runtime/companionInstall.js'
import { localOnlyActive, localOnlyRefusal } from '../runtime/localOnly.js'

// ── Public Types ─────────────────────────────────────────────────────────────

export type AcpDefaultCreateElicitationHandler = (
  sessionId: string, request: AcpElicitationRequest, signal?: AbortSignal,
) => Promise<AcpElicitationResponse> | AcpElicitationResponse

export type AcpDefaultRequestPermissionHandler = (
  sessionId: string, request: AcpClientPermissionRequest, signal?: AbortSignal,
) => Promise<AcpClientPermissionResponse> | AcpClientPermissionResponse

export type AcpTerminalClientHandlers = Pick<
  AcpClientHostHandlers,
  'createTerminal' | 'getTerminalOutput' | 'waitForTerminalExit' | 'killTerminal' | 'releaseTerminal'
>

export interface DaemonAcpBridgeHostOptions {
  readonly createAcpClient?: (options: AcpStdioClientOptions) => AcpStdioClient
  readonly createClaudeRunner?: (options: ClaudeStreamJsonRunnerOptions) => ClaudeStreamJsonRunner
  readonly createCodexRunner?: (options: CodexExecJsonRunnerOptions) => CodexExecJsonRunner
  readonly defaultCreateElicitation?: AcpDefaultCreateElicitationHandler
  readonly defaultRequestPermission?: AcpDefaultRequestPermissionHandler
  readonly discoverAgents?: (options?: DiscoverExternalAcpAgentsOptions) => readonly AcpExternalAgentInfo[]
  readonly ensureAgy?: (host: EnsureAgyCliHost) => Promise<EnsureAgyCliResult>
  readonly ensureClaudeCode?: (host: EnsureClaudeCodeHost) => Promise<EnsureClaudeCodeResult>
  readonly ensureCodex?: (host: EnsureCodexCliHost) => Promise<EnsureCodexCliResult>
  readonly env?: Readonly<Record<string, string | undefined>>
  readonly homeDir?: string
  readonly resolveBinary?: (command: string) => string | undefined
  readonly spawnLoginProcess?: (options: {
    readonly args: readonly string[]; readonly command: string; readonly cwd: string
    readonly env: Readonly<Record<string, string | undefined>>
  }) => AcpSpawnedLoginProcess
  readonly terminalHandlers?: AcpTerminalClientHandlers
}

export interface AcpConnectMcpServerInput {
  readonly args?: readonly string[]; readonly command?: string; readonly enabled?: boolean
  readonly env?: Readonly<Record<string, string>>; readonly headers?: Readonly<Record<string, string>>
  readonly name: string; readonly transport?: 'stdio' | 'sse' | 'streamable_http'; readonly url?: string
}

export interface AcpConnectRequest {
  readonly additionalDirectories?: readonly string[]; readonly agent?: string; readonly agentId: string
  readonly args?: readonly string[]; readonly command?: string; readonly cwd: string
  readonly ideMcpPort?: number; readonly initialModeId?: string
  readonly mcpServers?: readonly AcpConnectMcpServerInput[]; readonly permissionMode?: string
  readonly resumeSessionId?: string; readonly sandbox?: boolean; readonly sessionId: string
}

export type AcpConnectResult =
  | { readonly binding: AcpSessionBinding; readonly ok: true }
  | { readonly auth_methods?: readonly AcpRuntimeAuthMethod[]; readonly auth_required?: boolean; readonly error: string; readonly install_hint?: string; readonly ok: false }

export type AcpBindingMutationResult =
  | { readonly binding: AcpSessionBinding; readonly ok: true }
  | { readonly error: string; readonly ok: false }

export interface AcpAuthenticateRequest {
  readonly agentId?: string; readonly cwd?: string; readonly methodId: string; readonly sessionId: string
}

export type AcpAuthenticateResult =
  | { readonly mode: 'agent'; readonly ok: true }
  | { readonly args: readonly string[]; readonly command: string; readonly env: Readonly<Record<string, string>>; readonly label: string; readonly mode: 'terminal'; readonly ok: true }
  | { readonly error: string; readonly ok: false }

export type AcpLoginPhase = 'starting' | 'awaiting_code' | 'waiting_browser' | 'verifying' | 'done' | 'error' | 'cancelled'

export interface AcpLoginFlowSnapshot {
  readonly authorization_url?: string; readonly error?: string; readonly login_id: string
  readonly needs_code: boolean; readonly ok: boolean; readonly phase: AcpLoginPhase
}

export interface AcpSpawnedLoginProcess {
  readonly exited: Promise<number | null>; readonly kill: () => void; readonly pid?: number
  readonly stderr: ReadableStream<Uint8Array>; readonly stdout: ReadableStream<Uint8Array>
  readonly writeLine: (line: string) => void
}

export interface AcpListedSessionWire {
  readonly cwd?: string; readonly meta?: Readonly<Record<string, unknown>>
  readonly session_id: string; readonly title?: string; readonly updated_at?: string
}

export type AcpListSessionsHostResult =
  | { readonly next_cursor?: string; readonly ok: true; readonly sessions: readonly AcpListedSessionWire[] }
  | { readonly error: string; readonly ok: false }

export interface ExtractedAcpModelAndModeState {
  readonly config_options?: readonly AcpExternalConfigOption[]
  readonly current_mode?: string; readonly current_mode_name?: string
  readonly current_model?: string; readonly current_model_name?: string
  readonly current_model_unavailable?: true
  readonly mode_config_id?: string; readonly model_config_id?: string
  readonly models?: readonly AcpExternalModelOption[]; readonly modes?: readonly AcpExternalModeOption[]
  readonly thought_level?: string; readonly thought_level_config_id?: string
  readonly thought_levels?: readonly AcpExternalModeOption[]
}

export interface AcpPromptImageInput { readonly data: string; readonly mediaType: string }
export interface AcpPromptAudioInput { readonly data: string; readonly mediaType: string }

export interface AcpPromptResourceInput {
  readonly blob?: string; readonly description?: string; readonly mimeType?: string
  readonly name?: string; readonly path?: string; readonly size?: number; readonly text?: string
  readonly title?: string; readonly type?: 'resource' | 'resource_link'; readonly uri: string
}

export interface AcpRunPromptRequest {
  readonly audio?: readonly AcpPromptAudioInput[]
  readonly createElicitation?: (request: AcpElicitationRequest, signal?: AbortSignal) => Promise<AcpElicitationResponse> | AcpElicitationResponse
  readonly fallbackInlineText?: string; readonly images?: readonly AcpPromptImageInput[]
  readonly onEvent: (event: AcpBridgeStreamEvent) => void; readonly permissionMode?: string
  readonly requestPermission?: (request: AcpClientPermissionRequest, signal?: AbortSignal) => Promise<AcpClientPermissionResponse> | AcpClientPermissionResponse
  readonly resources?: readonly AcpPromptResourceInput[]; readonly sessionId: string
  readonly signal?: AbortSignal; readonly text: string
}

export interface AcpSteerPromptRequest {
  readonly acceptProbeMs?: number; readonly audio?: readonly AcpPromptAudioInput[]
  readonly images?: readonly AcpPromptImageInput[]; readonly onAccepted?: () => void
  readonly onFallbackQueue?: () => Promise<void> | void; readonly resources?: readonly AcpPromptResourceInput[]
  readonly sessionId: string; readonly signal?: AbortSignal; readonly text: string
}

export type AcpSteerPromptResult =
  | { readonly ok: true; readonly settled: boolean; readonly stopReason?: string }
  | { readonly error: string; readonly ok: false; readonly rejectedConcurrent: boolean }

export interface AcpRunPromptResult {
  readonly assistantText: string; readonly cancelled: boolean; readonly error?: string
  readonly externalSessionId?: string; readonly stopReason: string; readonly thinkingText: string
  readonly usage?: AcpPromptUsage
}

export interface AcpSideQuestionToolEvent { readonly name: string; readonly status: 'done' | 'error' | 'running'; readonly target: string }

export interface AcpSideQuestionRequest {
  readonly forkedPrompt?: string; readonly model?: string; readonly onDelta?: (delta: string) => void
  readonly onTool?: (tool: AcpSideQuestionToolEvent) => void; readonly prompt: string
  readonly sessionId: string; readonly signal?: AbortSignal; readonly useFork?: boolean
}

export interface AcpSideQuestionResult { readonly answer: string; readonly error?: string; readonly model: string; readonly ok: boolean }

// ── Constants & Internal Types ───────────────────────────────────────────────

const MAX_ACP_TOOL_NAMES = 256
const SESSION_CLOSE_TIMEOUT_MS = 500
const AGY_LOGIN_TTL_MS = 5 * 60_000
const AGY_LOGIN_START_WAIT_MS = 5_000
const AGY_LOGIN_SUBMIT_WAIT_MS = 15_000
const MAX_AGY_LOGIN_CODE_LENGTH = 4096
const MAX_AGY_LOGIN_LOG_CHARS = 8192
const CLIENT_FILE_MAX_BYTES = 8 * 1024 * 1024
const ANTIGRAVITY_AUTH_ERROR = 'Antigravity is not signed in. Click Login with Antigravity (or run `agy acp --login`), then retry.'
const AGY_OPT_IN_INSTALL_HINT =
  `Install Google Antigravity CLI (\`agy\`) explicitly with \`xerxes install --agy\` or from Desktop Settings → Providers. `
  + `Installing Google Antigravity is subject to the Google Antigravity Terms of Service (${AGY_TERMS_URL}).`
const SIDE_TARGET_KEYS = [
  'AbsolutePath', 'TargetFile', 'Path', 'path', 'file_path', 'SearchPath', 'DirectoryPath',
  'query', 'Query', 'pattern', 'CommandLine', 'command', 'Action', 'action', 'TaskId', 'Url', 'url',
] as const
const ANTIGRAVITY_CLIENT_READ_TITLES = new Set(['Running client_view_file', 'Run client_view_file?'])
const ANTIGRAVITY_UPDATE_STEPS_TITLES = new Set(['run update_steps', 'running update_steps', 'run update_steps?', 'update_steps', 'update steps'])
const ANTIGRAVITY_UPDATE_FOCUS_TITLES = new Set(['run update_focus', 'running update_focus', 'run update_focus?', 'update_focus', 'update focus'])
const THOUGHT_LEVEL_ALIASES = new Set(['thought_level', 'reasoning_effort', 'thinking_level'])
const CODEX_MODE_ALIASES: Readonly<Record<string, string>> = { manual: 'read-only', plan: 'read-only', auto: 'workspace-write', turbo: 'agent-full-access' }

interface ActiveAcpLoginFlow {
  authorizationUrl: string | undefined; codeSubmitted: boolean; error: string | undefined
  readonly id: string; needsCode: boolean; outputTail: string; phase: AcpLoginPhase
  readonly process: AcpSpawnedLoginProcess; readonly readyWaiters: Set<() => void>
  readonly timeout: ReturnType<typeof setTimeout>
}

interface ActiveAcpSession {
  activeAbort: AbortController | undefined; activeElicitationAbort: AbortController | undefined
  activeElicitationHandler: ((r: AcpElicitationRequest) => Promise<AcpElicitationResponse> | AcpElicitationResponse) | undefined
  activePermissionHandler: ((r: AcpClientPermissionRequest) => Promise<AcpClientPermissionResponse> | AcpClientPermissionResponse) | undefined
  activeSyntheticUpdate?: ((e: AcpClientEvent) => void) | undefined
  activeTurnError?: ((msg: string) => void) | undefined
  activeTurnLastResult?: { readonly stopReason: string; readonly usage?: AcpPromptUsage } | undefined
  activeTurnUsage?: ((usage: AcpPromptUsage) => void) | undefined
  readonly additionalDirectories: readonly string[]; binding: AcpSessionBinding; cancelSuppressUntil: number
  readonly client: AcpStdioClient; externalSessionId: string; hostTurboActive: boolean
  hostTurboUnderlyingMode: string | undefined; readonly kind: 'acp'; lastRawCommands: readonly AcpAvailableCommand[]
  readonly liveSteerTasks: Set<Promise<void>>; readonly mcpServers: readonly Readonly<Record<string, unknown>>[]
  nativeModes: readonly AcpExternalModeOption[]; outOfTurnInteractionAbort: AbortController
  readonly outOfTurnSettledToolCallIds: Set<string>; readonly promptCapabilities: AcpPromptCapabilities
  readonly readRepair?: ReturnType<typeof makeAntigravityReadRepair>; readonly sessionCapabilities: AcpSessionCapabilities
  readonly sideSessionIds: Set<string>; readonly toolMetaById: Map<string, AcpToolMetaSnapshot>
  readonly toolNamesById: Map<string, string>
  readonly updateFocusStatus?: ReturnType<typeof makeAntigravityUpdateFocus>
  readonly updateStepsPlans?: ReturnType<typeof makeAntigravityUpdateStepsPlans>
}

interface ActiveClaudeSession {
  activeAbort: AbortController | undefined; binding: AcpSessionBinding
  readonly kind: 'claude-stream-json'; lastRawCommands: readonly AcpAvailableCommand[]; readonly runner: ClaudeStreamJsonRunner
}

interface ActiveCodexSession {
  activeAbort: AbortController | undefined; binding: AcpSessionBinding
  readonly kind: 'codex-exec-json'; lastRawCommands: readonly AcpAvailableCommand[]; readonly runner: CodexExecJsonRunner
}

interface LastAcpAuthChallenge {
  readonly agentId: string; readonly args: readonly string[]; readonly authMethods: readonly AcpRuntimeAuthMethod[]
  readonly codexPath?: string; readonly command: string; readonly cwd: string; readonly provider: AcpExternalAgentProvider
}

type ActiveExternalSession = ActiveAcpSession | ActiveClaudeSession | ActiveCodexSession

// ── Small Standalone Helpers ─────────────────────────────────────────────────

function isReadOnlySideQuestionPermission(request: AcpClientPermissionRequest): boolean {
  const kind = (request.kind ?? '').trim().toLowerCase()
  if (kind === 'edit' || kind === 'write' || kind === 'delete' || kind === 'execute' || kind === 'move') return false
  const name = `${request.toolName} ${request.title}`.toLowerCase()
  if (/\b(edit|write|delete|remove|rm|run_command|command|bash|shell|exec|patch|apply|create|mkdir|mv|cp|schedule|kill)\b/.test(name)) return false
  if (kind === 'read' || kind === 'search' || kind === 'fetch' || kind === 'think') return true
  return /\b(read|view|list|glob|grep|find|search|outline|ls|cat|head|tail|stat)\b/.test(name)
}

function acpSideQuestionToolTarget(name: string, input: Record<string, unknown>, cwd: string): string {
  let raw = ''
  for (const key of SIDE_TARGET_KEYS) { const v = input[key]; if (typeof v === 'string' && v) { raw = v; break } }
  const trimmed = raw.trim()
  if (!trimmed || trimmed.toLowerCase() === name.trim().toLowerCase()) return ''
  if (isAbsolute(trimmed)) {
    const rel = relative(cwd, trimmed)
    if (rel && !rel.startsWith('..') && !isAbsolute(rel)) return rel
  }
  return trimmed.slice(0, 120)
}

function extractAntigravityAuthUrl(text: string): string | undefined {
  for (const raw of text.match(/https:\/\/accounts\.google\.com\/[^\s"'<>]+/gi) ?? []) {
    try {
      const parsed = new URL(raw.replace(/[),.;]+$/, ''))
      if (parsed.protocol === 'https:' && parsed.hostname.toLowerCase() === 'accounts.google.com') return parsed.href
    } catch { /* next */ }
  }
  return undefined
}

function authUrlUsesWebCodeCallback(url: string): boolean {
  try {
    const redirectUri = new URL(url).searchParams.get('redirect_uri') ?? ''
    if (!redirectUri) return false
    const host = new URL(redirectUri).hostname
    return host !== 'localhost' && host !== '127.0.0.1' && host !== '[::1]'
  } catch { return false }
}

function spawnBunLoginProcess(options: {
  readonly args: readonly string[]; readonly command: string; readonly cwd: string
  readonly env: Readonly<Record<string, string | undefined>>
}): AcpSpawnedLoginProcess {
  const cleanEnv: Record<string, string> = {}
  for (const [k, v] of Object.entries(options.env)) if (typeof v === 'string') cleanEnv[k] = v
  const proc = Bun.spawn([options.command, ...options.args], { cwd: options.cwd, env: cleanEnv, stdin: 'pipe', stdout: 'pipe', stderr: 'pipe' })
  return {
    pid: proc.pid, stdout: proc.stdout, stderr: proc.stderr, exited: proc.exited,
    writeLine: line => { try { proc.stdin.write(`${line}\n`); void proc.stdin.flush() } catch { /* exited */ } },
    kill: () => { try { proc.kill() } catch { /* already dead */ } },
  }
}

const loginError = (error: string, loginId = ''): AcpLoginFlowSnapshot => ({ ok: false, login_id: loginId, phase: 'error', needs_code: false, error })

function pickPermissionOption(
  options: AcpClientPermissionRequest['options'],
  kinds: readonly string[],
): AcpClientPermissionResponse {
  for (const kind of kinds) {
    const match = options.find(o => o.kind === kind)
    if (match) return { outcome: 'selected', optionId: match.optionId }
  }
  return { outcome: 'cancelled' }
}

function clearAcpInteractions(entry: ActiveAcpSession, reason: string): void {
  entry.activePermissionHandler = undefined
  entry.activeElicitationAbort?.abort(new Error(reason))
  entry.activeElicitationAbort = undefined
  entry.activeElicitationHandler = undefined
  entry.outOfTurnInteractionAbort.abort(new Error(reason))
}

function trimBounded(col: Map<unknown, unknown> | Set<unknown>, maxEntries: number): void {
  while (col.size > maxEntries) {
    const oldest = col.keys().next().value
    if (oldest === undefined) break
    col.delete(oldest)
  }
}

function buildTerminalAuthResult(
  method: { readonly args?: readonly string[]; readonly env?: Readonly<Record<string, string>>; readonly meta?: Readonly<Record<string, unknown>>; readonly name?: string },
  fallbackCommand: string, fallbackArgs: readonly string[], fallbackLabel: string,
): AcpAuthenticateResult {
  const meta = isAcpRecord(method.meta?.['terminal-auth']) ? method.meta['terminal-auth'] : undefined
  const metaCmd = typeof meta?.command === 'string' && meta.command.trim() ? meta.command.trim() : undefined
  const label = (typeof meta?.label === 'string' && meta.label.trim()) || method.name || fallbackLabel
  return { ok: true, mode: 'terminal', command: metaCmd ?? fallbackCommand, args: method.args?.length ? method.args : fallbackArgs, env: method.env ?? {}, label }
}

// ── DaemonAcpBridgeHost ──────────────────────────────────────────────────────

/** Daemon-owned host managing per-session external ACP, Claude Code & Codex bridges. */
export class DaemonAcpBridgeHost {
  private readonly active = new Map<string, ActiveExternalSession>()
  private readonly connectGenerations = new Map<string, number>()
  private readonly lastAuthChallengeBySession = new Map<string, LastAcpAuthChallenge>()
  private readonly loginFlows = new Map<string, ActiveAcpLoginFlow>()
  private readonly bindingListeners = new Set<(sessionId: string, binding: AcpSessionBinding) => void>()
  private readonly sessionEventListeners = new Set<(sessionId: string, event: AcpBridgeStreamEvent) => void>()
  private readonly options: DaemonAcpBridgeHostOptions
  private defaultCreateElicitation: AcpDefaultCreateElicitationHandler | undefined
  private defaultRequestPermission: AcpDefaultRequestPermissionHandler | undefined

  constructor(options: DaemonAcpBridgeHostOptions = {}) {
    this.options = options
    this.defaultCreateElicitation = options.defaultCreateElicitation
    this.defaultRequestPermission = options.defaultRequestPermission
  }

  private bumpConnectGeneration(sessionId: string): number {
    const next = (this.connectGenerations.get(sessionId) ?? 0) + 1
    this.connectGenerations.set(sessionId, next)
    return next
  }

  refreshRuntimeFeatures(sessionId: string): boolean {
    const entry = this.active.get(sessionId)
    if (!entry || (entry.binding.provider !== 'antigravity' && entry.binding.provider !== 'claude-code')) return false
    const changed = applyLiveBindingEvent(entry, { type: 'available_commands', commands: entry.lastRawCommands }, this.options)
    if (changed) this.notifyBindingChange(sessionId, entry.binding)
    return changed
  }

  setDefaultHandlers(handlers: { readonly createElicitation?: AcpDefaultCreateElicitationHandler; readonly requestPermission?: AcpDefaultRequestPermissionHandler }): void {
    this.defaultCreateElicitation = handlers.createElicitation
    this.defaultRequestPermission = handlers.requestPermission
  }

  getAuthMethods(sessionId: string): readonly AcpRuntimeAuthMethod[] {
    const active = this.getBinding(sessionId)
    if (active?.capabilities?.auth_methods?.length) return active.capabilities.auth_methods
    return this.lastAuthChallengeBySession.get(sessionId)?.authMethods ?? []
  }

  getHomeDir(): string { return this.options.homeDir ?? (this.options.env?.HOME?.trim() || homedir()) }

  onBindingChange(listener: (sessionId: string, binding: AcpSessionBinding) => void): () => void {
    this.bindingListeners.add(listener)
    return () => { this.bindingListeners.delete(listener) }
  }

  onSessionEvent(listener: (sessionId: string, event: AcpBridgeStreamEvent) => void): () => void {
    this.sessionEventListeners.add(listener)
    return () => { this.sessionEventListeners.delete(listener) }
  }

  listAgents(sessionId?: string): { readonly active: AcpSessionBinding | null; readonly agents: readonly AcpExternalAgentInfo[] } {
    const agents = this.options.discoverAgents
      ? this.options.discoverAgents(this.options.env ? { env: this.options.env } : undefined)
      : discoverExternalAcpAgents({ ...(this.options.env ? { env: this.options.env } : {}), ...(this.options.homeDir ? { homeDir: this.options.homeDir } : {}) })
    return { agents, active: sessionId ? this.getBinding(sessionId) : null }
  }

  getBinding(sessionId: string): AcpSessionBinding | null {
    const entry = this.active.get(sessionId)
    return entry && entry.binding.connected ? entry.binding : null
  }

  hasActiveBridge(sessionId: string): boolean { return this.getBinding(sessionId) !== null }
  hasActiveTurn(sessionId: string): boolean { return this.active.get(sessionId)?.activeAbort !== undefined }

  activeProcessPids(): ReadonlySet<number> {
    const pids = new Set<number>()
    for (const entry of this.active.values()) {
      const pid = entry.kind === 'acp' ? entry.client.pid : entry.runner.pid
      if (pid !== undefined && pid > 0) pids.add(pid)
    }
    for (const flow of this.loginFlows.values()) if (flow.process.pid !== undefined && flow.process.pid > 0) pids.add(flow.process.pid)
    return pids
  }

  isTurboMode(sessionId: string): boolean {
    const entry = this.active.get(sessionId)
    return Boolean(entry && entry.binding.connected && entry.kind === 'acp' && (entry.hostTurboActive || isAcpTurboMode(entry.binding)))
  }

  async connect(request: AcpConnectRequest): Promise<AcpConnectResult> {
    const sessionId = request.sessionId.trim()
    const agentId = request.agentId.trim() || (request.command?.trim() ? 'custom' : '')
    const cwd = resolve(request.cwd)
    if (!sessionId) return { ok: false, error: 'session_id is required to connect an ACP agent.' }
    if (!agentId) return { ok: false, error: 'agent_id is required.' }
    // Private mode promises that only this machine is reachable. An external
    // runtime (Claude Code, Codex, Antigravity, or a custom command whose
    // destination is unknown) runs its own model calls outside Xerxes, so it is
    // refused before anything starts.
    if (localOnlyActive()) {
      return { ok: false, error: localOnlyRefusal(`the external agent ${agentId}, which sends its work to its own model provider`).message }
    }
    const connectGen = this.bumpConnectGeneration(sessionId)

    if (agentId === 'xerxes') {
      await this.disconnect(sessionId, { keepGeneration: true })
      return { ok: true, binding: { session_id: sessionId, agent_id: 'xerxes', name: 'Xerxes', provider: 'xerxes', transport: 'native', cwd, connected: true } }
    }

    const { agents } = this.listAgents(sessionId)
    const discovered = agents.find(item => item.id === agentId)
    const customCommandRaw = request.command?.trim()
    const sharedReqOpts = {
      ...(request.additionalDirectories?.length ? { additionalDirectories: request.additionalDirectories } : {}),
      ...(request.agent ? { agent: request.agent } : {}),
      ...(request.ideMcpPort !== undefined ? { ideMcpPort: request.ideMcpPort } : {}),
      ...(request.initialModeId ? { initialModeId: request.initialModeId } : {}),
      ...(request.mcpServers?.length ? { mcpServers: request.mcpServers } : {}),
      ...(request.resumeSessionId ? { resumeSessionId: request.resumeSessionId } : {}),
      ...(request.sandbox ? { sandbox: true } : {}),
    }

    if (customCommandRaw) {
      let command = customCommandRaw, args: readonly string[] = request.args ? [...request.args] : []
      if (args.length === 0 && /\s/.test(customCommandRaw)) {
        const split = splitCommandString(customCommandRaw)
        command = split[0] ?? customCommandRaw; args = split.slice(1)
      }
      const resolvedBinary = this.resolveCommandBinary(command)
      if (!resolvedBinary && !this.options.createAcpClient) {
        return { ok: false, error: `ACP command not found or not executable: "${command}".`, install_hint: 'Provide a binary available on PATH or an absolute path to an ACP stdio executable.' }
      }
      const provider: AcpExternalAgentProvider = discovered?.provider
        ?? (agentId === 'antigravity' || agentId === 'claude-code' || agentId === 'codex' ? agentId : 'acp')
      return this.connectStdioAcp({
        connectGen, sessionId, agentId, name: discovered?.name ?? (agentId === 'custom' ? command : agentId),
        provider, cwd, command: resolvedBinary ?? command, args,
        ...(discovered?.env ? { env: discovered.env } : {}), ...(discovered?.installHint ? { installHint: discovered.installHint } : {}),
        ...sharedReqOpts,
      })
    }

    if (!discovered) {
      return { ok: false, error: `Unknown ACP agent "${agentId}".`, install_hint: 'Use "xerxes", "claude-code", "antigravity", "codex", or specify a custom command.' }
    }

    let resolvedDiscovered = discovered
    if (!resolvedDiscovered.available) {
      const envOpt = this.options.env ? { environment: this.options.env } : {}
      // Google Antigravity (`agy`) is strictly opt-in and never auto-installed on connect.
      const autoInstallTask =
        resolvedDiscovered.provider === 'claude-code' && (!this.options.discoverAgents || this.options.ensureClaudeCode)
          ? () => (this.options.ensureClaudeCode ?? ensureClaudeCode)({ ...envOpt, find: () => this.resolveCommandBinary('claude') })
          : resolvedDiscovered.provider === 'codex' && (!this.options.discoverAgents || this.options.ensureCodex)
            ? () => (this.options.ensureCodex ?? ensureCodexCli)({ ...envOpt, find: () => this.resolveCommandBinary('codex') })
            : undefined
      if (autoInstallTask) {
        try {
          await autoInstallTask()
          resolvedDiscovered = this.listAgents(sessionId).agents.find(i => i.id === agentId) ?? resolvedDiscovered
        } catch (error) {
          return {
            ok: false,
            error: error instanceof Error ? error.message : `${resolvedDiscovered.name} is not installed or unavailable on PATH.`,
            ...(resolvedDiscovered.installHint ? { install_hint: resolvedDiscovered.installHint } : {}),
          }
        }
      }
    }

    if (!resolvedDiscovered.available) {
      if (resolvedDiscovered.provider === 'antigravity') {
        return { ok: false, error: `Antigravity CLI (\`agy\`) is not installed. ${AGY_OPT_IN_INSTALL_HINT}`, install_hint: AGY_OPT_IN_INSTALL_HINT }
      }
      return {
        ok: false, error: `${resolvedDiscovered.name} is not installed or unavailable on PATH.`,
        ...(resolvedDiscovered.installHint ? { install_hint: resolvedDiscovered.installHint } : {}),
      }
    }

    if (resolvedDiscovered.transport === 'claude-stream-json' || resolvedDiscovered.transport === 'codex-exec-json') {
      return this.connectLegacyRunner(resolvedDiscovered, request, sessionId, cwd, connectGen)
    }

    const command = resolvedDiscovered.binaryPath ?? resolvedDiscovered.command ?? ''
    if (!command) {
      return { ok: false, error: `${resolvedDiscovered.name} has no configured ACP command.`, ...(resolvedDiscovered.installHint ? { install_hint: resolvedDiscovered.installHint } : {}) }
    }
    return this.connectStdioAcp({
      connectGen, sessionId, agentId: resolvedDiscovered.id, name: resolvedDiscovered.name, provider: resolvedDiscovered.provider,
      cwd, command, args: resolvedDiscovered.args ?? [],
      ...(resolvedDiscovered.env ? { env: resolvedDiscovered.env } : {}), ...(resolvedDiscovered.installHint ? { installHint: resolvedDiscovered.installHint } : {}),
      ...sharedReqOpts,
    })
  }

  private async connectLegacyRunner(
    info: AcpExternalAgentInfo, request: AcpConnectRequest, sessionId: string, cwd: string, connectGen: number,
  ): Promise<AcpConnectResult> {
    const isClaude = info.transport === 'claude-stream-json'
    const binaryPath = info.binaryPath ?? info.command ?? ''
    if (!binaryPath) return { ok: false, error: `${info.name} binary path could not be resolved.`, ...(info.installHint ? { install_hint: info.installHint } : {}) }
    const hasCustomFactory = isClaude ? Boolean(this.options.createClaudeRunner) : Boolean(this.options.createCodexRunner)
    if (!hasCustomFactory && !this.resolveCommandBinary(binaryPath)) {
      return { ok: false, error: `${info.name} binary is no longer executable at "${binaryPath}".`, ...(info.installHint ? { install_hint: info.installHint } : {}) }
    }
    await this.disconnect(sessionId, { keepGeneration: true })
    if (this.connectGenerations.get(sessionId) !== connectGen) return { ok: false, error: 'Connection superseded by a newer request.' }

    const baseCaps = (image: boolean): AcpRuntimeCapabilities => ({
      prompt: { image, audio: false, embedded_context: false },
      session: { load: false, resume: true, fork: false, list: false, close: false, additional_directories: false },
      mcp: { http: false, sse: false }, auth_methods: [],
    })
    const commonBinding = {
      session_id: sessionId, agent_id: info.id, name: info.name, provider: info.provider, cwd,
      ...(request.resumeSessionId ? { external_session_id: request.resumeSessionId } : {}),
      connected: true as const, command: binaryPath, agent_title: info.name,
      ...(info.version ? { agent_version: info.version } : {}),
    }

    if (isClaude) {
      const runnerOpts: ClaudeStreamJsonRunnerOptions = {
        binaryPath, cwd, ...(this.options.env ? { env: this.options.env } : {}),
        ...(request.permissionMode ? { permissionMode: request.permissionMode } : {}),
        ...(request.resumeSessionId ? { resumeSessionId: request.resumeSessionId } : {}),
      }
      const runner = this.options.createClaudeRunner ? this.options.createClaudeRunner(runnerOpts) : new ClaudeStreamJsonRunner(runnerOpts)
      const initialModel = runner.getModel()
      const initialModelName = initialModel ? (DEFAULT_CLAUDE_CODE_MODELS.find(m => m.id === initialModel)?.name ?? initialModel) : undefined
      const features = classifyAcpRuntimeFeatures({
        provider: info.provider, agentName: info.name, cwd, includeFilesystemUnlisted: true,
        ...(this.options.env ? { env: this.options.env } : {}), ...(this.options.homeDir ? { homeDir: this.options.homeDir } : {}),
      })
      const binding: AcpSessionBinding = {
        ...commonBinding, transport: 'claude-stream-json', capabilities: baseCaps(false), models: DEFAULT_CLAUDE_CODE_MODELS,
        ...(initialModel ? { current_model: initialModel } : {}), ...(initialModelName ? { current_model_name: initialModelName } : {}),
        ...(features.available_commands.length ? { available_commands: features.available_commands } : {}),
        ...(features.discovered_skills.length ? { discovered_skills: features.discovered_skills } : {}),
      }
      this.active.set(sessionId, { kind: 'claude-stream-json', lastRawCommands: [], runner, binding, activeAbort: undefined })
      return { ok: true, binding }
    }

    const cfg = readCodexConfigDefaults({ ...(this.options.env ? { env: this.options.env } : {}), ...(this.options.homeDir ? { homeDir: this.options.homeDir } : {}) })
    const initialModel = cfg.model || DEFAULT_CODEX_MODELS[0]?.id || 'gpt-5.4', initialThought = cfg.thoughtLevel || 'high'
    const runnerOpts: CodexExecJsonRunnerOptions = {
      binaryPath, cwd, model: initialModel, thoughtLevel: initialThought,
      ...(this.options.env ? { env: this.options.env } : {}),
      ...(request.initialModeId ? { mode: request.initialModeId } : {}),
      ...(request.permissionMode ? { permissionMode: request.permissionMode } : {}),
      ...(request.resumeSessionId ? { resumeSessionId: request.resumeSessionId } : {}),
    }
    const runner = this.options.createCodexRunner ? this.options.createCodexRunner(runnerOpts) : new CodexExecJsonRunner(runnerOpts)
    const models: readonly AcpExternalModelOption[] = DEFAULT_CODEX_MODELS.some(m => m.id === initialModel) ? DEFAULT_CODEX_MODELS : [{ id: initialModel, name: initialModel }, ...DEFAULT_CODEX_MODELS]
    const currentMode = runner.getMode()
    const binding: AcpSessionBinding = {
      ...commonBinding, transport: 'codex-exec-json', capabilities: baseCaps(true),
      models, current_model: initialModel, current_model_name: models.find(m => m.id === initialModel)?.name ?? initialModel,
      modes: DEFAULT_CODEX_MODES, current_mode: currentMode, current_mode_name: DEFAULT_CODEX_MODES.find(m => m.id === currentMode)?.name ?? currentMode,
      thought_level: initialThought, thought_levels: DEFAULT_CODEX_THOUGHT_LEVELS, thought_level_config_id: 'thought_level',
      config_options: [{
        id: 'thought_level', name: 'Reasoning Effort', category: 'thought_level', type: 'select', current_value: initialThought,
        options: DEFAULT_CODEX_THOUGHT_LEVELS.map(l => ({ value: l.id, name: l.name, ...(l.description ? { description: l.description } : {}) })),
      }],
    }
    this.active.set(sessionId, { kind: 'codex-exec-json', lastRawCommands: [], runner, binding, activeAbort: undefined })
    return { ok: true, binding }
  }

  async disconnect(sessionId: string, options?: { readonly keepGeneration?: boolean }): Promise<boolean> {
    if (!options?.keepGeneration) this.bumpConnectGeneration(sessionId)
    this.lastAuthChallengeBySession.delete(sessionId)
    const existing = this.active.get(sessionId)
    if (!existing) return false
    this.active.delete(sessionId)
    existing.activeAbort?.abort(new Error('External ACP agent disconnected'))
    existing.activeAbort = undefined
    if (existing.kind === 'acp') {
      clearAcpInteractions(existing, 'External ACP agent disconnected')
      // Yield a tick so aborted permission/elicitation handlers flush cancel replies before stdin closes.
      await new Promise<void>(r => setTimeout(r, 0))
      if (existing.sessionCapabilities.close && !existing.client.isDisposed && !existing.client.hasExited) {
        await existing.client.closeSession(existing.externalSessionId, SESSION_CLOSE_TIMEOUT_MS).catch(() => undefined)
      }
      await existing.client.dispose().catch(() => undefined)
    } else {
      await existing.runner.dispose().catch(() => undefined)
    }
    return true
  }

  async cancel(sessionId: string): Promise<boolean> {
    const existing = this.active.get(sessionId)
    if (!existing) return false
    let cancelled = false
    if (existing.activeAbort && !existing.activeAbort.signal.aborted) {
      existing.activeAbort.abort(new Error('External ACP turn cancelled'))
      cancelled = true
    }
    if (existing.kind === 'acp') {
      existing.cancelSuppressUntil = Date.now() + 5_000
      if (!existing.outOfTurnInteractionAbort.signal.aborted) existing.outOfTurnInteractionAbort.abort(new Error('External ACP interaction cancelled'))
      existing.outOfTurnInteractionAbort = new AbortController()
      await existing.client.cancel(existing.externalSessionId).catch(() => undefined)
      return true
    }
    return existing.runner.cancel() || cancelled
  }

  cancelAll(): number {
    let cancelled = 0
    for (const [sessionId, existing] of this.active) {
      if (!existing.activeAbort || existing.activeAbort.signal.aborted) continue
      cancelled += 1
      void this.cancel(sessionId).catch(() => undefined)
    }
    return cancelled
  }

  private applyRpcState(
    existing: ActiveAcpSession,
    rpcResult: Readonly<Record<string, unknown>> & { readonly configOptions?: unknown; readonly config_options?: unknown; readonly models?: unknown; readonly modes?: unknown },
    opts: { readonly baseBinding?: AcpSessionBinding; readonly fallbackPatch?: Partial<ExtractedAcpModelAndModeState>; readonly includeProvider?: boolean; readonly singleConfig?: { readonly id: string; readonly value: string | boolean } } = {},
  ): AcpSessionBinding {
    const extracted = extractAcpSessionModelAndModeState({
      ...(opts.includeProvider ? { provider: existing.binding.provider } : {}),
      configOptions: rpcResult.configOptions ?? rpcResult.config_options,
      models: rpcResult.models, modes: rpcResult.modes, raw: rpcResult,
    })
    if (extracted.modes?.length) existing.nativeModes = extracted.modes
    const base = opts.baseBinding ?? existing.binding
    const merged = opts.singleConfig && !extracted.config_options?.length
      ? applySingleConfigOptionPatch(base, opts.singleConfig.id, opts.singleConfig.value, extracted)
      : mergeBindingModelAndModeState(base, opts.fallbackPatch ? { ...extracted, ...opts.fallbackPatch } : extracted)
    existing.binding = projectAcpBindingWithHostTurbo(existing, merged)
    return existing.binding
  }

  async setModel(sessionId: string, modelId: string): Promise<AcpBindingMutationResult> {
    const sid = sessionId.trim(), targetModelId = modelId.trim()
    if (!sid) return { ok: false, error: 'session_id is required to set an ACP model.' }
    if (!targetModelId) return { ok: false, error: 'model_id is required.' }
    const existing = this.active.get(sid)
    if (!existing || !existing.binding.connected) return { ok: false, error: `No external ACP agent is connected for session "${sid}".` }
    if (existing.binding.current_model_unavailable && targetModelId === existing.binding.current_model) {
      return { ok: false, error: `Codex does not list ${targetModelId} for this session. Choose another model.` }
    }
    if (existing.kind === 'claude-stream-json' || existing.kind === 'codex-exec-json') {
      existing.runner.setModel(targetModelId)
      const baseModels = existing.binding.models ?? (existing.kind === 'claude-stream-json' ? DEFAULT_CLAUDE_CODE_MODELS : DEFAULT_CODEX_MODELS)
      const models = existing.kind === 'codex-exec-json' && !baseModels.some(i => i.id === targetModelId)
        ? [{ id: targetModelId, name: targetModelId }, ...baseModels] : baseModels
      existing.binding = { ...existing.binding, models, current_model: targetModelId, current_model_name: models.find(i => i.id === targetModelId)?.name ?? targetModelId }
      return { ok: true, binding: existing.binding }
    }
    try {
      const rpcResult = await existing.client.setModel({
        sessionId: existing.externalSessionId, modelId: targetModelId,
        ...(existing.binding.model_config_id ? { configId: existing.binding.model_config_id } : {}),
      })
      const extracted = extractAcpSessionModelAndModeState({ configOptions: rpcResult.configOptions ?? rpcResult.config_options, models: rpcResult.models, modes: rpcResult.modes, raw: rpcResult })
      if (extracted.modes?.length) existing.nativeModes = extracted.modes
      existing.binding = projectAcpBindingWithHostTurbo(existing, mergeBindingModelAndModeState(existing.binding, { ...extracted, current_model: extracted.current_model ?? targetModelId }))
      return { ok: true, binding: existing.binding }
    } catch (error) {
      return { ok: false, error: `Failed to switch ${existing.binding.name} model to "${targetModelId}": ${errorMessage(error)}` }
    }
  }

  async setMode(sessionId: string, modeId: string, explicitConfigId?: string): Promise<AcpBindingMutationResult> {
    const sid = sessionId.trim()
    let targetModeId = modeId.trim()
    if (!sid) return { ok: false, error: 'session_id is required to set an ACP mode.' }
    if (!targetModeId) return { ok: false, error: 'mode_id is required.' }
    const existing = this.active.get(sid)
    if (!existing || !existing.binding.connected) return { ok: false, error: `No external ACP agent is connected for session "${sid}".` }
    if (existing.kind === 'codex-exec-json') {
      existing.runner.setMode(targetModeId)
      const resolvedMode = existing.runner.getMode()
      existing.binding = { ...existing.binding, modes: DEFAULT_CODEX_MODES, current_mode: resolvedMode, current_mode_name: DEFAULT_CODEX_MODES.find(i => i.id === resolvedMode)?.name ?? resolvedMode }
      return { ok: true, binding: existing.binding }
    }
    if (existing.kind !== 'acp') return { ok: false, error: `${existing.binding.name} (${existing.binding.transport}) does not support ACP mode switching.` }

    if (existing.binding.provider === 'codex' && !existing.nativeModes.some(m => m.id === targetModeId)) {
      const native = existing.nativeModes.find(m => m.id === CODEX_MODE_ALIASES[targetModeId])
      if (!native) return { ok: false, error: `Codex does not offer mode "${targetModeId}".` }
      targetModeId = native.id
    }
    const modeConfigId = explicitConfigId?.trim() || resolveModeConfigId(existing.binding)
    const isSyntheticTurbo = targetModeId.toLowerCase() === ACP_TURBO_MODE_ID && !existing.nativeModes.some(i => i.id.trim().toLowerCase() === ACP_TURBO_MODE_ID)

    if (isSyntheticTurbo) {
      const underlying = pickNativeUnderlyingModeForTurbo(existing.nativeModes)
      const prevActive = existing.hostTurboActive, prevUnderlying = existing.hostTurboUnderlyingMode
      existing.hostTurboActive = true; existing.hostTurboUnderlyingMode = underlying
      try {
        if (underlying) {
          const rpcResult = await existing.client.setMode({ sessionId: existing.externalSessionId, modeId: underlying, ...(modeConfigId ? { configId: modeConfigId } : {}) })
          const extracted = extractAcpSessionModelAndModeState({ configOptions: rpcResult.configOptions ?? rpcResult.config_options, models: rpcResult.models, modes: rpcResult.modes, raw: rpcResult })
          if (extracted.modes?.length) existing.nativeModes = extracted.modes
          existing.binding = projectAcpBindingWithHostTurbo(existing, mergeBindingModelAndModeState(existing.binding, { ...extracted, ...(modeConfigId ? { mode_config_id: extracted.mode_config_id ?? modeConfigId } : {}) }))
        } else {
          existing.binding = projectAcpBindingWithHostTurbo(existing, existing.binding)
        }
        return { ok: true, binding: existing.binding }
      } catch (error) {
        existing.hostTurboActive = prevActive; existing.hostTurboUnderlyingMode = prevUnderlying
        return { ok: false, error: `Failed to switch ${existing.binding.name} mode to "${ACP_TURBO_MODE_ID}": ${errorMessage(error)}` }
      }
    }

    try {
      const rpcResult = await existing.client.setMode({ sessionId: existing.externalSessionId, modeId: targetModeId, ...(modeConfigId ? { configId: modeConfigId } : {}) })
      existing.hostTurboActive = false; existing.hostTurboUnderlyingMode = undefined
      const extracted = extractAcpSessionModelAndModeState({ configOptions: rpcResult.configOptions ?? rpcResult.config_options, models: rpcResult.models, modes: rpcResult.modes, raw: rpcResult })
      if (extracted.modes?.length) existing.nativeModes = extracted.modes
      existing.binding = projectAcpBindingWithHostTurbo(existing, mergeBindingModelAndModeState(existing.binding, {
        ...extracted, ...(modeConfigId ? { mode_config_id: extracted.mode_config_id ?? modeConfigId } : {}), current_mode: extracted.current_mode ?? targetModeId,
      }))
      return { ok: true, binding: existing.binding }
    } catch (error) {
      return { ok: false, error: `Failed to switch ${existing.binding.name} mode to "${targetModeId}": ${errorMessage(error)}` }
    }
  }

  async setConfigOption(sessionId: string, configId: string, value: string | boolean, explicitType?: string): Promise<AcpBindingMutationResult> {
    const sid = sessionId.trim()
    let targetConfigId = configId.trim()
    if (!sid) return { ok: false, error: 'session_id is required to set an ACP config option.' }
    if (!targetConfigId) return { ok: false, error: 'config_id is required.' }
    const existing = this.active.get(sid)
    if (!existing || !existing.binding.connected) return { ok: false, error: `No external ACP agent is connected for session "${sid}".` }

    if (existing.binding.provider === 'codex' && existing.binding.thought_level_config_id && THOUGHT_LEVEL_ALIASES.has(targetConfigId.toLowerCase())) {
      targetConfigId = existing.binding.thought_level_config_id
    }
    const existingOpt = existing.binding.config_options?.find(i => i.id.toLowerCase() === targetConfigId.toLowerCase())
    const isBoolean = typeof value === 'boolean' || explicitType?.trim().toLowerCase() === 'boolean' || existingOpt?.type === 'boolean'
    let normalizedValue: string | boolean
    if (isBoolean) {
      if (typeof value === 'boolean') normalizedValue = value
      else {
        const lower = value.trim().toLowerCase()
        if (lower === 'true' || lower === '1' || lower === 'on') normalizedValue = true
        else if (lower === 'false' || lower === '0' || lower === 'off') normalizedValue = false
        else return { ok: false, error: `Boolean config option "${targetConfigId}" requires true or false.` }
      }
    } else {
      const trimmed = String(value).trim()
      if (!trimmed) return { ok: false, error: 'value is required.' }
      normalizedValue = trimmed
    }

    if (existing.kind === 'claude-stream-json' || existing.kind === 'codex-exec-json') {
      const lowerCfg = targetConfigId.toLowerCase()
      if (lowerCfg === 'model' && typeof normalizedValue === 'string') return this.setModel(sid, normalizedValue)
      if (existing.kind === 'codex-exec-json') {
        if (lowerCfg === 'mode' && typeof normalizedValue === 'string') return this.setMode(sid, normalizedValue)
        if (THOUGHT_LEVEL_ALIASES.has(lowerCfg) && typeof normalizedValue === 'string') {
          existing.runner.setThoughtLevel(normalizedValue)
          const level = existing.runner.getThoughtLevel() ?? normalizedValue
          existing.binding = {
            ...existing.binding, thought_level: level, thought_levels: DEFAULT_CODEX_THOUGHT_LEVELS, thought_level_config_id: 'thought_level',
            config_options: (existing.binding.config_options ?? []).map(o => (o.id === 'thought_level' ? { ...o, current_value: level } : o)),
          }
          return { ok: true, binding: existing.binding }
        }
      }
      return { ok: false, error: `${existing.binding.name} (${existing.binding.transport}) does not support ACP config option "${targetConfigId}".` }
    }

    if (typeof normalizedValue === 'string' && isModeConfigOptionId(existing.binding, targetConfigId)) {
      return this.setMode(sid, normalizedValue, targetConfigId)
    }
    try {
      const rpcResult = await existing.client.setConfigOption({
        sessionId: existing.externalSessionId, configId: targetConfigId,
        ...(isBoolean ? { type: 'boolean' as const } : {}), value: normalizedValue,
      })
      this.applyRpcState(existing, rpcResult, { singleConfig: { id: targetConfigId, value: normalizedValue } })
      return { ok: true, binding: existing.binding }
    } catch (error) {
      return { ok: false, error: `Failed to set ${existing.binding.name} option "${targetConfigId}" to "${String(normalizedValue)}": ${errorMessage(error)}` }
    }
  }

  private async buildRuntimeEnv(
    provider: AcpExternalAgentProvider,
    extraEnv?: Readonly<Record<string, string>>,
  ): Promise<Readonly<Record<string, string | undefined>> | undefined> {
    if (provider === 'antigravity') {
      const transferred = await loadAgyRuntimeEnv(this.options.homeDir ?? homedir())
      return buildAgySubprocessEnv(this.options.env ? { ...transferred, ...this.options.env } : { ...process.env, ...transferred })
    }
    return extraEnv ? { ...(this.options.env ?? process.env), ...extraEnv } : this.options.env
  }

  async authenticate(request: AcpAuthenticateRequest): Promise<AcpAuthenticateResult> {
    const sid = request.sessionId.trim(), methodId = request.methodId.trim()
    if (!methodId) return { ok: false, error: 'method_id is required.' }
    const existing = sid ? this.active.get(sid) : undefined
    const activeAcp = existing?.kind === 'acp' && existing.binding.connected ? existing : undefined
    const cached = sid ? this.lastAuthChallengeBySession.get(sid) : undefined
    const matchedMethod = (activeAcp?.binding.capabilities?.auth_methods ?? cached?.authMethods ?? []).find(i => i.id === methodId)

    const resolveTarget = (): { readonly args: readonly string[]; readonly codexPath?: string; readonly command: string; readonly cwd: string; readonly provider: AcpExternalAgentProvider } | undefined => {
      if (activeAcp) {
        const d = this.listAgents(sid).agents.find(a => a.id === activeAcp.binding.agent_id)
        const parts = splitCommandString(activeAcp.binding.command ?? '')
        const command = d?.binaryPath ?? d?.command ?? parts[0] ?? ''
        if (command) {
          return { command, args: d?.args ?? parts.slice(1), cwd: activeAcp.binding.cwd, provider: activeAcp.binding.provider, ...(d?.env?.CODEX_PATH ? { codexPath: d.env.CODEX_PATH } : {}) }
        }
      }
      if (cached && (!request.agentId || request.agentId === cached.agentId)) {
        return { command: cached.command, args: cached.args, ...(cached.codexPath ? { codexPath: cached.codexPath } : {}), cwd: cached.cwd, provider: cached.provider }
      }
      if (request.agentId) {
        const d = this.listAgents(sid).agents.find(a => a.id === request.agentId)
        if (d?.available && (d.binaryPath ?? d.command)) {
          return { command: d.binaryPath ?? d.command!, args: d.args ?? [], ...(d.env?.CODEX_PATH ? { codexPath: d.env.CODEX_PATH } : {}), cwd: resolve(request.cwd ?? process.cwd()), provider: d.provider }
        }
      }
      return undefined
    }

    if (matchedMethod && (matchedMethod.type === 'terminal' || isAcpRecord(matchedMethod.meta?.['terminal-auth']))) {
      const target = resolveTarget()
      return buildTerminalAuthResult(
        matchedMethod,
        target?.command ?? (target?.provider === 'antigravity' ? 'agy' : ''),
        target?.provider === 'antigravity' ? ['acp', '--login'] : [...(target?.args ?? [])],
        matchedMethod.name,
      )
    }
    if (activeAcp) {
      try { await activeAcp.client.authenticate(methodId); return { ok: true, mode: 'agent' } }
      catch (error) { return { ok: false, error: `ACP authentication failed: ${errorMessage(error)}` } }
    }

    const target = resolveTarget()
    if (!target) return { ok: false, error: 'No connected ACP agent or pending auth challenge found for this session.' }
    const mergedEnv = await this.buildRuntimeEnv(target.provider, target.provider === 'codex' && target.codexPath ? { CODEX_PATH: target.codexPath } : undefined)
    const clientOpts: AcpStdioClientOptions = { command: target.command, args: target.args, cwd: target.cwd, ...(mergedEnv ? { env: mergedEnv } : {}) }
    const ephemeral = this.options.createAcpClient ? this.options.createAcpClient(clientOpts) : new AcpStdioClient(clientOpts)
    try {
      const initResult = await ephemeral.initialize(acpInitializeOptions(target.provider))
      const m = initResult.authMethods.find(i => i.id === methodId)
      if (m && (m.type === 'terminal' || isAcpRecord(m.meta?.['terminal-auth']))) {
        return buildTerminalAuthResult(m, target.command, [], methodId)
      }
      await ephemeral.authenticate(methodId)
      return { ok: true, mode: 'agent' }
    } catch (error) {
      return { ok: false, error: `ACP authentication failed: ${errorMessage(error)}` }
    } finally {
      await ephemeral.dispose().catch(() => undefined)
    }
  }

  /** Launch native `agy acp --login` on-host (strictly opt-in; never auto-installs or copies OAuth tokens). */
  async startAgyLogin(options: { readonly cwd?: string; readonly agentId?: string } = {}): Promise<AcpLoginFlowSnapshot> {
    const cwd = resolve(options.cwd?.trim() || process.cwd())
    const agyAgent = this.listAgents().agents.find(i => i.id === (options.agentId?.trim() || 'antigravity'))
    const command = agyAgent?.agyCliPath ?? agyAgent?.binaryPath ?? agyAgent?.command ?? this.resolveCommandBinary('agy') ?? ''
    if (!command || (!this.options.spawnLoginProcess && !this.resolveCommandBinary(command))) {
      return loginError(
        `Antigravity CLI (\`agy\`) is not installed. Install it explicitly with \`xerxes install --agy\` or from Desktop Settings → Providers. `
        + `Installing Google Antigravity is subject to the Google Antigravity Terms of Service (${AGY_TERMS_URL}).`,
      )
    }
    for (const existingId of [...this.loginFlows.keys()]) this.cancelAgyLogin(existingId)

    const rawEnv: Record<string, string | undefined> = { ...(await this.buildRuntimeEnv('antigravity')) }
    if (process.platform !== 'darwin' || rawEnv.SSH_CONNECTION || rawEnv.SSH_TTY || rawEnv.SSH_CLIENT) {
      rawEnv.DISPLAY = undefined; rawEnv.WAYLAND_DISPLAY = undefined; rawEnv.BROWSER = undefined
    }
    const baseArgs = agyAgent?.args?.length ? [...agyAgent.args] : ['acp']
    const args = baseArgs.includes('--login') ? baseArgs : [...baseArgs, '--login']
    let child: AcpSpawnedLoginProcess
    try { child = (this.options.spawnLoginProcess ?? spawnBunLoginProcess)({ command, args, cwd, env: rawEnv }) }
    catch (error) { return loginError(`Could not start Antigravity sign-in: ${errorMessage(error)}`) }

    const id = randomUUID()
    const flow: ActiveAcpLoginFlow = {
      id, process: child, phase: 'starting', authorizationUrl: undefined, needsCode: false, codeSubmitted: false,
      outputTail: '', error: undefined, readyWaiters: new Set(),
      timeout: setTimeout(() => {
        if (flow.phase === 'done' || flow.phase === 'error' || flow.phase === 'cancelled') return
        flow.phase = 'error'; flow.error = 'Antigravity sign-in timed out after 5 minutes. Start sign-in again.'
        flow.process.kill(); this.notifyLoginFlowWaiters(flow)
      }, AGY_LOGIN_TTL_MS),
    }
    flow.timeout.unref?.()
    this.loginFlows.set(id, flow)

    const consume = async (stream: ReadableStream<Uint8Array>): Promise<void> => {
      const reader = stream.getReader(), decoder = new TextDecoder()
      try {
        while (true) {
          const { value, done } = await reader.read()
          if (done) break
          if (!value?.byteLength) continue
          flow.outputTail = `${flow.outputTail}${decoder.decode(value, { stream: true })}`.slice(-MAX_AGY_LOGIN_LOG_CHARS)
          if (!flow.authorizationUrl) {
            const url = extractAntigravityAuthUrl(flow.outputTail)
            if (url) { flow.authorizationUrl = url; if (authUrlUsesWebCodeCallback(url)) flow.needsCode = true }
          }
          if (/paste the authorization code|press enter/i.test(flow.outputTail)) flow.needsCode = true
          if (flow.authorizationUrl && (flow.phase === 'starting' || flow.phase === 'waiting_browser')) {
            flow.phase = flow.needsCode ? 'awaiting_code' : 'waiting_browser'
            this.notifyLoginFlowWaiters(flow)
          }
        }
      } catch { /* stream closed */ } finally { try { reader.releaseLock() } catch { /* ignore */ } }
    }
    void consume(child.stdout)
    void consume(child.stderr)
    void child.exited.then(
      code => {
        clearTimeout(flow.timeout)
        if (flow.phase !== 'cancelled') {
          if (code === 0) { flow.phase = 'done'; flow.error = undefined }
          else if (flow.phase !== 'error') {
            const detail = flow.outputTail.split(/\r?\n/).map(l => l.trim()).filter(l => l && !l.startsWith('https://accounts.google.com/')).at(-1)
            flow.phase = 'error'
            flow.error = detail ? `Antigravity sign-in failed: ${detail.slice(0, 240)}` : `Antigravity sign-in exited with code ${code ?? 'unknown'}. Start sign-in again.`
          }
        }
        this.notifyLoginFlowWaiters(flow)
      },
      error => {
        clearTimeout(flow.timeout)
        if (flow.phase !== 'cancelled') { flow.phase = 'error'; flow.error = `Antigravity sign-in failed: ${errorMessage(error)}` }
        this.notifyLoginFlowWaiters(flow)
      },
    )

    await this.waitForLoginFlowProgress(flow, () => Boolean(flow.authorizationUrl) || flow.phase === 'done' || flow.phase === 'error' || flow.phase === 'cancelled', AGY_LOGIN_START_WAIT_MS)
    return this.snapshotLoginFlow(flow)
  }

  getAgyLoginStatus(loginId: string): AcpLoginFlowSnapshot {
    const id = loginId.trim(), flow = id ? this.loginFlows.get(id) : undefined
    return flow ? this.snapshotLoginFlow(flow) : loginError('Antigravity sign-in session expired. Start sign-in again.', id)
  }

  async submitAgyLoginCode(loginId: string, rawCode: string): Promise<AcpLoginFlowSnapshot> {
    const id = loginId.trim(), flow = id ? this.loginFlows.get(id) : undefined
    if (!flow) return loginError('Antigravity sign-in session expired. Start sign-in again.', id)
    if (flow.phase === 'done' || flow.phase === 'error' || flow.phase === 'cancelled') return this.snapshotLoginFlow(flow)
    const code = rawCode.trim()
    if (!code) return { ...this.snapshotLoginFlow(flow), ok: false, error: 'Paste the authorization code or callback URL from Google.' }
    if (code.length > MAX_AGY_LOGIN_CODE_LENGTH || /[\0\r\n]/.test(code)) return { ...this.snapshotLoginFlow(flow), ok: false, error: 'Invalid authorization code format.' }
    if (flow.codeSubmitted) return this.snapshotLoginFlow(flow)
    flow.codeSubmitted = true; flow.phase = 'verifying'; flow.error = undefined
    flow.process.writeLine(code)
    await this.waitForLoginFlowProgress(flow, () => flow.phase === 'done' || flow.phase === 'error' || flow.phase === 'cancelled', AGY_LOGIN_SUBMIT_WAIT_MS)
    return this.snapshotLoginFlow(flow)
  }

  cancelAgyLogin(loginId: string): AcpLoginFlowSnapshot {
    const id = loginId.trim(), flow = id ? this.loginFlows.get(id) : undefined
    if (!flow) return { ok: true, login_id: id, phase: 'cancelled', needs_code: false }
    clearTimeout(flow.timeout)
    if (flow.phase !== 'done') { flow.phase = 'cancelled'; flow.process.kill() }
    this.notifyLoginFlowWaiters(flow)
    this.loginFlows.delete(id)
    return this.snapshotLoginFlow(flow)
  }

  private snapshotLoginFlow(flow: ActiveAcpLoginFlow): AcpLoginFlowSnapshot {
    return {
      ok: flow.phase !== 'error', login_id: flow.id, phase: flow.phase, needs_code: flow.needsCode,
      ...(flow.authorizationUrl ? { authorization_url: flow.authorizationUrl } : {}),
      ...(flow.error ? { error: flow.error } : {}),
    }
  }

  private notifyLoginFlowWaiters(flow: ActiveAcpLoginFlow): void { for (const wake of [...flow.readyWaiters]) wake() }

  private waitForLoginFlowProgress(flow: ActiveAcpLoginFlow, predicate: () => boolean, timeoutMs: number): Promise<void> {
    if (predicate()) return Promise.resolve()
    return new Promise<void>(resolveWait => {
      const done = () => { clearTimeout(timer); flow.readyWaiters.delete(onUpdate); resolveWait() }
      const onUpdate = () => { if (predicate()) done() }
      const timer = setTimeout(done, timeoutMs)
      timer.unref?.()
      flow.readyWaiters.add(onUpdate)
    })
  }

  async listExternalSessions(sessionId: string, params: { readonly cursor?: string; readonly cwd?: string } = {}): Promise<AcpListSessionsHostResult> {
    const sid = sessionId.trim(), existing = this.active.get(sid)
    if (!existing || !existing.binding.connected) return { ok: false, error: `No external ACP agent is connected for session "${sid}".` }
    if (existing.kind !== 'acp') return { ok: false, error: `${existing.binding.name} (${existing.binding.transport}) does not support ACP session/list.` }
    try {
      const res = await existing.client.listSessions({ cwd: params.cwd ? resolve(params.cwd) : existing.binding.cwd, ...(params.cursor ? { cursor: params.cursor } : {}) })
      return {
        ok: true,
        sessions: res.sessions.map(i => ({
          session_id: i.sessionId, ...(i.cwd ? { cwd: i.cwd } : {}), ...(i.title ? { title: i.title } : {}),
          ...(i.updatedAt ? { updated_at: i.updatedAt } : {}), ...(i.meta ? { meta: i.meta } : {}),
        })),
        ...(res.nextCursor ? { next_cursor: res.nextCursor } : {}),
      }
    } catch (error) { return { ok: false, error: `Failed to list ${existing.binding.name} sessions: ${errorMessage(error)}` } }
  }

  async forkSession(sessionId: string, params: { readonly cwd?: string } = {}): Promise<AcpBindingMutationResult> {
    const sid = sessionId.trim(), existing = this.active.get(sid)
    if (!existing || !existing.binding.connected) return { ok: false, error: `No external ACP agent is connected for session "${sid}".` }
    if (existing.kind !== 'acp') return { ok: false, error: `${existing.binding.name} (${existing.binding.transport}) does not support ACP session/fork.` }
    if (existing.activeAbort) return { ok: false, error: 'Cannot fork an external ACP session while a turn is active.' }
    const cwd = params.cwd ? resolve(params.cwd) : existing.binding.cwd
    try {
      const forked = await existing.client.forkSession({
        sessionId: existing.externalSessionId, cwd, mcpServers: existing.mcpServers,
        ...(existing.sessionCapabilities.additionalDirectories && existing.additionalDirectories.length > 0 ? { additionalDirectories: existing.additionalDirectories } : {}),
      })
      existing.externalSessionId = forked.sessionId
      this.applyRpcState(
        existing,
        { ...forked.raw, configOptions: forked.configOptions ?? forked.raw.configOptions ?? forked.raw.config_options, models: forked.models, modes: forked.modes },
        { baseBinding: { ...existing.binding, cwd, external_session_id: forked.sessionId }, includeProvider: true },
      )
      return { ok: true, binding: existing.binding }
    } catch (error) { return { ok: false, error: `Failed to fork ${existing.binding.name} session: ${errorMessage(error)}` } }
  }

  supportsLiveSteer(sessionId: string): boolean {
    const existing = this.active.get(sessionId)
    if (!existing || !existing.binding.connected || existing.kind !== 'acp' || !existing.activeAbort) return false
    if (existing.binding.provider === 'antigravity') return isAtLeastSemver(existing.binding.agent_version, 1, 5, 0)
    const meta = existing.binding.capabilities?.meta
    return meta?.steering === true || meta?.midTurnSteering === true
  }

  async steerPrompt(request: AcpSteerPromptRequest): Promise<AcpSteerPromptResult> {
    const existing = this.active.get(request.sessionId)
    if (!existing || !existing.binding.connected || existing.kind !== 'acp' || !existing.activeAbort) {
      return { ok: false, rejectedConcurrent: true, error: 'No active ACP turn available for live steering.' }
    }
    if (existing.binding.provider === 'antigravity' && !antigravitySteersWithPrompt(existing.binding.agent_version)) {
      return { ok: false, rejectedConcurrent: true, error: `Antigravity ${existing.binding.agent_version ?? ''} queues follow-ups instead of mid-turn prompt steering.` }
    }
    const promptBlocks = buildAcpPromptContentBlocks({
      agentName: existing.binding.name, capabilities: existing.promptCapabilities, provider: existing.binding.provider, text: request.text,
      ...(request.audio?.length ? { audio: request.audio } : {}), ...(request.images?.length ? { images: request.images } : {}), ...(request.resources?.length ? { resources: request.resources } : {}),
    })
    const combinedSignal = request.signal ? AbortSignal.any([request.signal, existing.activeAbort.signal]) : existing.activeAbort.signal
    let releaseAcceptGate!: () => void
    const acceptGate = new Promise<void>(r => { releaseAcceptGate = r })
    let accepted = false

    const steerRpc = existing.client.prompt({ sessionId: existing.externalSessionId, text: request.text, content: promptBlocks, signal: combinedSignal })
    const tracked = (async () => {
      try {
        const res = await steerRpc
        await acceptGate
        if (accepted) {
          const prev = existing.activeTurnLastResult
          if (res.stopReason !== 'cancelled' || !prev || prev.stopReason === 'cancelled') {
            existing.activeTurnLastResult = { stopReason: res.stopReason, ...(res.usage ? { usage: res.usage } : {}) }
          }
          if (res.usage) existing.activeTurnUsage?.(res.usage)
        }
      } catch (error) {
        await acceptGate
        if (!accepted || combinedSignal.aborted) return
        if (request.onFallbackQueue && (isConcurrentPromptRejection(error) || existing.liveSteerTasks.size > 1)) await request.onFallbackQueue()
        else existing.activeTurnError?.(errorMessage(error))
      }
    })()
    existing.liveSteerTasks.add(tracked)
    void tracked.finally(() => { existing.liveSteerTasks.delete(tracked) })

    let probeTimer: ReturnType<typeof setTimeout> | undefined
    type ProbeOutcome = { readonly kind: 'settled'; readonly stopReason: string } | { readonly kind: 'error'; readonly error: unknown } | { readonly kind: 'accepted_inflight' }
    const probeResult = await Promise.race<ProbeOutcome>([
      steerRpc.then(res => ({ kind: 'settled', stopReason: res.stopReason }), error => ({ kind: 'error', error })),
      new Promise<ProbeOutcome>(r => { probeTimer = setTimeout(() => r({ kind: 'accepted_inflight' }), Math.max(0, request.acceptProbeMs ?? 120)); probeTimer.unref?.() }),
    ])
    if (probeTimer !== undefined) clearTimeout(probeTimer)

    if (probeResult.kind === 'error') {
      accepted = false; releaseAcceptGate()
      return { ok: false, rejectedConcurrent: isConcurrentPromptRejection(probeResult.error), error: errorMessage(probeResult.error) }
    }
    accepted = true; request.onAccepted?.(); releaseAcceptGate()
    return probeResult.kind === 'settled' ? { ok: true, settled: true, stopReason: probeResult.stopReason } : { ok: true, settled: false }
  }

  async runSideQuestion(request: AcpSideQuestionRequest): Promise<AcpSideQuestionResult> {
    const existing = this.active.get(request.sessionId)
    if (!existing || !existing.binding.connected) {
      return { ok: false, answer: '', model: request.model?.trim() || 'default', error: `No external ACP agent is connected for session "${request.sessionId}".` }
    }
    const desiredModel = request.model?.trim() || existing.binding.current_model?.trim() || ''
    const effectiveModel = desiredModel || existing.binding.name
    if (existing.kind !== 'acp') {
      return { ok: false, answer: '', model: effectiveModel, error: `${existing.binding.name} (${existing.binding.transport}) does not support concurrent ACP side sessions.` }
    }

    let sideSessionId = '', answer = '', lastError: string | undefined
    const toolNames = new Map<string, string>(), toolMeta = new Map<string, AcpToolMetaSnapshot>()
    const settledIds = new Set<string>(), targets = new Map<string, { readonly name: string; readonly target: string }>()
    try {
      let usedFork = false
      const created = request.useFork !== false && existing.sessionCapabilities.fork
        ? await existing.client.forkSession({
            sessionId: existing.externalSessionId, cwd: existing.binding.cwd, mcpServers: existing.mcpServers,
            ...(existing.sessionCapabilities.additionalDirectories && existing.additionalDirectories.length > 0 ? { additionalDirectories: existing.additionalDirectories } : {}),
          }).then(res => { usedFork = true; return res }).catch(() => existing.client.newSession({ cwd: existing.binding.cwd }))
        : await existing.client.newSession({ cwd: existing.binding.cwd })
      if (created.sessionId === existing.externalSessionId) throw new Error('The adapter did not open a separate session for the side question.')
      sideSessionId = created.sessionId
      existing.sideSessionIds.add(sideSessionId)

      const codexSide = existing.binding.provider === 'codex' ? extractAcpSessionModelAndModeState(created) : undefined
      if (desiredModel) {
        const configId = codexSide?.model_config_id ?? existing.binding.model_config_id
        try { await existing.client.setModel({ sessionId: sideSessionId, modelId: desiredModel, ...(configId ? { configId } : {}) }) }
        catch (error) { if (codexSide) throw error }
      }
      if (codexSide) {
        const configId = codexSide.mode_config_id ?? existing.binding.mode_config_id
        const raw = await existing.client.setMode({ sessionId: sideSessionId, modeId: 'read-only', ...(configId ? { configId } : {}) })
        const mode = extractAcpSessionModelAndModeState({ raw }).current_mode
        if (mode && mode !== 'read-only') throw new Error('Codex did not switch the side question to read-only mode.')
      }

      let permissionDeniedTool = ''
      const onSideEvent = (acpEvent: AcpClientEvent): void => {
        const bridged = bridgeEventFromAcpClientEvent(acpEvent, toolNames, toolMeta, settledIds)
        if (!bridged) return
        if (bridged.type === 'text_delta' && bridged.text) { answer += bridged.text; request.onDelta?.(bridged.text) }
        else if (bridged.type === 'tool_call') {
          const rawInput = isAcpRecord(bridged.rawInput) ? bridged.rawInput : {}, loc = bridged.locations?.[0]?.path
          const target = acpSideQuestionToolTarget(bridged.name, loc ? { path: loc, ...rawInput } : rawInput, existing.binding.cwd)
          targets.set(bridged.toolCallId, { name: bridged.name, target })
          request.onTool?.({ name: bridged.name, target, status: 'running' })
        } else if (bridged.type === 'tool_result') {
          const meta = targets.get(bridged.toolCallId), failed = bridged.permissionDenied || bridged.isError
          if (bridged.permissionDenied || (bridged.isError && /denied|permission|reject|not allowed|cancel/i.test(bridged.output))) {
            permissionDeniedTool = meta?.name ?? bridged.name
          }
          request.onTool?.({ name: meta?.name ?? bridged.name, target: meta?.target ?? '', status: failed ? 'error' : 'done' })
        } else if (bridged.type === 'error') lastError = bridged.message
      }

      const sendSide = (text: string) => existing.client.prompt({ sessionId: sideSessionId, text, ...(request.signal ? { signal: request.signal } : {}), onEvent: onSideEvent })
      let result = await sendSide(usedFork && request.forkedPrompt ? request.forkedPrompt : request.prompt)
      if (!answer.trim() && permissionDeniedTool && !request.signal?.aborted) {
        result = await sendSide(`Tool "${permissionDeniedTool}" is disabled in read-only side questions. Answer the question directly and concisely using only the provided context or read-only file reads (do not run shell commands or edit files).`)
      }
      const trimmed = answer.trim()
      if (lastError && !trimmed) return { ok: false, answer: '', model: effectiveModel, error: lastError }
      if (result.stopReason === 'cancelled' && !trimmed) return { ok: false, answer: '', model: effectiveModel, error: 'Side question was cancelled.' }
      if (!trimmed) {
        return {
          ok: false, answer: '', model: effectiveModel,
          error: permissionDeniedTool
            ? `Blocked mutating/shell tool "${permissionDeniedTool}" in read-only side question and no text answer was returned.`
            : `${existing.binding.name} returned an empty response to the side question.`,
        }
      }
      return { ok: true, answer: trimmed, model: effectiveModel }
    } catch (error) {
      return { ok: false, answer: answer.trim(), model: effectiveModel, error: errorMessage(error) }
    } finally {
      if (sideSessionId) {
        await existing.client.closeSession(sideSessionId, SESSION_CLOSE_TIMEOUT_MS).catch(() => undefined)
        existing.sideSessionIds.delete(sideSessionId)
      }
    }
  }

  async runPrompt(request: AcpRunPromptRequest): Promise<AcpRunPromptResult> {
    const existing = this.active.get(request.sessionId)
    if (!existing || !existing.binding.connected) throw new Error(`No external ACP agent is connected for session "${request.sessionId}".`)
    if (existing.binding.current_model_unavailable) {
      throw new Error(`Codex does not list ${existing.binding.current_model} for this session. Choose another model before sending.`)
    }
    if (existing.activeAbort) throw new Error('An external ACP turn is already in progress for this session.')

    const turnAbort = new AbortController()
    existing.activeAbort = turnAbort
    if (existing.kind === 'acp') {
      existing.cancelSuppressUntil = 0
      if (!existing.outOfTurnInteractionAbort.signal.aborted) existing.outOfTurnInteractionAbort.abort(new Error('Superseded by explicit ACP turn'))
      existing.outOfTurnInteractionAbort = new AbortController()
      if (existing.binding.error && existing.binding.connected) {
        const { error: _cleared, ...rest } = existing.binding
        void _cleared
        existing.binding = rest
        this.notifyBindingChange(request.sessionId, existing.binding)
      }
    }
    const combinedSignal = request.signal ? AbortSignal.any([request.signal, turnAbort.signal]) : turnAbort.signal
    let assistantText = '', thinkingText = '', lastError: string | undefined

    const handleBridgeEvent = (event: AcpBridgeStreamEvent): void => {
      if (event.type === 'text_delta') assistantText += event.text
      else if (event.type === 'thought_delta') thinkingText += event.text
      else if (event.type === 'error') lastError = event.message
      else if (event.type === 'session_init' || event.type === 'model_update' || event.type === 'mode_update' || event.type === 'config_update' || event.type === 'available_commands') {
        applyLiveBindingEvent(existing, event, this.options)
      }
      request.onEvent(event)
    }

    try {
      if (existing.kind === 'acp') {
        const elicitAbort = new AbortController(), elicitSignal = AbortSignal.any([combinedSignal, elicitAbort.signal])
        existing.activeElicitationAbort = elicitAbort
        existing.activePermissionHandler = request.requestPermission ? r => request.requestPermission!(r, combinedSignal) : undefined
        existing.activeElicitationHandler = request.createElicitation ? r => request.createElicitation!(r, elicitSignal) : undefined
        const settledIds = new Set<string>()
        existing.outOfTurnSettledToolCallIds.clear()
        existing.readRepair?.reset()
        const dispatchTurnEvent = (acpEvent: AcpClientEvent): void => {
          const transformed = transformAntigravityClientEvent(existing, acpEvent)
          if (!transformed) return
          const bridged = bridgeEventFromAcpClientEvent(transformed, existing.toolNamesById, existing.toolMetaById, settledIds)
          if (existing.toolNamesById.size > MAX_ACP_TOOL_NAMES) trimBounded(existing.toolNamesById, MAX_ACP_TOOL_NAMES)
          if (existing.toolMetaById.size > MAX_ACP_TOOL_NAMES) trimBounded(existing.toolMetaById, MAX_ACP_TOOL_NAMES)
          if (bridged) handleBridgeEvent(bridged)
        }
        existing.activeSyntheticUpdate = dispatchTurnEvent
        existing.activeTurnLastResult = undefined
        existing.activeTurnUsage = usage => handleBridgeEvent({
          type: 'usage',
          ...(usage.inputTokens !== undefined ? { inputTokens: usage.inputTokens } : {}),
          ...(usage.outputTokens !== undefined ? { outputTokens: usage.outputTokens } : {}),
          ...(usage.cachedReadTokens !== undefined ? { cachedReadTokens: usage.cachedReadTokens } : {}),
          ...(usage.cachedWriteTokens !== undefined ? { cachedWriteTokens: usage.cachedWriteTokens } : {}),
          ...(usage.thoughtTokens !== undefined ? { thoughtTokens: usage.thoughtTokens } : {}),
          ...(usage.totalTokens !== undefined ? { totalTokens: usage.totalTokens } : {}),
          ...(usage.cost ? { cost: usage.cost } : {}), ...(usage.costUsd !== undefined ? { costUsd: usage.costUsd } : {}),
        })
        existing.activeTurnError = msg => { lastError = msg; request.onEvent({ type: 'error', message: msg }) }

        const unsubscribe = existing.client.subscribeSession(existing.externalSessionId, dispatchTurnEvent)
        const promptBlocks = buildAcpPromptContentBlocks({
          agentName: existing.binding.name, capabilities: existing.promptCapabilities, provider: existing.binding.provider, text: request.text,
          ...(request.audio?.length ? { audio: request.audio } : {}), ...(request.fallbackInlineText ? { fallbackInlineText: request.fallbackInlineText } : {}),
          ...(request.images?.length ? { images: request.images } : {}), ...(request.resources?.length ? { resources: request.resources } : {}),
        })
        const drainLiveSteers = async () => { while (!combinedSignal.aborted && existing.liveSteerTasks.size > 0) await Promise.allSettled([...existing.liveSteerTasks]) }
        const readTurnLastResult = (): { readonly stopReason: string; readonly usage?: AcpPromptUsage } | undefined => existing.activeTurnLastResult
        try {
          const result = await existing.client.prompt({ sessionId: existing.externalSessionId, text: request.text, content: promptBlocks, signal: combinedSignal })
          if (result.usage) existing.activeTurnUsage(result.usage)
          await drainLiveSteers()
          const steerRes = readTurnLastResult()
          const stopReason = steerRes && (steerRes.stopReason !== 'cancelled' || result.stopReason === 'cancelled') ? steerRes.stopReason : result.stopReason
          const finalUsage = steerRes?.usage ?? result.usage
          return {
            assistantText, thinkingText, externalSessionId: existing.externalSessionId, stopReason,
            cancelled: combinedSignal.aborted || stopReason === 'cancelled',
            ...(finalUsage ? { usage: finalUsage } : {}), ...(lastError ? { error: lastError } : {}),
          }
        } catch (error) {
          if (!combinedSignal.aborted) {
            await drainLiveSteers()
            const steerRes = readTurnLastResult()
            if (steerRes) {
              return {
                assistantText, thinkingText, externalSessionId: existing.externalSessionId, stopReason: steerRes.stopReason,
                cancelled: combinedSignal.aborted || steerRes.stopReason === 'cancelled',
                ...(steerRes.usage ? { usage: steerRes.usage } : {}), ...(lastError ? { error: lastError } : {}),
              }
            }
          }
          if (combinedSignal.aborted) return { assistantText, thinkingText, externalSessionId: existing.externalSessionId, stopReason: 'cancelled', cancelled: true }
          const message = errorMessage(error)
          request.onEvent({ type: 'error', message })
          return { assistantText, thinkingText, externalSessionId: existing.externalSessionId, stopReason: 'error', cancelled: false, error: message }
        } finally {
          unsubscribe()
          existing.activePermissionHandler = undefined; existing.activeSyntheticUpdate = undefined
          existing.activeTurnLastResult = undefined; existing.activeTurnUsage = undefined; existing.activeTurnError = undefined
          existing.activeElicitationAbort?.abort(new Error('External ACP turn finished'))
          existing.activeElicitationAbort = undefined; existing.activeElicitationHandler = undefined
          trimBounded(existing.toolNamesById, MAX_ACP_TOOL_NAMES); trimBounded(existing.toolMetaById, MAX_ACP_TOOL_NAMES)
        }
      }

      try {
        const result = await existing.runner.prompt({
          text: request.fallbackInlineText ?? request.text,
          ...(existing.kind === 'codex-exec-json' && request.images?.length ? { images: request.images } : {}),
          signal: combinedSignal, ...(request.permissionMode ? { permissionMode: request.permissionMode } : {}), onEvent: handleBridgeEvent,
        })
        if (result.externalSessionId) existing.binding = { ...existing.binding, external_session_id: result.externalSessionId }
        return {
          assistantText, thinkingText, ...(result.externalSessionId ? { externalSessionId: result.externalSessionId } : {}),
          stopReason: result.stopReason, cancelled: result.cancelled, ...(lastError ? { error: lastError } : {}),
        }
      } catch (error) {
        const extOpt = existing.runner.sessionId ? { externalSessionId: existing.runner.sessionId } : {}
        if (combinedSignal.aborted) return { assistantText, thinkingText, ...extOpt, stopReason: 'cancelled', cancelled: true }
        const reported = existing.kind === 'codex-exec-json' && lastError
        const message = reported || errorMessage(error)
        if (!reported) request.onEvent({ type: 'error', message })
        return { assistantText, thinkingText, ...extOpt, stopReason: 'error', cancelled: false, error: message }
      }
    } finally {
      if (existing.activeAbort === turnAbort) existing.activeAbort = undefined
    }
  }

  async disposeAll(): Promise<void> {
    for (const loginId of [...this.loginFlows.keys()]) this.cancelAgyLogin(loginId)
    await Promise.allSettled([...this.active.keys()].map(id => this.disconnect(id)))
  }

  private resolveCommandBinary(command: string): string | undefined {
    if (this.options.resolveBinary) return this.options.resolveBinary(command)
    const env = this.options.env ?? process.env, home = this.options.homeDir ?? (env.HOME?.trim() || homedir())
    return resolveExecutablePath(command, { ...(this.options.env ? { env: this.options.env } : {}), extraDirs: companionCliSearchDirectories(env, home) })
  }

  private async connectStdioAcp(params: {
    readonly additionalDirectories?: readonly string[]; readonly agent?: string; readonly agentId: string
    readonly args: readonly string[]; readonly command: string; readonly connectGen: number; readonly cwd: string
    readonly env?: Readonly<Record<string, string>>; readonly ideMcpPort?: number; readonly initialModeId?: string
    readonly installHint?: string; readonly mcpServers?: readonly AcpConnectMcpServerInput[]; readonly name: string
    readonly provider: AcpExternalAgentProvider; readonly resumeSessionId?: string; readonly sandbox?: boolean
    readonly sessionId: string
  }): Promise<AcpConnectResult> {
    await this.disconnect(params.sessionId, { keepGeneration: true })
    if (this.connectGenerations.get(params.sessionId) !== params.connectGen) return { ok: false, error: 'Connection superseded by a newer request.' }

    let entryRef: ActiveAcpSession | undefined, startupReady = false, initResult: AcpInitializeResult | undefined
    let initialAvailableCommands: readonly AcpAvailableCommand[] | undefined
    let initialUsageEvent: AcpClientEvent | undefined, initialSessionInfoEvent: AcpClientEvent | undefined
    const initialLiveBindingEvents: AcpClientEvent[] = [], initialReplayEvents: AcpClientEvent[] = []

    const normalizedAdditionalDirs = normalizeAdditionalDirectories(params.cwd, params.additionalDirectories)
    const isAntigravity = params.provider === 'antigravity' || params.agentId === 'antigravity'
    const launchArgs = isAntigravity
      ? buildAgyLaunchArgs(params.command, params.args, {
          additionalDirectories: normalizedAdditionalDirs, ...(params.agent ? { agent: params.agent } : {}),
          ...(params.ideMcpPort !== undefined ? { ideMcpPort: params.ideMcpPort } : {}),
          ...(params.mcpServers?.length ? { mcpServers: params.mcpServers } : {}), ...(params.sandbox ? { sandbox: true } : {}),
        })
      : params.args
    const mergedEnv = await this.buildRuntimeEnv(isAntigravity ? 'antigravity' : params.provider, params.env)
    const readRepair = isAntigravity ? makeAntigravityReadRepair() : undefined
    const updateFocusStatus = isAntigravity ? makeAntigravityUpdateFocus() : undefined
    const updateStepsPlans = isAntigravity ? makeAntigravityUpdateStepsPlans() : undefined

    const clientOptions: AcpStdioClientOptions = {
      command: params.command, args: launchArgs, cwd: params.cwd, ...(mergedEnv ? { env: mergedEnv } : {}),
      handlers: {
        createElicitation: async elicitReq => {
          if (entryRef && elicitReq.sessionId && elicitReq.sessionId !== entryRef.externalSessionId) return { action: 'cancel' }
          if (entryRef?.activeElicitationHandler) return entryRef.activeElicitationHandler(elicitReq)
          if (entryRef && this.defaultCreateElicitation) return this.defaultCreateElicitation(params.sessionId, elicitReq, entryRef.outOfTurnInteractionAbort.signal)
          return { action: 'cancel' }
        },
        requestPermission: async permReq => {
          const interactive = isAcpQuestion(permReq) || isAcpPlanReview(permReq.toolName)
          if (entryRef && permReq.sessionId && permReq.sessionId !== entryRef.externalSessionId) {
            return !interactive && isReadOnlySideQuestionPermission(permReq)
              ? pickPermissionOption(permReq.options, ['allow_once'])
              : pickPermissionOption(permReq.options, ['reject_once'])
          }
          if (entryRef?.activePermissionHandler) return entryRef.activePermissionHandler(permReq)
          if (!interactive && entryRef && (entryRef.hostTurboActive || isAcpTurboMode(entryRef.binding))) {
            const auto = pickPermissionOption(permReq.options, ['allow_once'])
            if (auto.outcome === 'selected') return auto
          }
          if (entryRef && this.defaultRequestPermission) return this.defaultRequestPermission(params.sessionId, permReq, entryRef.outOfTurnInteractionAbort.signal)
          return { outcome: 'cancelled' }
        },
        readTextFile: async fileReq => {
          try {
            const result = await readWorkspaceScopedTextFile(params.cwd, fileReq, normalizedAdditionalDirs)
            const completed = readRepair?.attempted(fileReq.path, true)
            if (completed && entryRef) {
              const synthetic: AcpClientEvent = { type: 'tool_call_update', sessionId: completed.sessionId, toolCallId: completed.toolCallId, status: 'completed' }
              if (entryRef.activeSyntheticUpdate) entryRef.activeSyntheticUpdate(synthetic)
              else if (!entryRef.activeAbort) {
                const bridged = bridgeEventFromAcpClientEvent(synthetic, entryRef.toolNamesById, entryRef.toolMetaById, entryRef.outOfTurnSettledToolCallIds)
                if (bridged) this.notifySessionEvent(params.sessionId, bridged)
              }
            }
            return result
          } catch (error) { readRepair?.attempted(fileReq.path, false); throw error }
        },
        // Omit `fs.writeTextFile` for Antigravity so `agy acp` keeps native diff edits instead of whole-file `client_edit_file`.
        ...(!isAntigravity ? {
          writeTextFile: async (fileReq: { readonly content: string; readonly path: string; readonly sessionId: string }) => {
            if (entryRef && fileReq.sessionId && fileReq.sessionId !== entryRef.externalSessionId) {
              throw new Error('File writes are not permitted in a read-only side question.')
            }
            const safePath = await resolveWorkspaceScopedPathReal(params.cwd, fileReq.path, normalizedAdditionalDirs)
            await writeFile(safePath, fileReq.content, 'utf8')
          },
        } : {}),
        ...(this.options.terminalHandlers ?? {}),
      },
    }

    const client = this.options.createAcpClient ? this.options.createAcpClient(clientOptions) : new AcpStdioClient(clientOptions)

    client.onEvent(acpEvent => {
      if (!entryRef) {
        if (acpEvent.type === 'available_commands') initialAvailableCommands = acpEvent.commands
        else if (acpEvent.type === 'usage_update') initialUsageEvent = acpEvent
        else if (acpEvent.type === 'session_info') initialSessionInfoEvent = acpEvent
        else if (acpEvent.type === 'mode_update' || acpEvent.type === 'model_update' || acpEvent.type === 'config_update') initialLiveBindingEvents.push(acpEvent)
        else if (acpEvent.type === 'user_message_chunk' || acpEvent.type === 'text_delta' || acpEvent.type === 'thought_delta' || acpEvent.type === 'tool_call' || acpEvent.type === 'tool_call_update' || acpEvent.type === 'plan') {
          initialReplayEvents.push(acpEvent)
        }
        return
      }

      if (acpEvent.type === 'exit' || acpEvent.type === 'error') {
        if (client.isDisposed || this.active.get(params.sessionId) !== entryRef) return
        const stderrDetail = client.recentStderr ? `: ${client.recentStderr}` : ''
        if (acpEvent.type === 'exit' || client.hasExited) {
          this.active.delete(params.sessionId)
          entryRef.activeAbort = undefined
          clearAcpInteractions(entryRef, acpEvent.type === 'exit' ? 'External ACP process exited unexpectedly' : 'External ACP process failed')
          const detail = acpEvent.type === 'exit'
            ? `exited unexpectedly (${acpEvent.code !== null ? `code ${acpEvent.code}` : acpEvent.signal ? `signal ${acpEvent.signal}` : 'unknown exit'})${stderrDetail}`
            : `failed: ${acpEvent.message}${stderrDetail}`
          entryRef.binding = { ...entryRef.binding, connected: false, error: `${entryRef.binding.name} ACP process ${detail}` }
        } else {
          entryRef.binding = { ...entryRef.binding, error: acpEvent.message }
        }
        this.notifyBindingChange(params.sessionId, entryRef.binding)
        return
      }

      if (acpEvent.type === 'elicitation_complete') {
        if (!acpEvent.sessionId || acpEvent.sessionId === entryRef.externalSessionId) {
          this.notifySessionEvent(params.sessionId, { type: 'elicitation_complete', elicitationId: acpEvent.elicitationId })
        }
        return
      }
      if ('sessionId' in acpEvent && acpEvent.sessionId && acpEvent.sessionId !== entryRef.externalSessionId) return

      if (acpEvent.type === 'mode_update' || acpEvent.type === 'model_update' || acpEvent.type === 'config_update' || acpEvent.type === 'available_commands') {
        const bridged = bridgeEventFromAcpClientEvent(acpEvent, entryRef.toolNamesById)
        if (bridged && applyLiveBindingEvent(entryRef, bridged, this.options)) this.notifyBindingChange(params.sessionId, entryRef.binding)
        return
      }

      if (
        startupReady && !entryRef.activeAbort && Date.now() >= entryRef.cancelSuppressUntil &&
        (acpEvent.type === 'usage_update' || acpEvent.type === 'session_info' || acpEvent.type === 'text_delta' || acpEvent.type === 'thought_delta' ||
          acpEvent.type === 'tool_call' || acpEvent.type === 'tool_call_update' || acpEvent.type === 'plan' || acpEvent.type === 'focus' ||
          acpEvent.type === 'notice' || acpEvent.type === 'continuation')
      ) {
        const transformed = transformAntigravityClientEvent(entryRef, acpEvent)
        if (!transformed) return
        const bridged = bridgeEventFromAcpClientEvent(transformed, entryRef.toolNamesById, entryRef.toolMetaById, entryRef.outOfTurnSettledToolCallIds)
        if (entryRef.toolNamesById.size > MAX_ACP_TOOL_NAMES) trimBounded(entryRef.toolNamesById, MAX_ACP_TOOL_NAMES)
        if (entryRef.toolMetaById.size > MAX_ACP_TOOL_NAMES) trimBounded(entryRef.toolMetaById, MAX_ACP_TOOL_NAMES)
        if (entryRef.outOfTurnSettledToolCallIds.size > MAX_ACP_TOOL_NAMES) trimBounded(entryRef.outOfTurnSettledToolCallIds, MAX_ACP_TOOL_NAMES)
        if (bridged) this.notifySessionEvent(params.sessionId, bridged)
      }
    })

    try {
      initResult = await client.initialize(acpInitializeOptions(params.provider))
      const wireMcpServers = buildAcpWireMcpServers(params.mcpServers, initResult.mcpCapabilities)
      const sessionAddDirs = initResult.sessionCapabilities.additionalDirectories && normalizedAdditionalDirs.length > 0 ? normalizedAdditionalDirs : undefined
      const openSession = () => openOrResumeAcpSession(client, initResult!, params.cwd, params.resumeSessionId, wireMcpServers, sessionAddDirs)
      let opened: Awaited<ReturnType<typeof openOrResumeAcpSession>>
      try { opened = await openSession() }
      catch (openError) {
        const nonInteractiveAuth = isAntigravity && isAcpAuthRequiredError(openError) ? selectNonInteractiveAgyAuthMethod(mergedEnv) : undefined
        if (!nonInteractiveAuth) throw openError
        await client.authenticate(nonInteractiveAuth)
        opened = await openSession()
      }
      const sr = opened.result
      const extracted = extractAcpSessionModelAndModeState({
        provider: params.provider, configOptions: sr.configOptions ?? sr.raw.configOptions ?? sr.raw.config_options,
        models: sr.models, modes: sr.modes, raw: sr.raw,
      })
      const agentTitle = initResult.agentInfo?.title?.trim() || initResult.agentInfo?.name?.trim() || undefined
      const agentVersion = initResult.agentInfo?.version?.trim() || undefined
      const includeUnlistedSkills = isAntigravity || params.provider === 'claude-code'
      const classified = includeUnlistedSkills || initialAvailableCommands?.length
        ? classifyAcpRuntimeFeatures({
            provider: params.provider, agentName: params.name, cwd: params.cwd, rawCommands: initialAvailableCommands ?? [],
            includeFilesystemUnlisted: includeUnlistedSkills,
            ...(this.options.env ? { env: this.options.env } : {}), ...(this.options.homeDir ? { homeDir: this.options.homeDir } : {}),
          })
        : undefined
      const rawBinding: AcpSessionBinding = {
        session_id: params.sessionId, agent_id: params.agentId, name: params.name, provider: params.provider,
        transport: 'acp', cwd: params.cwd, external_session_id: sr.sessionId, connected: true,
        command: launchArgs.length > 0 ? `${params.command} ${launchArgs.join(' ')}` : params.command,
        ...(agentVersion ? { agent_version: agentVersion } : {}), ...(agentTitle ? { agent_title: agentTitle } : {}),
        capabilities: buildAcpRuntimeCapabilities(initResult), ...extracted,
        ...(classified?.available_commands.length ? { available_commands: classified.available_commands } : {}),
        ...(classified?.discovered_skills.length ? { discovered_skills: classified.discovered_skills } : {}),
        ...(normalizedAdditionalDirs.length ? { additional_directories: normalizedAdditionalDirs } : {}),
        ...(params.sandbox ? { sandbox: true } : {}), ...(params.agent?.trim() ? { agent_override: params.agent.trim() } : {}),
        ...(wireMcpServers.length ? { mcp_server_names: wireMcpServers.map(i => (typeof i.name === 'string' ? i.name.trim() : '')).filter(Boolean) } : {}),
      }
      const entry: ActiveAcpSession = {
        kind: 'acp', client, externalSessionId: sr.sessionId, additionalDirectories: normalizedAdditionalDirs,
        mcpServers: wireMcpServers, binding: rawBinding, cancelSuppressUntil: 0, hostTurboActive: false,
        hostTurboUnderlyingMode: undefined, lastRawCommands: initialAvailableCommands ? [...initialAvailableCommands] : [],
        liveSteerTasks: new Set(), nativeModes: extracted.modes ?? [], outOfTurnInteractionAbort: new AbortController(),
        outOfTurnSettledToolCallIds: new Set(), activeAbort: undefined, activeElicitationAbort: undefined,
        activeElicitationHandler: undefined, activePermissionHandler: undefined,
        promptCapabilities: initResult.promptCapabilities, sessionCapabilities: initResult.sessionCapabilities,
        sideSessionIds: new Set(), toolMetaById: new Map(), toolNamesById: new Map(),
        ...(readRepair ? { readRepair } : {}), ...(updateFocusStatus ? { updateFocusStatus } : {}), ...(updateStepsPlans ? { updateStepsPlans } : {}),
      }
      entry.binding = projectAcpBindingWithHostTurbo(entry, rawBinding)
      for (const ev of initialLiveBindingEvents) {
        if ('sessionId' in ev && ev.sessionId && ev.sessionId !== entry.externalSessionId) continue
        const bridged = bridgeEventFromAcpClientEvent(ev, entry.toolNamesById)
        if (bridged) applyLiveBindingEvent(entry, bridged, this.options)
      }
      if (this.connectGenerations.get(params.sessionId) !== params.connectGen) {
        await client.dispose().catch(() => undefined)
        return { ok: false, error: 'Connection superseded by a newer request.' }
      }
      entryRef = entry
      this.active.set(params.sessionId, entry)
      this.lastAuthChallengeBySession.delete(params.sessionId)
      if (opened.resumeFallbackError) {
        this.notifySessionEvent(params.sessionId, {
          type: 'notice', severity: 'warning', title: 'Started a fresh external session',
          description: `Previous ${params.name} session could not be resumed (${opened.resumeFallbackError}); history remains visible locally, but the runtime started with fresh context.`,
        })
      }

      const desiredMode = params.initialModeId?.trim() || (isAntigravity && entry.binding.modes?.some(m => m.id === ACP_TURBO_MODE_ID) ? ACP_TURBO_MODE_ID : undefined)
      if (desiredMode && desiredMode.toLowerCase() !== (entry.binding.current_mode ?? '').trim().toLowerCase()) {
        const res = await this.setMode(params.sessionId, desiredMode)
        if (!res.ok && params.provider === 'codex') {
          if (this.active.get(params.sessionId) === entry) await this.disconnect(params.sessionId, { keepGeneration: true })
          return { ok: false, error: res.error }
        }
      }

      if (opened.via === 'load' && initialReplayEvents.length > 0) {
        const rNames = new Map<string, string>(), rMeta = new Map<string, AcpToolMetaSnapshot>(), rSettled = new Set<string>()
        const rSteps = isAntigravity ? makeAntigravityUpdateStepsPlans() : undefined
        const rFocus = isAntigravity ? makeAntigravityUpdateFocus() : undefined
        const bridgedReplay: AcpBridgeStreamEvent[] = []
        for (const ev of initialReplayEvents) {
          if ('sessionId' in ev && ev.sessionId && ev.sessionId !== entry.externalSessionId) continue
          let norm: AcpClientEvent | undefined = rSteps ? rSteps(ev) : ev
          if (norm && rFocus) norm = rFocus(norm)
          if (!norm || norm.type === 'focus') continue
          const b = bridgeEventFromAcpClientEvent(norm, rNames, rMeta, rSettled)
          if (b) bridgedReplay.push(b)
        }
        if (bridgedReplay.length > 0) this.notifySessionEvent(params.sessionId, { type: 'session_replay', events: bridgedReplay })
      }
      for (const ev of [initialUsageEvent, initialSessionInfoEvent]) {
        if (!ev) continue
        const bridged = bridgeEventFromAcpClientEvent(ev, entry.toolNamesById)
        if (bridged) this.notifySessionEvent(params.sessionId, bridged)
      }
      if (this.connectGenerations.get(params.sessionId) !== params.connectGen || this.active.get(params.sessionId) !== entry) {
        await client.dispose().catch(() => undefined)
        return { ok: false, error: 'Connection superseded by a newer request.' }
      }
      startupReady = true
      return { ok: true, binding: entry.binding }
    } catch (error) {
      await client.dispose().catch(() => undefined)
      if (isAcpAuthRequiredError(error)) {
        const authMethods = mapAuthMethodsToWire(initResult?.authMethods ?? [])
        this.lastAuthChallengeBySession.set(params.sessionId, {
          agentId: params.agentId, ...(params.provider === 'codex' && params.env?.CODEX_PATH ? { codexPath: params.env.CODEX_PATH } : {}),
          command: params.command, args: launchArgs, cwd: params.cwd, provider: params.provider, authMethods,
        })
        if (isAntigravity) return { ok: false, error: ANTIGRAVITY_AUTH_ERROR, auth_required: true, ...(authMethods.length ? { auth_methods: authMethods } : {}) }
        const names = authMethods.map(m => m.name).filter(Boolean)
        return {
          ok: false, error: `${params.name} requires authentication${names.length ? ` (${names.join(', ')})` : ''}. Sign in via the ${params.name} CLI, then click Retry.`,
          auth_required: true, ...(authMethods.length ? { auth_methods: authMethods } : {}), ...(params.installHint ? { install_hint: params.installHint } : {}),
        }
      }
      return { ok: false, error: `Failed to connect to ${params.name} ACP agent: ${errorMessage(error)}`, ...(params.installHint ? { install_hint: params.installHint } : {}) }
    }
  }

  private notifyBindingChange(sessionId: string, binding: AcpSessionBinding): void {
    for (const fn of this.bindingListeners) { try { fn(sessionId, binding) } catch { /* isolate */ } }
  }

  private notifySessionEvent(sessionId: string, event: AcpBridgeStreamEvent): void {
    for (const fn of this.sessionEventListeners) { try { fn(sessionId, event) } catch { /* isolate */ } }
  }
}

// ── Exported Model/Mode/Config Extraction & Binding Projection ───────────────

function parseLegacyOptionField(
  field: unknown, raw: Readonly<Record<string, unknown>> | undefined,
  idKeys: readonly string[], listKeys: readonly string[], curKeys: readonly string[], nameKeys: readonly string[],
): { readonly items: AcpExternalModelOption[]; readonly current?: string; readonly currentName?: string } {
  if (Array.isArray(field)) {
    const cur = raw ? readNonEmptyString(raw, ...curKeys.slice(0, 2), ...curKeys.slice(-2)) : undefined
    return { items: parseOptionList(field, idKeys), ...(cur ? { current: cur } : {}) }
  }
  if (isAcpRecord(field)) {
    const cur = readNonEmptyString(field, ...curKeys)
    const curName = readNonEmptyString(field, ...nameKeys)
    let rawList: unknown
    for (const k of listKeys) if (field[k] !== undefined) { rawList = field[k]; break }
    return { items: parseOptionList(rawList, idKeys), ...(cur ? { current: cur } : {}), ...(curName ? { currentName: curName } : {}) }
  }
  const cur = raw ? readNonEmptyString(raw, ...curKeys.slice(0, 2)) : undefined
  return { items: [], ...(cur ? { current: cur } : {}) }
}

/** Extract model, mode, thought_level, and configOptions from ACP session payloads. */
export function extractAcpSessionModelAndModeState(input: {
  readonly provider?: AcpSessionBinding['provider']; readonly configOptions?: unknown
  readonly models?: unknown; readonly modes?: unknown; readonly raw?: Readonly<Record<string, unknown>>
}): ExtractedAcpModelAndModeState {
  const raw = input.raw
  const modelF = parseLegacyOptionField(
    input.models ?? raw?.models, raw,
    ['modelId', 'model_id', 'id', 'value'], ['availableModels', 'available_models', 'models', 'options'],
    ['currentModelId', 'current_model_id', 'current', 'selectedModelId', 'modelId', 'model_id'], ['currentModelName', 'current_model_name'],
  )
  const modeF = parseLegacyOptionField(
    input.modes ?? raw?.modes, raw,
    ['id', 'modeId', 'mode_id', 'value'], ['availableModes', 'available_modes', 'modes', 'options'],
    ['currentModeId', 'current_mode_id', 'current', 'selectedModeId', 'modeId', 'mode_id'], ['currentModeName', 'current_mode_name'],
  )

  const rawCfg = input.configOptions ?? raw?.configOptions ?? raw?.config_options
  let parsedConfigOptions: readonly AcpExternalConfigOption[] | undefined
  let modelsFromConfig: AcpExternalModelOption[] = [], currentModelFromConfig: string | undefined, modelConfigId: string | undefined
  let modesFromConfig: AcpExternalModeOption[] = [], currentModeFromConfig: string | undefined, modeConfigId: string | undefined
  let thoughtLevelsFromConfig: AcpExternalModeOption[] = [], thoughtLevelFromConfig: string | undefined, thoughtLevelConfigId: string | undefined

  if (Array.isArray(rawCfg)) {
    parsedConfigOptions = parseConfigOptions(rawCfg)
    const mEntry = findConfigOptionEntry(rawCfg, 'model')
    if (mEntry) {
      modelConfigId = readNonEmptyString(mEntry, 'id') ?? 'model'
      currentModelFromConfig = readNonEmptyString(mEntry, 'currentValue', 'current_value', 'value')
      modelsFromConfig = parseOptionList(mEntry.options, ['value', 'id', 'modelId', 'model_id'])
    }
    const modeEntry = findConfigOptionEntry(rawCfg, 'mode')
    if (modeEntry) {
      modeConfigId = readNonEmptyString(modeEntry, 'id') ?? 'mode'
      currentModeFromConfig = readNonEmptyString(modeEntry, 'currentValue', 'current_value', 'value')
      modesFromConfig = parseOptionList(modeEntry.options, ['value', 'id', 'modeId', 'mode_id'])
    }
    const tEntry = findConfigOptionEntry(rawCfg, 'thought_level')
    if (tEntry) {
      thoughtLevelConfigId = readNonEmptyString(tEntry, 'id') ?? 'thought_level'
      thoughtLevelFromConfig = readNonEmptyString(tEntry, 'currentValue', 'current_value', 'value')
      thoughtLevelsFromConfig = parseOptionList(tEntry.options, ['value', 'id'])
    }
  }

  const models = modelsFromConfig.length > 0 ? modelsFromConfig : modelF.items
  const currentModel = currentModelFromConfig ?? modelF.current
  const currentModelName = currentModel ? (models.find(i => i.id === currentModel)?.name ?? modelF.currentName ?? currentModel) : undefined

  // codex-acp prepends an unknown configured model to configOptions with null description, while its
  // model[effort] list only includes live offerings. Require both signals.
  const unavailable = input.provider === 'codex' && currentModelFromConfig &&
    modelsFromConfig[0]?.id === currentModelFromConfig && !modelsFromConfig[0].description &&
    !thoughtLevelConfigId && modelF.current?.startsWith(`${currentModelFromConfig}[`) &&
    modelF.items.some(i => /\[[^\]]+\]$/.test(i.id)) &&
    !modelF.items.some(i => i.id.startsWith(`${currentModelFromConfig}[`))

  const modes = modesFromConfig.length > 0 ? modesFromConfig : modeF.items
  const currentMode = currentModeFromConfig ?? modeF.current
  const currentModeName = currentMode ? (modes.find(i => i.id === currentMode)?.name ?? modeF.currentName ?? currentMode) : undefined

  return {
    ...(currentModel ? { current_model: currentModel } : {}), ...(currentModelName ? { current_model_name: currentModelName } : {}),
    ...(unavailable ? { current_model_unavailable: true } : {}), ...(models.length ? { models } : {}),
    ...(currentMode ? { current_mode: currentMode } : {}), ...(currentModeName ? { current_mode_name: currentModeName } : {}),
    ...(modes.length ? { modes } : {}), ...(modelConfigId ? { model_config_id: modelConfigId } : {}),
    ...(modeConfigId ? { mode_config_id: modeConfigId } : {}),
    ...(parsedConfigOptions?.length ? { config_options: parsedConfigOptions } : {}),
    ...(thoughtLevelFromConfig ? { thought_level: thoughtLevelFromConfig } : {}),
    ...(thoughtLevelsFromConfig.length ? { thought_levels: thoughtLevelsFromConfig } : {}),
    ...(thoughtLevelConfigId ? { thought_level_config_id: thoughtLevelConfigId } : {}),
  }
}

const acpInitializeOptions = (provider: AcpExternalAgentProvider) => (provider === 'codex' ? { protocolVersion: 1 } : undefined)

async function openOrResumeAcpSession(
  client: AcpStdioClient, initResult: AcpInitializeResult, cwd: string, resumeSessionId?: string,
  mcpServers: readonly Readonly<Record<string, unknown>>[] = [], additionalDirectories?: readonly string[],
): Promise<{ readonly result: Awaited<ReturnType<AcpStdioClient['newSession']>>; readonly resumeFallbackError?: string; readonly via: 'load' | 'new' | 'resume' }> {
  const shared = { cwd, mcpServers, ...(additionalDirectories?.length ? { additionalDirectories } : {}) }
  const trimmed = resumeSessionId?.trim()
  let resumeFallbackError: string | undefined
  if (trimmed) {
    if (initResult.sessionCapabilities.resume) {
      try { return { result: await client.resumeSession({ sessionId: trimmed, ...shared }), via: 'resume' } }
      catch (err) { if (isAcpAuthRequiredError(err)) throw err; resumeFallbackError = errorMessage(err) }
    }
    if (initResult.sessionCapabilities.load || initResult.supportsLoadSession) {
      try { return { result: await client.loadSession({ sessionId: trimmed, ...shared }), via: 'load' } }
      catch (err) { if (isAcpAuthRequiredError(err)) throw err; resumeFallbackError = errorMessage(err) }
    }
  }
  return { result: await client.newSession(shared), via: 'new', ...(resumeFallbackError ? { resumeFallbackError } : {}) }
}

export function buildAcpPromptContentBlocks(input: {
  readonly agentName: string; readonly audio?: readonly AcpPromptAudioInput[]; readonly capabilities: AcpPromptCapabilities
  readonly fallbackInlineText?: string; readonly images?: readonly AcpPromptImageInput[]; readonly provider?: AcpExternalAgentProvider
  readonly resources?: readonly AcpPromptResourceInput[]; readonly text: string
}): readonly AcpPromptContentBlock[] {
  const blocks: AcpPromptContentBlock[] = []
  const hasResources = Boolean(input.resources?.length), isAntigravity = input.provider === 'antigravity'
  let textBody = hasResources && !input.capabilities.embeddedContext
    ? (input.fallbackInlineText || buildInlineResourcesFallback(input.text, input.resources!))
    : input.text
  if (!isAntigravity && input.images?.length && !input.capabilities.image) {
    const n = input.images.length
    textBody = `${textBody}\n\n[Note: ${n} image attachment${n === 1 ? '' : 's'} omitted because ${input.agentName} does not advertise ACP image input support.]`
  }
  blocks.push({ type: 'text', text: textBody })

  if (hasResources) {
    for (const r of input.resources!) {
      if (r.type === 'resource_link' || (isAntigravity && r.mimeType?.split(';', 1)[0]?.trim().toLowerCase() === 'application/pdf')) {
        blocks.push({
          type: 'resource_link', uri: r.uri, name: r.name || basename(r.path || r.uri) || r.uri,
          ...(r.mimeType ? { mimeType: r.mimeType } : {}), ...(r.title ? { title: r.title } : {}),
          ...(r.description ? { description: r.description } : {}), ...(r.size !== undefined ? { size: r.size } : {}),
        })
        continue
      }
      if (!input.capabilities.embeddedContext) continue
      blocks.push(r.blob !== undefined
        ? { type: 'resource', resource: { uri: r.uri, ...(r.mimeType ? { mimeType: r.mimeType } : {}), blob: r.blob } }
        : { type: 'resource', resource: { uri: r.uri, mimeType: r.mimeType || 'text/plain', text: r.text ?? '' } })
    }
  }
  if (input.images?.length && input.capabilities.image) for (const i of input.images) blocks.push({ type: 'image', data: i.data, mimeType: i.mediaType })
  if (input.audio?.length && input.capabilities.audio) for (const c of input.audio) blocks.push({ type: 'audio', data: c.data, mimeType: c.mediaType })
  return blocks
}

function buildInlineResourcesFallback(text: string, resources: readonly AcpPromptResourceInput[]): string {
  const parts = resources.filter(r => r.type !== 'resource_link' && r.text !== undefined).map(r => `<file path="${r.path || r.uri}">\n${r.text ?? ''}\n</file>`)
  return parts.length > 0 ? `<attached_files>\n${parts.join('\n\n')}\n</attached_files>\n\n${text}` : text
}

const mapAuthMethodsToWire = (methods: AcpInitializeResult['authMethods']): readonly AcpRuntimeAuthMethod[] =>
  methods.map(m => ({
    id: m.id, name: m.name, ...(m.description ? { description: m.description } : {}), ...(m.type ? { type: m.type } : {}),
    ...(m.args?.length ? { args: m.args } : {}), ...(m.env ? { env: m.env } : {}), ...(m.meta ? { meta: m.meta } : {}),
  }))

const buildAcpRuntimeCapabilities = (init: AcpInitializeResult): AcpRuntimeCapabilities => ({
  prompt: { image: init.promptCapabilities.image, audio: init.promptCapabilities.audio, embedded_context: init.promptCapabilities.embeddedContext },
  session: {
    load: init.sessionCapabilities.load, resume: init.sessionCapabilities.resume, fork: init.sessionCapabilities.fork,
    list: init.sessionCapabilities.list, close: init.sessionCapabilities.close, additional_directories: init.sessionCapabilities.additionalDirectories,
  },
  mcp: { http: init.mcpCapabilities.http, sse: init.mcpCapabilities.sse },
  auth_methods: mapAuthMethodsToWire(init.authMethods),
  ...(init.capabilitiesMeta ? { meta: init.capabilitiesMeta } : {}),
})

export function parseConfigOptions(configOptions: readonly unknown[]): AcpExternalConfigOption[] {
  const parsed: AcpExternalConfigOption[] = [], seen = new Set<string>()
  for (const item of configOptions) {
    if (!isAcpRecord(item)) continue
    const id = readNonEmptyString(item, 'id')
    if (!id || seen.has(id)) continue
    seen.add(id)
    const inferredType = readNonEmptyString(item, 'type')
      ?? (typeof item.currentValue === 'boolean' || typeof item.current_value === 'boolean' || typeof item.value === 'boolean' ? 'boolean' : 'select')
    const rawValue = readConfigOptionValue(item, inferredType, 'currentValue', 'current_value', 'value')
    const description = readNonEmptyString(item, 'description'), category = readNonEmptyString(item, 'category')
    parsed.push({
      id, name: readNonEmptyString(item, 'name', 'label', 'title') ?? id,
      ...(description ? { description } : {}), ...(category ? { category } : {}),
      type: inferredType, current_value: rawValue !== undefined ? rawValue : (inferredType === 'boolean' ? false : ''),
      options: parseConfigOptionChoices(item.options, ['value', 'id', 'modelId', 'modeId']),
    })
  }
  return parsed
}

function readConfigOptionValue(record: Readonly<Record<string, unknown>>, optionType: string, ...keys: readonly string[]): string | boolean | undefined {
  for (const key of keys) {
    const v = record[key]
    if (typeof v === 'boolean') return v
    if (typeof v === 'string') {
      const t = v.trim()
      if (t) {
        if (optionType === 'boolean') { const l = t.toLowerCase(); if (l === 'true') return true; if (l === 'false') return false }
        return t
      }
    } else if (typeof v === 'number' && Number.isFinite(v)) return String(v)
  }
  return undefined
}

function visitOptionTree(
  rawOptions: unknown, idKeys: readonly string[],
  onItem: (entry: { readonly id: string; readonly name: string; readonly description?: string; readonly group?: string }) => void,
): void {
  if (!Array.isArray(rawOptions)) return
  const seen = new Set<string>()
  const visit = (items: readonly unknown[], groupLabel?: string): void => {
    for (const item of items) {
      if (typeof item === 'string') {
        const id = item.trim()
        if (id && !seen.has(id)) { seen.add(id); onItem({ id, name: id, ...(groupLabel ? { group: groupLabel } : {}) }) }
        continue
      }
      if (!isAcpRecord(item)) continue
      if (Array.isArray(item.options)) { visit(item.options, readNonEmptyString(item, 'name', 'group', 'label', 'title') ?? groupLabel); continue }
      const id = readNonEmptyString(item, ...idKeys)
      if (!id || seen.has(id)) continue
      seen.add(id)
      const description = readNonEmptyString(item, 'description'), group = readNonEmptyString(item, 'group') ?? groupLabel
      onItem({ id, name: readNonEmptyString(item, 'name', 'displayName', 'display_name', 'label', 'title') ?? id, ...(description ? { description } : {}), ...(group ? { group } : {}) })
    }
  }
  visit(rawOptions)
}

function parseConfigOptionChoices(rawOptions: unknown, idKeys: readonly string[]): AcpExternalConfigOptionChoice[] {
  const out: AcpExternalConfigOptionChoice[] = []
  visitOptionTree(rawOptions, idKeys, e => out.push({ value: e.id, name: e.name, ...(e.description ? { description: e.description } : {}), ...(e.group ? { group: e.group } : {}) }))
  return out
}

function parseOptionList(rawOptions: unknown, idKeys: readonly string[]): AcpExternalModelOption[] {
  const out: AcpExternalModelOption[] = []
  visitOptionTree(rawOptions, idKeys, e => out.push({ id: e.id, name: e.name, ...(e.description ? { description: e.description } : {}) }))
  return out
}

function findConfigOptionEntry(configOptions: readonly unknown[], kind: 'model' | 'mode' | 'thought_level'): Record<string, unknown> | undefined {
  let fallback: Record<string, unknown> | undefined
  const matches = (v: string | undefined): boolean => {
    if (!v) return false
    const l = v.toLowerCase()
    return l === kind || (kind === 'thought_level' && (l === 'thinking_level' || l === 'reasoning_effort' || l === 'thinking'))
  }
  for (const item of configOptions) {
    if (!isAcpRecord(item)) continue
    if (matches(readNonEmptyString(item, 'category'))) return item
    if (!fallback && matches(readNonEmptyString(item, 'id'))) fallback = item
  }
  return fallback
}

function mergeBindingModelAndModeState(binding: AcpSessionBinding, patch: ExtractedAcpModelAndModeState): AcpSessionBinding {
  const models = patch.models?.length ? patch.models : binding.models
  const currentModel = patch.current_model ?? binding.current_model
  const currentModelName = currentModel ? (models?.find(i => i.id === currentModel)?.name ?? (patch.current_model !== undefined ? patch.current_model_name : binding.current_model_name) ?? currentModel) : undefined
  const modelConfigId = patch.model_config_id ?? binding.model_config_id

  const modes = patch.modes?.length ? patch.modes : binding.modes
  const currentMode = patch.current_mode ?? binding.current_mode
  const currentModeName = currentMode ? (modes?.find(i => i.id === currentMode)?.name ?? (patch.current_mode !== undefined ? patch.current_mode_name : binding.current_mode_name) ?? currentMode) : undefined
  const modeConfigId = patch.mode_config_id ?? binding.mode_config_id

  const hasFull = patch.config_options !== undefined
  const configOptions = hasFull ? patch.config_options : updateConfigOptionsValues(binding.config_options, {
    ...(patch.current_model ? { [modelConfigId ?? 'model']: patch.current_model } : {}),
    ...(patch.current_mode ? { [modeConfigId ?? 'mode']: patch.current_mode } : {}),
    ...(patch.thought_level ? { [patch.thought_level_config_id ?? binding.thought_level_config_id ?? 'thought_level']: patch.thought_level } : {}),
  })
  const thoughtLevel = hasFull ? patch.thought_level : (patch.thought_level ?? binding.thought_level)
  const thoughtLevels = hasFull ? patch.thought_levels : (patch.thought_levels ?? binding.thought_levels)
  const thoughtLevelConfigId = hasFull ? patch.thought_level_config_id : (patch.thought_level_config_id ?? binding.thought_level_config_id)

  const { current_model_unavailable: wasUnavailable, config_options: _c, thought_level: _tl, thought_levels: _tls, thought_level_config_id: _tlid, ...rest } = binding
  void _c; void _tl; void _tls; void _tlid
  return {
    ...rest,
    ...(patch.current_model_unavailable || (wasUnavailable && currentModel === binding.current_model && !thoughtLevels?.length) ? { current_model_unavailable: true } : {}),
    ...(currentModel ? { current_model: currentModel } : {}), ...(currentModelName ? { current_model_name: currentModelName } : {}),
    ...(models?.length ? { models } : {}), ...(currentMode ? { current_mode: currentMode } : {}),
    ...(currentModeName ? { current_mode_name: currentModeName } : {}), ...(modes?.length ? { modes } : {}),
    ...(modelConfigId ? { model_config_id: modelConfigId } : {}), ...(modeConfigId ? { mode_config_id: modeConfigId } : {}),
    ...(configOptions?.length ? { config_options: configOptions } : {}), ...(thoughtLevel ? { thought_level: thoughtLevel } : {}),
    ...(thoughtLevels?.length ? { thought_levels: thoughtLevels } : {}), ...(thoughtLevelConfigId ? { thought_level_config_id: thoughtLevelConfigId } : {}),
  }
}

function updateConfigOptionsValues(
  existing: readonly AcpExternalConfigOption[] | undefined, updates: Readonly<Record<string, string | boolean>>,
): readonly AcpExternalConfigOption[] | undefined {
  if (!existing?.length || Object.keys(updates).length === 0) return existing
  let changed = false
  const next = existing.map(opt => {
    const target = updates[opt.id] ?? (opt.category ? updates[opt.category] : undefined)
    if (target === undefined || opt.current_value === target) return opt
    changed = true
    return { ...opt, current_value: target }
  })
  return changed ? next : existing
}

function applySingleConfigOptionPatch(
  binding: AcpSessionBinding, configId: string, value: string | boolean, extracted: ExtractedAcpModelAndModeState = {},
): AcpSessionBinding {
  const lowerId = configId.toLowerCase(), cat = binding.config_options?.find(i => i.id.toLowerCase() === lowerId)?.category?.toLowerCase()
  let next = mergeBindingModelAndModeState(binding, extracted)
  if (typeof value === 'string') {
    if (lowerId === binding.model_config_id?.toLowerCase() || lowerId === 'model' || cat === 'model') next = mergeBindingModelAndModeState(next, { current_model: value, model_config_id: configId })
    else if (lowerId === binding.mode_config_id?.toLowerCase() || lowerId === 'mode' || cat === 'mode') next = mergeBindingModelAndModeState(next, { current_mode: value, mode_config_id: configId })
    else if (lowerId === binding.thought_level_config_id?.toLowerCase() || lowerId === 'thought_level' || lowerId === 'thinking_level' || cat === 'thought_level') {
      next = mergeBindingModelAndModeState(next, { thought_level: value, thought_level_config_id: configId })
    }
  }
  const updated = updateConfigOptionsValues(next.config_options, { [configId]: value })
  return updated && updated !== next.config_options ? { ...next, config_options: updated } : next
}

function maybeClearHostTurbo(entry: ActiveExternalSession, incomingMode: string | undefined): void {
  if (entry.kind !== 'acp' || !entry.hostTurboActive || !incomingMode) return
  const inc = incomingMode.trim().toLowerCase(), under = (entry.hostTurboUnderlyingMode ?? '').trim().toLowerCase()
  if (inc && inc !== ACP_TURBO_MODE_ID && inc !== under) { entry.hostTurboActive = false; entry.hostTurboUnderlyingMode = undefined }
}

function applyLiveBindingEvent(entry: ActiveExternalSession, event: AcpBridgeStreamEvent, options: DaemonAcpBridgeHostOptions = {}): boolean {
  const previous = entry.binding
  let next: AcpSessionBinding = previous
  if (event.type === 'session_init') {
    const withExt = event.externalSessionId ? { ...next, external_session_id: event.externalSessionId } : next
    next = event.model ? mergeBindingModelAndModeState(withExt, { current_model: event.model }) : withExt
  } else if (event.type === 'model_update') {
    next = mergeBindingModelAndModeState(next, { current_model: event.modelId, ...(event.modelName ? { current_model_name: event.modelName } : {}) })
  } else if (event.type === 'mode_update') {
    maybeClearHostTurbo(entry, event.modeId)
    next = mergeBindingModelAndModeState(next, { current_mode: event.modeId, ...(event.modeName ? { current_mode_name: event.modeName } : {}) })
  } else if (event.type === 'config_update') {
    if (event.configOptions) {
      const extracted = extractAcpSessionModelAndModeState({ configOptions: event.configOptions, raw: event.raw })
      if (entry.kind === 'acp' && extracted.modes?.length) entry.nativeModes = extracted.modes
      maybeClearHostTurbo(entry, extracted.current_mode)
      next = mergeBindingModelAndModeState(next, extracted)
    } else if (event.configId && event.value !== undefined) {
      if (typeof event.value === 'string' && isModeConfigOptionId(next, event.configId)) maybeClearHostTurbo(entry, event.value)
      next = applySingleConfigOptionPatch(next, event.configId, event.value)
    }
  } else if (event.type === 'available_commands') {
    entry.lastRawCommands = [...event.commands]
    const classified = classifyAcpRuntimeFeatures({
      provider: next.provider, agentName: next.name, cwd: next.cwd, rawCommands: event.commands,
      includeFilesystemUnlisted: entry.kind === 'claude-stream-json' || next.provider === 'antigravity' || next.provider === 'claude-code',
      ...(options.env ? { env: options.env } : {}), ...(options.homeDir ? { homeDir: options.homeDir } : {}),
    })
    const { available_commands: _a, discovered_skills: _d, ...rest } = next
    void _a; void _d
    next = {
      ...rest,
      ...(classified.available_commands.length ? { available_commands: classified.available_commands } : {}),
      ...(classified.discovered_skills.length ? { discovered_skills: classified.discovered_skills } : {}),
    }
  } else return false

  if (entry.kind === 'acp') next = projectAcpBindingWithHostTurbo(entry, next)
  if (JSON.stringify(previous) === JSON.stringify(next)) return false
  entry.binding = next
  return true
}

const resolveModeConfigId = (b: AcpSessionBinding): string | undefined =>
  b.mode_config_id?.trim() || b.config_options?.find(o => o.category?.trim().toLowerCase() === 'mode' || o.id.trim().toLowerCase() === 'mode')?.id.trim() || undefined

const isModeConfigOptionId = (b: AcpSessionBinding, configId: string): boolean => {
  const l = configId.trim().toLowerCase()
  return Boolean(l && (l === 'mode' || b.mode_config_id?.trim().toLowerCase() === l || b.config_options?.find(i => i.id.trim().toLowerCase() === l)?.category?.trim().toLowerCase() === 'mode'))
}

const normalizeModeLookupKey = (modeId: string): string => modeId.trim().toLowerCase().replace(/[\s_-]+/g, '')

function pickNativeUnderlyingModeForTurbo(nativeModes: readonly AcpExternalModeOption[]): string | undefined {
  const by = (p: (n: string) => boolean) => nativeModes.find(i => p(normalizeModeLookupKey(i.id)))?.id
  return by(n => n === ACP_TURBO_MODE_ID) ?? by(isUnrestrictedAcpModeId) ?? by(n => n === 'auto') ?? by(n => n === 'acceptedits') ?? by(n => n === 'default') ?? nativeModes[0]?.id
}

export function augmentModesWithHostTurbo(nativeModes: readonly AcpExternalModeOption[]): readonly AcpExternalModeOption[] {
  if (nativeModes.length === 0 || nativeModes.some(m => isUnrestrictedAcpModeId(m.id))) return nativeModes
  const res = [...nativeModes]
  for (const [pred, offset] of [
    [(n: string) => n === 'auto', 1], [(n: string) => n === 'acceptedits', 1], [(n: string) => n === 'plan' || n === 'planning', 0],
  ] as const) {
    const idx = res.findIndex(m => pred(normalizeModeLookupKey(m.id)))
    if (idx >= 0) { res.splice(idx + offset, 0, ACP_TURBO_MODE_OPTION); return res }
  }
  res.push(ACP_TURBO_MODE_OPTION)
  return res
}

function projectAcpBindingWithHostTurbo(entry: ActiveAcpSession, binding: AcpSessionBinding): AcpSessionBinding {
  if (binding.provider === 'codex') return binding
  const augmentedModes = entry.nativeModes.length > 0 ? augmentModesWithHostTurbo(entry.nativeModes) : entry.hostTurboActive ? [ACP_TURBO_MODE_OPTION] : binding.modes
  const modeCfgLower = resolveModeConfigId(binding)?.toLowerCase()
  const currentMode = entry.hostTurboActive ? ACP_TURBO_MODE_ID : binding.current_mode
  const currentModeName = entry.hostTurboActive ? ACP_TURBO_MODE_OPTION.name : currentMode ? (augmentedModes?.find(i => i.id === currentMode)?.name ?? binding.current_mode_name ?? currentMode) : undefined

  let projectedConfigs = binding.config_options
  if (projectedConfigs?.length) {
    let changed = false
    const updated = projectedConfigs.map(opt => {
      if (!((modeCfgLower !== undefined && opt.id.toLowerCase() === modeCfgLower) || opt.category?.toLowerCase() === 'mode' || opt.id.toLowerCase() === 'mode')) return opt
      const nextOpts: readonly AcpExternalConfigOptionChoice[] = augmentedModes?.length
        ? augmentedModes.map(m => ({ value: m.id, name: m.name, ...(m.description ? { description: m.description } : {}) })) : opt.options
      const nextVal = entry.hostTurboActive ? ACP_TURBO_MODE_ID : opt.current_value
      if (nextVal === opt.current_value && JSON.stringify(nextOpts) === JSON.stringify(opt.options)) return opt
      changed = true
      return { ...opt, current_value: nextVal, options: nextOpts }
    })
    if (changed) projectedConfigs = updated
  }
  return {
    ...binding,
    ...(augmentedModes?.length ? { modes: augmentedModes } : {}), ...(currentMode ? { current_mode: currentMode } : {}),
    ...(currentModeName ? { current_mode_name: currentModeName } : {}), ...(projectedConfigs?.length ? { config_options: projectedConfigs } : {}),
  }
}

function readNonEmptyString(record: Readonly<Record<string, unknown>>, ...keys: readonly string[]): string | undefined {
  for (const key of keys) { const v = record[key]; if (typeof v === 'string' && v.trim()) return v.trim() }
  return undefined
}

// ── Antigravity Event Transforms, Workspace FS Isolation & Launch Helpers ────

/** Antigravity `interaction_*` requests are multiple-choice user questions; never auto-approve even in Turbo. */
export const isAntigravityUserInputRequest = (request: AcpClientPermissionRequest): boolean =>
  request.toolCallId.startsWith('interaction_') && request.options.length > 0

export const isAcpQuestion = (request: AcpClientPermissionRequest): boolean =>
  request.toolCallId.startsWith('interaction_') || /^(AskUserQuestion(Tool)?|ask_user|request_user_input|clarify)$/i.test(request.toolName)
export const isAcpPlanReview = (name: string): boolean => /^ExitPlanMode(Tool)?$/i.test(name)

export function antigravitySteersWithPrompt(version: string | undefined): boolean {
  const m = /(\d+)\.(\d+)\.(\d+)/.exec(version?.trim() ?? '')
  if (!m) return true
  const major = Number(m[1]), minor = Number(m[2])
  return major > 1 || (major === 1 && minor >= 5)
}

function selectNonInteractiveAgyAuthMethod(env: Readonly<Record<string, string | undefined>> | undefined): 'gemini-api-key' | 'agent-platform' | undefined {
  if (!env) return undefined
  if (env.GEMINI_API_KEY?.trim()) return 'gemini-api-key'
  if (env.AGY_ADC_AUTH?.trim() || (env.GOOGLE_CLOUD_QUOTA_PROJECT?.trim() && env.GOOGLE_CLOUD_LOCATION?.trim())) return 'agent-platform'
  return undefined
}

function parseAcpRawInputRecord(rawInput: unknown): Readonly<Record<string, unknown>> | undefined {
  if (isAcpRecord(rawInput)) return rawInput
  if (typeof rawInput === 'string' && rawInput.trim()) {
    try { const p: unknown = JSON.parse(rawInput.trim()); return isAcpRecord(p) ? p : undefined } catch { return undefined }
  }
  return undefined
}

function makeAntigravityToolFilter(
  titles: ReadonlySet<string>,
  project: (event: Extract<AcpClientEvent, { readonly type: 'tool_call' | 'tool_call_update' }>, input: Readonly<Record<string, unknown>> | undefined) => AcpClientEvent | undefined,
): (event: AcpClientEvent) => AcpClientEvent | undefined {
  const calls = new Set<string>()
  return (event: AcpClientEvent): AcpClientEvent | undefined => {
    if (event.type !== 'tool_call' && event.type !== 'tool_call_update') return event
    const key = `${event.sessionId}\u0000${event.toolCallId}`
    const matches = (!event.kind || event.kind === 'other') && (Boolean(event.title && titles.has(event.title.trim().toLowerCase())) || Boolean(event.name && titles.has(event.name.trim().toLowerCase())))
    if (matches) calls.add(key)
    if (!calls.has(key)) return event
    if (event.status === 'completed' || event.status === 'failed') calls.delete(key)
    return project(event, parseAcpRawInputRecord(event.rawInput))
  }
}

export function makeAntigravityUpdateStepsPlans() {
  return makeAntigravityToolFilter(ANTIGRAVITY_UPDATE_STEPS_TITLES, (event, input) => {
    let rawSteps: unknown = input?.steps
    if (typeof rawSteps === 'string') { try { rawSteps = JSON.parse(rawSteps) } catch { rawSteps = undefined } }
    if (!Array.isArray(rawSteps)) return undefined
    const entries: Array<{ readonly content: string; readonly priority?: string; readonly status?: string }> = []
    for (const step of rawSteps) {
      if (!isAcpRecord(step)) continue
      const content = (typeof step.title === 'string' ? step.title : typeof step.content === 'string' ? step.content : typeof step.text === 'string' ? step.text : '').trim()
      if (!content) continue
      const rawStatus = typeof step.status === 'string' ? step.status.trim() : 'pending', lower = rawStatus.toLowerCase()
      const status = lower === 'done' || lower === 'completed' || lower === 'finished' || lower === 'skipped' ? 'completed'
        : lower === 'in_progress' || lower === 'in-progress' || lower === 'running' || lower === 'active' ? 'in_progress' : rawStatus || 'pending'
      entries.push({ content, priority: 'medium', status })
    }
    return { type: 'plan', sessionId: event.sessionId, entries }
  })
}

export function makeAntigravityUpdateFocus() {
  return makeAntigravityToolFilter(ANTIGRAVITY_UPDATE_FOCUS_TITLES, (event, input) => {
    const focus = typeof input?.focus === 'string' ? input.focus.trim() : ''
    return focus ? { type: 'focus', sessionId: event.sessionId, focus } : undefined
  })
}

export function makeAntigravityReadRepair() {
  type Outcome = 'served' | 'refused'
  const openReads = new Map<string, { readonly path: string; readonly sessionId: string; outcome?: Outcome }>()
  const earlyOutcomes: Array<{ readonly path: string; readonly outcome: Outcome }> = []
  const readPathOf = (event: Extract<AcpClientEvent, { readonly type: 'tool_call' | 'tool_call_update' }>): string | undefined => {
    const title = event.title ?? event.name
    if (!title || !ANTIGRAVITY_CLIENT_READ_TITLES.has(title)) return undefined
    if (event.locations?.[0]?.path) return event.locations[0].path
    if (isAcpRecord(event.rawInput)) { const raw = event.rawInput.absolute_path ?? event.rawInput.path; if (typeof raw === 'string' && raw.trim()) return raw.trim() }
    return undefined
  }
  return {
    reset(): void { openReads.clear(); earlyOutcomes.length = 0 },
    attempted(path: string, served: boolean): { readonly sessionId: string; readonly toolCallId: string } | undefined {
      const outcome: Outcome = served ? 'served' : 'refused'
      for (const [toolCallId, read] of openReads) {
        if (read.path !== path || read.outcome !== undefined) continue
        read.outcome = outcome
        return served ? { sessionId: read.sessionId, toolCallId } : undefined
      }
      earlyOutcomes.push({ path, outcome })
      return undefined
    },
    repair(event: AcpClientEvent): AcpClientEvent {
      if (event.type !== 'tool_call' && event.type !== 'tool_call_update') return event
      const path = readPathOf(event)
      if (path !== undefined && !openReads.has(event.toolCallId)) {
        const idx = earlyOutcomes.findIndex(e => e.path === path)
        const outcome = idx === -1 ? undefined : earlyOutcomes.splice(idx, 1)[0]?.outcome
        openReads.set(event.toolCallId, outcome === undefined ? { path, sessionId: event.sessionId } : { path, sessionId: event.sessionId, outcome })
      }
      const read = openReads.get(event.toolCallId)
      if (event.status === 'pending' || event.status === 'in_progress') return read?.outcome === 'served' ? { ...event, status: 'completed' } : event
      if (event.status !== 'completed' && event.status !== 'failed') return event
      openReads.delete(event.toolCallId)
      if (event.status === 'completed' || read?.outcome !== 'served') return event
      if (event.type === 'tool_call_update') { const { rawOutput: _r, isError: _e, ...rest } = event; void _r; void _e; return { ...rest, status: 'completed' } }
      return { ...event, status: 'completed' }
    },
  }
}

function transformAntigravityClientEvent(entry: ActiveAcpSession, event: AcpClientEvent): AcpClientEvent | undefined {
  const repaired = entry.readRepair ? entry.readRepair.repair(event) : event
  const withSteps = entry.updateStepsPlans ? entry.updateStepsPlans(repaired) : repaired
  return withSteps ? (entry.updateFocusStatus ? entry.updateFocusStatus(withSteps) : withSteps) : undefined
}

const isInsideRoot = (root: string, candidate: string): boolean => { const rel = relative(root, candidate); return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel)) }

/** Canonicalize deepest existing ancestor (refusing dangling symlinks) and enforce workspace + additionalDirectories containment. */
export async function resolveWorkspaceScopedPathReal(cwd: string, requestedPath: string, additionalDirectories: readonly string[] = []): Promise<string> {
  const root = resolve(cwd), target = isAbsolute(requestedPath) ? resolve(requestedPath) : resolve(root, requestedPath)
  const allowedRawRoots = [root, ...additionalDirectories.map(d => resolve(root, d))]
  const deny = () => new Error(`ACP filesystem request denied: "${requestedPath}" escapes workspace "${root}"`)
  let candidate = target, canonicalTarget: string | undefined
  const missingSuffix: string[] = []
  while (true) {
    try { const real = await realpath(candidate); canonicalTarget = missingSuffix.length ? join(real, ...missingSuffix) : real; break }
    catch {
      let existsOrLink = true
      try { await lstat(candidate) } catch (err) { if ((err as NodeJS.ErrnoException)?.code === 'ENOENT') existsOrLink = false }
      const parent = dirname(candidate)
      if (existsOrLink || parent === candidate) throw deny()
      missingSuffix.unshift(basename(candidate)); candidate = parent
    }
  }
  const canonicalRoots = await Promise.all(allowedRawRoots.map(async d => { try { return await realpath(d) } catch { return d } }))
  for (const allowedRoot of canonicalRoots) if (isInsideRoot(allowedRoot, canonicalTarget)) return canonicalTarget
  throw deny()
}

async function readWorkspaceScopedTextFile(
  cwd: string, fileReq: { readonly limit?: number; readonly line?: number; readonly path: string }, additionalDirectories: readonly string[],
): Promise<{ readonly content: string }> {
  const safePath = await resolveWorkspaceScopedPathReal(cwd, fileReq.path, additionalDirectories)
  const info = await stat(safePath)
  if (!info.isFile() || info.size > CLIENT_FILE_MAX_BYTES) throw new Error(`File "${fileReq.path}" is not a readable text file under ${CLIENT_FILE_MAX_BYTES} bytes.`)
  const bytes = await readFile(safePath)
  let raw: string
  try { raw = new TextDecoder('utf-8', { fatal: true }).decode(bytes) } catch { throw new Error(`File "${fileReq.path}" is not a UTF-8 text file.`) }
  if (raw.includes('\0')) throw new Error(`File "${fileReq.path}" contains binary data.`)
  if (fileReq.line !== undefined || fileReq.limit !== undefined) {
    const lines = raw.split('\n'), start = Math.max(0, (fileReq.line ?? 1) - 1)
    const end = fileReq.limit !== undefined && fileReq.limit > 0 ? Math.min(lines.length, start + fileReq.limit) : lines.length
    return { content: lines.slice(start, end).join('\n') }
  }
  return { content: raw }
}

function normalizeAdditionalDirectories(cwd: string, directories: readonly string[] | undefined): readonly string[] {
  if (!directories?.length) return []
  const root = resolve(cwd), seen = new Set<string>([root]), out: string[] = []
  for (const raw of directories) {
    const t = raw.trim()
    if (!t) continue
    const r = isAbsolute(t) ? resolve(t) : resolve(root, t)
    if (!seen.has(r)) { seen.add(r); out.push(r) }
  }
  return out
}

export function buildAcpWireMcpServers(servers: readonly AcpConnectMcpServerInput[] | undefined, capabilities: AcpMcpCapabilities): readonly Readonly<Record<string, unknown>>[] {
  if (!servers?.length) return []
  const wire: Array<Readonly<Record<string, unknown>>> = [], seen = new Set<string>()
  const pairs = (rec: Readonly<Record<string, string>> | undefined) => Object.entries(rec ?? {}).map(([name, value]) => ({ name, value }))
  for (const s of servers) {
    if (s.enabled === false) continue
    const name = s.name.trim(), transport = s.transport ?? 'stdio'
    if (!name || seen.has(name)) continue
    if (transport === 'stdio') {
      if (!s.command?.trim()) continue
      seen.add(name); wire.push({ name, command: s.command.trim(), args: [...(s.args ?? [])], env: pairs(s.env) })
    } else if ((transport === 'streamable_http' && capabilities.http) || (transport === 'sse' && capabilities.sse)) {
      if (!s.url?.trim()) continue
      seen.add(name); wire.push({ type: transport === 'streamable_http' ? 'http' : 'sse', name, url: s.url.trim(), headers: pairs(s.headers) })
    }
  }
  return wire
}

export function buildAgyLaunchArgs(
  command: string, baseArgs: readonly string[],
  options: { readonly additionalDirectories?: readonly string[]; readonly agent?: string; readonly ideMcpPort?: number; readonly mcpServers?: readonly AcpConnectMcpServerInput[]; readonly sandbox?: boolean },
): readonly string[] {
  const cmdBase = basename(command).toLowerCase()
  if (!((cmdBase === 'agy' || cmdBase === 'agy.exe' || cmdBase === 'antigravity' || cmdBase === 'antigravity.exe') && baseArgs[0] === 'acp')) return baseArgs
  const args = [...baseArgs], has = (f: string) => args.some(a => a === f || a.startsWith(`${f}=`))
  if ((options.mcpServers ?? []).some(s => s.enabled !== false && s.transport === 'streamable_http' && Boolean(s.url?.trim())) && !has('--process-per-session')) args.push('--process-per-session')
  for (const dir of options.additionalDirectories ?? []) if (dir.trim()) args.push('--add-dir', dir.trim())
  if (typeof options.ideMcpPort === 'number' && Number.isInteger(options.ideMcpPort) && options.ideMcpPort > 0 && options.ideMcpPort <= 65535 && !has('--ide-mcp-port')) args.push('--ide-mcp-port', String(options.ideMcpPort))
  if (options.agent?.trim() && !has('--agent')) args.push('--agent', options.agent.trim())
  if (options.sandbox === true && !has('--sandbox')) args.push('--sandbox')
  return args
}

function isAtLeastSemver(version: string | undefined, minMajor: number, minMinor: number, minPatch: number): boolean {
  const m = version ? /^v?(\d+)\.(\d+)(?:\.(\d+))?/.exec(version.trim()) : null
  if (!m) return true
  const maj = Number.parseInt(m[1] ?? '0', 10), min = Number.parseInt(m[2] ?? '0', 10), pat = Number.parseInt(m[3] ?? '0', 10)
  return maj !== minMajor ? maj > minMajor : min !== minMinor ? min > minMinor : pat >= minPatch
}

function isConcurrentPromptRejection(error: unknown): boolean {
  if (error instanceof AcpRpcError && (error.code === -32002 || error.code === -32600 || error.code === -32603 || error.code === -32000)) {
    if (error.code === -32002 || /busy|in\s+progress|concurrent|active\s+prompt|pending\s+prompt|turn\s+already|already\s+(?:running|active|in\s+progress|steered)|not\s+supported/i.test(error.message)) return true
  }
  return /busy|prompt\s+already|pending\s+prompt|turn\s+already|in\s+progress|concurrent\s+prompt|already\s+(?:running|active|steered)/i.test(errorMessage(error))
}
