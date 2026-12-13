// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { asRecord, errorMessage, finiteNumber, stringArray } from '../core/parse.js'
import { XERXES_VERSION } from '../core/version.js'
import {
  mergeEnv, raceWithUnrefTimeout, readArr, readMeta, readNonNegNum, readOptStr, readStr, readStreamLines,
  readStringMap, safeJsonStringify,
} from './shared.js'
import { MAX_ACP_FRAME_BYTES } from './transport.js'
import {
  ACP_JSON_RPC_ERRORS, acpJsonRpcFailure, acpJsonRpcSuccess, isAcpJsonRpcId, isAcpRecord, type AcpJsonRpcId,
} from './types.js'

export interface AcpPlanEntry { readonly content: string; readonly priority?: string; readonly status?: string }
export interface AcpToolDiff { readonly newText?: string; readonly oldText?: string; readonly path: string }
export interface AcpToolLocation { readonly line?: number; readonly path: string }

export interface AcpAvailableCommand {
  readonly description?: string; readonly input_hint?: string; readonly kind?: 'command' | 'skill'
  readonly name: string; readonly source?: string
}

export interface AcpAuthMethod {
  readonly args?: readonly string[]; readonly description?: string; readonly env?: Readonly<Record<string, string>>
  readonly id: string; readonly meta?: Readonly<Record<string, unknown>>; readonly name: string
  readonly type?: 'agent' | 'terminal' | string
}

export interface AcpPromptCapabilities { readonly audio: boolean; readonly embeddedContext: boolean; readonly image: boolean }
export interface AcpSessionCapabilities {
  readonly additionalDirectories: boolean; readonly close: boolean; readonly fork: boolean
  readonly list: boolean; readonly load: boolean; readonly resume: boolean
}
export interface AcpMcpCapabilities { readonly http: boolean; readonly sse: boolean }

export type AcpPromptContentBlock =
  | { readonly text: string; readonly type: 'text' }
  | { readonly data: string; readonly mimeType: string; readonly type: 'image'; readonly uri?: string }
  | { readonly data: string; readonly mimeType: string; readonly type: 'audio' }
  | { readonly resource: { readonly mimeType?: string; readonly text: string; readonly uri: string } | { readonly blob: string; readonly mimeType?: string; readonly uri: string }; readonly type: 'resource' }
  | { readonly description?: string; readonly mimeType?: string; readonly name: string; readonly size?: number; readonly title?: string; readonly type: 'resource_link'; readonly uri: string }

export type AcpContentBlock =
  | { readonly text: string; readonly type: 'text' }
  | { readonly data: string; readonly mimeType: string; readonly type: 'image'; readonly uri?: string }
  | { readonly data: string; readonly mimeType: string; readonly type: 'audio' }
  | { readonly resource: { readonly blob?: string; readonly mimeType?: string; readonly text?: string; readonly uri: string }; readonly type: 'resource' }
  | { readonly description?: string; readonly mimeType?: string; readonly name: string; readonly size?: number; readonly title?: string; readonly type: 'resource_link'; readonly uri: string }
  | { readonly terminalId: string; readonly type: 'terminal' }

export interface AcpUsageCost { readonly amount: number; readonly currency: string }
export interface AcpPromptUsage {
  readonly cachedReadTokens?: number; readonly cachedWriteTokens?: number; readonly cost?: AcpUsageCost
  readonly costUsd?: number; readonly inputTokens?: number; readonly outputTokens?: number
  readonly thoughtTokens?: number; readonly totalTokens?: number
}

export type AcpClientEvent =
  | { readonly contentBlocks?: readonly AcpContentBlock[]; readonly meta?: Readonly<Record<string, unknown>>; readonly sessionId: string; readonly text: string; readonly type: 'text_delta' }
  | { readonly contentBlocks?: readonly AcpContentBlock[]; readonly sessionId: string; readonly text: string; readonly type: 'user_message_chunk' }
  | { readonly sessionId: string; readonly text: string; readonly type: 'thought_delta' }
  | {
    readonly content?: string; readonly contentBlocks?: readonly AcpContentBlock[]; readonly diff?: AcpToolDiff
    readonly diffs?: readonly AcpToolDiff[]; readonly kind?: string; readonly locations?: readonly AcpToolLocation[]
    readonly meta?: Readonly<Record<string, unknown>>; readonly name: string; readonly rawInput?: unknown
    readonly sessionId: string; readonly status?: string; readonly title?: string; readonly toolCallId: string; readonly type: 'tool_call'
  }
  | {
    readonly content?: string; readonly contentBlocks?: readonly AcpContentBlock[]; readonly diff?: AcpToolDiff
    readonly diffs?: readonly AcpToolDiff[]; readonly isError?: boolean; readonly kind?: string
    readonly locations?: readonly AcpToolLocation[]; readonly meta?: Readonly<Record<string, unknown>>; readonly name?: string
    readonly permissionDenied?: boolean; readonly rawInput?: unknown; readonly rawOutput?: unknown
    readonly sessionId: string; readonly status?: string; readonly title?: string; readonly toolCallId: string; readonly type: 'tool_call_update'
  }
  | { readonly entries: readonly AcpPlanEntry[]; readonly sessionId: string; readonly type: 'plan' }
  | { readonly focus: string; readonly sessionId: string; readonly type: 'focus' }
  | { readonly modeId: string; readonly modeName?: string; readonly sessionId: string; readonly type: 'mode_update' }
  | { readonly modelId: string; readonly modelName?: string; readonly sessionId: string; readonly type: 'model_update' }
  | { readonly configId?: string; readonly configOptions?: readonly unknown[]; readonly rawUpdate: Readonly<Record<string, unknown>>; readonly sessionId: string; readonly type: 'config_update'; readonly value?: string | boolean }
  | ({ readonly contextSize?: number; readonly contextUsed?: number; readonly sessionId: string; readonly type: 'usage_update' } & AcpPromptUsage)
  | { readonly sessionId: string; readonly title?: string; readonly type: 'session_info'; readonly updatedAt?: string }
  | { readonly commands: readonly AcpAvailableCommand[]; readonly sessionId: string; readonly type: 'available_commands' }
  | { readonly description?: string; readonly sessionId: string; readonly severity: string; readonly title: string; readonly type: 'notice' }
  | { readonly elicitationId: string; readonly sessionId?: string; readonly type: 'elicitation_complete' }
  | { readonly rawUpdate: Readonly<Record<string, unknown>>; readonly sessionId: string; readonly text?: string; readonly type: 'continuation' }
  | { readonly text: string; readonly type: 'stderr' }
  | { readonly message: string; readonly type: 'error' }
  | { readonly code: number | null; readonly signal: string | null; readonly type: 'exit' }

export interface AcpPermissionOption {
  readonly kind?: string; readonly meta?: Readonly<Record<string, unknown>>; readonly name: string
  readonly optionId: string; readonly warning?: string
}

export interface AcpClientPermissionRequest {
  readonly diff?: AcpToolDiff; readonly diffs?: readonly AcpToolDiff[]; readonly kind?: string
  readonly locations?: readonly AcpToolLocation[]; readonly meta?: Readonly<Record<string, unknown>>
  readonly options: readonly AcpPermissionOption[]; readonly rawInput?: unknown; readonly sessionId: string
  readonly title: string; readonly toolCallId: string; readonly toolName: string
}

export interface AcpClientPermissionResponse { readonly optionId?: string; readonly outcome: 'cancelled' | 'selected' }
export interface AcpReadTextFileRequest { readonly limit?: number; readonly line?: number; readonly path: string; readonly sessionId: string }
export interface AcpWriteTextFileRequest { readonly content: string; readonly path: string; readonly sessionId: string }
export interface AcpTerminalEnvVar { readonly name: string; readonly value: string }
export interface AcpCreateTerminalRequest {
  readonly args?: readonly string[]; readonly command: string; readonly cwd?: string
  readonly env?: readonly AcpTerminalEnvVar[]; readonly outputByteLimit?: number; readonly sessionId: string
}
export interface AcpCreateTerminalResponse { readonly terminalId: string }
export interface AcpTerminalIdRequest { readonly sessionId: string; readonly terminalId: string }
export interface AcpTerminalExitStatus { readonly exitCode?: number | null; readonly signal?: string | null }
export interface AcpTerminalOutputResponse { readonly exitStatus?: AcpTerminalExitStatus; readonly output: string; readonly truncated: boolean }
export type AcpWaitForTerminalExitResponse = AcpTerminalExitStatus

export type AcpElicitationFieldType = 'string' | 'number' | 'integer' | 'boolean' | 'array'
export interface AcpElicitationOption { readonly const: string; readonly title: string }

export interface AcpElicitationField {
  readonly default?: unknown; readonly description?: string; readonly enum?: readonly string[]; readonly enumNames?: readonly string[]
  readonly format?: string
  readonly items?: { readonly anyOf?: readonly AcpElicitationOption[]; readonly enum?: readonly string[]; readonly oneOf?: readonly AcpElicitationOption[]; readonly type?: string }
  readonly key: string; readonly maxItems?: number; readonly maxLength?: number; readonly maximum?: number
  readonly minItems?: number; readonly minLength?: number; readonly minimum?: number
  readonly oneOf?: readonly AcpElicitationOption[]; readonly pattern?: string; readonly required: boolean
  readonly title?: string; readonly type: AcpElicitationFieldType
}

export interface AcpElicitationRequest {
  readonly elicitationId?: string; readonly fields: readonly AcpElicitationField[]; readonly message: string
  readonly mode: 'form' | 'url' | string; readonly rawParams: Readonly<Record<string, unknown>>
  readonly requestedSchema?: Readonly<Record<string, unknown>>; readonly sessionId: string
  readonly toolCallId?: string; readonly url?: string
}

export interface AcpElicitationResponse { readonly action: 'accept' | 'decline' | 'cancel'; readonly content?: Readonly<Record<string, unknown>> }

export interface AcpClientHostHandlers {
  readonly createElicitation?: (request: AcpElicitationRequest) => Promise<AcpElicitationResponse> | AcpElicitationResponse
  readonly createTerminal?: (request: AcpCreateTerminalRequest) => Promise<AcpCreateTerminalResponse> | AcpCreateTerminalResponse
  readonly getTerminalOutput?: (request: AcpTerminalIdRequest) => Promise<AcpTerminalOutputResponse> | AcpTerminalOutputResponse
  readonly killTerminal?: (request: AcpTerminalIdRequest) => Promise<void> | void
  readonly readTextFile?: (request: AcpReadTextFileRequest) => Promise<{ readonly content: string }> | { readonly content: string }
  readonly releaseTerminal?: (request: AcpTerminalIdRequest) => Promise<void> | void
  readonly requestPermission?: (request: AcpClientPermissionRequest) => Promise<AcpClientPermissionResponse> | AcpClientPermissionResponse
  readonly waitForTerminalExit?: (request: AcpTerminalIdRequest) => Promise<AcpWaitForTerminalExitResponse> | AcpWaitForTerminalExitResponse
  readonly writeTextFile?: (request: AcpWriteTextFileRequest) => Promise<void> | void
}

export interface AcpSpawnedProcess {
  readonly closeStdin?: () => void
  readonly exited: Promise<number | null>
  readonly kill: (signal?: NodeJS.Signals | number) => void
  readonly pid?: number
  readonly stderr?: ReadableStream<Uint8Array> | null
  readonly stdout: ReadableStream<Uint8Array>
  readonly writeLine: (line: string) => void | Promise<void>
}

export type AcpProcessSpawner = (
  command: string,
  args: readonly string[],
  options: { readonly cwd?: string; readonly env?: Readonly<Record<string, string | undefined>> },
) => AcpSpawnedProcess

export interface AcpInitializeParams {
  readonly clientCapabilities?: Readonly<Record<string, unknown>>
  readonly clientInfo?: { readonly name: string; readonly title?: string; readonly version: string }
  readonly protocolVersion?: number
}

export interface AcpInitializeResult {
  readonly agentCapabilities: Readonly<Record<string, unknown>>
  readonly agentInfo?: { readonly name?: string; readonly title?: string; readonly version?: string }
  readonly authMethods: readonly AcpAuthMethod[]
  readonly capabilitiesMeta?: Readonly<Record<string, unknown>>
  readonly mcpCapabilities: AcpMcpCapabilities
  readonly promptCapabilities: AcpPromptCapabilities
  readonly protocolVersion: number | string
  readonly raw: Readonly<Record<string, unknown>>
  readonly sessionCapabilities: AcpSessionCapabilities
  readonly supportsLoadSession: boolean
}

export interface AcpNewSessionParams {
  readonly additionalDirectories?: readonly string[]; readonly cwd: string
  readonly mcpServers?: readonly Readonly<Record<string, unknown>>[]
}
export interface AcpNewSessionResult {
  readonly configOptions?: readonly unknown[]; readonly models?: unknown; readonly modes?: unknown
  readonly raw: Readonly<Record<string, unknown>>; readonly sessionId: string
}
export interface AcpLoadSessionParams extends AcpNewSessionParams { readonly sessionId: string }
export type AcpLoadSessionResult = AcpNewSessionResult
export type AcpResumeSessionParams = AcpLoadSessionParams
export type AcpResumeSessionResult = AcpNewSessionResult
export type AcpForkSessionParams = AcpLoadSessionParams
export type AcpForkSessionResult = AcpNewSessionResult

export interface AcpListedSession {
  readonly cwd?: string; readonly meta?: Readonly<Record<string, unknown>>; readonly sessionId: string
  readonly title?: string; readonly updatedAt?: string
}
export interface AcpListSessionsParams { readonly cursor?: string; readonly cwd?: string }
export interface AcpListSessionsResult { readonly nextCursor?: string; readonly raw: Readonly<Record<string, unknown>>; readonly sessions: readonly AcpListedSession[] }
export interface AcpSetModelParams { readonly configId?: string; readonly modelId: string; readonly sessionId: string }
export interface AcpSetModeParams { readonly configId?: string; readonly modeId: string; readonly sessionId: string }
export interface AcpSetConfigOptionParams { readonly configId: string; readonly sessionId: string; readonly type?: 'boolean' | 'select' | string; readonly value: string | boolean }

/** Typed JSON-RPC 2.0 error returned by an external ACP agent. */
export class AcpRpcError extends Error {
  readonly code: number
  readonly data?: unknown
  readonly method: string

  constructor(method: string, code: number, message: string, data?: unknown) {
    const detail = formatAcpRpcErrorData(data, message)
    super(`ACP RPC "${method}" error (${code}): ${message}${detail ? ` — ${detail}` : ''}`)
    this.name = 'AcpRpcError'
    this.code = code
    this.method = method
    if (data !== undefined) this.data = data
  }
}

export interface AcpPromptParams {
  readonly cancelGraceMs?: number; readonly content?: readonly AcpPromptContentBlock[]
  readonly onEvent?: (event: AcpClientEvent) => void; readonly sessionId: string
  readonly signal?: AbortSignal; readonly text: string
}
export interface AcpPromptResult { readonly raw: Readonly<Record<string, unknown>>; readonly stopReason: string; readonly usage?: AcpPromptUsage }

export interface AcpStdioClientOptions {
  readonly args?: readonly string[]; readonly command: string; readonly cwd?: string
  readonly env?: Readonly<Record<string, string | undefined>>; readonly handlers?: AcpClientHostHandlers
  readonly onEvent?: (event: AcpClientEvent) => void; readonly requestTimeoutMs?: number
  readonly spawn?: AcpProcessSpawner; readonly transport?: AcpSpawnedProcess
}

interface PendingRpc { readonly method: string; readonly reject: (error: Error) => void; readonly resolve: (result: unknown) => void; readonly timer: ReturnType<typeof setTimeout> | undefined }

const DEFAULT_RPC_TIMEOUT_MS = 120_000
const DISPOSE_EOF_WAIT_MS = 600
const DISPOSE_EXIT_WAIT_MS = 1_500
const DISPOSE_KILL_WAIT_MS = 300
const DEFAULT_CANCEL_GRACE_MS = 500
const STDERR_EXIT_DRAIN_WAIT_MS = 50

/** Generic bidirectional ACP stdio JSON-RPC 2.0 client. */
export class AcpStdioClient {
  private readonly command: string
  private readonly args: readonly string[]
  private readonly cwd: string | undefined
  private readonly env: Readonly<Record<string, string | undefined>> | undefined
  private readonly requestTimeoutMs: number
  private readonly spawner: AcpProcessSpawner | undefined
  private readonly injectedTransport: AcpSpawnedProcess | undefined
  private handlers: AcpClientHostHandlers
  private readonly listeners = new Set<(event: AcpClientEvent) => void>()
  private readonly promptListeners = new Map<string, Set<(event: AcpClientEvent) => void>>()
  private readonly activePromptCounts = new Map<string, number>()
  private readonly pending = new Map<number, PendingRpc>()
  private readonly settledSessions = new Set<string>()
  private readonly pendingCancels = new Map<string, Promise<void>>()
  private readonly stderrTail: string[] = []
  private proc: AcpSpawnedProcess | undefined
  private stdoutReader: ReadableStreamDefaultReader<Uint8Array> | undefined
  private stderrReader: ReadableStreamDefaultReader<Uint8Array> | undefined
  private stdoutTask: Promise<void> | undefined
  private stderrTask: Promise<void> | undefined
  private writeQueue: Promise<void> = Promise.resolve()
  private nextId = 1
  private disposed = false
  private started = false
  private exited = false
  private lastInitializeResult: AcpInitializeResult | undefined

  constructor(options: AcpStdioClientOptions) {
    this.command = options.command
    this.args = [...(options.args ?? [])]
    this.cwd = options.cwd
    this.env = options.env
    this.handlers = options.handlers ?? {}
    this.requestTimeoutMs = options.requestTimeoutMs ?? DEFAULT_RPC_TIMEOUT_MS
    this.spawner = options.spawn
    this.injectedTransport = options.transport
    if (options.onEvent) this.listeners.add(options.onEvent)
  }

  setHandlers(handlers: AcpClientHostHandlers): void { this.handlers = handlers }
  get pid(): number | undefined { return this.proc?.pid }
  activePromptCount(sessionId: string): number { return this.activePromptCounts.get(sessionId) ?? 0 }
  get recentStderr(): string { return this.stderrTail.join('\n').trim() }
  get isDisposed(): boolean { return this.disposed }
  get hasExited(): boolean { return this.exited }
  get initializeResult(): AcpInitializeResult | undefined { return this.lastInitializeResult }

  onEvent(listener: (event: AcpClientEvent) => void): () => void {
    this.listeners.add(listener)
    return () => { this.listeners.delete(listener) }
  }

  subscribeSession(sessionId: string, listener: (event: AcpClientEvent) => void): () => void {
    let set = this.promptListeners.get(sessionId)
    if (!set) { set = new Set(); this.promptListeners.set(sessionId, set) }
    set.add(listener)
    return () => {
      const cur = this.promptListeners.get(sessionId)
      if (!cur) return
      cur.delete(listener)
      if (cur.size === 0) this.promptListeners.delete(sessionId)
    }
  }

  start(): void {
    if (this.disposed) throw new Error('ACP client has been disposed')
    if (this.started) return
    this.started = true
    const spawnOpts = { ...(this.cwd !== undefined ? { cwd: this.cwd } : {}), ...(this.env !== undefined ? { env: this.env } : {}) }
    const proc = this.injectedTransport ?? (this.spawner ?? spawnBunAcpProcess)(this.command, this.args, spawnOpts)
    this.proc = proc
    this.stdoutTask = this.readStdout(proc.stdout)
    if (proc.stderr) this.stderrTask = this.readStderr(proc.stderr)
    const drainStderr = () => (!this.disposed && this.stderrTask ? raceWithUnrefTimeout(this.stderrTask.catch(() => undefined), STDERR_EXIT_DRAIN_WAIT_MS) : Promise.resolve())
    void proc.exited.then(
      async code => {
        this.exited = true
        await drainStderr()
        this.emit({ type: 'exit', code, signal: null })
        if (!this.disposed && this.pending.size > 0) {
          const detail = this.recentStderr ? `: ${this.recentStderr}` : ''
          this.rejectAllPending(new Error(`ACP agent "${this.command}" exited unexpectedly (code ${code ?? 'unknown'})${detail}`))
        }
      },
      async error => {
        this.exited = true
        await drainStderr()
        if (!this.disposed) {
          this.emit({ type: 'error', message: errorMessage(error) })
          this.rejectAllPending(new Error(`ACP agent "${this.command}" failed: ${errorMessage(error)}`))
        }
      },
    )
  }

  async initialize(params: AcpInitializeParams = {}): Promise<AcpInitializeResult> {
    this.start()
    const payload = {
      protocolVersion: params.protocolVersion ?? 2,
      clientInfo: params.clientInfo ?? { name: 'xerxes-agents', title: 'Xerxes Agents', version: XERXES_VERSION },
      clientCapabilities: params.clientCapabilities ?? {
        fs: { readTextFile: Boolean(this.handlers.readTextFile), writeTextFile: Boolean(this.handlers.writeTextFile) },
        terminal: Boolean(this.handlers.createTerminal),
        session: { configOptions: { boolean: {} }, notices: {}, compaction: {} },
        auth: { terminal: true },
        ...(this.handlers.createElicitation ? { elicitation: { form: {}, url: {} } } : {}),
      },
    }
    const raw = asRecord(await this.call('initialize', payload)) ?? {}
    const agentCapabilities = asRecord(raw.agentCapabilities) ?? asRecord(raw.capabilities) ?? {}
    const rawInfo = asRecord(raw.agentInfo)
    const agentInfo = rawInfo
      ? {
          ...(typeof rawInfo.name === 'string' ? { name: rawInfo.name } : {}),
          ...(typeof rawInfo.title === 'string' ? { title: rawInfo.title } : {}),
          ...(typeof rawInfo.version === 'string' ? { version: rawInfo.version } : {}),
        }
      : typeof raw.server_name === 'string' ? { name: raw.server_name } : undefined
    const protocolVersion = typeof raw.protocolVersion === 'number' || typeof raw.protocolVersion === 'string'
      ? raw.protocolVersion
      : typeof agentCapabilities.protocol_version === 'string' ? agentCapabilities.protocol_version : 1
    const supportsLoadSession = agentCapabilities.loadSession === true || agentCapabilities.load_session === true
    const rawPrompt = asRecord(agentCapabilities.promptCapabilities) ?? asRecord(agentCapabilities.prompt_capabilities) ?? {}
    const rawSess = asRecord(agentCapabilities.sessionCapabilities) ?? asRecord(agentCapabilities.session_capabilities) ?? {}
    const rawMcp = asRecord(agentCapabilities.mcpCapabilities) ?? asRecord(agentCapabilities.mcp_capabilities) ?? {}
    const hasCap = (v: unknown): boolean => v !== undefined && v !== false && v !== null
    const capabilitiesMeta = readMeta(agentCapabilities)
    const initResult: AcpInitializeResult = {
      protocolVersion, agentCapabilities,
      ...(agentInfo ? { agentInfo } : {}),
      authMethods: parseAuthMethods(raw.authMethods ?? raw.auth_methods),
      ...(capabilitiesMeta ? { capabilitiesMeta } : {}),
      mcpCapabilities: { http: rawMcp.http === true, sse: rawMcp.sse === true },
      promptCapabilities: { image: rawPrompt.image === true, audio: rawPrompt.audio === true, embeddedContext: rawPrompt.embeddedContext === true || rawPrompt.embedded_context === true },
      sessionCapabilities: {
        resume: hasCap(rawSess.resume), close: hasCap(rawSess.close), fork: hasCap(rawSess.fork),
        load: supportsLoadSession || hasCap(rawSess.load), list: hasCap(rawSess.list),
        additionalDirectories: hasCap(rawSess.additionalDirectories) || hasCap(rawSess.additional_directories),
      },
      supportsLoadSession, raw,
    }
    this.lastInitializeResult = initResult
    return initResult
  }

  async authenticate(methodId: string): Promise<Record<string, unknown>> {
    this.start()
    const targetId = methodId.trim()
    if (!targetId) throw new Error('ACP authenticate requires a non-empty methodId')
    const known = this.lastInitializeResult?.authMethods.find(item => item.id === targetId)
    if (known?.type === 'terminal' || isAcpRecord(known?.meta?.['terminal-auth'])) {
      throw new Error(`ACP auth method "${targetId}" is a terminal auth method and must be run in an interactive terminal, not via authenticate()`)
    }
    return asRecord(await this.call('authenticate', { methodId: targetId })) ?? {}
  }

  newSession(params: AcpNewSessionParams): Promise<AcpNewSessionResult> { return this.sessionLifecycleRpc('session/new', params, true) }
  loadSession(params: AcpLoadSessionParams): Promise<AcpLoadSessionResult> { return this.sessionLifecycleRpc('session/load', params, false) }
  resumeSession(params: AcpResumeSessionParams): Promise<AcpResumeSessionResult> { return this.sessionLifecycleRpc('session/resume', params, false) }
  forkSession(params: AcpForkSessionParams): Promise<AcpForkSessionResult> { return this.sessionLifecycleRpc('session/fork', params, true) }

  private async sessionLifecycleRpc(
    method: 'session/new' | 'session/load' | 'session/resume' | 'session/fork',
    params: AcpNewSessionParams & { readonly sessionId?: string },
    requireReturnedId: boolean,
  ): Promise<AcpNewSessionResult> {
    this.start()
    const raw = asRecord(await this.call(method, {
      ...(params.sessionId !== undefined ? { sessionId: params.sessionId } : {}),
      cwd: params.cwd,
      mcpServers: params.mcpServers ?? [],
      ...(params.additionalDirectories?.length ? { additionalDirectories: params.additionalDirectories } : {}),
    })) ?? {}
    const sessionId = readStr(raw, 'sessionId', 'session_id') || (requireReturnedId ? '' : (params.sessionId ?? ''))
    if (!sessionId) throw new Error(`ACP agent ${method} response did not include a sessionId`)
    const configOptions = readArr(raw, 'configOptions', 'config_options')
    return {
      sessionId,
      ...(configOptions !== undefined ? { configOptions } : {}),
      ...(raw.models !== undefined ? { models: raw.models } : {}),
      ...(raw.modes !== undefined ? { modes: raw.modes } : {}),
      raw,
    }
  }

  async listSessions(params: AcpListSessionsParams = {}): Promise<AcpListSessionsResult> {
    this.start()
    const raw = asRecord(await this.call('session/list', {
      ...(params.cwd ? { cwd: params.cwd } : {}),
      ...(params.cursor ? { cursor: params.cursor } : {}),
    })) ?? {}
    const sessions: AcpListedSession[] = []
    for (const item of Array.isArray(raw.sessions) ? raw.sessions : []) {
      if (!isAcpRecord(item)) continue
      const sessionId = readStr(item, 'sessionId', 'session_id', 'id')
      if (!sessionId) continue
      const cwd = readOptStr(item, 'cwd'), title = readOptStr(item, 'title')
      const updatedAt = readOptStr(item, 'updatedAt', 'updated_at'), meta = readMeta(item)
      sessions.push({ sessionId, ...(cwd ? { cwd } : {}), ...(title ? { title } : {}), ...(updatedAt ? { updatedAt } : {}), ...(meta ? { meta } : {}) })
    }
    const nextCursor = readOptStr(raw, 'nextCursor', 'next_cursor')
    return { sessions, ...(nextCursor ? { nextCursor } : {}), raw }
  }

  async closeSession(sessionId: string, timeoutMs = 500): Promise<void> {
    if (this.disposed || !this.started || this.exited) return
    await this.call('session/close', { sessionId }, timeoutMs)
  }

  async setConfigOption(params: AcpSetConfigOptionParams): Promise<Record<string, unknown>> {
    this.start()
    const isBoolean = typeof params.value === 'boolean' || params.type === 'boolean'
    const value = isBoolean ? (typeof params.value === 'boolean' ? params.value : params.value.trim().toLowerCase() === 'true') : String(params.value)
    return asRecord(await this.call('session/set_config_option', {
      sessionId: params.sessionId, configId: params.configId, ...(isBoolean ? { type: 'boolean' } : {}), value,
    })) ?? {}
  }

  setModel(params: AcpSetModelParams): Promise<Record<string, unknown>> {
    return this.setSessionSetting(params.sessionId, 'session/set_model', 'modelId', 'model', params.modelId, params.configId)
  }
  setMode(params: AcpSetModeParams): Promise<Record<string, unknown>> {
    return this.setSessionSetting(params.sessionId, 'session/set_mode', 'modeId', 'mode', params.modeId, params.configId)
  }

  private async setSessionSetting(
    sessionId: string, directMethod: string, directField: string, defaultConfigId: string, value: string, configId?: string,
  ): Promise<Record<string, unknown>> {
    this.start()
    const cid = configId?.trim()
    const callConfig = (id: string) => this.call('session/set_config_option', { sessionId, configId: id, value })
    const callDirect = () => this.call(directMethod, { sessionId, [directField]: value })
    let rawResult: unknown
    try { rawResult = cid ? await callConfig(cid) : await callDirect() }
    catch (err) {
      if (!isMethodNotFoundError(err)) throw err
      rawResult = cid ? await callDirect() : await callConfig(defaultConfigId)
    }
    return asRecord(rawResult) ?? {}
  }

  async prompt(params: AcpPromptParams): Promise<AcpPromptResult> {
    this.start()
    if (params.signal?.aborted) throw new Error('ACP prompt aborted before start')
    const inflightCancel = this.pendingCancels.get(params.sessionId)
    if (inflightCancel) {
      await inflightCancel.catch(() => undefined)
      if (params.signal?.aborted) throw new Error('ACP prompt aborted before start')
    }
    this.settledSessions.delete(params.sessionId)
    this.activePromptCounts.set(params.sessionId, (this.activePromptCounts.get(params.sessionId) ?? 0) + 1)
    const unsubscribe = params.onEvent ? this.subscribeSession(params.sessionId, params.onEvent) : undefined
    const promptBlocks: readonly AcpPromptContentBlock[] = params.content?.length ? params.content : [{ type: 'text', text: params.text }]
    const { id: rpcId, promise: rpcPromise } = this.callWithId('session/prompt', { sessionId: params.sessionId, prompt: promptBlocks }, 0)

    const cancelGraceMs = Math.max(0, params.cancelGraceMs ?? DEFAULT_CANCEL_GRACE_MS)
    let onAbort: (() => void) | undefined, graceTimer: ReturnType<typeof setTimeout> | undefined
    const abortPromise = params.signal ? new Promise<never>((_resolve, reject) => {
      onAbort = () => {
        void this.cancel(params.sessionId).catch(() => undefined)
        const forceCancel = () => {
          const p = this.pending.get(rpcId)
          if (p) { this.pending.delete(rpcId); if (p.timer) clearTimeout(p.timer) }
          reject(new Error('ACP prompt cancelled'))
        }
        if (cancelGraceMs === 0) { forceCancel(); return }
        graceTimer = setTimeout(forceCancel, cancelGraceMs)
        graceTimer.unref?.()
      }
      params.signal!.addEventListener('abort', onAbort, { once: true })
    }) : undefined

    try {
      const raw = asRecord(abortPromise ? await Promise.race([rpcPromise, abortPromise]) : await rpcPromise) ?? {}
      const usage = parsePromptUsage(raw.usage)
      return { stopReason: readStr(raw, 'stopReason', 'stop_reason') || 'end_turn', raw, ...(usage ? { usage } : {}) }
    } finally {
      if (graceTimer !== undefined) clearTimeout(graceTimer)
      const remaining = Math.max(0, (this.activePromptCounts.get(params.sessionId) ?? 1) - 1)
      if (remaining === 0) { this.activePromptCounts.delete(params.sessionId); this.settledSessions.add(params.sessionId) }
      else this.activePromptCounts.set(params.sessionId, remaining)
      unsubscribe?.()
      if (params.signal && onAbort) params.signal.removeEventListener('abort', onAbort)
    }
  }

  async cancel(sessionId: string): Promise<void> {
    if (this.disposed || !this.started) return
    const tracked = this.sendFrame({ jsonrpc: '2.0', method: 'session/cancel', params: { sessionId } }).finally(() => {
      if (this.pendingCancels.get(sessionId) === tracked) this.pendingCancels.delete(sessionId)
    })
    this.pendingCancels.set(sessionId, tracked)
    await tracked
  }

  async dispose(): Promise<void> {
    if (this.disposed) return
    this.disposed = true
    this.promptListeners.clear(); this.activePromptCounts.clear()
    this.settledSessions.clear(); this.pendingCancels.clear()
    this.rejectAllPending(new Error('ACP client disposed'))
    const proc = this.proc
    this.proc = undefined
    if (proc) {
      if (proc.closeStdin && !this.exited) {
        try { proc.closeStdin() } catch { /* ignore */ }
        await raceWithUnrefTimeout(proc.exited.catch(() => null), DISPOSE_EOF_WAIT_MS)
      }
      if (!this.exited) { try { proc.kill('SIGTERM') } catch { /* ignore */ } }
    }
    if (this.stdoutReader) await this.stdoutReader.cancel().catch(() => undefined)
    if (this.stderrReader) await this.stderrReader.cancel().catch(() => undefined)
    if (proc && !this.exited) {
      await raceWithUnrefTimeout(proc.exited.catch(() => null), DISPOSE_EXIT_WAIT_MS)
      if (!this.exited) {
        try { proc.kill('SIGKILL') } catch { /* ignore */ }
        await raceWithUnrefTimeout(proc.exited.catch(() => null), DISPOSE_KILL_WAIT_MS)
      }
    }
    await Promise.allSettled([this.stdoutTask ?? Promise.resolve(), this.stderrTask ?? Promise.resolve(), this.writeQueue])
  }

  private call(method: string, params: Readonly<Record<string, unknown>>, timeoutMs = this.requestTimeoutMs): Promise<unknown> {
    return this.callWithId(method, params, timeoutMs).promise
  }

  private callWithId(method: string, params: Readonly<Record<string, unknown>>, timeoutMs = this.requestTimeoutMs): { readonly id: number; readonly promise: Promise<unknown> } {
    const id = this.nextId++
    if (this.disposed) return { id, promise: Promise.reject(new Error('ACP client disposed')) }
    if (!this.proc) return { id, promise: Promise.reject(new Error('ACP client transport not started')) }
    const promise = new Promise<unknown>((resolve, reject) => {
      const timer = timeoutMs > 0
        ? setTimeout(() => { if (this.pending.delete(id)) reject(new Error(`ACP RPC "${method}" timed out after ${timeoutMs}ms`)) }, timeoutMs)
        : undefined
      timer?.unref?.()
      this.pending.set(id, { method, resolve, reject, timer })
      void this.sendFrame({ jsonrpc: '2.0', id, method, params }).catch(error => {
        const entry = this.pending.get(id)
        if (entry) {
          this.pending.delete(id)
          if (entry.timer) clearTimeout(entry.timer)
          reject(error instanceof Error ? error : new Error(errorMessage(error)))
        }
      })
    })
    return { id, promise }
  }

  private sendFrame(frame: unknown): Promise<void> {
    const proc = this.proc
    if (!proc || this.disposed) return Promise.reject(new Error('ACP client is not connected'))
    const sent = this.writeQueue.then(() => proc.writeLine(`${JSON.stringify(frame)}\n`)).then(() => undefined)
    this.writeQueue = sent.catch(() => undefined)
    return sent
  }

  private rejectAllPending(error: Error): void {
    for (const [id, entry] of this.pending) {
      this.pending.delete(id)
      if (entry.timer) clearTimeout(entry.timer)
      entry.reject(error)
    }
  }

  private async readStdout(stream: ReadableStream<Uint8Array>): Promise<void> {
    try {
      await readStreamLines(stream, line => this.handleInboundLine(line), {
        maxLineBytes: MAX_ACP_FRAME_BYTES,
        onOversize: () => { this.emit({ type: 'error', message: `ACP frame exceeded maximum size of ${MAX_ACP_FRAME_BYTES} bytes` }) },
        onReader: r => { this.stdoutReader = r },
        shouldStop: () => this.disposed,
      })
    } catch (error) {
      if (!this.disposed) this.emit({ type: 'error', message: errorMessage(error) })
    }
  }

  private async readStderr(stream: ReadableStream<Uint8Array>): Promise<void> {
    try {
      await readStreamLines(stream, line => {
        this.stderrTail.push(line)
        if (this.stderrTail.length > 50) this.stderrTail.shift()
        this.emit({ type: 'stderr', text: line })
      }, { onReader: r => { this.stderrReader = r }, shouldStop: () => this.disposed })
    } catch { /* ignore stderr cancel during dispose */ }
  }

  private handleInboundLine(line: string): void {
    let parsed: unknown
    try { parsed = JSON.parse(line) as unknown } catch { return }
    if (!isAcpRecord(parsed)) return
    const hasMethod = typeof parsed.method === 'string'
    const hasId = Object.hasOwn(parsed, 'id') && parsed.id !== undefined

    if (!hasMethod && hasId && typeof parsed.id === 'number') {
      const pending = this.pending.get(parsed.id)
      if (!pending) return
      this.pending.delete(parsed.id)
      if (pending.timer) clearTimeout(pending.timer)
      if (isAcpRecord(parsed.error)) {
        const message = typeof parsed.error.message === 'string' ? parsed.error.message : `ACP RPC "${pending.method}" failed`
        pending.reject(new AcpRpcError(pending.method, typeof parsed.error.code === 'number' ? parsed.error.code : -32000, message, parsed.error.data))
      } else pending.resolve(parsed.result)
      return
    }
    const params = asRecord(parsed.params) ?? {}
    if (hasMethod && hasId && isAcpJsonRpcId(parsed.id)) { void this.handleAgentRequest(parsed.id, parsed.method as string, params); return }
    if (hasMethod) this.handleAgentNotification(parsed.method as string, params)
  }

  private async requireHandler<T>(id: AcpJsonRpcId, method: string, handler: T | undefined): Promise<T | undefined> {
    if (handler) return handler
    await this.sendFrame(acpJsonRpcFailure(id, ACP_JSON_RPC_ERRORS.methodNotFound, `${method} handler is not configured on this ACP client`))
    return undefined
  }

  private async handleAgentRequest(id: AcpJsonRpcId, method: string, params: Readonly<Record<string, unknown>>): Promise<void> {
    try {
      switch (method) {
        case 'session/request_permission':
          await this.sendFrame(acpJsonRpcSuccess(id, formatPermissionRpcResult(await this.resolvePermission(parsePermissionRequest(params)))))
          return
        case 'elicitation/create': {
          if (!(await this.requireHandler(id, method, this.handlers.createElicitation))) return
          const req = parseElicitationRequest(params)
          await this.sendFrame(acpJsonRpcSuccess(id, formatElicitationRpcResult(await this.resolveElicitation(req), req.mode)))
          return
        }
        case 'fs/read_text_file': {
          const fn = await this.requireHandler(id, method, this.handlers.readTextFile)
          if (!fn) return
          const res = await fn({
            sessionId: readStr(params, 'sessionId', 'session_id'), path: readStr(params, 'path'),
            ...(typeof params.line === 'number' ? { line: params.line } : {}),
            ...(typeof params.limit === 'number' ? { limit: params.limit } : {}),
          })
          await this.sendFrame(acpJsonRpcSuccess(id, { content: res.content }))
          return
        }
        case 'fs/write_text_file': {
          const fn = await this.requireHandler(id, method, this.handlers.writeTextFile)
          if (!fn) return
          await fn({ sessionId: readStr(params, 'sessionId', 'session_id'), path: readStr(params, 'path'), content: typeof params.content === 'string' ? params.content : '' })
          await this.sendFrame(acpJsonRpcSuccess(id, {}))
          return
        }
        case 'terminal/create': {
          const fn = await this.requireHandler(id, method, this.handlers.createTerminal)
          if (!fn) return
          await this.sendFrame(acpJsonRpcSuccess(id, { terminalId: (await fn(parseCreateTerminalRequest(params))).terminalId }))
          return
        }
        case 'terminal/output': {
          const fn = await this.requireHandler(id, method, this.handlers.getTerminalOutput)
          if (!fn) return
          const res = await fn(parseTerminalIdRequest(params))
          await this.sendFrame(acpJsonRpcSuccess(id, { output: res.output, truncated: res.truncated, ...(res.exitStatus ? { exitStatus: res.exitStatus } : {}) }))
          return
        }
        case 'terminal/wait_for_exit': {
          const fn = await this.requireHandler(id, method, this.handlers.waitForTerminalExit)
          if (!fn) return
          const res = await fn(parseTerminalIdRequest(params))
          await this.sendFrame(acpJsonRpcSuccess(id, {
            ...(res.exitCode !== undefined ? { exitCode: res.exitCode } : {}),
            ...(res.signal !== undefined ? { signal: res.signal } : {}),
          }))
          return
        }
        case 'terminal/kill': {
          const fn = await this.requireHandler(id, method, this.handlers.killTerminal)
          if (!fn) return
          await fn(parseTerminalIdRequest(params))
          await this.sendFrame(acpJsonRpcSuccess(id, {}))
          return
        }
        case 'terminal/release': {
          const fn = await this.requireHandler(id, method, this.handlers.releaseTerminal)
          if (!fn) return
          await fn(parseTerminalIdRequest(params))
          await this.sendFrame(acpJsonRpcSuccess(id, {}))
          return
        }
        default:
          await this.sendFrame(acpJsonRpcFailure(id, ACP_JSON_RPC_ERRORS.methodNotFound, `ACP client does not implement method "${method}"`))
      }
    } catch (error) {
      await this.sendFrame(acpJsonRpcFailure(id, ACP_JSON_RPC_ERRORS.internalError, errorMessage(error))).catch(() => undefined)
    }
  }

  private async resolvePermission(request: AcpClientPermissionRequest): Promise<AcpClientPermissionResponse> {
    if (!this.handlers.requestPermission) return defaultDenyPermission(request)
    try {
      const d = await this.handlers.requestPermission(request)
      if ((d.outcome === 'selected' && d.optionId) || d.outcome === 'cancelled') return d
    } catch { /* fail closed */ }
    return defaultDenyPermission(request)
  }

  private async resolveElicitation(request: AcpElicitationRequest): Promise<AcpElicitationResponse> {
    if (!this.handlers.createElicitation) return { action: 'cancel' }
    try {
      const r = await this.handlers.createElicitation(request)
      if (r.action === 'accept' || r.action === 'decline' || r.action === 'cancel') return r
    } catch { /* fail closed */ }
    return { action: 'cancel' }
  }

  private handleAgentNotification(method: string, params: Readonly<Record<string, unknown>>): void {
    if (method === 'elicitation/complete' || method === 'elicitation_complete') {
      const elicitationId = readStr(params, 'elicitationId', 'elicitation_id')
      const sessionId = readOptStr(params, 'sessionId', 'session_id')
      if (elicitationId) this.emit({ type: 'elicitation_complete', elicitationId, ...(sessionId ? { sessionId } : {}) }, sessionId)
      return
    }
    if (method !== 'session/update' && method !== 'session_update') return
    const sessionId = readStr(params, 'sessionId', 'session_id')
    const rawUpdate = asRecord(params.update) ?? asRecord(params.event) ?? params
    for (const ev of normalizeAcpSessionUpdate(sessionId, rawUpdate, sessionId !== '' && this.settledSessions.has(sessionId))) this.emit(ev, sessionId)
  }

  private emit(event: AcpClientEvent, sessionId?: string): void {
    const notify = (set: Iterable<(e: AcpClientEvent) => void>) => { for (const fn of set) { try { fn(event) } catch { /* isolate */ } } }
    if (sessionId) { const scoped = this.promptListeners.get(sessionId); if (scoped) notify(scoped) }
    notify(this.listeners)
  }
}

/** Normalize an incoming ACP `session/update` payload into zero or more {@link AcpClientEvent} values. */
export function normalizeAcpSessionUpdate(
  sessionId: string,
  update: Readonly<Record<string, unknown>>,
  isPostSettle = false,
): AcpClientEvent[] {
  const events: AcpClientEvent[] = []
  const kind = readStr(update, 'sessionUpdate', 'type', 'kind')
  const meta = readMeta(update)

  switch (kind) {
    case 'agent_message_chunk': case 'text_delta': case 'text': {
      const text = extractAcpContentText(update.content) || readStr(update, 'delta', 'text')
      const contentBlocks = extractAcpContentBlocks(update.content)
      const hasNonText = contentBlocks.some(b => b.type !== 'text')
      if (text || hasNonText) {
        events.push({ type: 'text_delta', sessionId, text, ...(hasNonText ? { contentBlocks } : {}), ...(meta ? { meta } : {}) })
        if (isPostSettle && text) events.push({ type: 'continuation', sessionId, text, rawUpdate: update })
      }
      return events
    }
    case 'agent_thought_chunk': case 'thinking_delta': case 'thinking': {
      const text = extractAcpContentText(update.content) || readStr(update, 'delta', 'text', 'think')
      if (text) events.push({ type: 'thought_delta', sessionId, text })
      return events
    }
    case 'tool_call': case 'tool_start': {
      const toolCallId = readStr(update, 'toolCallId', 'tool_call_id', 'id') || crypto.randomUUID()
      const title = readOptStr(update, 'title'), toolKind = readOptStr(update, 'kind')
      const name = readStr(update, 'name', 'toolName', 'tool_name') || title || toolKind || 'tool'
      const status = readStr(update, 'status') || 'in_progress'
      const rawInput = update.rawInput ?? update.inputs ?? update.arguments
      const diffs = extractAcpToolDiffs(update.content), diff = diffs[0]
      const contentBlocks = extractAcpContentBlocks(update.content)
      const content = extractAcpToolContent(update.content) || undefined
      const locations = extractAcpToolLocations(update.locations)
      events.push({
        type: 'tool_call', sessionId, toolCallId, name, status,
        ...(title ? { title } : {}), ...(toolKind ? { kind: toolKind } : {}),
        ...(rawInput !== undefined ? { rawInput } : {}), ...(content !== undefined ? { content } : {}),
        ...(diff ? { diff } : {}), ...(diffs.length ? { diffs } : {}),
        ...(contentBlocks.length ? { contentBlocks } : {}), ...(locations?.length ? { locations } : {}),
        ...(meta ? { meta } : {}),
      })
      return events
    }
    case 'tool_call_update': case 'tool_end': {
      const toolCallId = readStr(update, 'toolCallId', 'tool_call_id', 'id') || 'tool'
      const title = readOptStr(update, 'title'), toolKind = readOptStr(update, 'kind')
      const name = readStr(update, 'name', 'toolName', 'tool_name') || title || undefined
      const status = readStr(update, 'status') || (kind === 'tool_end' ? 'completed' : undefined)
      const rawInput = update.rawInput ?? update.inputs, rawOutput = update.rawOutput ?? update.result
      const diffs = extractAcpToolDiffs(update.content), diff = diffs[0]
      const contentBlocks = extractAcpContentBlocks(update.content)
      const locations = extractAcpToolLocations(update.locations)
      const content = extractAcpToolContent(update.content) || stringifyOutput(rawOutput) || undefined
      const st = status?.toLowerCase()
      const isError = st === 'failed' || st === 'error' || st === 'rejected' || st === 'denied' || update.isError === true || update.is_error === true || update.permitted === false
      const permissionDenied = update.permitted === false || st === 'rejected' || st === 'denied'
        || (isError && /\b(?:permission\s+denied|denied\s+by\s+user|user\s+rejected|rejected\s+by\s+user|not\s+permitted)\b/i.test(content ?? ''))
      events.push({
        type: 'tool_call_update', sessionId, toolCallId,
        ...(name ? { name } : {}), ...(title ? { title } : {}), ...(toolKind ? { kind: toolKind } : {}),
        ...(status ? { status } : {}), ...(rawInput !== undefined ? { rawInput } : {}),
        ...(rawOutput !== undefined ? { rawOutput } : {}), ...(content !== undefined ? { content } : {}),
        ...(diff ? { diff } : {}), ...(diffs.length ? { diffs } : {}),
        ...(contentBlocks.length ? { contentBlocks } : {}), ...(locations?.length ? { locations } : {}),
        ...(isError ? { isError: true } : {}), ...(permissionDenied ? { permissionDenied: true } : {}),
        ...(meta ? { meta } : {}),
      })
      return events
    }
    case 'plan': case 'plan_update': case 'plan_removed': case 'plan_clear': {
      const planRec = kind === 'plan_update' ? asRecord(update.plan) : undefined
      const rawEntries = kind === 'plan' && Array.isArray(update.entries) ? update.entries
        : planRec && Array.isArray(planRec.entries) ? planRec.entries : []
      const entries: AcpPlanEntry[] = []
      for (const item of rawEntries) {
        if (!isAcpRecord(item)) continue
        const content = readStr(item, 'content', 'title', 'text')
        if (!content) continue
        const status = readOptStr(item, 'status'), priority = readOptStr(item, 'priority')
        entries.push({ content, ...(status ? { status } : {}), ...(priority ? { priority } : {}) })
      }
      if (!entries.length && planRec) {
        const fallback = readStr(planRec, 'content', 'uri')
        if (fallback) entries.push({ content: fallback, status: 'in_progress' })
      }
      events.push({ type: 'plan', sessionId, entries })
      return events
    }
    case 'compaction_update': case 'compaction_summary_chunk': {
      const cid = readStr(update, 'compactionId', 'compaction_id') || 'default'
      const rawMeta = asRecord(update._meta)
      if (kind === 'compaction_summary_chunk') {
        const text = extractAcpContentText(update.content) || readStr(update, 'delta', 'text')
        events.push({
          type: 'tool_call_update', sessionId, toolCallId: `acp-compaction:${cid}`,
          name: 'Compact context', title: 'Compact context', kind: 'think', status: 'in_progress',
          ...(text ? { content: text } : {}), ...(rawMeta ? { meta: rawMeta } : {}),
        })
        return events
      }
      const rawSt = readStr(update, 'status').toLowerCase()
      const status = rawSt === 'completed' ? 'completed' : rawSt === 'failed' || rawSt === 'cancelled' ? 'failed' : 'in_progress'
      const summaryBlocks = Array.isArray(update.summary) ? extractAcpContentBlocks(update.summary) : []
      const content = readStr(update, 'error') || (Array.isArray(update.summary) ? extractAcpContentText(update.summary) : '') || undefined
      events.push({
        type: 'tool_call_update', sessionId, toolCallId: `acp-compaction:${cid}`,
        name: 'Compact context', title: 'Compact context', kind: 'think', status,
        ...(content !== undefined ? { content } : {}), ...(summaryBlocks.length ? { contentBlocks: summaryBlocks } : {}),
        ...(status === 'failed' ? { isError: true } : {}), ...(rawMeta ? { meta: rawMeta } : {}),
      })
      return events
    }
    case 'notice': {
      const title = readStr(update, 'title').trim().slice(0, 1024)
      const description = readStr(update, 'description', 'message').trim().slice(0, 4096)
      const severity = readStr(update, 'severity', 'level').trim().slice(0, 64) || 'info'
      if (title || description) events.push({ type: 'notice', sessionId, severity, title: title || description, ...(title && description ? { description } : {}) })
      return events
    }
    case 'current_mode_update': case 'mode_update': {
      const modeId = readStr(update, 'currentModeId', 'current_mode_id', 'modeId', 'mode_id', 'mode')
      const modeName = readOptStr(update, 'currentModeName', 'current_mode_name', 'modeName', 'name')
      if (modeId) events.push({ type: 'mode_update', sessionId, modeId, ...(modeName ? { modeName } : {}) })
      return events
    }
    case 'current_model_update': case 'model_update': {
      const modelId = readStr(update, 'currentModelId', 'current_model_id', 'modelId', 'model_id', 'model')
      const modelName = readOptStr(update, 'currentModelName', 'current_model_name', 'modelName', 'name')
      if (modelId) events.push({ type: 'model_update', sessionId, modelId, ...(modelName ? { modelName } : {}) })
      return events
    }
    case 'config_option_update': case 'config_options_update': case 'session_config_update': {
      const configOptions = readArr(update, 'configOptions', 'config_options')
      const configId = readOptStr(update, 'configId', 'config_id', 'id')
      const value = readConfigValueField(update, 'value', 'currentValue', 'current_value')
      if (configOptions || (configId && value !== undefined)) {
        events.push({
          type: 'config_update', sessionId, rawUpdate: update,
          ...(configOptions ? { configOptions } : {}), ...(configId ? { configId } : {}), ...(value !== undefined ? { value } : {}),
        })
      }
      return events
    }
    case 'usage_update': {
      const contextUsed = readNonNegNum(update, 'used', 'contextUsed', 'context_used', 'contextTokens', 'context_tokens')
      const contextSize = readNonNegNum(update, 'size', 'contextSize', 'context_size', 'maxContext', 'max_context', 'contextLimit', 'context_limit')
      const nested = asRecord(update.usage) ?? update
      const base = parseUsageFields(nested, update)
      if (contextUsed !== undefined || contextSize !== undefined || base) {
        events.push({
          type: 'usage_update', sessionId,
          ...(contextUsed !== undefined ? { contextUsed } : {}),
          ...(contextSize !== undefined ? { contextSize } : {}),
          ...(base ?? {}),
        })
      }
      return events
    }
    case 'session_info_update': case 'session_info': {
      const title = readOptStr(update, 'title'), updatedAt = readOptStr(update, 'updatedAt', 'updated_at')
      if (title || updatedAt) events.push({ type: 'session_info', sessionId, ...(title ? { title } : {}), ...(updatedAt ? { updatedAt } : {}) })
      return events
    }
    case 'available_commands_update': {
      const commands: AcpAvailableCommand[] = []
      const seen = new Set<string>()
      for (const item of readArr(update, 'availableCommands', 'available_commands') ?? []) {
        if (!isAcpRecord(item)) continue
        const name = readStr(item, 'name').trim().replace(/^\/+/, '')
        const key = name.toLowerCase()
        if (!name || seen.has(key)) continue
        seen.add(key)
        const description = readOptStr(item, 'description')
        const inputRec = asRecord(item.input)
        const inputHint = (inputRec ? readStr(inputRec, 'hint', 'placeholder', 'description') : '') || readStr(item, 'inputHint', 'input_hint') || undefined
        const itemMeta = readMeta(item)
        const rawKind = (readStr(item, 'kind', 'type', 'category') || (itemMeta ? readStr(itemMeta, 'kind', 'type', 'category') : '')).toLowerCase()
        const metaPath = itemMeta ? readStr(itemMeta, 'path', 'skillPath', 'skill_path') : ''
        const cmdKind: 'command' | 'skill' | undefined = rawKind === 'skill' || rawKind === 'skills' || /(?:^|[/\\])skill\.md$/i.test(metaPath)
          ? 'skill' : rawKind === 'command' || rawKind === 'commands' ? 'command' : undefined
        const source = readStr(item, 'source') || (itemMeta ? readStr(itemMeta, 'source', 'origin') : '') || undefined
        commands.push({ name, ...(description ? { description } : {}), ...(inputHint ? { input_hint: inputHint } : {}), ...(cmdKind ? { kind: cmdKind } : {}), ...(source ? { source } : {}) })
      }
      events.push({ type: 'available_commands', sessionId, commands })
      return events
    }
    case 'user_message_chunk': {
      const text = extractAcpContentText(update.content) || readStr(update, 'delta', 'text')
      const contentBlocks = extractAcpContentBlocks(update.content)
      const hasNonText = contentBlocks.some(b => b.type !== 'text')
      if (text || hasNonText) events.push({ type: 'user_message_chunk', sessionId, text, ...(hasNonText ? { contentBlocks } : {}) })
      return events
    }
    case 'continuation': case 'post_settle': case 'agent_continuation': case 'continuation_chunk': {
      const text = extractAcpContentText(update.content) || readStr(update, 'delta', 'text')
      if (text) events.push({ type: 'text_delta', sessionId, text })
      events.push({ type: 'continuation', sessionId, ...(text ? { text } : {}), rawUpdate: update })
      return events
    }
    default:
      if (isPostSettle) events.push({ type: 'continuation', sessionId, rawUpdate: update })
      return events
  }
}

/** True when an ACP JSON-RPC error indicates the external agent requires user login. */
export function isAcpAuthRequiredError(error: unknown): boolean {
  if (error instanceof AcpRpcError) {
    if ((error.code === -32000 || error.code === 401) && /auth(?:entication)?\s+required|not\s+(?:signed|logged)\s+in|unauthenticated|unauthorized|login\s+required/i.test(error.message)) return true
    if (error.code === -32603 && /\bno browser is available here\b/i.test(error.message)) return true
    if (isAcpRecord(error.data) && error.data.authRequired === true) return true
  }
  return /\bauthentication\s+required\b|\bunauthenticated\b|\blogin\s+required\b|\bno browser is available here\b/i.test(errorMessage(error))
}

function parsePermissionRequest(params: Readonly<Record<string, unknown>>): AcpClientPermissionRequest {
  const sessionId = readStr(params, 'sessionId', 'session_id')
  const tc = asRecord(params.toolCall) ?? {}
  const toolCallId = readStr(tc, 'toolCallId', 'tool_call_id', 'id') || readStr(params, 'toolCallId', 'tool_call_id') || crypto.randomUUID()
  const title = readStr(tc, 'title') || readStr(params, 'title', 'description')
  const toolKind = readOptStr(tc, 'kind')
  const toolName = readStr(tc, 'name', 'toolName', 'tool_name') || readStr(params, 'toolName', 'tool_name') || title || toolKind || 'tool'
  const rawInput = tc.rawInput ?? params.rawInput ?? params.inputs
  const diffs = extractAcpToolDiffs(tc.content ?? params.content), diff = diffs[0]
  const locations = extractAcpToolLocations(tc.locations ?? params.locations)
  const meta = asRecord(tc._meta) ?? asRecord(params._meta)
  const options: AcpPermissionOption[] = []
  for (const item of Array.isArray(params.options) ? params.options : []) {
    if (!isAcpRecord(item)) continue
    const optionId = readStr(item, 'optionId', 'id')
    if (!optionId) continue
    const name = readStr(item, 'name', 'label') || optionId
    const kind = readOptStr(item, 'kind')
    const optMeta = asRecord(item._meta)
    const rawWarn = asRecord(optMeta?.['agy.security.warning'])
    const warnText = rawWarn ? (readStr(rawWarn, 'message') || readStr(rawWarn, 'title')).trim() : ''
    const warning = warnText ? (warnText.length > 512 ? `${warnText.slice(0, 509)}...` : warnText) : undefined
    options.push({ optionId, name, ...(kind ? { kind } : {}), ...(optMeta ? { meta: optMeta } : {}), ...(warning ? { warning } : {}) })
  }
  return {
    sessionId, toolCallId, title: title || toolName, toolName, options,
    ...(toolKind ? { kind: toolKind } : {}), ...(rawInput !== undefined ? { rawInput } : {}),
    ...(diff ? { diff } : {}), ...(diffs.length ? { diffs } : {}),
    ...(locations?.length ? { locations } : {}), ...(meta ? { meta } : {}),
  }
}

function defaultDenyPermission(request: AcpClientPermissionRequest): AcpClientPermissionResponse {
  const reject = request.options.find(o => o.kind === 'reject_once')
    ?? request.options.find(o => o.kind === 'reject_always')
    ?? request.options.find(o => /\b(?:reject|deny|cancel)\b/i.test(o.name))
  return reject ? { outcome: 'selected', optionId: reject.optionId } : { outcome: 'cancelled' }
}

const formatPermissionRpcResult = (r: AcpClientPermissionResponse): Record<string, unknown> =>
  r.outcome === 'selected' && r.optionId ? { outcome: { outcome: 'selected', optionId: r.optionId } } : { outcome: { outcome: 'cancelled' } }

export function parseElicitationRequest(params: Readonly<Record<string, unknown>>): AcpElicitationRequest {
  const sessionId = readStr(params, 'sessionId', 'session_id')
  const toolCallId = readOptStr(params, 'toolCallId', 'tool_call_id')
  const elicitationId = readOptStr(params, 'elicitationId', 'elicitation_id')
  const url = readOptStr(params, 'url')
  const mode = readStr(params, 'mode') || (url ? 'url' : 'form')
  const message = readStr(params, 'message', 'title') || 'Input required'
  const requestedSchema = asRecord(params.requestedSchema) ?? asRecord(params.requested_schema)
  return {
    sessionId, mode, message, fields: requestedSchema ? parseElicitationFields(requestedSchema) : [], rawParams: params,
    ...(elicitationId ? { elicitationId } : {}), ...(toolCallId ? { toolCallId } : {}),
    ...(url ? { url } : {}), ...(requestedSchema ? { requestedSchema } : {}),
  }
}

function parseElicitationFields(schema: Readonly<Record<string, unknown>>): AcpElicitationField[] {
  const props = asRecord(schema.properties)
  if (!props) return []
  const requiredKeys = new Set(stringArray(schema.required))
  const fields: AcpElicitationField[] = []
  for (const [key, raw] of Object.entries(props)) {
    if (!isAcpRecord(raw)) continue
    const rt = readStr(raw, 'type').toLowerCase()
    const type: AcpElicitationFieldType = rt === 'array' || rt === 'boolean' || rt === 'number' || rt === 'integer' ? rt : 'string'
    const title = readOptStr(raw, 'title'), description = readOptStr(raw, 'description')
    const format = readOptStr(raw, 'format'), pattern = readOptStr(raw, 'pattern')
    const minLength = finiteNumber(raw.minLength), maxLength = finiteNumber(raw.maxLength)
    const minimum = finiteNumber(raw.minimum), maximum = finiteNumber(raw.maximum)
    const minItems = finiteNumber(raw.minItems), maxItems = finiteNumber(raw.maxItems)
    const oneOf = parseElicitationOptions(raw.oneOf ?? raw.anyOf)
    const enumValues = Array.isArray(raw.enum) ? stringArray(raw.enum) : undefined
    const enumNames = Array.isArray(raw.enumNames) ? stringArray(raw.enumNames) : undefined
    const rawItems = asRecord(raw.items)
    const items = rawItems ? (() => {
      const anyOf = parseElicitationOptions(rawItems.anyOf), iOneOf = parseElicitationOptions(rawItems.oneOf)
      const iEnum = Array.isArray(rawItems.enum) ? stringArray(rawItems.enum) : undefined
      const iType = readOptStr(rawItems, 'type')
      return {
        ...(iType ? { type: iType } : {}), ...(anyOf?.length ? { anyOf } : {}),
        ...(iOneOf?.length ? { oneOf: iOneOf } : {}), ...(iEnum?.length ? { enum: iEnum } : {}),
      }
    })() : undefined
    fields.push({
      key, type, required: requiredKeys.has(key),
      ...(title ? { title } : {}), ...(description ? { description } : {}),
      ...(format ? { format } : {}), ...(pattern ? { pattern } : {}),
      ...(minLength !== undefined ? { minLength } : {}), ...(maxLength !== undefined ? { maxLength } : {}),
      ...(minimum !== undefined ? { minimum } : {}), ...(maximum !== undefined ? { maximum } : {}),
      ...(minItems !== undefined ? { minItems } : {}), ...(maxItems !== undefined ? { maxItems } : {}),
      ...(raw.default !== undefined ? { default: raw.default } : {}),
      ...(oneOf?.length ? { oneOf } : {}), ...(enumValues?.length ? { enum: enumValues } : {}),
      ...(enumNames?.length ? { enumNames } : {}), ...(items ? { items } : {}),
    })
  }
  return fields
}

function parseElicitationOptions(raw: unknown): readonly AcpElicitationOption[] | undefined {
  if (!Array.isArray(raw)) return undefined
  const out: AcpElicitationOption[] = []
  for (const item of raw) {
    if (!isAcpRecord(item)) continue
    const constVal = typeof item.const === 'string' ? item.const
      : typeof item.const === 'number' || typeof item.const === 'boolean' ? String(item.const) : readStr(item, 'value', 'id')
    if (constVal) out.push({ const: constVal, title: readStr(item, 'title', 'label', 'name') || constVal })
  }
  return out.length ? out : undefined
}

const formatElicitationRpcResult = (r: AcpElicitationResponse, mode?: string): Record<string, unknown> =>
  r.action === 'accept' ? (mode === 'url' ? { action: 'accept' } : { action: 'accept', content: r.content ?? {} })
    : r.action === 'decline' ? { action: 'decline' } : { action: 'cancel' }

function parseCreateTerminalRequest(params: Readonly<Record<string, unknown>>): AcpCreateTerminalRequest {
  const args = Array.isArray(params.args) ? stringArray(params.args) : undefined
  const cwd = readOptStr(params, 'cwd')
  const outputByteLimit = readNonNegNum(params, 'outputByteLimit', 'output_byte_limit')
  const env: AcpTerminalEnvVar[] = []
  if (Array.isArray(params.env)) {
    for (const item of params.env) {
      if (!isAcpRecord(item)) continue
      const name = readStr(item, 'name')
      if (name && typeof item.value === 'string') env.push({ name, value: item.value })
    }
  }
  return {
    sessionId: readStr(params, 'sessionId', 'session_id'), command: readStr(params, 'command'),
    ...(args?.length ? { args } : {}), ...(cwd ? { cwd } : {}),
    ...(env.length ? { env } : {}), ...(outputByteLimit !== undefined ? { outputByteLimit } : {}),
  }
}

const parseTerminalIdRequest = (params: Readonly<Record<string, unknown>>): AcpTerminalIdRequest => ({
  sessionId: readStr(params, 'sessionId', 'session_id'), terminalId: readStr(params, 'terminalId', 'terminal_id'),
})

function extractAcpContentText(content: unknown): string {
  if (typeof content === 'string') return content
  if (Array.isArray(content)) return content.map(extractAcpContentText).filter(Boolean).join('')
  if (!isAcpRecord(content)) return ''
  if (typeof content.text === 'string') return content.text
  return content.content !== undefined ? extractAcpContentText(content.content) : ''
}

function extractAcpToolDiffs(content: unknown): AcpToolDiff[] {
  const diffs: AcpToolDiff[] = []
  for (const entry of Array.isArray(content) ? content : content !== undefined ? [content] : []) {
    if (!isAcpRecord(entry) || entry.type !== 'diff') continue
    const path = readStr(entry, 'path')
    const oldText = typeof entry.oldText === 'string' ? entry.oldText : typeof entry.old_text === 'string' ? entry.old_text : undefined
    const newText = typeof entry.newText === 'string' ? entry.newText : typeof entry.new_text === 'string' ? entry.new_text : undefined
    if (path || oldText !== undefined || newText !== undefined) {
      diffs.push({ path, ...(oldText !== undefined ? { oldText } : {}), ...(newText !== undefined ? { newText } : {}) })
    }
  }
  return diffs
}

function extractAcpContentBlocks(content: unknown): AcpContentBlock[] {
  const blocks: AcpContentBlock[] = []
  const push = (raw: unknown): void => {
    if (!isAcpRecord(raw)) return
    const type = readStr(raw, 'type')
    if (type === 'diff') return
    if (type === 'content' && raw.content !== undefined) {
      if (Array.isArray(raw.content)) for (const inner of raw.content) push(inner)
      else push(raw.content)
      return
    }
    if (type === 'text' && typeof raw.text === 'string') { blocks.push({ type: 'text', text: raw.text }); return }
    if (type === 'image' || type === 'audio') {
      const data = typeof raw.data === 'string' ? raw.data : ''
      const mimeType = readStr(raw, 'mimeType', 'mime_type', 'mediaType', 'media_type')
      if (!data || !mimeType) return
      if (type === 'image') { const uri = readOptStr(raw, 'uri'); blocks.push({ type: 'image', data, mimeType, ...(uri ? { uri } : {}) }) }
      else blocks.push({ type: 'audio', data, mimeType })
      return
    }
    if (type === 'resource' && isAcpRecord(raw.resource)) {
      const res = raw.resource, uri = readStr(res, 'uri'), mimeType = readOptStr(res, 'mimeType', 'mime_type')
      const text = typeof res.text === 'string' ? res.text : undefined
      const blob = typeof res.blob === 'string' ? res.blob : undefined
      if (uri && (text !== undefined || blob !== undefined)) {
        blocks.push({ type: 'resource', resource: { uri, ...(mimeType ? { mimeType } : {}), ...(text !== undefined ? { text } : {}), ...(blob !== undefined ? { blob } : {}) } })
      }
      return
    }
    if (type === 'resource_link') {
      const uri = readStr(raw, 'uri')
      if (!uri) return
      const mimeType = readOptStr(raw, 'mimeType', 'mime_type'), title = readOptStr(raw, 'title')
      const description = readOptStr(raw, 'description'), size = readNonNegNum(raw, 'size')
      blocks.push({
        type: 'resource_link', uri, name: readStr(raw, 'name') || uri,
        ...(mimeType ? { mimeType } : {}), ...(title ? { title } : {}),
        ...(description ? { description } : {}), ...(size !== undefined ? { size } : {}),
      })
      return
    }
    if (type === 'terminal') { const terminalId = readStr(raw, 'terminalId', 'terminal_id'); if (terminalId) blocks.push({ type: 'terminal', terminalId }) }
  }
  for (const entry of Array.isArray(content) ? content : content !== undefined ? [content] : []) push(entry)
  return blocks
}

function extractAcpToolLocations(raw: unknown): readonly AcpToolLocation[] | undefined {
  if (!Array.isArray(raw)) return undefined
  const out: AcpToolLocation[] = []
  for (const item of raw) {
    if (!isAcpRecord(item)) continue
    const path = readStr(item, 'path')
    if (!path) continue
    const line = typeof item.line === 'number' && Number.isFinite(item.line) ? Math.trunc(item.line) : undefined
    out.push({ path, ...(line !== undefined ? { line } : {}) })
  }
  return out.length ? out : undefined
}

function extractAcpToolContent(content: unknown): string {
  if (typeof content === 'string') return content
  if (Array.isArray(content)) {
    const parts: string[] = []
    for (const entry of content) {
      if (typeof entry === 'string') { parts.push(entry); continue }
      if (!isAcpRecord(entry) || entry.type === 'diff') continue
      const text = extractAcpContentText(entry)
      if (text) parts.push(text)
    }
    return parts.join('\n')
  }
  return isAcpRecord(content) && content.type === 'diff' ? '' : extractAcpContentText(content)
}

function parseAuthMethods(raw: unknown): readonly AcpAuthMethod[] {
  if (!Array.isArray(raw)) return []
  const methods: AcpAuthMethod[] = []
  const seen = new Set<string>()
  for (const item of raw) {
    if (!isAcpRecord(item)) continue
    const id = readStr(item, 'id')
    if (!id || seen.has(id)) continue
    seen.add(id)
    const name = readStr(item, 'name', 'label') || id
    const description = readOptStr(item, 'description')
    const meta = readMeta(item)
    const termMeta = asRecord(meta?.['terminal-auth'])
    const type = readStr(item, 'type') || (termMeta ? 'terminal' : undefined)
    const rawArgs = Array.isArray(item.args) ? item.args : Array.isArray(termMeta?.args) ? termMeta.args : undefined
    const args = rawArgs ? stringArray(rawArgs) : undefined
    const env = readStringMap(asRecord(item.env) ?? asRecord(termMeta?.env))
    methods.push({
      id, name, ...(description ? { description } : {}), ...(type ? { type } : {}),
      ...(args?.length ? { args } : {}), ...(env ? { env } : {}), ...(meta ? { meta } : {}),
    })
  }
  return methods
}

function parseUsageCost(
  rawCost: unknown,
  primary: Readonly<Record<string, unknown>>,
  secondary?: Readonly<Record<string, unknown>>,
): { readonly cost?: AcpUsageCost; readonly costUsd?: number } {
  if (isAcpRecord(rawCost)) {
    const amount = readNonNegNum(rawCost, 'amount', 'value')
    if (amount !== undefined) {
      const currency = readStr(rawCost, 'currency') || 'USD'
      return { cost: { amount, currency }, ...(currency.toUpperCase() === 'USD' ? { costUsd: amount } : {}) }
    }
  }
  const usd = readNonNegNum(primary, 'costUsd', 'cost_usd', 'totalCostUsd', 'total_cost_usd')
    ?? (secondary ? readNonNegNum(secondary, 'costUsd', 'cost_usd', 'totalCostUsd', 'total_cost_usd') : undefined)
  return usd !== undefined ? { cost: { amount: usd, currency: 'USD' }, costUsd: usd } : {}
}

function parseUsageFields(
  src: Readonly<Record<string, unknown>>,
  outer?: Readonly<Record<string, unknown>>,
): AcpPromptUsage | undefined {
  const inputTokens = readNonNegNum(src, 'inputTokens', 'input_tokens')
  const outputTokens = readNonNegNum(src, 'outputTokens', 'output_tokens')
  const cachedReadTokens = readNonNegNum(src, 'cachedReadTokens', 'cached_read_tokens', 'cacheReadTokens', 'cache_read_tokens')
  const cachedWriteTokens = readNonNegNum(src, 'cachedWriteTokens', 'cached_write_tokens', 'cacheCreationTokens', 'cache_creation_tokens')
  const thoughtTokens = readNonNegNum(src, 'thoughtTokens', 'thought_tokens', 'reasoningTokens', 'reasoning_tokens')
  const totalTokens = readNonNegNum(src, 'totalTokens', 'total_tokens')
  const { cost, costUsd } = parseUsageCost((outer?.cost) ?? src.cost, outer ?? src, outer ? src : undefined)
  if (inputTokens === undefined && outputTokens === undefined && cachedReadTokens === undefined
    && cachedWriteTokens === undefined && thoughtTokens === undefined && totalTokens === undefined
    && cost === undefined && costUsd === undefined) return undefined
  return {
    ...(inputTokens !== undefined ? { inputTokens } : {}), ...(outputTokens !== undefined ? { outputTokens } : {}),
    ...(cachedReadTokens !== undefined ? { cachedReadTokens } : {}), ...(cachedWriteTokens !== undefined ? { cachedWriteTokens } : {}),
    ...(thoughtTokens !== undefined ? { thoughtTokens } : {}), ...(totalTokens !== undefined ? { totalTokens } : {}),
    ...(cost ? { cost } : {}), ...(costUsd !== undefined ? { costUsd } : {}),
  }
}

const parsePromptUsage = (raw: unknown): AcpPromptUsage | undefined => (isAcpRecord(raw) ? parseUsageFields(raw) : undefined)

function formatAcpRpcErrorData(data: unknown, message: string): string {
  if (data === undefined || data === null) return ''
  let detail = ''
  if (typeof data === 'string') detail = data.trim()
  else if (isAcpRecord(data)) {
    detail = readStr(data, 'detail', 'details', 'reason', 'message', 'error')
    if (!detail) {
      const ser = safeJsonStringify(data)
      if (ser && ser !== '{}') detail = ser
    }
  }
  if (!detail || message.includes(detail)) return ''
  return detail.length > 240 ? `${detail.slice(0, 237)}...` : detail
}

const stringifyOutput = (v: unknown): string => (typeof v === 'string' ? v : v === undefined || v === null ? '' : safeJsonStringify(v))

const isMethodNotFoundError = (err: unknown): boolean =>
  (err instanceof AcpRpcError && err.code === ACP_JSON_RPC_ERRORS.methodNotFound)
  || /\(-32601\)|method not found|unknown method|not implemented|unsupported method/i.test(errorMessage(err))

function readConfigValueField(rec: Readonly<Record<string, unknown>>, ...keys: readonly string[]): string | boolean | undefined {
  for (const k of keys) {
    const v = rec[k]
    if (typeof v === 'boolean' || (typeof v === 'string' && v.length > 0)) return v
  }
  return undefined
}

function spawnBunAcpProcess(
  command: string,
  args: readonly string[],
  options: { readonly cwd?: string; readonly env?: Readonly<Record<string, string | undefined>> },
): AcpSpawnedProcess {
  const child = Bun.spawn([command, ...args], {
    ...(options.cwd ? { cwd: options.cwd } : {}),
    env: mergeEnv(options.env),
    stdin: 'pipe', stdout: 'pipe', stderr: 'pipe',
  })
  const closeStdin = () => { try { if (child.stdin && typeof child.stdin !== 'number') void child.stdin.end?.() } catch { /* ignore */ } }
  return {
    pid: child.pid, stdout: child.stdout, stderr: child.stderr,
    exited: child.exited.then(c => (typeof c === 'number' ? c : null)),
    writeLine: line => { if (child.stdin && typeof child.stdin !== 'number') { child.stdin.write(line); void child.stdin.flush?.() } },
    closeStdin,
    kill: signal => {
      closeStdin()
      try { if (signal !== undefined) child.kill(signal); else child.kill() } catch { /* ignore */ }
    },
  }
}
