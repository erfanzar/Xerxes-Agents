// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { XerxesError } from '../core/errors.js'
import type { ToolExecutionContext, ToolExecutor } from '../executors/toolRegistry.js'
import type { ToolCall } from '../types/toolCalls.js'
import { LocalSandboxBackend, type LocalSandboxHost } from './localSandbox.js'
import { SubprocessSandboxBackend, SubprocessSandboxConfigurationError } from './subprocessSandbox.js'

export { LocalSandboxBackend, LocalSandboxRunner, LocalSandboxUnavailableError } from './localSandbox.js'
export type { LocalSandboxEnforcement, LocalSandboxHost, LocalSandboxPolicy, LocalSandboxProbeResult } from './localSandbox.js'

export const SandboxMode = { OFF: 'off', WARN: 'warn', STRICT: 'strict' } as const
export type SandboxMode = (typeof SandboxMode)[keyof typeof SandboxMode]

export const ExecutionContext = { HOST: 'host', SANDBOX: 'sandbox' } as const
export type ExecutionContext = (typeof ExecutionContext)[keyof typeof ExecutionContext]

export interface SandboxBackendConfig {
  readonly envVars?: Readonly<Record<string, string>>
  readonly extraArgs?: Readonly<Record<string, unknown>>
  readonly image?: string
  readonly mountPaths?: Readonly<Record<string, string>>
  readonly mountReadonly?: boolean
}

export interface SandboxConfig {
  readonly backendConfig?: SandboxBackendConfig
  readonly backendType?: string
  readonly elevatedTools?: Iterable<string>
  readonly mode?: SandboxMode
  readonly sandboxMemoryLimitMb?: number
  readonly sandboxNetworkAccess?: boolean
  readonly sandboxTimeout?: number
  readonly sandboxedTools?: Iterable<string>
  readonly workingDirectory?: string
}

export interface ExecutionDecision { readonly context: ExecutionContext; readonly reason: string; readonly toolName: string }

export interface SandboxExecutionRequest {
  readonly arguments: ToolCall['function']['arguments']
  readonly context: ToolExecutionContext
  readonly signal?: AbortSignal
  readonly toolName: string
}

export interface SandboxBackend {
  execute(request: SandboxExecutionRequest): Promise<string>
  getCapabilities?(): Readonly<Record<string, unknown>>
  getUnavailableError?(toolName: string): Error
  isAvailable?(): Promise<boolean> | boolean
}

export interface SandboxRouterOptions {
  readonly backend?: SandboxBackend
  readonly config?: SandboxConfig
  readonly localSandboxHost?: LocalSandboxHost
  readonly onWarning?: (decision: ExecutionDecision) => void
}

export class SandboxExecutionUnavailableError extends XerxesError {
  readonly toolName: string
  constructor(toolName: string) {
    super(`Tool '${toolName}' requires sandbox execution, but no sandbox backend is configured`)
    this.toolName = toolName
  }
}

interface RequiredSandboxConfig {
  readonly backendConfig: Readonly<{
    readonly envVars: Readonly<Record<string, string>>
    readonly extraArgs: Readonly<Record<string, unknown>>
    readonly image: string
    readonly mountPaths: Readonly<Record<string, string>>
    readonly mountReadonly: boolean
  }>
  readonly backendType: string | undefined
  readonly elevatedTools: ReadonlySet<string>
  readonly mode: SandboxMode
  readonly sandboxMemoryLimitMb: number
  readonly sandboxNetworkAccess: boolean
  readonly sandboxTimeout: number
  readonly sandboxedTools: ReadonlySet<string>
  readonly workingDirectory: string | undefined
}

export class SandboxRouter {
  readonly backend: SandboxBackend | undefined
  readonly config: Readonly<RequiredSandboxConfig>
  private readonly onWarning: (decision: ExecutionDecision) => void

  constructor(options: SandboxRouterOptions = {}) {
    this.config = normalizeConfig(options.config)
    if (options.backend !== undefined && this.config.backendType !== undefined) {
      throw new SubprocessSandboxConfigurationError(`backendType ${JSON.stringify(this.config.backendType)} conflicts with explicitly supplied backend`)
    }
    this.backend = options.backend ?? backendFromConfig(this.config, options.localSandboxHost)
    this.onWarning = options.onWarning ?? (() => undefined)
  }

  decide(toolName: string): ExecutionDecision {
    const normalized = toolName.toLowerCase()
    if (this.config.elevatedTools.has(normalized)) return { context: ExecutionContext.HOST, toolName, reason: 'Tool is marked as elevated' }
    if (this.config.mode === SandboxMode.OFF) return { context: ExecutionContext.HOST, toolName, reason: 'Sandbox mode is off' }
    if (this.config.sandboxedTools.has(normalized)) {
      if (this.config.mode === SandboxMode.WARN) {
        const d = { context: ExecutionContext.HOST, toolName, reason: 'Warn mode advisory: tool would run in sandbox, executing on host' } as const
        this.onWarning(d)
        return d
      }
      return { context: ExecutionContext.SANDBOX, toolName, reason: 'Strict sandbox enforcement' }
    }
    return { context: ExecutionContext.HOST, toolName, reason: 'Tool not designated for sandbox' }
  }

  async executeInSandbox(request: SandboxExecutionRequest): Promise<string> {
    if (!this.backend) throw new SandboxExecutionUnavailableError(request.toolName)
    if (this.backend.isAvailable && !(await this.backend.isAvailable())) {
      throw this.backend.getUnavailableError?.(request.toolName) ?? new SandboxExecutionUnavailableError(request.toolName)
    }
    return this.backend.execute(request)
  }

  async execute(call: ToolCall, context: ToolExecutionContext, executeHost: () => Promise<string>, signal?: AbortSignal): Promise<string> {
    if (this.decide(call.function.name).context === ExecutionContext.HOST) return executeHost()
    return this.executeInSandbox({ toolName: call.function.name, arguments: call.function.arguments, context, ...(signal ? { signal } : {}) })
  }
}

export class SandboxedToolExecutor implements ToolExecutor {
  constructor(private readonly host: ToolExecutor, readonly router: SandboxRouter) {}
  execute(call: ToolCall, context: ToolExecutionContext, signal?: AbortSignal): Promise<string> {
    return this.router.execute(call, context, () => this.host.execute(call, context, signal), signal)
  }
}

function normalizeConfig(config: SandboxConfig | undefined): RequiredSandboxConfig {
  const src = config ?? {}
  const timeout = src.sandboxTimeout ?? 30
  const memory = src.sandboxMemoryLimitMb ?? 512
  if (!Number.isFinite(timeout) || timeout <= 0) throw new RangeError('sandboxTimeout must be a positive number')
  if (!Number.isInteger(memory) || memory < 16) throw new RangeError('sandboxMemoryLimitMb must be an integer of at least 16')
  const mode = src.mode ?? SandboxMode.OFF
  if (!Object.values(SandboxMode).includes(mode)) throw new RangeError(`Unknown sandbox mode: ${mode}`)
  const b = src.backendConfig ?? {}
  return Object.freeze({
    mode, sandboxTimeout: timeout, sandboxMemoryLimitMb: memory, sandboxNetworkAccess: src.sandboxNetworkAccess ?? false,
    sandboxedTools: new Set(src.sandboxedTools === undefined ? [] : Array.from(src.sandboxedTools, n => n.toLowerCase())),
    elevatedTools: new Set(src.elevatedTools === undefined ? [] : Array.from(src.elevatedTools, n => n.toLowerCase())),
    workingDirectory: src.workingDirectory, backendType: src.backendType,
    backendConfig: Object.freeze({
      image: b.image ?? 'node:22-slim', mountPaths: Object.freeze({ ...(b.mountPaths ?? {}) }),
      mountReadonly: b.mountReadonly ?? true, envVars: Object.freeze({ ...(b.envVars ?? {}) }),
      extraArgs: Object.freeze({ ...(b.extraArgs ?? {}) }),
    }),
  })
}

function backendFromConfig(config: RequiredSandboxConfig, localSandboxHost: LocalSandboxHost | undefined): SandboxBackend | undefined {
  if (config.backendType === undefined) return undefined
  if (config.backendType === 'local') {
    if (localSandboxHost === undefined) {
      throw new SubprocessSandboxConfigurationError('backendType "local" requires an explicit localSandboxHost; unrestricted subprocess fallback is forbidden')
    }
    return new LocalSandboxBackend(localSandboxHost, {
      environment: config.backendConfig.envVars, memoryLimitMb: config.sandboxMemoryLimitMb,
      mountPaths: config.backendConfig.mountPaths, mountReadonly: config.backendConfig.mountReadonly,
      networkAccess: config.sandboxNetworkAccess, timeoutMs: Math.ceil(config.sandboxTimeout * 1_000),
      ...(config.workingDirectory === undefined ? {} : { workingDirectory: config.workingDirectory }),
    })
  }
  if (config.backendType !== 'subprocess') {
    throw new SubprocessSandboxConfigurationError(`backendType ${JSON.stringify(config.backendType)} is not available in the Bun runtime; pass an explicit backend`)
  }
  const extra = config.backendConfig.extraArgs
  const allowedCommands = extra.allowedCommands
  if (!Array.isArray(allowedCommands) || !allowedCommands.length || allowedCommands.some(v => typeof v !== 'string')) {
    throw new SubprocessSandboxConfigurationError('backendConfig.extraArgs.allowedCommands must be a non-empty string array')
  }
  const maxOutputChars = extra.maxOutputChars
  if (maxOutputChars !== undefined && (typeof maxOutputChars !== 'number' || !Number.isSafeInteger(maxOutputChars) || maxOutputChars <= 0)) {
    throw new SubprocessSandboxConfigurationError('backendConfig.extraArgs.maxOutputChars must be a positive integer')
  }
  return new SubprocessSandboxBackend({
    allowedCommands: allowedCommands as string[], allowedTools: config.sandboxedTools,
    environment: config.backendConfig.envVars, maxTimeoutMs: Math.ceil(config.sandboxTimeout * 1_000),
    memoryLimitMb: config.sandboxMemoryLimitMb, networkAccessRequested: config.sandboxNetworkAccess,
    ...(config.workingDirectory === undefined ? {} : { workingDirectory: config.workingDirectory }),
    ...(maxOutputChars === undefined ? {} : { maxOutputChars }),
  })
}
