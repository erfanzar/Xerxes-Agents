// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { stat } from 'node:fs/promises'

import { XerxesError } from '../core/errors.js'
import { DEFAULT_PATHEXT, environmentNameKey, environmentNamesMatch, fallbackExecutablePath, isWindows, safeEnvironmentNames } from '../core/hostPlatform.js'
import { errorMessage } from '../core/parse.js'
import { WorkspacePathError, WorkspacePathResolver } from '../tools/pathSafety.js'
import type { JsonObject } from '../types/toolCalls.js'
import type { SandboxBackend, SandboxExecutionRequest } from './sandbox.js'

const DEFAULT_MAX_OUTPUT_CHARS = 20_000
const DEFAULT_MAX_TIMEOUT_MS = 30_000
const MAX_TIMER_DELAY_MS = 2_147_483_647
const MAX_ARGUMENT_BYTES = 64 * 1024
const MAX_STDIN_CHARS = 1_000_000
const MAX_OUTPUT_CHARS = 1_000_000
const BLOCKED_ENV = new Set(['BUN_INSTALL', 'BUN_OPTIONS', 'NODE_OPTIONS', 'NODE_PATH', 'PYTHONPATH'])
const BLOCKED_ENV_WIN = new Set([...BLOCKED_ENV].map(n => n.toLowerCase()))
const ENVIRONMENT_NAME = /^[A-Za-z_][A-Za-z0-9_]*$/
const UNSAFE_EXECUTABLE = /[;&|`$<>\0]/
const ENCODER = new TextEncoder()

export interface SubprocessSandboxBackendOptions {
  readonly allowedCommands: Iterable<string>
  readonly allowedTools?: Iterable<string>
  readonly environment?: Readonly<Record<string, string>>
  readonly memoryLimitMb?: number
  readonly maxOutputChars?: number
  readonly maxTimeoutMs?: number
  readonly networkAccessRequested?: boolean
  readonly workingDirectory?: string
}

export interface SubprocessSandboxResult {
  readonly command: readonly string[]
  readonly cwd: string
  readonly exitCode: number
  readonly stderr: string
  readonly stdout: string
  readonly timedOut: false
  readonly truncated: boolean
}

export class SubprocessSandboxError extends XerxesError {}
export class SubprocessSandboxConfigurationError extends SubprocessSandboxError {}

export class SubprocessSandboxRequestError extends SubprocessSandboxError {
  readonly toolName: string
  constructor(toolName: string, message: string, details: Record<string, unknown> = {}) {
    super(`Subprocess sandbox rejected tool '${toolName}': ${message}`, details)
    this.toolName = toolName
  }
}

export class SubprocessSandboxTimeoutError extends SubprocessSandboxError {
  readonly timeoutMs: number
  readonly toolName: string
  constructor(toolName: string, timeoutMs: number) {
    super(`Subprocess sandbox execution of tool '${toolName}' timed out after ${timeoutMs}ms`, { timeoutMs })
    this.timeoutMs = timeoutMs
    this.toolName = toolName
  }
}

export class SubprocessSandboxAbortedError extends SubprocessSandboxError {
  readonly toolName: string
  constructor(toolName: string) {
    super(`Subprocess sandbox execution of tool '${toolName}' was cancelled`)
    this.toolName = toolName
  }
}

export class SubprocessSandboxExecutionError extends SubprocessSandboxError {
  readonly toolName: string
  constructor(toolName: string, message: string, details: Record<string, unknown> = {}) {
    super(`Subprocess sandbox execution of tool '${toolName}' failed: ${message}`, details)
    this.toolName = toolName
  }
}

interface Invocation {
  readonly arguments_: readonly string[]
  readonly command: string
  readonly maxOutputChars: number
  readonly stdin?: string
  readonly timeoutMs: number
  readonly workdir: string
}

export class SubprocessSandboxBackend implements SandboxBackend {
  private readonly allowedCommands: ReadonlySet<string>
  private readonly allowedTools: ReadonlySet<string>
  private readonly environment: Readonly<Record<string, string>>
  private readonly maxOutputChars: number
  private readonly maxTimeoutMs: number
  private readonly memoryLimitMb: number | undefined
  private readonly networkAccessRequested: boolean
  private readonly paths: WorkspacePathResolver

  constructor(options: SubprocessSandboxBackendOptions) {
    this.allowedCommands = normalizeSet(options.allowedCommands, 'allowedCommands', v => Boolean(v) && v.trim() === v && !UNSAFE_EXECUTABLE.test(v), 'allowedCommands must contain direct executable names or paths')
    this.allowedTools = normalizeSet(options.allowedTools ?? ['exec_command'], 'allowedTools', v => Boolean(v.trim()), 'allowedTools must contain non-empty tool names')
    this.environment = sanitizeEnvironment(options.environment)
    this.maxOutputChars = cfgPositiveInt(options.maxOutputChars ?? DEFAULT_MAX_OUTPUT_CHARS, 'maxOutputChars', MAX_OUTPUT_CHARS)
    this.maxTimeoutMs = Math.min(cfgPositiveInt(options.maxTimeoutMs ?? DEFAULT_MAX_TIMEOUT_MS, 'maxTimeoutMs', Number.MAX_SAFE_INTEGER), MAX_TIMER_DELAY_MS)
    this.memoryLimitMb = options.memoryLimitMb === undefined ? undefined : cfgPositiveInt(options.memoryLimitMb, 'memoryLimitMb', Number.MAX_SAFE_INTEGER)
    this.networkAccessRequested = options.networkAccessRequested ?? false
    this.paths = new WorkspacePathResolver(options.workingDirectory ?? process.cwd())
  }

  async execute(request: SandboxExecutionRequest): Promise<string> {
    if (request.signal?.aborted) throw new SubprocessSandboxAbortedError(request.toolName)
    const invocation = this.parseRequest(request.toolName, request.arguments)
    const cwd = await this.resolveCwd(request.toolName, invocation.workdir)
    return this.run(request, invocation, cwd)
  }

  isAvailable(): boolean { return true }

  getCapabilities(): Readonly<Record<string, unknown>> {
    return {
      backend: 'subprocess', available: true, isolationLevel: 'process', filesystemIsolation: false,
      networkIsolation: false, memoryLimitEnforced: false, environmentSanitized: true, workingDirectoryBounded: true,
      timeoutEnforced: true, outputBounded: true, allowedCommands: [...this.allowedCommands], allowedTools: [...this.allowedTools],
      maxOutputChars: this.maxOutputChars, maxTimeoutMs: this.maxTimeoutMs, networkAccessRequested: this.networkAccessRequested,
      ...(this.memoryLimitMb === undefined ? {} : { memoryLimitMb: this.memoryLimitMb }),
    }
  }

  private parseRequest(toolName: string, argsObj: JsonObject): Invocation {
    if (!this.allowedTools.has(toolName)) throw new SubprocessSandboxRequestError(toolName, 'is not in the subprocess tool allow-list')
    const command = argsObj.cmd
    if (typeof command !== 'string' || !command || command.trim() !== command || UNSAFE_EXECUTABLE.test(command)) {
      throw new SubprocessSandboxRequestError(toolName, 'cmd must contain one direct executable name or path without shell syntax')
    }
    if (!this.allowedCommands.has(command)) throw new SubprocessSandboxRequestError(toolName, `command ${JSON.stringify(command)} is not allow-listed`)
    const args = optionalStringArray(argsObj, toolName, 'args')
    if (ENCODER.encode([command, ...args].join('\0')).byteLength > MAX_ARGUMENT_BYTES) {
      throw new SubprocessSandboxRequestError(toolName, `arguments exceed the ${MAX_ARGUMENT_BYTES}-byte limit`)
    }
    const stdin = argsObj.stdin
    if (stdin !== undefined && (typeof stdin !== 'string' || stdin.length > MAX_STDIN_CHARS)) {
      throw new SubprocessSandboxRequestError(toolName, `stdin must be a string of at most ${MAX_STDIN_CHARS} characters`)
    }
    const rawWorkdir = argsObj.workdir
    if (rawWorkdir !== undefined && (typeof rawWorkdir !== 'string' || !rawWorkdir.trim() || rawWorkdir.includes('\0'))) {
      throw new SubprocessSandboxRequestError(toolName, 'workdir must be a non-empty workspace-relative path')
    }
    const timeoutMs = reqPositiveInt(argsObj, toolName, 'timeout_ms', this.maxTimeoutMs, `${this.maxTimeoutMs}ms`)
    const maxOutputChars = reqPositiveInt(argsObj, toolName, 'max_output_chars', this.maxOutputChars, String(this.maxOutputChars))
    return {
      command, arguments_: args, ...(stdin === undefined ? {} : { stdin }), workdir: rawWorkdir ?? '.',
      timeoutMs: timeoutMs ?? this.maxTimeoutMs, maxOutputChars: maxOutputChars ?? this.maxOutputChars,
    }
  }

  private async resolveCwd(toolName: string, workdir: string): Promise<string> {
    let cwd: string
    try { cwd = await this.paths.resolve(workdir) }
    catch (error) {
      if (error instanceof WorkspacePathError) throw new SubprocessSandboxRequestError(toolName, error.message, { field: 'workdir' })
      throw error
    }
    try {
      if (!(await stat(cwd)).isDirectory()) throw new SubprocessSandboxRequestError(toolName, 'workdir must be an existing workspace directory')
    } catch (error) {
      if (error instanceof SubprocessSandboxRequestError) throw error
      throw new SubprocessSandboxRequestError(toolName, `workdir is unavailable: ${errorMessage(error)}`)
    }
    return cwd
  }

  private async run(request: SandboxExecutionRequest, inv: Invocation, cwd: string): Promise<string> {
    const controller = new AbortController()
    let timedOut = false
    const abort = () => controller.abort(request.signal?.reason)
    request.signal?.addEventListener('abort', abort, { once: true })
    if (request.signal?.aborted) abort()
    const timer = setTimeout(() => { timedOut = true; controller.abort(new Error(`Sandbox timeout after ${inv.timeoutMs}ms`)) }, inv.timeoutMs)
    timer.unref?.()
    try {
      const child = Bun.spawn([inv.command, ...inv.arguments_], {
        cwd, env: { ...this.environment }, stdin: inv.stdin === undefined ? 'ignore' : ENCODER.encode(inv.stdin),
        stdout: 'pipe', stderr: 'pipe', signal: controller.signal, killSignal: 'SIGKILL', maxBuffer: inv.maxOutputChars * 8,
      })
      const [exitCode, stdout, stderr] = await Promise.all([child.exited, new Response(child.stdout).text(), new Response(child.stderr).text()])
      if (timedOut) throw new SubprocessSandboxTimeoutError(request.toolName, inv.timeoutMs)
      if (request.signal?.aborted) throw new SubprocessSandboxAbortedError(request.toolName)
      const out = capOutput(stdout, inv.maxOutputChars)
      const err = capOutput(stderr, inv.maxOutputChars)
      const result: SubprocessSandboxResult = {
        command: [inv.command, ...inv.arguments_], cwd: await this.paths.relative(cwd), exitCode,
        stdout: out.text, stderr: err.text, timedOut: false, truncated: out.truncated || err.truncated,
      }
      return JSON.stringify(result)
    } catch (error) {
      if (timedOut) throw new SubprocessSandboxTimeoutError(request.toolName, inv.timeoutMs)
      if (request.signal?.aborted) throw new SubprocessSandboxAbortedError(request.toolName)
      if (error instanceof SubprocessSandboxError) throw error
      throw new SubprocessSandboxExecutionError(request.toolName, errorMessage(error))
    } finally {
      clearTimeout(timer)
      request.signal?.removeEventListener('abort', abort)
    }
  }
}

function normalizeSet(values: Iterable<string>, name: string, valid: (v: string) => boolean, invalidMsg: string): ReadonlySet<string> {
  const out = new Set<string>()
  for (const v of values) {
    if (typeof v !== 'string' || !valid(v)) throw new SubprocessSandboxConfigurationError(invalidMsg)
    out.add(v)
  }
  if (!out.size) throw new SubprocessSandboxConfigurationError(`${name} must not be empty`)
  return out
}

function cfgPositiveInt(value: number, name: string, max: number): number {
  if (!Number.isSafeInteger(value) || value <= 0 || value > max) throw new SubprocessSandboxConfigurationError(`${name} must be an integer between 1 and ${max}`)
  return value
}

function sanitizeEnvironment(values: Readonly<Record<string, string>> | undefined, platform: NodeJS.Platform = process.platform): Readonly<Record<string, string>> {
  const env: Record<string, string> = {}
  for (const name of safeEnvironmentNames(platform)) {
    const value = process.env[name]
    if (value !== undefined) env[name] = value
  }
  if (env.PATH === undefined) env.PATH = fallbackExecutablePath(process.env, platform)
  if (isWindows(platform) && env.PATHEXT === undefined) env.PATHEXT = DEFAULT_PATHEXT
  for (const [name, value] of Object.entries(values ?? {})) {
    if (!ENVIRONMENT_NAME.test(name) || blockedEnvironmentName(name, platform)) {
      throw new SubprocessSandboxConfigurationError(`environment variable ${JSON.stringify(name)} is not allowed`)
    }
    if (typeof value !== 'string') throw new SubprocessSandboxConfigurationError(`environment variable ${JSON.stringify(name)} must be a string`)
    env[name] = value
  }
  return Object.freeze(env)
}

function blockedEnvironmentName(name: string, platform: NodeJS.Platform = process.platform): boolean {
  const key = environmentNameKey(name, platform)
  return environmentNamesMatch(name, 'PATH', platform)
    || (isWindows(platform) && environmentNamesMatch(name, 'PATHEXT', platform))
    || key.startsWith(environmentNameKey('DYLD_', platform))
    || key.startsWith(environmentNameKey('LD_', platform))
    || (isWindows(platform) ? BLOCKED_ENV_WIN : BLOCKED_ENV).has(key)
}

function optionalStringArray(argsObj: JsonObject, toolName: string, name: string): string[] {
  const value = argsObj[name]
  if (value === undefined) return []
  if (!Array.isArray(value) || value.some(i => typeof i !== 'string' || i.includes('\0'))) {
    throw new SubprocessSandboxRequestError(toolName, `${name} must be an array of strings without null bytes`)
  }
  return value as string[]
}

function reqPositiveInt(argsObj: JsonObject, toolName: string, name: string, limit: number, limitLabel: string): number | undefined {
  const value = argsObj[name]
  if (value === undefined) return undefined
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) {
    throw new SubprocessSandboxRequestError(toolName, `${name} must be a positive integer`)
  }
  if (value > limit) throw new SubprocessSandboxRequestError(toolName, `${name} exceeds the sandbox limit of ${limitLabel}`)
  return value
}

function capOutput(output: string, max: number): { readonly text: string; readonly truncated: boolean } {
  if (output.length <= max) return { text: output, truncated: false }
  const suffix = '\n…[truncated]…'
  return { text: max <= suffix.length ? suffix.slice(0, max) : `${output.slice(0, max - suffix.length)}${suffix}`, truncated: true }
}
