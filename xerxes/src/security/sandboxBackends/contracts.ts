// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ValidationError, XerxesError } from '../../core/errors.js'
import { isPlainRecord } from '../../core/parse.js'
import type { JsonObject, JsonValue } from '../../types/toolCalls.js'
import type { SandboxBackend, SandboxExecutionRequest } from '../sandbox.js'

const DEFAULT_MAX_OUTPUT_CHARS = 20_000, DEFAULT_TIMEOUT_MS = 60_000
const ENVIRONMENT_NAME = /^[A-Za-z_][A-Za-z0-9_]*$/
export const UNSAFE_EXECUTABLE = /[\s;&|`$<>\0]/

export const SANDBOX_BACKEND_NAMES = Object.freeze(['docker', 'daytona', 'modal', 'singularity', 'ssh', 'subprocess'] as const)
export type SandboxBackendName = (typeof SANDBOX_BACKEND_NAMES)[number]

export interface SandboxCommand {
  readonly argv: readonly string[]; readonly cwd?: string; readonly environment: Readonly<Record<string, string>>
  readonly maxOutputChars: number; readonly timeoutMs: number
}
export interface SandboxHostExecutionRequest { readonly command: SandboxCommand; readonly signal?: AbortSignal; readonly toolName: string }
export interface SandboxCommandResult {
  readonly exitCode: number; readonly metadata?: Readonly<Record<string, JsonValue>>; readonly resourceId?: string
  readonly stderr: string; readonly stdout: string; readonly timedOut: boolean; readonly truncated: boolean
}
export interface SandboxCommandPolicyOptions {
  readonly allowedTools?: Iterable<string>; readonly environment?: Readonly<Record<string, string>>
  readonly maxOutputChars?: number; readonly maxTimeoutMs?: number; readonly timeoutMs?: number; readonly workingDirectory?: string
}
export interface SandboxCommandPolicy {
  readonly allowedTools: ReadonlySet<string>; readonly environment: Readonly<Record<string, string>>
  readonly maxOutputChars: number; readonly maxTimeoutMs: number; readonly timeoutMs: number; readonly workingDirectory: string | undefined
}
export interface SandboxBackendAdapter extends SandboxBackend { readonly name: SandboxBackendName }
export interface SandboxHostProbe { isAvailable?(): boolean | Promise<boolean> }

export class SandboxBackendAdapterConfigurationError extends ConfigurationError {
  constructor(readonly backend: string, message: string, details: Record<string, unknown> = {}) { super(`sandboxBackends.${backend}`, message, details) }
}
export class SandboxBackendAdapterRequestError extends ValidationError {
  constructor(readonly backend: string, readonly toolName: string, message: string, value: unknown = undefined) {
    super('sandboxRequest', `${backend}: ${message}`, value, { backend, toolName })
  }
}
export class SandboxBackendUnavailableError extends XerxesError {
  constructor(readonly backend: string, message: string) { super(`Sandbox backend ${backend}: ${message}`) }
}
export class SandboxBackendProtocolError extends XerxesError {
  constructor(readonly backend: string, message: string) { super(`Sandbox backend ${backend}: ${message}`) }
}

export abstract class HostSandboxAdapter<N extends SandboxBackendName, H extends SandboxHostProbe, C extends { readonly commandPolicy: SandboxCommandPolicy }> implements SandboxBackendAdapter {
  protected readonly config: C
  protected readonly host: H | undefined
  constructor(readonly name: N, config: C, host: H | undefined) { this.config = config; this.host = host }
  isAvailable(): Promise<boolean> { return hostAdapterIsAvailable(this.host) }
  abstract execute(request: SandboxExecutionRequest): Promise<string>
  abstract getCapabilities(): Readonly<Record<string, unknown>>
  protected baseCapabilities(extra: Record<string, unknown>, isolation = 'host_defined'): Readonly<Record<string, unknown>> {
    return Object.freeze({ backend: this.name, hostConfigured: this.host !== undefined, ...extra, commandTransport: 'direct_argv_host_port', filesystemIsolation: isolation, networkIsolation: isolation })
  }
}

export async function runWithCleanup(
  backend: SandboxBackendName,
  run: () => Promise<SandboxCommandResult>,
  cleanup: () => Promise<void>,
  bothFailedMsg: string,
  missingResultMsg: string,
): Promise<SandboxCommandResult> {
  let execFailed = false, execErr: unknown, result: SandboxCommandResult | undefined
  try { result = await run() } catch (e) { execFailed = true; execErr = e }
  let cleanFailed = false, cleanErr: unknown
  try { await cleanup() } catch (e) { cleanFailed = true; cleanErr = e }
  if (execFailed && cleanFailed) throw new AggregateError([execErr, cleanErr], bothFailedMsg)
  if (execFailed) throw execErr
  if (cleanFailed) throw cleanErr
  if (result === undefined) throw new SandboxBackendProtocolError(backend, missingResultMsg)
  return result
}

export function normalizeSandboxCommandPolicy(backend: string, options: SandboxCommandPolicyOptions | undefined): SandboxCommandPolicy {
  const c: unknown = options
  if (c !== undefined && (c === null || typeof c !== 'object' || Array.isArray(c))) throw new SandboxBackendAdapterConfigurationError(backend, 'command policy must be an object')
  const s = options ?? {}
  const maxTimeoutMs = positiveSafeInteger(backend, s.maxTimeoutMs ?? DEFAULT_TIMEOUT_MS, 'maxTimeoutMs')
  const timeoutMs = positiveSafeInteger(backend, s.timeoutMs ?? maxTimeoutMs, 'timeoutMs')
  if (timeoutMs > maxTimeoutMs) throw new SandboxBackendAdapterConfigurationError(backend, 'timeoutMs must not exceed maxTimeoutMs', { maxTimeoutMs, timeoutMs })
  return Object.freeze({
    allowedTools: normalizeToolNames(backend, s.allowedTools ?? ['exec_command']),
    environment: normalizeEnvironment(backend, s.environment),
    maxOutputChars: positiveSafeInteger(backend, s.maxOutputChars ?? DEFAULT_MAX_OUTPUT_CHARS, 'maxOutputChars'),
    maxTimeoutMs, timeoutMs, workingDirectory: optionalPath(backend, s.workingDirectory, 'workingDirectory'),
  })
}

export function prepareSandboxCommand(backend: string, request: SandboxExecutionRequest, policy: SandboxCommandPolicy): SandboxHostExecutionRequest {
  if (request.signal?.aborted) throw new SandboxBackendAdapterRequestError(backend, request.toolName, 'request was cancelled before host execution')
  if (!policy.allowedTools.has(request.toolName)) throw new SandboxBackendAdapterRequestError(backend, request.toolName, 'tool is not in the adapter allow-list')
  const argv = commandArgv(backend, request.toolName, request.arguments)
  const reqTimeout = optionalPositiveInteger(backend, request.toolName, request.arguments, 'timeout_ms')
  if (reqTimeout !== undefined && reqTimeout > policy.maxTimeoutMs) throw new SandboxBackendAdapterRequestError(backend, request.toolName, `timeout_ms exceeds the adapter limit of ${policy.maxTimeoutMs}ms`, reqTimeout)
  const reqOut = optionalPositiveInteger(backend, request.toolName, request.arguments, 'max_output_chars')
  if (reqOut !== undefined && reqOut > policy.maxOutputChars) throw new SandboxBackendAdapterRequestError(backend, request.toolName, `max_output_chars exceeds the adapter limit of ${policy.maxOutputChars}`, reqOut)
  const cwd = optionalPath(backend, request.arguments.workdir, 'workdir', request.toolName) ?? policy.workingDirectory
  const command: SandboxCommand = Object.freeze({
    argv: Object.freeze(argv), ...(cwd === undefined ? {} : { cwd }), environment: policy.environment,
    maxOutputChars: reqOut ?? policy.maxOutputChars, timeoutMs: reqTimeout ?? policy.timeoutMs,
  })
  return Object.freeze({ toolName: request.toolName, command, ...(request.signal === undefined ? {} : { signal: request.signal }) })
}

export function serializeSandboxCommandResult(backend: SandboxBackendName, command: SandboxCommand, result: SandboxCommandResult): string {
  if (result === null || typeof result !== 'object' || Array.isArray(result)) throw new SandboxBackendProtocolError(backend, 'host returned a non-object command result')
  if (!Number.isSafeInteger(result.exitCode)) throw new SandboxBackendProtocolError(backend, 'host result exitCode must be a safe integer')
  if (typeof result.stdout !== 'string' || typeof result.stderr !== 'string') throw new SandboxBackendProtocolError(backend, 'host result stdout and stderr must be strings')
  if (typeof result.timedOut !== 'boolean' || typeof result.truncated !== 'boolean') throw new SandboxBackendProtocolError(backend, 'host result must explicitly declare timedOut and truncated')
  if (result.resourceId !== undefined && (typeof result.resourceId !== 'string' || !result.resourceId.trim())) throw new SandboxBackendProtocolError(backend, 'host result resourceId must be a non-empty string when present')
  if (result.metadata !== undefined && !isJsonValue(result.metadata)) throw new SandboxBackendProtocolError(backend, 'host result metadata must be JSON-serializable')
  return JSON.stringify({
    backend, command: command.argv, ...(command.cwd === undefined ? {} : { cwd: command.cwd }),
    exitCode: result.exitCode, stdout: result.stdout, stderr: result.stderr, timedOut: result.timedOut, truncated: result.truncated,
    ...(result.resourceId === undefined ? {} : { resourceId: result.resourceId }), ...(result.metadata === undefined ? {} : { metadata: result.metadata }),
  })
}

export async function hostAdapterIsAvailable(host: SandboxHostProbe | undefined): Promise<boolean> {
  const c: unknown = host
  if (c === undefined || c === null || typeof c !== 'object') return false
  const probe = (c as { readonly isAvailable?: unknown }).isAvailable
  if (probe === undefined) return true
  if (typeof probe !== 'function') throw new SandboxBackendAdapterConfigurationError('host', 'isAvailable must be a function when present')
  return await (probe as () => boolean | Promise<boolean>)()
}

export function requiredHost<T>(backend: string, host: T | undefined, operation: string): T {
  const c: unknown = host
  if (c === undefined || c === null || typeof c !== 'object') throw new SandboxBackendAdapterConfigurationError(backend, `a host adapter must be injected before ${operation}`)
  return c as T
}

export function requiredHostMethod<T>(backend: string, host: T | undefined, operation: string, method: string): T {
  const resolved = requiredHost(backend, host, operation)
  if (typeof (resolved as unknown as Record<string, unknown>)[method] !== 'function') throw new SandboxBackendAdapterConfigurationError(backend, `injected host must expose ${method}() before ${operation}`)
  return resolved
}

export function requiredText(backend: string, value: string, field: string): string {
  if (typeof value !== 'string' || !value.trim() || value.includes('\0')) throw new SandboxBackendAdapterConfigurationError(backend, `${field} must be a non-empty string without NUL bytes`)
  return value.trim()
}

export function positiveSafeInteger(backend: string, value: number, field: string): number {
  if (!Number.isSafeInteger(value) || value <= 0) throw new SandboxBackendAdapterConfigurationError(backend, `${field} must be a positive safe integer`, { value })
  return value
}

function commandArgv(backend: string, toolName: string, argsObj: JsonObject): string[] {
  const cmd = argsObj.cmd
  if (typeof cmd !== 'string' || !cmd || cmd.trim() !== cmd || UNSAFE_EXECUTABLE.test(cmd)) throw new SandboxBackendAdapterRequestError(backend, toolName, 'cmd must contain one direct executable name or path without shell syntax', cmd)
  if (argsObj.stdin !== undefined) throw new SandboxBackendAdapterRequestError(backend, toolName, 'stdin is not supported by this sandbox backend; write the input to a workspace file and pass its path', typeof argsObj.stdin === 'string' ? `${argsObj.stdin.length} characters` : argsObj.stdin)
  const args = argsObj.args
  if (args === undefined) return [cmd]
  if (!Array.isArray(args)) throw new SandboxBackendAdapterRequestError(backend, toolName, 'args must be an array of strings without NUL bytes', args)
  const values = [cmd]
  for (const a of args) {
    if (typeof a !== 'string' || a.includes('\0')) throw new SandboxBackendAdapterRequestError(backend, toolName, 'args must be an array of strings without NUL bytes', args)
    values.push(a)
  }
  return values
}

function normalizeToolNames(backend: string, values: Iterable<string>): ReadonlySet<string> {
  if (!values || typeof values !== 'object' || typeof (values as { [Symbol.iterator]?: unknown })[Symbol.iterator] !== 'function') throw new SandboxBackendAdapterConfigurationError(backend, 'allowedTools must be iterable')
  const tools = new Set<string>()
  for (const v of values) {
    if (typeof v !== 'string' || !v.trim() || v.includes('\0')) throw new SandboxBackendAdapterConfigurationError(backend, 'allowedTools must contain non-empty tool names')
    tools.add(v)
  }
  if (!tools.size) throw new SandboxBackendAdapterConfigurationError(backend, 'allowedTools must not be empty')
  return tools
}

function normalizeEnvironment(backend: string, env: Readonly<Record<string, string>> | undefined): Readonly<Record<string, string>> {
  const res: Record<string, string> = {}
  for (const [k, v] of Object.entries(env ?? {})) {
    if (!ENVIRONMENT_NAME.test(k)) throw new SandboxBackendAdapterConfigurationError(backend, `environment variable ${JSON.stringify(k)} is invalid`)
    if (typeof v !== 'string' || v.includes('\0')) throw new SandboxBackendAdapterConfigurationError(backend, `environment variable ${JSON.stringify(k)} must be a string without NUL bytes`)
    res[k] = v
  }
  return Object.freeze(res)
}

function optionalPath(backend: string, v: unknown, field: string, toolName?: string): string | undefined {
  if (v === undefined) return undefined
  if (typeof v !== 'string' || !v.trim() || v.includes('\0')) {
    throw toolName === undefined
      ? new SandboxBackendAdapterConfigurationError(backend, `${field} must be a non-empty string without NUL bytes`)
      : new SandboxBackendAdapterRequestError(backend, toolName, `${field} must be a non-empty path without NUL bytes`, v)
  }
  return v
}

function optionalPositiveInteger(backend: string, toolName: string, argsObj: JsonObject, field: string): number | undefined {
  const v = argsObj[field]
  if (v === undefined) return undefined
  if (typeof v !== 'number' || !Number.isSafeInteger(v) || v <= 0) throw new SandboxBackendAdapterRequestError(backend, toolName, `${field} must be a positive safe integer`, v)
  return v
}

function isJsonValue(v: unknown): v is JsonValue {
  if (v === null || typeof v === 'boolean' || typeof v === 'string') return true
  if (typeof v === 'number') return Number.isFinite(v)
  if (Array.isArray(v)) return v.every(isJsonValue)
  return isPlainRecord(v) && Object.values(v).every(isJsonValue)
}
