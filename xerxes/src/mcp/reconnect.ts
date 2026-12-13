// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../core/parse.js'
import type { MCPServerConfig } from './types.js'

export interface ReconnectPolicyOptions {
  readonly baseSeconds?: number
  readonly factor?: number
  readonly maxAttempts?: number
  readonly maxSeconds?: number
}

export class ReconnectPolicy {
  readonly baseSeconds: number
  readonly factor: number
  readonly maxAttempts: number
  readonly maxSeconds: number

  constructor(options: ReconnectPolicyOptions = {}) {
    this.maxAttempts = positiveInteger(options.maxAttempts ?? 5, 'maxAttempts')
    this.baseSeconds = positiveNumber(options.baseSeconds ?? 1, 'baseSeconds')
    this.factor = positiveNumber(options.factor ?? 2, 'factor')
    this.maxSeconds = positiveNumber(options.maxSeconds ?? 60, 'maxSeconds')
  }

  delayForAttempt(attempt: number): number {
    return Math.min(this.maxSeconds, this.baseSeconds * this.factor ** (Math.max(1, Math.floor(attempt)) - 1))
  }
}

export class MCPReconnectError extends Error {
  readonly attempts: number
  constructor(message: string, attempts: number) {
    super(scrubCredentials(message))
    this.name = new.target.name
    this.attempts = attempts
  }
}

export interface ReconnectWithBackoffOptions {
  readonly signal?: AbortSignal
  readonly onError?: (attempt: number, error: unknown) => void | Promise<void>
  readonly policy?: ReconnectPolicy | ReconnectPolicyOptions
  readonly sleep?: (seconds: number) => void | Promise<void>
}

export async function reconnectWithBackoff<T>(connect: () => T | Promise<T>, options: ReconnectWithBackoffOptions = {}): Promise<T> {
  const policy = options.policy instanceof ReconnectPolicy ? options.policy : new ReconnectPolicy(options.policy)
  let lastError: unknown
  for (let attempt = 1; attempt <= policy.maxAttempts; attempt += 1) {
    throwIfCancelled(options.signal)
    try { return await connect() }
    catch (error) {
      throwIfCancelled(options.signal)
      lastError = error
      await options.onError?.(attempt, error)
      throwIfCancelled(options.signal)
      if (attempt >= policy.maxAttempts) break
      await waitForRetry(policy.delayForAttempt(attempt), options)
    }
  }
  throw new MCPReconnectError(errorMessage(lastError), policy.maxAttempts)
}

export function scrubCredentials(text: string, secrets: readonly string[] = []): string {
  let scrubbed = text
    .replace(/\b(password)\b\s*(?::|=|\s)\s*['"]?([^\s'";,]+)/gi, '$1=[redacted]')
    .replace(/\b(api[_-]?key)\b\s*(?::|=|\s)\s*['"]?([A-Za-z0-9._-]{8,})/gi, '$1=[redacted]')
    .replace(/\b(token)\b\s*(?::|=|\s)\s*['"]?([A-Za-z0-9._-]{16,})/gi, '$1=[redacted]')
    .replace(/\b(authorization\s*:\s*bearer)\s+([A-Za-z0-9._-]+)/gi, '$1=[redacted]')
    .replace(/\bsk-[A-Za-z0-9_-]{16,}\b/g, '[redacted]')
  for (const secret of secrets) if (secret) scrubbed = scrubbed.replaceAll(secret, '[redacted]')
  return scrubbed
}

export function mcpConfigSecrets(config: MCPServerConfig): readonly string[] {
  const secrets = new Set<string>()
  for (const record of [config.env, config.headers]) {
    for (const value of Object.values(record ?? {})) if (value.length >= 4) secrets.add(value)
  }
  return [...secrets]
}

const positiveInteger = (v: number, name: string): number => {
  if (!Number.isInteger(v) || v < 1) throw new RangeError(`${name} must be an integer of at least 1`)
  return v
}
const positiveNumber = (v: number, name: string): number => {
  if (!Number.isFinite(v) || v <= 0) throw new RangeError(`${name} must be positive`)
  return v
}
const throwIfCancelled = (signal?: AbortSignal): void => {
  if (signal?.aborted) throw new DOMException('MCP reconnect cancelled', 'AbortError')
}

function waitForRetry(seconds: number, options: ReconnectWithBackoffOptions): Promise<void> {
  return new Promise((resolve, reject) => {
    const signal = options.signal
    let timer: ReturnType<typeof setTimeout> | undefined
    const finish = (error?: unknown) => {
      if (timer !== undefined) clearTimeout(timer)
      signal?.removeEventListener('abort', abort)
      if (error !== undefined) reject(error); else resolve()
    }
    const abort = () => finish(new DOMException('MCP reconnect cancelled', 'AbortError'))
    signal?.addEventListener('abort', abort, { once: true })
    if (signal?.aborted) { abort(); return }
    if (options.sleep) Promise.resolve().then(() => options.sleep!(seconds)).then(() => finish(), finish)
    else { timer = setTimeout(() => finish(), seconds * 1_000); timer.unref?.() }
  })
}
