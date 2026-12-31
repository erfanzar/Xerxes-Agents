// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ModelCallBudgetError, ModelTokenBudgetError } from '../llms/callBudget.js'
import { classifyError, ErrorKind } from '../runtime/errorClassifier.js'

const SIGNED_OUT = /failed to authenticate|not logged in|please run \/login|(?:oauth|session|token|sign-?in|login)\b.{0,24}\bexpired/i

/** `busy` clears by itself within seconds or minutes. `limit` and `signIn` need the owner. */
export type FactoryFailureKind = 'busy' | 'limit' | 'signIn' | 'connection' | 'early' | 'unknown'
const RETRYABLE = new Set<FactoryFailureKind>(['busy', 'connection', 'early', 'unknown'])
const STEPS: Readonly<Record<FactoryFailureKind, readonly number[]>> = {
  busy: [10_000, 30_000, 60_000, 120_000, 300_000], connection: [2_000, 10_000, 30_000, 60_000, 120_000],
  early: [500, 2_000], unknown: [1_500, 6_000], limit: [], signIn: [],
}

function describe(detail: unknown, model: string): { kind: FactoryFailureKind; message: string } | undefined {
  if (typeof detail !== 'string' || !detail.trim()) return undefined
  const { kind } = classifyError(new Error(detail))
  if (kind === ErrorKind.QUOTA_EXCEEDED || /usage limit/i.test(detail)) {
    return { kind: 'limit', message: 'The selected model has reached its usage limit. Continue later, or choose another model and continue from here.' }
  }
  if (kind === ErrorKind.RATE_LIMIT) return { kind: 'busy', message: 'The selected model has reached its usage limit for now. Continue in a few minutes, or choose another model.' }
  if (kind === ErrorKind.AUTH || SIGNED_OUT.test(detail)) {
    return { kind: 'signIn', message: model.startsWith('claude-code/')
      ? 'Your Claude Code sign-in is not working. Run "claude auth login" in a terminal, then retry.'
      : 'The provider rejected your sign-in for the selected model. Sign in again in Settings, then retry.' }
  }
  if (kind === ErrorKind.PROVIDER_DOWN || kind === ErrorKind.TIMEOUT || kind === ErrorKind.TRANSIENT) {
    return { kind: 'connection', message: 'The selected model could not be reached. Check your connection, then retry.' }
  }
  return undefined
}

/** Why a worker's model call failed, in our own words. Provider text can quote
 * the request, so it picks a sentence and never becomes part of one. */
export function factoryFailure(detail: unknown, model: string): string | undefined { return describe(detail, model)?.message }

/** A failure whose message is safe to show as written. */
export class FactoryWorkerFailure extends Error {
  constructor(message: string, readonly kind: FactoryFailureKind = 'unknown') { super(message) }
  static from(detail: unknown, model: string, role: string): FactoryWorkerFailure {
    const known = describe(detail, model)
    return new FactoryWorkerFailure(known?.message ?? `The ${role} could not finish. Check the selected model, then continue.`, known?.kind)
  }
}

/** The job itself is no longer valid here. Trying again cannot help. */
export class FactoryJobLost extends Error {}

export function factoryFailureKind(error: unknown): FactoryFailureKind | undefined {
  if (error instanceof FactoryWorkerFailure) return error.kind
  if (error instanceof FactoryJobLost || error instanceof ModelCallBudgetError || error instanceof ModelTokenBudgetError) return undefined
  // Policy and configuration refusals repeat exactly. Everything else may be a passing fault.
  if (error instanceof Error && ['DataBoundaryError', 'ValidationError', 'ConfigurationError', 'LocalProviderRelayError', 'AbortError'].includes(error.name)) return undefined
  return 'unknown'
}

/** Milliseconds before the next try, or nothing when only the owner can help. `attempt` starts at 1. */
export function factoryRetryDelay(error: unknown, attempt: number): number | undefined {
  const kind = factoryFailureKind(error)
  return kind && RETRYABLE.has(kind) ? STEPS[kind][attempt - 1] : undefined
}
