// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { AsyncLocalStorage } from 'node:async_hooks'

export type ModelCallReceipt = (usage?: { readonly inputTokens: number; readonly outputTokens: number; readonly cacheReadTokens?: number; readonly cacheCreationTokens?: number }, completed?: boolean) => void
export interface ModelCallUsage {
  readonly input_tokens: number; readonly output_tokens: number; readonly measured_calls: number
  readonly settled_calls: number; readonly pending_calls: number; readonly complete: boolean
}
export interface TokenAdmissionBudget { readonly maximum: number; readonly priorTokens: number; readonly priorComplete: boolean }
export type ModelCallBinding = { readonly kind: 'goal'; readonly sessionId: string; readonly goalId: string } | { readonly kind: 'unrecoverable' }

export interface ModelCallScope {
  readonly scopeKey?: string; readonly recoveryBinding?: ModelCallBinding; readonly maximum?: number | undefined
  readonly used: number; readonly available: boolean; readonly exhausted: boolean
  readonly persistenceError?: Error | undefined; readonly tokenFailure?: Error | undefined
  assertAdmission(): void; charge(): ModelCallReceipt; fork?(): ModelCallScope | undefined
}

export class ModelUsageCheckpointError extends Error {
  constructor(cause: unknown) { super('Could not persist model usage checkpoint', { cause }); this.name = 'ModelUsageCheckpointError' }
}
export class ModelTokenBudgetError extends Error {
  constructor(message: string) { super(message); this.name = 'ModelTokenBudgetError' }
}
export class ModelCallBudgetError extends Error {
  constructor(readonly used: number, readonly maximum: number | undefined, closed = false) {
    super(closed ? 'Scheduled model-call scope has ended' : `Model call budget exhausted (${used}/${maximum})`)
    this.name = 'ModelCallBudgetError'
  }
}

export class ModelCallBudget {
  private admitted = 0; private denied = false; private closed = false; private settled = 0; private measured = 0
  private inputTokens = 0; private outputTokens = 0
  private checkpointFailure: Error | undefined; private deniedTokens: ModelTokenBudgetError | undefined

  constructor(readonly maximum?: number, private readonly checkpoint?: (usage: ModelCallUsage) => void, private readonly tokens?: TokenAdmissionBudget) {
    if (maximum !== undefined && (!Number.isSafeInteger(maximum) || maximum < 1 || maximum > 10000)) throw new Error('Model call limit must be an integer from 1 to 10000')
    if (tokens && (![tokens.maximum, tokens.priorTokens].every(n => Number.isSafeInteger(n) && n >= 0) || tokens.maximum < 1 || typeof tokens.priorComplete !== 'boolean')) throw new Error('Invalid token admission budget')
  }

  get used(): number { return this.admitted }
  get exhausted(): boolean { return this.denied }
  get persistenceError(): Error | undefined { return this.checkpointFailure }
  get tokenFailure(): ModelTokenBudgetError | undefined { return this.deniedTokens }
  get available(): boolean { return !this.closed && !this.tokenError() && (this.maximum === undefined || this.admitted < this.maximum) }
  get usage(): ModelCallUsage {
    return { input_tokens: this.inputTokens, output_tokens: this.outputTokens, measured_calls: this.measured, settled_calls: this.settled, pending_calls: this.admitted - this.settled, complete: this.measured === this.admitted }
  }

  private tokenError(): ModelTokenBudgetError | undefined {
    if (!this.tokens) return
    if (!this.tokens.priorComplete || this.measured < this.settled) return new ModelTokenBudgetError('Token usage is incomplete; further calls are blocked by the total budget')
    const total = this.tokens.priorTokens + this.inputTokens + this.outputTokens
    if (total >= this.tokens.maximum) return new ModelTokenBudgetError(`Total token admission budget exhausted (${total}/${this.tokens.maximum})`)
  }

  assertAdmission(): void {
    if (this.checkpointFailure) throw this.checkpointFailure
    const err = this.tokenError()
    if (err) { this.deniedTokens = err; throw err }
    if (!this.available) { this.denied = true; throw new ModelCallBudgetError(this.admitted, this.maximum, this.closed) }
  }

  charge(): ModelCallReceipt {
    this.assertAdmission(); this.admitted++; this.persist()
    let recorded = false
    return (usage, completed = true) => {
      if (recorded) return
      recorded = true; this.settled++
      if (usage && [usage.inputTokens, usage.outputTokens, usage.cacheReadTokens ?? 0, usage.cacheCreationTokens ?? 0].every(n => Number.isSafeInteger(n) && n >= 0)) {
        const input = this.inputTokens + usage.inputTokens + (usage.cacheReadTokens ?? 0) + (usage.cacheCreationTokens ?? 0), output = this.outputTokens + usage.outputTokens
        if (!Number.isSafeInteger(input) || !Number.isSafeInteger(output) || !Number.isSafeInteger(input + output)) {
          if (!this.closed) try { this.persist() } catch { /* recorded on checkpointFailure */ }
          this.closed = true; this.deniedTokens = new ModelTokenBudgetError('Model token accounting overflow'); throw this.deniedTokens
        }
        this.inputTokens = input; this.outputTokens = output
        if (completed) this.measured++
      }
      if (!this.closed) this.persist()
    }
  }

  private persist(): void {
    try { this.checkpoint?.(this.usage) } catch (cause) { this.closed = true; this.checkpointFailure = new ModelUsageCheckpointError(cause); throw this.checkpointFailure }
  }
  close(): void { this.closed = true }
}

const activeBudgets = new AsyncLocalStorage<readonly ModelCallScope[]>()

export const withModelCallBudget = <T>(budget: ModelCallScope, work: () => T): T => {
  const parents = activeBudgets.getStore() ?? []
  return parents.includes(budget) ? work() : activeBudgets.run([...parents, budget], work)
}
export const captureModelCallScopes = (): readonly ModelCallScope[] =>
  (activeBudgets.getStore() ?? []).flatMap(s => { const c = s.fork ? s.fork() : s; return c ? [c] : [] })

export function serializeModelCallScopes(scopes: readonly ModelCallScope[]): readonly ModelCallBinding[] {
  if (scopes.length > 64) return Object.freeze([{ kind: 'unrecoverable' }])
  const validId = (v: unknown) => typeof v === 'string' && v.length > 0 && v.trim() === v && v.length <= 256
  return Object.freeze(scopes.map(s => {
    const b = s.recoveryBinding
    if (!b || b.kind === 'unrecoverable') return { kind: 'unrecoverable' as const }
    if (b.kind !== 'goal' || !validId(b.sessionId) || !validId(b.goalId)) throw new Error('Invalid model-call recovery binding')
    return Object.freeze({ kind: 'goal' as const, sessionId: b.sessionId, goalId: b.goalId })
  }))
}

export function withCapturedModelCallScopes<T>(scopes: readonly ModelCallScope[], work: () => T): T {
  const merged = new Map<unknown, ModelCallScope>()
  for (const s of [...(activeBudgets.getStore() ?? []), ...scopes]) merged.set(s.scopeKey ?? s, s)
  return activeBudgets.run([...merged.values()], work)
}

export const withIndependentModelCallBudget = <T>(budget: ModelCallBudget, work: () => T): T => activeBudgets.run([budget], work)
export const optionalModelCallAvailable = (): boolean => activeBudgets.getStore()?.every(b => b.available) ?? true

export function chargeModelCall(): ModelCallReceipt | undefined {
  const budgets = activeBudgets.getStore()
  if (!budgets?.length) return undefined
  for (const b of budgets) b.assertAdmission()
  const receipts: ModelCallReceipt[] = []
  try { for (const b of budgets) receipts.push(b.charge()) } catch (error) {
    for (const r of receipts) try { r(undefined, false) } catch { /* retain admission failure */ }
    throw error
  }
  return (usage, completed) => {
    let failure: { error: unknown } | undefined
    for (const r of receipts) try { r(usage, completed) } catch (error) { failure ??= { error } }
    if (failure) throw failure.error
  }
}

export function assertModelCallBudget(): void {
  for (const b of activeBudgets.getStore() ?? []) {
    if (b.persistenceError) throw b.persistenceError
    if (b.tokenFailure) throw b.tokenFailure
    if (b.exhausted) throw new ModelCallBudgetError(b.used, b.maximum)
  }
}
