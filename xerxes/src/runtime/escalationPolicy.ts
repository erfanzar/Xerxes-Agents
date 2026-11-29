// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import { modelCard } from '../llms/modelCards.js'
import type { DataBoundaryMode } from '../security/boundaryTypes.js'
import { buildCheckFailureAdvisorRequest } from '../tools/advisorTool.js'
import { parseAdvisorConfig } from './advisorBudget.js'
import { renderFindings, type CheckFinding } from './resultChecks.js'

export const ESCALATION_ENV = 'XERXES_ESCALATION'
/** Environment variable that overrides `runtime.escalation.ask_before_cloud`. */
export const ESCALATION_ASK_ENV = 'XERXES_ESCALATION_ASK'

export const ESCALATION_DEFAULT_MAX_LOCAL_RETRIES = 2
export const ESCALATION_DEFAULT_MAX_MODEL_CHANGES = 1
export const ESCALATION_DEFAULT_MAX_ADVISOR_CALLS = 2
export const ESCALATION_DEFAULT_MAX_USD = 1

export interface EscalationConfig { readonly mode: 'off' | 'on'; readonly maxLocalRetries: number; readonly maxModelChanges: number; readonly maxAdvisorCalls: number; readonly maxUsd: number }
export interface EscalationDefaultInput { readonly runtime: Record<string, unknown>; readonly env: Record<string, string | undefined>; readonly model: string; readonly local: () => boolean }
export type EscalationStep =
  | { readonly action: 'accept' }
  | { readonly action: 'retry_local'; readonly feedback: string }
  | { readonly action: 'change_model'; readonly feedback: string }
  | { readonly action: 'ask_advisor'; readonly question: string; readonly context: string }
  | { readonly action: 'stop'; readonly reason: string; readonly findings: readonly CheckFinding[] }
export type EscalationAction = EscalationStep['action']
export interface EscalationOptions {
  readonly config: EscalationConfig; readonly boundaryMode: DataBoundaryMode; readonly touchesPrivate: boolean
  readonly advisorAvailable: boolean; readonly alternateModelAvailable: boolean; readonly taskSummary?: string
}
export interface EscalationAttempt { readonly findings: readonly CheckFinding[]; readonly costUsd?: number }
export interface EscalationSummary {
  readonly attempts: number; readonly localRetries: number; readonly modelChanges: number; readonly advisorCalls: number
  readonly spentUsd: number; readonly unknownCostAttempts: number; readonly lastAction: EscalationAction | undefined
}
interface Score { readonly errors: number; readonly warns: number }

const KNOWN_KEYS = new Set(['mode', 'max_local_retries', 'max_model_changes', 'max_advisor_calls', 'max_usd', 'ask_before_cloud', 'ask_scope'])
const DEFAULT_TASK_SUMMARY = 'The local agent was working on a task and its result failed automated checks.'
const MAX_HISTORY = 64

const TRUE_WORDS = new Set(['1', 'true', 'yes', 'on'])
const FALSE_WORDS = new Set(['0', 'false', 'no', 'off'])

/** How long a yes on the escalation card lasts: one request (the default), or the rest of the task. */
export type EscalationAskScope = 'request' | 'task'
export const ESCALATION_ASK_SCOPES: readonly EscalationAskScope[] = ['request', 'task']

/**
 * `runtime.escalation.ask_scope`: with `task`, the first "Send to cloud" on a
 * task also covers its later requests, as "Allow for this task" does; with
 * `request` (the default) each one asks.
 */
export function parseEscalationAskScope(runtime: Record<string, unknown>): EscalationAskScope {
  const raw = runtime['escalation']
  if (raw === undefined || raw === null) return 'request'
  if (!isRecord(raw)) throw new ValidationError('escalation', 'must be an object', raw)
  const value = raw['ask_scope']
  if (value === undefined || value === null) return 'request'
  if (typeof value === 'string' && (ESCALATION_ASK_SCOPES as readonly string[]).includes(value)) return value as EscalationAskScope
  throw new ValidationError('escalation.ask_scope', `must be one of ${ESCALATION_ASK_SCOPES.join(', ')}`, value)
}

/**
 * Whether escalating to a cloud model asks the person first. On unless
 * `runtime.escalation.ask_before_cloud: false` or `XERXES_ESCALATION_ASK=0`
 * turns it off (the env var wins). A run that cannot ask (a one-shot run, ACP,
 * the SDK) then keeps the work local instead of sending it unasked.
 */
export function parseEscalationAskBeforeCloud(
  runtime: Record<string, unknown>,
  env: Record<string, string | undefined>,
): boolean {
  const fromEnv = env[ESCALATION_ASK_ENV]?.trim().toLowerCase()
  if (fromEnv) {
    if (TRUE_WORDS.has(fromEnv)) return true
    if (FALSE_WORDS.has(fromEnv)) return false
    throw new ValidationError(ESCALATION_ASK_ENV, 'must be one of 1, true, yes, on, 0, false, no, off', env[ESCALATION_ASK_ENV])
  }
  const raw = runtime['escalation']
  if (raw === undefined || raw === null) return true
  if (!isRecord(raw)) throw new ValidationError('escalation', 'must be an object', raw)
  const value = raw['ask_before_cloud']
  if (value === undefined || value === null) return true
  if (typeof value !== 'boolean') throw new ValidationError('escalation.ask_before_cloud', 'must be true or false', value)
  return value
}

function normalizeMode(value: unknown, field: string): 'off' | 'on' {
  const normalized = typeof value === 'string' ? value.trim().toLowerCase() : ''
  if (normalized === 'off' || normalized === 'on') return normalized
  throw new ValidationError(field, "must be 'off' or 'on'", value)
}

function intSetting(source: Record<string, unknown>, key: string, fallback: number, min: number, max: number): number {
  const value = source[key]
  if (value === undefined || value === null) return fallback
  const field = `escalation.${key}`
  if (typeof value !== 'number' || !Number.isInteger(value)) throw new ValidationError(field, 'must be an integer', value)
  if (value < min || value > max) throw new ValidationError(field, `must be between ${min} and ${max}`, value)
  return value
}

export function parseEscalationConfig(runtime: Record<string, unknown>, env: Record<string, string | undefined>, defaultMode: 'off' | 'on' = 'off'): EscalationConfig {
  const raw = runtime['escalation']
  if (raw !== undefined && raw !== null && !isRecord(raw)) throw new ValidationError('escalation', 'must be an object', raw)
  const source = isRecord(raw) ? raw : {}
  for (const key of Object.keys(source)) if (!KNOWN_KEYS.has(key)) throw new ValidationError(`escalation.${key}`, 'unknown setting', source[key])
  const envMode = env[ESCALATION_ENV]?.trim(), fileMode = source['mode']
  const mode = envMode ? normalizeMode(envMode, ESCALATION_ENV)
    : fileMode === undefined || fileMode === null ? defaultMode : normalizeMode(fileMode, 'escalation.mode')
  const rawUsd = source['max_usd']
  let maxUsd = ESCALATION_DEFAULT_MAX_USD
  if (rawUsd !== undefined && rawUsd !== null) {
    if (typeof rawUsd !== 'number' || !Number.isFinite(rawUsd)) throw new ValidationError('escalation.max_usd', 'must be a number', rawUsd)
    if (rawUsd <= 0 || rawUsd > 1000) throw new ValidationError('escalation.max_usd', 'must be greater than 0 and at most 1000', rawUsd)
    maxUsd = rawUsd
  }
  return {
    mode, maxUsd,
    maxLocalRetries: intSetting(source, 'max_local_retries', ESCALATION_DEFAULT_MAX_LOCAL_RETRIES, 0, 10),
    maxModelChanges: intSetting(source, 'max_model_changes', ESCALATION_DEFAULT_MAX_MODEL_CHANGES, 0, 5),
    maxAdvisorCalls: intSetting(source, 'max_advisor_calls', ESCALATION_DEFAULT_MAX_ADVISOR_CALLS, 0, 20),
  }
}

export function defaultEscalationMode(input: EscalationDefaultInput): 'off' | 'on' {
  if (parseAdvisorConfig(input.runtime, input.env).autoOnCheckFail || modelCard(input.model).escalationByDefault) return 'on'
  try { return input.local() ? 'on' : 'off' } catch { return 'off' }
}

const improved = (now: Score, before: Score): boolean => now.errors < before.errors || (now.errors === before.errors && now.warns < before.warns)
const usd = (value: number): string => `$${value.toFixed(4)}`

/** Deterministic per-task escalation controller. Once it returns `stop`, it stays stopped. */
export class EscalationController {
  private attempts = 0
  private localRetries = 0
  private modelChanges = 0
  private advisorCalls = 0
  private spentUsd = 0
  private unknownCostAttempts = 0
  private lastAction: EscalationAction | undefined
  private bestScore: Score | undefined
  private noImprovementStreak = 0
  private readonly history: Array<{ readonly attempt: number; readonly codes: readonly string[]; readonly errors: number; readonly warns: number }> = []
  private stopped: Extract<EscalationStep, { action: 'stop' }> | undefined

  constructor(private readonly options: EscalationOptions) {}

  next(attempt: EscalationAttempt): EscalationStep {
    if (this.stopped !== undefined) return this.stopped
    this.attempts += 1
    if (attempt.costUsd === undefined) this.unknownCostAttempts += 1
    else if (!Number.isFinite(attempt.costUsd) || attempt.costUsd < 0) throw new ValidationError('costUsd', 'must be a non-negative finite number', attempt.costUsd)
    else this.spentUsd += attempt.costUsd

    const errorFindings = attempt.findings.filter(f => f.severity === 'error')
    if (!errorFindings.length) return this.finish({ action: 'accept' })
    const { config } = this.options
    if (config.mode === 'off') return this.stop('escalation off', attempt.findings)
    if (this.spentUsd >= config.maxUsd) return this.stop(`spend limit reached (${usd(this.spentUsd)} of ${usd(config.maxUsd)})`, attempt.findings)

    const score: Score = { errors: errorFindings.length, warns: attempt.findings.length - errorFindings.length }
    if (this.history.length >= MAX_HISTORY) this.history.shift()
    this.history.push({ attempt: this.attempts, codes: [...new Set(errorFindings.map(f => f.code))], errors: score.errors, warns: score.warns })
    const regressed = this.bestScore !== undefined && improved(this.bestScore, score), prevBestErrors = this.bestScore?.errors
    if (this.bestScore === undefined || improved(score, this.bestScore)) { this.bestScore = score; this.noImprovementStreak = 0 }
    else this.noImprovementStreak += 1
    if (this.noImprovementStreak >= 2) return this.stop(`no improvement after ${this.attempts} attempts`, attempt.findings)

    const report = renderFindings(attempt.findings)
    const regressionNote = regressed && prevBestErrors !== undefined && score.errors > prevBestErrors
      ? ` Errors increased compared to an earlier attempt (${prevBestErrors} -> ${score.errors}); narrow or revert the regressed edit instead of compounding changes.`
      : ''
    if (this.localRetries < config.maxLocalRetries) {
      this.localRetries += 1
      return this.finish({
        action: 'retry_local',
        feedback: `${report}\n\nYour result failed these checks. Fix exactly these problems and leave everything else unchanged (local retry ${this.localRetries} of ${config.maxLocalRetries}).${regressionNote}`,
      })
    }
    if (this.options.alternateModelAvailable && this.modelChanges < config.maxModelChanges) {
      this.modelChanges += 1; this.noImprovementStreak = 0
      return this.finish({
        action: 'change_model',
        feedback: `${report}\n\nThe previous model could not fix these checks. Redo the task and make sure each failed check above passes (model change ${this.modelChanges} of ${config.maxModelChanges}).`,
      })
    }
    const advisorBlock = this.advisorBlockReason()
    if (advisorBlock === undefined && this.advisorCalls < config.maxAdvisorCalls) {
      this.advisorCalls += 1; this.noImprovementStreak = 0
      const baseSummary = this.options.taskSummary ?? DEFAULT_TASK_SUMMARY
      const progression = this.history.map(e => `attempt ${e.attempt}: ${e.errors} error(s)${e.codes.length ? `[${e.codes.join(',')}]` : ''}${e.warns > 0 ? `, ${e.warns} warning(s)` : ''}`).join(' -> ')
      const request = buildCheckFailureAdvisorRequest(report, this.history.length > 1 ? `${baseSummary}\nAttempt progression: ${progression}.` : baseSummary)
      return this.finish({ action: 'ask_advisor', question: request.question, context: request.context })
    }
    const parts = [
      `local retries used ${this.localRetries}/${config.maxLocalRetries}`,
      this.options.alternateModelAvailable ? `model changes used ${this.modelChanges}/${config.maxModelChanges}` : 'no alternate model is available',
      advisorBlock ?? `advisor calls used ${this.advisorCalls}/${config.maxAdvisorCalls}`,
    ]
    return this.stop(`escalation exhausted after ${this.attempts} attempts: ${parts.join('; ')}`, attempt.findings)
  }

  summary(): EscalationSummary {
    return {
      attempts: this.attempts, localRetries: this.localRetries, modelChanges: this.modelChanges,
      advisorCalls: this.advisorCalls, spentUsd: this.spentUsd, unknownCostAttempts: this.unknownCostAttempts, lastAction: this.lastAction,
    }
  }

  private advisorBlockReason(): string | undefined {
    const { advisorAvailable, boundaryMode, touchesPrivate } = this.options
    if (!advisorAvailable) return 'no advisor is configured'
    if (boundaryMode === 'private') return 'the cloud advisor is not allowed because the data boundary is private'
    if (touchesPrivate && boundaryMode !== 'off') return `the cloud advisor is not allowed because the task touches private data (data boundary: ${boundaryMode})`
    return undefined
  }

  private finish<T extends EscalationStep>(step: T): T { this.lastAction = step.action; return step }
  private stop(reason: string, findings: readonly CheckFinding[]): EscalationStep { return (this.stopped = this.finish({ action: 'stop' as const, reason, findings })) }
}
