// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { FactoryRun, FactoryWindow } from './factory.js'
import { parseFactoryPreviewEvidence, type FactoryPreviewEvidence } from './factoryPreview.js'
import { parseFactoryComparison, type FactoryComparison } from './factoryReplay.js'
import { isPlainObject as object } from './wireSchema.js'

export const FACTORY_SPECIALISTS = ['code', 'security', 'ui', 'ux'] as const
export type FactorySpecialist = typeof FACTORY_SPECIALISTS[number]
export type FactoryIssue = FactorySpecialist | 'check' | 'runner' | 'escalated' | 'incomplete'
export interface FactoryStats {
  readonly elapsedMs: number; readonly waitMs: number; readonly calls: number
  readonly inputTokens: number; readonly outputTokens: number; readonly complete: boolean; readonly estimatedUsd?: number
  readonly interventions: number; readonly checks: number; readonly workers: number
}
export interface FactoryWorkflow {
  readonly version: string; readonly window: FactoryWindow; readonly model: string; readonly binding: string
  readonly fullReview: boolean; readonly earlyPreflight: boolean; readonly render: boolean
  readonly required: readonly FactorySpecialist[]
  /** Checks may use ports on this computer and compile GPU shaders. Absent unless the owner allowed it. */
  readonly localAccess?: true
}
export interface FactoryVerdict {
  readonly specialist: FactorySpecialist | 'final'
  readonly decision: 'pass' | 'changes' | 'escalate'
  readonly summary: string; readonly parts: number
}
export interface FactoryRound {
  readonly number: number; readonly reviewId: string; readonly parts: number; readonly required: readonly FactorySpecialist[]
  readonly checks: readonly { description: string; command: string; exitCode: number; excerpt: string }[]
  readonly verdicts: readonly FactoryVerdict[]; readonly final?: FactoryVerdict
  readonly decision: 'checking' | 'reviewing' | 'repair' | 'escalate' | 'pass' | 'interrupted'
  readonly workflowVersion: string; readonly gate: string
}
export interface FactoryHistory {
  readonly startedAt?: number; readonly handoffAt?: number; readonly waitingFor?: string
  readonly workflow?: FactoryWorkflow; readonly stats?: FactoryStats; readonly issues?: readonly FactoryIssue[]
  readonly rounds?: readonly FactoryRound[]; readonly scenario?: string
  readonly cases?: readonly { kind: 'success' | 'negative'; description: string }[]
  readonly base?: string; readonly snapshotTree?: string; readonly replayUnavailable?: string
  readonly comparison?: FactoryComparison; readonly replayError?: string; readonly rendered?: FactoryPreviewEvidence
  readonly overlaps?: readonly string[]
}

const number = (n: unknown, min = 0): n is number => typeof n === 'number' && Number.isSafeInteger(n) && n >= min
const text = (s: unknown, max: number): s is string => typeof s === 'string' && !!s.trim() && !s.includes('\0') && s.length <= max
const hash = (s: unknown): s is string => typeof s === 'string' && /^[0-9a-f]{64}$/.test(s)
const ref = (s: unknown) => typeof s === 'string' && /^(?:[0-9a-f]{40}|[0-9a-f]{64})$/.test(s)
const version = (s: unknown) => typeof s === 'string' && /^[\w.-]{1,128}$/.test(s)
const specialist = (v: unknown): v is FactorySpecialist => FACTORY_SPECIALISTS.some(x => x === v)
const required = (v: unknown): v is FactorySpecialist[] => Array.isArray(v) && v.length <= 4 && v[0] === 'code'
  && v.every(specialist) && new Set(v).size === v.length && v.includes('ui') === v.includes('ux')
export function isFactoryIssue(v: unknown): v is FactoryIssue {
  return specialist(v) || v === 'runner' || v === 'check' || v === 'escalated' || v === 'incomplete'
}
export function isFactoryStats(v: unknown): v is FactoryStats {
  return object(v) && Object.keys(v).every(k => ['elapsedMs','waitMs','calls','inputTokens','outputTokens','complete','estimatedUsd','interventions','checks','workers'].includes(k))
    && [v.elapsedMs, v.waitMs, v.calls, v.inputTokens, v.outputTokens, v.interventions, v.checks, v.workers].every(n => number(n))
    && typeof v.complete === 'boolean' && (v.estimatedUsd === undefined || (v.complete && typeof v.estimatedUsd === 'number' && Number.isFinite(v.estimatedUsd) && v.estimatedUsd >= 0))
}
function workflow(v: unknown): v is FactoryWorkflow {
  return object(v) && version(v.version) && (v.window === 'standard' || v.window === 'extended' || v.window === 'open') && text(v.model, 512) && hash(v.binding)
    && typeof v.earlyPreflight === 'boolean' && typeof v.fullReview === 'boolean' && typeof v.render === 'boolean'
    && required(v.required) && (!v.fullReview || v.required.length === 4) && (v.localAccess === undefined || v.localAccess === true) && Object.keys(v).length === (v.localAccess === undefined ? 8 : 9)
}
function verdict(v: unknown, parts: number, final = false): v is FactoryVerdict {
  return object(v) && Object.keys(v).length === 4 && (final ? v.specialist === 'final' : specialist(v.specialist))
    && (v.decision === 'pass' || v.decision === 'changes' || v.decision === 'escalate') && v.parts === parts && text(v.summary, 8000)
}
function round(v: unknown): v is FactoryRound {
  if (!object(v) || !number(v.number, 1) || !hash(v.reviewId) || !hash(v.gate) || !version(v.workflowVersion) || !number(v.parts, 1) || v.parts > 44
    || !required(v.required) || !Array.isArray(v.checks) || v.checks.length > 24 || !Array.isArray(v.verdicts) || v.verdicts.length > 4
    || typeof v.decision !== 'string' || !['checking', 'reviewing', 'repair', 'pass', 'escalate', 'interrupted'].includes(v.decision)) return false
  const { parts, required: roles, verdicts, checks, final } = v
  if (!checks.every(c => object(c) && Object.keys(c).length === 4 && text(c.command, 2048) && text(c.description, 600) && number(c.exitCode)
    && typeof c.excerpt === 'string' && c.excerpt.length <= 512) || !verdicts.every(d => verdict(d, parts) && roles.some(role => role === d.specialist))
    || new Set(verdicts.map(d => d.specialist)).size !== verdicts.length || (verdicts.length && (!checks.length || checks.some(c => c.exitCode !== 0)))) return false
  if (final !== undefined && (!verdict(final, parts, true) || verdicts.length !== roles.length || verdicts.some(d => d.decision !== 'pass'))) return false
  return v.decision !== 'pass' || final?.decision === 'pass'
}

export function validFactoryHistory(v: Record<string, unknown>): boolean {
  if ((v.startedAt !== undefined && !number(v.startedAt)) || (v.handoffAt !== undefined && !number(v.handoffAt))
    || (v.waitingFor !== undefined && (!text(v.waitingFor, 128) || v.waitingFor === v.id || !/^[\w-]+$/.test(v.waitingFor)))
    || (v.workflow !== undefined && (!workflow(v.workflow) || v.workflow.model !== v.model))
    || (v.issues !== undefined && (!Array.isArray(v.issues) || v.issues.length > 8 || !v.issues.every(isFactoryIssue) || new Set(v.issues).size !== v.issues.length))
    || (v.stats !== undefined && !isFactoryStats(v.stats)) || (v.scenario !== undefined && !text(v.scenario, 8000))
    || (v.cases !== undefined && (!Array.isArray(v.cases) || !v.cases.length || v.cases.length > 12 || !v.cases.every(c => object(c) && (c.kind === 'success' || c.kind === 'negative') && text(c.description, 4000))))
    || (v.snapshotTree !== undefined && (!ref(v.snapshotTree) || !v.base)) || (v.base !== undefined && !ref(v.base))
    || (v.replayUnavailable !== undefined && !text(v.replayUnavailable, 400)) || (v.comparison !== undefined && !parseFactoryComparison(v.comparison))
    || (v.replayError !== undefined && (!text(v.replayError, 400) || v.comparison !== undefined || v.replayUnavailable !== undefined))
    || (v.overlaps !== undefined && (!Array.isArray(v.overlaps) || v.overlaps.length > 20 || !v.overlaps.every(s => text(s, 1024))))
    || (v.rounds !== undefined && (!Array.isArray(v.rounds) || v.rounds.length > 12 || !v.rounds.every(round)
      || v.rounds.some((r, i, all) => i && r.number !== all[i - 1]!.number + 1) || JSON.stringify(v.rounds).length > 600_000))) return false
  if (v.rendered !== undefined) {
    const evidence = parseFactoryPreviewEvidence(v.rendered)
    if (!evidence || !Array.isArray(v.rounds) || evidence.reviewId !== v.rounds.at(-1)?.reviewId || !object(v.preview) || evidence.path !== v.preview.path) return false
  }
  return true
}

export function validFactoryHandoff(run: FactoryRun): boolean {
  const { workflow: recipe, rounds, evidence } = run
  if (!recipe) return !rounds && !run.startedAt && !run.stats // legacy verified handoffs only
  const last = rounds?.at(-1)
  return !!last && last.reviewId === run.reviewId && last.decision === 'pass' && last.workflowVersion === recipe.version
    && recipe.required.every(role => last.required.includes(role)) && last.checks.length === evidence.length
    && last.checks.every((c, i) => c.exitCode === 0 && c.command === evidence[i]?.command && c.description === evidence[i]?.description)
    && (!recipe.render || run.rendered?.status === 'passed')
}
