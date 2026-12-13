// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { finiteNumber, isRecord } from '../core/parse.js'

export type GoalId = string
export interface GoalRef { readonly id: GoalId; readonly revision: number }
export type GoalPhase = 'active' | 'paused' | 'blocked' | 'complete'
export type GoalActivation = 'armed' | 'disarmed'
export interface GoalBlockReason { readonly code: string; readonly message: string }
export interface GoalCriterionSpec { readonly id: string; readonly description: string }
export type GoalCriterionEvidence = { readonly summary: string; readonly recordedAt: number } & (
  | { readonly kind?: 'tool-result'; readonly toolCallId: string; readonly decisionId?: never }
  | { readonly kind: 'user-decision'; readonly decisionId: string; readonly toolCallId?: never }
)
export interface GoalCriterion extends GoalCriterionSpec { readonly evidence?: GoalCriterionEvidence }
export interface GoalSnapshot extends GoalRef {
  readonly objective: string; readonly currentMilestone?: string; readonly phase: GoalPhase; readonly blockedReason?: GoalBlockReason
  readonly maxGoalRounds: number; readonly maxDurationMs?: number; readonly maxTotalTokens?: number; readonly criteria?: readonly GoalCriterion[]
}
export interface GoalView extends GoalSnapshot { readonly roundsStarted: number; readonly createdAt: number; readonly updatedAt: number; readonly activation: GoalActivation }
export type GoalOperation = 'create' | 'edit' | 'pause' | 'resume' | 'complete' | 'block' | 'round' | 'evidence' | 'milestone' | 'clear'
export interface GoalSnapshotChange { readonly kind: 'goal/change'; readonly version: 1; readonly operation: Exclude<GoalOperation, 'clear'>; readonly goal: GoalSnapshot; readonly roundsStarted: number; readonly createdAt: number; readonly updatedAt: number }
export interface GoalClearChange { readonly kind: 'goal/change'; readonly version: 1; readonly operation: 'clear'; readonly cleared: GoalRef; readonly clearedAt: number }
export type GoalChange = GoalSnapshotChange | GoalClearChange
export interface GoalMessageSource { readonly kind: 'goal'; readonly goalId: GoalId; readonly revision: number; readonly round: number }
export type GoalErrorCode =
  | 'GOAL_NOT_FOUND' | 'GOAL_ALREADY_EXISTS' | 'GOAL_STALE_REVISION' | 'GOAL_INVALID_OBJECTIVE'
  | 'GOAL_INVALID_MAX_ROUNDS' | 'GOAL_INVALID_BLOCK_REASON' | 'GOAL_INVALID_CRITERIA' | 'GOAL_INVALID_EVIDENCE'
  | 'GOAL_INVALID_EDIT' | 'GOAL_INVALID_TRANSITION' | 'GOAL_ROUNDS_EXHAUSTED' | 'GOAL_INVALID_DURATION'
  | 'GOAL_INVALID_TOTAL_TOKENS' | 'GOAL_INVALID_MILESTONE' | 'GOAL_TIME_EXHAUSTED'
export class GoalError extends Error {
  constructor(message: string, readonly code: GoalErrorCode) { super(message); this.name = 'GoalError' }
}
export interface FoldedGoal { readonly goal?: GoalSnapshot; readonly roundsStarted: number; readonly createdAt?: number; readonly updatedAt?: number; readonly lastRef?: GoalRef }
export interface CreateGoalRequest {
  readonly objective: string; readonly currentMilestone?: string; readonly maxGoalRounds?: number
  readonly maxDurationMs?: number; readonly maxTotalTokens?: number; readonly criteria?: readonly GoalCriterionSpec[]
}
export interface EditGoalRequest {
  readonly objective?: string; readonly currentMilestone?: string | null; readonly maxGoalRounds?: number
  readonly maxDurationMs?: number | null; readonly maxTotalTokens?: number | null; readonly criteria?: readonly GoalCriterionSpec[]
}

export const DEFAULT_MAX_GOAL_ROUNDS = Number.MAX_SAFE_INTEGER
export const MAX_GOAL_DURATION_MS = Number.MAX_SAFE_INTEGER
export const MAX_GOAL_TOTAL_TOKENS = Number.MAX_SAFE_INTEGER
export const MAX_OBJECTIVE_CHARS = 4_000
export const MAX_GOAL_CHANGES = 256
export const MAX_GOAL_CRITERIA = 32
export const MAX_CRITERION_ID_CHARS = 80
export const MAX_CRITERION_DESCRIPTION_CHARS = 1_000
export const MAX_EVIDENCE_TOOL_CALL_ID_CHARS = 200
export const MAX_EVIDENCE_DECISION_ID_CHARS = 200
export const MAX_EVIDENCE_SUMMARY_CHARS = 2_000
export const MAX_CRITERIA_JSON_BYTES = 32 * 1024
export const MAX_CURRENT_MILESTONE_CHARS = 1_000
export const GOAL_CHANGES_KEY = 'goal_changes'

const MAX_ACTIVATIONS = 4_096
const SNAPSHOT_OPS = new Set<string>(['create', 'edit', 'pause', 'resume', 'complete', 'block', 'round', 'evidence', 'milestone'])
const activations = new Map<string, GoalActivation>()

function setActivation(sessionId: string, state: GoalActivation): void {
  if (state === 'disarmed') { activations.delete(sessionId); return }
  if (!activations.has(sessionId) && activations.size >= MAX_ACTIVATIONS) {
    const oldest = activations.keys().next().value
    if (oldest !== undefined) activations.delete(oldest)
  }
  activations.set(sessionId, 'armed')
}

export function readGoalChanges(metadata: Readonly<Record<string, unknown>>): readonly GoalChange[] {
  const raw = metadata[GOAL_CHANGES_KEY]
  if (!Array.isArray(raw)) return []
  return raw.filter((entry): entry is GoalChange => {
    if (isGoalChange(entry)) return true
    if (isRecord(entry) && entry.kind === 'goal/change' && entry.version === 1) rejectLog('malformed goal change')
    return false
  })
}

export function foldGoalChanges(changes: readonly GoalChange[]): FoldedGoal {
  let folded: FoldedGoal = { roundsStarted: 0 }
  for (const [index, change] of changes.entries()) {
    if (!isGoalChange(change)) rejectLog(`malformed goal change at index ${index}`)
    if (index === 0 && change.operation !== 'create' && change.operation !== 'clear') {
      if (change.goal.phase === 'complete') assertCompleteCriteria(change.goal)
      validateGoalDuration(change.goal, change.createdAt)
      folded = { goal: change.goal, roundsStarted: change.roundsStarted, createdAt: change.createdAt, updatedAt: change.updatedAt, lastRef: { id: change.goal.id, revision: change.goal.revision } }
      continue
    }
    if (change.operation === 'clear') {
      assertChain(folded.goal, change.cleared, 'clear')
      folded = { roundsStarted: 0, lastRef: change.cleared }
      continue
    }
    const { goal, operation: op } = change
    validateGoalDuration(goal, folded.createdAt ?? change.createdAt)
    if (op === 'create') {
      if (folded.goal && folded.goal.phase !== 'complete') rejectLog(`create over a goal in phase "${folded.goal.phase}"`)
      if (goal.revision !== 1) rejectLog('create must start at revision 1')
      if (change.roundsStarted !== 0) rejectLog('create must start with zero rounds')
      assertNoCriteriaEvidence(goal)
    } else {
      const prev = assertChain(folded.goal, goal, op)
      if (op !== 'round' && change.roundsStarted !== folded.roundsStarted) rejectLog(`${op} must not change the round count`)
      if (op === 'round') {
        if (prev.phase !== 'active') rejectLog('round admitted against a non-active goal')
        if (change.roundsStarted !== folded.roundsStarted + 1) rejectLog('round numbers must be consecutive')
        if (change.roundsStarted > goal.maxGoalRounds) rejectLog('round admitted past the cap')
        assertPreservedFields(prev, goal, op, true)
      } else if (op === 'evidence') {
        validateEvidenceTransition(prev, goal)
        if (prev.currentMilestone !== goal.currentMilestone) rejectLog('evidence must preserve current milestone')
      } else if (op === 'edit') {
        validateEditCriteriaTransition(prev, goal)
      } else if (op === 'milestone') {
        if (prev.phase === 'complete') rejectLog('milestone cannot change a completed goal')
        if (prev.objective !== goal.objective) rejectLog('milestone must preserve objective')
        if (prev.phase !== goal.phase) rejectLog('milestone must preserve phase')
        if (!sameOptionalBlockReason(prev.blockedReason, goal.blockedReason)) rejectLog('milestone must preserve blocker')
        if (prev.maxGoalRounds !== goal.maxGoalRounds) rejectLog('milestone must preserve max rounds')
        assertPreservedFields(prev, goal, op, false)
      } else assertPreservedFields(prev, goal, op, true)
    }
    if (change.roundsStarted < 0) rejectLog('round count must not be negative')
    if (goal.phase === 'complete') assertCompleteCriteria(goal)
    folded = {
      goal, roundsStarted: change.roundsStarted,
      createdAt: op === 'create' ? change.createdAt : folded.createdAt ?? change.createdAt,
      updatedAt: change.updatedAt, lastRef: { id: goal.id, revision: goal.revision },
    }
  }
  return folded
}

export function getGoal(metadata: Readonly<Record<string, unknown>>, sessionId: string): GoalView | undefined {
  const folded = foldGoalChanges(readGoalChanges(metadata))
  if (!folded.goal) return undefined
  return Object.freeze({ ...folded.goal, roundsStarted: folded.roundsStarted, createdAt: folded.createdAt ?? 0, updatedAt: folded.updatedAt ?? 0, activation: activations.get(sessionId) ?? 'disarmed' })
}

export function createGoal(metadata: Record<string, unknown>, sessionId: string, request: CreateGoalRequest, now: number): GoalView {
  const current = getGoal(metadata, sessionId)
  if (current && current.phase !== 'complete') throw new GoalError(`goal "${current.id}" already exists with phase "${current.phase}"`, 'GOAL_ALREADY_EXISTS')
  const objective = requireObjective(request.objective)
  const currentMilestone = parseMilestone(request.currentMilestone)
  const maxGoalRounds = requireCap(request.maxGoalRounds ?? DEFAULT_MAX_GOAL_ROUNDS, 'max_goal_rounds must be a positive integer', 'GOAL_INVALID_MAX_ROUNDS')
  const maxDurationMs = parseDuration(request.maxDurationMs, now)
  const maxTotalTokens = parseTokens(request.maxTotalTokens)
  const criteria = request.criteria === undefined ? undefined : requireCriteria(request.criteria)
  const snapshot = buildSnapshot({ id: `goal_${crypto.randomUUID()}`, revision: 1, objective, phase: 'active', maxGoalRounds }, currentMilestone, maxDurationMs, maxTotalTokens, criteria)
  writeSnapshot(metadata, 'create', snapshot, 0, now, now)
  setActivation(sessionId, 'armed')
  return getGoal(metadata, sessionId)!
}

export function editGoal(metadata: Record<string, unknown>, sessionId: string, ref: GoalRef, request: EditGoalRequest, now: number): GoalView {
  const current = expectCurrent(metadata, sessionId, ref)
  if (request.objective === undefined && request.currentMilestone === undefined && request.maxGoalRounds === undefined
    && request.maxDurationMs === undefined && request.maxTotalTokens === undefined && request.criteria === undefined) {
    throw new GoalError('edit requires an objective, current_milestone, max_goal_rounds, max_duration_ms, max_total_tokens, or criteria', 'GOAL_INVALID_EDIT')
  }
  if (request.currentMilestone !== undefined && current.phase === 'complete') throw new GoalError(`cannot edit current_milestone on completed goal "${current.id}"`, 'GOAL_INVALID_TRANSITION')
  const objective = request.objective === undefined ? current.objective : requireObjective(request.objective)
  const objectiveChanged = objective !== current.objective
  const currentMilestone = request.currentMilestone === undefined ? (objectiveChanged ? undefined : current.currentMilestone) : parseMilestone(request.currentMilestone)
  const maxGoalRounds = request.maxGoalRounds === undefined ? current.maxGoalRounds : requireCap(request.maxGoalRounds, 'max_goal_rounds must be a positive integer', 'GOAL_INVALID_MAX_ROUNDS')
  const maxDurationMs = request.maxDurationMs === undefined ? current.maxDurationMs : parseDuration(request.maxDurationMs, current.createdAt)
  const maxTotalTokens = request.maxTotalTokens === undefined ? current.maxTotalTokens : parseTokens(request.maxTotalTokens)
  const criteria = request.criteria === undefined ? copyCriteria(current.criteria, !objectiveChanged) : mergeCriteria(requireCriteria(request.criteria), current.criteria, !objectiveChanged)
  const { currentMilestone: _m, maxDurationMs: _d, maxTotalTokens: _t, criteria: _c, ...rest } = current
  const next = buildSnapshot({ ...rest, objective, maxGoalRounds }, currentMilestone, maxDurationMs, maxTotalTokens, criteria)
  if (next.phase === 'complete') assertCompleteCriteria(next)
  return commit(metadata, sessionId, 'edit', next, undefined, now)
}

export function setGoalMilestone(metadata: Record<string, unknown>, sessionId: string, ref: GoalRef, value: string | null, now: number): GoalView {
  const current = expectCurrent(metadata, sessionId, ref)
  assertPhase(current, 'milestone', ['active', 'paused', 'blocked'])
  const currentMilestone = parseMilestone(value)
  const { currentMilestone: _prev, ...rest } = current
  return commit(metadata, sessionId, 'milestone', { ...rest, ...(currentMilestone === undefined ? {} : { currentMilestone }) }, undefined, now)
}

export function pauseGoal(metadata: Record<string, unknown>, sessionId: string, ref: GoalRef, now: number): GoalView {
  const current = expectCurrent(metadata, sessionId, ref)
  assertPhase(current, 'pause', ['active'])
  return commit(metadata, sessionId, 'pause', withPhase(current, 'paused'), 'disarmed', now)
}

export function resumeGoal(metadata: Record<string, unknown>, sessionId: string, ref: GoalRef, now: number): GoalView {
  const current = expectCurrent(metadata, sessionId, ref)
  assertPhase(current, 'resume', ['active', 'paused', 'blocked'])
  const folded = foldGoalChanges(readGoalChanges(metadata))
  if (current.phase === 'active' && (activations.get(sessionId) ?? 'disarmed') === 'armed') throw new GoalError(`goal "${current.id}" is already active and armed`, 'GOAL_INVALID_TRANSITION')
  if (goalTimeRemainingMs(current, now) === 0) throw new GoalError(`goal "${current.id}" time budget expired; raise max_duration_ms before resuming`, 'GOAL_TIME_EXHAUSTED')
  if (folded.roundsStarted >= current.maxGoalRounds) throw new GoalError(`goal "${current.id}" exhausted ${current.maxGoalRounds} goal rounds; raise max_goal_rounds before resuming`, 'GOAL_ROUNDS_EXHAUSTED')
  return commit(metadata, sessionId, 'resume', withPhase(current, 'active'), 'armed', now)
}

export function goalTimeRemainingMs(goal: Pick<GoalSnapshot, 'maxDurationMs'> & { readonly createdAt: number }, now: number): number | undefined {
  if (goal.maxDurationMs === undefined) return undefined
  const deadline = requireDeadline(goal.createdAt, goal.maxDurationMs)
  return Number.isFinite(now) ? Math.max(0, deadline - now) : 0
}

export function completeGoal(metadata: Record<string, unknown>, sessionId: string, ref: GoalRef, now: number): GoalView {
  const current = expectCurrent(metadata, sessionId, ref)
  assertPhase(current, 'complete', ['active', 'paused', 'blocked'])
  assertCompleteCriteria(current)
  return commit(metadata, sessionId, 'complete', withPhase(current, 'complete'), 'disarmed', now)
}

export function recordGoalEvidence(
  metadata: Record<string, unknown>, sessionId: string, ref: GoalRef, criterionId: string, evidence: GoalCriterionEvidence, now: number,
): GoalView {
  const current = expectCurrent(metadata, sessionId, ref)
  const id = requireBoundedText(criterionId, 'criterion id', MAX_CRITERION_ID_CHARS, 'GOAL_INVALID_CRITERIA')
  if (current.criteria === undefined) throw new GoalError('goal has no declared criteria', 'GOAL_INVALID_EVIDENCE')
  const recorded = requireEvidence(evidence)
  assertPhase(current, 'evidence', recorded.kind === 'user-decision' ? ['active', 'paused', 'blocked'] : ['active'])
  let found = false, unchanged = false
  const nextCriteria = current.criteria.map(c => c.id !== id ? c : (found = true, unchanged = sameEvidence(c.evidence, recorded), { ...c, evidence: recorded }))
  if (!found) throw new GoalError(`unknown goal criterion "${id}"`, 'GOAL_INVALID_EVIDENCE')
  return unchanged ? current : commit(metadata, sessionId, 'evidence', { ...current, criteria: nextCriteria }, undefined, now)
}

export function blockGoal(metadata: Record<string, unknown>, sessionId: string, ref: GoalRef, reason: GoalBlockReason, now: number): GoalView {
  const current = expectCurrent(metadata, sessionId, ref)
  assertPhase(current, 'block', ['active'])
  const message = reason.message?.trim() ?? ''
  if (!message) throw new GoalError('blocked_reason must explain the blocker', 'GOAL_INVALID_BLOCK_REASON')
  return commit(metadata, sessionId, 'block', { ...withPhase(current, 'blocked'), blockedReason: { code: reason.code?.trim() || 'model-reported', message } }, 'disarmed', now)
}

export function clearGoal(metadata: Record<string, unknown>, sessionId: string, ref: GoalRef, now: number): GoalRef {
  const current = expectCurrent(metadata, sessionId, ref)
  const cleared: GoalRef = { id: current.id, revision: current.revision + 1 }
  append(metadata, { kind: 'goal/change', version: 1, operation: 'clear', cleared, clearedAt: now })
  activations.delete(sessionId)
  return cleared
}

export function disarmGoal(sessionId: string): void { activations.delete(sessionId) }
export function resetGoalActivations(): void { activations.clear() }

export function admitGoalRound(metadata: Record<string, unknown>, sessionId: string, now: number): GoalMessageSource | undefined {
  const current = getGoal(metadata, sessionId)
  if (!current || current.phase !== 'active' || current.activation !== 'armed' || current.roundsStarted >= current.maxGoalRounds) return undefined
  const round = current.roundsStarted + 1, folded = foldGoalChanges(readGoalChanges(metadata))
  writeSnapshot(metadata, 'round', { ...current, revision: current.revision + 1 }, round, folded.createdAt ?? now, now)
  return { kind: 'goal', goalId: current.id, revision: current.revision + 1, round }
}

const buildSnapshot = (
  base: GoalSnapshot, currentMilestone: string | undefined, maxDurationMs: number | undefined,
  maxTotalTokens: number | undefined, criteria: readonly GoalCriterion[] | undefined,
): GoalSnapshot => ({
  ...base,
  ...(currentMilestone === undefined ? {} : { currentMilestone }),
  ...(maxDurationMs === undefined ? {} : { maxDurationMs }),
  ...(maxTotalTokens === undefined ? {} : { maxTotalTokens }),
  ...(criteria === undefined ? {} : { criteria }),
})

const snapshotOf = (g: GoalSnapshot): GoalSnapshot => buildSnapshot(
  { id: g.id, revision: g.revision, objective: g.objective, phase: g.phase, maxGoalRounds: g.maxGoalRounds, ...(g.blockedReason ? { blockedReason: g.blockedReason } : {}) },
  g.currentMilestone, g.maxDurationMs, g.maxTotalTokens, copyCriteria(g.criteria, true),
)

function writeSnapshot(metadata: Record<string, unknown>, operation: Exclude<GoalOperation, 'clear'>, goal: GoalSnapshot, roundsStarted: number, createdAt: number, updatedAt: number): void {
  append(metadata, { kind: 'goal/change', version: 1, operation, goal: snapshotOf(goal), roundsStarted, createdAt, updatedAt })
}

function append(metadata: Record<string, unknown>, change: GoalChange): void {
  const next = [...readGoalChanges(metadata), change]
  foldGoalChanges(next)
  if (next.length <= MAX_GOAL_CHANGES) { metadata[GOAL_CHANGES_KEY] = next; return }
  const keep = next.slice(-(MAX_GOAL_CHANGES - 1)), prefix = foldGoalChanges(next.slice(0, next.length - keep.length))
  const baseline: GoalSnapshotChange | undefined = prefix.goal
    ? { kind: 'goal/change', version: 1, operation: 'edit', goal: prefix.goal, roundsStarted: prefix.roundsStarted, createdAt: prefix.createdAt ?? 0, updatedAt: prefix.updatedAt ?? 0 }
    : undefined
  const compacted = baseline ? [baseline, ...keep] : keep
  foldGoalChanges(compacted)
  metadata[GOAL_CHANGES_KEY] = compacted
}

function commit(metadata: Record<string, unknown>, sessionId: string, operation: Exclude<GoalOperation, 'create' | 'clear'>, goal: GoalSnapshot, activation: GoalActivation | undefined, now: number): GoalView {
  const folded = foldGoalChanges(readGoalChanges(metadata))
  writeSnapshot(metadata, operation, { ...goal, revision: goal.revision + 1 }, folded.roundsStarted, folded.createdAt ?? now, now)
  if (activation) setActivation(sessionId, activation)
  return getGoal(metadata, sessionId)!
}

function expectCurrent(metadata: Readonly<Record<string, unknown>>, sessionId: string, ref: GoalRef): GoalView {
  const current = getGoal(metadata, sessionId)
  if (!current) throw new GoalError('no current goal', 'GOAL_NOT_FOUND')
  if (current.id !== ref.id) throw new GoalError(`goal "${ref.id}" is not the current goal`, 'GOAL_NOT_FOUND')
  if (current.revision !== ref.revision) throw new GoalError(`stale revision ${ref.revision}; current is ${current.revision}`, 'GOAL_STALE_REVISION')
  return current
}

function assertChain(prev: GoalSnapshot | undefined, ref: GoalRef, op: string): GoalSnapshot {
  if (!prev) rejectLog(`${op} with no current goal`)
  if (ref.id !== prev.id) rejectLog(`${op} of a different goal`)
  if (ref.revision !== prev.revision + 1) rejectLog(`${op} must advance the revision by exactly one`)
  return prev
}
function assertPhase(current: GoalSnapshot, op: GoalOperation, allowed: readonly GoalPhase[]): void {
  if (!allowed.includes(current.phase)) throw new GoalError(`cannot ${op} goal "${current.id}" from phase "${current.phase}"; expected ${allowed.join(' or ')}`, 'GOAL_INVALID_TRANSITION')
}
function assertPreservedFields(prev: GoalSnapshot, next: GoalSnapshot, op: string, checkMilestone: boolean): void {
  if (!sameCriteria(prev.criteria, next.criteria)) rejectLog(`${op} must preserve criteria`)
  if (prev.maxDurationMs !== next.maxDurationMs) rejectLog(`${op} must preserve duration`)
  if (prev.maxTotalTokens !== next.maxTotalTokens) rejectLog(`${op} must preserve total token cap`)
  if (checkMilestone && prev.currentMilestone !== next.currentMilestone) rejectLog(`${op} must preserve current milestone`)
}
function rejectLog(detail: string): never { throw new GoalError(`goal change log is inconsistent: ${detail}`, 'GOAL_INVALID_TRANSITION') }
const withPhase = ({ blockedReason: _dropped, ...rest }: GoalSnapshot, phase: GoalPhase): GoalSnapshot => ({ ...rest, phase })

function requireCriteria(value: readonly GoalCriterionSpec[]): readonly GoalCriterion[] {
  if (!Array.isArray(value) || value.length > MAX_GOAL_CRITERIA) throw new GoalError(`criteria must contain at most ${MAX_GOAL_CRITERIA} items`, 'GOAL_INVALID_CRITERIA')
  const seen = new Set<string>()
  const criteria = value.map((c, i) => {
    if (!isRecord(c)) throw new GoalError(`criterion ${i + 1} must be an object`, 'GOAL_INVALID_CRITERIA')
    const id = requireBoundedText(c.id, 'criterion id', MAX_CRITERION_ID_CHARS, 'GOAL_INVALID_CRITERIA')
    if (seen.has(id)) throw new GoalError(`criterion id "${id}" is duplicated`, 'GOAL_INVALID_CRITERIA')
    seen.add(id)
    return { id, description: requireBoundedText(c.description, 'criterion description', MAX_CRITERION_DESCRIPTION_CHARS, 'GOAL_INVALID_CRITERIA') }
  })
  requireCriteriaSize(criteria)
  return criteria
}
function mergeCriteria(specs: readonly GoalCriterion[], prev: readonly GoalCriterion[] | undefined, preserveEvidence: boolean): readonly GoalCriterion[] {
  const prior = new Map(prev?.map(c => [c.id, c]) ?? [])
  return specs.map(spec => {
    const old = prior.get(spec.id)
    return preserveEvidence && old?.description === spec.description && old.evidence !== undefined ? { ...spec, evidence: copyEvidence(old.evidence) } : spec
  })
}
function copyCriteria(criteria: readonly GoalCriterion[] | undefined, preserveEvidence: boolean): readonly GoalCriterion[] | undefined {
  if (criteria === undefined) return undefined
  const copy = criteria.map(c => ({ id: c.id, description: c.description, ...(preserveEvidence && c.evidence ? { evidence: copyEvidence(c.evidence) } : {}) }))
  requireCriteriaSize(copy)
  return copy
}
function requireCriteriaSize(criteria: readonly GoalCriterion[]): void {
  if (new TextEncoder().encode(JSON.stringify(criteria)).byteLength > MAX_CRITERIA_JSON_BYTES) {
    throw new GoalError(`criteria must serialize to at most ${MAX_CRITERIA_JSON_BYTES} UTF-8 bytes`, 'GOAL_INVALID_CRITERIA')
  }
}
const copyEvidence = (e: GoalCriterionEvidence): GoalCriterionEvidence => e.kind === 'user-decision'
  ? { kind: 'user-decision', decisionId: e.decisionId, summary: e.summary, recordedAt: e.recordedAt }
  : { toolCallId: e.toolCallId, summary: e.summary, recordedAt: e.recordedAt }

function requireEvidenceText(v: unknown, field: string, max: number): string {
  const text = typeof v === 'string' ? v.trim() : ''
  if (!text || text.length > max) throw new GoalError(`evidence ${field} must be non-empty and at most ${max} characters`, 'GOAL_INVALID_EVIDENCE')
  return text
}
function requireEvidence(value: GoalCriterionEvidence): GoalCriterionEvidence {
  if (!isRecord(value)) throw new GoalError('criterion evidence must be an object', 'GOAL_INVALID_EVIDENCE')
  const summary = requireEvidenceText(value.summary, 'summary', MAX_EVIDENCE_SUMMARY_CHARS)
  if (!Number.isFinite(value.recordedAt)) throw new GoalError('evidence recordedAt must be finite', 'GOAL_INVALID_EVIDENCE')
  if (value.kind === 'user-decision') {
    const decisionId = requireEvidenceText(value.decisionId, 'decisionId', MAX_EVIDENCE_DECISION_ID_CHARS)
    if (value.toolCallId !== undefined) throw new GoalError(`evidence decisionId must be non-empty and at most ${MAX_EVIDENCE_DECISION_ID_CHARS} characters`, 'GOAL_INVALID_EVIDENCE')
    return { kind: 'user-decision', decisionId, summary, recordedAt: value.recordedAt }
  }
  if (value.kind !== undefined && value.kind !== 'tool-result') throw new GoalError('evidence kind must be user-decision or tool-result', 'GOAL_INVALID_EVIDENCE')
  if (value.decisionId !== undefined) throw new GoalError('tool evidence cannot include decisionId', 'GOAL_INVALID_EVIDENCE')
  return { toolCallId: requireEvidenceText(value.toolCallId, 'toolCallId', MAX_EVIDENCE_TOOL_CALL_ID_CHARS), summary, recordedAt: value.recordedAt }
}

function validateEvidenceTransition(prev: GoalSnapshot, next: GoalSnapshot): void {
  if (prev.objective !== next.objective || prev.maxGoalRounds !== next.maxGoalRounds) rejectLog('evidence must preserve objective and max rounds')
  if (prev.maxDurationMs !== next.maxDurationMs) rejectLog('evidence must preserve duration')
  if (prev.maxTotalTokens !== next.maxTotalTokens) rejectLog('evidence must preserve total token cap')
  if (!sameOptionalBlockReason(prev.blockedReason, next.blockedReason)) rejectLog('evidence must preserve blocked reason')
  const before = prev.criteria, after = next.criteria
  if (before === undefined || after === undefined || before.length !== after.length) rejectLog('evidence must preserve declared criteria')
  let changes = 0, changed: GoalCriterionEvidence | undefined
  for (let i = 0; i < before.length; i += 1) {
    const oldC = before[i]!, newC = after[i]!
    if (oldC.id !== newC.id || oldC.description !== newC.description) rejectLog('evidence must preserve criterion specifications')
    if (oldC.evidence !== undefined && newC.evidence === undefined) rejectLog('evidence cannot remove criterion evidence')
    if (!sameEvidence(oldC.evidence, newC.evidence)) { changes += 1; changed = newC.evidence }
  }
  if (changes !== 1) rejectLog('evidence must change exactly one criterion')
  const allowed: readonly GoalPhase[] = changed?.kind === 'user-decision' ? ['active', 'paused', 'blocked'] : ['active']
  if (!allowed.includes(prev.phase) || !allowed.includes(next.phase)) {
    rejectLog(changed?.kind === 'user-decision' ? 'user-decision evidence recorded against an invalid phase' : 'tool evidence recorded against a non-active goal')
  }
  if (prev.phase !== next.phase) rejectLog('evidence must preserve phase')
}
function validateEditCriteriaTransition(prev: GoalSnapshot, next: GoalSnapshot): void {
  if (prev.objective !== next.objective) {
    if (prev.criteria !== undefined && next.criteria === undefined) rejectLog('objective edit must preserve the declared criteria')
    assertNoCriteriaEvidence(next); return
  }
  if (prev.criteria === undefined) { assertNoCriteriaEvidence(next); return }
  if (next.criteria === undefined) rejectLog('edit must preserve declared criteria')
  const prior = new Map(prev.criteria.map(c => [c.id, c]))
  for (const c of next.criteria) {
    const old = prior.get(c.id)
    if (old?.description === c.description) { if (!sameEvidence(old.evidence, c.evidence)) rejectLog('edit must preserve unchanged criterion evidence') }
    else if (c.evidence !== undefined) rejectLog('edit must leave new or changed criteria pending')
  }
}

const assertNoCriteriaEvidence = (g: GoalSnapshot): void => { if (g.criteria?.some(c => c.evidence !== undefined)) rejectLog('new goals cannot carry criterion evidence') }
const assertCompleteCriteria = (g: GoalSnapshot): void => { if (g.criteria?.some(c => c.evidence === undefined)) throw new GoalError('all goal criteria require verified evidence before completion', 'GOAL_INVALID_TRANSITION') }
const sameOptionalBlockReason = (a?: GoalBlockReason, b?: GoalBlockReason): boolean => a?.code === b?.code && a?.message === b?.message
const sameCriteria = (a: readonly GoalCriterion[] | undefined, b: readonly GoalCriterion[] | undefined): boolean =>
  a === undefined || b === undefined ? a === b : a.length === b.length && a.every((c, i) => c.id === b[i]!.id && c.description === b[i]!.description && sameEvidence(c.evidence, b[i]!.evidence))
const sameEvidence = (a?: GoalCriterionEvidence, b?: GoalCriterionEvidence): boolean =>
  a?.kind === 'user-decision' || b?.kind === 'user-decision'
    ? a?.kind === 'user-decision' && b?.kind === 'user-decision' && a.decisionId === b.decisionId && a.summary === b.summary && a.recordedAt === b.recordedAt
    : a?.toolCallId === b?.toolCallId && a?.summary === b?.summary && a?.recordedAt === b?.recordedAt

const parseMilestone = (v: string | null | undefined): string | undefined => (v === undefined || v === null) ? undefined : requireBoundedText(v, 'current milestone', MAX_CURRENT_MILESTONE_CHARS, 'GOAL_INVALID_MILESTONE')
const parseTokens = (v: number | null | undefined): number | undefined => (v === undefined || v === null) ? undefined : requireCap(v, 'max_total_tokens must be a positive safe integer', 'GOAL_INVALID_TOTAL_TOKENS', MAX_GOAL_TOTAL_TOKENS)
function parseDuration(v: number | null | undefined, createdAt: number): number | undefined {
  if (v === undefined || v === null) return undefined
  const ms = requireCap(v, 'max_duration_ms must be a positive safe integer', 'GOAL_INVALID_DURATION', MAX_GOAL_DURATION_MS)
  requireDeadline(createdAt, ms); return ms
}
function requireObjective(value: string): string {
  const o = value.trim()
  if (!o) throw new GoalError('objective must be a non-empty string', 'GOAL_INVALID_OBJECTIVE')
  return o.length > MAX_OBJECTIVE_CHARS ? `${o.slice(0, MAX_OBJECTIVE_CHARS - 1)}…` : o
}
function requireBoundedText(value: unknown, label: string, max: number, code: GoalErrorCode): string {
  if (typeof value !== 'string') throw new GoalError(`${label} must be a string`, code)
  const text = value.trim()
  if (!text || text.length > max) throw new GoalError(`${label} must be non-empty and at most ${max} characters`, code)
  return text
}
function requireCap(value: number, message: string, code: GoalErrorCode, max = Number.MAX_SAFE_INTEGER): number {
  if (!Number.isSafeInteger(value) || value < 1 || value > max) throw new GoalError(message, code)
  return value
}
function requireDeadline(createdAt: number, maxDurationMs: number): number {
  if (!Number.isSafeInteger(createdAt) || createdAt < 0) throw new GoalError('goal creation time must be a non-negative safe integer', 'GOAL_INVALID_DURATION')
  const deadline = createdAt + maxDurationMs
  if (!Number.isSafeInteger(deadline)) throw new GoalError('goal deadline exceeds the safe integer range', 'GOAL_INVALID_DURATION')
  return deadline
}
const validateGoalDuration = (goal: GoalSnapshot, createdAt: number): void => { parseDuration(goal.maxDurationMs, createdAt) }

const hasOwn = (r: Record<string, unknown>, k: string): boolean => Object.prototype.hasOwnProperty.call(r, k)
const isTrimmedText = (v: unknown, max: number): v is string => typeof v === 'string' && v === v.trim() && v.length > 0 && v.length <= max
const isPosSafeInt = (v: unknown): v is number => typeof v === 'number' && Number.isSafeInteger(v) && v >= 1
const isRef = (v: unknown): v is GoalRef => isRecord(v) && typeof v.id === 'string' && typeof v.revision === 'number'
function isGoalChange(v: unknown): v is GoalChange {
  if (!isRecord(v) || v.kind !== 'goal/change' || v.version !== 1) return false
  if (v.operation === 'clear') return isRef(v.cleared) && typeof v.clearedAt === 'number'
  return typeof v.operation === 'string' && SNAPSHOT_OPS.has(v.operation) && isSnapshot(v.goal)
    && finiteNumber(v.roundsStarted) !== undefined && finiteNumber(v.createdAt) !== undefined && finiteNumber(v.updatedAt) !== undefined
}
function isSnapshot(v: unknown): v is GoalSnapshot {
  if (!isRef(v)) return false
  const r = v as unknown as Record<string, unknown>
  if (typeof r.objective !== 'string' || typeof r.phase !== 'string' || typeof r.maxGoalRounds !== 'number') return false
  if (hasOwn(r, 'currentMilestone') && !isTrimmedText(r.currentMilestone, MAX_CURRENT_MILESTONE_CHARS)) return false
  if (hasOwn(r, 'maxDurationMs') && !isPosSafeInt(r.maxDurationMs)) return false
  if (hasOwn(r, 'maxTotalTokens') && !isPosSafeInt(r.maxTotalTokens)) return false
  return !hasOwn(r, 'criteria') || isCriteria(r.criteria)
}
function isCriteria(v: unknown): v is readonly GoalCriterion[] {
  if (!Array.isArray(v) || v.length > MAX_GOAL_CRITERIA) return false
  const seen = new Set<string>()
  for (const item of v) {
    if (!isRecord(item) || !isTrimmedText(item.id, MAX_CRITERION_ID_CHARS) || !isTrimmedText(item.description, MAX_CRITERION_DESCRIPTION_CHARS) || seen.has(item.id)) return false
    seen.add(item.id)
    if (hasOwn(item, 'evidence') && !isEvidence(item.evidence)) return false
  }
  try { requireCriteriaSize(v); return true } catch { return false }
}
function isEvidence(v: unknown): v is GoalCriterionEvidence {
  if (!isRecord(v) || !isTrimmedText(v.summary, MAX_EVIDENCE_SUMMARY_CHARS) || finiteNumber(v.recordedAt) === undefined) return false
  if (v.kind === 'user-decision') return isTrimmedText(v.decisionId, MAX_EVIDENCE_DECISION_ID_CHARS) && !hasOwn(v, 'toolCallId')
  return (v.kind === undefined || v.kind === 'tool-result') && !hasOwn(v, 'decisionId') && isTrimmedText(v.toolCallId, MAX_EVIDENCE_TOOL_CALL_ID_CHARS)
}
