// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { errorMessage, isRecord, optionalString as trimString } from '../core/parse.js'
import type { ToolExecutionContext } from '../executors/toolRegistry.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import {
  DEFAULT_MAX_GOAL_ROUNDS, GoalError, blockGoal, completeGoal, createGoal, editGoal,
  getGoal, pauseGoal, recordGoalEvidence, resumeGoal, setGoalMilestone, type GoalCriterionSpec, type GoalView,
} from './goalDomain.js'
import { successfulGoalEvidence } from './goalEvidence.js'

export const DEFAULT_BLOCKED_AFTER_CONSECUTIVE_ROUNDS = 3
export const GOAL_MIN_DURATION_MS = 60_000
export const GOAL_MIN_TOTAL_TOKENS = 1_000

export interface GoalToolHost {
  sessionId(context: ToolExecutionContext): string
  metadata(context: ToolExecutionContext): Record<string, unknown>
  isHumanTurn(context: ToolExecutionContext): boolean
  currentRound(context: ToolExecutionContext): number | undefined
  evidenceExecution?(context: ToolExecutionContext, toolCallId: string): unknown
  latestEvidenceExecution?(context: ToolExecutionContext, toolName?: string): unknown
  goalCreated?(context: ToolExecutionContext, goal: GoalView): void
  tokenUsage?(context: ToolExecutionContext, goal: GoalView): unknown
  validateResume?(context: ToolExecutionContext, goal: GoalView): void
  now?(): number
}
export interface GoalToolOptions { readonly blockedAfterConsecutiveRounds?: number }

const CRITERION_SCHEMA = {
  type: 'array', maxItems: 32, description: 'Explicit completion criteria; create or edit only. Keep stable IDs when unchanged.',
  items: { type: 'object', additionalProperties: false, required: ['id', 'description'], properties: { id: { type: 'string', maxLength: 80 }, description: { type: 'string', maxLength: 1000 } } },
}
const fnDef = (name: string, description: string, properties: Record<string, unknown>, required?: readonly string[]): ToolDefinition => ({
  type: 'function',
  function: { name, description, parameters: { type: 'object', additionalProperties: false, ...(required ? { required: [...required] } : {}), properties } },
})

export const GOAL_TOOL_DEFINITIONS: readonly ToolDefinition[] = Object.freeze([
  fnDef('get_goal', 'Read the current session goal, or null when there is none. Returns the compare-and-set id and revision that update_goal requires, the durable phase, admitted and capped rounds, any blocker reason, and whether this process may continue the goal automatically.', {}),
  fnDef('create_goal', 'Create one long-running completion objective for this session. Infer goal intent from a direct human request in any language; do not create a goal for routine single-turn work.', {
    objective: { type: 'string', description: 'The completion objective, as the human stated it.' },
    current_milestone: { type: ['string', 'null'], maxLength: 1000, description: 'Optional current work milestone; null means no milestone. Progress context only, not completion evidence.' },
    criteria: CRITERION_SCHEMA,
    max_duration_ms: { type: ['integer', 'null'], minimum: GOAL_MIN_DURATION_MS, description: 'Wall-time limit in milliseconds from goal creation, including paused time. Omit or null for no limit (the default). Set only when the human asked for a time limit.' },
    max_total_tokens: { type: ['integer', 'null'], minimum: GOAL_MIN_TOTAL_TOKENS, description: 'Total counted token admission cap. Starts with provider calls after goal creation; includes descendants and cache tokens. Already admitted concurrent calls can exceed the cap. Omit or null for no limit (the default). Set only when the human asked for a token budget.' },
    max_goal_rounds: { type: ['integer', 'null'], description: 'Automatic continuation limit. Omit or null for no limit (the default). Set only if the human explicitly requests a round limit.' },
  }, ['objective']),
  fnDef('update_goal', 'Change the current goal. Call get_goal first and copy its exact goal_id and revision. Replacements belong only to action "edit"; blocked_reason is required only for action "blocked". For resume send only goal_id, revision and action. Use unlimited only when the human requests no limits.', {
    goal_id: { type: 'string', description: 'Exact id from get_goal.' },
    revision: { type: 'integer', description: 'Exact revision from get_goal.' },
    action: { type: 'string', enum: ['edit', 'pause', 'resume', 'unlimited', 'complete', 'blocked', 'record_evidence', 'milestone'], description: 'Lifecycle transition. resume only resumes and never edits caps. unlimited removes all caps only when the human asks; then resume if blocked.' },
    objective: { type: 'string', description: 'Replacement objective; action "edit" only.' },
    current_milestone: { type: ['string', 'null'], maxLength: 1000, description: 'Current work milestone; milestone or edit action only. Null clears it. Does not change objective, budgets, evidence, or phase.' },
    criteria: CRITERION_SCHEMA,
    criterion_id: { type: 'string', description: 'Criterion receiving evidence; record_evidence only.' },
    tool_call_id: { type: ['string', 'null'], description: 'Optional exact tool call id; record_evidence only. Usually omit it: the runtime then uses the most recent successful call (of evidence_tool when set).' },
    evidence_tool: { type: ['string', 'null'], description: 'Optional tool name; record_evidence only. Evidence is the most recent successful call of this tool, e.g. the test run you just made.' },
    evidence_summary: { type: 'string', description: 'Explain what this result establishes for the criterion. Relevance is your assessment, not an automatic certification.' },
    max_goal_rounds: { type: ['integer', 'null'], description: 'Replacement round cap; action "edit" only. Null or omitted otherwise.' },
    max_duration_ms: { type: ['integer', 'null'], minimum: GOAL_MIN_DURATION_MS, description: 'Replacement wall-time limit from original creation; action "edit" only (null or omitted otherwise). Requires human authorization.' },
    max_total_tokens: { type: ['integer', 'null'], minimum: GOAL_MIN_TOTAL_TOKENS, description: 'Replacement total token admission cap; edit only (null or omitted otherwise), preserves recorded spend and requires human authorization.' },
    blocked_reason: { type: 'string', description: 'The concrete condition that persists; action "blocked" only.' },
  }, ['goal_id', 'revision', 'action']),
])

export const goalPolicyPrompt = (blockedAfterConsecutiveRounds: number): string =>
  '[Goal policy]\nUse the goal tools for one long-running completion objective in the current session. create_goal may\ninfer goal intent from a direct human request in any language; do not create a goal for routine\nsingle-turn work. Call get_goal before update_goal and copy its exact goal_id and revision.\nGoals are unlimited by default. Omit max_goal_rounds, max_duration_ms, and max_total_tokens unless\nthe human explicitly requests that specific limit. Never invent a token budget or a safety cap.\nWhen the human requests unlimited work, use update_goal action unlimited to clear existing limits.\nFor resume use only goal_id, revision and action. Resume never raises or removes a budget.\n'
  + 'Declare concrete criteria when creating a goal. Attach evidence with record_evidence right after the\nsuccessful call that proves a criterion: omit tool_call_id and the runtime cites your most recent\nsuccessful call (set evidence_tool to cite the latest call of one tool), then explain its relevance.\nEvery declared criterion needs evidence before completion. Execution success is not proof of relevance.\nKeep the current milestone up to date with action milestone and current_milestone. This records\nwhat you are working on; it does not prove a criterion or change the goal objective or budget.\nThe user can accept a criterion with a decision note in the goal panel. Such evidence is labelled user-decision\nin get_goal. You cannot create a user decision; record_evidence only records tool-result evidence.\n'
  + `After a session resume or fork an active goal is disarmed: when a human asks to continue or resume, in any\nwording or language, use update_goal action resume to rearm it. Mark complete only when the objective\nis actually achieved and THIS turn ran the check that proves it — not your recollection of an earlier\nround, and not a plausible argument that it must be true. If you have not run that check yet, run it\nbefore calling update_goal. Mark blocked only after the same blocking\ncondition has persisted for at least ${blockedAfterConsecutiveRounds} consecutive goal rounds, and\ndescribe that concrete condition in blocked_reason; difficulty, uncertainty, or useful remaining work\nis not blocked.\n`
  + 'When ArtifactTool is available, keep one goal artifact as the user\'s live view of the goal. Create it\nright after create_goal (objective, criteria as a checklist, plan steps), then update that same id\nafter every round, milestone and recorded evidence: tick criteria and steps ([x] done, [~] in progress,\n[ ] pending), add one or two evidence lines (command and result, file changed, finding), and note plan\nchanges and why. Before completing or blocking the goal, add a Result or Blocker section to it. Keep\nchat replies short and point at the artifact instead of repeating it.\nFor a research, tuning or optimization goal with several directions worth trying, load the\nparallel-research skill: inventory the devices, give each independent unit one grounded idea, and\ncompare every result against one baseline on the same harness.'

const CAPABILITIES = { concurrencySafe: false, defer: false, destructive: false, openWorld: false, readOnly: false }
const LIMIT_KEYS = ['max_goal_rounds', 'max_duration_ms', 'max_total_tokens'] as const
const LIFECYCLE_ACTIONS = new Set(['resume', 'pause', 'unlimited'])
const HUMAN_ACTIONS = new Set(['edit', 'pause', 'resume', 'unlimited'])
const BASE_KEYS = new Set(['goal_id', 'revision', 'action'])
const WRAPUP_GROUNDING = 'Report only what earlier rounds and tool results in this session actually establish; when a detail is not in the session, say so instead of inventing it. '

const goalView = (goal: GoalView | undefined) => goal === undefined ? { goal: null } : {
  goal: {
    id: goal.id, revision: goal.revision, objective: goal.objective, phase: goal.phase, roundsStarted: goal.roundsStarted, maxGoalRounds: goal.maxGoalRounds,
    ...(goal.currentMilestone === undefined ? {} : { currentMilestone: goal.currentMilestone }),
    ...(goal.maxTotalTokens === undefined ? {} : { maxTotalTokens: goal.maxTotalTokens }),
    ...(goal.maxDurationMs === undefined ? {} : { maxDurationMs: goal.maxDurationMs, deadlineAt: goal.createdAt + goal.maxDurationMs }),
    ...(goal.criteria ? { criteria: goal.criteria } : {}),
    ...(goal.blockedReason ? { blockedReason: goal.blockedReason } : {}),
  },
  activation: goal.activation,
}

export function registerGoalTools(registry: ToolRegistry, host: GoalToolHost, options: GoalToolOptions = {}, agentId = 'default'): void {
  const threshold = options.blockedAfterConsecutiveRounds ?? DEFAULT_BLOCKED_AFTER_CONSECUTIVE_ROUNDS
  if (!Number.isSafeInteger(threshold) || threshold < 1) throw new ValidationError('blockedAfterConsecutiveRounds', 'must be a positive integer', threshold)
  const now = () => host.now?.() ?? Date.now()

  const byName: Record<string, (inputs: JsonObject, context: ToolExecutionContext) => unknown> = {
    get_goal: (_inputs, context) => {
      assertMainAgent(context)
      const goal = getGoal(host.metadata(context), host.sessionId(context))
      return { ...goalView(goal), ...(goal && host.tokenUsage ? { token_usage: host.tokenUsage(context, goal) } : {}) }
    },
    create_goal: (inputs, context) => {
      assertMainAgent(context); assertHumanAuthority(host, context, 'create_goal')
      const objective = requiredString(inputs, 'objective'), fields = sharedGoalInputs(inputs), currentMilestone = milestoneInput(inputs) ?? undefined
      return wrap(() => {
        const goal = createGoal(host.metadata(context), host.sessionId(context), { objective, ...fields, ...(currentMilestone === undefined ? {} : { currentMilestone }) }, now())
        host.goalCreated?.(context, goal)
        return goalView(goal)
      })
    },
    update_goal: (inputs, context) => {
      assertMainAgent(context)
      const action = requiredString(inputs, 'action'), lifecycleOnly = LIFECYCLE_ACTIONS.has(action)
      const ignoredFields = lifecycleOnly ? Object.keys(inputs).filter(k => !BASE_KEYS.has(k)) : []
      if (lifecycleOnly) inputs = { goal_id: inputs.goal_id!, revision: inputs.revision!, action }
      if (action !== 'edit') {
        inputs = { ...inputs }
        for (const key of LIMIT_KEYS) if (key in inputs) {
          if (inputs[key] !== null && inputs[key] !== undefined && !ignoredFields.includes(key)) ignoredFields.push(key)
          delete inputs[key]
        }
      }
      if (meaningful(inputs.current_milestone) && action !== 'edit' && action !== 'milestone') throw new ValidationError('current_milestone', 'is only accepted for action edit or milestone')
      if (action === 'milestone' && Object.keys(inputs).some(k => !BASE_KEYS.has(k) && k !== 'current_milestone' && meaningful(inputs[k]))) throw new ValidationError('action', 'milestone changes only current_milestone')
      if (meaningful(inputs.criteria) && action !== 'edit') throw new ValidationError('criteria', 'is only accepted for action edit')
      const ref = { id: requiredString(inputs, 'goal_id'), revision: requiredIntegerField(inputs, 'revision') }
      const metadata = host.metadata(context), sessionId = host.sessionId(context)
      if (HUMAN_ACTIONS.has(action)) assertHumanAuthority(host, context, `update_goal action ${action}`)
      const current = () => expectCurrentGoal(metadata, sessionId, ref)
      const conclude = (what: string) => assertConcludeAuthority(host, context, what, current())

      const result = wrap(() => {
        switch (action) {
          case 'edit': {
            const objective = trimString(inputs.objective), currentMilestone = milestoneInput(inputs)
            return goalView(editGoal(metadata, sessionId, ref, {
              ...sharedGoalInputs(inputs), ...(objective === undefined ? {} : { objective }), ...(currentMilestone === undefined ? {} : { currentMilestone }),
            }, now()))
          }
          case 'milestone': {
            conclude('update milestone')
            const m = milestoneInput(inputs)
            if (m === undefined) throw new ValidationError('current_milestone', 'is required for action milestone; use null to clear')
            return goalView(setGoalMilestone(metadata, sessionId, ref, m, now()))
          }
          case 'record_evidence': {
            conclude('record evidence')
            const requested = trimString(inputs.tool_call_id) ?? '', tool = trimString(inputs.evidence_tool) ?? ''
            let toolCallId = requested
            if (!requested) {
              const latest = host.latestEvidenceExecution?.(context, tool || undefined)
              const id = isRecord(latest) ? latest.toolCallId ?? latest.tool_call_id : undefined
              if (typeof id !== 'string' || !id) {
                throw new GoalError(tool ? `No successful ${tool} call in this session can serve as evidence; run it, then record evidence`
                  : 'No successful tool call in this session can serve as evidence yet; run the check, then record evidence', 'GOAL_INVALID_TRANSITION')
              }
              toolCallId = id
            } else if (!successfulGoalEvidence(host.evidenceExecution?.(context, requested), requested)) {
              throw new GoalError('Evidence must reference a completed successful tool call in this session; missing, failed, denied or pending results cannot satisfy a criterion. Omit tool_call_id to cite your most recent successful call.', 'GOAL_INVALID_TRANSITION')
            }
            return goalView(recordGoalEvidence(metadata, sessionId, ref, requiredString(inputs, 'criterion_id'), { toolCallId, summary: requiredString(inputs, 'evidence_summary'), recordedAt: now() }, now()))
          }
          case 'pause': return goalView(pauseGoal(metadata, sessionId, ref, now()))
          case 'unlimited': return goalView(editGoal(metadata, sessionId, ref, { maxGoalRounds: DEFAULT_MAX_GOAL_ROUNDS, maxDurationMs: null, maxTotalTokens: null }, now()))
          case 'resume': {
            const g = current()
            try { host.validateResume?.(context, g) } catch (error) {
              return {
                ok: false, code: 'GOAL_RESUME_DENIED', error: errorMessage(error), ...goalView(g),
                recovery: 'Resume does not change limits. If the human requested unlimited work, call update_goal action unlimited, then get_goal and resume with the new revision. Otherwise request an explicit limit change; do not retry this unchanged resume.',
              }
            }
            return goalView(resumeGoal(metadata, sessionId, ref, now()))
          }
          case 'complete': {
            conclude('complete')
            const completed = completeGoal(metadata, sessionId, ref, now())
            return withWrapup(host, context, goalView(completed), completed.objective)
          }
          case 'blocked': {
            conclude('blocked')
            const round = host.currentRound(context)
            if (round !== undefined && round < threshold) {
              throw new GoalError(`blocked is rejected before round ${threshold}; this is round ${round}. Keep working, or report the concrete condition again once it has actually persisted`, 'GOAL_INVALID_TRANSITION')
            }
            const message = requiredString(inputs, 'blocked_reason')
            const blocked = blockGoal(metadata, sessionId, ref, { code: 'model-reported', message }, now())
            return withWrapup(host, context, goalView(blocked), blocked.objective, message)
          }
          default: throw new ValidationError('action', 'must be edit, pause, resume, unlimited, complete, blocked, record_evidence, or milestone', action)
        }
      })
      return ignoredFields.length ? { ...(result as Record<string, unknown>), ignored_fields: ignoredFields, notice: `Action ${action} ignores unrelated fields; use edit for replacements. Resume never changes limits.` } : result
    },
  }
  for (const def of GOAL_TOOL_DEFINITIONS) registry.replace(def, async (inputs, context) => byName[def.function.name]!(inputs, context), agentId, CAPABILITIES)
}

export function goalWrapupInstruction(objective: string, blockedReason?: string): string {
  const heading = `Objective: ${JSON.stringify(objective)}\n`
  return blockedReason === undefined
    ? `<goal_complete>\n${heading}The goal is marked complete and this autonomous run is ending. Write the closing message to the user now: state the outcome, summarize what was done and how it was verified, and point to the concrete results (files, commits, or other artifacts). ${WRAPUP_GROUNDING}Note anything the user should review or do next. Address the user directly. Do not call any more tools in this run; further work waits for the user's next instruction.\n</goal_complete>`
    : `<goal_blocked>\n${heading}Blocked: ${JSON.stringify(blockedReason)}\nThe goal is marked blocked and this autonomous run is ending. Write the closing message to the user now: state what has been completed so far, describe the concrete blocking condition and what you tried, and say exactly what you need from the user to continue. ${WRAPUP_GROUNDING}Address the user directly. Do not call any more tools in this run; further work waits for the user's next instruction.\n</goal_blocked>`
}

function sharedGoalInputs(inputs: JsonObject) {
  const maxGoalRounds = optionalInteger(inputs, 'max_goal_rounds'), maxDurationMs = goalLimit(inputs, 'max_duration_ms')
  const maxTotalTokens = goalLimit(inputs, 'max_total_tokens'), criteria = criteriaInput(inputs.criteria)
  return {
    ...(maxGoalRounds === undefined ? {} : { maxGoalRounds }), ...(maxDurationMs === undefined ? {} : { maxDurationMs }),
    ...(maxTotalTokens === undefined ? {} : { maxTotalTokens }), ...(criteria === undefined ? {} : { criteria }),
  }
}
function wrap(op: () => unknown): unknown {
  try { return op() } catch (e) { if (e instanceof GoalError) return { ok: false, code: e.code, error: e.message }; throw e }
}
const withWrapup = (host: GoalToolHost, ctx: ToolExecutionContext, result: unknown, objective: string, blockedReason?: string): unknown =>
  host.currentRound(ctx) === undefined ? result : { ...(result as Record<string, unknown>), wrapup: goalWrapupInstruction(objective, blockedReason) }
const meaningful = (v: unknown): boolean => v !== undefined && v !== null && v !== '' && !(Array.isArray(v) && v.length === 0)
function criteriaInput(value: unknown): readonly GoalCriterionSpec[] | undefined {
  if (value === undefined) return undefined
  if (!Array.isArray(value) || value.length > 32) throw new ValidationError('criteria', 'must be an array of at most 32 criteria')
  return value.map(item => {
    if (!isRecord(item) || typeof item.id !== 'string' || typeof item.description !== 'string' || Object.keys(item).some(k => k !== 'id' && k !== 'description')) {
      throw new ValidationError('criteria', 'each criterion must contain only id and description')
    }
    return { id: item.id, description: item.description }
  })
}
function milestoneInput(inputs: JsonObject): string | null | undefined {
  const v = inputs.current_milestone
  if (v === undefined || v === null) return v
  if (typeof v !== 'string') throw new ValidationError('current_milestone', 'must be text or null to clear')
  return v
}
function assertMainAgent(ctx: ToolExecutionContext): void {
  const kind = String(ctx.metadata.session_kind ?? '').toLowerCase(), subagentId = String(ctx.metadata.subagent_id ?? '').trim()
  if (kind === 'subagent' || subagentId) throw new ValidationError('context', 'only the main agent may read or change the session goal', kind || subagentId)
}
function assertHumanAuthority(host: GoalToolHost, ctx: ToolExecutionContext, what: string): void {
  if (!host.isHumanTurn(ctx)) throw new ValidationError('authority', `${what} requires a direct human turn; an automatic goal round may only complete or block`, 'non-human turn')
}
function expectCurrentGoal(metadata: Record<string, unknown>, sessionId: string, ref: { readonly id: string; readonly revision: number }): GoalView {
  const goal = getGoal(metadata, sessionId)
  if (!goal) throw new GoalError('no current goal', 'GOAL_NOT_FOUND')
  if (goal.id !== ref.id) throw new GoalError(`goal "${ref.id}" is not the current goal`, 'GOAL_NOT_FOUND')
  if (goal.revision !== ref.revision) throw new GoalError(`stale revision ${ref.revision}; current is ${goal.revision}`, 'GOAL_STALE_REVISION')
  return goal
}
function assertConcludeAuthority(host: GoalToolHost, ctx: ToolExecutionContext, what: string, goal: GoalView): void {
  if (!host.isHumanTurn(ctx) && host.currentRound(ctx) !== goal.roundsStarted) throw new ValidationError('authority', `${what} requires a direct human turn or the goal's own current continuation round`, 'unattributed turn')
}
function requiredString(inputs: JsonObject, field: string): string {
  const v = trimString(inputs[field])
  if (v === undefined) throw new ValidationError(field, 'is required and must be a non-empty string', inputs[field])
  return v
}
function requiredIntegerField(inputs: JsonObject, field: string): number {
  const v = inputs[field]
  if (typeof v !== 'number' || !Number.isSafeInteger(v)) throw new ValidationError(field, 'is required and must be an integer', v)
  return v
}
const optionalInteger = (inputs: JsonObject, field: string): number | undefined =>
  typeof inputs[field] === 'number' && Number.isSafeInteger(inputs[field]) && inputs[field] !== 0 ? inputs[field] : undefined
function goalLimit(inputs: JsonObject, field: 'max_duration_ms' | 'max_total_tokens'): number | undefined {
  const v = optionalInteger(inputs, field)
  if (v === undefined) return undefined
  const min = field === 'max_duration_ms' ? GOAL_MIN_DURATION_MS : GOAL_MIN_TOTAL_TOKENS
  if (v < min) {
    throw new ValidationError(field, `must be at least ${min} ${field === 'max_duration_ms' ? 'ms (one minute)' : 'tokens'}; a smaller limit ends the goal before its first round. Goals have no limit by default: omit ${field} or pass null unless the human asked for this limit.`, v)
  }
  return v
}
