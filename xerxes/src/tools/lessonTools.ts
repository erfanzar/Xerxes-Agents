// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import { LessonError, LessonStore, type LessonEvidenceInput, type ResolveLessonToolCall } from '../memory/lessons.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { sEnum, sInt, sNum, sObj, sStr, toolDef } from './schemaKit.js'

export interface LessonToolsOptions {
  readonly store: (workspace: string) => LessonStore | Promise<LessonStore>
  readonly resolveToolCall?: ResolveLessonToolCall
  readonly activeWorkspace: () => string
}

const LIST_STATUSES = ['all', 'approved', 'pending'] as const
const READS: ReadonlySet<string> = new Set(['lesson_recall', 'lesson_list'])

export const LESSON_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  toolDef(
    'lesson_record',
    'Record an evidence-backed lesson for this workspace. Supply a short retrieval cue, the general lesson, and confidence. Usually omit evidence_tool_call_id: the host cites the latest completed successful tool call in this session, or verifies the explicit id. Alternatively supply test_evidence with an actual command, integer exit_code, and result summary; these are labelled reported, not host-verified. Missing or failed tool-call evidence is refused. Lessons start pending review; never invent evidence.',
    {
      cue: sStr('Short trigger phrase for future retrieval, e.g. Bun fixture directories.', { minLength: 1, maxLength: 240 }),
      lesson: sStr('General actionable lesson supported by the cited evidence, not task-specific answers.', { minLength: 1 }),
      confidence: sNum(undefined, { minimum: 0, maximum: 1 }),
      evidence_tool_call_id: sStr('Optional exact call id; omit to resolve the latest successful session call. Do not combine with test_evidence.', { minLength: 1 }),
      test_evidence: sObj(
        { command: sStr(undefined, { minLength: 1 }), exit_code: sInt(), summary: sStr('Observed test result and what it establishes.', { minLength: 1 }) },
        ['command', 'exit_code', 'summary'],
        { description: 'Alternative reported test evidence. Failed tests may teach lessons too; report the actual exit code.' },
      ),
    },
    ['cue', 'lesson', 'confidence'],
  ),
  toolDef(
    'lesson_recall',
    'Recall evidence-backed lessons from the active workspace only. Matches cue tokens case-insensitively, then lesson text; approved lessons rank before pending. Rejected, expired, and superseded lessons are excluded.',
    { cue: sStr('Trigger words describing the current situation.', { minLength: 1 }), limit: sInt('Maximum returned lessons; defaults to 10.', { minimum: 1, maximum: 100 }) },
    ['cue'],
  ),
  toolDef(
    'lesson_list',
    'List the active lessons of this workspace (and of other clones of the same repository) as one short row each: id, cue (its title), review status and confidence. Approved lessons come first, then newest. Rejected, expired and superseded lessons are excluded. Scan it before non-trivial work, then lesson_recall the cues that apply.',
    { status: sEnum(LIST_STATUSES, 'Which lessons to list; defaults to all.'), limit: sInt('Maximum rows; defaults to 50.', { minimum: 1, maximum: 200 }), offset: sInt('Rows to skip; pass next_offset from the previous page.', { minimum: 0 }) },
  ),
  toolDef(
    'lesson_review',
    'Approve, reject, or roll back a lesson from the active workspace with human review and the normal permission gate. Automatic turns cannot approve their own lessons. Review uses governed memory; rollback expires the lesson while retaining the evidence and reason in the append-only audit log. Copy an exact id from lesson_recall and explain the decision.',
    { id: sStr(undefined, { minLength: 1 }), action: sEnum(['approve', 'reject', 'rollback']), reason: sStr('Concrete explanation for this review or rollback, retained in the governed log.', { minLength: 1 }) },
    ['id', 'action', 'reason'],
  ),
]

export const LESSON_TOOL_GUIDANCE: Readonly<Record<string, string>> = Object.freeze({
  lesson_record: 'Record a lesson when you learn something reusable about this workspace that a future session would otherwise rediscover the hard way: a non-obvious root cause you just fixed, a command or flag that works where the obvious one fails, a test or environment quirk, or a correction the user gave you. Call it right after the tool call or test that proved it, so the host can cite that call as evidence. Keep the cue a few searchable words and the lesson general and actionable. Do not record task-specific answers or anything unverified. Lessons stay pending until a person approves them; approved ones are added to future turns automatically.',
  lesson_recall: 'Before starting non-trivial work in an area where something went wrong before (a flaky test, a build step, a tool, a deployment), call lesson_recall with a few words describing the situation. It also returns lessons still pending review, which are not injected automatically.',
  lesson_list: 'At the start of non-trivial work, call lesson_list once to see every lesson title for this workspace; it costs one short row per lesson. Then lesson_recall the cues that match what you are about to touch and follow what applies.',
})

export const MODEL_FACING_LEARNING_TOOLS = ['session_search', 'lesson_record', 'lesson_recall', 'lesson_list'] as const

export function registerLessonTools(registry: ToolRegistry, options: LessonToolsOptions, agentId = 'default'): void {
  for (const definition of LESSON_TOOL_DEFINITIONS) {
    const name = definition.function.name, isRead = READS.has(name)
    registry.register(definition, async (inputs, context) => {
      try {
        const workspace = options.activeWorkspace(), store = await options.store(workspace)
        switch (name) {
          case 'lesson_record':
            return { ok: true, lesson: await store.record({ cue: text(inputs.cue, 'cue'), lesson: text(inputs.lesson, 'lesson'), confidence: confidence(inputs.confidence), evidence: evidenceInput(inputs), workspace, agentId: context.agentId ?? agentId, ...(context.sessionId === undefined ? {} : { sessionId: context.sessionId }) }, options.resolveToolCall) }
          case 'lesson_recall':
            return { ok: true, lessons: await store.recall(text(inputs.cue, 'cue'), workspace, { limit: integer(inputs.limit, 'recall limit', 1, 100, 10) }) }
          case 'lesson_list': {
            const status = inputs.status ?? 'all'
            if (typeof status !== 'string' || !(LIST_STATUSES as readonly string[]).includes(status)) throw new LessonError('Lesson list status must be all, approved or pending.', 'LESSON_INVALID_INPUT')
            const start = integer(inputs.offset, 'list offset', 0, Number.MAX_SAFE_INTEGER, 0), count = integer(inputs.limit, 'list limit', 1, 200, 50)
            const rows = (await store.list(workspace)).filter(l => status === 'all' || l.reviewStatus === status), page = rows.slice(start, start + count), next = start + page.length
            return { ok: true, total: rows.length, offset: start, lessons: page.map(l => ({ id: l.id, cue: l.cue, status: l.reviewStatus, confidence: l.confidence })), ...(next < rows.length ? { next_offset: next } : {}) }
          }
          case 'lesson_review': {
            const id = text(inputs.id, 'id'), reason = text(inputs.reason, 'reason'), action = text(inputs.action, 'action')
            if (action === 'approve' && context.metadata.goal_turn_human === false) throw new LessonError('Approving a lesson requires a direct human turn and explicit human review; automatic turns cannot approve guidance for future turns.', 'LESSON_HUMAN_APPROVAL_REQUIRED')
            if (action === 'rollback') { await store.rollback(id, reason, workspace); return { ok: true, id, action } }
            if (action !== 'approve' && action !== 'reject') throw new LessonError('Lesson review action must be approve, reject, or rollback; no other mutations are supported.', 'LESSON_INVALID_INPUT')
            return { ok: true, lesson: await store.review(id, action === 'approve' ? 'approved' : 'rejected', reason, workspace) }
          }
          default: throw new Error(`Unknown lesson tool: ${name}`)
        }
      } catch (error) {
        if (error instanceof LessonError) return { ok: false, error: error.message, code: error.code }
        throw error
      }
    }, agentId, { concurrencySafe: isRead, defer: name === 'lesson_review', destructive: name === 'lesson_review', openWorld: false, readOnly: isRead, interruptBehavior: isRead ? 'cancel' : 'block' }, LESSON_TOOL_GUIDANCE[name])
  }
}

function evidenceInput(inputs: JsonObject): LessonEvidenceInput {
  if (inputs.test_evidence !== undefined) {
    if (inputs.evidence_tool_call_id !== undefined) throw new LessonError('Choose one evidence source: test_evidence or evidence_tool_call_id, not both.', 'LESSON_INVALID_EVIDENCE')
    const t = inputs.test_evidence
    if (!isRecord(t) || typeof t.command !== 'string' || typeof t.exit_code !== 'number' || typeof t.summary !== 'string') throw new LessonError('test_evidence needs a command, integer exit_code, and non-empty summary of the actual result.', 'LESSON_INVALID_EVIDENCE')
    return { kind: 'test', command: t.command, exitCode: t.exit_code, summary: t.summary }
  }
  if (inputs.evidence_tool_call_id !== undefined && typeof inputs.evidence_tool_call_id !== 'string') throw new LessonError('evidence_tool_call_id must be text; omit it to resolve the most recent successful session call.', 'LESSON_INVALID_EVIDENCE')
  return { kind: 'tool_call', ...(inputs.evidence_tool_call_id === undefined ? {} : { toolCallId: inputs.evidence_tool_call_id }) }
}

function text(value: unknown, field: string): string {
  if (typeof value !== 'string' || !value.trim()) throw new LessonError(`Lesson ${field} must be non-empty text; supply a concrete value before retrying.`, 'LESSON_INVALID_INPUT')
  return value.trim()
}

function confidence(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) throw new LessonError('Lesson confidence must be a finite number between 0 and 1, inclusive.', 'LESSON_INVALID_INPUT')
  return value
}

function integer(value: unknown, field: string, min: number, max: number, fallback: number): number {
  if (value === undefined) return fallback
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min || value > max) throw new LessonError(`Lesson ${field} must be an integer between ${min} and ${max}.`, 'LESSON_INVALID_INPUT')
  return value
}
