// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'

const GOAL_TOOL_NAMES = new Set(['get_goal', 'create_goal', 'update_goal'])
const FAILED_STATUSES = new Set(['running', 'pending', 'queued', 'cancelled', 'canceled', 'failed', 'error', 'denied', 'timeout'])
const FAILURE_PREFIX = /^(Tool execution failed:|Cancelled before execution|Denied by permission)/i
const callId = (row: Record<string, unknown>): unknown => row.toolCallId ?? row.tool_call_id

export function findLatestGoalEvidenceExecution(records: readonly unknown[], toolName?: string): unknown {
  const wanted = toolName?.trim().toLowerCase()
  for (let i = records.length - 1; i >= 0; i -= 1) {
    const row = records[i]
    if (!isRecord(row)) continue
    const id = callId(row)
    if (typeof id === 'string' && id && (!wanted || String(row.name ?? '').toLowerCase() === wanted) && successfulGoalEvidence(row, id)) return row
  }
  return undefined
}

export function findGoalEvidenceExecution(records: readonly unknown[], toolCallId: string): unknown {
  const matches = records.filter(r => isRecord(r) && callId(r) === toolCallId)
  return matches.length === 1 ? matches[0] : undefined
}

export function successfulGoalEvidence(record: unknown, toolCallId: string): boolean {
  if (!isRecord(record) || callId(record) !== toolCallId || record.permitted !== true || typeof record.result !== 'string') return false
  if (GOAL_TOOL_NAMES.has(String(record.name)) || FAILURE_PREFIX.test(record.result.trim())) return false
  let output: unknown
  try { output = JSON.parse(record.result) } catch { return true }
  if (!isRecord(output)) return true
  if (output.ok === false || output.success === false || output.passed === false || output.isError === true || output.is_error === true
    || output.timedOut === true || output.timed_out === true || output.running === true || output.error
    || FAILED_STATUSES.has(String(output.status).toLowerCase())) return false
  const exitCode = output.exit_code ?? output.exitCode
  return typeof exitCode === 'number' ? exitCode === 0 : output.session_id === undefined && output.sessionId === undefined
}
