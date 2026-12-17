// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Parser for `hermes chat --oneshot --format stream-json` (Hermes Agent v1.0.6, hermes_cli/stream_json.py).
 *
 * Protocol, one JSON object per stdout line, each with a `timestamp`:
 * - `{type:"system", subtype:"init", model, session_id}`, written first, even when startup fails
 * - `{type:"text", text}`: answer deltas
 * - `{type:"tool_use", name, tool_call_id?, input?}`
 * - `{type:"tool_result", name, tool_call_id?, output, duration_ms, is_error}`
 * - one terminal `{type:"result", session_id, exit_code, text, tokens:{input,output,total,cache_read,cache_write}, duration_ms, error?}`
 *
 * The result record has no explicit "max turns reached" flag. Hermes marks that turn `completed=false`,
 * so it exits 1, and the reply is its canned "ran out of steps" notice or a model-written summary.
 * The text check below is how a budget stop is told apart from an error.
 */

import { isRecord, nonNegativeNumber, optionalString, type CommandResult, type HarnessTrace, type TokenUsage, type ToolCallTrace } from './types.js'

export type HermesOutcome = 'completed' | 'partial' | 'error' | 'timeout' | 'interrupted'

export interface HermesTrace extends HarnessTrace {
  readonly outcome: HermesOutcome
  readonly sessionId?: string
  readonly error?: string
  /** False when stdout never reached the terminal `result` record (killed, crashed, timed out). */
  readonly sawResult: boolean
}

/** Text of Hermes's iteration-budget notices (agent/turn_failure_copy.py, chat_completion_helpers.py, turn_finalizer.py). */
export const HERMES_MAX_TURNS_TEXT = /ran out of steps|max_iterations_reached|iteration (?:budget|limit)/i

function jsonRecords(stdout: string): Record<string, unknown>[] {
  const out: Record<string, unknown>[] = []
  for (const line of stdout.split('\n')) {
    const trimmed = line.replace(/\r$/, '').trim()
    if (!trimmed.startsWith('{')) continue
    try { const value: unknown = JSON.parse(trimmed); if (isRecord(value)) out.push(value) } catch { /* not a protocol line */ }
  }
  return out
}

export function parseHermesStream(result: CommandResult): HermesTrace {
  const toolCalls: ToolCallTrace[] = []
  // Open tool_use events by tool_call_id; calls without an id are matched by name, first in first out.
  const openById = new Map<string, string>()
  const openByName: string[] = []
  let streamed = ''
  let terminal: Record<string, unknown> | undefined
  let sessionId: string | undefined

  for (const record of jsonRecords(result.stdout)) {
    switch (record.type) {
      case 'system':
        sessionId = optionalString(record.session_id) ?? sessionId
        break
      case 'text':
        if (typeof record.text === 'string') streamed += record.text
        break
      case 'tool_use': {
        const name = optionalString(record.name) ?? 'unknown'
        const id = optionalString(record.tool_call_id)
        if (id !== undefined) openById.set(id, name); else openByName.push(name)
        streamed = ''
        break
      }
      case 'tool_result': {
        const name = optionalString(record.name) ?? 'unknown'
        const id = optionalString(record.tool_call_id)
        if (id !== undefined && openById.has(id)) openById.delete(id)
        else { const at = openByName.indexOf(name); if (at >= 0) openByName.splice(at, 1) }
        toolCalls.push({
          name,
          ok: record.is_error !== true,
          ...(typeof record.duration_ms === 'number' && Number.isFinite(record.duration_ms) ? { durationMs: record.duration_ms } : {}),
        })
        streamed = ''
        break
      }
      case 'result':
        terminal = record
        sessionId = optionalString(record.session_id) ?? sessionId
        break
      default:
        break
    }
  }
  // A tool that started but never reported back (killed mid-call) counts as a failed call.
  for (const name of [...openById.values(), ...openByName]) toolCalls.push({ name, ok: false })

  const tokens = terminal !== undefined && isRecord(terminal.tokens) ? terminal.tokens : undefined
  const usage: TokenUsage | undefined = tokens === undefined ? undefined : {
    inputTokens: nonNegativeNumber(tokens.input),
    outputTokens: nonNegativeNumber(tokens.output),
    cacheReadTokens: nonNegativeNumber(tokens.cache_read),
    cacheWriteTokens: nonNegativeNumber(tokens.cache_write),
  }
  const finalText = optionalString(terminal?.text) ?? optionalString(streamed.trim())
  const error = optionalString(terminal?.error)
  const reportedExit = typeof terminal?.exit_code === 'number' ? terminal.exit_code : undefined

  let outcome: HermesOutcome
  if (result.timedOut) outcome = 'timeout'
  else if (terminal === undefined) outcome = result.exitCode === 130 ? 'interrupted' : 'error'
  else {
    const exit = reportedExit ?? result.exitCode
    if (exit === 0 && result.exitCode === 0) outcome = 'completed'
    else if (exit === 130) outcome = 'interrupted'
    else if (HERMES_MAX_TURNS_TEXT.test(`${finalText ?? ''}\n${error ?? ''}`)) outcome = 'partial'
    else outcome = 'error'
  }

  return {
    toolCalls, outcome, sawResult: terminal !== undefined,
    ...(usage === undefined ? {} : { usage }),
    ...(finalText === undefined ? {} : { finalText }),
    ...(sessionId === undefined ? {} : { sessionId }),
    ...(error === undefined ? {} : { error }),
  }
}
