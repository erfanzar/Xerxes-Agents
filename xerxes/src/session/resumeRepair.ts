// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { stripAssistantToolCallMarkers } from '../streaming/toolMarkers.js'
import { isJsonObject, type JsonObject, type JsonValue } from '../types/toolCalls.js'

/** Legacy placeholder written by older builds; still recognised when reading saved transcripts. */
export const RESUME_REPLAY_SENTINEL = '[interrupted: pending replay]'
export const RESUME_INTERRUPTED_PREFIX = '[interrupted tool call'
/** Honest placeholder for a call whose result was never recorded: nothing will replay it automatically. */
export const interruptedToolResult = (name: string): string =>
  `${RESUME_INTERRUPTED_PREFIX}: ${name || 'unknown tool'}] The session stopped before this call's result was recorded, so its outcome is unknown: it may or may not have run, and it will not be retried automatically. Check the current state (files, processes) before re-running it.`
export const isInterruptedToolResult = (content: unknown): boolean =>
  typeof content === 'string' && (content === RESUME_REPLAY_SENTINEL || content.startsWith(`${RESUME_INTERRUPTED_PREFIX}: `))
export type ResumeMessage = Record<string, unknown>

export interface PendingResumeReplay {
  readonly arguments: string
  readonly name: string
  readonly tool_call_id: string
}
export interface ResumeRepairStats {
  readonly assistantMarkersStripped: number
  readonly orphanedToolRepliesDropped: number
  readonly replaySentinelsInserted: number
}
export interface ResumeRepairResult {
  readonly messages: readonly ResumeMessage[]
  readonly pendingReplays: readonly PendingResumeReplay[]
  readonly stats: ResumeRepairStats
}
export interface TranscriptRepairSummary {
  readonly malformedMessagesDropped: number
  readonly stats: ResumeRepairStats
}
export interface ResumeReplayExecutor {
  execute(name: string, arguments_: JsonObject): Promise<string | null | undefined> | string | null | undefined
}
export interface ResumeReplayOptions { readonly executor?: ResumeReplayExecutor }

export function repairResumedTranscript(messages: readonly ResumeMessage[]): ResumeRepairResult {
  const outstanding = new Map<string, PendingResumeReplay>()
  const repaired: ResumeMessage[] = [], pendingReplays: PendingResumeReplay[] = []
  let assistantMarkersStripped = 0, orphanedToolRepliesDropped = 0

  const flush = (): void => {
    for (const [toolCallId, replay] of outstanding) {
      repaired.push({ role: 'tool', tool_call_id: toolCallId, ...(replay.name ? { name: replay.name } : {}), content: interruptedToolResult(replay.name), is_error: true })
      pendingReplays.push(replay)
    }
    outstanding.clear()
  }

  for (const source of messages) {
    const role = typeof source.role === 'string' ? source.role : ''
    if (role === 'assistant') {
      if (outstanding.size) flush()
      const msg: ResumeMessage = typeof source.content === 'string'
        ? { ...source, content: stripAssistantToolCallMarkers(source.content) }
        : { ...source }
      if (msg.content !== source.content) assistantMarkersStripped += 1
      repaired.push(msg)
      for (const replay of toolCallReplays(msg.tool_calls)) outstanding.set(replay.tool_call_id, replay)
    } else if (role === 'tool') {
      const id = typeof source.tool_call_id === 'string' ? source.tool_call_id : ''
      if (id && outstanding.delete(id)) repaired.push({ ...source })
      else orphanedToolRepliesDropped += 1
    } else {
      if (outstanding.size) flush()
      repaired.push({ ...source })
    }
  }
  if (outstanding.size) flush()
  return {
    messages: repaired, pendingReplays,
    stats: { assistantMarkersStripped, orphanedToolRepliesDropped, replaySentinelsInserted: pendingReplays.length },
  }
}

export function summarizeTranscriptRepair(rawMessages: readonly unknown[]): TranscriptRepairSummary {
  const valid = rawMessages.filter(isPlainRecord)
  return { malformedMessagesDropped: rawMessages.length - valid.length, stats: repairResumedTranscript(valid).stats }
}

export function describeTranscriptRepair(summary: TranscriptRepairSummary): string {
  const { stats } = summary
  const phrase = (n: number, s: string, verb: string, p = `${s}s`): string => n === 0 ? '' : `${verb} ${n} ${n === 1 ? s : p}`
  const parts = [
    phrase(summary.malformedMessagesDropped, 'malformed message', 'dropped'),
    phrase(stats.orphanedToolRepliesDropped, 'orphaned tool reply', 'dropped', 'orphaned tool replies'),
    phrase(stats.replaySentinelsInserted, 'interrupted-call placeholder', 'inserted'),
    phrase(stats.assistantMarkersStripped, 'assistant message', 'stripped tool-call markers from'),
  ].filter(Boolean)
  return parts.length === 0 ? '' : `Resume repaired this transcript: ${parts.join(', ')}.`
}

export async function replayPendingToolCalls(
  repair: ResumeRepairResult, options: ResumeReplayOptions = {},
): Promise<ResumeRepairResult> {
  const messages = repair.messages.map(m => ({ ...m }))
  const pendingReplays = repair.pendingReplays.map(r => ({ ...r }))
  const executor = options.executor
  if (executor === undefined) return { messages, pendingReplays, stats: repair.stats }
  const byId = new Map(pendingReplays.map(r => [r.tool_call_id, r]))
  for (const msg of messages) {
    if (msg.role !== 'tool' || !isInterruptedToolResult(msg.content) || typeof msg.tool_call_id !== 'string') continue
    const replay = byId.get(msg.tool_call_id)
    if (!replay) continue
    try {
      const args = replayArguments(replay.arguments)
      try {
        const out = await executor.execute(replay.name, args)
        msg.content = out ?? '[replay error: empty result]'
        if (out != null) delete msg.is_error
      } catch (e) { msg.content = `[replay error: ${e instanceof Error ? e.message : String(e)}]`; msg.is_error = true }
    } catch (e) {
      msg.content = `[replay error: invalid arguments — ${e instanceof Error ? e.message : String(e)}]`
      msg.is_error = true
    }
  }
  return { messages, pendingReplays: [], stats: repair.stats }
}

function toolCallReplays(value: unknown): PendingResumeReplay[] {
  if (!Array.isArray(value)) return []
  const replays: PendingResumeReplay[] = []
  for (const call of value) {
    if (!isPlainRecord(call) || typeof call.id !== 'string' || !call.id) continue
    const fn = isPlainRecord(call.function) ? call.function : undefined
    const name = (typeof fn?.name === 'string' && fn.name) || (typeof call.name === 'string' ? call.name : '')
    replays.push({ tool_call_id: call.id, name, arguments: rawArguments(fn?.arguments, call.input) })
  }
  return replays
}

function rawArguments(fnArgs: unknown, input: unknown): string {
  if (typeof fnArgs === 'string' && fnArgs) return fnArgs
  if (isJsonObject(fnArgs)) { try { return JSON.stringify(fnArgs) } catch { return '' } }
  if (typeof input === 'string') return input
  if (!isJsonObject(input)) return ''
  try { return JSON.stringify(input) } catch { return '' }
}

function replayArguments(raw: string): JsonObject {
  if (!raw) return {}
  const parsed: unknown = JSON.parse(raw)
  if (isJsonObject(parsed)) return parsed
  if (!isJsonValue(parsed)) throw new TypeError('tool arguments must decode to JSON')
  return { value: parsed }
}

const isJsonValue = (v: unknown): v is JsonValue =>
  v === null || typeof v === 'boolean' || typeof v === 'number' || typeof v === 'string'
  || (Array.isArray(v) && v.every(isJsonValue))
  || (isJsonObject(v) && Object.values(v).every(isJsonValue))

const isPlainRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
