// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { DaemonSession } from '../daemon/runtime.js'
import { compactionHistory } from './compactionHistory.js'
import { contextCalibrationRatio, estimateContextTokens } from './windowUsage.js'

type Row = Readonly<Record<string, unknown>>
type LiveContext = NonNullable<DaemonSession['liveContext']>

export interface ContextPartsInput {
  readonly model: string
  /** What the next request sends, with tool-search results already projected. */
  readonly messages: readonly Row[]
  /** Index of the first message the running turn added. */
  readonly runStart?: number
}

/** Where the running turn's own messages begin, or undefined when a mid-turn summary replaced the earlier ones. */
export function runStartOf(live: LiveContext | undefined): number | undefined {
  if (!live || live.messages.length < live.startCount) return undefined
  return live.startCount === 0 || live.messages[live.startCount - 1] === live.lastStart ? live.startCount : undefined
}

/** Splits the context into parts that do not overlap, so their shares can be added up. */
export function contextParts(session: Pick<DaemonSession, 'metadata' | 'requestScaffold'>, input: ContextPartsInput) {
  const { model, messages, runStart } = input
  const ratio = contextCalibrationRatio(session.metadata, model)
  const tokens = (rows: readonly Row[], systemPrompt?: string): number =>
    Math.ceil(ratio * estimateContextTokens(rows, { model, ...(systemPrompt ? { systemPrompt } : {}) }))
  const memory = (session.requestScaffold?.systemSegments ?? [])
    .filter(s => s.name === 'memory' || s.name === 'self_memory').map(s => s.text).filter(Boolean).join('\n\n')
  return {
    /** False until the first turn after a restart, when instructions, memory and tools are not known yet. */
    assembled: session.requestScaffold !== undefined,
    memory_tokens: memory ? tokens([], memory) : 0,
    tool_result_tokens: tokens(messages.filter(m => m.role === 'tool')),
    ...(runStart === undefined ? {} : { run_tokens: tokens(messages.slice(runStart)) }),
    summary_count: compactionHistory(session.metadata).length,
  }
}
