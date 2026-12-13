// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { copyTurnOutcome } from '../types/turnOutcome.js'
import {
  compressFailureSalientText, fitSurrogateSafeText, hasSalientFailureLines,
  isCommandOrDiagnosticTool, safeSlicePrefix,
} from './failureSalientPreview.js'
import { omittedScreenshotMarker, SCREENSHOT_RESULT_PREFIX } from './screenshotSuperseder.js'
import { isRecord } from './shared.js'

export const DEFAULT_TOOL_RESULT_MAX_CHARS = 4_000
export const DEFAULT_TOOL_RESULT_HEAD_LINES = 40
export const DEFAULT_TOOL_RESULT_TAIL_LINES = 20
const SHED_PREFIX = '[result omitted to fit the context window'

export interface ToolResultPruneOptions { readonly headLines?: number; readonly maxChars?: number; readonly tailLines?: number; readonly toolName?: string }
export interface MessagePruneOptions extends ToolResultPruneOptions { readonly protectLast?: number }
export interface PrunedToolResult<T> { readonly content: T | string; readonly pruned: boolean }
export interface ToolResultShedOptions<T> { readonly budgetTokens: number; readonly keepRecent: number; readonly count: (messages: readonly T[]) => number }

export function pruneToolResult<T>(content: T, options: ToolResultPruneOptions = {}): PrunedToolResult<T> {
  if (typeof content !== 'string') return { content, pruned: false }
  const maxChars = Math.max(1, Math.trunc(options.maxChars ?? DEFAULT_TOOL_RESULT_MAX_CHARS))
  if (content.length <= maxChars) return { content, pruned: false }
  if (content.startsWith(SCREENSHOT_RESULT_PREFIX)) return { content: omittedScreenshotMarker(content), pruned: true }
  if (isBinaryBlob(content)) {
    const marker = `[${content.length} bytes of binary content elided by pre-pruning]`
    return { content: marker.length <= maxChars ? marker : safeSlicePrefix(marker, maxChars), pruned: true }
  }
  return {
    content: truncateText(content, options.headLines ?? DEFAULT_TOOL_RESULT_HEAD_LINES, options.tailLines ?? DEFAULT_TOOL_RESULT_TAIL_LINES, maxChars, options.toolName),
    pruned: true,
  }
}

export function pruneToolMessages<T extends Record<string, unknown>>(
  messages: readonly T[], options: MessagePruneOptions = {},
): { readonly messages: T[]; readonly prunedCount: number } {
  const protectedStart = Math.max(0, messages.length - (options.protectLast ?? 4))
  const callToolNames = new Map<string, string>()
  for (const m of messages) {
    if (!Array.isArray(m.tool_calls)) continue
    for (const c of m.tool_calls) {
      if (!isRecord(c) || typeof c.id !== 'string' || !c.id) continue
      const fn = isRecord(c.function) ? c.function : undefined
      const name = typeof fn?.name === 'string' ? fn.name : typeof c.name === 'string' ? c.name : ''
      if (name) callToolNames.set(c.id, name)
    }
  }
  let prunedCount = 0
  const prunedMessages = messages.map((m, i) => {
    if (m.role !== 'tool' || i >= protectedStart) return m
    const inferred = typeof m.name === 'string' ? m.name : typeof m.tool_call_id === 'string' ? callToolNames.get(m.tool_call_id) : undefined
    const pruned = pruneToolResult(m.content, options.toolName !== undefined || inferred === undefined ? options : { ...options, toolName: inferred })
    if (!pruned.pruned) return m
    prunedCount += 1
    return copyTurnOutcome(m, { ...m, content: pruned.content } as T)
  })
  return { messages: prunedMessages, prunedCount }
}

function isBinaryBlob(content: string): boolean {
  if (!content) return false
  const sample = content.slice(0, 1_024)
  let bad = 0
  for (const ch of sample) {
    const c = ch.charCodeAt(0)
    if (c < 128) { if ((c < 32 && c !== 10 && c !== 13 && c !== 9) || c === 127) bad += 1 }
    else if (!/^[\p{L}\p{N}\p{P}\p{S}\p{Z}\n\r\t]$/u.test(ch)) bad += 1
  }
  return bad > sample.length * 0.3
}

function truncateText(content: string, headLines: number, tailLines: number, maxChars: number, toolName: string | undefined): string {
  const h = Math.max(0, Math.trunc(headLines))
  const t = Math.max(0, Math.trunc(tailLines))
  const lines = content.split(/\r?\n/)
  const strict = !isCommandOrDiagnosticTool(toolName)
  const guardOpt = strict ? { strictSourceCodeGuard: true } : {}
  const salient = (hl: number, tl: number) => compressFailureSalientText(content, {
    maxChars, headLines: hl, tailLines: tl, contextLines: 2, omissionLabel: 'lines omitted by pre-pruning',
    annotateHeadAndTailRanges: false, ...guardOpt,
  })
  if (lines.length > h + t) {
    const mid = lines.slice(h, t > 0 ? lines.length - t : lines.length)
    if (hasSalientFailureLines(mid, guardOpt)) return salient(Math.min(h, 16), Math.min(t, 16))
    const plain = [h > 0 ? lines.slice(0, h).join('\n') : '', `[... ${lines.length - h - t} lines omitted by pre-pruning ...]`, t > 0 ? lines.slice(-t).join('\n') : ''].filter(Boolean).join('\n\n')
    return plain.length <= maxChars ? plain : salient(h, t)
  }
  if (hasSalientFailureLines(lines, guardOpt)) return salient(Math.min(h, 10), Math.min(t, 12))
  return fitSurrogateSafeText(content, maxChars, o => `\n\n[... ${o} chars omitted by pre-pruning ...]\n\n`)
}

export function shedToolResults<T extends Record<string, unknown>>(
  messages: readonly T[], options: ToolResultShedOptions<T>,
): { readonly messages: T[]; readonly shedCount: number } {
  const output = [...messages]
  const toolIdx = output.flatMap((m, i) => (m.role === 'tool' ? [i] : []))
  let total = options.count(output)
  let shedCount = 0
  for (const i of toolIdx.slice(0, Math.max(0, toolIdx.length - options.keepRecent))) {
    if (total <= options.budgetTokens) break
    const m = output[i]!
    const text = typeof m.content === 'string' ? m.content : JSON.stringify(m.content ?? '')
    if (text.startsWith(SHED_PREFIX)) continue
    const repl = copyTurnOutcome(m, { ...m, content: `${SHED_PREFIX} (${text.length.toLocaleString('en-US')} characters)]` } as T)
    total -= options.count([m]) - options.count([repl])
    output[i] = repl
    shedCount += 1
  }
  return { messages: output, shedCount }
}
