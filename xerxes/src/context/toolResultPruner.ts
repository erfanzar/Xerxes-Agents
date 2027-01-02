// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { copyTurnOutcome } from '../types/turnOutcome.js'
import {
  compressFailureSalientText, fitSurrogateSafeText, hasSalientFailureLines,
  isCommandOrDiagnosticTool, safeSlicePrefix,
} from './failureSalientPreview.js'
import { omittedScreenshotMarker, savedImagePaths, SCREENSHOT_RESULT_PREFIX } from './screenshotSuperseder.js'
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
  const calls = indexToolCalls(messages)
  const maxChars = Math.max(1, Math.trunc(options.maxChars ?? DEFAULT_TOOL_RESULT_MAX_CHARS))
  let prunedCount = 0
  const prunedMessages = messages.map((m, i) => {
    if (m.role !== 'tool' || i >= protectedStart) return m
    const call = typeof m.tool_call_id === 'string' ? calls.get(m.tool_call_id) : undefined
    const inferred = typeof m.name === 'string' ? m.name : call?.name
    const base = options.toolName !== undefined || inferred === undefined ? options : { ...options, toolName: inferred }
    // Screenshots collapse to their own omitted marker; only text truncation gets a recovery note.
    if (typeof m.content === 'string' && m.content.length > maxChars && !m.content.startsWith(SCREENSHOT_RESULT_PREFIX)) {
      // Reserve room for a recovery note so the pruned text still says where the full output lives.
      const note = `[pre-pruned; ${toolResultRecoveryHint(m.content, inferred, call?.args)}]`
      if (note.length < maxChars / 2) {
        const pruned = pruneToolResult(m.content, { ...base, maxChars: Math.max(1, maxChars - note.length - 1) })
        if (!pruned.pruned) return m
        prunedCount += 1
        return copyTurnOutcome(m, { ...m, content: `${String(pruned.content)}\n${note}` } as T)
      }
    }
    const pruned = pruneToolResult(m.content, base)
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
  const calls = indexToolCalls(messages)
  const toolIdx = output.flatMap((m, i) => (m.role === 'tool' ? [i] : []))
  let total = options.count(output)
  let shedCount = 0
  for (const i of toolIdx.slice(0, Math.max(0, toolIdx.length - options.keepRecent))) {
    if (total <= options.budgetTokens) break
    const m = output[i]!
    const text = typeof m.content === 'string' ? m.content : JSON.stringify(m.content ?? '')
    if (text.startsWith(SHED_PREFIX)) continue
    const call = typeof m.tool_call_id === 'string' ? calls.get(m.tool_call_id) : undefined
    const name = typeof m.name === 'string' ? m.name : call?.name
    const hint = toolResultRecoveryHint(m.content, name, call?.args)
    const repl = copyTurnOutcome(m, { ...m, content: `${SHED_PREFIX} (${text.length.toLocaleString('en-US')} characters); ${hint}]` } as T)
    total -= options.count([m]) - options.count([repl])
    output[i] = repl
    shedCount += 1
  }
  return { messages: output, shedCount }
}

interface IndexedCall { readonly name: string; readonly args: Record<string, unknown> | undefined }

function indexToolCalls(messages: readonly Record<string, unknown>[]): Map<string, IndexedCall> {
  const out = new Map<string, IndexedCall>()
  for (const m of messages) {
    if (!Array.isArray(m.tool_calls)) continue
    for (const c of m.tool_calls) {
      if (!isRecord(c) || typeof c.id !== 'string' || !c.id) continue
      const fn = isRecord(c.function) ? c.function : undefined
      const name = typeof fn?.name === 'string' ? fn.name : typeof c.name === 'string' ? c.name : ''
      if (!name) continue
      const raw = [fn?.arguments, c.arguments, c.input].find(v => v !== undefined)
      let args: Record<string, unknown> | undefined
      if (isRecord(raw)) args = raw
      else if (typeof raw === 'string') { try { const p: unknown = JSON.parse(raw); if (isRecord(p)) args = p } catch { /* unparsable */ } }
      out.set(c.id, { name, args })
    }
  }
  return out
}

const PERSISTED_PATH_RE = /^<persisted-output\b[^>\n]*?\bpath=("(?:[^"\\\n]|\\.)*")/u

/** The on-disk path carried by a `<persisted-output path=…>` envelope, if any. */
export function persistedOutputPath(content: unknown): string | undefined {
  if (typeof content !== 'string' || !content.startsWith('<persisted-output')) return undefined
  const m = PERSISTED_PATH_RE.exec(content)
  if (!m?.[1]) return undefined
  try { const p: unknown = JSON.parse(m[1]); return typeof p === 'string' && p ? p : undefined } catch { return undefined }
}

const RECOVERY_ARG_KEYS = ['file_path', 'path', 'notebook_path', 'cmd', 'command', 'pattern', 'query', 'url'] as const

/** How to get an omitted tool result back: its persisted file when one exists, otherwise a session_search query. */
export function toolResultRecoveryHint(content: unknown, toolName: string | undefined, args: Readonly<Record<string, unknown>> | undefined): string {
  const path = persistedOutputPath(content)
  if (path) return `full output saved at ${path}`
  const images = savedImagePaths(content)
  if (images.length) return `reopen the images with ViewImage: ${images.join(', ')}`
  let arg = ''
  for (const k of RECOVERY_ARG_KEYS) {
    const v = args?.[k]
    if (typeof v !== 'string' || !v.trim()) continue
    const extra = k === 'cmd' && Array.isArray(args?.args) ? args.args.filter((a): a is string => typeof a === 'string') : []
    arg = [v, ...extra].join(' ')
    break
  }
  const query = [toolName, arg].filter(Boolean).join(' ').replace(/\s+/gu, ' ').replace(/"/gu, "'").trim()
  return query ? `recover it with session_search query "${safeSlicePrefix(query, 120)}"` : 'recover it with session_search'
}
